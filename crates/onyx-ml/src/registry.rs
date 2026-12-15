//! The registry: which version of each model is active (PLAN §4).
//!
//! The store says which bytes exist. The registry says which version runs, whether a model is switched on, and what
//! was active before (for rollback). It is a trait so the state can live where the app keeps state:
//!
//! - [`Filesystem`] (here): an `active.json` next to each model's versions. No database needed.
//! - `database` (in `onyx-laravel`): tables shared by every server, changed at runtime.
//!
//! The trait returns boxed futures so a registry can sit behind `Arc<dyn Registry>`.

use std::fmt;
use std::fs;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use serde::{Deserialize, Serialize};

use crate::{Error, Manifest, ModelName, Result, Store, Version};

/// A boxed, sendable future, as the registry's methods return.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A model's registry state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: ModelName,
    /// The version that runs, if any.
    pub active: Option<Version>,
    /// When off, calls fail fast with [`Error::ModelDisabled`].
    pub enabled: bool,
}

/// Where activation state lives.
pub trait Registry: Send + Sync + fmt::Debug + 'static {
    /// Every model the registry knows, sorted by name.
    fn list(&self) -> BoxFuture<'_, Result<Vec<Entry>>>;

    /// One model's state, or `None` when the registry doesn't know it.
    fn entry<'a>(&'a self, name: &'a ModelName) -> BoxFuture<'a, Result<Option<Entry>>>;

    /// Records a version that was just imported into the store. Doesn't activate it.
    fn register<'a>(&'a self, manifest: &'a Manifest) -> BoxFuture<'a, Result<()>>;

    /// Makes `version` the one that runs. The previous active version is remembered for [`rollback`].
    ///
    /// [`rollback`]: Registry::rollback
    fn activate<'a>(&'a self, name: &'a ModelName, version: &'a Version) -> BoxFuture<'a, Result<()>>;

    /// Goes back to the version that was active before the current one, and returns it.
    fn rollback<'a>(&'a self, name: &'a ModelName) -> BoxFuture<'a, Result<Version>>;

    /// Switches a model on or off.
    fn set_enabled<'a>(&'a self, name: &'a ModelName, enabled: bool) -> BoxFuture<'a, Result<()>>;
}

/// The file the filesystem registry keeps in each model's directory.
pub const ACTIVE_FILE: &str = "active.json";

/// A registry kept on disk, next to the weights.
///
/// Every model in the store is known. Without an `active.json`, the highest version is active and the model is on.
/// `activate`, `rollback` and `set_enabled` write `{root}/{name}/active.json` (atomically, by rename).
///
/// State is per machine: on several servers, use a shared registry instead (`onyx-laravel`'s database driver).
#[derive(Debug, Clone)]
pub struct Filesystem {
    store: Store,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActiveFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    version: Option<Version>,
    #[serde(default = "enabled_by_default")]
    enabled: bool,
    /// Earlier active versions, most recent last.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    history: Vec<Version>,
}

impl Default for ActiveFile {
    fn default() -> Self {
        Self {
            version: None,
            enabled: true,
            history: Vec::new(),
        }
    }
}

fn enabled_by_default() -> bool {
    true
}

impl Filesystem {
    /// A registry over this store.
    pub fn new(store: Store) -> Self {
        Self { store }
    }

    fn path(&self, name: &ModelName) -> PathBuf {
        self.store.root().join(name.as_str()).join(ACTIVE_FILE)
    }

    fn read(&self, name: &ModelName) -> Result<Option<ActiveFile>> {
        let path = self.path(name);
        match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|error| Error::Manifest {
                    path,
                    reason: error.to_string(),
                }),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::io("couldn't read", &path)(error)),
        }
    }

    fn write(&self, name: &ModelName, state: &ActiveFile) -> Result<()> {
        let path = self.path(name);
        let temporary = path.with_extension("json.tmp");
        let mut json = serde_json::to_vec_pretty(state).map_err(|error| Error::Manifest {
            path: path.clone(),
            reason: error.to_string(),
        })?;
        json.push(b'\n');
        fs::write(&temporary, json).map_err(Error::io("couldn't write", &temporary))?;
        fs::rename(&temporary, &path).map_err(Error::io("couldn't write", &path))
    }

    fn entry_blocking(&self, name: &ModelName) -> Result<Option<Entry>> {
        let versions = self.store.versions(name)?;
        if versions.is_empty() {
            return Ok(None);
        }
        let state = self.read(name)?.unwrap_or_default();
        let active = match state.version {
            Some(pinned) => Some(pinned),
            None => versions.last().cloned(),
        };
        Ok(Some(Entry {
            name: name.clone(),
            active,
            enabled: state.enabled,
        }))
    }

    fn known(&self, name: &ModelName) -> Result<Entry> {
        self.entry_blocking(name)?
            .ok_or_else(|| Error::ModelNotFound(name.to_string()))
    }

    fn activate_blocking(&self, name: &ModelName, version: &Version) -> Result<()> {
        let current = self.known(name)?;
        if !self.store.versions(name)?.contains(version) {
            return Err(Error::VersionNotFound {
                model: name.to_string(),
                version: version.to_string(),
            });
        }
        let mut state = self.read(name)?.unwrap_or_default();
        if current.active.as_ref() == Some(version) && state.version.is_some() {
            return Ok(());
        }
        if let Some(previous) = current.active
            && &previous != version
        {
            state.history.push(previous);
        }
        state.version = Some(version.clone());
        self.write(name, &state)?;
        tracing::info!(target: "onyx", model = %name, version = %version, "activated");
        Ok(())
    }

    fn rollback_blocking(&self, name: &ModelName) -> Result<Version> {
        self.known(name)?;
        let mut state = self.read(name)?.unwrap_or_default();
        let versions = self.store.versions(name)?;
        // Skip earlier versions whose files have since been removed.
        let previous = loop {
            match state.history.pop() {
                Some(version) if versions.contains(&version) => break version,
                Some(_) => {}
                None => return Err(Error::NothingToRollBack(name.to_string())),
            }
        };
        state.version = Some(previous.clone());
        self.write(name, &state)?;
        tracing::info!(target: "onyx", model = %name, version = %previous, "rolled back");
        Ok(previous)
    }

    fn set_enabled_blocking(&self, name: &ModelName, enabled: bool) -> Result<()> {
        self.known(name)?;
        let mut state = self.read(name)?.unwrap_or_default();
        state.enabled = enabled;
        self.write(name, &state)
    }

    /// Runs `work` on the blocking pool with a clone of this registry.
    fn blocking<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Self) -> Result<T> + Send + 'static,
    ) -> BoxFuture<'_, Result<T>> {
        let registry = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || work(&registry))
                .await
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic.into_panic()))
        })
    }
}

impl Registry for Filesystem {
    fn list(&self) -> BoxFuture<'_, Result<Vec<Entry>>> {
        self.blocking(|registry| {
            let mut entries = Vec::new();
            for name in registry.store.models()? {
                entries.extend(registry.entry_blocking(&name)?);
            }
            Ok(entries)
        })
    }

    fn entry<'a>(&'a self, name: &'a ModelName) -> BoxFuture<'a, Result<Option<Entry>>> {
        let name = name.clone();
        self.blocking(move |registry| registry.entry_blocking(&name))
    }

    fn register<'a>(&'a self, _manifest: &'a Manifest) -> BoxFuture<'a, Result<()>> {
        // The store is this registry's list of versions: an imported version is already known.
        Box::pin(async { Ok(()) })
    }

    fn activate<'a>(&'a self, name: &'a ModelName, version: &'a Version) -> BoxFuture<'a, Result<()>> {
        let (name, version) = (name.clone(), version.clone());
        self.blocking(move |registry| registry.activate_blocking(&name, &version))
    }

    fn rollback<'a>(&'a self, name: &'a ModelName) -> BoxFuture<'a, Result<Version>> {
        let name = name.clone();
        self.blocking(move |registry| registry.rollback_blocking(&name))
    }

    fn set_enabled<'a>(&'a self, name: &'a ModelName, enabled: bool) -> BoxFuture<'a, Result<()>> {
        let name = name.clone();
        self.blocking(move |registry| registry.set_enabled_blocking(&name, enabled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Task;
    use crate::store::Import;

    struct Fixture {
        _dir: tempfile::TempDir,
        registry: Filesystem,
        name: ModelName,
    }

    fn fixture(versions: &[&str]) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.onnx");
        fs::write(&model, b"weights").unwrap();
        let store = Store::new(dir.path().join("models"));
        let name = ModelName::new("sentiment").unwrap();
        for version in versions {
            store
                .import(Import::new(name.clone(), Version::new(*version).unwrap(), Task::Classify).model(&model))
                .unwrap();
        }
        Fixture {
            _dir: dir,
            registry: Filesystem::new(store),
            name,
        }
    }

    fn v(label: &str) -> Version {
        Version::new(label).unwrap()
    }

    #[tokio::test]
    async fn highest_version_is_active_by_default() {
        let f = fixture(&["1.0.0", "1.2.0", "1.10.0"]);
        let entry = f.registry.entry(&f.name).await.unwrap().unwrap();
        assert_eq!(entry.active, Some(v("1.10.0")));
        assert!(entry.enabled);
        assert_eq!(f.registry.list().await.unwrap(), vec![entry]);
    }

    #[tokio::test]
    async fn unknown_models_are_not_found() {
        let f = fixture(&[]);
        assert_eq!(f.registry.entry(&f.name).await.unwrap(), None);
        assert!(matches!(
            f.registry.activate(&f.name, &v("1.0.0")).await,
            Err(Error::ModelNotFound(_))
        ));
    }

    #[tokio::test]
    async fn activate_and_roll_back() {
        let f = fixture(&["1.0.0", "1.1.0", "2.0.0"]);
        f.registry.activate(&f.name, &v("1.0.0")).await.unwrap();
        f.registry.activate(&f.name, &v("1.1.0")).await.unwrap();
        assert_eq!(
            f.registry.entry(&f.name).await.unwrap().unwrap().active,
            Some(v("1.1.0"))
        );

        assert_eq!(f.registry.rollback(&f.name).await.unwrap(), v("1.0.0"));
        assert_eq!(
            f.registry.entry(&f.name).await.unwrap().unwrap().active,
            Some(v("1.0.0"))
        );
        assert_eq!(
            f.registry.rollback(&f.name).await.unwrap(),
            v("2.0.0"),
            "back to the default"
        );
        assert!(matches!(
            f.registry.rollback(&f.name).await,
            Err(Error::NothingToRollBack(_))
        ));
    }

    #[tokio::test]
    async fn pinned_version_survives_new_imports() {
        let f = fixture(&["1.0.0", "2.0.0"]);
        f.registry.activate(&f.name, &v("1.0.0")).await.unwrap();
        let model = f.registry.store.root().join("..").join("model.onnx");
        f.registry
            .store
            .import(Import::new(f.name.clone(), v("3.0.0"), Task::Classify).model(model))
            .unwrap();
        let entry = f.registry.entry(&f.name).await.unwrap().unwrap();
        assert_eq!(entry.active, Some(v("1.0.0")));
    }

    #[tokio::test]
    async fn refuses_unknown_versions() {
        let f = fixture(&["1.0.0"]);
        assert!(matches!(
            f.registry.activate(&f.name, &v("9.9.9")).await,
            Err(Error::VersionNotFound { .. })
        ));
    }

    #[tokio::test]
    async fn disable_and_enable() {
        let f = fixture(&["1.0.0"]);
        f.registry.set_enabled(&f.name, false).await.unwrap();
        assert!(!f.registry.entry(&f.name).await.unwrap().unwrap().enabled);
        f.registry.set_enabled(&f.name, true).await.unwrap();
        assert!(f.registry.entry(&f.name).await.unwrap().unwrap().enabled);
    }
}
