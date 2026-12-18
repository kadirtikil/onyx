//! The runtime: ONNX Runtime sessions, and how calls reach them (PLAN §5).

pub(crate) mod model;
pub(crate) mod pool;
pub(crate) mod processing;

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ort::environment::Environment;

use self::model::{Plan, describe, model_path, open_session};
use self::pool::Pool;
use crate::manifest::IoSchema;
use crate::{Error, Input, Manifest, Meta, ModelName, Output, Result, Store, Version};

/// The directory under the store root that holds ONNX Runtime itself: `{store}/runtime/{version}/`. No model can take
/// this name.
pub const STORE_DIR: &str = "runtime";

/// How sessions are built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSettings {
    /// Threads ONNX Runtime uses inside one run. Default 2: ONNX Runtime's own default (every core) fights the async
    /// runtime for CPU in a web process.
    pub threads: usize,
    /// Let idle ONNX Runtime threads spin before sleeping. Default off: spinning burns CPU while a server waits for
    /// requests.
    pub spinning: bool,
}

impl Default for SessionSettings {
    fn default() -> Self {
        Self {
            threads: 2,
            spinning: false,
        }
    }
}

/// How a version is loaded and how many calls it takes at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeSettings {
    pub session: SessionSettings,
    /// Sessions per loaded version: how many calls run at the same time. Each is a full copy of the weights.
    pub pool: usize,
    /// Calls that may wait when every session is busy. One more fails with [`Error::Overloaded`].
    pub queue_depth: usize,
    /// Re-hash the version's files against its manifest before loading.
    pub verify: bool,
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            session: SessionSettings::default(),
            pool: 1,
            queue_depth: 64,
            verify: true,
        }
    }
}

/// A model version loaded into memory, with its sessions and the queue in front of them.
///
/// ```rust,no_run
/// use std::time::Duration;
/// use onyx::runtime::{LoadedVersion, RuntimeSettings};
/// use onyx::{Input, Store};
///
/// # async fn run() -> onyx::Result<()> {
/// let store = Store::new("models");
/// let model = LoadedVersion::load(&store, &"sentiment".parse()?, &"1.0.0".parse()?, &RuntimeSettings::default())?;
/// let (outputs, meta) = model.run(vec![Input::from("great")], Duration::from_secs(5)).await?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct LoadedVersion {
    manifest: Manifest,
    pool: Pool,
}

impl LoadedVersion {
    /// Loads a version from the store. Blocks while it hashes and loads files: from async code, call it inside
    /// `tokio::task::spawn_blocking`.
    pub fn load(store: &Store, name: &ModelName, version: &Version, settings: &RuntimeSettings) -> Result<Self> {
        let started = Instant::now();
        let manifest = if settings.verify {
            store.verify(name, version)?
        } else {
            store.manifest(name, version)?
        };
        let dir = store.version_dir(name, version);
        let path = model_path(&dir);
        let sessions = (0..settings.pool.max(1))
            .map(|_| open_session(&path, &settings.session))
            .collect::<Result<Vec<_>>>()?;
        let plan = Arc::new(Plan::new(&manifest, &dir, &sessions[0])?);
        let pool = Pool::start(format!("{name}@{version}"), plan, sessions, settings.queue_depth)?;
        tracing::info!(
            target: "onyx",
            model = %name,
            version = %version,
            sessions = settings.pool.max(1),
            elapsed = ?started.elapsed(),
            "loaded"
        );
        Ok(Self { manifest, pool })
    }

    /// The version's manifest.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Runs `inputs` as one batch. `timeout` covers the queue wait and the run.
    pub async fn run(&self, inputs: Vec<Input>, timeout: Duration) -> Result<(Vec<Output>, Meta)> {
        self.run_selected(inputs, None, timeout).await
    }

    /// Runs `inputs` as one batch, fetching only the `selected` outputs of a `raw` model when given.
    pub(crate) async fn run_selected(
        &self,
        inputs: Vec<Input>,
        selected: Option<Vec<String>>,
        timeout: Duration,
    ) -> Result<(Vec<Output>, Meta)> {
        let ran = self.pool.run_selected(inputs, selected, timeout).await?;
        let meta = Meta {
            model: self.manifest.name.clone(),
            version: self.manifest.version.clone(),
            sha256: self.manifest.model_sha256().unwrap_or_default().to_owned(),
            queued: ran.queued,
            duration: ran.duration,
        };
        Ok((ran.outputs, meta))
    }
}

/// Opens a model file and reports its inputs and outputs, for the manifest. Blocks.
pub fn inspect(path: &Path) -> Result<IoSchema> {
    let settings = SessionSettings {
        threads: 1,
        spinning: false,
    };
    Ok(describe(&open_session(path, &settings)?))
}

/// ONNX Runtime allows one environment per process: it is created on first use and kept.
static ENVIRONMENT: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

pub(crate) fn environment() -> Result<Environment> {
    ENVIRONMENT
        .get_or_init(|| {
            ort::init()
                .with_name("onyx")
                .build()
                .map_err(|error| format!("couldn't start ONNX Runtime: {error}"))
        })
        .clone()
        .map_err(Error::Runtime)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::Task;
    use crate::store::Import;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    fn stored() -> (tempfile::TempDir, Store, ModelName, Version) {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        let (name, version) = (ModelName::new("sentiment").unwrap(), Version::new("1.0.0").unwrap());
        let io = inspect(&fixture("sentiment.onnx")).unwrap();
        store
            .import(
                Import::new(name.clone(), version.clone(), Task::Classify)
                    .model(fixture("sentiment.onnx"))
                    .tokenizer(fixture("tokenizer.json"))
                    .labels(["negative", "neutral", "positive"])
                    .io(io),
            )
            .unwrap();
        (dir, store, name, version)
    }

    #[tokio::test]
    async fn loads_runs_and_reports_where_results_came_from() {
        let (_dir, store, name, version) = stored();
        let settings = RuntimeSettings {
            pool: 2,
            ..RuntimeSettings::default()
        };
        let model = LoadedVersion::load(&store, &name, &version, &settings).unwrap();
        assert_eq!(model.manifest().io.as_ref().unwrap().inputs.len(), 2);

        let (outputs, meta) = model
            .run(vec![Input::from("awful")], Duration::from_secs(5))
            .await
            .unwrap();
        let Output::Classification(verdict) = &outputs[0] else {
            panic!("{outputs:?}")
        };
        assert_eq!(verdict.label, "negative");
        assert_eq!(meta.version, version);
        assert_eq!(Some(meta.sha256.as_str()), model.manifest().model_sha256());
    }

    #[test]
    fn refuses_to_load_changed_files() {
        let (_dir, store, name, version) = stored();
        let tokenizer = store.version_dir(&name, &version).join("tokenizer.json");
        std::fs::write(&tokenizer, b"{}").unwrap();
        let error = LoadedVersion::load(&store, &name, &version, &RuntimeSettings::default()).unwrap_err();
        assert!(matches!(error, Error::Integrity { .. }), "{error}");
    }
}
