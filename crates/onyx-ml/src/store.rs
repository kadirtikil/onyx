//! The store: where model weights live on disk (PLAN §3).
//!
//! ```text
//! models/                      the store root (`storage/models` in Laravel apps)
//! ├── .gitignore               written on first import: weights never land in git
//! ├── .tmp/                    imports are staged here, then renamed into place
//! ├── runtime/1.31.0/          ONNX Runtime itself, installed by `onyx::runtime::install_runtime`
//! └── sentiment/               a model
//!     └── 1.0.0/               a version: immutable once it exists
//!         ├── onyx.json        manifest
//!         ├── model.onnx
//!         └── tokenizer.json
//! ```
//!
//! Imports are atomic: files are copied into a staging directory while their sha256 is computed, checked against the
//! expected hashes, described in a manifest, and only then renamed into place. A half-written version can never be
//! seen, and an existing version is never overwritten.
//!
//! The store's methods block (they hash files that may be gigabytes): from async code, call them inside
//! `tokio::task::spawn_blocking`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::manifest::{FileEntry, MANIFEST_FILE, MODEL_FILE, Source, TOKENIZER_FILE, TextSettings, is_plain_file_name};
use crate::{Error, Manifest, ModelName, Result, Task, Version};

/// The store root when nothing else is configured, relative to the working directory.
pub const DEFAULT_ROOT: &str = "models";

const STAGING: &str = ".tmp";
const GITIGNORE: &str = "# Written by Onyx: model weights are pulled by sha256, never committed.\n*\n!.gitignore\n";

/// A store rooted at one directory.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    /// A store at `root`. Nothing is created until the first import.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The store's root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `{root}/{name}/{version}`.
    pub fn version_dir(&self, name: &ModelName, version: &Version) -> PathBuf {
        self.root.join(name.as_str()).join(version.as_str())
    }

    /// The models in the store, sorted by name. Directories that aren't valid model names are skipped.
    pub fn models(&self) -> Result<Vec<ModelName>> {
        let mut names: Vec<ModelName> = subdirectories(&self.root)?
            .into_iter()
            .filter_map(|entry| ModelName::new(entry).ok())
            .collect();
        names.sort();
        Ok(names)
    }

    /// A model's versions that have a manifest, oldest first.
    pub fn versions(&self, name: &ModelName) -> Result<Vec<Version>> {
        let dir = self.root.join(name.as_str());
        let mut versions: Vec<Version> = subdirectories(&dir)?
            .into_iter()
            .filter_map(|entry| Version::new(entry).ok())
            .filter(|version| self.version_dir(name, version).join(MANIFEST_FILE).is_file())
            .collect();
        versions.sort();
        Ok(versions)
    }

    /// The manifest of one version, checked against its directory.
    pub fn manifest(&self, name: &ModelName, version: &Version) -> Result<Manifest> {
        let dir = self.version_dir(name, version);
        if !dir.join(MANIFEST_FILE).is_file() {
            return Err(Error::VersionNotFound {
                model: name.to_string(),
                version: version.to_string(),
            });
        }
        Manifest::read(&dir)
    }

    /// Imports files from disk as a new version. See [`Import`].
    pub fn import(&self, import: Import) -> Result<Manifest> {
        let target = self.version_dir(&import.manifest.name, &import.manifest.version);
        let (model, version) = (import.manifest.name.to_string(), import.manifest.version.to_string());
        let exists = || Error::VersionExists {
            model: model.clone(),
            version: version.clone(),
        };
        if target.exists() {
            return Err(exists());
        }

        self.prepare_root()?;
        let staging = Staging::create(&self.root.join(STAGING))?;

        let mut manifest = import.manifest;
        for (file, source) in &import.files {
            let entry = copy_hashed(source, &staging.path.join(file))?;
            if let Some(expected) = import.expected.get(file)
                && *expected != entry.sha256
            {
                return Err(Error::Integrity {
                    path: source.clone(),
                    reason: format!("expected sha256 {expected}, got {}", entry.sha256),
                });
            }
            manifest.files.insert(file.clone(), entry);
        }
        manifest.write(&staging.path)?;

        let parent = self.root.join(manifest.name.as_str());
        fs::create_dir_all(&parent).map_err(Error::io("couldn't create", &parent))?;
        if target.exists() {
            return Err(exists());
        }
        staging.commit(&target).map_err(|error| match error.kind() {
            io::ErrorKind::AlreadyExists | io::ErrorKind::DirectoryNotEmpty => exists(),
            _ => Error::io("couldn't move the import into", &target)(error),
        })?;
        tracing::info!(target: "onyx", model = %manifest.name, version = %manifest.version, "imported");
        Ok(manifest)
    }

    /// Re-hashes every file a version's manifest lists, and fails on the first that is missing or changed.
    pub fn verify(&self, name: &ModelName, version: &Version) -> Result<Manifest> {
        let manifest = self.manifest(name, version)?;
        let dir = self.version_dir(name, version);
        for (file, recorded) in &manifest.files {
            let path = dir.join(file);
            let actual = hash_file(&path).map_err(|error| Error::Integrity {
                path: path.clone(),
                reason: error.to_string(),
            })?;
            if actual != *recorded {
                return Err(Error::Integrity {
                    path,
                    reason: format!(
                        "the manifest records sha256 {} ({} bytes), the file has {} ({} bytes)",
                        recorded.sha256, recorded.size, actual.sha256, actual.size
                    ),
                });
            }
        }
        Ok(manifest)
    }

    /// Creates the root with its `.gitignore`, once.
    fn prepare_root(&self) -> Result<()> {
        fs::create_dir_all(&self.root).map_err(Error::io("couldn't create the store at", &self.root))?;
        let gitignore = self.root.join(".gitignore");
        if !gitignore.exists() {
            fs::write(&gitignore, GITIGNORE).map_err(Error::io("couldn't write", &gitignore))?;
        }
        Ok(())
    }
}

/// A new version to import from files on disk.
///
/// ```rust,no_run
/// use onyx::store::{Import, Store};
/// use onyx::Task;
///
/// # fn main() -> onyx::Result<()> {
/// let import = Import::new("sentiment".parse()?, "1.0.0".parse()?, Task::Classify)
///     .model("downloads/model.onnx")
///     .tokenizer("downloads/tokenizer.json")
///     .sha256("model.onnx", "9f2c…")
///     .labels(["negative", "neutral", "positive"]);
/// let manifest = Store::new("models").import(import)?;
/// # Ok(()) }
/// ```
#[derive(Debug, Clone)]
pub struct Import {
    manifest: Manifest,
    /// File name in the version directory → where to copy it from.
    files: BTreeMap<String, PathBuf>,
    /// File name → the sha256 it must have.
    expected: BTreeMap<String, String>,
}

impl Import {
    /// A version with nothing in it yet. Add at least [`model`](Self::model).
    pub fn new(name: ModelName, version: Version, task: Task) -> Self {
        Self {
            manifest: Manifest::new(name, version, task),
            files: BTreeMap::new(),
            expected: BTreeMap::new(),
        }
    }

    /// The `.onnx` file. It is stored as `model.onnx`.
    #[must_use]
    pub fn model(self, path: impl Into<PathBuf>) -> Self {
        self.file(MODEL_FILE, path)
    }

    /// The Hugging Face `tokenizer.json`, for text models. It is stored as `tokenizer.json`.
    #[must_use]
    pub fn tokenizer(self, path: impl Into<PathBuf>) -> Self {
        self.file(TOKENIZER_FILE, path)
    }

    /// Any other file the model needs, such as ONNX external data (`model.onnx_data`) or a `LICENSE`. `name` must be a
    /// plain file name; the import fails otherwise.
    #[must_use]
    pub fn file(mut self, name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        self.files.insert(name.into(), path.into());
        self
    }

    /// The sha256 (hex) a file must have. The import fails when it doesn't match.
    #[must_use]
    pub fn sha256(mut self, file: impl Into<String>, hex: impl Into<String>) -> Self {
        self.expected.insert(file.into(), hex.into().to_ascii_lowercase());
        self
    }

    /// Class labels in output order, for classifiers.
    #[must_use]
    pub fn labels(mut self, labels: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.manifest.labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Tokenization and pooling settings, for text models.
    #[must_use]
    pub fn text(mut self, text: TextSettings) -> Self {
        self.manifest.text = Some(text);
        self
    }

    /// Where the files came from, recorded in the manifest.
    #[must_use]
    pub fn source(mut self, source: Source) -> Self {
        self.manifest.source = Some(source);
        self
    }

    /// The model's license, recorded in the manifest.
    #[must_use]
    pub fn license(mut self, license: impl Into<String>) -> Self {
        self.manifest.license = Some(license.into());
        self
    }

    /// The model's inputs and outputs, as [`runtime::inspect`](crate::runtime::inspect) reports them.
    #[must_use]
    pub fn io(mut self, io: crate::manifest::IoSchema) -> Self {
        self.manifest.io = Some(io);
        self
    }

    /// Where a file will be copied from, if it was added.
    pub(crate) fn file_source(&self, name: &str) -> Option<&Path> {
        self.files.get(name).map(PathBuf::as_path)
    }

    /// The manifest as it stands, before files are hashed.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }
}

/// A staging directory that removes itself unless committed.
struct Staging {
    path: PathBuf,
    committed: bool,
}

impl Staging {
    fn create(staging_root: &Path) -> Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(staging_root).map_err(Error::io("couldn't create", staging_root))?;
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let unique = format!(
            "{}-{nanos}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = staging_root.join(unique);
        fs::create_dir(&path).map_err(Error::io("couldn't create", &path))?;
        Ok(Self { path, committed: false })
    }

    fn commit(mut self, target: &Path) -> io::Result<()> {
        // Renaming onto an existing, non-empty directory fails, so a concurrent import of the same version loses
        // cleanly instead of overwriting.
        fs::rename(&self.path, target)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Copies `from` to `to`, hashing on the way. The destination is synced to disk before returning.
fn copy_hashed(from: &Path, to: &Path) -> Result<FileEntry> {
    let name = to.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    if !is_plain_file_name(name) {
        return Err(Error::Manifest {
            path: to.to_path_buf(),
            reason: format!("`{name}` isn't a plain file name"),
        });
    }
    let mut source = File::open(from).map_err(Error::io("couldn't open", from))?;
    let mut destination = File::create(to).map_err(Error::io("couldn't create", to))?;
    let mut hasher = Sha256::new();
    let mut size = 0u64;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = source.read(&mut buffer).map_err(Error::io("couldn't read", from))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        destination
            .write_all(&buffer[..read])
            .map_err(Error::io("couldn't write", to))?;
        size += read as u64;
    }
    destination.sync_all().map_err(Error::io("couldn't sync", to))?;
    Ok(FileEntry {
        sha256: hex(&hasher.finalize()),
        size,
    })
}

/// The sha256 and size of a file.
pub(crate) fn hash_file(path: &Path) -> io::Result<FileEntry> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut size = 0u64;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        size += read as u64;
    }
    Ok(FileEntry {
        sha256: hex(&hasher.finalize()),
        size,
    })
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

/// Names of the visible subdirectories of `dir`; empty when `dir` doesn't exist.
fn subdirectories(dir: &Path) -> Result<Vec<String>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(Error::io("couldn't list", dir)(error)),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(Error::io("couldn't list", dir))?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !name.starts_with('.') && entry.path().is_dir() {
            names.push(name);
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        _dir: tempfile::TempDir,
        store: Store,
        model: PathBuf,
        tokenizer: PathBuf,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let downloads = dir.path().join("downloads");
        fs::create_dir(&downloads).unwrap();
        let model = downloads.join("weights.onnx");
        let tokenizer = downloads.join("tokenizer.json");
        fs::write(&model, b"not really onnx").unwrap();
        fs::write(&tokenizer, b"{}").unwrap();
        Fixture {
            store: Store::new(dir.path().join("models")),
            _dir: dir,
            model,
            tokenizer,
        }
    }

    fn import(fixture: &Fixture, version: &str) -> Import {
        Import::new(
            ModelName::new("sentiment").unwrap(),
            Version::new(version).unwrap(),
            Task::Classify,
        )
        .model(&fixture.model)
        .tokenizer(&fixture.tokenizer)
        .labels(["negative", "positive"])
    }

    fn sha256(bytes: &[u8]) -> String {
        hex(&Sha256::digest(bytes))
    }

    #[test]
    fn imports_and_lists() {
        let f = fixture();
        let manifest = f.store.import(import(&f, "1.0.0")).unwrap();
        f.store.import(import(&f, "1.10.0")).unwrap();
        f.store.import(import(&f, "1.9.0")).unwrap();

        assert_eq!(manifest.model_sha256(), Some(sha256(b"not really onnx").as_str()));
        assert_eq!(manifest.files[TOKENIZER_FILE].size, 2);

        let name = ModelName::new("sentiment").unwrap();
        assert_eq!(f.store.models().unwrap(), vec![name.clone()]);
        let versions: Vec<String> = f
            .store
            .versions(&name)
            .unwrap()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(versions, ["1.0.0", "1.9.0", "1.10.0"]);

        let dir = f.store.version_dir(&name, &Version::new("1.0.0").unwrap());
        assert_eq!(fs::read(dir.join(MODEL_FILE)).unwrap(), b"not really onnx");
        assert_eq!(
            f.store.manifest(&name, &Version::new("1.0.0").unwrap()).unwrap(),
            manifest
        );
        assert!(f.store.root().join(".gitignore").is_file());
    }

    #[test]
    fn never_overwrites_a_version() {
        let f = fixture();
        f.store.import(import(&f, "1.0.0")).unwrap();
        let error = f.store.import(import(&f, "1.0.0")).unwrap_err();
        assert!(matches!(error, Error::VersionExists { .. }), "{error}");
    }

    #[test]
    fn checks_expected_hashes_and_leaves_nothing_behind() {
        let f = fixture();
        let wrong = import(&f, "1.0.0").sha256(MODEL_FILE, "0".repeat(64));
        assert!(matches!(f.store.import(wrong), Err(Error::Integrity { .. })));

        let name = ModelName::new("sentiment").unwrap();
        assert!(f.store.versions(&name).unwrap().is_empty());
        let staged: Vec<_> = fs::read_dir(f.store.root().join(STAGING)).unwrap().collect();
        assert!(staged.is_empty(), "staging should be cleaned up");

        let right = import(&f, "1.0.0").sha256(MODEL_FILE, sha256(b"not really onnx").to_uppercase());
        f.store.import(right).unwrap();
    }

    #[test]
    fn refuses_odd_file_names() {
        let f = fixture();
        for name in ["../escape", "sub/dir", ".hidden"] {
            let odd = import(&f, "1.0.0").file(name, &f.model);
            assert!(f.store.import(odd).is_err(), "{name} should be refused");
        }
    }

    #[test]
    fn requires_a_model() {
        let f = fixture();
        let no_model = Import::new(
            ModelName::new("sentiment").unwrap(),
            Version::new("1.0.0").unwrap(),
            Task::Classify,
        )
        .tokenizer(&f.tokenizer);
        assert!(matches!(f.store.import(no_model), Err(Error::Manifest { .. })));
    }

    #[test]
    fn verify_catches_changed_and_missing_files() {
        let f = fixture();
        f.store.import(import(&f, "1.0.0")).unwrap();
        let name = ModelName::new("sentiment").unwrap();
        let version = Version::new("1.0.0").unwrap();
        f.store.verify(&name, &version).unwrap();

        let dir = f.store.version_dir(&name, &version);
        fs::write(dir.join(MODEL_FILE), b"tampered").unwrap();
        let error = f.store.verify(&name, &version).unwrap_err().to_string();
        assert!(error.contains("the manifest records sha256"), "{error}");

        fs::remove_file(dir.join(MODEL_FILE)).unwrap();
        assert!(matches!(f.store.verify(&name, &version), Err(Error::Integrity { .. })));
    }

    #[test]
    fn missing_things_are_empty_or_not_found() {
        let f = fixture();
        assert!(f.store.models().unwrap().is_empty());
        let name = ModelName::new("nope").unwrap();
        assert!(f.store.versions(&name).unwrap().is_empty());
        let version = Version::new("1").unwrap();
        assert!(matches!(
            f.store.manifest(&name, &version),
            Err(Error::VersionNotFound { .. })
        ));
    }
}
