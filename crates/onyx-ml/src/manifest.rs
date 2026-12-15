//! `onyx.json`: the manifest that makes a version directory self-describing (PLAN §3.2).
//!
//! ```json
//! {
//!   "schema": 1,
//!   "name": "sentiment",
//!   "version": "1.0.0",
//!   "task": "classify",
//!   "labels": ["negative", "neutral", "positive"],
//!   "files": {
//!     "model.onnx":     { "sha256": "9f2c…", "size": 498765432 },
//!     "tokenizer.json": { "sha256": "be50…", "size": 711661 }
//!   },
//!   "io": { "inputs": [ … ], "outputs": [ … ] },
//!   "text": { "max_length": 512, "pooling": "mean", "normalize": true },
//!   "source": { "kind": "huggingface", "repo": "…", "revision": "<commit>" },
//!   "license": "MIT"
//! }
//! ```
//!
//! Every file in the version directory that Onyx reads is listed under `files` with its sha256. `io` is written by
//! Onyx after ONNX Runtime opens the model; nobody writes it by hand.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Error, ModelName, Result, Version};

/// The manifest's file name inside a version directory.
pub const MANIFEST_FILE: &str = "onyx.json";
/// The model's file name inside a version directory.
pub const MODEL_FILE: &str = "model.onnx";
/// The tokenizer's file name inside a version directory (Hugging Face `tokenizer.json`).
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// The manifest format this version of Onyx writes.
pub const SCHEMA: u32 = 1;

/// A version directory's manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The manifest format. Onyx refuses manifests newer than it understands.
    pub schema: u32,
    pub name: ModelName,
    pub version: Version,
    pub task: Task,
    /// Class labels in output order, for classifiers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    /// Every file Onyx reads from the directory, by file name.
    pub files: BTreeMap<String, FileEntry>,
    /// The model's inputs and outputs, as ONNX Runtime reported them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io: Option<IoSchema>,
    /// Tokenization and pooling, for text models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<TextSettings>,
    /// Where the files came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    /// The model's license, as its source states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
}

/// What a model does. It decides the pre- and post-processing around a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    /// Text in, a label out: softmax over `logits`.
    Classify,
    /// Text in, a vector out: pooled and L2-normalized.
    Embed,
    /// A query and documents in, one relevance score per document: sigmoid over `logits`.
    Rerank,
    /// Numbers in, numbers out: one float input, raw output.
    Tabular,
    /// Named tensors in, named tensors out, untouched.
    Raw,
}

/// A file's recorded identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileEntry {
    /// Lowercase hex sha256 of the contents.
    pub sha256: String,
    /// Size in bytes.
    pub size: u64,
}

/// A model's inputs and outputs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IoSchema {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
}

/// One input or output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorInfo {
    pub name: String,
    /// The element type, for example `float32` or `int64`.
    #[serde(rename = "type")]
    pub dtype: String,
    /// The shape; `-1` is a dynamic dimension.
    pub shape: Vec<i64>,
}

/// Tokenization and pooling for text models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextSettings {
    /// Longest token sequence; longer texts are truncated.
    #[serde(default = "TextSettings::default_max_length")]
    pub max_length: usize,
    /// How an embedder turns per-token vectors into one.
    #[serde(default)]
    pub pooling: Pooling,
    /// L2-normalize embeddings.
    #[serde(default = "TextSettings::default_normalize")]
    pub normalize: bool,
}

impl TextSettings {
    fn default_max_length() -> usize {
        512
    }

    fn default_normalize() -> bool {
        true
    }
}

impl Default for TextSettings {
    fn default() -> Self {
        Self {
            max_length: Self::default_max_length(),
            pooling: Pooling::default(),
            normalize: Self::default_normalize(),
        }
    }
}

/// How an embedder turns its per-token vectors into one vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pooling {
    /// The average of the token vectors, padding excluded (sentence-transformers' default).
    #[default]
    Mean,
    /// The first token's vector, `[CLS]` (bge and many retrieval models).
    Cls,
}

/// Where a version's files came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Source {
    /// A Hugging Face repository at a fixed commit.
    #[serde(rename = "huggingface")]
    HuggingFace { repo: String, revision: String },
    /// A download.
    Url { url: String },
    /// A local directory or file, imported.
    Path { path: String },
}

impl Manifest {
    /// A manifest with no files yet.
    pub fn new(name: ModelName, version: Version, task: Task) -> Self {
        Self {
            schema: SCHEMA,
            name,
            version,
            task,
            labels: Vec::new(),
            files: BTreeMap::new(),
            io: None,
            text: None,
            source: None,
            license: None,
        }
    }

    /// Reads and checks `dir/onyx.json`. The manifest must name the directory it sits in: `{name}/{version}/`.
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join(MANIFEST_FILE);
        let bytes = std::fs::read(&path).map_err(Error::io("couldn't read", &path))?;
        let manifest: Self = serde_json::from_slice(&bytes).map_err(|error| Error::Manifest {
            path: path.clone(),
            reason: error.to_string(),
        })?;
        manifest.check(&path)?;

        let invalid = |reason: String| Error::Manifest {
            path: path.clone(),
            reason,
        };
        let version_dir = dir.file_name().and_then(|name| name.to_str());
        let model_dir = dir.parent().and_then(Path::file_name).and_then(|name| name.to_str());
        if version_dir != Some(manifest.version.as_str()) || model_dir != Some(manifest.name.as_str()) {
            return Err(invalid(format!(
                "it describes `{}/{}` but sits in `{}/{}`",
                manifest.name,
                manifest.version,
                model_dir.unwrap_or("?"),
                version_dir.unwrap_or("?"),
            )));
        }
        Ok(manifest)
    }

    /// Writes `dir/onyx.json`, pretty-printed, after the same checks as [`read`](Self::read).
    pub fn write(&self, dir: &Path) -> Result<()> {
        let path = dir.join(MANIFEST_FILE);
        self.check(&path)?;
        let mut json = serde_json::to_vec_pretty(self).map_err(|error| Error::Manifest {
            path: path.clone(),
            reason: error.to_string(),
        })?;
        json.push(b'\n');
        std::fs::write(&path, json).map_err(Error::io("couldn't write", &path))
    }

    /// The model file's recorded sha256.
    pub fn model_sha256(&self) -> Option<&str> {
        self.files.get(MODEL_FILE).map(|entry| entry.sha256.as_str())
    }

    fn check(&self, path: &Path) -> Result<()> {
        let invalid = |reason: String| Error::Manifest {
            path: path.to_path_buf(),
            reason,
        };
        if self.schema > SCHEMA {
            return Err(invalid(format!(
                "schema {} is newer than this Onyx understands ({SCHEMA}): upgrade Onyx",
                self.schema
            )));
        }
        if !self.files.contains_key(MODEL_FILE) {
            return Err(invalid(format!("`files` doesn't list `{MODEL_FILE}`")));
        }
        for (file, entry) in &self.files {
            if !is_plain_file_name(file) || file == MANIFEST_FILE {
                return Err(invalid(format!(
                    "`files` lists `{file}`: only plain file names inside the version directory are allowed"
                )));
            }
            if entry.sha256.len() != 64 || !entry.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(invalid(format!(
                    "`{file}` has no valid sha256 (64 lowercase hex characters)"
                )));
            }
        }
        Ok(())
    }
}

/// A single path component: no separators, not `.` or `..`, not hidden.
pub(crate) fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', '\0']) && name.len() <= 255
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH: &str = "9f2c0e1f00000000000000000000000000000000000000000000000000000001";

    fn manifest() -> Manifest {
        let mut manifest = Manifest::new(
            ModelName::new("sentiment").unwrap(),
            Version::new("1.0.0").unwrap(),
            Task::Classify,
        );
        manifest.labels = vec!["negative".into(), "positive".into()];
        manifest.files.insert(
            MODEL_FILE.into(),
            FileEntry {
                sha256: HASH.into(),
                size: 42,
            },
        );
        manifest.text = Some(TextSettings::default());
        manifest.source = Some(Source::HuggingFace {
            repo: "org/model".into(),
            revision: "abc123".into(),
        });
        manifest
    }

    fn version_dir(root: &Path) -> std::path::PathBuf {
        let dir = root.join("sentiment").join("1.0.0");
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn round_trips() {
        let root = tempfile::tempdir().unwrap();
        let dir = version_dir(root.path());
        manifest().write(&dir).unwrap();
        assert_eq!(Manifest::read(&dir).unwrap(), manifest());

        let json = std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap();
        assert!(json.contains("\"kind\": \"huggingface\""), "{json}");
        assert!(json.contains("\"task\": \"classify\""), "{json}");
    }

    #[test]
    fn must_sit_in_its_own_directory() {
        let root = tempfile::tempdir().unwrap();
        let wrong = root.path().join("sentiment").join("2.0.0");
        std::fs::create_dir_all(&wrong).unwrap();
        manifest().write(&wrong).unwrap();
        let error = Manifest::read(&wrong).unwrap_err().to_string();
        assert!(error.contains("sits in `sentiment/2.0.0`"), "{error}");
    }

    #[test]
    fn refuses_paths_outside_the_directory() {
        let root = tempfile::tempdir().unwrap();
        let dir = version_dir(root.path());
        for file in ["../model.onnx", "sub/model.onnx", ".hidden", "onyx.json"] {
            let mut manifest = manifest();
            manifest.files.insert(
                file.into(),
                FileEntry {
                    sha256: HASH.into(),
                    size: 1,
                },
            );
            assert!(manifest.write(&dir).is_err(), "{file} should be refused");
        }
    }

    #[test]
    fn requires_the_model_and_valid_hashes() {
        let root = tempfile::tempdir().unwrap();
        let dir = version_dir(root.path());

        let mut missing = manifest();
        missing.files.clear();
        assert!(missing.write(&dir).is_err());

        let mut bad_hash = manifest();
        bad_hash.files.get_mut(MODEL_FILE).unwrap().sha256 = "ABC".into();
        assert!(bad_hash.write(&dir).is_err());
    }

    #[test]
    fn refuses_newer_schemas_and_unknown_fields() {
        let root = tempfile::tempdir().unwrap();
        let dir = version_dir(root.path());
        let mut json = serde_json::to_value(manifest()).unwrap();
        json["schema"] = 2.into();
        std::fs::write(dir.join(MANIFEST_FILE), json.to_string()).unwrap();
        assert!(Manifest::read(&dir).unwrap_err().to_string().contains("upgrade Onyx"));

        json["schema"] = 1.into();
        json["surprise"] = true.into();
        std::fs::write(dir.join(MANIFEST_FILE), json.to_string()).unwrap();
        assert!(Manifest::read(&dir).is_err());
    }
}
