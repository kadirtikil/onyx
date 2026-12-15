//! Onyx's errors (PLAN §6.2).

use std::path::PathBuf;

/// Everything that can go wrong in Onyx.
///
/// The variants map to HTTP statuses in the Laravel integration: missing or disabled models are 503, bad input is 422,
/// integrity and runtime failures are 500.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A model name or version label broke the naming rules.
    #[error("`{name}` isn't valid: {rule}")]
    InvalidName { name: String, rule: &'static str },

    /// No model with this name is registered.
    #[error("no model named `{0}` is registered")]
    ModelNotFound(String),

    /// The model exists, but not this version.
    #[error("model `{model}` has no version `{version}`")]
    VersionNotFound { model: String, version: String },

    /// The version is already in the store. Versions never change: import a new version instead.
    #[error("model `{model}` already has a version `{version}`; versions never change, import a new one")]
    VersionExists { model: String, version: String },

    /// The model is registered but no version of it is active.
    #[error("model `{0}` has no active version")]
    NoActiveVersion(String),

    /// A rollback was asked for, but there is no earlier activation to go back to.
    #[error("model `{0}` has no earlier activation to roll back to")]
    NothingToRollBack(String),

    /// The model was switched off in the registry.
    #[error("model `{0}` is disabled")]
    ModelDisabled(String),

    /// A file's contents don't match the sha256 recorded for it, or a required file is missing.
    #[error("integrity check failed for {path}: {reason}")]
    Integrity { path: PathBuf, reason: String },

    /// A manifest couldn't be read or doesn't describe its directory.
    #[error("invalid manifest {path}: {reason}")]
    Manifest { path: PathBuf, reason: String },

    /// A filesystem operation failed.
    #[error("{context} {path}: {source}")]
    Io {
        context: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl Error {
    pub(crate) fn io(context: &'static str, path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> Self {
        let path = path.into();
        move |source| Self::Io { context, path, source }
    }
}

/// Onyx's result type.
pub type Result<T, E = Error> = std::result::Result<T, E>;
