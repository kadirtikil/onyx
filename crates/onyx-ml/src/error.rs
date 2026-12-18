//! Onyx's errors (PLAN §6.2).

use std::path::PathBuf;

/// Everything that can go wrong in Onyx.
///
/// The variants map to HTTP statuses in the Laravel integration: missing or disabled models are 503, bad input is 422,
/// integrity and runtime failures are 500.
#[derive(Debug, thiserror::Error)]
#[cfg_attr(feature = "laravel", derive(::laravel::errors::Status))]
#[non_exhaustive]
pub enum Error {
    /// A model name or version label broke the naming rules.
    #[error("`{name}` isn't valid: {rule}")]
    InvalidName { name: String, rule: &'static str },

    /// No model with this name is registered.
    #[error("no model named `{0}` is registered")]
    #[cfg_attr(feature = "laravel", status(503))]
    ModelNotFound(String),

    /// The model exists, but not this version.
    #[error("model `{model}` has no version `{version}`")]
    VersionNotFound { model: String, version: String },

    /// The version is already in the store. Versions never change: import a new version instead.
    #[error("model `{model}` already has a version `{version}`; versions never change, import a new one")]
    VersionExists { model: String, version: String },

    /// The model is registered but no version of it is active.
    #[error("model `{0}` has no active version")]
    #[cfg_attr(feature = "laravel", status(503))]
    NoActiveVersion(String),

    /// A rollback was asked for, but there is no earlier activation to go back to.
    #[error("model `{0}` has no earlier activation to roll back to")]
    NothingToRollBack(String),

    /// The model was switched off in the registry.
    #[error("model `{0}` is disabled")]
    #[cfg_attr(feature = "laravel", status(503))]
    ModelDisabled(String),

    /// A file's contents don't match the sha256 recorded for it, or a required file is missing.
    #[error("integrity check failed for {path}: {reason}")]
    Integrity { path: PathBuf, reason: String },

    /// A manifest couldn't be read or doesn't describe its directory.
    #[error("invalid manifest {path}: {reason}")]
    Manifest { path: PathBuf, reason: String },

    /// Every session of the model is busy and its queue is full. Try again shortly.
    #[error("model `{0}` is overloaded: its queue is full")]
    #[cfg_attr(feature = "laravel", status(503))]
    Overloaded(String),

    /// The call didn't finish within its time budget (queue wait included).
    #[error("model `{0}` timed out")]
    #[cfg_attr(feature = "laravel", status(504))]
    TimedOut(String),

    /// The input doesn't fit the model: wrong kind, wrong size, empty.
    #[error("invalid input: {0}")]
    #[cfg_attr(feature = "laravel", status(422))]
    InvalidInput(String),

    /// ONNX Runtime refused to load or run the model.
    #[error("{0}")]
    Runtime(String),

    /// The ONNX Runtime library isn't where Onyx looks for it.
    #[error("ONNX Runtime {version} isn't installed: there is no library at {path}; {hint}", version = crate::runtime::ONNX_RUNTIME_VERSION, path = path.display())]
    RuntimeNotInstalled { path: PathBuf, hint: String },

    /// `onyx::model(..)` was called before a handle was installed with `onyx::install(..)`.
    #[error("no Onyx handle is installed: call `onyx::install(onyx)` at startup, or use `onyx.model(..)`")]
    #[cfg_attr(feature = "laravel", status(500))]
    NotInstalled,

    /// The registry's backend (a database, for example) failed.
    #[error("the model registry failed: {0}")]
    Registry(String),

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
