//! The process-wide handle behind `onyx::model(..)` (PLAN §6.1).
//!
//! An integration (or the app's `main`) installs a handle once at startup; from then on, any code can call
//! `onyx::model("sentiment")` without passing the handle around. Installing again replaces the handle, which tests use
//! to give each test its own store.

use std::sync::{PoisonError, RwLock};

use crate::{ModelCall, Onyx};

static INSTALLED: RwLock<Option<Onyx>> = RwLock::new(None);

/// Makes `onyx` the handle behind [`model`]. Returns the handle it replaces, if any.
pub fn install(onyx: Onyx) -> Option<Onyx> {
    INSTALLED.write().unwrap_or_else(PoisonError::into_inner).replace(onyx)
}

/// The installed handle, if any.
pub fn installed() -> Option<Onyx> {
    INSTALLED.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Removes the installed handle and returns it. Loaded models are freed once no clone of it is left.
pub fn uninstall() -> Option<Onyx> {
    INSTALLED.write().unwrap_or_else(PoisonError::into_inner).take()
}

/// A call to a model through the installed handle. Nothing happens until one of its methods is awaited, and then it
/// fails with [`Error::NotInstalled`](crate::Error::NotInstalled) if no handle was installed.
///
/// ```rust,no_run
/// # async fn handler(body: String) -> onyx::Result<()> {
/// let verdict = onyx::model("sentiment").classify(&body).await?;
/// # Ok(()) }
/// ```
pub fn model(name: impl Into<String>) -> ModelCall {
    match installed() {
        Some(onyx) => onyx.model(name),
        None => ModelCall {
            onyx: None,
            name: name.into(),
            version: None,
            timeout: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    // One test touches the global, so tests running in parallel can't race on it.
    #[tokio::test]
    async fn install_replace_and_uninstall() {
        uninstall();
        let error = model("sentiment").classify("x").await.unwrap_err();
        assert!(matches!(error, Error::NotInstalled), "{error}");

        let dir = tempfile::tempdir().unwrap();
        let first = Onyx::builder().store(dir.path().join("a")).build();
        let second = Onyx::builder().store(dir.path().join("b")).build();
        assert!(install(first).is_none());
        let replaced = install(second).unwrap();
        assert_eq!(replaced.store().root(), dir.path().join("a"));

        let error = model("sentiment").classify("x").await.unwrap_err();
        assert!(matches!(error, Error::ModelNotFound(_)), "{error}");
        assert_eq!(uninstall().unwrap().store().root(), dir.path().join("b"));
        assert!(installed().is_none());
    }
}
