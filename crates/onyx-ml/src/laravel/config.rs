//! Onyx's configuration section (PLAN §8).

use std::path::PathBuf;
use std::time::Duration;

use ::laravel::config::Section;
use ::laravel::config::app::App;

use crate::runtime::{RuntimeSettings, SessionSettings};

/// Onyx's settings, read from the environment. Override fields in `with_config`:
///
/// ```rust,ignore
/// .with_config(|config, _| {
///     config.section_mut::<onyx::laravel::OnyxConfig>().pool = 2;
/// })
/// ```
#[derive(Debug, Clone, Section)]
pub struct OnyxConfig {
    /// The store's root directory. Default: `storage/models`.
    #[env("ONYX_PATH")]
    pub path: Option<String>,
    /// Where activation state lives: `database` (shared by every server) or `filesystem` (per machine).
    #[env("ONYX_REGISTRY", default = "database")]
    pub registry: String,
    /// Threads ONNX Runtime uses inside one run.
    #[env("ONYX_THREADS", default = 2)]
    pub threads: usize,
    /// Sessions per loaded model: how many calls run at the same time. Each is a full copy of the weights.
    #[env("ONYX_POOL", default = 1)]
    pub pool: usize,
    /// Calls that may wait per model when every session is busy.
    #[env("ONYX_QUEUE_DEPTH", default = 64)]
    pub queue_depth: usize,
    /// A call's default time budget in milliseconds, queue wait included.
    #[env("ONYX_TIMEOUT_MS", default = 5000)]
    pub timeout_ms: u64,
    /// Seconds a registry entry is trusted before it is read again: how fast other servers see an activation.
    #[env("ONYX_REFRESH", default = 10)]
    pub refresh_seconds: u64,
    /// Re-hash a version's files before loading it.
    #[env("ONYX_VERIFY", default = true)]
    pub verify: bool,
    /// Models to load at boot, comma-separated. Boot fails if one can't load, so a broken deploy never takes
    /// traffic. Set it only where models run (the web server, queue workers), not for one-off commands.
    #[env("ONYX_EAGER", separator = ",")]
    pub eager: Vec<String>,
}

impl OnyxConfig {
    /// The store's root: `ONYX_PATH`, relative to the app's base path, or `storage/models`.
    pub fn store_path(&self, app: &App) -> PathBuf {
        match &self.path {
            Some(path) => app.base_path.join(path),
            None => app.storage_path("models"),
        }
    }

    /// The runtime settings these values describe.
    pub fn runtime(&self) -> RuntimeSettings {
        RuntimeSettings {
            session: SessionSettings {
                threads: self.threads.max(1),
                spinning: false,
            },
            pool: self.pool.max(1),
            queue_depth: self.queue_depth,
            verify: self.verify,
        }
    }

    /// The default time budget of a call.
    pub fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms)
    }

    /// How long a registry entry is trusted.
    pub fn refresh(&self) -> Duration {
        Duration::from_secs(self.refresh_seconds)
    }
}
