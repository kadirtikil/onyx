//! Onyx for Laravel Rust (the `laravel` feature).
//!
//! Register the provider in `src/app.rs`:
//!
//! ```rust,ignore
//! Application::configure()
//!     .with_providers(|providers| {
//!         providers.add(onyx::laravel::OnyxServiceProvider);
//!     })
//! ```
//!
//! From then on, any handler, job, listener or command can call `onyx::model("sentiment")`, or take
//! `Inject<onyx::Onyx>`. Models live in `storage/models` unless `ONYX_PATH` says otherwise.

mod commands;
mod config;
mod provider;
mod registry;

pub use self::config::OnyxConfig;
pub use self::provider::OnyxServiceProvider;
pub use self::registry::Database;
