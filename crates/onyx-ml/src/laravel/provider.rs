//! `OnyxServiceProvider`: wires Onyx into a Laravel Rust application.

use ::laravel::config::{Config, Env};
use ::laravel::container::{Container, Registrar};
use ::laravel::foundation::ServiceProvider;

use super::{Database, OnyxConfig};
use crate::registry::Filesystem;
use crate::{ModelName, Onyx, Store};

::laravel::db::migrations!(fn migrations = "database/migrations");

/// Registers the `Onyx` service and installs it behind `onyx::model(..)` at boot.
#[derive(Debug, Clone, Copy, Default)]
pub struct OnyxServiceProvider;

impl ServiceProvider for OnyxServiceProvider {
    fn config(&self, config: &mut Config, env: &Env) {
        config.discover(env!("CARGO_CRATE_NAME"), env);
    }

    fn register(&self, app: &mut Registrar) {
        app.migrations().add(migrations());
        app.discover(env!("CARGO_CRATE_NAME"));
        app.singleton(async |app| {
            let config = app.config();
            let onyx = config.section::<OnyxConfig>();
            let registry = match onyx.registry.as_str() {
                "database" => {
                    let manager = app.resolve::<::laravel::db::DatabaseManager>().await?;
                    Some(Database::new(manager.default_connection()?))
                }
                _ => None,
            };
            build(onyx, &config.app, registry)
        });
    }

    async fn boot(&self, app: &Container) -> ::laravel::Result<()> {
        let onyx = app.resolve::<Onyx>().await?;
        crate::install(Onyx::clone(&onyx));

        let config = app.config().section::<OnyxConfig>();
        for name in config
            .eager
            .iter()
            .map(|name| name.trim())
            .filter(|name| !name.is_empty())
        {
            let version = onyx.warm(&ModelName::new(name)?).await?;
            tracing::info!(target: "onyx", model = name, %version, "warmed at boot");
        }
        Ok(())
    }
}

/// Builds the handle the configuration describes.
fn build(
    config: &OnyxConfig,
    app: &::laravel::config::app::App,
    database: Option<Database>,
) -> ::laravel::Result<Onyx> {
    let store = Store::new(config.store_path(app));
    let builder = Onyx::builder()
        .store(store.root())
        .runtime(config.runtime())
        .timeout(config.timeout())
        .refresh(config.refresh());
    let builder = match config.registry.as_str() {
        "database" => builder.registry(database.expect("built above for `database`")),
        "filesystem" => builder.registry(Filesystem::new(store)),
        other => {
            return Err(::laravel::abort_with(
                500,
                format!("ONYX_REGISTRY is `{other}`; it must be `database` or `filesystem`"),
            ));
        }
    };
    Ok(builder.build())
}
