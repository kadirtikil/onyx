//! Onyx for Laravel Rust, in a test application on a temporary SQLite database.

use std::path::{Path, PathBuf};

use laravel::foundation::ApplicationBuilder;
use laravel::testing::prelude::*;
use onyx::laravel::OnyxServiceProvider;
use onyx::store::Import;
use onyx::{Error, ModelName, Onyx, Task, Version};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A test app with its own SQLite file and model store under `dir`.
fn configure(dir: &Path) -> ApplicationBuilder {
    let database = format!("sqlite://{}?mode=rwc", dir.join("database.sqlite").display());
    let models = dir.join("models").display().to_string();
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("DB_CONNECTION", "sqlite"),
            ("DATABASE_URL", database.as_str()),
            ("ONYX_PATH", models.as_str()),
            ("ONYX_REFRESH", "0"),
        ])
        .with_providers(|providers| {
            providers.add(OnyxServiceProvider);
        })
}

async fn migrated(dir: &Path) -> Application {
    let app = configure(dir).create();
    app.command("migrate --force").await.assert_successful();
    app
}

fn sentiment(version: &str, labels: [&str; 3]) -> Import {
    Import::new(
        ModelName::new("sentiment").unwrap(),
        Version::new(version).unwrap(),
        Task::Classify,
    )
    .model(fixture("sentiment.onnx"))
    .tokenizer(fixture("tokenizer.json"))
    .labels(labels)
}

fn v(label: &str) -> Version {
    Version::new(label).unwrap()
}

#[laravel::test]
async fn imports_register_in_the_database_and_run() {
    let dir = tempfile::tempdir().unwrap();
    let app = migrated(dir.path()).await;
    let onyx = app.resolve::<Onyx>().await;
    assert_eq!(onyx.store().root(), dir.path().join("models"));

    onyx.import(sentiment("1.0.0", ["negative", "neutral", "positive"]))
        .await
        .unwrap();
    let verdict = onyx.model("sentiment").classify("great").await.unwrap();
    assert_eq!(verdict.label, "positive");
    assert_eq!(verdict.meta.version, v("1.0.0"));

    let entries = onyx.registry().list().await.unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].active,
        Some(v("1.0.0")),
        "without an activation, the highest version runs"
    );
}

#[laravel::test]
async fn activation_and_rollback_are_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let app = migrated(dir.path()).await;
    let onyx = app.resolve::<Onyx>().await;
    let name = ModelName::new("sentiment").unwrap();
    onyx.import(sentiment("1.0.0", ["negative", "neutral", "positive"]))
        .await
        .unwrap();
    onyx.import(sentiment("2.0.0", ["neg", "mid", "pos"])).await.unwrap();
    assert_eq!(onyx.model("sentiment").classify("great").await.unwrap().label, "pos");

    onyx.activate(&name, &v("1.0.0")).await.unwrap();
    assert_eq!(
        onyx.model("sentiment").classify("great").await.unwrap().label,
        "positive"
    );

    assert_eq!(onyx.rollback(&name).await.unwrap(), v("2.0.0"));
    assert_eq!(onyx.model("sentiment").classify("great").await.unwrap().label, "pos");
    assert!(matches!(onyx.rollback(&name).await, Err(Error::NothingToRollBack(_))));

    let connection = app
        .resolve::<laravel::db::DatabaseManager>()
        .await
        .default_connection()
        .unwrap();
    let activations = laravel::db::query!(connection, "SELECT COUNT(*) FROM onyx_activations")
        .scalar::<i64>()
        .await
        .unwrap();
    assert_eq!(activations, Some(2));
}

#[laravel::test]
async fn unknown_versions_and_disabled_models_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let app = migrated(dir.path()).await;
    let onyx = app.resolve::<Onyx>().await;
    let name = ModelName::new("sentiment").unwrap();
    onyx.import(sentiment("1.0.0", ["negative", "neutral", "positive"]))
        .await
        .unwrap();

    let unknown = onyx.activate(&name, &v("9.9.9")).await.unwrap_err();
    assert!(matches!(unknown, Error::VersionNotFound { .. }), "{unknown}");

    onyx.registry().set_enabled(&name, false).await.unwrap();
    let disabled = onyx.model("sentiment").classify("x").await.unwrap_err();
    assert!(matches!(disabled, Error::ModelDisabled(_)), "{disabled}");

    let missing = onyx
        .registry()
        .set_enabled(&ModelName::new("nope").unwrap(), false)
        .await;
    assert!(matches!(missing, Err(Error::ModelNotFound(_))));
}

#[laravel::test]
async fn boot_installs_the_handle_and_warms_eager_models() {
    let dir = tempfile::tempdir().unwrap();
    let app = migrated(dir.path()).await;
    let onyx = app.resolve::<Onyx>().await;
    onyx.import(sentiment("1.0.0", ["negative", "neutral", "positive"]))
        .await
        .unwrap();
    assert!(onyx::installed().is_some());

    let eager = configure(dir.path()).with_env("ONYX_EAGER", "sentiment").create();
    eager.boot().await.unwrap();
    assert_eq!(eager.resolve::<Onyx>().await.loaded().len(), 1);

    let broken = configure(dir.path()).with_env("ONYX_EAGER", "missing").create();
    let error = broken.boot().await.expect_err("booting should fail").to_string();
    assert!(error.contains("missing"), "{error}");
}

#[laravel::test]
async fn an_unknown_registry_stops_boot() {
    let dir = tempfile::tempdir().unwrap();
    let app = configure(dir.path()).with_env("ONYX_REGISTRY", "redis").create();
    let error = app.boot().await.expect_err("booting should fail").to_string();
    assert!(error.contains("ONYX_REGISTRY"), "{error}");
}
