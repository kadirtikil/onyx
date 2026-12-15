//! The `database` registry: activation state in the app's database, shared by every server (PLAN §4.3).
//!
//! | Table | Holds |
//! |---|---|
//! | `onyx_models` | One row per model: the active version (NULL: the highest registered one) and whether it's on |
//! | `onyx_model_versions` | One row per registered version, with its manifest |
//! | `onyx_activations` | Every activation and rollback, oldest first: the audit trail, and the stack `rollback` pops |
//!
//! The provider registers the migrations; run `migrate` once after installing.
//!
//! The registry holds its own connection handle, so model calls work from any task, not only inside a request or a
//! command.

use ::laravel::db;

use crate::registry::{BoxFuture, Entry, Registry};
use crate::{Error, Manifest, ModelName, Result, Version};

/// The `database` registry.
#[derive(Debug, Clone)]
pub struct Database {
    connection: db::Connection,
}

#[derive(db::FromRow)]
struct ModelRow {
    active_version: Option<String>,
    enabled: bool,
}

#[derive(db::FromRow)]
struct ActivationRow {
    kind: String,
    from_version: Option<String>,
    to_version: String,
}

const ACTIVATE: &str = "activate";
const ROLLBACK: &str = "rollback";

fn backend(error: ::laravel::Error) -> Error {
    Error::Registry(error.to_string())
}

impl Database {
    /// A registry on this connection. The provider uses the app's default connection.
    pub fn new(connection: db::Connection) -> Self {
        Self { connection }
    }

    /// Every registered version of a model, oldest first.
    pub async fn versions(&self, name: &ModelName) -> Result<Vec<Version>> {
        let model = name.as_str();
        let labels: Vec<String> = db::query!(
            self.connection,
            "SELECT version FROM onyx_model_versions WHERE model = {model}"
        )
        .select_as()
        .await
        .map_err(backend)?;
        let mut versions = labels.into_iter().map(Version::new).collect::<Result<Vec<_>>>()?;
        versions.sort();
        Ok(versions)
    }

    async fn entry_of(&self, name: &ModelName) -> Result<Option<Entry>> {
        let model = name.as_str();
        let row: Option<ModelRow> = db::query!(
            self.connection,
            "SELECT active_version, enabled FROM onyx_models WHERE name = {model}"
        )
        .select_one_as()
        .await
        .map_err(backend)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let active = match row.active_version {
            Some(label) => Some(Version::new(label)?),
            None => self.versions(name).await?.pop(),
        };
        Ok(Some(Entry {
            name: name.clone(),
            active,
            enabled: row.enabled,
        }))
    }

    async fn known(&self, name: &ModelName) -> Result<Entry> {
        self.entry_of(name)
            .await?
            .ok_or_else(|| Error::ModelNotFound(name.to_string()))
    }

    /// Points the model at `to` and records why, in one transaction.
    async fn switch(&self, name: &ModelName, kind: &str, from: Option<&Version>, to: &Version) -> Result<()> {
        let (model, kind) = (name.as_str(), kind);
        let from = from.map(Version::as_str);
        let to = to.as_str();
        self.connection
            .transaction(async |tx| {
                db::query!(
                    tx,
                    "UPDATE onyx_models SET active_version = {to}, updated_at = CURRENT_TIMESTAMP WHERE name = {model}"
                )
                .update()
                .await?;
                db::query!(
                    tx,
                    "INSERT INTO onyx_activations (model, kind, from_version, to_version) \
                 VALUES ({model}, {kind}, {from}, {to})"
                )
                .insert()
                .await?;
                Ok(())
            })
            .await
            .map_err(backend)
    }

    /// Earlier active versions, most recent last, replayed from the activation log.
    async fn history(&self, name: &ModelName) -> Result<Vec<String>> {
        let model = name.as_str();
        let rows: Vec<ActivationRow> = db::query!(
            self.connection,
            "SELECT kind, from_version, to_version FROM onyx_activations WHERE model = {model} ORDER BY id"
        )
        .select_as()
        .await
        .map_err(backend)?;
        let mut stack: Vec<String> = Vec::new();
        for row in rows {
            if row.kind == ROLLBACK {
                // A rollback popped every entry up to the one it went back to.
                while let Some(popped) = stack.pop() {
                    if popped == row.to_version {
                        break;
                    }
                }
            } else if let Some(from) = row.from_version
                && from != row.to_version
            {
                stack.push(from);
            }
        }
        Ok(stack)
    }
}

impl Registry for Database {
    fn list(&self) -> BoxFuture<'_, Result<Vec<Entry>>> {
        Box::pin(async move {
            let names: Vec<String> = db::query!(self.connection, "SELECT name FROM onyx_models ORDER BY name")
                .select_as()
                .await
                .map_err(backend)?;
            let mut entries = Vec::with_capacity(names.len());
            for name in names {
                entries.extend(self.entry_of(&ModelName::new(name)?).await?);
            }
            Ok(entries)
        })
    }

    fn entry<'a>(&'a self, name: &'a ModelName) -> BoxFuture<'a, Result<Option<Entry>>> {
        Box::pin(self.entry_of(name))
    }

    fn register<'a>(&'a self, manifest: &'a Manifest) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let (model, version) = (manifest.name.as_str(), manifest.version.as_str());
            let task = serde_json::to_value(manifest.task)
                .ok()
                .and_then(|task| task.as_str().map(str::to_owned))
                .unwrap_or_default();
            let sha256 = manifest.model_sha256().unwrap_or_default();
            let size = manifest
                .files
                .values()
                .map(|file| i64::try_from(file.size).unwrap_or(i64::MAX))
                .fold(0_i64, i64::saturating_add);
            let json = serde_json::to_string(manifest).map_err(|error| Error::Registry(error.to_string()))?;
            self.connection
                .transaction(async |tx| {
                    let known = db::query!(tx, "SELECT COUNT(*) FROM onyx_models WHERE name = {model}")
                        .scalar::<i64>()
                        .await?
                        .unwrap_or(0);
                    if known == 0 {
                        db::query!(tx, "INSERT INTO onyx_models (name) VALUES ({model})")
                            .insert()
                            .await?;
                    }
                    let registered = db::query!(
                        tx,
                        "SELECT COUNT(*) FROM onyx_model_versions WHERE model = {model} AND version = {version}"
                    )
                    .scalar::<i64>()
                    .await?
                    .unwrap_or(0);
                    if registered == 0 {
                        db::query!(
                            tx,
                            "INSERT INTO onyx_model_versions (model, version, task, sha256, size, manifest) \
                         VALUES ({model}, {version}, {task}, {sha256}, {size}, {json})"
                        )
                        .insert()
                        .await?;
                    }
                    Ok(())
                })
                .await
                .map_err(backend)
        })
    }

    fn activate<'a>(&'a self, name: &'a ModelName, version: &'a Version) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let current = self.known(name).await?;
            if !self.versions(name).await?.contains(version) {
                return Err(Error::VersionNotFound {
                    model: name.to_string(),
                    version: version.to_string(),
                });
            }
            let model = name.as_str();
            let pinned = db::query!(
                self.connection,
                "SELECT active_version FROM onyx_models WHERE name = {model}"
            )
            .scalar::<Option<String>>()
            .await
            .map_err(backend)?
            .flatten();
            if pinned.as_deref() == Some(version.as_str()) {
                return Ok(());
            }
            self.switch(name, ACTIVATE, current.active.as_ref(), version).await?;
            tracing::info!(target: "onyx", model = %name, version = %version, "activated");
            Ok(())
        })
    }

    fn rollback<'a>(&'a self, name: &'a ModelName) -> BoxFuture<'a, Result<Version>> {
        Box::pin(async move {
            let current = self.known(name).await?;
            let versions = self.versions(name).await?;
            let mut history = self.history(name).await?;
            // Skip earlier versions that are no longer registered.
            let previous = loop {
                match history.pop() {
                    Some(label) => {
                        let version = Version::new(label)?;
                        if versions.contains(&version) {
                            break version;
                        }
                    }
                    None => return Err(Error::NothingToRollBack(name.to_string())),
                }
            };
            self.switch(name, ROLLBACK, current.active.as_ref(), &previous).await?;
            tracing::info!(target: "onyx", model = %name, version = %previous, "rolled back");
            Ok(previous)
        })
    }

    fn set_enabled<'a>(&'a self, name: &'a ModelName, enabled: bool) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let model = name.as_str();
            let updated = db::query!(
                self.connection,
                "UPDATE onyx_models SET enabled = {enabled}, updated_at = CURRENT_TIMESTAMP WHERE name = {model}"
            )
            .update()
            .await
            .map_err(backend)?;
            if updated == 0 {
                return Err(Error::ModelNotFound(name.to_string()));
            }
            Ok(())
        })
    }
}
