//! The `onyx:*` console commands (PLAN §7).

use std::path::PathBuf;

use ::laravel::console::{Console, command};
use ::laravel::container::Inject;

use crate::prediction::{Input, Output, TensorData};
use crate::registry::Entry;
use crate::store::Import;
use crate::{Error, ModelName, Onyx, Task, Version};

fn active(entry: &Entry) -> String {
    entry.active.as_ref().map_or_else(|| "-".to_owned(), Version::to_string)
}

/// List the models in the registry, their active version and whether they are on.
#[command("onyx:list")]
pub async fn list(console: &mut Console, onyx: Inject<Onyx>) -> ::laravel::Result<()> {
    let entries = onyx.registry().list().await?;
    if entries.is_empty() {
        console.info("No models yet. Add one with `onyx:import`.");
        return Ok(());
    }
    let loaded = onyx.loaded();
    let rows = entries.iter().map(|entry| {
        let versions = onyx.store().versions(&entry.name).map(|v| v.len()).unwrap_or(0);
        let in_memory = loaded.iter().any(|(name, _)| name == &entry.name);
        [
            entry.name.to_string(),
            active(entry),
            versions.to_string(),
            if entry.enabled { "yes" } else { "no" }.to_owned(),
            if in_memory { "yes" } else { "no" }.to_owned(),
        ]
    });
    console.table(
        ["Model", "Active", "Versions", "Enabled", "Loaded"],
        rows.collect::<Vec<_>>(),
    );
    Ok(())
}

/// Show a model's versions and the active version's manifest.
#[command("onyx:show")]
pub async fn show(
    /// The model's name.
    name: String,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let name = ModelName::new(name)?;
    let entry = onyx
        .registry()
        .entry(&name)
        .await?
        .ok_or_else(|| Error::ModelNotFound(name.to_string()))?;
    let rows = onyx.store().versions(&name)?.into_iter().map(|version| {
        let manifest = onyx.store().manifest(&name, &version);
        let (task, sha256) = match &manifest {
            Ok(manifest) => (
                format!("{:?}", manifest.task).to_lowercase(),
                manifest
                    .model_sha256()
                    .map(|sha| sha[..12].to_owned())
                    .unwrap_or_default(),
            ),
            Err(error) => ("unreadable".to_owned(), error.to_string()),
        };
        let marker = if entry.active.as_ref() == Some(&version) {
            "*"
        } else {
            ""
        };
        [format!("{version}{marker}"), task, sha256]
    });
    console.table(["Version", "Task", "sha256"], rows.collect::<Vec<_>>());
    if let Some(version) = &entry.active {
        let manifest = onyx.store().manifest(&name, version)?;
        if !manifest.labels.is_empty() {
            console.line(format!("Labels: {}", manifest.labels.join(", ")));
        }
    }
    if !entry.enabled {
        console.warn(format!(
            "`{name}` is disabled. Turn it back on with `onyx:enable {name}`."
        ));
    }
    Ok(())
}

/// Copy an ONNX model into the store and register it.
#[command("onyx:import")]
#[allow(clippy::too_many_arguments)]
pub async fn import(
    /// Path to the `.onnx` file.
    path: PathBuf,
    /// The model's name, such as `sentiment`.
    #[arg(long)]
    name: String,
    /// The version label, such as `1.0.0`.
    #[arg(long)]
    version: String,
    /// What the model does: classify, embed, rerank, tabular or raw.
    #[arg(long)]
    task: String,
    /// Path to a Hugging Face `tokenizer.json`, for text models.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Class labels in output order, comma-separated.
    #[arg(long, value_delimiter = ',')]
    labels: Vec<String>,
    /// The model file's expected sha256; the import fails if it differs.
    #[arg(long)]
    sha256: Option<String>,
    /// Make this the active version right away.
    #[arg(long)]
    activate: bool,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let task: Task = serde_json::from_value(serde_json::Value::String(task.to_lowercase())).map_err(|_| {
        Error::InvalidInput(format!(
            "unknown task `{task}`: use classify, embed, rerank, tabular or raw"
        ))
    })?;
    let (name, version) = (ModelName::new(name)?, Version::new(version)?);
    let mut import = Import::new(name.clone(), version.clone(), task).model(path);
    if let Some(tokenizer) = tokenizer {
        import = import.tokenizer(tokenizer);
    }
    if !labels.is_empty() {
        import = import.labels(labels.into_iter().map(|label| label.trim().to_owned()));
    }
    if let Some(sha256) = sha256 {
        import = import.sha256(crate::manifest::MODEL_FILE, sha256);
    }
    let manifest = onyx.import(import).await?;
    console.success(format!(
        "Imported `{name}` {version} ({}).",
        manifest.model_sha256().unwrap_or_default()
    ));
    if activate {
        onyx.activate(&name, &version).await?;
        console.success(format!("`{name}` now runs {version}."));
    }
    Ok(())
}

/// Register every version found in the store, for models copied in by a deploy rather than imported.
#[command("onyx:sync")]
pub async fn sync(console: &mut Console, onyx: Inject<Onyx>) -> ::laravel::Result<()> {
    let mut count = 0;
    for name in onyx.store().models()? {
        for version in onyx.store().versions(&name)? {
            let manifest = onyx.store().manifest(&name, &version)?;
            onyx.registry().register(&manifest).await?;
            count += 1;
        }
    }
    console.success(format!(
        "Registered {count} version(s) from {}.",
        onyx.store().root().display()
    ));
    Ok(())
}

/// Make a version the one that runs. Servers pick it up within ONYX_REFRESH seconds.
#[command("onyx:activate")]
pub async fn activate(
    /// The model's name.
    name: String,
    /// The version to run.
    version: String,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let (name, version) = (ModelName::new(name)?, Version::new(version)?);
    onyx.activate(&name, &version).await?;
    console.success(format!("`{name}` now runs {version}."));
    Ok(())
}

/// Go back to the version that was active before the last activation.
#[command("onyx:rollback")]
pub async fn rollback(
    /// The model's name.
    name: String,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let name = ModelName::new(name)?;
    let version = onyx.rollback(&name).await?;
    console.success(format!("`{name}` rolled back to {version}."));
    Ok(())
}

/// Let calls reach a model again.
#[command("onyx:enable")]
pub async fn enable(
    /// The model's name.
    name: String,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let name = ModelName::new(name)?;
    onyx.registry().set_enabled(&name, true).await?;
    console.success(format!("`{name}` is enabled."));
    Ok(())
}

/// Refuse calls to a model (they fail with 503) without removing it.
#[command("onyx:disable")]
pub async fn disable(
    /// The model's name.
    name: String,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let name = ModelName::new(name)?;
    onyx.registry().set_enabled(&name, false).await?;
    onyx.unload(&name);
    console.success(format!("`{name}` is disabled."));
    Ok(())
}

/// Re-hash a model's files against its manifest. Exits with 1 if any version fails.
#[command("onyx:verify")]
pub async fn verify(
    /// The model to check. Default: every model.
    name: Option<String>,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<u8> {
    let names = match name {
        Some(name) => vec![ModelName::new(name)?],
        None => onyx.store().models()?,
    };
    let mut failed = 0;
    for name in names {
        for version in onyx.store().versions(&name)? {
            match onyx.store().verify(&name, &version) {
                Ok(_) => console.success(format!("`{name}` {version}")),
                Err(error) => {
                    failed += 1;
                    console.error(format!("`{name}` {version}: {error}"));
                }
            }
        }
    }
    Ok(u8::from(failed > 0))
}

/// Download Microsoft's ONNX Runtime 1.31.0 into the store, checked against its pinned sha256.
#[command("onyx:runtime")]
pub async fn runtime(console: &mut Console, onyx: Inject<Onyx>) -> ::laravel::Result<()> {
    let store = onyx.store().clone();
    let library = tokio::task::spawn_blocking(move || crate::runtime::install_runtime(&store))
        .await
        .map_err(|error| Error::Runtime(format!("the install stopped: {error}")))??;
    console.success(format!(
        "ONNX Runtime {} is installed: {}",
        crate::runtime::ONNX_RUNTIME_VERSION,
        library.display()
    ));
    if let Some(path) = std::env::var_os(crate::runtime::RUNTIME_PATH_ENV).filter(|path| !path.is_empty()) {
        console.warn(format!(
            "{} is set, so Onyx loads {} instead.",
            crate::runtime::RUNTIME_PATH_ENV,
            PathBuf::from(path).display()
        ));
    }
    Ok(())
}

/// Load a model's active version now, so the first call doesn't pay for it.
#[command("onyx:warm")]
pub async fn warm(
    /// The models to load.
    #[arg(required = true)]
    names: Vec<String>,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    for name in names {
        let name = ModelName::new(name)?;
        let version = onyx.warm(&name).await?;
        console.success(format!("Loaded `{name}` {version}."));
    }
    Ok(())
}

/// Run a model once and print the result: a quick check after an import or activation.
#[command("onyx:predict")]
pub async fn predict(
    /// The model's name.
    name: String,
    /// The text to run, for text models.
    input: Option<String>,
    /// Comma-separated numbers, for tabular models.
    #[arg(long, value_delimiter = ',', allow_negative_numbers = true)]
    values: Vec<f32>,
    /// Run this version instead of the active one.
    #[arg(long)]
    version: Option<String>,
    console: &mut Console,
    onyx: Inject<Onyx>,
) -> ::laravel::Result<()> {
    let input = match (input, values.is_empty()) {
        (Some(text), true) => Input::Text(text),
        (None, false) => Input::values(values),
        _ => return Err(Error::InvalidInput("pass either text or --values".to_owned()).into()),
    };
    let mut call = onyx.model(name);
    if let Some(version) = version {
        call = call.version(version);
    }
    let prediction = call.predict(input).await?;
    match &prediction.value {
        Output::Classification(classification) => {
            let rows = classification
                .scores
                .iter()
                .map(|(label, score)| [label.clone(), format!("{score:.4}")]);
            console.table(["Label", "Score"], rows.collect::<Vec<_>>());
        }
        Output::Embedding(vector) => console.line(format!("{} dimensions: {}", vector.len(), preview(vector))),
        Output::Score(score) => console.line(format!("{score:.4}")),
        Output::Values(values) => console.line(preview(values)),
        Output::Tensors(tensors) => {
            for tensor in tensors {
                let data = match &tensor.data {
                    TensorData::Float32(values) => preview(values),
                    TensorData::Int64(values) => format!("{values:?}"),
                    TensorData::Int32(values) => format!("{values:?}"),
                    TensorData::Uint8(values) => format!("{values:?}"),
                    TensorData::Bool(values) => format!("{values:?}"),
                };
                console.line(format!("{} {:?}: {data}", tensor.name, tensor.shape));
            }
        }
    }
    let meta = &prediction.meta;
    console.info(format!(
        "{} {} in {:.1} ms (queued {:.1} ms)",
        meta.model,
        meta.version,
        meta.duration.as_secs_f64() * 1000.0,
        meta.queued.as_secs_f64() * 1000.0
    ));
    Ok(())
}

fn preview(values: &[f32]) -> String {
    let shown: Vec<String> = values.iter().take(8).map(|value| format!("{value:.4}")).collect();
    let more = if values.len() > 8 { ", …" } else { "" };
    format!("[{}{more}]", shown.join(", "))
}
