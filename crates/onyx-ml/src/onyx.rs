//! The `Onyx` handle: one store, one registry, and the models loaded from them (PLAN §6).

use std::collections::HashMap;
use std::fmt;
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::OnceCell;

use crate::manifest::MODEL_FILE;
use crate::prediction::Tensor;
use crate::registry::{Entry, Filesystem};
use crate::runtime::{LoadedVersion, RuntimeSettings, inspect};
use crate::store::{DEFAULT_ROOT, Import};
use crate::{Classification, Error, Input, Manifest, Meta, ModelName, Output, Registry, Result, Store, Task, Version};

/// Runs models from a store. Cheap to clone: clones share loaded models.
///
/// ```rust,no_run
/// # async fn run() -> onyx::Result<()> {
/// let onyx = onyx::Onyx::builder().store("models").build();
/// let verdict = onyx.model("sentiment").classify("What a great day").await?;
/// println!("{} ({:.2})", verdict.label, verdict.score);
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct Onyx {
    inner: Arc<Inner>,
}

struct Inner {
    store: Store,
    registry: Arc<dyn Registry>,
    runtime: RuntimeSettings,
    timeout: Duration,
    refresh: Duration,
    /// Registry entries, and when they were read.
    entries: Mutex<HashMap<ModelName, (Entry, Instant)>>,
    /// Loaded (or loading) versions.
    loaded: Mutex<HashMap<(ModelName, Version), Slot>>,
}

struct Slot {
    cell: Arc<OnceCell<Arc<LoadedVersion>>>,
    /// Loaded because a call pinned this version; kept when the active version changes.
    pinned: bool,
}

impl fmt::Debug for Onyx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Onyx")
            .field("store", &self.inner.store.root())
            .field("registry", &self.inner.registry)
            .field("loaded", &self.loaded())
            .finish_non_exhaustive()
    }
}

/// Builds an [`Onyx`].
#[derive(Debug)]
pub struct Builder {
    store: PathBuf,
    registry: Option<Arc<dyn Registry>>,
    runtime: RuntimeSettings,
    timeout: Duration,
    refresh: Duration,
}

impl Builder {
    /// The store's root directory. Default: `models`.
    #[must_use]
    pub fn store(mut self, root: impl Into<PathBuf>) -> Self {
        self.store = root.into();
        self
    }

    /// Where activation state lives. Default: the [`Filesystem`] registry over the store.
    #[must_use]
    pub fn registry(mut self, registry: impl Registry) -> Self {
        self.registry = Some(Arc::new(registry));
        self
    }

    /// How sessions are built and how many calls a model takes at once.
    #[must_use]
    pub fn runtime(mut self, runtime: RuntimeSettings) -> Self {
        self.runtime = runtime;
        self
    }

    /// The default time budget of a call, queue wait included. Default: 5 s.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// How long a registry entry is trusted before it is read again. Changes made through this handle apply at once;
    /// changes made elsewhere (another server, a command) apply within this time. Default: 10 s.
    #[must_use]
    pub fn refresh(mut self, refresh: Duration) -> Self {
        self.refresh = refresh;
        self
    }

    /// Builds the handle. Nothing is loaded until a model is called.
    pub fn build(self) -> Onyx {
        let store = Store::new(self.store);
        let registry = self
            .registry
            .unwrap_or_else(|| Arc::new(Filesystem::new(store.clone())));
        Onyx {
            inner: Arc::new(Inner {
                store,
                registry,
                runtime: self.runtime,
                timeout: self.timeout,
                refresh: self.refresh,
                entries: Mutex::new(HashMap::new()),
                loaded: Mutex::new(HashMap::new()),
            }),
        }
    }
}

impl Onyx {
    /// Starts building a handle.
    pub fn builder() -> Builder {
        Builder {
            store: PathBuf::from(DEFAULT_ROOT),
            registry: None,
            runtime: RuntimeSettings::default(),
            timeout: Duration::from_secs(5),
            refresh: Duration::from_secs(10),
        }
    }

    /// The store models are loaded from.
    pub fn store(&self) -> &Store {
        &self.inner.store
    }

    /// The registry that decides which versions run.
    pub fn registry(&self) -> &dyn Registry {
        self.inner.registry.as_ref()
    }

    /// A call to a model. Nothing happens until one of its methods is awaited.
    pub fn model(&self, name: impl Into<String>) -> ModelCall {
        ModelCall {
            onyx: Some(self.clone()),
            name: name.into(),
            version: None,
            timeout: None,
        }
    }

    /// The versions loaded in this process, sorted.
    pub fn loaded(&self) -> Vec<(ModelName, Version)> {
        let loaded = self.inner.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let mut versions: Vec<_> = loaded
            .iter()
            .filter(|(_, slot)| slot.cell.initialized())
            .map(|(key, _)| key.clone())
            .collect();
        versions.sort();
        versions
    }

    /// Imports a new version into the store and records it in the registry. ONNX Runtime opens the model first, so a
    /// file it can't load never enters the store, and its inputs and outputs are written into the manifest.
    pub async fn import(&self, import: Import) -> Result<Manifest> {
        let store = self.inner.store.clone();
        let manifest = blocking(move || {
            let import = match import.model_source() {
                Some(model) => {
                    crate::runtime::environment(Some(&store))?;
                    let io = inspect(model)?;
                    import.io(io)
                }
                None => import,
            };
            store.import(import)
        })
        .await?;
        self.inner.registry.register(&manifest).await?;
        self.forget(&manifest.name);
        Ok(manifest)
    }

    /// Makes `version` the one that runs. Calls through this handle switch at once; calls already running finish on
    /// the old version.
    pub async fn activate(&self, name: &ModelName, version: &Version) -> Result<()> {
        self.inner.registry.activate(name, version).await?;
        self.forget(name);
        Ok(())
    }

    /// Goes back to the previously active version, and returns it.
    pub async fn rollback(&self, name: &ModelName) -> Result<Version> {
        let version = self.inner.registry.rollback(name).await?;
        self.forget(name);
        Ok(version)
    }

    /// Loads a model's active version now, instead of on its first call.
    pub async fn warm(&self, name: &ModelName) -> Result<Version> {
        let version = self.resolve(name, None).await?;
        self.load(name, &version, false).await?;
        Ok(version)
    }

    /// Drops a model's loaded versions. Calls in flight finish first.
    pub fn unload(&self, name: &ModelName) {
        let mut loaded = self.inner.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        loaded.retain(|(model, _), _| model != name);
    }

    /// Forgets the cached registry entry, so the next call reads it again.
    fn forget(&self, name: &ModelName) {
        let mut entries = self.inner.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.remove(name);
    }

    /// The version a call runs: the pinned one, or the active one.
    async fn resolve(&self, name: &ModelName, pinned: Option<&Version>) -> Result<Version> {
        let cached = {
            let entries = self.inner.entries.lock().unwrap_or_else(PoisonError::into_inner);
            entries
                .get(name)
                .filter(|(_, read)| read.elapsed() < self.inner.refresh)
                .map(|(entry, _)| entry.clone())
        };
        let entry = match cached {
            Some(entry) => entry,
            None => {
                let entry = self
                    .inner
                    .registry
                    .entry(name)
                    .await?
                    .ok_or_else(|| Error::ModelNotFound(name.to_string()))?;
                let mut entries = self.inner.entries.lock().unwrap_or_else(PoisonError::into_inner);
                entries.insert(name.clone(), (entry.clone(), Instant::now()));
                entry
            }
        };
        if !entry.enabled {
            return Err(Error::ModelDisabled(name.to_string()));
        }
        match pinned {
            Some(version) => Ok(version.clone()),
            None => entry.active.ok_or_else(|| Error::NoActiveVersion(name.to_string())),
        }
    }

    /// The loaded version, loading it if needed. Loading the active version unloads the previously active one.
    async fn load(&self, name: &ModelName, version: &Version, pinned: bool) -> Result<Arc<LoadedVersion>> {
        let cell = {
            let mut loaded = self.inner.loaded.lock().unwrap_or_else(PoisonError::into_inner);
            if !pinned {
                // A new active version replaces the old one. Calls holding the old one finish on it.
                loaded
                    .retain(|(model, loaded_version), slot| model != name || loaded_version == version || slot.pinned);
            }
            let slot = loaded.entry((name.clone(), version.clone())).or_insert_with(|| Slot {
                cell: Arc::new(OnceCell::new()),
                pinned,
            });
            Arc::clone(&slot.cell)
        };
        let loaded = cell
            .get_or_try_init(|| {
                let (store, settings) = (self.inner.store.clone(), self.inner.runtime.clone());
                let (name, version) = (name.clone(), version.clone());
                async move {
                    blocking(move || LoadedVersion::load(&store, &name, &version, &settings).map(Arc::new)).await
                }
            })
            .await?;
        Ok(Arc::clone(loaded))
    }

    async fn run(
        &self,
        call: &ModelCall,
        task: Option<Task>,
        inputs: Vec<Input>,
        selected: Option<Vec<String>>,
    ) -> Result<(Vec<Output>, Meta)> {
        let name = ModelName::new(call.name.as_str())?;
        let pinned = call.version.as_deref().map(Version::new).transpose()?;
        let version = self.resolve(&name, pinned.as_ref()).await?;
        let model = self.load(&name, &version, pinned.is_some()).await?;
        let actual = model.manifest().task;
        if let Some(expected) = task
            && expected != actual
        {
            return Err(Error::InvalidInput(format!(
                "model `{name}` is a {actual:?} model, not {expected:?}"
            )));
        }
        model
            .run_selected(inputs, selected, call.timeout.unwrap_or(self.inner.timeout))
            .await
    }
}

/// Runs blocking work (hashing, loading) off the async threads.
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic.into_panic()))
}

/// A result, and where it came from. Derefs to the result.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction<T> {
    pub value: T,
    pub meta: Meta,
}

impl<T> Prediction<T> {
    /// The result without its metadata.
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<T> Deref for Prediction<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

/// One document's relevance, from [`ModelCall::rerank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ranked {
    /// The document's position in the input.
    pub index: usize,
    /// Relevance between 0 and 1.
    pub score: f32,
}

/// A call to one model, built by [`Onyx::model`] or [`crate::model`]. Awaiting one of its methods runs it.
#[derive(Debug, Clone)]
#[must_use = "a model call does nothing until one of its methods is awaited"]
pub struct ModelCall {
    /// `None` when no handle was installed.
    pub(crate) onyx: Option<Onyx>,
    pub(crate) name: String,
    pub(crate) version: Option<String>,
    pub(crate) timeout: Option<Duration>,
}

impl ModelCall {
    /// Runs this version instead of the active one.
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = Some(version.into());
        self
    }

    /// The time budget, queue wait included, instead of the handle's default.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Classifies one text.
    pub async fn classify(self, text: impl Into<String>) -> Result<Prediction<Classification>> {
        let many = self.classify_many([text.into()]).await?;
        Ok(first(many))
    }

    /// Classifies texts in one batch.
    pub async fn classify_many(
        self,
        texts: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Prediction<Vec<Classification>>> {
        let inputs = texts.into_iter().map(|text| Input::Text(text.into())).collect();
        self.task(Task::Classify, inputs, |output| match output {
            Output::Classification(verdict) => Some(verdict),
            _ => None,
        })
        .await
    }

    /// Embeds texts in one batch: one vector per text.
    pub async fn embed(self, texts: impl IntoIterator<Item = impl Into<String>>) -> Result<Prediction<Vec<Vec<f32>>>> {
        let inputs = texts.into_iter().map(|text| Input::Text(text.into())).collect();
        self.task(Task::Embed, inputs, |output| match output {
            Output::Embedding(vector) => Some(vector),
            _ => None,
        })
        .await
    }

    /// Scores documents against a query, most relevant first.
    pub async fn rerank(
        self,
        query: impl Into<String>,
        documents: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Prediction<Vec<Ranked>>> {
        let query = query.into();
        let inputs = documents
            .into_iter()
            .map(|document| Input::Pair(query.clone(), document.into()))
            .collect();
        let mut scores = self
            .task(Task::Rerank, inputs, |output| match output {
                Output::Score(score) => Some(score),
                _ => None,
            })
            .await?;
        let mut ranked: Vec<Ranked> = scores
            .value
            .iter()
            .enumerate()
            .map(|(index, score)| Ranked { index, score: *score })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
        scores.value.clear();
        Ok(Prediction {
            value: ranked,
            meta: scores.meta,
        })
    }

    /// Runs one input, whatever the model's task.
    pub async fn predict(self, input: Input) -> Result<Prediction<Output>> {
        let many = self.predict_many(vec![input]).await?;
        Ok(first(many))
    }

    /// Runs inputs in one batch, whatever the model's task.
    pub async fn predict_many(self, inputs: Vec<Input>) -> Result<Prediction<Vec<Output>>> {
        self.task_any(None, inputs, Some).await
    }

    /// Runs a `raw` model: named tensors in, every output out.
    pub async fn run(self, tensors: Vec<Tensor>) -> Result<Prediction<Vec<Tensor>>> {
        let many = self
            .task(Task::Raw, vec![Input::Tensors(tensors)], |output| match output {
                Output::Tensors(tensors) => Some(tensors),
                _ => None,
            })
            .await?;
        Ok(first(many))
    }

    /// Runs a `raw` model and fetches only the named outputs, in the order given. ONNX Runtime skips the work only
    /// the other outputs need, and they are never read, so an output of a type Onyx can't hold doesn't fail the call.
    ///
    /// ```no_run
    /// # async fn run() -> onyx::Result<()> {
    /// use onyx::Tensor;
    ///
    /// let outputs = onyx::model("detector")
    ///     .run_outputs(vec![Tensor::bool("mask", [1, 3], [true, false, true])], &["logits"])
    ///     .await?;
    /// let logits = outputs[0].as_f32();
    /// # Ok(())
    /// # }
    /// ```
    pub async fn run_outputs(self, tensors: Vec<Tensor>, outputs: &[&str]) -> Result<Prediction<Vec<Tensor>>> {
        let selected = outputs.iter().map(|name| (*name).to_owned()).collect();
        let onyx = self.onyx.clone().ok_or(Error::NotInstalled)?;
        let (outputs, meta) = onyx
            .run(&self, Some(Task::Raw), vec![Input::Tensors(tensors)], Some(selected))
            .await?;
        match outputs.into_iter().next() {
            Some(Output::Tensors(value)) => Ok(Prediction { value, meta }),
            _ => Err(Error::Runtime("the model returned an unexpected output".into())),
        }
    }

    async fn task<T>(
        self,
        task: Task,
        inputs: Vec<Input>,
        pick: impl Fn(Output) -> Option<T>,
    ) -> Result<Prediction<Vec<T>>> {
        self.task_any(Some(task), inputs, pick).await
    }

    async fn task_any<T>(
        self,
        task: Option<Task>,
        inputs: Vec<Input>,
        pick: impl Fn(Output) -> Option<T>,
    ) -> Result<Prediction<Vec<T>>> {
        let onyx = self.onyx.clone().ok_or(Error::NotInstalled)?;
        let (outputs, meta) = onyx.run(&self, task, inputs, None).await?;
        let value = outputs
            .into_iter()
            .map(|output| pick(output).ok_or_else(|| Error::Runtime("the model returned an unexpected output".into())))
            .collect::<Result<_>>()?;
        Ok(Prediction { value, meta })
    }
}

fn first<T>(many: Prediction<Vec<T>>) -> Prediction<T> {
    let Prediction { value, meta } = many;
    let value = value.into_iter().next().expect("one input gives one output");
    Prediction { value, meta }
}

/// The model file an import will read, if one was added.
impl Import {
    pub(crate) fn model_source(&self) -> Option<&std::path::Path> {
        self.file_source(MODEL_FILE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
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

    async fn onyx() -> (tempfile::TempDir, Onyx) {
        let dir = tempfile::tempdir().unwrap();
        let onyx = Onyx::builder().store(dir.path()).build();
        onyx.import(sentiment("1.0.0", ["negative", "neutral", "positive"]))
            .await
            .unwrap();
        (dir, onyx)
    }

    #[tokio::test]
    async fn classifies_through_the_active_version() {
        let (_dir, onyx) = onyx().await;
        let verdict = onyx.model("sentiment").classify("great").await.unwrap();
        assert_eq!(verdict.label, "positive");
        assert_eq!(verdict.meta.version.as_str(), "1.0.0");
        assert_eq!(onyx.loaded().len(), 1);

        let many = onyx.model("sentiment").classify_many(["awful", "okay"]).await.unwrap();
        let labels: Vec<&str> = many.iter().map(|verdict| verdict.label.as_str()).collect();
        assert_eq!(labels, ["negative", "neutral"]);
    }

    #[tokio::test]
    async fn imports_record_inputs_and_outputs() {
        let (_dir, onyx) = onyx().await;
        let manifest = onyx
            .store()
            .manifest(&ModelName::new("sentiment").unwrap(), &Version::new("1.0.0").unwrap())
            .unwrap();
        assert_eq!(manifest.io.unwrap().inputs[0].name, "input_ids");
    }

    #[tokio::test]
    async fn activation_swaps_versions_and_rollback_returns() {
        let (_dir, onyx) = onyx().await;
        // Same weights, renamed labels: tells the versions apart.
        onyx.import(sentiment("2.0.0", ["neg", "mid", "pos"])).await.unwrap();
        let name = ModelName::new("sentiment").unwrap();

        onyx.activate(&name, &Version::new("1.0.0").unwrap()).await.unwrap();
        assert_eq!(
            onyx.model("sentiment").classify("great").await.unwrap().label,
            "positive"
        );

        onyx.activate(&name, &Version::new("2.0.0").unwrap()).await.unwrap();
        assert_eq!(onyx.model("sentiment").classify("great").await.unwrap().label, "pos");
        let loaded: Vec<String> = onyx.loaded().iter().map(|(_, v)| v.to_string()).collect();
        assert_eq!(loaded, ["2.0.0"], "the old active version is unloaded");

        assert_eq!(onyx.rollback(&name).await.unwrap().as_str(), "1.0.0");
        assert_eq!(
            onyx.model("sentiment").classify("great").await.unwrap().label,
            "positive"
        );
    }

    #[tokio::test]
    async fn a_call_can_pin_a_version() {
        let (_dir, onyx) = onyx().await;
        onyx.import(sentiment("2.0.0", ["neg", "mid", "pos"])).await.unwrap();
        let pinned = onyx
            .model("sentiment")
            .version("1.0.0")
            .classify("great")
            .await
            .unwrap();
        assert_eq!(pinned.label, "positive");
        let active = onyx.model("sentiment").classify("great").await.unwrap();
        assert_eq!(active.label, "pos");
        assert_eq!(onyx.loaded().len(), 2, "pinned versions stay loaded");
    }

    #[tokio::test]
    async fn explains_what_is_wrong() {
        let (_dir, onyx) = onyx().await;
        let missing = onyx.model("nope").classify("x").await.unwrap_err();
        assert!(matches!(missing, Error::ModelNotFound(_)), "{missing}");

        let invalid = onyx.model("Bad Name").classify("x").await.unwrap_err();
        assert!(matches!(invalid, Error::InvalidName { .. }), "{invalid}");

        let wrong_task = onyx.model("sentiment").embed(["x"]).await.unwrap_err();
        assert!(wrong_task.to_string().contains("is a Classify model"), "{wrong_task}");

        onyx.registry()
            .set_enabled(&ModelName::new("sentiment").unwrap(), false)
            .await
            .unwrap();
        onyx.forget(&ModelName::new("sentiment").unwrap());
        let disabled = onyx.model("sentiment").classify("x").await.unwrap_err();
        assert!(matches!(disabled, Error::ModelDisabled(_)), "{disabled}");
    }

    #[tokio::test]
    async fn refuses_files_onnx_runtime_cannot_open() {
        let dir = tempfile::tempdir().unwrap();
        let junk = dir.path().join("junk.onnx");
        std::fs::write(&junk, b"not onnx").unwrap();
        let onyx = Onyx::builder().store(dir.path().join("models")).build();
        let import = Import::new(ModelName::new("junk").unwrap(), Version::new("1").unwrap(), Task::Raw).model(&junk);
        assert!(matches!(onyx.import(import).await, Err(Error::Runtime(_))));
        assert!(onyx.store().models().unwrap().is_empty(), "nothing entered the store");
    }

    #[tokio::test]
    async fn tabular_and_raw_models() {
        let dir = tempfile::tempdir().unwrap();
        let onyx = Onyx::builder().store(dir.path()).build();
        for (name, task) in [("scores", Task::Tabular), ("tensors", Task::Raw)] {
            onyx.import(
                Import::new(ModelName::new(name).unwrap(), Version::new("1").unwrap(), task)
                    .model(fixture("tabular.onnx")),
            )
            .await
            .unwrap();
        }
        let row = onyx
            .model("scores")
            .predict(Input::values([0.0, 1.0, 0.0, 0.0]))
            .await
            .unwrap();
        assert_eq!(row.value, Output::Values(vec![0.0, 1.0, 0.5]));

        let tensors = onyx
            .model("tensors")
            .run(vec![Tensor::f32("features", [1, 4], [1.0, 0.0, 0.0, 0.0])])
            .await
            .unwrap();
        assert_eq!(tensors[0].as_f32(), Some(&[1.0, 0.0, 0.5][..]));
    }
}
