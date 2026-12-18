//! One model version, ready to run: how to open its sessions, feed them and read their outputs.
//!
//! What kind of model it is comes from its inputs, as ONNX Runtime reports them:
//!
//! - an `input_ids` input: a **text** model, fed through `tokenizer.json`. `attention_mask` and `token_type_ids` are fed
//!   when the model declares them;
//! - a `raw` task: named tensors in, every output out, untouched;
//! - otherwise exactly one float input: a **values** model (tabular).
//!
//! The task decides the post-processing: softmax for `classify`, pooling and normalization for `embed`, a sigmoid for
//! `rerank`, the raw row for `tabular`.

use std::fmt;
use std::path::Path;

use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::{OutputSelector, RunOptions, Session};
use ort::value::{DynValue, Tensor as OrtTensor, TensorElementType, ValueType};
use tokenizers::{Tokenizer, TruncationParams};

use super::SessionSettings;
use super::processing::{bucket, classify, mean_pool, normalize, sigmoid};
use crate::manifest::{IoSchema, MODEL_FILE, Pooling, TOKENIZER_FILE, TensorInfo, TextSettings};
use crate::prediction::{Tensor, TensorData};
use crate::{Error, Input, Manifest, Output, Result, Task};

/// Opens a session on a model file, on the CPU, with every graph optimization ONNX Runtime has. Dynamically quantized
/// int8 models depend on the extended fusions: without them they return wrong numbers.
pub(crate) fn open_session(path: &Path, settings: &SessionSettings) -> Result<Session> {
    let environment = super::environment(None)?;
    let failed = |error: &dyn fmt::Display| Error::Runtime(format!("couldn't set up a session: {error}"));
    let mut builder = Session::builder(&environment).map_err(|error| failed(&error))?;
    builder = builder
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|error| failed(&error))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|error| failed(&error))?
        .with_intra_threads(settings.threads.max(1))
        .map_err(|error| failed(&error))?
        .with_inter_threads(1)
        .map_err(|error| failed(&error))?
        .with_intra_op_spinning(settings.spinning)
        .map_err(|error| failed(&error))?
        .with_inter_op_spinning(settings.spinning)
        .map_err(|error| failed(&error))?;
    builder
        .commit_from_file(path)
        .map_err(|error| Error::Runtime(format!("ONNX Runtime rejected {}: {error}", path.display())))
}

/// The model's inputs and outputs, for the manifest.
pub(crate) fn describe(session: &Session) -> IoSchema {
    let describe = |name: &str, dtype: &ValueType| TensorInfo {
        name: name.to_owned(),
        dtype: dtype
            .tensor_type()
            .map_or_else(|| "non-tensor".to_owned(), element_name),
        shape: dtype.tensor_shape().map(|shape| shape.to_vec()).unwrap_or_default(),
    };
    IoSchema {
        inputs: session
            .inputs()
            .iter()
            .map(|input| describe(input.name(), input.dtype()))
            .collect(),
        outputs: session
            .outputs()
            .iter()
            .map(|output| describe(output.name(), output.dtype()))
            .collect(),
    }
}

fn element_name(element: TensorElementType) -> String {
    match element {
        TensorElementType::Float32 => "float32".to_owned(),
        TensorElementType::Float16 => "float16".to_owned(),
        TensorElementType::Int64 => "int64".to_owned(),
        TensorElementType::Int32 => "int32".to_owned(),
        TensorElementType::Bool => "bool".to_owned(),
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

enum Kind {
    Text {
        tokenizer: Box<Tokenizer>,
        pad: i64,
        mask: bool,
        types: bool,
    },
    Values {
        input: String,
        width: Option<usize>,
    },
    Raw,
}

/// How to feed one model version and read its results. Shared by every session of the version.
pub(crate) struct Plan {
    kind: Kind,
    task: Task,
    labels: Vec<String>,
    text: TextSettings,
    /// The output to read; every output for `raw`.
    output: String,
}

impl fmt::Debug for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            Kind::Text { .. } => "text",
            Kind::Values { .. } => "values",
            Kind::Raw => "raw",
        };
        f.debug_struct("Plan")
            .field("kind", &kind)
            .field("task", &self.task)
            .field("output", &self.output)
            .finish_non_exhaustive()
    }
}

/// The rows fed to the model, and what post-processing needs to know about them.
struct Feed {
    inputs: Vec<(String, DynValue)>,
    rows: usize,
    sequence: usize,
    mask: Vec<i64>,
}

fn tensor<T: ort::value::PrimitiveTensorElementType + Clone + fmt::Debug + 'static>(
    shape: Vec<usize>,
    data: Vec<T>,
) -> Result<DynValue> {
    OrtTensor::from_array((shape, data))
        .map(OrtTensor::into_dyn)
        .map_err(|error| Error::InvalidInput(format!("couldn't build an input tensor: {error}")))
}

impl Plan {
    /// Works out how to run the version in `dir`, from its manifest and an opened session.
    pub(crate) fn new(manifest: &Manifest, dir: &Path, session: &Session) -> Result<Self> {
        let inputs: Vec<String> = session.inputs().iter().map(|input| input.name().to_owned()).collect();
        let outputs: Vec<String> = session
            .outputs()
            .iter()
            .map(|output| output.name().to_owned())
            .collect();
        let refuse = |reason: String| Error::Runtime(format!("{} {}: {reason}", manifest.name, manifest.version));
        let text = manifest.text.clone().unwrap_or_default();

        let kind = if manifest.task == Task::Raw {
            Kind::Raw
        } else if inputs.iter().any(|input| input == "input_ids") {
            if !manifest.files.contains_key(TOKENIZER_FILE) {
                return Err(refuse(format!(
                    "it takes `input_ids`, so it needs a `{TOKENIZER_FILE}`; import one with the model"
                )));
            }
            let path = dir.join(TOKENIZER_FILE);
            let mut tokenizer = Tokenizer::from_file(&path)
                .map_err(|error| refuse(format!("couldn't load {}: {error}", path.display())))?;
            let pad = tokenizer
                .get_padding()
                .map(|padding| padding.pad_id)
                .or_else(|| {
                    ["[PAD]", "<pad>", "<|endoftext|>"]
                        .iter()
                        .find_map(|token| tokenizer.token_to_id(token))
                })
                .unwrap_or(0);
            // Many exported tokenizers carry their own padding and truncation. Padding to a fixed length would make
            // pads count as real tokens, and their truncation would override `max_length`. Onyx pads each batch itself.
            tokenizer.with_padding(None);
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: text.max_length.max(1),
                    ..TruncationParams::default()
                }))
                .map_err(|error| refuse(format!("`max_length` is too short for the tokenizer: {error}")))?;
            Kind::Text {
                tokenizer: Box::new(tokenizer),
                pad: i64::from(pad),
                mask: inputs.iter().any(|input| input == "attention_mask"),
                types: inputs.iter().any(|input| input == "token_type_ids"),
            }
        } else if let [input] = inputs.as_slice() {
            let declared = session.inputs()[0].dtype();
            if declared.tensor_type() != Some(TensorElementType::Float32) {
                return Err(refuse(format!(
                    "its one input `{input}` isn't float32; use the `raw` task to feed it yourself"
                )));
            }
            let width = declared
                .tensor_shape()
                .and_then(|shape| shape.last().copied())
                .and_then(|width| usize::try_from(width).ok());
            Kind::Values {
                input: input.clone(),
                width,
            }
        } else {
            return Err(refuse(format!(
                "its inputs {inputs:?} aren't a text model (`input_ids`) or one float input; use the `raw` task"
            )));
        };

        let preferred: &[&str] = match manifest.task {
            Task::Classify | Task::Rerank => &["logits"],
            Task::Embed => &["sentence_embedding", "last_hidden_state"],
            Task::Tabular | Task::Raw => &[],
        };
        let output = preferred
            .iter()
            .find(|name| outputs.iter().any(|output| output == *name))
            .map(|name| (*name).to_owned())
            .or_else(|| outputs.first().cloned())
            .ok_or_else(|| refuse("it has no outputs".to_owned()))?;

        Ok(Self {
            kind,
            task: manifest.task,
            labels: manifest.labels.clone(),
            text,
            output,
        })
    }

    /// Runs `inputs` as one batch. Any invalid input fails the whole call.
    #[cfg(test)]
    pub(crate) fn run(&self, session: &mut Session, inputs: &[Input]) -> Result<Vec<Output>> {
        self.run_selected(session, inputs, None)
    }

    /// Runs `inputs` as one batch. `selected` names the outputs to fetch, for `raw` models; `None` fetches every
    /// output. Any invalid input fails the whole call.
    pub(crate) fn run_selected(
        &self,
        session: &mut Session,
        inputs: &[Input],
        selected: Option<&[String]>,
    ) -> Result<Vec<Output>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        if let Kind::Raw = self.kind {
            return inputs
                .iter()
                .map(|input| Self::run_raw(session, input, selected))
                .collect();
        }
        if selected.is_some() {
            return Err(Error::InvalidInput(
                "only `raw` models take a list of outputs to fetch".into(),
            ));
        }
        let feed = self.feed(inputs)?;
        let (rows, sequence, mask) = (feed.rows, feed.sequence, feed.mask);
        let outputs = session
            .run(feed.inputs)
            .map_err(|error| Error::Runtime(format!("ONNX Runtime failed: {error}")))?;
        let (shape, values) = outputs[self.output.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|error| Error::Runtime(format!("output `{}` isn't float32: {error}", self.output)))?;
        let dims: Vec<usize> = shape.iter().map(|d| usize::try_from(*d).unwrap_or(0)).collect();
        if dims.first() != Some(&rows) {
            return Err(Error::Runtime(format!(
                "output `{}` has shape {dims:?} for {rows} inputs",
                self.output
            )));
        }
        let width = dims.iter().skip(1).product::<usize>().max(1);
        let row = |r: usize| &values[r * width..(r + 1) * width];

        Ok((0..rows)
            .map(|r| match self.task {
                Task::Classify => Output::Classification(classify(row(r), &self.labels)),
                Task::Embed => {
                    let vector = if dims.len() == 3 && dims[1] == sequence {
                        match self.text.pooling {
                            Pooling::Mean => mean_pool(row(r), &mask[r * sequence..(r + 1) * sequence], dims[2]),
                            Pooling::Cls => row(r)[..dims[2]].to_vec(),
                        }
                    } else {
                        row(r).to_vec()
                    };
                    Output::Embedding(if self.text.normalize { normalize(vector) } else { vector })
                }
                Task::Rerank => Output::Score(sigmoid(row(r)[0])),
                Task::Tabular | Task::Raw => Output::Values(row(r).to_vec()),
            })
            .collect())
    }

    fn feed(&self, inputs: &[Input]) -> Result<Feed> {
        match &self.kind {
            Kind::Text {
                tokenizer,
                pad,
                mask,
                types,
            } => {
                let max = self.text.max_length.max(1);
                let encodings = inputs
                    .iter()
                    .map(|input| {
                        let encoded = match input {
                            Input::Pair(query, document) => tokenizer.encode((query.as_str(), document.as_str()), true),
                            Input::Text(text) => tokenizer.encode(text.as_str(), true),
                            _ => return Err(Error::InvalidInput("this model takes text".into())),
                        };
                        encoded.map_err(|error| Error::InvalidInput(format!("couldn't tokenize the input: {error}")))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let longest = encodings
                    .iter()
                    .map(|encoding| encoding.get_ids().len().min(max))
                    .max()
                    .unwrap_or(1);
                let sequence = bucket(longest, max);
                let rows = encodings.len();
                let mut ids = vec![*pad; rows * sequence];
                let mut attention = vec![0_i64; rows * sequence];
                let mut type_ids = vec![0_i64; rows * sequence];
                for (row, encoding) in encodings.iter().enumerate() {
                    let length = encoding.get_ids().len().min(sequence);
                    let at = row * sequence;
                    for i in 0..length {
                        ids[at + i] = i64::from(encoding.get_ids()[i]);
                        attention[at + i] = i64::from(encoding.get_attention_mask()[i]);
                        type_ids[at + i] = i64::from(encoding.get_type_ids().get(i).copied().unwrap_or(0));
                    }
                }
                let mut feed = vec![("input_ids".to_owned(), tensor(vec![rows, sequence], ids)?)];
                if *mask {
                    feed.push((
                        "attention_mask".to_owned(),
                        tensor(vec![rows, sequence], attention.clone())?,
                    ));
                }
                if *types {
                    feed.push(("token_type_ids".to_owned(), tensor(vec![rows, sequence], type_ids)?));
                }
                Ok(Feed {
                    inputs: feed,
                    rows,
                    sequence,
                    mask: attention,
                })
            }
            Kind::Values { input, width } => {
                let width = match (width, inputs.first()) {
                    (Some(width), _) => *width,
                    (None, Some(Input::Values(values))) => values.len(),
                    (None, _) => 0,
                };
                let rows = inputs.len();
                let mut data = Vec::with_capacity(rows * width);
                for input in inputs {
                    match input {
                        Input::Values(values) if values.len() == width && width > 0 => data.extend_from_slice(values),
                        Input::Values(values) => {
                            return Err(Error::InvalidInput(format!(
                                "this model takes {width} values per row, got {}",
                                values.len()
                            )));
                        }
                        _ => return Err(Error::InvalidInput("this model takes a row of numbers".into())),
                    }
                }
                Ok(Feed {
                    inputs: vec![(input.clone(), tensor(vec![rows, width], data)?)],
                    rows,
                    sequence: 1,
                    mask: vec![1; rows],
                })
            }
            Kind::Raw => unreachable!("raw models are run one input at a time"),
        }
    }

    /// Runs one `raw` input. With `selected`, only those outputs are fetched, in that order; the others are never
    /// computed past what the selected ones need, and never read.
    fn run_raw(session: &mut Session, input: &Input, selected: Option<&[String]>) -> Result<Output> {
        let Input::Tensors(tensors) = input else {
            return Err(Error::InvalidInput("a `raw` model takes named tensors".into()));
        };
        let mut feed = Vec::with_capacity(tensors.len());
        for given in tensors {
            let elements: usize = given.shape.iter().product();
            if given.data.len() != elements {
                return Err(Error::InvalidInput(format!(
                    "tensor `{}` has shape {:?} but {} values",
                    given.name,
                    given.shape,
                    given.data.len()
                )));
            }
            let shape = given.shape.clone();
            let value = match &given.data {
                TensorData::Float32(data) => tensor(shape, data.clone())?,
                TensorData::Int64(data) => tensor(shape, data.clone())?,
                TensorData::Int32(data) => tensor(shape, data.clone())?,
                TensorData::Uint8(data) => tensor(shape, data.clone())?,
                TensorData::Bool(data) => tensor(shape, data.clone())?,
            };
            feed.push((given.name.clone(), value));
        }
        let failed = |error: ort::Error| Error::Runtime(format!("ONNX Runtime failed: {error}"));
        match selected {
            None => {
                let outputs = session.run(feed).map_err(failed)?;
                let tensors = outputs
                    .iter()
                    .map(|(name, value)| read_output(name, &value))
                    .collect::<Result<_>>()?;
                Ok(Output::Tensors(tensors))
            }
            Some(selected) => {
                let known: Vec<&str> = session.outputs().iter().map(|output| output.name()).collect();
                if let Some(unknown) = selected.iter().find(|name| !known.contains(&name.as_str())) {
                    return Err(Error::InvalidInput(format!(
                        "the model has no output `{unknown}`; it has {}",
                        known.join(", ")
                    )));
                }
                let selector = selected.iter().fold(OutputSelector::no_default(), |selector, name| {
                    selector.with(name.as_str())
                });
                let options = RunOptions::new().map_err(failed)?.with_outputs(selector);
                let outputs = session.run_with_options(feed, &options).map_err(failed)?;
                let tensors = selected
                    .iter()
                    .map(|name| {
                        let value = outputs
                            .get(name.as_str())
                            .ok_or_else(|| Error::Runtime(format!("ONNX Runtime didn't return output `{name}`")))?;
                        read_output(name, value)
                    })
                    .collect::<Result<_>>()?;
                Ok(Output::Tensors(tensors))
            }
        }
    }
}

/// Copies one output out of ONNX Runtime, by its element type.
fn read_output(name: &str, value: &DynValue) -> Result<Tensor> {
    fn read<T: ort::value::PrimitiveTensorElementType + Clone>(
        name: &str,
        value: &DynValue,
        wrap: fn(Vec<T>) -> TensorData,
    ) -> Result<(Vec<usize>, TensorData)> {
        let (shape, values) = value
            .try_extract_tensor::<T>()
            .map_err(|error| Error::Runtime(format!("couldn't read output `{name}`: {error}")))?;
        let shape = shape.iter().map(|d| usize::try_from(*d).unwrap_or(0)).collect();
        Ok((shape, wrap(values.to_vec())))
    }
    let (shape, data) = match value.dtype().tensor_type() {
        Some(TensorElementType::Float32) => read(name, value, TensorData::Float32)?,
        Some(TensorElementType::Int64) => read(name, value, TensorData::Int64)?,
        Some(TensorElementType::Int32) => read(name, value, TensorData::Int32)?,
        Some(TensorElementType::Uint8) => read(name, value, TensorData::Uint8)?,
        Some(TensorElementType::Bool) => read(name, value, TensorData::Bool)?,
        Some(other) => {
            return Err(Error::Runtime(format!(
                "output `{name}` is {}, which Onyx can't read; select the outputs you need with `run_outputs`",
                element_name(other)
            )));
        }
        None => {
            return Err(Error::Runtime(format!(
                "output `{name}` isn't a tensor; select the outputs you need with `run_outputs`"
            )));
        }
    };
    Ok(Tensor {
        name: name.to_owned(),
        shape,
        data,
    })
}

/// The model file of a version directory.
pub(crate) fn model_path(dir: &Path) -> std::path::PathBuf {
    dir.join(MODEL_FILE)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::store::{Import, Store};
    use crate::{ModelName, Version};

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    struct Loaded {
        _dir: tempfile::TempDir,
        plan: Plan,
        session: Session,
    }

    fn load(import: impl FnOnce(Import) -> Import, task: Task) -> Result<Loaded> {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path());
        let base = Import::new(ModelName::new("m").unwrap(), Version::new("1").unwrap(), task);
        let manifest = store.import(import(base)).unwrap();
        let version_dir = store.version_dir(&manifest.name, &manifest.version);
        let session = open_session(&model_path(&version_dir), &SessionSettings::default())?;
        let plan = Plan::new(&manifest, &version_dir, &session)?;
        Ok(Loaded {
            _dir: dir,
            plan,
            session,
        })
    }

    fn sentiment(task: Task) -> Loaded {
        load(
            |import| {
                import
                    .model(fixture("sentiment.onnx"))
                    .tokenizer(fixture("tokenizer.json"))
                    .labels(["negative", "neutral", "positive"])
            },
            task,
        )
        .unwrap()
    }

    fn run(loaded: &mut Loaded, inputs: &[&str]) -> Vec<Output> {
        let inputs: Vec<Input> = inputs.iter().map(|text| Input::from(*text)).collect();
        loaded.plan.run(&mut loaded.session, &inputs).unwrap()
    }

    fn label(output: &Output) -> &str {
        match output {
            Output::Classification(verdict) => &verdict.label,
            other => panic!("not a classification: {other:?}"),
        }
    }

    #[test]
    fn classifies_text() {
        let mut model = sentiment(Task::Classify);
        let outputs = run(&mut model, &["Great movie", "awful", "okay fine", "great"]);
        let labels: Vec<&str> = outputs.iter().map(label).collect();
        assert_eq!(labels, ["positive", "negative", "neutral", "positive"]);
    }

    #[test]
    fn padding_does_not_change_results() {
        let mut model = sentiment(Task::Classify);
        let alone = run(&mut model, &["great"]);
        let batched = run(&mut model, &["great", "bad bad bad bad bad bad bad bad bad good"]);
        assert_eq!(alone[0], batched[0]);
    }

    #[test]
    fn embeds_by_mean_pooling_and_normalizes() {
        let mut model = sentiment(Task::Embed);
        let outputs = run(&mut model, &["good good", "good"]);
        let Output::Embedding(vector) = &outputs[0] else {
            panic!("{outputs:?}")
        };
        assert_eq!(vector.len(), 4);
        assert!((vector[2] - 1.0).abs() < 1e-6, "{vector:?}");
        assert_eq!(outputs[0], outputs[1]);
    }

    #[test]
    fn takes_a_row_of_values() {
        let mut model = load(|import| import.model(fixture("tabular.onnx")), Task::Tabular).unwrap();
        let outputs = model
            .plan
            .run(&mut model.session, &[Input::values([3.0, 0.0, 0.0, 0.0])])
            .unwrap();
        assert_eq!(outputs, [Output::Values(vec![3.0, 0.0, 0.5])]);

        let wrong = model.plan.run(&mut model.session, &[Input::values([1.0])]);
        assert!(matches!(wrong, Err(Error::InvalidInput(_))), "{wrong:?}");
        let text = model.plan.run(&mut model.session, &[Input::from("text")]);
        assert!(matches!(text, Err(Error::InvalidInput(_))), "{text:?}");
    }

    #[test]
    fn raw_models_take_and_return_named_tensors() {
        let mut model = load(|import| import.model(fixture("tabular.onnx")), Task::Raw).unwrap();
        let input = Input::Tensors(vec![Tensor::f32("features", [1, 4], [0.0, 2.0, 0.0, 0.0])]);
        let outputs = model.plan.run(&mut model.session, &[input]).unwrap();
        let Output::Tensors(tensors) = &outputs[0] else {
            panic!("{outputs:?}")
        };
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].name, "logits");
        assert_eq!(tensors[0].shape, [1, 3]);
        assert_eq!(tensors[0].as_f32(), Some(&[0.0, 2.0, 0.5][..]));
    }

    #[test]
    fn text_models_need_a_tokenizer() {
        let Err(error) = load(|import| import.model(fixture("sentiment.onnx")), Task::Classify) else {
            panic!("a text model without a tokenizer loaded");
        };
        assert!(error.to_string().contains("needs a `tokenizer.json`"), "{error}");
    }

    #[test]
    fn inspects_inputs_and_outputs() {
        let model = sentiment(Task::Classify);
        let io = describe(&model.session);
        let names: Vec<&str> = io.inputs.iter().map(|input| input.name.as_str()).collect();
        assert_eq!(names, ["input_ids", "attention_mask"]);
        assert_eq!(io.inputs[0].dtype, "int64");
        assert_eq!(io.outputs[1].name, "logits");
        assert_eq!(io.outputs[1].shape, [-1, 3]);
    }
}
