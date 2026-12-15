//! What goes into a model and what comes out (PLAN §6.1).

use std::time::Duration;

use crate::{ModelName, Version};

/// One input to a model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Input {
    /// Text, for classifiers and embedders.
    Text(String),
    /// A query and a document, for rerankers (and pair classifiers).
    Pair(String, String),
    /// A row of numbers, for models with one float input.
    Values(Vec<f32>),
    /// Named tensors, passed to the model as they are. For `raw` models.
    Tensors(Vec<Tensor>),
}

impl Input {
    /// A row of numbers.
    pub fn values(values: impl IntoIterator<Item = f32>) -> Self {
        Self::Values(values.into_iter().collect())
    }
}

impl From<&str> for Input {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<String> for Input {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&String> for Input {
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}

/// A named tensor, for `raw` models.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: TensorData,
}

impl Tensor {
    /// A float tensor. Fails later, at run time, if `data` doesn't fill `shape`.
    pub fn f32(name: impl Into<String>, shape: impl Into<Vec<usize>>, data: impl Into<Vec<f32>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
            data: TensorData::Float32(data.into()),
        }
    }

    /// An int64 tensor. Fails later, at run time, if `data` doesn't fill `shape`.
    pub fn i64(name: impl Into<String>, shape: impl Into<Vec<usize>>, data: impl Into<Vec<i64>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
            data: TensorData::Int64(data.into()),
        }
    }

    /// The values, if this is a float tensor.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data {
            TensorData::Float32(values) => Some(values),
            TensorData::Int64(_) => None,
        }
    }

    /// The values, if this is an int64 tensor.
    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.data {
            TensorData::Int64(values) => Some(values),
            TensorData::Float32(_) => None,
        }
    }
}

/// A tensor's elements.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TensorData {
    Float32(Vec<f32>),
    Int64(Vec<i64>),
}

/// What a model produced for one input.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Output {
    /// From `classify`: the best label and every label's probability.
    Classification(Classification),
    /// From `embed`: one vector.
    Embedding(Vec<f32>),
    /// From `rerank`: relevance between 0 and 1.
    Score(f32),
    /// From `tabular`: the output row as it came out.
    Values(Vec<f32>),
    /// From `raw`: every output, named.
    Tensors(Vec<Tensor>),
}

/// A classifier's verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct Classification {
    /// The most likely label.
    pub label: String,
    /// Its probability.
    pub score: f32,
    /// Every label with its probability, in the model's output order.
    pub scores: Vec<(String, f32)>,
}

/// Where a result came from, so it can be traced back to the exact file that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    pub model: ModelName,
    pub version: Version,
    /// The model file's sha256.
    pub sha256: String,
    /// Time waiting for a free session.
    pub queued: Duration,
    /// Time in pre-processing, the run and post-processing.
    pub duration: Duration,
}
