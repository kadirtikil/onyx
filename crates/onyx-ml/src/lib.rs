//! Onyx: run ONNX models in-process.
//!
//! The design is in the repository's `PLAN.md`.

mod error;
mod global;
#[cfg(feature = "laravel")]
pub mod laravel;
pub mod manifest;
pub mod name;
mod onyx;
pub mod prediction;
pub mod registry;
pub mod runtime;
pub mod store;

pub use error::{Error, Result};
pub use global::{install, installed, model, uninstall};
pub use manifest::{Manifest, Task};
pub use name::{ModelName, Version};
pub use onyx::{Builder, ModelCall, Onyx, Prediction, Ranked};
pub use prediction::{Classification, Input, Meta, Output, Tensor};
pub use registry::Registry;
pub use store::Store;
