//! Onyx: run ONNX models in-process.
//!
//! The design is in the repository's `PLAN.md`.

mod error;
pub mod name;

pub use error::{Error, Result};
pub use name::{ModelName, Version};
