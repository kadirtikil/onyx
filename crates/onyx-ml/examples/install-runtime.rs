//! Installs Microsoft's ONNX Runtime 1.31.0 into `ONYX_RUNTIME_PATH`, or into the directory given:
//!
//! ```text
//! cargo run -p onyx-ml --example install-runtime            # target/onnxruntime, for this workspace's tests
//! cargo run -p onyx-ml --example install-runtime -- /opt/onnxruntime
//! ```

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .or_else(|| std::env::var_os(onyx::runtime::RUNTIME_PATH_ENV))
        .map(PathBuf::from)
        .ok_or("give a directory, or set ONYX_RUNTIME_PATH")?;
    let library = onyx::runtime::install_runtime_into(&dir)?;
    println!("{}", library.display());
    Ok(())
}
