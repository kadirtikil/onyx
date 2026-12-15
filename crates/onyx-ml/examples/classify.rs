//! Imports the tiny test classifier into a store and classifies the command-line arguments.
//!
//! ```sh
//! cargo run -p onyx-ml --example classify -- "what a great day" "awful service"
//! ```

use std::path::PathBuf;

use onyx::store::Import;
use onyx::{Error, Onyx, Task};

#[tokio::main]
async fn main() -> onyx::Result<()> {
    let store = std::env::temp_dir().join("onyx-example-models");
    let onyx = Onyx::builder().store(&store).build();

    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let import = Import::new("sentiment".parse()?, "1.0.0".parse()?, Task::Classify)
        .model(fixtures.join("sentiment.onnx"))
        .tokenizer(fixtures.join("tokenizer.json"))
        .labels(["negative", "neutral", "positive"]);
    match onyx.import(import).await {
        Ok(manifest) => println!(
            "imported {}@{} into {}",
            manifest.name,
            manifest.version,
            store.display()
        ),
        Err(Error::VersionExists { .. }) => {}
        Err(error) => return Err(error),
    }

    // From here on, any code can call `onyx::model(..)`.
    onyx::install(onyx);

    let texts: Vec<String> = std::env::args().skip(1).collect();
    let texts = if texts.is_empty() {
        vec!["great".to_owned()]
    } else {
        texts
    };
    let verdicts = onyx::model("sentiment").classify_many(&texts).await?;
    for (text, verdict) in texts.iter().zip(verdicts.iter()) {
        println!("{text:>30}  →  {} ({:.2})", verdict.label, verdict.score);
    }
    println!(
        "model {}@{} (sha256 {}…), {:?}",
        verdicts.meta.model,
        verdicts.meta.version,
        &verdicts.meta.sha256[..12],
        verdicts.meta.duration
    );
    Ok(())
}
