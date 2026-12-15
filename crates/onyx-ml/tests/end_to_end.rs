//! Onyx through its public API only, as a plain Rust app uses it.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use onyx::runtime::RuntimeSettings;
use onyx::store::Import;
use onyx::{Error, ModelName, Onyx, Task, Version};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

async fn onyx(dir: &std::path::Path, runtime: RuntimeSettings) -> Onyx {
    let onyx = Onyx::builder().store(dir).runtime(runtime).build();
    onyx.import(
        Import::new(
            ModelName::new("sentiment").unwrap(),
            Version::new("1.0.0").unwrap(),
            Task::Classify,
        )
        .model(fixture("sentiment.onnx"))
        .tokenizer(fixture("tokenizer.json"))
        .labels(["negative", "neutral", "positive"]),
    )
    .await
    .unwrap();
    onyx
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_concurrent_calls_all_get_answers() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = RuntimeSettings {
        pool: 2,
        queue_depth: 256,
        ..RuntimeSettings::default()
    };
    let onyx = Arc::new(onyx(dir.path(), runtime).await);
    let texts = ["great", "awful", "okay", "good good", "bad"];
    let expected = ["positive", "negative", "neutral", "positive", "negative"];

    let calls: Vec<_> = (0..200)
        .map(|i| {
            let onyx = Arc::clone(&onyx);
            tokio::spawn(async move { onyx.model("sentiment").classify(texts[i % 5]).await })
        })
        .collect();
    for (i, call) in calls.into_iter().enumerate() {
        let verdict = call.await.unwrap().unwrap();
        assert_eq!(verdict.label, expected[i % 5]);
    }
    assert_eq!(onyx.loaded().len(), 1, "loaded once, however many calls raced for it");
}

#[tokio::test]
async fn a_small_queue_sheds_load_instead_of_growing() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = RuntimeSettings {
        pool: 1,
        queue_depth: 0,
        ..RuntimeSettings::default()
    };
    let onyx = Arc::new(onyx(dir.path(), runtime).await);
    onyx.warm(&ModelName::new("sentiment").unwrap()).await.unwrap();

    let long_text = "good ".repeat(400);
    let calls: Vec<_> = (0..64)
        .map(|_| {
            let (onyx, text) = (Arc::clone(&onyx), long_text.clone());
            tokio::spawn(async move {
                onyx.model("sentiment")
                    .timeout(Duration::from_secs(5))
                    .classify(text)
                    .await
            })
        })
        .collect();
    let mut answered = 0;
    for call in calls {
        match call.await.unwrap() {
            Ok(_) => answered += 1,
            Err(Error::Overloaded(_)) => {}
            Err(error) => panic!("{error}"),
        }
    }
    assert!(answered >= 1, "the worker kept answering");
}

#[tokio::test]
async fn the_store_layout_is_the_documented_one() {
    let dir = tempfile::tempdir().unwrap();
    onyx(dir.path(), RuntimeSettings::default()).await;
    let version = dir.path().join("sentiment").join("1.0.0");
    for file in ["onyx.json", "model.onnx", "tokenizer.json"] {
        assert!(version.join(file).is_file(), "{file} is missing");
    }
    assert!(dir.path().join(".gitignore").is_file());
}
