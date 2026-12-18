//! Where Onyx finds ONNX Runtime. One process loads one library, so the test runs itself again in a child process
//! without `ONYX_RUNTIME_PATH`, where nothing has been loaded yet.

use std::path::{Path, PathBuf};
use std::process::Command;

use onyx::store::Import;
use onyx::{Error, ModelName, Onyx, Task, Version};

const CHILD: &str = "ONYX_TEST_CHILD_LIBRARY";

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn sentiment(version: &str) -> Import {
    Import::new(
        ModelName::new("sentiment").unwrap(),
        Version::new(version).unwrap(),
        Task::Classify,
    )
    .model(fixture("sentiment.onnx"))
    .tokenizer(fixture("tokenizer.json"))
    .labels(["negative", "neutral", "positive"])
}

#[test]
fn finds_the_runtime_in_the_store() {
    let Some(library) = std::env::var_os(CHILD) else {
        let dir = tempfile::tempdir().unwrap();
        let library = onyx::runtime::library_path(&onyx::Store::new(dir.path())).unwrap();
        assert!(library.is_file(), "install the runtime first: {}", library.display());
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "finds_the_runtime_in_the_store",
                "--nocapture",
                "--test-threads=1",
            ])
            .env_remove(onyx::runtime::RUNTIME_PATH_ENV)
            .env(CHILD, &library)
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&output.stdout).into_owned() + &String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && printed.contains("1 passed"), "{printed}");
        return;
    };
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(in_the_child(Path::new(&library)));
}

async fn in_the_child(library: &Path) {
    let dir = tempfile::tempdir().unwrap();
    let onyx = Onyx::builder().store(dir.path()).build();
    let installed = onyx::runtime::runtime_dir(onyx.store()).join(library.file_name().unwrap());
    assert_eq!(onyx::runtime::library_path(onyx.store()).unwrap(), installed);

    // Nothing installed: the error says where Onyx looked and how to install it.
    let error = onyx.import(sentiment("1.0.0")).await.unwrap_err();
    let Error::RuntimeNotInstalled { path, .. } = &error else {
        panic!("{error}")
    };
    assert_eq!(path, &installed);
    let message = error.to_string();
    assert!(message.starts_with("ONNX Runtime 1.31.0 isn't installed"), "{message}");
    assert!(message.contains("onyx::runtime::install_runtime(&store)"), "{message}");
    assert!(message.contains("ONYX_RUNTIME_PATH"), "{message}");

    // A library that isn't the pinned build is refused before it loads.
    std::fs::create_dir_all(installed.parent().unwrap()).unwrap();
    std::fs::write(&installed, b"not onnx runtime").unwrap();
    let error = onyx.import(sentiment("1.0.0")).await.unwrap_err();
    assert!(matches!(&error, Error::Integrity { .. }), "{error}");

    // The pinned build in the store is found by the first call. Installing again keeps it.
    std::fs::copy(library, &installed).unwrap();
    onyx.import(sentiment("1.0.0")).await.unwrap();
    onyx.activate(&ModelName::new("sentiment").unwrap(), &Version::new("1.0.0").unwrap())
        .await
        .unwrap();
    let verdict = onyx.model("sentiment").classify("awful").await.unwrap();
    assert_eq!(verdict.label, "negative");
    assert_eq!(onyx::runtime::install_runtime(onyx.store()).unwrap(), installed);
    assert!(
        !onyx
            .store()
            .models()
            .unwrap()
            .iter()
            .any(|name| name.as_str() == "runtime")
    );
}
