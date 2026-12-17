//! Raw models with bool, int32 and uint8 tensors, and fetching named outputs only, through the public API.
//!
//! `masked.onnx` (see `fixtures/make_models.py`): x (f32 [N, 3]) and mask (bool [N, 3]) in; scores (f32, x where
//! mask is true), inverted (bool, not mask) and wide (f64, a type Onyx can't read) out.

use std::path::{Path, PathBuf};

use onyx::store::Import;
use onyx::{Error, ModelName, Onyx, Task, Tensor, Version};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

async fn masked(dir: &Path) -> Onyx {
    let onyx = Onyx::builder().store(dir).build();
    onyx.import(
        Import::new(ModelName::new("masked").unwrap(), Version::new("1").unwrap(), Task::Raw)
            .model(fixture("masked.onnx")),
    )
    .await
    .unwrap();
    onyx
}

fn inputs() -> Vec<Tensor> {
    vec![
        Tensor::f32("x", [1, 3], [1.5, -2.0, 3.0]),
        Tensor::bool("mask", [1, 3], [true, false, true]),
    ]
}

#[tokio::test]
async fn a_bool_input_round_trips_to_a_bool_output() {
    let dir = tempfile::tempdir().unwrap();
    let onyx = masked(dir.path()).await;

    let outputs = onyx
        .model("masked")
        .run_outputs(inputs(), &["inverted", "scores"])
        .await
        .unwrap();

    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].name, "inverted", "outputs come back in the order asked");
    assert_eq!(outputs[0].shape, [1, 3]);
    assert_eq!(outputs[0].as_bool(), Some(&[false, true, false][..]));
    assert_eq!(outputs[1].name, "scores");
    assert_eq!(
        outputs[1].as_f32(),
        Some(&[1.5, 0.0, 3.0][..]),
        "the mask reached the model as bools"
    );
}

#[tokio::test]
async fn run_outputs_skips_what_it_wasnt_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    let onyx = masked(dir.path()).await;

    let outputs = onyx.model("masked").run_outputs(inputs(), &["scores"]).await.unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].name, "scores");
    assert_eq!(outputs[0].as_f32(), Some(&[1.5, 0.0, 3.0][..]));
    assert!(
        outputs.iter().all(|tensor| tensor.as_bool().is_none()),
        "the bool output isn't returned"
    );

    // `run` reads every output, and `wide` is a double, which Onyx can't hold: proof that `run_outputs` never touched it.
    let all = onyx.model("masked").run(inputs()).await.unwrap_err();
    assert!(
        matches!(&all, Error::Runtime(message) if message.contains("wide")),
        "{all}"
    );
}

#[tokio::test]
async fn run_outputs_refuses_an_unknown_output() {
    let dir = tempfile::tempdir().unwrap();
    let onyx = masked(dir.path()).await;

    let error = onyx
        .model("masked")
        .run_outputs(inputs(), &["missing"])
        .await
        .unwrap_err();
    assert!(
        matches!(&error, Error::InvalidInput(message) if message.contains("missing") && message.contains("scores")),
        "{error}"
    );
}

#[tokio::test]
async fn a_tensor_that_doesnt_fill_its_shape_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let onyx = masked(dir.path()).await;

    let short = vec![
        Tensor::f32("x", [1, 3], [1.0, 2.0, 3.0]),
        Tensor::bool("mask", [1, 3], [true]),
    ];
    let error = onyx.model("masked").run_outputs(short, &["scores"]).await.unwrap_err();
    assert!(
        matches!(&error, Error::InvalidInput(message) if message.contains("mask")),
        "{error}"
    );
}

#[test]
fn constructors_and_accessors_agree() {
    let ints = Tensor::i32("ids", [2], [7, -1]);
    assert_eq!(ints.as_i32(), Some(&[7, -1][..]));
    assert_eq!(ints.as_i64(), None);

    let bytes = Tensor::u8("pixels", [3], [0, 128, 255]);
    assert_eq!(bytes.as_u8(), Some(&[0, 128, 255][..]));
    assert_eq!(bytes.as_f32(), None);

    let mask = Tensor::bool("mask", [2], [true, false]);
    assert_eq!(mask.as_bool(), Some(&[true, false][..]));
    assert_eq!(mask.as_u8(), None);
}
