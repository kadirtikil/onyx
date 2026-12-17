//! Runs the real GLiNER PII model (onnx-community/gliner_multi_pii-v1, `onnx/model_int8.onnx`) from the Hugging Face
//! cache. It's 350 MB and not in the repository, so the test is ignored by default:
//!
//! ```shell
//! huggingface-cli download onnx-community/gliner_multi_pii-v1 onnx/model_int8.onnx tokenizer.json \
//!     --revision 2e0397a7e8a250d76c37122232b3cbde42c8d629
//! cargo test -p onyx-ml --test gliner -- --ignored
//! ```
//!
//! `GLINER_DIR` points at another snapshot directory. The model takes a bool `span_mask` and returns a bool output
//! next to `logits`, so this is the case `Tensor::bool` and `run_outputs` exist for.

use std::path::PathBuf;

use onyx::store::Import;
use onyx::{ModelName, Onyx, Task, Tensor, Version};
use tokenizers::Tokenizer;

const REVISION: &str = "2e0397a7e8a250d76c37122232b3cbde42c8d629";
/// The longest span GLiNER scores, in words (`max_width` in `gliner_config.json`).
const MAX_WIDTH: usize = 12;
const CLS: i64 = 1;
const SEP: i64 = 2;
const ENT: i64 = 250_103;
const PROMPT_SEP: i64 = 250_104;

fn snapshot() -> PathBuf {
    if let Some(dir) = std::env::var_os("GLINER_DIR") {
        return PathBuf::from(dir);
    }
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|home| PathBuf::from(home).join("hub")))
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set")).join(".cache/huggingface/hub")
        });
    hub.join("models--onnx-community--gliner_multi_pii-v1/snapshots")
        .join(REVISION)
}

/// Token ids of `word`, without special tokens.
fn ids(tokenizer: &Tokenizer, word: &str) -> Vec<i64> {
    let encoding = tokenizer.encode(word, false).expect("tokenizes");
    encoding.get_ids().iter().map(|&id| i64::from(id)).collect()
}

#[tokio::test]
#[ignore = "needs the 350 MB GLiNER model in the Hugging Face cache"]
async fn gliner_int8_runs_one_window() {
    let snapshot = snapshot();
    let model = snapshot.join("onnx/model_int8.onnx");
    assert!(
        model.is_file(),
        "no model at {}; see this file's header",
        model.display()
    );
    let tokenizer = Tokenizer::from_file(snapshot.join("tokenizer.json")).expect("tokenizer.json loads");

    let labels = ["person", "email"];
    let words = ["Alice", "Smith", "wrote", "to", "alice@example.com", "yesterday"];

    // [CLS] <<ENT>> person <<ENT>> email <<SEP>> Alice Smith … [SEP]; words_mask marks each word's first token.
    let mut input_ids = vec![CLS];
    for label in labels {
        input_ids.push(ENT);
        input_ids.extend(ids(&tokenizer, label));
    }
    input_ids.push(PROMPT_SEP);
    let mut words_mask = vec![0; input_ids.len()];
    for (index, word) in words.iter().enumerate() {
        let tokens = ids(&tokenizer, word);
        words_mask.push(i64::try_from(index + 1).unwrap());
        words_mask.extend(std::iter::repeat_n(0, tokens.len() - 1));
        input_ids.extend(tokens);
    }
    input_ids.push(SEP);
    words_mask.push(0);
    let sequence = input_ids.len();

    // Every span of up to MAX_WIDTH words that starts at each word; the ones that run past the text are masked out.
    let spans = words.len() * MAX_WIDTH;
    let mut span_idx = Vec::with_capacity(spans * 2);
    let mut span_mask = Vec::with_capacity(spans);
    for start in 0..words.len() {
        for width in 0..MAX_WIDTH {
            let end = start + width;
            span_idx.extend([i64::try_from(start).unwrap(), i64::try_from(end).unwrap()]);
            span_mask.push(end < words.len());
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let onyx = Onyx::builder().store(dir.path()).build();
    let manifest = onyx
        .import(
            Import::new(
                ModelName::new("gliner-pii").unwrap(),
                Version::new("1").unwrap(),
                Task::Raw,
            )
            .model(&model),
        )
        .await
        .expect("ONNX Runtime accepts the model");
    let io = manifest.io.expect("import records the model's inputs and outputs");
    let span_mask_info = io.inputs.iter().find(|input| input.name == "span_mask").unwrap();
    assert_eq!(span_mask_info.dtype, "bool");
    assert!(
        io.outputs.iter().any(|output| output.dtype == "bool"),
        "{:?}",
        io.outputs
    );

    let outputs = onyx
        .model("gliner-pii")
        .timeout(std::time::Duration::from_secs(60))
        .run_outputs(
            vec![
                Tensor::i64("input_ids", [1, sequence], input_ids),
                Tensor::i64("attention_mask", [1, sequence], vec![1; sequence]),
                Tensor::i64("words_mask", [1, sequence], words_mask),
                Tensor::i64("text_lengths", [1, 1], [i64::try_from(words.len()).unwrap()]),
                Tensor::i64("span_idx", [1, spans, 2], span_idx),
                Tensor::bool("span_mask", [1, spans], span_mask),
            ],
            &["logits"],
        )
        .await
        .expect("the model runs");

    assert_eq!(outputs.len(), 1);
    let logits = &outputs[0];
    assert_eq!(logits.name, "logits");
    assert_eq!(logits.shape, [1, words.len(), MAX_WIDTH, labels.len()]);
    let values = logits.as_f32().expect("logits are f32");
    assert!(values.iter().all(|value| value.is_finite()));
}
