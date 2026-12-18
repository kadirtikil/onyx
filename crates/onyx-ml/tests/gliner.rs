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
//!
//! The test checks the entities GLiNER finds and their scores against the Python reference (`gliner` on Microsoft's
//! onnxruntime 1.31.0). Without ONNX Runtime's extended graph fusions (on CoreML, for one) this model's numbers are
//! wrong, and these entities aren't found.
//!
//! It passes on macOS arm64. On Linux, ONNX Runtime 1.31.0 itself returns other logits for this model (Microsoft's
//! Python wheel included: max logit -1.79 on aarch64 and -1.40 on x86_64 under emulation, against 6.33 on macOS), so
//! there it fails.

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

/// A word of the text and where it is, in bytes. GLiNER splits words with `\w+(?:[-_]\w+)*|\S`.
#[derive(Debug, Clone, Copy)]
struct Word {
    start: usize,
    end: usize,
}

fn split(text: &str) -> Vec<Word> {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let end_of = |index: usize| chars.get(index).map_or(text.len(), |&(at, _)| at);
    let mut words = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let (start, c) = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if !is_word(c) {
            words.push(Word {
                start,
                end: end_of(i + 1),
            });
            i += 1;
            continue;
        }
        while i < chars.len() && is_word(chars[i].1) {
            i += 1;
        }
        // `-` or `_` joins two runs of word characters: `Baden-Württemberg` is one word.
        while i + 1 < chars.len() && matches!(chars[i].1, '-' | '_') && is_word(chars[i + 1].1) {
            i += 1;
            while i < chars.len() && is_word(chars[i].1) {
                i += 1;
            }
        }
        words.push(Word { start, end: end_of(i) });
    }
    words
}

/// The model's inputs for one window: `[CLS] <<ENT>> label … <<SEP>> word … [SEP]`, with `words_mask` marking each
/// word's first token and every span of up to `MAX_WIDTH` words; spans that run past the text are masked out.
fn inputs(tokenizer: &Tokenizer, labels: &[&str], words: &[&str]) -> Vec<Tensor> {
    let mut input_ids = vec![CLS];
    for label in labels {
        input_ids.push(ENT);
        input_ids.extend(ids(tokenizer, label));
    }
    input_ids.push(PROMPT_SEP);
    let mut words_mask = vec![0; input_ids.len()];
    for (index, word) in words.iter().enumerate() {
        let tokens = ids(tokenizer, word);
        words_mask.push(i64::try_from(index + 1).unwrap());
        words_mask.extend(std::iter::repeat_n(0, tokens.len() - 1));
        input_ids.extend(tokens);
    }
    input_ids.push(SEP);
    words_mask.push(0);
    let sequence = input_ids.len();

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
    vec![
        Tensor::i64("input_ids", [1, sequence], input_ids),
        Tensor::i64("attention_mask", [1, sequence], vec![1; sequence]),
        Tensor::i64("words_mask", [1, sequence], words_mask),
        Tensor::i64("text_lengths", [1, 1], [i64::try_from(words.len()).unwrap()]),
        Tensor::i64("span_idx", [1, spans, 2], span_idx),
        Tensor::bool("span_mask", [1, spans], span_mask),
    ]
}

#[derive(Debug)]
struct Entity {
    text: String,
    label: &'static str,
    score: f32,
}

/// GLiNER's decoding: a sigmoid over `logits` `[1, words, MAX_WIDTH, labels]`, spans above 0.5, then the best spans
/// that don't overlap, one label each.
fn decode(text: &str, words: &[Word], labels: &[&'static str], logits: &[f32]) -> Vec<Entity> {
    let mut found = Vec::new();
    for start in 0..words.len() {
        for width in 0..MAX_WIDTH.min(words.len() - start) {
            for (index, &label) in labels.iter().enumerate() {
                let logit = logits[(start * MAX_WIDTH + width) * labels.len() + index];
                let score = 1.0 / (1.0 + (-logit).exp());
                if score > 0.5 {
                    found.push((start, start + width, label, score));
                }
            }
        }
    }
    found.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut kept: Vec<(usize, usize, &'static str, f32)> = Vec::new();
    for span in found {
        if kept.iter().all(|other| span.0 > other.1 || other.0 > span.1) {
            kept.push(span);
        }
    }
    kept.sort_by_key(|span| span.0);
    kept.into_iter()
        .map(|(start, end, label, score)| Entity {
            text: text[words[start].start..words[end].end].to_owned(),
            label,
            score,
        })
        .collect()
}

#[tokio::test]
#[ignore = "needs the 350 MB GLiNER model in the Hugging Face cache"]
async fn gliner_int8_finds_the_entities_python_finds() {
    let snapshot = snapshot();
    let model = snapshot.join("onnx/model_int8.onnx");
    assert!(
        model.is_file(),
        "no model at {}; see this file's header",
        model.display()
    );
    let tokenizer = Tokenizer::from_file(snapshot.join("tokenizer.json")).expect("tokenizer.json loads");

    let text = "Wir berichten über Ihre Patientin Beate Albers (* 4.4.1997), die sich vom 19.3. bis zum 7.5.2029 \
                in Haselbachbrück befand.";
    let labels = ["person", "date of birth", "date", "city"];
    let words = split(text);
    let word_texts: Vec<&str> = words.iter().map(|word| &text[word.start..word.end]).collect();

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
    let span_mask = io.inputs.iter().find(|input| input.name == "span_mask").unwrap();
    assert_eq!(span_mask.dtype, "bool");
    assert!(
        io.outputs.iter().any(|output| output.dtype == "bool"),
        "{:?}",
        io.outputs
    );

    let outputs = onyx
        .model("gliner-pii")
        .timeout(std::time::Duration::from_secs(60))
        .run_outputs(inputs(&tokenizer, &labels, &word_texts), &["logits"])
        .await
        .expect("the model runs");
    assert_eq!(outputs.len(), 1);
    let logits = &outputs[0];
    assert_eq!(logits.name, "logits");
    assert_eq!(logits.shape, [1, words.len(), MAX_WIDTH, labels.len()]);
    let entities = decode(text, &words, &labels, logits.as_f32().expect("logits are f32"));

    // The Python reference's entities, each with a floor a little under its score there.
    for (expected, label, floor) in [
        ("Beate Albers", "person", 0.99),
        ("4.4.1997", "date of birth", 0.85),
        ("7.5.2029", "date", 0.9),
        ("Haselbachbrück", "city", 0.88),
    ] {
        let entity = entities
            .iter()
            .find(|entity| entity.text == expected)
            .unwrap_or_else(|| panic!("`{expected}` not found in {entities:#?}"));
        assert_eq!(entity.label, label, "{entities:#?}");
        assert!(
            entity.score >= floor,
            "`{expected}` scores {} < {floor}: {entities:#?}",
            entity.score
        );
    }
}
