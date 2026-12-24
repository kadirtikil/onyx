# Onyx

Run ONNX models inside your Rust process through ONNX Runtime. Onyx gives model weights a standard place on disk, keeps a registry of versions, and runs models safely next to an async server.

```rust
let mood = onyx::model("sentiment").classify(&message.body).await?;
```

> **Status: v0.5, early.** The store, both registries, the runtime, the model API and the Laravel Rust integration work and are tested. Pulling from Hugging Face or URLs, GPU providers and fakes for tests come next. The design is in [PLAN.md](https://github.com/kadirtikil/onyx/blob/main/PLAN.md).

```toml
[dependencies]
onyx-ml = "0.5"                                       # code reads `onyx::…`
# or, in a Laravel Rust app:
onyx-ml = { version = "0.5", features = ["laravel"] }
```

Onyx runs on Microsoft's official ONNX Runtime 1.31.0, which it loads at run time. Install it once per machine or
image (below).

## ONNX Runtime

Nothing is linked or downloaded at build time. The first session loads the ONNX Runtime library from:

1. `ONYX_RUNTIME_PATH`: the library file, or a directory holding it. Use this when an image ships the library elsewhere.
2. `{store}/runtime/1.31.0/`, where Onyx installs it. A copy there is checked against its pinned sha256 before it loads.

Install it into the store with `laravel onyx:runtime`, or from Rust:

```rust
let library = onyx::runtime::install_runtime(onyx.store())?;   // blocks: wrap in spawn_blocking from async code
```

This downloads Microsoft's v1.31.0 release archive for macOS arm64, Linux x86_64 or Linux aarch64 from GitHub. Onyx
checks the archive against a sha256 pinned in its code, extracts only the shared library, and checks that too. A
mismatch fails the install. Until the library is there, the first model call fails with `RuntimeNotInstalled`, which
says where Onyx looked and how to install it. One process loads one library; the first store to open a session
decides where it comes from.

For an image, install it into a fixed directory with `onyx::runtime::install_runtime_into(dir)` and point
`ONYX_RUNTIME_PATH` at that directory, or copy the library from Microsoft's archive yourself.

Sessions run on the CPU execution provider only, with every graph optimization (`All`). Onyx also turns off `ort`'s
automatic device selection, which by default registers CoreML on macOS.

### Why Microsoft's build, and what it doesn't fix

Dynamically quantized int8 models (`DynamicQuantizeLinear` + `MatMulInteger`, such as GLiNER's `model_int8.onnx`)
depend on ONNX Runtime's extended fusions (`DynamicQuantizeMatMul`, `MatMulIntegerToFloat`). Without them they return
wrong numbers and no error. Measured on GLiNER PII int8 with the same inputs, where the Python reference's highest
logit is 6.33:

| Platform | Runtime | Highest logit |
|---|---|---|
| macOS arm64 | `ort`'s default (pyke's build, CoreML registered) | -2.44 |
| macOS arm64 | pyke's or Microsoft's build, CPU only | **6.33** |
| Linux aarch64 | pyke's build, Microsoft's build, Microsoft's Python wheel | -1.79 |
| Linux x86_64 (emulated) | Microsoft's Python wheel | -1.40 |

- **macOS:** `ort`'s default device policy caused the wrong numbers, not pyke's build. On the CPU only, both builds are
  right.
- **Linux:** ONNX Runtime 1.31.0 itself returns other numbers for this model, Microsoft's build included. No runtime
  choice fixes that. Check a dynamically quantized int8 model against a reference on the platform you deploy to.

Onyx pins Microsoft's release because it is ONNX Runtime's own build: every machine runs the same library, checked by
sha256.

## Quick look

```rust
use onyx::{Onyx, Task, store::Import};

let onyx = Onyx::builder().store("models").build();

// Once, or from a deploy script: copy, hash, check with ONNX Runtime, describe, move into place.
onyx.import(
    Import::new("sentiment".parse()?, "1.0.0".parse()?, Task::Classify)
        .model("downloads/model.onnx")
        .tokenizer("downloads/tokenizer.json")
        .sha256("model.onnx", "9f2c…")
        .labels(["negative", "neutral", "positive"]),
).await?;

onyx::install(onyx);

// Anywhere: loads the active version on first use, runs it on its own thread.
let verdict = onyx::model("sentiment").classify("What a great day").await?;
println!("{} ({:.2}) from {}@{}", verdict.label, verdict.score, verdict.meta.model, verdict.meta.version);
```

Weights live in `models/{name}/{version}/` with an `onyx.json` manifest that records every file's sha256 and the model's inputs and outputs. Versions never change; activate and roll back instead:

```rust
onyx.activate(&"sentiment".parse()?, &"1.1.0".parse()?).await?;   // calls in flight finish on 1.0.0
onyx.rollback(&"sentiment".parse()?).await?;
```

Try it: `cargo run -p onyx-ml --example classify -- "what a great day" "awful service"`.

## Raw models

A model imported with `Task::Raw` takes named tensors and returns named tensors, untouched. Tensors are `f32`, `i64`,
`i32`, `u8` or `bool`. When a model has outputs you don't need, ask for the ones you do with `run_outputs`: ONNX
Runtime skips the work only the others need, and Onyx never reads them, so an output of a type Onyx doesn't hold
can't fail the call. `run` returns every output.

```rust
use onyx::Tensor;

// GLiNER (onnx-community/gliner_multi_pii-v1): a bool span mask in, only `logits` out.
let outputs = onyx::model("gliner-pii")
    .run_outputs(
        vec![
            Tensor::i64("input_ids", [1, tokens], input_ids),
            Tensor::i64("attention_mask", [1, tokens], attention_mask),
            Tensor::i64("words_mask", [1, tokens], words_mask),
            Tensor::i64("text_lengths", [1, 1], [words]),
            Tensor::i64("span_idx", [1, words * 12, 2], span_idx),
            Tensor::bool("span_mask", [1, words * 12], span_mask),
        ],
        &["logits"],
    )
    .await?;
let logits = outputs[0].as_f32().unwrap();   // shape [1, words, 12, labels]
```

## Onyx for Laravel Rust

With the `laravel` feature, register the provider in `src/app.rs`:

```rust
Application::configure()
    .with_providers(|providers| {
        providers.add(onyx::laravel::OnyxServiceProvider);
    })
```

Then run `migrate`. You get:

- **A database registry.** `onyx_models`, `onyx_model_versions` and `onyx_activations` hold which version runs, whether a model is on, and every activation and rollback. An activation reaches every server within `ONYX_REFRESH` seconds.
- **A store in `storage/models`**, and an `Onyx` service: call `onyx::model("sentiment")` anywhere, or take `Inject<onyx::Onyx>`.
- **Commands:** `onyx:runtime` to install ONNX Runtime into the store, `onyx:import`, `onyx:list`, `onyx:show`, `onyx:activate`, `onyx:rollback`, `onyx:enable`, `onyx:disable`, `onyx:verify`, `onyx:warm`, `onyx:predict`, and `onyx:sync` for versions a deploy copied onto disk.

```shell
laravel onyx:runtime
laravel onyx:import downloads/model.onnx --name sentiment --version 1.0.0 --task classify \
    --tokenizer downloads/tokenizer.json --labels negative,neutral,positive --activate
laravel onyx:predict sentiment "what a great day"
```

- **HTTP statuses.** Errors returned from a handler with `?` respond with 503 (missing, disabled or overloaded model), 504 (timeout) or 422 (bad input).

| Env | Default | Purpose |
|---|---|---|
| `ONYX_PATH` | `storage/models` | Store root |
| `ONYX_REGISTRY` | `database` | `database` or `filesystem` |
| `ONYX_THREADS` | `2` | Threads per run |
| `ONYX_POOL` | `1` | Sessions per model: calls that run at once |
| `ONYX_QUEUE_DEPTH` | `64` | Calls that may wait before `Overloaded` |
| `ONYX_TIMEOUT_MS` | `5000` | A call's budget, queue wait included |
| `ONYX_REFRESH` | `10` | Seconds a registry entry is trusted |
| `ONYX_VERIFY` | `true` | Re-hash files before loading |
| `ONYX_EAGER` | none | Models to load at boot, comma-separated |
| `ONYX_RUNTIME_PATH` | `{ONYX_PATH}/runtime/1.31.0` | The ONNX Runtime library, or a directory holding it |

Onyx is a community project. It is not affiliated with or endorsed by Laravel.

## License

MIT. See [LICENSE.md](https://github.com/kadirtikil/onyx/blob/main/LICENSE.md).
