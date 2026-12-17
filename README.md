# Onyx

Run ONNX models inside your Rust process through ONNX Runtime. Onyx gives model weights a standard place on disk, keeps a registry of versions, and runs models safely next to an async server.

```rust
let mood = onyx::model("sentiment").classify(&message.body).await?;
```

> **Status: v0.2, early.** The store, both registries, the runtime, the model API and the Laravel Rust integration work and are tested. Pulling from Hugging Face or URLs, GPU providers and fakes for tests come next. The design is in [PLAN.md](https://github.com/kadirtikil/onyx/blob/main/PLAN.md).

```toml
[dependencies]
onyx-ml = "0.2"                                       # code reads `onyx::…`
# or, in a Laravel Rust app:
onyx-ml = { version = "0.2", features = ["laravel"] }
```

ONNX Runtime's binaries are downloaded at build time for your platform.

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
- **Commands:** `onyx:import`, `onyx:list`, `onyx:show`, `onyx:activate`, `onyx:rollback`, `onyx:enable`, `onyx:disable`, `onyx:verify`, `onyx:warm`, `onyx:predict`, and `onyx:sync` for versions a deploy copied onto disk.

```shell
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

Onyx is a community project. It is not affiliated with or endorsed by Laravel.

## License

MIT. See [LICENSE.md](https://github.com/kadirtikil/onyx/blob/main/LICENSE.md).
