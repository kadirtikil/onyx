# Onyx

Run ONNX models inside your Rust process through ONNX Runtime. Onyx gives model weights a standard place on disk, keeps a registry of versions, and runs models safely next to an async server.

```rust
let mood = onyx::model("sentiment").classify(&message.body).await?;
```

> 🚧 **Status: building v0.1.** The core works: the store, the filesystem registry, the runtime and the model API. The Laravel Rust integration is next. Nothing is published yet. The design is in [PLAN.md](PLAN.md).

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

| Crate | What it is |
|---|---|
| [`onyx-ml`](crates/onyx-ml) | The core, for any Rust project. Code reads `onyx::…`. |
| `onyx-laravel` (planned) | Onyx for Laravel Rust: service provider, database registry, migrations and `onyx:*` commands. |

Onyx is a community project. It is not affiliated with or endorsed by Laravel.

## License

MIT. See [LICENSE.md](LICENSE.md).
