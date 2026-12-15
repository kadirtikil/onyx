# Onyx

Run ONNX models inside your Rust process through ONNX Runtime. Onyx gives model weights a standard place on disk, keeps a registry of versions, and runs models safely next to an async server.

```rust
let mood = onyx::model("sentiment").classify(&message.body).await?;
```

> 🚧 **Status: building v0.1.** Nothing is published yet. The design is in [PLAN.md](PLAN.md).

| Crate | What it is |
|---|---|
| [`onyx-ml`](crates/onyx-ml) | The core, for any Rust project. Code reads `onyx::…`. |
| `onyx-laravel` (planned) | Onyx for Laravel Rust: service provider, database registry, migrations and `onyx:*` commands. |

Onyx is a community project. It is not affiliated with or endorsed by Laravel.

## License

MIT. See [LICENSE.md](LICENSE.md).
