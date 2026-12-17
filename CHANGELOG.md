# Changelog

All notable changes to `onyx-ml`. Versions follow [semver](https://semver.org); while the major version is 0, a minor
version may change the API.

## 0.2.0 (2026-12-17)

### Added

- **More tensor types.** `TensorData::Bool`, `Int32` and `Uint8`, with `Tensor::bool`, `Tensor::i32`, `Tensor::u8`
  and `as_bool`, `as_i32`, `as_u8`. `raw` models accept them as inputs and return them as outputs.
- **`ModelCall::run_outputs(tensors, &["logits"])`** runs a `raw` model and fetches only the named outputs, in the
  order given. ONNX Runtime skips the work only the other outputs need, and Onyx never reads them. An unknown output
  name fails with `InvalidInput`, listing the outputs the model has.
- An ignored test that runs the GLiNER PII model (`onnx-community/gliner_multi_pii-v1`, `onnx/model_int8.onnx`) from
  the Hugging Face cache: `cargo test -p onyx-ml --test gliner -- --ignored`.

### Changed

- `raw` outputs are read by their declared element type. A bool, int32 or uint8 output no longer fails `run`; an
  output of another type (float64, float16, string) still does, and names itself in the error. Use `run_outputs` to
  leave it out.
- A raw input tensor whose values don't fill its shape now says how many values it has.

## 0.1.0 (2026-12-15)

First release: the weights store, the filesystem registry, the session pool and the model API (`classify`, `embed`,
`rerank`, `predict`, `run`), and Onyx for Laravel Rust behind the `laravel` feature (service provider, database
registry and migrations, `onyx:*` commands).
