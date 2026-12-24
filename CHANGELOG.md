# Changelog

All notable changes to `onyx-ml`. Versions follow [semver](https://semver.org); while the major version is 0, a minor
version may change the API.

## 0.5.0 (2026-12-24)

### Changed

- **The `laravel` feature uses laravel-rust 0.5.** The requirement is `^0.5`. Onyx's API is unchanged. **Upgrading:
  move your app to laravel-rust 0.5 together with onyx-ml 0.5**, since one build can't mix laravel-rust 0.4 and 0.5.

## 0.4.0 (2026-12-20)

### Changed

- **The `laravel` feature uses laravel-rust 0.4.** The requirement is `^0.4` instead of an exact pin, so an app can take
  0.4.x patch releases without a new onyx-ml. Onyx's API is unchanged. **Upgrading: move your app to laravel-rust 0.4
  together with onyx-ml 0.4**, since one build can't mix laravel-rust 0.3 and 0.4.

## 0.3.0 (2026-12-18)

### Changed

- **Onyx runs on Microsoft's official ONNX Runtime 1.31.0, loaded at run time.** `ort` uses `load-dynamic` in place of
  `download-binaries`: nothing is linked or downloaded at build time. Onyx loads the library from `ONYX_RUNTIME_PATH`
  (the file, or a directory holding it) or from `{store}/runtime/1.31.0/`. **Upgrading: install the runtime once per
  machine or image**, with `laravel onyx:runtime` or `onyx::runtime::install_runtime(&store)`, before the first
  model call.
- **Sessions run on the CPU execution provider only, with every graph optimization.** Onyx turns off `ort`'s
  automatic device selection. Its default policy registered CoreML on macOS, where dynamically quantized int8 models
  missed ONNX Runtime's extended fusions and returned wrong numbers without an error: GLiNER PII int8's highest logit
  was -2.44 instead of 6.33.
- `runtime` is no longer a valid model name: the store keeps ONNX Runtime in that directory.

### Added

- `onyx::runtime::install_runtime(&store)` and `install_runtime_into(dir)` download Microsoft's v1.31.0 release for
  macOS arm64, Linux x86_64 or Linux aarch64 from GitHub. They check the archive and the library against sha256s
  pinned in the code, refuse a mismatch, and extract only the shared library. A copy in the store is checked again
  before it loads. `library_path`, `runtime_dir`, `ONNX_RUNTIME_VERSION` and `RUNTIME_PATH_ENV` go with them.
- `onyx:runtime` (Laravel) installs ONNX Runtime into the store.
- `Error::RuntimeNotInstalled`: the library isn't where Onyx looks. It says where that was and how to install it.
- The ignored GLiNER test checks the entities and scores of the Python reference, not only the output's shape.

### Known issue

- On Linux, ONNX Runtime 1.31.0 returns different logits for GLiNER PII int8 than on macOS: -1.79 on aarch64 and
  -1.40 on x86_64 (emulated), Microsoft's own Python wheel included. pyke's builds give the same numbers, so changing
  the runtime doesn't fix it. Check dynamically quantized int8 models against a reference on the platform you deploy
  to.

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
