# Onyx: Plan

Run ONNX models inside your Rust process through ONNX Runtime. Onyx gives the weights a standard place on disk, keeps a registry of versions, and runs models safely next to an async server. It works in any Rust project. A first-class integration for Laravel Rust makes it feel native in a monolith, with no Redis, no sidecar and no GPU host.

```rust
let mood = onyx::model("sentiment").classify(&message.body).await?;
let vecs = onyx::model("minilm").embed([&a, &b]).await?;
```

Status: plan, revision 3 (2026-12-15). Every recommendation in §13 is accepted. Nothing is built yet.

**Naming.** The project is **Onyx**. The Laravel Rust integration is described as "Onyx for Laravel Rust". Nothing is called "Laravel Onyx", and no crate name starts with `laravel`, because Laravel's trademark policy requires permission for names that start with "Laravel" (§14).

---

## 1. What this is, and what it isn't

### Goals
- **Works in any Rust project.** The core crate knows nothing about Laravel. Any Tokio app (Axum, Actix, a CLI, a worker) can use the store, the registry and the runtime.
- **Native feel in Laravel Rust.** The integration crate adds one `ServiceProvider`, one config section, one migration set, and `onyx:*` commands. It feels like the cache or storage.
- **In-process inference.** The web server, queue workers and commands each load the models they use and run them through `ort`. Nothing leaves the box.
- **A standard place for weights.** Weights live in `storage/models/{name}/{version}/`, each version with a manifest. The layout is the same in every app.
- **A registry.** Database tables record which models exist, which version of each is active, file hashes, IO schemas and sources. You can activate and roll back versions without a redeploy.
- **Reproducible deploys.** The app declares the models it needs, pinned by source and sha256. `onyx:install` fetches and registers them, much like `composer install` for weights.
- **Safe to run in a web process.** A bounded queue per model, a thread budget that doesn't fight Tokio, and timeouts. Inference never runs on async worker threads.

### Non-goals (that's Orca's job)
- A separate GPU host, cross-process batching, a model-affinity queue or fleet scaling. All of that is [laravel-orca](../laravel/laravel-orca).
- LLM serving. Onyx targets encoders, classifiers, rerankers, embedders, tabular models and small vision models.
- Training.

### One crate, a `laravel` feature (decided 2026-12-15)

| Part | Code reads | Depends on | Holds |
|---|---|---|---|
| `onyx-ml` | `onyx::…` (`[lib] name = "onyx"`) | `ort`, `tokio`, `tokenizers`, `serde`, `sha2` | Store, manifest, pulls, runtime, tasks, `Registry` trait, `filesystem` registry, fakes |
| `onyx-ml` with `features = ["laravel"]` | `onyx::laravel::…` | adds `laravel-rust` (exact pin) | `OnyxServiceProvider`, `OnyxConfig` section, migrations, `database` registry, `onyx:*` commands |

- **Why a feature, not a second crate.** One thing to publish, version and install. Laravel Rust is optional, so apps outside Laravel never compile it; it is pinned exactly because it is in beta, and a bump ships as a new Onyx release after the tests pass on it. The integration stays thin: everything it does is a call into the core.
- **One global, installed by the integration.** The core has a process-wide handle (`onyx::install(onyx)`). `onyx::model(..)` uses it. The Laravel provider installs it in `boot`; a plain Rust app calls `onyx::install` itself, or keeps the `Onyx` value and calls `onyx.model(..)`.
- **Store root.** The core defaults to `./models`. The Laravel integration sets `storage/models`.

### Relationship to Orca (decided)
Orca's `driver/onnx.rs` already solves session loading, tokenization, shape buckets, pooling and sha256 checks. **Decided:** Onyx starts by lifting that code (both are yours, both MIT). Once it settles, Orca's `onnx` driver depends on the `onyx-ml` core crate, so the `ort` code lives in one place. The pairing:

| | Onyx | Orca |
|---|---|---|
| Where models run | In every process that calls them | In a dedicated GPU host |
| Infra needed | Database (optional) | Dedicated Redis, GPU box |
| Batching | Within one call (v0.1), in-process micro-batching (v0.2) | Across jobs and processes |
| Best for | One monolith on one or a few servers, CPU or a single GPU | Many models, heavy traffic, GPU fleets |

---

## 2. Laravel Rust facts the integration depends on

Checked against the 0.x docs and repos on 2026-12-15. Items marked ⚠ need the M0 spike.

| Need | Laravel Rust | Onyx's approach |
|---|---|---|
| Package entry point | `laravel::foundation::ServiceProvider` with `config`, `register` and async `boot`. Registration is manual: `with_providers(\|p\| p.add(..))`. | `onyx::OnyxServiceProvider` |
| Services | `app.singleton(async \|app\| ..)` and `Inject<T>` in handlers. `laravel::resolve::<T>()` works elsewhere. | `Onyx` singleton. `onyx::model(..)` resolves it. |
| Config | `#[derive(Section)]` with `#[env(..)]`, via `config.discover(env!("CARGO_CRATE_NAME"), env)`. Orca found that `#[config::section]` only works for framework sections, so model maps go through `with_config` / `section_mut`. | Env scalars in `OnyxConfig`. Model declarations through `section_mut::<OnyxConfig>()`. |
| Migrations | `laravel::db::migrations!(fn migrations = "database/migrations")` plus `app.migrations().add(migrations())`, and a `build.rs` with `rerun-if-changed`. Migrations are forward-only. | Onyx ships its tables this way. |
| Models (ORM) | `#[model]` struct, `Model::query()`, `create!`, `update!`, `db::transaction`. Supports Postgres, MySQL and SQLite. | Registry tables are `#[model]`s. |
| Commands | `#[command("x:y")]` async fns with clap args, discovered by `app.discover(..)`. | `onyx:*` commands |
| Ticks / schedule | `app.ticks()`, `app.schedule()` | Registry refresh tick (§6.4) |
| Storage | `laravel::storage` disks (`local`, `public`, `s3`) | Remote disks are pull **sources**. ORT loads from a local path. |
| Testing | `#[laravel::test]`, `for_testing(..)`, `swap_as`, fakes | `onyx::fake()` |
| ⚠ Process role | Unknown whether a provider can tell `serve` from `queue:work` from `migrate` | Needed for eager loading (§5.3) |
| ⚠ Version | The repos are on **0.3.0**. Orca pins `=0.1.4`, and the docs examples still say `0.1`. | Pin exactly to the current 0.3.x after M0 |

Edition 2024, MSRV 1.99 and MIT, all matching the framework.

---

## 3. The weights directory (the store)

### 3.1 Layout

```
storage/models/                          ONYX_PATH (default in Laravel; ./models elsewhere). Not under storage/app/public, so it is never served.
├── .gitignore                           "*" + "!.gitignore": weights never land in git
├── sentiment/                           model name: [a-z0-9][a-z0-9_-]{0,63}
│   ├── 1.0.0/                           one version, immutable once registered
│   │   ├── onyx.json                    manifest (§3.2), required
│   │   ├── model.onnx                   required, fixed name
│   │   ├── model.onnx_data              optional ONNX external data, must stay inside this directory
│   │   ├── tokenizer.json               text models (Hugging Face format)
│   │   └── LICENSE                      optional, copied from the source
│   └── 1.1.0/
└── minilm/
    └── 2024-06-01/                      versions are free labels; semver gets range matching
.tmp/                                    downloads land here, are verified, then renamed into place (atomic)
```

**Rules:**
1. **Version directories never change.** A new file means a new version. That keeps hashes, caches and audit trails honest.
2. **Fixed file names** (`model.onnx`, `tokenizer.json`). Tools never guess; the manifest can rename only `model.onnx` → anything for odd exports.
3. **Writes are atomic.** A download goes to `.tmp/`, is checked against its sha256 and inspected by ONNX Runtime, then `rename`d into place. A half-written version can never be loaded.
4. **No symlink for "current".** Which version is active is registry state (§4), not filesystem state. Symlinks break on some volumes and don't sync across servers.

### 3.2 Manifest: `onyx.json`

The manifest makes a version directory self-describing, so `onyx:sync` can rebuild the registry from disk and a directory can be copied between servers.

```json
{
  "schema": 1,
  "name": "sentiment",
  "version": "1.0.0",
  "task": "classify",
  "labels": ["negative", "neutral", "positive"],
  "files": {
    "model.onnx":     { "sha256": "9f2c…", "size": 498765432 },
    "tokenizer.json": { "sha256": "be50…", "size": 711661 }
  },
  "io": {
    "inputs":  [{ "name": "input_ids", "type": "int64", "shape": [-1, -1] }, …],
    "outputs": [{ "name": "logits", "type": "float32", "shape": [-1, 3] }],
    "opset": 17
  },
  "text":    { "max_length": 512, "pooling": "mean", "normalize": true },
  "source":  { "kind": "huggingface", "repo": "cardiffnlp/twitter-roberta-base-sentiment-latest", "revision": "<commit sha>" },
  "license": "MIT",
  "created_at": "2026-12-15T15:00:00Z"
}
```

- `io` is **written by Onyx** after ONNX Runtime opens the file. You never write it by hand.
- `task`: `classify` | `embed` | `rerank` | `tabular` | `raw`. The task picks the pre- and post-processing (lifted from Orca: softmax, mean/CLS pooling plus L2 normalization, sigmoid, raw values).
- JSON rather than TOML: `serde_json` is already in the tree, and the same document goes into a DB column as-is.

---

## 4. The registry

### 4.1 Where the truth lives

| Question | Source of truth |
|---|---|
| Which bytes exist, and what do they contain? | **Disk:** version directories and their manifests |
| Which version is active, enabled, and how it should run | **Registry** (database) |
| Which models this app needs, pinned | **Code:** declarations in `src/config/onyx.rs`, committed |

`onyx:install` turns declarations into disk plus registry. `onyx:sync` turns disk into registry. Boot checks that all three agree and says exactly what is missing.

### 4.2 Drivers

`Registry` is a trait in the core. Drivers are picked with `ONYX_REGISTRY` in Laravel, or passed to the builder in plain Rust:
- **`filesystem`** (core; the default outside Laravel): reads manifests only. The active version is the highest version, or a pin in code. Also used for tests and read-only containers. Activation writes a small `active.json` per model.
- **`database`** (the `laravel` feature; the default in Laravel apps): the tables below. Activation is shared across servers and works at runtime.
- **Later:** an `sqlx` driver in the core behind a feature, so non-Laravel apps get the same tables.

### 4.3 Tables

**As built in v0.1** (deliberately smaller than the target below; later migrations grow it):

```
onyx_models          id, name unique, active_version string null, enabled bool, updated_at
onyx_model_versions  id, model, version (unique with model), task, sha256 char(64), size, manifest text, created_at
onyx_activations     id, model (indexed), kind ('activate' | 'rollback'), from_version null, to_version, created_at
```

A NULL `active_version` means the highest registered version runs. `rollback` replays `onyx_activations` as a stack. The registry holds its own connection handle, so calls reach it from any task.

**Target:**

```
onyx_models
  id                  bigint pk
  name                string unique            -- "sentiment"
  task                string
  description         text null
  active_version_id   bigint null fk → onyx_model_versions.id
  enabled             bool default true        -- off = calls fail fast with ModelDisabled
  settings            json                     -- runtime overrides: pool, threads, timeout, eager
  created_at, updated_at

onyx_model_versions
  id                  bigint pk
  model_id            bigint fk → onyx_models.id
  version             string                   -- unique (model_id, version)
  path                string                   -- relative to ONYX_PATH, never absolute
  sha256              char(64)                 -- of model.onnx; full file list lives in manifest
  size_bytes          bigint
  manifest            json                     -- the onyx.json document
  status              string                   -- pending | ready | failed | retired
  failure             text null                -- why ONNX Runtime refused it
  created_at, activated_at null, retired_at null

onyx_activations                               -- audit trail: who switched what, when
  id, model_id, from_version_id null, to_version_id, actor string null, reason text null, created_at
```

- These are `#[model]` structs (`onyx::registry::{Model, Version, Activation}`), so apps can query them, for example for an admin page.
- **Prediction logging** (`onyx_predictions`) is opt-in and comes in v0.2. By default, results carry `meta` (model, version, sha256, duration) and the app logs what it needs.
- Migrations are forward-only, like the framework's. Table names are prefixed so they never collide.

### 4.4 Declarations (models as code)

```rust
// src/config/onyx.rs
pub fn onyx(config: &mut Config, _env: &Env) {
    let onyx = config.section_mut::<onyx::OnyxConfig>();

    onyx.model("sentiment")
        .from(Source::hugging_face("cardiffnlp/twitter-roberta-base-sentiment-latest")
            .revision("<commit sha>")            // a commit, never a branch
            .file("onnx/model.onnx").sha256("9f2c…")
            .file("tokenizer.json").sha256("be50…"))
        .version("1.0.0")
        .task(Task::Classify)
        .labels(["negative", "neutral", "positive"])
        .eager();                                // load at boot (§5.3)

    onyx.model("fraud")                          // already on disk, e.g. trained in-house
        .version("^2")                           // any registered 2.x; the registry picks the active one
        .task(Task::Tabular);
}
```

A declaration says what the app **requires**. The registry still decides which matching version is **active**, so rollback works without a deploy.

---

## 5. Runtime

### 5.1 The ort facts it is built around (from Orca's research)
- In `ort` `=2.0.0-rc.15` (ONNX Runtime 1.31), `Session::run` takes **`&mut self`**: a session can't run concurrently with itself. The maintainer declined a session pool (#469), so Onyx builds one.
- `run` is a blocking FFI call, so it must never run on Tokio worker threads.
- One ORT `Environment` per process, created once (`OnceLock`), as in Orca.
- Execution-provider registration falls back to CPU **silently**. Onyx checks registration and fails loudly when a model asks for CUDA or CoreML and doesn't get it.
- ⚠ Check in M0 whether rc.15 is still the latest, or whether 2.0 is final.

### 5.2 Session pool and worker threads

```
handler ──► onyx::model("x").classify(..)
              │ tokenize (on the blocking pool, not the reactor)
              ▼
         bounded mpsc (ONYX_QUEUE_DEPTH, default 64) ── full? ──► Error::Overloaded (503 + Retry-After)
              │
     ┌────────┴────────┐
     ▼                 ▼
 worker thread 1   worker thread N      N = pool size (default 1); each owns one &mut Session
     │                 │
     └──► oneshot reply ◄── timeout (ONYX_TIMEOUT) ──► Error::TimedOut (504)
```

- Each worker is a dedicated OS thread that owns its `Session`. No mutex, and nothing blocks Tokio.
- `pool > 1` means N copies of the weights. Memory counts that (§5.4).
- `classify_many` / `embed([..])` send **one** padded batch, using Orca's power-of-two shape buckets.
- **In-process micro-batching** (merging calls from concurrent requests into one run, with `batch(max, wait)`) comes in v0.2. It is the biggest CPU throughput win, but it isn't needed to ship.

### 5.3 Loading: when and where

A monolith runs `serve`, `queue:work`, `schedule:run` and one-off commands. Loading a 500 MB model to run `migrate` would be absurd.

| Policy | Behavior |
|---|---|
| `lazy` (default) | Loads on first call. The first request pays the load time. |
| `eager` | Loads in `boot()` for `serve` and `queue:work` only. Startup fails if the model is missing or broken, so a bad deploy never takes traffic. |
| `onyx:warm` | Loads and runs a dummy batch, for health checks and deploy hooks. |

- ⚠ M0 must find out how a provider can tell which command is running. Fallback: `ONYX_EAGER=true` set only in the serve and worker process environments.
- **Version switches** (§6.4): load the new version next to the old one, swap an `ArcSwap` pointer, and let in-flight calls finish on the old one. That gives zero dropped requests.

### 5.4 Threads and memory: the monolith budget
- **Threads.** ORT's default intra-op pool uses every core, and spins while waiting. In a web process that fights Tokio and burns CPU while idle. Defaults:
  - `intra_threads = 2` per session (`ONYX_THREADS`), `inter_threads = 1`
  - `session.intra_op.allow_spinning = 0`
  - At boot, warn when Σ(pool × threads) over eager models exceeds the core count.
- **Memory.** Every process holds its own copy. A web process plus 4 workers that all use a 500 MB model take 2.5 GB.
  - `ONYX_MEMORY_BUDGET` is checked at boot against file sizes × pool (a rough estimate, labeled as one).
  - `onyx:list` shows what is loaded in the current process.
  - Workers that never call a model never load it (lazy).
  - Idle unload (`idle_unload_after`) comes in v0.2.
- **Devices.** CPU by default. Cargo features `coreml` (Mac development) and `cuda` (one GPU in the monolith; the session mutex rule from ort #348 applies). Pick the device with `ONYX_DEVICE`.

### 5.5 Binaries and deploys
- Default: ort's `download-binaries` + `copy-dylibs`, as Orca does. `libonnxruntime` lands next to the app binary.
- Feature `system-ort` (`load-dynamic`) is for distros or images that ship their own ONNX Runtime.
- Document the Docker recipe: an x86-64-v3 baseline CPU, libc++ on Linux (pyke's builds), and `storage/models` as a volume or baked into the image followed by `onyx:sync`.

---

## 6. Public API

### 6.1 Calling models

In a plain Rust app, build the handle once:

```rust
let onyx = onyx::Onyx::builder()
    .store("models")                             // default
    .registry(onyx::registry::Filesystem)
    .build()
    .await?;
onyx::install(onyx);                             // optional: enables onyx::model(..) anywhere
```

In Laravel Rust, `OnyxServiceProvider` does this in `boot`. From there, the calls are the same everywhere:

```rust
use onyx::{Input, Task};

// Text
let c = onyx::model("sentiment").classify(&text).await?;          // Classification { label, score, scores, meta }
let cs = onyx::model("sentiment").classify_many(&texts).await?;
let e = onyx::model("minilm").embed([&a, &b]).await?;             // Vec<Embedding> (normalized by default)
let r = onyx::model("reranker").rerank(&query, &docs).top(5).await?;

// Tabular / anything with one float input
let p = onyx::model("fraud").predict(Input::values([0.2, 13.0, 1.0])).await?;

// Escape hatch: named tensors in, named tensors out
let out = onyx::model("custom").run(onyx::inputs! { "x" => tensor }).await?;

// Per call
onyx::model("sentiment").version("1.0.0").timeout(200.milliseconds()).classify(&t).await?;
```

- `onyx::model(name)` is a synchronous builder with no I/O. Awaiting it uses the installed handle, and fails with `NotInstalled` if there is none. In Laravel it works in handlers, jobs, listeners and commands.
- In Laravel, `Inject<onyx::Onyx>` works too: the provider also registers the handle as a singleton. In plain Rust, pass `Onyx` around (it is a cheap `Clone`) or put it in your Axum state.
- Every result carries `meta { model, version, sha256, duration, queued }`.
- **Jobs need nothing special.** A normal `#[job]` calls `onyx::model(..)`. Offloading to a queue is plain Laravel.

### 6.2 Errors

`onyx::Error` derives `Status`:

| Variant | HTTP |
|---|---|
| `ModelNotFound`, `ModelDisabled`, `NoActiveVersion` | 503 |
| `Overloaded` | 503 + `Retry-After` |
| `TimedOut` | 504 |
| `InvalidInput` (wrong task, empty input, shape mismatch) | 422 |
| `Integrity` (sha256 mismatch, file missing) | 500, logged loudly |
| `Runtime` (ORT error) | 500 |

### 6.3 Typed models (v0.2)

```rust
#[onyx::model("sentiment", task = classify)]
pub struct Sentiment;            // Sentiment::classify(&text) -> Classification<SentimentLabel>
```

### 6.4 Registry API

```rust
onyx::registry().activate("sentiment", "1.1.0").by("deploy-bot").await?;
onyx::registry().rollback("sentiment").await?;        // previous activation from onyx_activations
onyx::registry().versions("sentiment").await?;
```

Other servers notice an activation through a refresh tick: they compare `onyx_models.updated_at` every `ONYX_REFRESH` seconds (default 10) and hot-swap (§5.3). Broadcasting comes later if 10 s ever matters.

---

## 7. Commands

Every command is a thin wrapper around a core function (`onyx::store::pull`, `onyx::store::verify`, …), so non-Laravel apps can call the same operations from their own code. A standalone `onyx` CLI binary for non-Laravel projects comes later (§12).

In Laravel Rust. **In v0.1:** `onyx:list`, `show`, `import <path>` (local files; `pull` from remote sources comes next), `sync`, `activate`, `rollback`, `enable`, `disable`, `verify`, `warm`, `predict`.

| Command | Does |
|---|---|
| `onyx:pull <source> --name= --version= [--activate]` | Fetch from `hf://repo@rev/path`, `https://…` or a local path (core), or a Laravel `storage` disk such as `disk://s3/models/x.onnx` (integration only). Then verify, inspect, write the manifest, move into the store and register. |
| `onyx:install` | `onyx:pull` for every declaration that is missing. This is the deploy step. Idempotent. |
| `onyx:sync [--prune-missing]` | Scan disk, register unknown versions, and report registry rows whose files are gone. |
| `onyx:list` | Name, active version, task, size, status, and whether it's loaded in this process. |
| `onyx:show <name> [--version=]` | Manifest, IO schema, activation history |
| `onyx:activate <name> <version>` / `onyx:rollback <name>` | Switch versions, with an audit row |
| `onyx:verify [name]` | Re-hash files against the registry |
| `onyx:predict <name> "<text>" [--json]` | Quick manual check |
| `onyx:warm [name]` | Load and run one dummy batch. Exits non-zero on failure. |
| `onyx:bench <name> [--n=] [--concurrency=]` | p50/p95 latency and throughput on this machine (v0.2) |
| `onyx:prune [--retired] [--older-than=]` | Delete files of retired versions, after confirmation |

`HF_TOKEN` is read from the env for gated repositories and never logged.

---

## 8. Configuration

| Env | Default | Purpose |
|---|---|---|
| `ONYX_PATH` | `storage/models` | Store root |
| `ONYX_REGISTRY` | `database` | `database` or `filesystem` |
| `ONYX_DEVICE` | `cpu` | `cpu`, `coreml`, `cuda`, `cuda:1` |
| `ONYX_THREADS` | `2` | intra-op threads per session |
| `ONYX_POOL` | `1` | sessions per model |
| `ONYX_QUEUE_DEPTH` | `64` | pending calls per model before `Overloaded` |
| `ONYX_TIMEOUT_MS` | `5000` | default call budget, queue wait included |
| `ONYX_VERIFY` | `true` | re-hash a version's files before loading it |
| `ONYX_EAGER` | none | models to load at boot, comma-separated; boot fails if one can't load |
| `ONYX_REFRESH` | `10s` | registry poll interval, `0` = off |
| `ONYX_MEMORY_BUDGET` | none | boot-time check |
| `ONYX_MAX_DOWNLOAD` | `4GB` | refuse bigger pulls |

Per-model overrides go in the declaration (`.pool(2).threads(4).timeout(..)`) or in `onyx_models.settings`. Precedence: registry > declaration > env.

---

## 9. Security

- **Trust boundary.** An ONNX file is executable logic. Load only from pinned sources: a sha256 is required for every remote pull, and a Hugging Face `revision` must be a commit, not a branch.
- **Custom-op libraries are never registered.**
- **External data.** Onyx parses the graph's external-data `location` entries. Absolute paths, `..`, and paths outside the version directory are refused before ORT opens the file.
- The store lives outside `public`. Onyx adds no HTTP routes in v0.1: registry changes happen through the CLI or code.
- Downloads have a size cap, a temp directory with atomic rename, and no redirects to non-HTTPS URLs.
- Licenses are copied into the manifest, so `onyx:list --licenses` can answer "what are we shipping?".

---

## 10. Testing and quality

- `onyx::fake()` → `.returns("sentiment", Classification::label("positive"))`, `.assert_called("sentiment", 2)`, `.assert_not_called(..)`. Fakes are built in `register`, so no ORT is needed in app tests.
- **Fixtures.** Tiny models in `fixtures/models/` (an MLP of a few KB, and a tiny BERT of about 1 MB with tokenizer) plus a script to regenerate them, so the real-ORT tests run in CI in seconds.
- **Testbed.** A Laravel Rust app in `testbed/` (as in Orca) that exercises migrations, commands, eager boot and hot-swap end to end.
- **CI.** Linux x64 and macOS arm64, `clippy -D warnings`, and `unsafe_code = "forbid"`.

---

## 11. Repository layout

```
onyx/                              (this folder is still onnx-plugin-laravel-rust)
├── Cargo.toml                     workspace: resolver 3, edition 2024, MSRV 1.99, exact pins for laravel-rust and ort
├── crates/
│   └── onyx-ml/                   [lib] name = "onyx"; Laravel Rust only with the `laravel` feature
│       ├── build.rs               rerun-if-changed=database/migrations
│       ├── database/migrations/   onyx_models, onyx_model_versions, onyx_activations
│       └── src/
│           ├── lib.rs             re-exports; install(), model()
│           ├── onyx.rs            Onyx, builder, ModelCall, hot swap
│           ├── store.rs           layout, manifest, atomic imports
│           ├── registry.rs        Registry trait, filesystem driver
│           ├── runtime/           environment, session pool, workers, pre/post-processing (from Orca)
│           ├── error.rs
│           └── laravel/           feature `laravel`: provider, config, database registry, commands
├── fixtures/models/
├── examples/axum/                 plain Rust usage, no Laravel
├── testbed/                       Laravel Rust app
└── docs/
```

**Features:**

| Crate | Default | Optional |
|---|---|---|
| `onyx-ml` | none in v0.1 (`pull` later: HTTPS downloads via reqwest with rustls) | `laravel`; later `coreml`, `cuda`, `system-ort`, `sqlx` |

---

## 12. Milestones

### M0: spikes (2–3 days)
1. Laravel Rust 0.3: confirm the provider, migrations-from-package, `section_mut` and command-discovery APIs, and what changed since Orca's 0.1.4.
2. Can a provider tell `serve` from `queue:work` from other commands? (eager loading, §5.3)
3. A session pool on dedicated threads under `serve` with 200 concurrent requests: p95 latency, CPU while idle with spinning off versus on.
4. ort: latest release; whether `commit_from_file` handles external data in the version directory; whether hot swap frees the old session's memory.

### v0.1: usable in a real app
- Store, manifest, atomic pulls from HF, URL, disk and path
- `database` and `filesystem` registries, migrations, activation and rollback with audit
- CPU runtime: session pool, bounded queue, timeouts, lazy and eager loading, hot swap
- Tasks: classify, embed, rerank, tabular, raw
- Commands: pull, install, sync, list, show, activate, rollback, verify, predict, warm
- `onyx::fake()`, fixtures, testbed, docs

### v0.2
- In-process micro-batching
- Idle unload and memory budget enforcement
- `coreml` and `cuda` features
- Typed models macro
- `onyx:bench`
- Opt-in prediction log

### v0.3
- A standalone `onyx` CLI for non-Laravel projects (pull, list, verify, activate, predict)
- An `sqlx` registry driver in the core
- Image preprocessing for vision models
- An optional Inertia admin page (model list, activate and rollback)
- Orca's `onnx` driver moves onto Onyx's runtime

---

## 13. Decisions (all recommendations accepted, 2026-12-15)

1. **Relationship to Orca.** The recommendation is a standalone crate that lifts Orca's ONNX code now, with Orca depending on it later. The alternative is an "Orca lite" mode inside Orca.
2. **Is the database registry the default?** The recommendation is yes, with the `filesystem` driver as the fallback.
3. **Which models first?** Text (classify, embed, rerank) is nearly free thanks to Orca. Tabular is trivial. Vision needs image preprocessing.
4. **Versioning.** Free labels with semver matching when they parse (recommended), or semver only.
5. **Runtime uploads.** Should apps be able to register models at runtime (for example a model trained in-house and uploaded through an admin page), or only through the CLI and deploys?
6. **The name** (§14).

---

## 14. Name

**Decided:** the project is **Onyx**. It reads as ONNX, and code reads `onyx::model("x")`.

**Crate names** (checked on crates.io on 2026-12-15):
- The bare `onyx` is taken by an unrelated game engine (0.2.0, last updated 2017). So the core is published as **`onyx-ml`** with `[lib] name = "onyx"`, and code still reads `onyx::…`. Other free fallbacks: `onyx-runtime`, `onyx-inference`, `onyx-onnx`. (`onyx-rs` and `onyx-core` are taken.)
- The Laravel integration is the **`laravel` feature** of `onyx-ml`, documented as "Onyx for Laravel Rust", which follows the policy's "X for Laravel" pattern.

**Trademark.** Laravel's [trademark policy](https://laravel.com/legal/trademark) says any name starting with "Laravel" needs their permission. Its approved naming pattern is "X for Laravel". So:
- The project is never called "Laravel Onyx".
- The docs describe the integration as "Onyx for Laravel Rust".
- No domain uses "laravel".
- The README says it is not affiliated with or endorsed by Laravel.

The same question applies to Laravel Orca (`laravel-orca`), which is open.
