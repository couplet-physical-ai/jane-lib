# jane-lib

Jane's fast layer: the Rust library (with a Python shim) that Jane's supervisor asks at every monitor tick, hold,
inline check and decision point. The whole system, the controller around this library and the experiment's report
are in [couplet-physical-ai/jane-hegemon](https://github.com/couplet-physical-ai/jane-hegemon).

**Status:** research code, published as it stood when the experiment ended (December 2026). It is not maintained as a
product and has no releases. Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

## Quickstart

Needs Linux (x86_64 or aarch64), [rustup](https://rustup.rs) and Python 3.10 or newer. The toolchain (Rust 1.99.0
with clippy and rustfmt) is pinned in `rust-toolchain.toml`; rustup installs it on first use.

```bash
cargo test --workspace                     # the Rust crates
cargo build -p jl-py --release             # the Python extension (PyO3, abi3): target/release/libjane_lib.so
mkdir -p shim && cp target/release/libjane_lib.so shim/jane_lib.abi3.so
(cd shim && python3 -c 'import jane_lib, json; print(json.dumps(jane_lib.build_info()))')

python3 -m pip install numpy pillow pytest
bash ops/ci.sh check                       # everything CI runs (below)
```

`ops/ci.sh check` runs fmt, clippy at max, the workspace tests, the vocabulary check, the PTX check, then builds the
extension and runs the shim tests, the decision replay on the committed fixture and the Python tests. It downloads
torchvision's published ResNet-18 weights from download.pytorch.org once per run (converted without torch); tests
that need torch skip when it is not installed. No GPU or CUDA toolkit is needed: the GPU checker loads the CUDA driver
at run time and falls back to the CPU. `bash ops/ci.sh wheel` builds the stamped x86_64 extension (it pip-installs the
pinned zig and cargo-zigbuild). CI is GitHub Actions (`.github/workflows/ci.yml`): `check`, `wheel` and a gitleaks
scan. More on builds and tests: [`ops/README.md`](ops/README.md).

## The library

The robot's fast layer: the library the supervisor asks at every monitor tick, hold, inline check and decision
point. It answers in microseconds from typed inputs, and only the robot's own Python stack stays Python.

| crate | what |
|---|---|
| `jl-core` | the typed decision points: observations (zero-copy frames, sensors, caption, the routine's notes), answers and actions, the failure taxonomy (`FailureStage`, one exhaustive enum), bounded counters (`bounded::{Counter, Limit, NoRepeat}`), the `Routine` trait (what the routine exposes: notes, encoders, planners, perception, candidate filters, `bridge`) and the `Library` trait (the five hooks). No task strings. |
| `jl-skills` | task-agnostic skills: failure-stage adapters, recovery strategies, geometry, learned checkers (`make_generic` is the shim's entry point). |
| `jl-tasks/p4a` | the per-task pattern: P4a's id, stations and object, nothing else. |
| `jl-r1` | the faithful port of the round-1 library (same decisions, same checker, same recovery steps). |
| `jl-py` | the `PyO3` abi3 shim (`jane_lib`): `make(sup, "r1", models)` and `make_generic(sup, bridge, models_dir)` return an object with the supervisor's five hooks; recovery code comes back as a callable `run(sup, ex)`. |

## The five hooks

| hook | supervisor call | Rust | answer |
|---|---|---|---|
| monitor | `monitor(frames, sensors, stage)` | `Library::monitor(&Observation)` | `MonitorAnswer {probs, hand, confident}` |
| hold | `hold(frames, sensors, stage)` | `Library::hold(&Observation)` | `HoldAnswer {hand, confident}` |
| accept | `accept(wid, reason, sensors, frames, stage)` | `Library::accept(&AcceptQuery, &mut R)` | `AcceptAnswer {go_on, p, confidence, rule, run}` |
| decide | `decide(task, verdict, att, history, sensors, frames, stage)` | `Library::decide(&DecisionPoint, &mut R)` | `Decision` (`Step::Retry {kind, pre, run, keep_pose}` / `WaitClear` / `GiveUp`) |
| default_decide | `default_decide(task, verdict, att)` | `Library::default_decide(&DecisionPoint, &mut R)` | `Decision` |

`Ok(None)` (or an `Err`, which the supervisor logs) means "no answer". Only a retry can carry recovery code; a
give-up or a wait cannot, by construction.

**generic: monitor and hold differ.** monitor answers only a sure hand (`confident: true`), or nothing. hold answers
an unsure hand too, as `confident: false`; a hold starts only after a sure hand. With no slower layer, the supervisor
keeps waiting while the answered hand is at or above its clear gate, 0.3. A checker that fails gives no answer to
either hook. See [`docs/design-generic.md`](docs/design-generic.md), section 8.

## Quality rules (in place of proofs)

- Clippy at maximum: `all`, `pedantic`, `nursery`, `cargo` denied, plus the restriction lints `unwrap_used`,
  `expect_used`, `panic`, `indexing_slicing`, `arithmetic_side_effects`, `float_cmp`, `as_conversions`,
  `wildcard_enum_match_arm` (no `_` arm on any enum), `unreachable`, `todo`, `unimplemented`, `exit`, `dbg_macro`,
  `print_stdout`/`print_stderr`, `string_slice`, `get_unwrap`, `unwrap_in_result`, `panic_in_result_fn`,
  `lossy_float_literal`, `float_cmp_const`, `mem_forget`, `rc_mutex`, `undocumented_unsafe_blocks`,
  `multiple_unsafe_ops_per_block`; rustc `unsafe_code`, `missing_debug_implementations`, `unreachable_pub`,
  `unused_qualifications`, `rust_2018_idioms` denied; `-D warnings`. Config: `[workspace.lints]` in `Cargo.toml`.
- Workspace-level `allow`s, each with its reason in `Cargo.toml`:
  - `clippy::multiple_crate_versions`: transitive duplicates inside the dependency graph (candle, `PyO3`) that this
    workspace cannot unify.
  - `clippy::redundant_pub_crate`: contradicts rustc's `unreachable_pub`, which is denied; private-module items are
    `pub(crate)`.
- Local `allow`/`expect`s carry `reason = "..."` at the item.
- `#![forbid(unsafe_code)]` in every crate root but `jl-py`, which denies it (the `PyO3` macros expand to FFI glue;
  no hand-written `unsafe`).
- Exhaustive enums, newtypes (`Prob`, `Yaw`, ids), bounded counters, recovery code only on retries.

## Build

```bash
cargo clippy --workspace --all-targets -- -D warnings      # the lint gate (clippy at max: the workspace [lints])
cargo build -p jl-py --release                              # native extension (target/release/libjane_lib.so)
ops/build-ext.sh dist/x86_64                                # the shipped x86_64 abi3 extension, stamped (ops/README.md)
```

CI runs all of it on GitHub Actions (`.github/workflows/ci.yml` → `ops/ci.sh check` and `ops/ci.sh wheel`).

## Packages: loader name, version and build

A library package is `{library/rK.py, library/jane_lib.abi3.so, models/*}`; the supervisor loads
`<package>.library.rK` and calls its `make(sup)`.

- The **loader name** `rK.py` is the package's round: K counts the nights that produced it (a base package is
  round 1), whatever library family it carries.
- `Library.version`, reported in every shift's results, is the loader's name. The loader passes its own module
  name (`loader=__name__.rpartition(".")[2]`), so a copy of the loader as `r2.py` reports `r2`. The shift results,
  the night's records and the library history therefore name the same thing.
- `Library.build` names the build that answered:
  - `r1-rs`: the faithful port of round 1, `jl-r1`, packaged by `jl-r1/package/assemble.py`;
  - `generic-rs-N`: the generic library, `jl-skills`, revision N, with the checker's device, thread count and
    reuse policy appended, and on a GPU its multiprocessors, compute capability and driver, e.g.
    `generic-rs-3+gpu+threads=2+reuse=exact+sms=58+cc=12.0+driver=12.8` (`generic-rs-3+cpu+threads=2+reuse=exact`).
- The **hybrid** package (`hybrid-rs`, loader `python/package/hybrid_rs.py`, assembled by `python/assemble.py`)
  carries both: `make(sup)` asks the round-1 port's own procedure gate (`jane_lib.r1_decides(sup.task)`, i.e.
  `jl_r1::decides_for`) once per shift and returns the round-1 port (`build` `r1-rs`) for its procedure and the
  generic library (`build` `generic-rs-N...`) for every other, or none. Nothing else chooses between them. Its
  `models/` holds the head under both names (`hand.json`, `hand_r1.json`). `python/tests/test_hybrid.py` checks that
  each answers the committed replay fixture exactly as that library does.
- `jane_lib.build_info()` (and `library/jane_lib.build.json` in an r1-rs package) says which commit and toolchain
  built the extension.

Crates the night's code gate treats as lab code (not edited by the night; the only ones where `unsafe` may appear):
`jl-py` (`jl-py/`) and `jl-gpu` (`jl-gpu/`).

## End-to-end tests

1. **Decision replay** (`ops/tests/replay.py`): the recorded decision points of train-split shift logs are put to
   the Python round-1 library and to the Rust port; the answers (monitor, hold, accept, decide, the task gate,
   default_decide) must agree. In CI on a committed fixture (11 train cells, 288 points, the Python answers
   recorded); live against the Python library on every train day. How to run: `ops/README.md`.
2. **Live P4a runs through the shim**: P4a cells on a bench box with the r1-rs package and the Python r1 beside it
   (paired: the same cells, interleaved on the same boxes), through the robot's own lanes; every cell must be valid
   and report the library's version, its failure counts and the checker's device. These runs are driven by the
   controller repository's paired-library runner (its `stage/libeval.py`), which owns the boxes and the cells; this
   repository provides the packages (`jl-r1/package/assemble.py`).
3. **The shim and the generic library** (`ops/tests/test_shim.py`, `python/tests`): hook answers, failure
   counting, the checker, recovery code; the generic library's Python and compiled builds on scripted cases.
