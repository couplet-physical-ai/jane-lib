# jane-lib: the bench library in Rust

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
cargo clippy --workspace --all-targets -- -D warnings      # the lint gate
cargo build -p jl-py --release                              # native extension (target/release/libjane_lib.so)
cargo zigbuild --target x86_64-unknown-linux-gnu.2.17 -p jl-py --release   # the shipped x86_64 abi3 extension
```

The extension is installed as `library/jane_lib.abi3.so` inside a library package next to a tiny `library/rK.py`
whose `make(sup)` calls `jane_lib.make(...)`. Operations (devbox caps, bench boxes, CI on a box): `ops/README.md`.

## End-to-end tests

Only end-to-end tests, no unit-test sprawl:

1. **Decision replay** (`ops/tests/replay.py`): every recorded decision point of the train-split shift logs is put to
   the Python round-1 library and to the Rust port; the answers (monitor, hold, accept, decide, default_decide) must
   agree. How to run: `ops/README.md`, "Decision replay".
2. **One live P4a run through the shim** (`ops/tests/live_p4a.sh`): one P4a procedure on a bench box with the Rust
   library loaded through `jane_lib`; it must complete and report the library's version. How to run:
   `ops/README.md`, "Live run".
