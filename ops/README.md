# ops: building and checking jane-lib

Operations, not library code: local build settings, the reproducible extension build, the GPU kernels' PTX, the checker's
backbone weights, and the tests that need Python (the shim, the decision replay, checker parity). The whole repository,
`ops/` included, passes the vocabulary check (`bash ops/vocab-check.sh`); the list itself is kept encoded
(`ops/vocabulary.b64`), and `--same-as FILE` checks it against its owner's plain copy.

## Small build machines (the library was developed on an aarch64 box capped at 4 cores / 8 GB)

```bash
source ops/env.sh                            # CARGO_HOME / CARGO_TARGET_DIR / zig cache in ../jlib-cache, 4 jobs
JL_TIMEOUT=1200 ops/capped.sh cargo clippy --workspace --all-targets -- -D warnings
JL_TIMEOUT=1200 ops/capped.sh cargo test --workspace
```

`ops/env.sh` only sets defaults (each can be overridden from the environment). `ops/capped.sh` refuses to start
below 16 GB available (`JL_MIN_FREE_GB`) and runs the command in a
`systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G` scope under `timeout`. Neither is needed for a plain
`cargo test --workspace`.

## The shipped extension (x86_64, reproducible, stamped)

```bash
JL_TIMEOUT=2400 ops/capped.sh ops/build-ext.sh dist/x86_64     # jane_lib.abi3.so + .sha256 + build.json
```

Pinned zig 0.17.0 and cargo-zigbuild 0.23.4 (refuses others), `--locked`, glibc 2.17 symbols, `-C
target-cpu=x86-64-v3` (AVX2 + FMA: every instance type in the fleet), build paths remapped, `SOURCE_DATE_EPOCH` = the
commit time. `jane_lib.build_info()` carries the build id, git sha (`-dirty` for uncommitted tracked changes),
target, cpu level, toolchain and the `Cargo.lock` sha256; `build.json` beside the `.so` says the same. Without a
`.git` (CI), `JL_GIT_SHA` and `SOURCE_DATE_EPOCH` come from the environment.

## Models

- `ops/fetch-backbone.py OUT.safetensors [--from FILE.pth]`: the checker's backbone (torchvision's published
  ResNet-18, `resnet18-f37072fd.pth`), downloaded, hash-checked, converted without torch (a restricted unpickler)
  and hash-checked again: the bytes the library ships (`0f8bfa1e…`).
- `models/hand_r1.json`: the r1 logistic head (and band) over the backbone's features.

## Checker settings

Read from the environment when a checker loads (`jl-skills/src/checker/mod.rs`):

| variable | values | default |
|---|---|---|
| `JL_CHECKER_DEVICE` | `auto` (the GPU when usable, else the CPU), `cpu`, `gpu` (or fail to load) | `auto` |
| `JL_CHECKER_THREADS` | threads for the resize and a CPU forward pass (once per process) | `2` |
| `JL_CHECKER_REUSE` | `exact` (identical frame or resized image: the same answer, bit for bit), `off`, `delta:<x>` (also a resized image within mean abs diff x: **changes answers**) | `exact` |

- The generic build records them in `Library.build` (`generic-rs-3+gpu+threads=2+reuse=exact`), and on a GPU what
  its numbers depend on besides the code: multiprocessors (they set the late layers' reduction splits, so the order
  of their sums), compute capability and driver (it compiles the PTX): `...+sms=58+cc=12.0+driver=12.8`. Features
  differ by about 1e-6 between GPUs that differ in these; one GPU gives the same bits on every run.
  `checker_stats()` reports them too (`gpu_sms`, `gpu_cc`, `gpu_driver`). The Python build records its device
  (`generic-py-3+gpu`).
- A value that cannot be read is replaced by the default, logged once (`jane_lib` channel, warning) and counted as
  `input` in the first `take_errors()` of every library made under it (r1-rs and generic-rs; generic-py for
  `JL_CHECKER_DEVICE`). Never silently.
- **C2 and every paired comparison pin `JL_CHECKER_REUSE=exact`** (or leave it unset) on every lane, and set
  `JL_CHECKER_DEVICE` the same for all four libraries. `delta` reuse is a different library under the same name
  (r1-rs's build string does not show it).

## Frames in monitor and hold

monitor and hold release the interpreter lock while the checker runs, so they read **copies** of the frames
(`jl-py` `conv::frames_copied`): numpy's borrow flag stops other Rust code from writing an array, not another Python
thread (a camera reader refilling its buffer), and the supervisor does not promise a fresh array per tick. The other
hooks hold the lock and read the arrays in place. Measured cost (640x480 RGB frames, `monitor` on a frame the checker
answers from its cache, 2,500 calls, p50):

| machine | top camera only | three cameras (the supervisor's `top`, `wrist_l`, `wrist_r`) |
|---|---|---|
| aarch64 dev machine | 0.026 -> 0.045 ms (+0.019) | +0.075 ms |
| g7.8xlarge host CPU (x86_64, the lanes) | 0.029 -> 0.081 ms (+0.052) | 0.030 -> 0.266 ms (+0.236) |

The supervisor asks every 1/3 s, so three cameras cost 0.07 % of a tick. Reusing the copy buffers between calls
was tried and changes nothing (the cost is memory bandwidth, not allocation).

## Checker parity between the builds

Measured on the replay fixture's 229 top frames (`python/tests/test_checker.py` runs the CPU half in CI):

| pair | max abs diff P(hand) | max abs diff features | same side of every edge |
|---|---|---|---|
| generic-py CPU vs compiled CPU (aarch64 dev machine, x86) | 6.3e-6, 3.7e-6 | 5e-6, 8.6e-6 | 229 / 229 |
| generic-py GPU, full fp32 (`fp32_forward`) vs compiled GPU | 1.3e-5 | 1.5e-5 | 229 / 229 |
| generic-py GPU, TF32 (torch's default, before `fp32_forward`) vs compiled GPU | 3.7e-3 | 4.9e-3 | 229 / 229 |
| compiled GPU vs compiled CPU | 3.9e-6 | 4.2e-6 | 229 / 229 |
| torch GPU fp32 vs torch CPU (cuDNN's own algorithms) | 1.1e-5 | 1.5e-5 | 229 / 229 |

GPU: RTX PRO 4500 Blackwell (82 SMs, cc 12.0, driver 580 / CUDA 13.0), torch 2.11. The builds' remaining
difference is that of two fp32 convolution codes; the compiled GPU path is bit-identical run to run.

## GPU kernels

`jl-gpu/kernels/backbone.cu` is compiled to `backbone.ptx` (virtual `compute_70`, embedded in the extension) by
`python ops/gen-ptx.py` (needs libnvrtc: `pip install nvidia-cuda-nvrtc-cu12`); `--check` fails when the PTX is stale.

## GPU check (on a GPU box)

CI has no GPU. `ops/tests/gpu_check.py --shim DIR --models DIR` runs on a GPU box: the checker loads on the GPU and
on the CPU in one process, every fixture frame goes through both, and it passes when the features and P(hand)
differ by at most 1e-5, every confident / pause choice agrees, and the GPU checker ran every forward on the GPU with
no fallback (`gpu_failures == 0`). Exit 0 pass, 1 fail, 3 no usable GPU. Measured on a g7 (RTX PRO 4500 Blackwell):
features 4.2e-6, P(hand) 3.9e-6, 229 / 229 agree. The gates that check a package on a GPU box should run it after
the extension is installed (that wiring lives with those gates, outside this repository).

## Reproducible builds

- Two builds of one commit on one machine in different source directories and fresh target directories give the same
  `so_sha256` (9a0962b: `5a2d3841…`). No build-directory path reaches the file: `ops/so-digest.py FILE.so` lists
  the embedded path prefixes (`/cargo/registry/…`, `/rustc/<hash>/…`, `/jane-lib/…` after the remaps).
- The original CI's wheel of the same commit differed (`b6f5fa8b…`, same build id). The wheel step prints
  `ops/so-digest.py` (per-section sha256 and paths) so the differing sections can be read off against a local build;
  the likely causes were that CI's crate cache (restoring crates compiled elsewhere) or its registry path. This was
  never closed: a package's bytes are those of the host that built it, recorded in `build.json` (`so_sha256`,
  `build_id`).
- `SOURCE_DATE_EPOCH` is the commit time when the build has `.git`, else whatever the caller passes, else `null` in
  `build.json` (CI has no commit time). Nothing in the build reads it, so the bytes do not depend on it.

## Tests that need Python

```bash
# the shim as the supervisor sees it: answers, failure counting (take_errors), the checker, recovery code
JL_SHIM=DIR JL_MODELS=DIR python -m unittest ops/tests/test_shim.py -v

# decision replay of the Rust port on the committed fixture (recorded answers of the Python r1; no lab tree)
python ops/tests/replay.py --fixture ops/tests/fixtures/replay --models DIR --shim DIR

# the same replay live, both libraries, on train shift-log days (needs the lab tree and torch)
python ops/tests/replay.py --lab LAB --models DIR --shim DIR [--limit N] DAY_DIR ...

# re-record the fixture from train cells (Python r1 only; points whose text matches the vocabulary are left out)
python ops/tests/replay.py --lab LAB --record ops/tests/fixtures/replay CELL_DIR ...

# checker parity against the fit-time Python code; --ref: the lab module that defines HandJudge
#   (grep -l 'class HandJudge' LAB/learning/novel/*.py)
python ops/tests/parity_checker.py --lab LAB --ref MODULE --models DIR [--device cpu|cuda] FRAME.jpg ...
```

The fixture (`ops/tests/fixtures/replay/`): 11 P4a cells of the train block from three shift-log days, every monitor
(top frame), inline-check and decision point in log order; `points.jsonl` holds the inputs and the Python r1's answers,
`frames/` the top-camera images by content hash.

## CI

GitHub Actions, `.github/workflows/ci.yml`, on GitHub-hosted `ubuntu-latest` runners (x86_64): every push and every
pull request runs `check` (`bash ops/ci.sh check`: fmt, clippy at max, the workspace tests, the vocabulary check and
its self-test, the PTX check, then the native extension with the shim tests, the fixture replay and the Python
tests), `wheel` (`bash ops/ci.sh wheel`: the stamped x86_64 extension by `ops/build-ext.sh`, its glibc floor and an
import) and `gitleaks` (a secret scan of the whole history). Python packages for `check`: numpy, pillow, pytest.
