# ops: building and checking jane-lib

Operations, not library code: the devbox caps, the reproducible extension build, the GPU kernels' PTX, the checker's
backbone weights, and the tests that need Python (the shim, the decision replay, checker parity). The whole repository,
`ops/` included, passes the vocabulary check (`bash ops/vocab-check.sh`); the list itself is kept encoded
(`ops/vocabulary.b64`), and `--same-as FILE` checks it against its owner's plain copy.

## Devbox (aarch64, <= 4 cores / 8 GB)

```bash
source ops/devbox-env.sh                     # CARGO_HOME / CARGO_TARGET_DIR / zig cache in ../jlib-cache, 4 jobs
JL_TIMEOUT=1200 ops/capped.sh cargo clippy --workspace --all-targets -- -D warnings
JL_TIMEOUT=1200 ops/capped.sh cargo test --workspace
```

`ops/capped.sh` refuses to start below 16 GB available and runs the command in a
`systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G` scope under `timeout`.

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

## GPU kernels

`jl-gpu/kernels/backbone.cu` is compiled to `backbone.ptx` (virtual `compute_70`, embedded in the extension) by
`python ops/gen-ptx.py` (needs libnvrtc: `pip install nvidia-cuda-nvrtc-cu12`); `--check` fails when the PTX is stale.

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

Roadrunner (Woodpecker + Dagger), `.woodpecker/ci.yaml`: every push to main and every pull request runs `rust`
(fmt, clippy at max, the workspace tests, the vocabulary check and its self-test, the PTX check, then the native
extension with the shim tests and the fixture replay) and `wheel` (the stamped x86_64 extension by
`ops/build-ext.sh`). Check builds with `gh rr status` / `gh rr watch` / `gh rr logs`.
