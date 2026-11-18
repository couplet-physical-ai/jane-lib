# ops: building and checking jane-lib (not part of the library)

Everything here is operations: the devbox caps, bench boxes, the cross build, the box-run CI and the parity runs.
It is excluded from what the library's readers see (`ops/vocab-check.sh` checks everything else).

## Devbox (aarch64, <= 4 cores / 8 GB)

```bash
source ops/devbox-env.sh                     # CARGO_HOME / CARGO_TARGET_DIR / zig cache on /data/jane-hegemon/jlib-cache, 4 jobs
JL_TIMEOUT=1200 ops/capped.sh cargo clippy --workspace --all-targets -- -D warnings
JL_TIMEOUT=1200 ops/capped.sh cargo zigbuild --target x86_64-unknown-linux-gnu.2.17 -p jl-py --release
```

`ops/capped.sh` refuses to start below 16 GB available (`jh-memok 16`) and runs the command in a
`systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G` scope under `timeout`.
