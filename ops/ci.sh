#!/usr/bin/env bash
# CI steps (GitHub Actions runs them, .github/workflows/ci.yml; they run the same on any Linux box with the pinned
# toolchain and Python 3 with numpy, pillow, pytest and safetensors).
#
#   bash ops/ci.sh check   fmt, clippy at max, workspace tests, vocabulary, PTX current; then the native extension,
#                          the shim tests, the decision replay on the committed train fixture and the generic
#                          library's Python tests (python/tests: the Python build, and the compiled one through the shim)
#   bash ops/ci.sh wheel   the stamped x86_64 extension (ops/build-ext.sh), its glibc floor and an import (the import
#                          only on an x86_64 host); pip-installs the pinned zig and cargo-zigbuild
set -euo pipefail
cd "$(dirname "$0")/.."
target_dir() { cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])'; }
step() { printf '\n== %s\n' "$*"; }

case "${1:-}" in
  check)
    step fmt;        cargo fmt --all --check
    step clippy;     cargo clippy --workspace --all-targets --locked -- -D warnings
    step test;       cargo test --workspace --locked
    step vocabulary; bash ops/vocab-check.sh --self-test && bash ops/vocab-check.sh
    step bridge;     python3 -m unittest ops/tests/test_bridge.py ops/tests/test_bridge_touch.py -v
    step ptx;        python3 ops/gen-ptx.py --check
    step extension;  cargo build --release --locked -p jl-py
    w=$(mktemp -d); mkdir -p "$w/shim" "$w/models"
    cp "$(target_dir)/release/libjane_lib.so" "$w/shim/jane_lib.abi3.so"
    cp models/hand_r1.json "$w/models/"
    step backbone;   python3 ops/fetch-backbone.py "$w/models/resnet18.safetensors"
    step shim;       JL_SHIM="$w/shim" JL_MODELS="$w/models" python3 -m unittest ops/tests/test_shim.py -v
    step replay;     python3 ops/tests/replay.py --fixture ops/tests/fixtures/replay --models "$w/models" --shim "$w/shim"
    step generic;    JL_SHIM="$w/shim" JL_MODELS="$w/models" python3 -m pytest -q python/tests
    ;;
  wheel)
    # zig 0.17.0: ziglang 0.17.0 itself was yanked on PyPI (no x86_64 wheel); 0.17.0.post0 carries the same zig
    step zig;        python3 -m pip install --quiet --break-system-packages ziglang==0.17.0.post0 cargo-zigbuild==0.23.4
    step build;      bash ops/build-ext.sh dist/x86_64
    so=dist/x86_64/jane_lib.abi3.so
    step digest;     python3 ops/so-digest.py "$so"   # per-section sha256 + embedded paths: compare two hosts' builds
    step glibc;      floor=$(objdump -T "$so" | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -n1); echo "$floor"
    case "$floor" in GLIBC_2.1[0-7]|GLIBC_2.[0-9]) ;; *) echo "needs $floor (> 2.17)" >&2; exit 1 ;; esac
    if [ "$(uname -m)" = x86_64 ]; then
      step import;   (cd dist/x86_64 && python3 -c 'import jane_lib, json; print(json.dumps(jane_lib.build_info()))')
    else
      step import;   echo "skipped: $(uname -m) host cannot load the x86_64 extension"
    fi
    ;;
  *) echo "usage: ops/ci.sh check|wheel" >&2; exit 2 ;;
esac
