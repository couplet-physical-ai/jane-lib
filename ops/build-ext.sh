#!/usr/bin/env bash
# The shipped extension: jane_lib.abi3.so for x86_64 Linux (glibc >= 2.17, x86-64-v3: AVX2/FMA, every fleet type),
# built reproducibly and stamped with what built it.
#
#   ops/build-ext.sh [OUT_DIR]        (default dist/x86_64)
#
# - pinned zig / cargo-zigbuild (refuses others), --locked, SOURCE_DATE_EPOCH = the commit time, build paths remapped;
# - build_info() in the extension carries: git sha (+ "-dirty" for uncommitted tracked changes), target, cpu level,
#   toolchain, Cargo.lock sha256, and a build id over all of them;
# - OUT_DIR gets jane_lib.abi3.so, its .sha256 and build.json (the same facts).
set -euo pipefail
cd "$(dirname "$0")/.."
ZIG_PIN=0.17.0
ZIGBUILD_PIN=0.23.4
TARGET=x86_64-unknown-linux-gnu.2.17
CPU=x86-64-v3
out=${1:-dist/x86_64}

z=$(zig version 2>/dev/null || python3 -m ziglang version)
[ "$z" = "$ZIG_PIN" ] || { echo "zig $z, pinned $ZIG_PIN" >&2; exit 2; }
zb=$(cargo-zigbuild --version | awk '{print $2}')
[ "$zb" = "$ZIGBUILD_PIN" ] || { echo "cargo-zigbuild $zb, pinned $ZIGBUILD_PIN" >&2; exit 2; }

if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  dirty=$(git status --porcelain --untracked-files=no | head -c1)
  export JL_GIT_SHA="$(git rev-parse HEAD)${dirty:+-dirty}"
  export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
else  # a checkout without .git (CI): the caller says which commit this is, and its time if it knows it (the bytes do
      # not depend on it: nothing in the build reads it; build.json records null rather than a made-up 0)
  [ -n "${JL_GIT_SHA:-}" ] || { echo "no .git and no JL_GIT_SHA" >&2; exit 2; }
fi
export JL_TARGET=$TARGET
export JL_CPU=$CPU
export JL_TOOLCHAIN="$(rustc -V | awk '{print $1, $2}'); zig $ZIG_PIN; cargo-zigbuild $ZIGBUILD_PIN"
export JL_LOCK_SHA256=$(sha256sum Cargo.lock | cut -c1-64)
export JL_BUILD_ID=$(printf '%s|%s|%s|%s|%s' "$JL_GIT_SHA" "$JL_TARGET" "$JL_CPU" "$JL_TOOLCHAIN" "$JL_LOCK_SHA256" \
    | sha256sum | cut -c1-16)
export RUSTFLAGS="-C target-cpu=$CPU --remap-path-prefix=$PWD=/jane-lib --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"

cargo zigbuild --locked --release -p jl-py --target "$TARGET"
so="${CARGO_TARGET_DIR:-target}/x86_64-unknown-linux-gnu/release/libjane_lib.so"
mkdir -p "$out"
cp "$so" "$out/jane_lib.abi3.so"
(cd "$out" && sha256sum jane_lib.abi3.so > jane_lib.abi3.so.sha256)
python3 - "$out" <<'PY'
import json, os, sys
keys = ["JL_BUILD_ID", "JL_GIT_SHA", "JL_TARGET", "JL_CPU", "JL_TOOLCHAIN", "JL_LOCK_SHA256", "SOURCE_DATE_EPOCH"]
out = sys.argv[1]
sha = open(os.path.join(out, "jane_lib.abi3.so.sha256")).read().split()[0]
facts = {k.removeprefix("JL_").lower(): os.environ.get(k) for k in keys} | {"so_sha256": sha}
open(os.path.join(out, "build.json"), "w").write(json.dumps(facts, indent=1) + "\n")
print(json.dumps(facts, indent=1))
PY
