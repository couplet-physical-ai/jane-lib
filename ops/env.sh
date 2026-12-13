# Source me for local builds: caches and targets beside the checkout, a bounded number of build jobs.
#
#   source ops/env.sh
#
# Every value can be overridden from the environment before sourcing. JL_CACHE defaults to ../jlib-cache (beside the
# checkout); put it on a large disk if the default one is small.
export JL_CACHE=${JL_CACHE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/jlib-cache}
export CARGO_HOME=${CARGO_HOME:-$JL_CACHE/cargo}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$JL_CACHE/target}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4}
export CARGO_INCREMENTAL=${CARGO_INCREMENTAL:-0}
export ZIG_GLOBAL_CACHE_DIR=${ZIG_GLOBAL_CACHE_DIR:-$JL_CACHE/zig}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$JL_CACHE/xdg}
export PATH=$HOME/.cargo/bin:$HOME/.local/bin:$PATH
export GIT_TERMINAL_PROMPT=0
mkdir -p "$CARGO_HOME" "$CARGO_TARGET_DIR" "$ZIG_GLOBAL_CACHE_DIR" "$XDG_CACHE_HOME"
