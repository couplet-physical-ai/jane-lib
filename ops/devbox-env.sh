# Source me on the devbox: caches and targets on /data, 4 build jobs (jl brief, "Builds").
# the cache dir sits beside the checkout (../jlib-cache)
export JL_CACHE=${JL_CACHE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/jlib-cache}
export CARGO_HOME=$JL_CACHE/cargo
export CARGO_TARGET_DIR=$JL_CACHE/target
export CARGO_BUILD_JOBS=4
export CARGO_INCREMENTAL=0
export ZIG_GLOBAL_CACHE_DIR=$JL_CACHE/zig
export XDG_CACHE_HOME=$JL_CACHE/xdg
export PATH=$HOME/.cargo/bin:$HOME/.local/bin:$PATH
export GIT_TERMINAL_PROMPT=0
mkdir -p "$CARGO_HOME" "$CARGO_TARGET_DIR" "$ZIG_GLOBAL_CACHE_DIR" "$XDG_CACHE_HOME"
