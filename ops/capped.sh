#!/usr/bin/env bash
# Run a command on the devbox inside the brief's caps: <= 4 cores, <= 8 GB, time-bounded (JL_TIMEOUT, default 1800 s).
set -euo pipefail
~/.local/bin/jh-memok 16 || { echo "capped.sh: MemAvailable < 16 GB, not starting" >&2; exit 75; }
exec systemd-run --user --scope --quiet -p CPUQuota=400% -p MemoryMax=8G -- timeout "${JL_TIMEOUT:-1800}" "$@"
