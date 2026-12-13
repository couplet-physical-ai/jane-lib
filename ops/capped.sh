#!/usr/bin/env bash
# Run a command inside resource caps on a small build machine: <= 4 cores, <= 8 GB, time-bounded (JL_TIMEOUT, default
# 1800 s). Needs a systemd user session (systemd-run --user). JL_MIN_FREE_GB (default 16) is the available memory
# below which it does not start.
set -euo pipefail
avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
min_gb=${JL_MIN_FREE_GB:-16}
[ "${avail_kb:-0}" -ge $((min_gb * 1024 * 1024)) ] \
  || { echo "capped.sh: MemAvailable < $min_gb GB, not starting" >&2; exit 75; }
exec systemd-run --user --scope --quiet -p CPUQuota=400% -p MemoryMax=8G -- timeout "${JL_TIMEOUT:-1800}" "$@"
