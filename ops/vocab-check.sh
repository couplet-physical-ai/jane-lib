#!/usr/bin/env bash
# Vocabulary check: no file a reader of this library sees (everything but ops/, target/ and .git/) may carry a word
# from ops/vocabulary.txt (a copy of jane-hegemon veil/vocabulary.txt) (one ERE per line, case-insensitive). Exit 0 clean, 1 hit (path:line: word), 2 setup.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
vocab="$root/ops/vocabulary.txt"
[ -f "$vocab" ] || { echo "missing $vocab" >&2; exit 2; }
pat="$(mktemp)"; trap 'rm -f "$pat"' EXIT
grep -v -E '^[[:space:]]*(#|$)' "$vocab" > "$pat"
cd "$root"
hits=$(git ls-files -co --exclude-standard | grep -v -E "^(ops/|target/)" | while read -r f; do
  [ -f "$f" ] || continue
  printf '%s\n' "$f" | grep -n -i -E -f "$pat" | sed "s|^|$f (path):|" || true
  grep -n -i -o -E -f "$pat" "$f" 2>/dev/null | sed "s|^|$f:|" || true
done)
if [ -n "$hits" ]; then echo "$hits"; exit 1; fi
echo "vocabulary check: clean"
