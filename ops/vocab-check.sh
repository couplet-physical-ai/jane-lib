#!/usr/bin/env bash
# Vocabulary check: no file in this repository may carry a word of the forbidden vocabulary (one ERE per line,
# case-insensitive). The list is kept base64-encoded (ops/vocabulary.b64) so the words themselves appear nowhere in
# the tree. Exit 0 clean, 1 hit (path:line: word), 2 setup.
#
#   bash ops/vocab-check.sh                  check the tree (git-tracked + untracked-unignored files; every file
#                                            under the root when there is no .git, as in CI)
#   bash ops/vocab-check.sh --self-test      prove the check still catches a planted word
#   bash ops/vocab-check.sh --same-as FILE   the encoded list equals FILE (the owner's plain list), comments aside
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
enc="$root/ops/vocabulary.b64"
[ -f "$enc" ] || { echo "missing $enc" >&2; exit 2; }
pat="$(mktemp)"; tmp="$(mktemp -d)"; trap 'rm -rf "$pat" "$tmp"' EXIT
base64 -d "$enc" | grep -v -E '^[[:space:]]*(#|$)' > "$pat"
[ -s "$pat" ] || { echo "empty vocabulary" >&2; exit 2; }

scan() {  # scan FILE...: print path:line: hit (and path (path): hit) for every match
  for f in "$@"; do
    [ -f "$f" ] || continue
    printf '%s\n' "$f" | grep -n -i -E -f "$pat" | sed "s|^|$f (path):|" || true
    grep -I -n -i -o -E -f "$pat" "$f" 2>/dev/null | sed "s|^|$f:|" || true
  done
}

case "${1:-}" in
  --self-test)
    w=$(head -n1 "$pat" | sed -E 's/\\b//g; s/[^A-Za-z_ -]//g')
    printf 'a line with %s in it\n' "$w" > "$tmp/leak.txt"
    out=$(scan "$tmp/leak.txt")
    [ -n "$out" ] || { echo "self-test FAILED: a planted word was not caught" >&2; exit 1; }
    echo "vocabulary self-test: ok"; exit 0 ;;
  --same-as)
    diff <(grep -v -E '^[[:space:]]*(#|$)' "$2") "$pat" > /dev/null \
      && { echo "vocabulary: same as $2"; exit 0; } || { echo "vocabulary differs from $2" >&2; exit 1; } ;;
esac

cd "$root"
if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  files=$(git ls-files -co --exclude-standard)
else
  files=$(find . -type f -not -path './target/*' -not -path './.git/*' -not -path './dist/*' | sed 's|^\./||')
fi
hits=$(printf '%s\n' "$files" | grep -v -E '^(target|dist)/' | while read -r f; do scan "$f"; done)
if [ -n "$hits" ]; then echo "$hits"; exit 1; fi
echo "vocabulary check: clean"
