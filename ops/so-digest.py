"""Digest of a shared object, section by section, and the absolute path prefixes it embeds (reproducibility checks).

    python3 ops/so-digest.py FILE.so [--json]

Two builds of one commit should give the same file sha256. When they do not, this shows where they differ: each
ELF section's size and sha256 (code in .text, constant data and panic-message paths in .rodata, ...), and the
distinct two-level path prefixes found in the file's strings (a build-host path that leaked in shows up here).
Stdlib only (CI runs it after the wheel build).
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import struct
import sys


def sections(data: bytes) -> list[tuple[str, int, str]]:
    """(name, size, sha256[:16]) of each ELF64 little-endian section with file contents."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64 file")
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    heads = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names_off = heads[shstrndx][4]
    out = []
    for name, typ, _flags, _addr, off, size, *_ in heads:
        end = data.index(b"\0", names_off + name)
        label = data[names_off + name:end].decode("ascii", "replace") or "<null>"
        if typ != 8 and size:   # SHT_NOBITS (.bss) has no bytes in the file
            out.append((label, size, hashlib.sha256(data[off:off + size]).hexdigest()[:16]))
    return out


def path_prefixes(data: bytes, top: int = 15) -> list[tuple[str, int]]:
    """The most common two-level absolute path prefixes in the file's printable strings (hashes shown as H)."""
    found = collections.Counter()
    for s in re.findall(rb"[\x20-\x7e]{8,}", data):
        for m in re.findall(rb"(?:/[A-Za-z0-9._+-]+){2}", s):
            found[re.sub(rb"-[0-9a-f]{16}\b", b"-H", m).decode()] += 1
    return found.most_common(top)


def main() -> int:
    path = sys.argv[1]
    data = open(path, "rb").read()
    out = {"file": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
           "sections": [{"name": n, "size": s, "sha256": h} for n, s, h in sections(data)],
           "paths": dict(path_prefixes(data))}
    if "--json" in sys.argv[2:]:
        print(json.dumps(out, indent=1))
    else:
        print(f"{out['sha256']}  {out['size']} bytes  {path}")
        for s in out["sections"]:
            print(f"  {s['name']:<24} {s['size']:>10}  {s['sha256']}")
        print("  paths: " + ", ".join(f"{p} x{n}" for p, n in out["paths"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
