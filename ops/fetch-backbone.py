"""Fetch the checker's backbone weights and write them as safetensors, without torch.

    python ops/fetch-backbone.py OUT.safetensors [--from FILE.pth]

The backbone is torchvision's published ResNet-18 (IMAGENET1K_V1, resnet18-f37072fd.pth). The .pth is downloaded (or
read from --from), checked against its sha256, read with a restricted unpickler (only the tensor-rebuild and
ordered-dict globals a state dict uses) and written as safetensors with every tensor but the classifier (fc.*) and the
batch-norm step counters, the same set tools/export_backbone.py keeps. The output is checked against its own sha256,
so the bytes are the same everywhere this runs. Stdlib + numpy only (CI has no torch).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import pickle
import struct
import sys
import time
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
PTH_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
# the same bytes as tools/export_backbone.py writes with torch + safetensors (checked 2026-11-18)
OUT_SHA256 = "0f8bfa1e838297c3406917f625daad8223a899326fa3d044066e7c0a3e0d6d45"
DTYPES = {"FloatStorage": (np.float32, "F32"), "LongStorage": (np.int64, "I64")}


class _Storage:
    def __init__(self, kind: str, key: str):
        self.kind, self.key = kind, key


class _Tensor:
    def __init__(self, storage: _Storage, offset: int, size: tuple, stride: tuple):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


def _rebuild_tensor_v2(storage, offset, size, stride, *_rest):
    return _Tensor(storage, offset, size, stride)


def _rebuild_parameter(data, _requires_grad, _hooks):
    return data


class _StateDictUnpickler(pickle.Unpickler):
    """Only what a torch state dict needs; anything else is refused (no code from the file runs)."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return _rebuild_parameter
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name in DTYPES:
            return name
        raise pickle.UnpicklingError(f"refused global {module}.{name}")

    def persistent_load(self, pid):
        tag, kind, key, _location, _numel = pid
        if tag != "storage" or kind not in DTYPES:
            raise pickle.UnpicklingError(f"refused storage {pid!r}")
        return _Storage(kind, key)


def read_pth(raw: bytes) -> dict[str, np.ndarray]:
    zf = zipfile.ZipFile(io.BytesIO(raw))
    names = zf.namelist()
    pkl = next(n for n in names if n.endswith("/data.pkl"))
    prefix = pkl[: -len("data.pkl")]
    sd = _StateDictUnpickler(io.BytesIO(zf.read(pkl))).load()
    out = {}
    for k, t in sd.items():
        dt, _ = DTYPES[t.storage.kind]
        buf = np.frombuffer(zf.read(f"{prefix}data/{t.storage.key}"), dtype=np.dtype(dt).newbyteorder("<"))
        n = int(np.prod(t.size)) if t.size else 1
        want = []
        acc = 1
        for s in reversed(t.size):
            want.append(acc)
            acc *= s
        if tuple(reversed(want)) != t.stride and n > 1:
            raise SystemExit(f"{k}: not contiguous (stride {t.stride})")
        out[k] = buf[t.offset: t.offset + n].reshape(t.size).copy()
    return out


def write_safetensors(tensors: dict[str, np.ndarray], path: Path) -> None:
    header, blobs, off = {}, [], 0
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k], dtype="<f4")
        b = a.tobytes()
        header[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def download(url: str, attempts: int = 5) -> bytes:
    """GET url, retrying transient failures (network errors, HTTP 5xx / 429) with a growing pause."""
    for i in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - a fixed https URL
                return r.read()
        except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets, short reads
            code = getattr(e, "code", None)
            if i == attempts or (code is not None and code < 500 and code != 429):
                raise
            print(f"{url}: {e}; retry {i}/{attempts - 1} in {5 * i} s", file=sys.stderr)
            time.sleep(5 * i)
    raise AssertionError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--from", dest="src", type=Path)
    ap.add_argument("--print-sha", action="store_true", help="print the hashes instead of checking them")
    a = ap.parse_args()
    if a.src:
        raw = a.src.read_bytes()
    else:
        raw = download(URL)
    got = hashlib.sha256(raw).hexdigest()
    if not a.print_sha and got != PTH_SHA256:
        print(f"{URL}: sha256 {got}, want {PTH_SHA256}", file=sys.stderr)
        return 1
    sd = read_pth(raw)
    keep = {k: v.astype(np.float32) for k, v in sd.items()
            if not k.startswith("fc.") and not k.endswith("num_batches_tracked")}
    write_safetensors(keep, a.out)
    out_sha = hashlib.sha256(a.out.read_bytes()).hexdigest()
    if a.print_sha:
        print(f"pth {got}\nout {out_sha}")
        return 0
    if out_sha != OUT_SHA256:
        print(f"{a.out}: sha256 {out_sha}, want {OUT_SHA256}", file=sys.stderr)
        return 1
    print(f"{len(keep)} tensors -> {a.out} (sha256 {out_sha[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
