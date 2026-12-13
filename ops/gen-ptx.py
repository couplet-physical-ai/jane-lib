"""Compile jl-gpu/kernels/backbone.cu to PTX (virtual compute_70) with NVRTC; --check verifies the embedded PTX is current.

    python ops/gen-ptx.py [--check]

Needs libnvrtc (pip: nvidia-cuda-nvrtc-cu12) on the machine that generates; the boxes need only the driver. The PTX's
first line records the sha256 of the source it was compiled from.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "jl-gpu" / "kernels" / "backbone.cu"
OUT = ROOT / "jl-gpu" / "kernels" / "backbone.ptx"
ARCH = "compute_70"


def nvrtc() -> ctypes.CDLL:
    cands = [os.environ.get("NVRTC_LIB", "")]
    for p in sys.path:
        cands += glob.glob(os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"))
    cands.append("libnvrtc.so.12")
    for c in cands:
        if c and not c.endswith(("builtins.so", "alt.so")):
            try:
                return ctypes.CDLL(c)
            except OSError:
                continue
    raise SystemExit("libnvrtc not found (pip install nvidia-cuda-nvrtc-cu12, or set NVRTC_LIB)")


def compile_ptx(src: str) -> str:
    lib = nvrtc()
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"backbone.cu", 0, None, None)
    if rc:
        raise SystemExit(f"nvrtcCreateProgram: {rc}")
    opts = [f"--gpu-architecture={ARCH}".encode(), b"--fmad=true", b"-default-device"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    if rc:
        raise SystemExit(f"nvrtcCompileProgram: {rc}\n{log.value.decode(errors='replace')}")
    lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
    ptx = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetPTX(prog, ptx)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.value.decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    src = SRC.read_text()
    head = f"// source sha256 {hashlib.sha256(src.encode()).hexdigest()} ({ARCH})\n"
    if a.check:
        ok = OUT.exists() and OUT.read_text().startswith(head)
        print("backbone.ptx current" if ok else "backbone.ptx is stale: run ops/gen-ptx.py")
        return 0 if ok else 1
    OUT.write_text(head + compile_ptx(src))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
