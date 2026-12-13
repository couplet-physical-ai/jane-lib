"""GPU check of the compiled hand checker: the GPU path against the CPU path on the replay fixture's top frames.

    python ops/tests/gpu_check.py --shim DIR --models DIR [--fixture DIR] [--json OUT] [--tol 1e-5]

Run it on a box with an NVIDIA GPU (e.g. an AWS g7 instance). In one process, the checker loads twice from the same models
(JL_CHECKER_DEVICE=gpu, then cpu) with reuse off, and each fixture frame goes through both. It passes when:

- the GPU checker is on the GPU, answered every frame there (gpu_forwards == frames) and never fell back
  (gpu_failures == 0);
- the pooled features differ by at most --tol (default 1e-5) and P(hand) by at most --tol;
- every frame's confident flag and pause choice (P(hand) against the head's band) agree.

Exit 0 pass, 1 fail, 3 no usable GPU (the GPU checker loaded on the CPU), 2 setup. Prints one JSON summary (also
to --json). A package's gates are meant to run it on their GPU box (ops/README.md, "GPU check").
Stdlib + numpy + Pillow.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "replay"


def load(jane_lib, models: str, device: str):
    os.environ["JL_CHECKER_DEVICE"] = device
    return jane_lib.HandChecker(models, reuse="off")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shim", required=True, help="the directory holding jane_lib.abi3.so")
    ap.add_argument("--models", required=True, help="hand_r1.json (or hand.json) + resnet18.safetensors")
    ap.add_argument("--fixture", type=Path, default=FIXTURE)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args()
    try:
        from PIL import Image
        sys.path.insert(0, a.shim)
        import jane_lib
    except ImportError as e:
        print(f"setup: {e}", file=sys.stderr)
        return 2
    frames = sorted((a.fixture / "frames").glob("*.jpg"))
    if not frames:
        print(f"setup: no frames under {a.fixture}/frames", file=sys.stderr)
        return 2
    saved = os.environ.get("JL_CHECKER_DEVICE")
    try:
        gpu = load(jane_lib, a.models, "gpu")
    except Exception as e:  # noqa: BLE001 - `gpu` refuses to load without a usable GPU
        print(json.dumps({"ok": False, "gpu": False, "reason": f"the GPU checker does not load: {e}"[:400]}))
        return 3
    cpu = load(jane_lib, a.models, "cpu")
    if saved is None:
        os.environ.pop("JL_CHECKER_DEVICE", None)
    else:
        os.environ["JL_CHECKER_DEVICE"] = saved
    if not gpu.device.startswith("gpu"):
        print(json.dumps({"ok": False, "gpu": False, "reason": f"the GPU checker runs on {gpu.device}"}))
        return 3
    lo, hi = cpu.band()
    feat_max = p_max = 0.0
    split, ms = [], []
    for f in frames:
        im = np.ascontiguousarray(np.asarray(Image.open(f).convert("RGB")))
        t0 = time.perf_counter()
        fg = np.asarray(gpu.features(im), np.float64)
        ms.append(1e3 * (time.perf_counter() - t0))
        fc = np.asarray(cpu.features(im), np.float64)
        pg, pc = gpu.p_hand(im), cpu.p_hand(im)
        feat_max = max(feat_max, float(np.abs(fg - fc).max()))
        p_max = max(p_max, abs(pg - pc))
        decide = lambda p: (not lo <= p < hi, p >= hi)  # noqa: E731 - (confident, pause)
        if decide(pg) != decide(pc):
            split.append({"frame": f.name, "p_gpu": pg, "p_cpu": pc})
    st = gpu.stats()
    n = len(frames)
    checks = {
        "gpu_forwards == 2 x frames": st["gpu_forwards"] == 2 * n,   # features() and p_hand() each run a forward
        "gpu_failures == 0": st["gpu_failures"] == 0,
        f"feature max |d| <= {a.tol:g}": feat_max <= a.tol,
        f"p_hand max |d| <= {a.tol:g}": p_max <= a.tol,
        "confident / pause agree": not split,
    }
    out = {"ok": all(checks.values()), "gpu": True, "frames": n, "checks": checks, "feat_max_abs": feat_max,
           "p_max_abs": p_max, "split": split[:10], "device": gpu.device, "stats": st,
           "gpu_ms_p50": round(float(np.median(ms)), 3), "build": jane_lib.build_info()}
    text = json.dumps(out, indent=1)
    print(text)
    if a.json:
        a.json.write_text(text + "\n")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
