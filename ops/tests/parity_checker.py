"""Hand-checker parity: the Rust checker (jane_lib.HandChecker) vs the fit-time Python code on the same frames.

    python ops/tests/parity_checker.py --lab LAB_TREE --ref MODULE --models MODELS_DIR FRAME.jpg ... [--device cpu|cuda]
                                       [--json OUT]

LAB_TREE: the robot lab tree; MODULE: the dotted name of its module with the fit-time hand checker (the class
HandJudge and the functions r18, r18_prep; see ops/README.md).
MODELS_DIR: the library package's models/ (hand_r1.json + resnet18.safetensors). Each frame is checked at its own
size and at 640x480 (a full-size camera frame, the downscale path). Reports: resized images identical (bytes),
max |feature difference|, max |p difference|, and confident-decision agreement.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True)
    ap.add_argument("--ref", required=True, help="the lab tree's module with the fit-time hand checker")
    ap.add_argument("--models", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json")
    ap.add_argument("frames", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, a.lab)
    import torch
    from PIL import Image

    import jane_lib
    J = importlib.import_module(a.ref)

    head = json.loads((Path(a.models) / "hand_r1.json").read_text())
    lo, hi = head["band"]
    ref = J.HandJudge(str(Path(a.models) / "hand_r1.json"))
    if a.device == "cpu":
        ref.dev = "cpu"
        ref.net = ref.net.to("cpu")
    rs = jane_lib.HandChecker(a.models, reuse="off")
    rows = []
    for p in a.frames:
        im0 = np.asarray(Image.open(p).convert("RGB"))
        for tag, im in (("logged", im0), ("640x480", np.asarray(Image.fromarray(im0).resize((640, 480), Image.BICUBIC)))):
            im = np.ascontiguousarray(im)
            pil = Image.fromarray(im).convert("RGB")
            w, h = pil.size
            s = int(head.get("side", 224)) / min(w, h)
            pil_r = np.asarray(pil.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR))
            rh, rw, rb = rs.resized(im)
            rs_r = np.frombuffer(bytes(rb), np.uint8).reshape(rh, rw, 3)
            same = pil_r.shape == rs_r.shape and bool((pil_r == rs_r).all())
            with torch.no_grad():
                f_py = ref.net(J.r18_prep(im, ref.side).to(ref.dev))[0].float().cpu().numpy()
            t0 = time.perf_counter()
            f_rs = np.asarray(rs.features_uncached(im), np.float32)
            ms = 1e3 * (time.perf_counter() - t0)
            p_py = ref.p_hand(im)
            p_rs = rs.p_hand(im)
            c_py, c_rs = (p_py < lo or p_py >= hi), (p_rs < lo or p_rs >= hi)
            rows.append({"frame": Path(p).name, "size": tag, "resize_identical": same,
                         "resize_max_diff": int(np.abs(pil_r.astype(int) - rs_r.astype(int)).max()) if pil_r.shape == rs_r.shape else None,
                         "feat_max_abs": float(np.abs(f_py - f_rs).max()), "feat_max_rel": float(np.abs(f_py - f_rs).max() / max(1e-9, np.abs(f_py).max())),
                         "p_py": p_py, "p_rs": p_rs, "p_abs": abs(p_py - p_rs),
                         "confident_same": c_py == c_rs, "pause_same": (p_py >= 0.5) == (p_rs >= 0.5), "rs_ms": round(ms, 2)})
    summ = {"n": len(rows), "resize_identical": sum(r["resize_identical"] for r in rows),
            "feat_max_abs": max(r["feat_max_abs"] for r in rows), "feat_max_rel": max(r["feat_max_rel"] for r in rows),
            "p_max_abs": max(r["p_abs"] for r in rows),
            "confident_agree": sum(r["confident_same"] for r in rows), "pause_agree": sum(r["pause_same"] for r in rows),
            "rs_ms_p50": float(np.median([r["rs_ms"] for r in rows])), "rs_ms_p95": float(np.percentile([r["rs_ms"] for r in rows], 95)),
            "device_ref": ref.dev, "torch": torch.__version__, "numpy": np.__version__}
    print(json.dumps(summ, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    ok = summ["resize_identical"] == summ["n"] and summ["confident_agree"] == summ["n"] and summ["p_max_abs"] < 1e-3
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
