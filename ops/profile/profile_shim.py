"""Profile the generic library through the compiled extension (jl-py) and as the Python build, on a replay set.

    python3 profile_shim.py prepare REPLAY_DIR             frames.raw / frames.json / answers.json from the replay set
    python3 profile_shim.py run REPLAY_DIR RS_PKG PY_PKG OUT.json [--checker-only] [--hooks decide,accept]

prepare: the camera triples decoded to raw RGB, and the routine's fixed answers (a P4a-like description, an arm pose,
one item, a 20,000-point cloud of a bench top with a ball on it), shared with the Rust profile (tests/profile.rs).
run: every recorded call of every shift, in order, through `jane_lib.make_generic` (RS_PKG/library/jane_lib.abi3.so;
the routine bridge is a replay with the same answers, crossing as JSON like the real one) and through the Python build
(PY_PKG/library/jl_generic; the replay bridge as a dict call). Per hook p50 / p95 / max (ms); recovery code runs
apart. The forward pass alone: `jane_lib.HandChecker.p_hand` and the Python build's checker on the same frames.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CAMS = ("top", "wrist_l", "wrist_r")
DESCRIPTION = {
    "family": "sphere", "object": {"kind": "sphere", "radius": 0.0125, "mass": 0.02},
    "regions": {"pick": {"center": [0.4, 0.1], "half": [0.08, 0.08], "surface_z": 0.02},
                "place": {"center": [0.22, -0.14], "half": [0.03, 0.03], "surface_z": 0.027}},
    "step": None, "cameras": list(CAMS), "work_order": None,
}
ITEM = {"center": [0.42, 0.08, 0.0325], "major": 0.025, "minor": 0.025, "height": 0.025, "yaw": 0.0, "cells": 90,
        "partial": False}


def cloud(n: int = 20000) -> np.ndarray:
    rng = np.random.default_rng(20261118)
    m = n - 1200
    xy = rng.uniform([0.32, 0.02], [0.48, 0.18], (m, 2))
    table = np.column_stack([xy, 0.02 + rng.normal(0, 0.0008, m)])
    th, ph = rng.uniform(0, 2 * math.pi, 1200), rng.uniform(0, math.radians(70), 1200)
    ball = np.column_stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)]) * 0.0125 + [0.42, 0.08, 0.0325]
    return np.vstack([table, ball]).astype("<f4").astype(float)   # float32-exact: the packed wire loses nothing


def prepare(d: Path) -> None:
    from PIL import Image

    n = len(sorted((d / "frames").glob("*_top.jpg")))
    first = np.asarray(Image.open(d / "frames" / "0000_top.jpg").convert("RGB"))
    h, w = first.shape[:2]
    with (d / "frames.raw").open("wb") as f:
        for i in range(n):
            for cam in CAMS:
                a = np.asarray(Image.open(d / "frames" / f"{i:04d}_{cam}.jpg").convert("RGB").resize((w, h)), np.uint8)
                f.write(np.ascontiguousarray(a).tobytes())
    (d / "frames.json").write_text(json.dumps({"n": n, "h": h, "w": w, "cams": list(CAMS)}))
    ans = {"description": DESCRIPTION, "pose": {"kind": "pose", "position": [0.4, 0.1, 0.2], "yaw": 1.0},
           "items": {"kind": "items", "items": [ITEM], "target": None}, "points": cloud().tolist()}
    (d / "answers.json").write_text(json.dumps(ans))
    print(f"frames {n} x {len(CAMS)} at {w}x{h}; points {len(ans['points'])}")


class Replay:
    """The routine's answers for one shift (as tests/profile.rs answers them)."""

    def __init__(self, events: list[dict], pts: np.ndarray, bridge):
        self.events, self.pts, self.upto, self.bridge = events, pts, 0, bridge

    def call(self, req: dict) -> dict:
        op = req.get("op")
        if op == "describe":
            return {"kind": "description", **json.loads(json.dumps(DESCRIPTION))}
        if op == "notes":
            want = set(req.get("events") or ())
            ev = self.events[int(req.get("since", 0)):self.upto]
            return {"kind": "notes", "notes": [{"event": str(e.get("event", "")),
                                                "fields": {k: v for k, v in e.items() if k != "event"}}
                                               for e in ev if not want or e.get("event") in want]}
        if op == "arm_pose":
            return {"kind": "pose", "position": [0.4, 0.1, 0.2], "yaw": 1.0}
        if op == "points":
            k = max(1, math.ceil(len(self.pts) / max(1, int(req["max_points"]))))
            return {"kind": "points", "points": self.bridge.pack_points(self.pts[::k])}
        if op in ("look", "wrist_look", "look_behind"):
            return {"kind": "items", "items": [dict(ITEM)], "target": None}
        if op == "verify_place":
            return {"kind": "verified", "ok": False, "item": None}
        if op == "place_leftover":
            return {"kind": "leftover", "item": None}
        if op == "place_occupant":
            return {"kind": "occupant", "item": None, "step": None}
        if op in ("push_aside", "move_aside", "relocate"):
            return {"kind": "step", "ok": True, "reason": ""}
        return {"kind": "done"}

    def handle(self, sup, text: str) -> str:
        return json.dumps(self.call(json.loads(text)))


class Sup:
    task = "P4a"
    ccfg = {"l2": "off"}

    class stask:  # noqa: N801 - the supervisor's routine attribute
        events: list = []


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def pct(v: list[float]) -> dict:
    s = sorted(v)
    at = lambda q: s[(len(s) - 1) * q // 100] if s else 0.0  # noqa: E731
    return {"n": len(s), "p50": round(at(50), 4), "p95": round(at(95), 4), "max": round(s[-1], 4) if s else 0.0}


def run(d: Path, rs_pkg: Path, py_pkg: Path, out: Path, checker_only: bool, hooks: set[str] | None) -> None:
    meta = json.loads((d / "frames.json").read_text())
    raw = np.fromfile(d / "frames.raw", np.uint8).reshape(meta["n"], len(meta["cams"]), meta["h"], meta["w"], 3)
    pts = np.asarray(json.loads((d / "answers.json").read_text())["points"], float)
    shifts = [json.loads(x) for x in (d / "shifts.jsonl").read_text().splitlines() if x.strip()]
    jane_lib = load_module("jane_lib", rs_pkg / "library" / "jane_lib.abi3.so")
    sys.path.insert(0, str(py_pkg / "library"))
    from jl_generic.library import Generic

    bridge = load_module("jl_bridge", py_pkg / "library" / "bridge.py")

    report = {"frames": meta, "build_info": dict(jane_lib.build_info())}
    if hooks is None or hooks & {"monitor", "hold"}:   # the forward pass alone, on the same frames
        from jl_generic.checker import HandChecker as PyChecker

        rc, pc = jane_lib.HandChecker(str(rs_pkg / "models")), PyChecker(py_pkg / "models")
        fw = {"rs": [], "py": []}
        for i in range(min(meta["n"], 60)):
            f = raw[i, 0]
            t = time.perf_counter_ns(); rc.p_hand(f); fw["rs"].append((time.perf_counter_ns() - t) / 1e6)
            t = time.perf_counter_ns(); pc.raw(f); fw["py"].append((time.perf_counter_ns() - t) / 1e6)
        report["forward_only"] = {k: pct(v[3:]) for k, v in fw.items()}
    if checker_only:
        out.write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return
    sup = Sup()
    seen: dict[str, list] = {}
    for build in ("rs", "py"):
        series: dict[str, list[float]] = {}
        seen[build] = []
        tick = 0
        for s in shifts:
            rep = Replay(s["events"], pts, bridge)
            if build == "rs":
                lib = jane_lib.make_generic(sup, rep, str(rs_pkg / "models"))
            else:
                lib = Generic(sup, rep.call, py_pkg / "models")
            for c in s["calls"]:
                if hooks is not None and c["hook"] not in hooks:
                    continue
                k = tick % meta["n"]
                frames = {cam: raw[k, j] for j, cam in enumerate(meta["cams"])}
                rep.upto = int(c.get("events_upto") or 0)
                hook = c["hook"]
                t = time.perf_counter_ns()
                if hook in ("monitor", "hold"):
                    tick += 1
                    getattr(lib, hook)(frames, c.get("sensors") or {}, c.get("stage") or "")
                elif hook == "accept":
                    lib.accept(c["check"], c["reason"], c.get("sensors") or {}, frames, c.get("stage") or "")
                elif hook == "decide":
                    att = {"n": c.get("n") or 1, "reason": c["reason"], "t0": c.get("t0"), "t1": c.get("t1")}
                    dec = lib.decide("P4a", {"reason": c["reason"]}, att, [], c.get("sensors") or {}, frames,
                                     c.get("stage") or "")
                    series.setdefault("decide", []).append((time.perf_counter_ns() - t) / 1e6)
                    run_fn = (dec or {}).get("run")
                    got = None
                    if callable(run_fn):
                        t = time.perf_counter_ns()
                        got = run_fn(sup, None)
                        series.setdefault("recovery", []).append((time.perf_counter_ns() - t) / 1e6)
                    seen[build].append({"shift": s["shift"], "n": c.get("n"), "action": (dec or {}).get("action"),
                                        "reflex": (dec or {}).get("reflex"), "recovery": got})
                    continue
                series.setdefault(hook, []).append((time.perf_counter_ns() - t) / 1e6)
        report[f"generic-{build}"] = {k: pct(v) for k, v in series.items()}
    diff = [(a, b) for a, b in zip(seen["rs"], seen["py"])
            if json.dumps(a, sort_keys=True, default=str) != json.dumps(b, sort_keys=True, default=str)]
    report["parity"] = {"decisions": len(seen["rs"]), "recoveries": sum(x["recovery"] is not None for x in seen["rs"]),
                        "different": len(diff), "first": diff[:3]}
    (out.parent / (out.stem + "-decisions.jsonl")).write_text(
        "".join(json.dumps({"rs": a, "py": b}, default=str) + "\n" for a, b in zip(seen["rs"], seen["py"])))
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        hk = sys.argv[sys.argv.index("--hooks") + 1].split(",") if "--hooks" in sys.argv else None
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), "--checker-only" in sys.argv,
            set(hk) if hk else None)
