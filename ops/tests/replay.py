"""Decision replay: the Python round-1 library and the Rust port on the same recorded train-split decision points.

    python ops/tests/replay.py --lab LAB_TREE --models MODELS_DIR [--shim DIR] [--json OUT] [--limit N] DAY_DIR ...

LAB_TREE: the robot lab tree (its learning/novel/library/r1.py is the Python original). MODELS_DIR: the r1 package's
models/ (hand_r1.json + resnet18.safetensors). --shim: the directory holding jane_lib.abi3.so (else it is imported
from sys.path). DAY_DIR: train-split shift-log days (runs/lineage-*/shared/day-*); only P4a cells in the train
block (940100-940999) are read.

Per cell (one supervisor = one library instance per side, so the decide counters run as in the shift), in log order:
  monitor   every L1/L2 monitor point with its logged frames: monitor() on both; hold() on the same frames
  accept    every inline check: accept(id, text, sensors, frames, stage)
  decide    every decision point: decide("P4a", {"reason"}, {"reason"}, [], sensors, frames, stage), plus the gate
            (the same point with another procedure id, on a separate pair of instances) and default_decide()
Recovery code is not run (no robot); the e2e episode covers it. Exit 0 iff every decision agrees (monitor / hold:
the confident flag and the argmax; accept: go_on, p, confident, rule; decide: action, reflex, confident, p, has-run,
has-pre, skip_back_off).
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED_LO, SEED_HI = 940100, 940999


class OfflineRoutine:
    """The routine as a library sees it offline: no notes, no arms (the recovery code is never run here)."""

    def __init__(self) -> None:
        self.events: list = []


class OfflineSup:
    def __init__(self, ccfg: dict, task: str) -> None:
        self.ccfg = ccfg
        self.task = task
        self.stask = OfflineRoutine()
        self.wide = None


def frames_of(cell: Path, paths: list, cache: dict) -> dict:
    from PIL import Image

    out = {}
    for rel in paths or []:
        m = re.search(r"_(top|wrist_l|wrist_r)\.(jpg|png)$", rel)
        if not m:
            continue
        p = cell / rel
        if p not in cache:
            cache[p] = np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB")))
        out[m.group(1)] = cache[p]
    return out


def dec_key(d):
    if d is None:
        return None
    return {"action": d.get("action"), "reflex": d.get("reflex"), "confident": bool(d.get("confident", False)),
            "p": d.get("p"), "run": callable(d.get("run")), "pre": callable(d.get("pre")),
            "skip_back_off": bool(d.get("skip_back_off"))}


def acc_key(a):
    if a is None:
        return None
    return {"go_on": bool(a["go_on"]), "p": round(float(a["p"]), 9), "confident": bool(a["confident"]), "rule": a["rule"]}


def mon_key(m):
    if m is None:
        return None
    pr = m["probs"]
    return {"choice": max(pr, key=pr.get), "confident": bool(m["confident"])}


def timed(f, *a):
    t0 = time.perf_counter()
    r = f(*a)
    return r, 1e3 * (time.perf_counter() - t0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--shim")
    ap.add_argument("--json")
    ap.add_argument("--limit", type=int, default=0, help="at most N cells (0: all)")
    ap.add_argument("days", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, a.lab)
    if a.shim:
        sys.path.insert(0, a.shim)
    import jane_lib

    py_r1 = importlib.import_module("learning.novel.library.r1")
    stats = defaultdict(lambda: {"n": 0, "agree": 0})
    ms = defaultdict(list)
    pdiff = {"monitor": 0.0, "hold": 0.0}
    disagree = []
    cells = []
    for d in a.days:
        for c in sorted(Path(d).glob("P4a-*")):
            m = re.search(r"-s(\d+)$", c.name)
            if m and SEED_LO <= int(m.group(1)) <= SEED_HI and (c / "jev_calls.jsonl").exists():
                cells.append(c)
    if a.limit:
        cells = cells[: a.limit]
    for c in cells:
        spec = json.loads((c / "spec.json").read_text())
        ccfg = dict(spec.get("crystal") or {})
        sup = OfflineSup(ccfg, "P4a")
        lib_py, lib_rs = py_r1.make(sup), jane_lib.make(sup, "r1", a.models)
        gate_py, gate_rs = py_r1.make(sup), jane_lib.make(sup, "r1", a.models)
        cache: dict = {}
        for line in (c / "jev_calls.jsonl").read_text().splitlines():
            r = json.loads(line)
            kind, sens = r.get("kind"), r.get("sensors") or {}
            fr = frames_of(c, r.get("log"), cache)
            where = f"{c.parent.parent.parent.name}/{c.parent.name}/{c.name}@{r.get('t_apply')}"
            if kind == "monitor":
                if "top" not in fr:
                    continue
                stage = r.get("stage")
                for hook in ("monitor", "hold"):
                    (p, tp), (q, tq) = timed(getattr(lib_py, hook), fr, sens, stage), timed(getattr(lib_rs, hook), fr, sens, stage)
                    ms[f"{hook}:py"].append(tp)
                    ms[f"{hook}:rs"].append(tq)
                    kp = mon_key(p) if hook == "monitor" else (None if p is None else {"confident": bool(p["confident"]), "pause": p["hand"] >= 0.5})
                    kq = mon_key(q) if hook == "monitor" else (None if q is None else {"confident": bool(q["confident"]), "pause": q["hand"] >= 0.5})
                    if p is not None and q is not None:
                        pdiff[hook] = max(pdiff[hook], abs(float(p["hand"]) - float(q["hand"])))
                    stats[hook]["n"] += 1
                    if kp == kq:
                        stats[hook]["agree"] += 1
                    else:
                        disagree.append({"hook": hook, "at": where, "py": kp, "rs": kq,
                                         "p_py": None if p is None else p["hand"], "p_rs": None if q is None else q["hand"]})
            elif kind == "accept":
                args = (r.get("id"), r.get("check"), sens, fr, None)
                (p, tp), (q, tq) = timed(lib_py.accept, *args), timed(lib_rs.accept, *args)
                ms["accept:py"].append(tp)
                ms["accept:rs"].append(tq)
                stats["accept"]["n"] += 1
                if acc_key(p) == acc_key(q):
                    stats["accept"]["agree"] += 1
                else:
                    disagree.append({"hook": "accept", "at": where, "py": acc_key(p), "rs": acc_key(q)})
            elif kind == "decide":
                fail = r.get("failure") or ""
                verdict, att = {"reason": fail}, {"reason": fail}
                args = ("P4a", verdict, att, [], sens, fr, r.get("stage"))
                (p, tp), (q, tq) = timed(lib_py.decide, *args), timed(lib_rs.decide, *args)
                ms["decide:py"].append(tp)
                ms["decide:rs"].append(tq)
                for hook, kp, kq in (
                    ("decide", dec_key(p), dec_key(q)),
                    ("decide:gate", dec_key(gate_py.decide("other", *args[1:])), dec_key(gate_rs.decide("other", *args[1:]))),
                    ("default_decide", dec_key(lib_py.default_decide("P4a", verdict, att)),
                     dec_key(lib_rs.default_decide("P4a", verdict, att))),
                ):
                    stats[hook]["n"] += 1
                    if kp == kq:
                        stats[hook]["agree"] += 1
                    else:
                        disagree.append({"hook": hook, "at": where, "failure": fail[:160], "py": kp, "rs": kq})
    pct = lambda v, q: round(float(np.percentile(v, q)), 3) if v else None  # noqa: E731
    out = {
        "cells": len(cells),
        "hooks": {k: {**v, "pct": round(100.0 * v["agree"] / max(1, v["n"]), 2)} for k, v in sorted(stats.items())},
        "p_hand_max_abs_diff": pdiff,
        "ms": {k: {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95)} for k, v in sorted(ms.items())},
        "disagreements": disagree,
        "rs_version": jane_lib.build_info() if hasattr(jane_lib, "build_info") else None,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, indent=1))
    print(f"disagreements: {len(disagree)}")
    for x in disagree[:20]:
        print(json.dumps(x))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    return 0 if not disagree else 1


if __name__ == "__main__":
    raise SystemExit(main())
