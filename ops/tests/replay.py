"""Decision replay: the Python round-1 library and the Rust port on the same recorded decision points.

    python ops/tests/replay.py --lab LAB_TREE --models MODELS [--shim DIR] [--json OUT] [--limit N] DAY_DIR ...
    python ops/tests/replay.py --lab LAB_TREE --record FIXTURE_DIR CELL_DIR ...
    python ops/tests/replay.py --fixture FIXTURE_DIR --models MODELS [--shim DIR] [--json OUT]

LAB_TREE: the robot lab tree (its learning/novel/library/r1.py is the Python original). MODELS: the r1 package's
models/ (hand_r1.json + resnet18.safetensors). --shim: the directory holding jane_lib.abi3.so (else it is imported
from sys.path). DAY_DIR: train-split shift-log days; only P4a cells numbered in the train block (940100-940999) are
read.

- live (DAY_DIR ...): both libraries on every decision point, compared.
- --record: the Python library's answers on the given train cells, written to FIXTURE_DIR (points.jsonl, the top /
  wrist frames the points saw under frames/, named by content): the committed fixture of CI's replay.
- --fixture: the Rust port alone on a recorded fixture, compared with the recorded answers (no lab tree, no torch).

Per cell (one supervisor = one library instance per side, so the decide counters run as in the shift), in log order:
  monitor   every monitor point with its logged frames: monitor() on both; hold() on the same frames
  accept    every inline check: accept(id, text, sensors, frames, stage)
  decide    every decision point: decide("P4a", {"reason"}, {"reason"}, [], sensors, frames, stage), plus the gate
            (the same point with another procedure id, on a separate pair of instances) and default_decide()
Recovery code is not run (no robot); the live P4a run covers it. Exit 0 iff every decision agrees (monitor / hold:
the confident flag and the argmax / pause; accept: go_on, p, confident, rule; decide: action, reflex, confident, p,
has-run, has-pre, skip_back_off) and every hook answered without a counted failure.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

CELL_LO, CELL_HI = 940100, 940999   # the train block
P_TOL = 1e-4                        # p_hand: |rs - recorded| (decisions must agree exactly)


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


def load_rgb(p: Path, cache: dict) -> np.ndarray:
    from PIL import Image

    if p not in cache:
        cache[p] = np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB")))
    return cache[p]


def frame_paths(cell: Path, rels: list) -> dict:
    out = {}
    for rel in rels or []:
        m = re.search(r"_(top|wrist_l|wrist_r)\.(jpg|png)$", rel)
        if m and (cell / rel).exists():
            out[m.group(1)] = cell / rel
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


def hold_key(h):
    return None if h is None else {"confident": bool(h["confident"]), "pause": h["hand"] >= 0.5}


def vocabulary() -> list:
    """The forbidden vocabulary (ops/vocabulary.b64), compiled."""
    import base64

    text = base64.b64decode((Path(__file__).resolve().parents[1] / "vocabulary.b64").read_bytes()).decode()
    return [re.compile(x, re.I) for x in text.splitlines() if x.strip() and not x.lstrip().startswith("#")]


def timed(f, *a):
    t0 = time.perf_counter()
    r = f(*a)
    return r, 1e3 * (time.perf_counter() - t0)


def cells_of(days: list) -> list:
    out = []
    for d in days:
        for c in sorted(Path(d).glob("P4a-*")):
            m = re.search(r"-s(\d+)$", c.name)
            if m and CELL_LO <= int(m.group(1)) <= CELL_HI and (c / "jev_calls.jsonl").exists():
                out.append(c)
    return out


def points_of(cell: Path) -> list:
    """The cell's decision points in log order: (kind, args, frame paths, where)."""
    out = []
    for i, line in enumerate((cell / "jev_calls.jsonl").read_text().splitlines()):
        r = json.loads(line)
        kind, fr = r.get("kind"), frame_paths(cell, r.get("log"))
        args = {"sensors": r.get("sensors") or {}, "stage": r.get("stage")}
        if kind == "monitor":
            if "top" not in fr:
                continue
        elif kind == "accept":
            args |= {"id": r.get("id"), "check": r.get("check")}
        elif kind == "decide":
            args |= {"failure": r.get("failure") or ""}
        else:
            continue
        out.append((kind, args, fr, i))
    return out


class Pair:
    """One cell's library instances: the hooks run per point, answers as comparable keys."""

    def __init__(self, make, sup):
        self.lib, self.gate = make(sup), make(sup)

    def run(self, kind: str, a: dict, fr: dict, ms: dict, side: str) -> dict:
        lib, sens, stage = self.lib, a["sensors"], a["stage"]
        out = {}
        if kind == "monitor":
            m, t = timed(lib.monitor, fr, sens, stage)
            ms[f"monitor:{side}"].append(t)
            h, t = timed(lib.hold, fr, sens, stage)
            ms[f"hold:{side}"].append(t)
            out = {"monitor": mon_key(m), "hold": hold_key(h),
                   "p_hand": None if m is None else float(m["hand"]), "p_hold": None if h is None else float(h["hand"])}
        elif kind == "accept":
            r, t = timed(lib.accept, a["id"], a["check"], sens, fr, None)
            ms[f"accept:{side}"].append(t)
            out = {"accept": acc_key(r)}
        elif kind == "decide":
            v = {"reason": a["failure"]}
            args = ("P4a", v, dict(v), [], sens, fr, stage)
            r, t = timed(lib.decide, *args)
            ms[f"decide:{side}"].append(t)
            out = {"decide": dec_key(r), "decide:gate": dec_key(self.gate.decide("other", *args[1:])),
                   "default_decide": dec_key(lib.default_decide("P4a", v, dict(v)))}
        return out


def compare(got: dict, want: dict, where: str, stats, pdiff, disagree) -> None:
    for hook, w in want.items():
        if hook.startswith("p_"):
            if w is not None and got.get(hook) is not None:
                key = "monitor" if hook == "p_hand" else "hold"
                pdiff[key] = max(pdiff[key], abs(got[hook] - w))
            continue
        stats[hook]["n"] += 1
        if got.get(hook) == w:
            stats[hook]["agree"] += 1
        else:
            disagree.append({"hook": hook, "at": where, "want": w, "got": got.get(hook)})


def report(out: dict, path: str | None) -> None:
    print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, indent=1, default=str))
    print(f"disagreements: {len(out['disagreements'])}")
    for x in out["disagreements"][:20]:
        print(json.dumps(x, default=str))
    if path:
        Path(path).write_text(json.dumps(out, indent=1, default=str))


def summary(stats, pdiff, ms, disagree, cells, jane_lib, errors, models=None) -> dict:
    checker = None
    if models and hasattr(jane_lib, "checker_stats"):
        s = jane_lib.checker_stats(models)
        hits = s["frame_hits"] + s["input_hits"] + s["delta_hits"]
        checker = {**s, "hit_rate": round(hits / max(1, s["calls"]), 4)}
    pct = lambda v, q: round(float(np.percentile(v, q)), 3) if v else None  # noqa: E731
    return {
        "cells": cells,
        "hooks": {k: {**v, "pct": round(100.0 * v["agree"] / max(1, v["n"]), 2)} for k, v in sorted(stats.items())},
        "p_hand_max_abs_diff": pdiff,
        "ms": {k: {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95)} for k, v in sorted(ms.items())},
        "errors": errors,
        "disagreements": disagree,
        "rs_build": jane_lib.build_info(),
        "rs_checker": checker,
    }


def rs_make(jane_lib, models: str):
    return lambda sup: jane_lib.make(sup, "r1", models)


def take_errors(pair: Pair, into: dict) -> None:
    for lib in (pair.lib, pair.gate):
        for k, n in lib.take_errors().items():
            into[k] = into.get(k, 0) + n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab")
    ap.add_argument("--models")
    ap.add_argument("--shim")
    ap.add_argument("--json")
    ap.add_argument("--limit", type=int, default=0, help="at most N cells (0: all)")
    ap.add_argument("--record", type=Path, help="write the Python library's answers on CELL_DIRs as a fixture")
    ap.add_argument("--fixture", type=Path, help="replay the Rust port on a recorded fixture")
    ap.add_argument("dirs", nargs="*")
    a = ap.parse_args()
    if a.lab:
        sys.path.insert(0, a.lab)
    if a.shim:
        sys.path.insert(0, a.shim)
    stats = defaultdict(lambda: {"n": 0, "agree": 0})
    ms: dict = defaultdict(list)
    pdiff = {"monitor": 0.0, "hold": 0.0}
    disagree: list = []
    errors: dict = {}
    cache: dict = {}

    if a.record:
        py_r1 = importlib.import_module("learning.novel.library.r1")
        fdir = a.record / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        lines = []
        vocab, dropped = vocabulary(), 0
        for n, c in enumerate(Path(d) for d in a.dirs):
            m = re.search(r"-s(\d+)$", c.name)
            if not (m and CELL_LO <= int(m.group(1)) <= CELL_HI):
                raise SystemExit(f"{c}: not a train cell")
            ccfg = dict(json.loads((c / "spec.json").read_text()).get("crystal") or {})
            pair = Pair(py_r1.make, OfflineSup(ccfg, "P4a"))
            for kind, args, fr, i in points_of(c):
                # a committed fixture carries plain train material only: a point whose text matches the vocabulary is
                # left out (before the library sees it, so the recorded answers are those of the kept sequence)
                if any(v.search(json.dumps(args)) for v in vocab):
                    dropped += 1
                    continue
                # the r1 hooks read frames in monitor / hold only, and the top camera only: the fixture keeps that
                fr = {"top": fr["top"]} if kind == "monitor" else {}
                names = {}
                for cam, p in fr.items():
                    name = hashlib.sha256(p.read_bytes()).hexdigest()[:16] + p.suffix
                    if not (fdir / name).exists():
                        shutil.copyfile(p, fdir / name)
                    names[cam] = f"frames/{name}"
                want = pair.run(kind, args, {k: load_rgb(p, cache) for k, p in fr.items()}, ms, "py")
                lines.append(json.dumps({"cell": f"c{n:02d}", "ccfg": ccfg, "i": i, "kind": kind, "args": args,
                                         "frames": names, "want": want}, sort_keys=True))
        (a.record / "points.jsonl").write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} points from {len(a.dirs)} cells -> {a.record} ({dropped} left out by the vocabulary)")
        return 0

    import jane_lib

    if a.fixture:
        rows = [json.loads(x) for x in (a.fixture / "points.jsonl").read_text().splitlines() if x.strip()]
        pairs: dict = {}
        for r in rows:
            if r["cell"] not in pairs:
                if pairs:
                    take_errors(pairs[next(reversed(pairs))], errors)
                pairs[r["cell"]] = Pair(rs_make(jane_lib, a.models), OfflineSup(r["ccfg"], "P4a"))
            fr = {cam: load_rgb(a.fixture / rel, cache) for cam, rel in r["frames"].items()}
            got = pairs[r["cell"]].run(r["kind"], r["args"], fr, ms, "rs")
            compare(got, r["want"], f"{r['cell']}@{r['i']}", stats, pdiff, disagree)
        if pairs:
            take_errors(pairs[next(reversed(pairs))], errors)
        bad_p = [k for k, v in pdiff.items() if v > P_TOL]
        out = summary(stats, pdiff, ms, disagree, len(pairs), jane_lib, errors, a.models)
        report(out, a.json)
        return 0 if not disagree and not bad_p and not errors else 1

    py_r1 = importlib.import_module("learning.novel.library.r1")
    cells = cells_of(a.dirs)
    if a.limit:
        cells = cells[: a.limit]
    for c in cells:
        ccfg = dict(json.loads((c / "spec.json").read_text()).get("crystal") or {})
        sup = OfflineSup(ccfg, "P4a")
        py, rs = Pair(py_r1.make, sup), Pair(rs_make(jane_lib, a.models), sup)
        for kind, args, fr, i in points_of(c):
            arrays = {k: load_rgb(p, cache) for k, p in fr.items()}
            want = py.run(kind, args, arrays, ms, "py")
            got = rs.run(kind, args, arrays, ms, "rs")
            compare(got, want, f"{c.parent.name}/{c.name}@{i}", stats, pdiff, disagree)
        take_errors(rs, errors)
        cache.clear()
    out = summary(stats, pdiff, ms, disagree, len(cells), jane_lib, errors, a.models)
    report(out, a.json)
    return 0 if not disagree else 1


if __name__ == "__main__":
    raise SystemExit(main())
