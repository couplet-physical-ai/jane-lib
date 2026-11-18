"""The hand checker's answers of the recorded training shifts (P4a), replayed through the hand gate of both builds.

    python make_hand_replay.py --glob 'TRAIN_DAYS/P4a-*' > ../jl-skills/tests/fixtures/hand-replay.json

TRAIN_DAYS: the training days' shared shift directories (a glob), nothing else.

Per shift (training shifts only, by the number in the directory name; a shift seen in several logs is read once), in time order: every monitor and hold
question the supervisor asked and the round-1 checker's raw P(hand) for it (the same network and head as the generic
library's), and, on a shift with a person's hand, where the hand was at a hold (before it came, present, after it left,
from the scene's own hand timeline). Then the Python build's answers to the same ticks (monitor learns, hold does not),
which the Rust build must give (to 1e-9; jl-skills/tests/hand_replay.rs), and the counts both tests check: hold ticks
that keep the arm waiting (an answer at or above the supervisor's clear gate, 0.3) on shifts with and without a hand.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jl_generic.library import Generic  # noqa: E402

HAND_CONDS = ("v2:hand_block_path", "v2:hand_steal_relocate")
CLEAR_GATE = 0.3   # the supervisor's: a hold keeps waiting while the answered hand is at or above it
TRAIN_RANGE = (940100, 940999)   # the training shifts' numbers (directory name ...-s<N>)


def hand_window(d: str):
    """(start, done) of the scene's hand, from its own timeline (None when the shift has none)."""
    t = json.load(open(f"{d}/trace.json"))
    start = done = None
    for e in t.get("events") or []:
        if e.get("event") != "chaos_tick":
            continue
        i = e.get("info") or {}
        if "hand" in i and start is None:
            start = float(e["t"]) - float(i.get("t_rel", 0.0))
        if "hand_done" in i:
            done = float(e["t"])
    return start, done


def shift(d: str) -> dict | None:
    r = json.load(open(f"{d}/result.json"))
    m = re.search(r"-s(\d+)$", d)
    if m is None or not TRAIN_RANGE[0] <= int(m.group(1)) <= TRAIN_RANGE[1]:
        raise SystemExit(f"{d}: not a training shift")
    rows = []
    for line in open(f"{d}/jev_calls.jsonl"):
        try:
            c = json.loads(line)
        except ValueError:
            continue
        if c.get("kind") not in ("monitor", "hold") or c.get("t_apply") is None:
            continue
        p = c.get("hand") if c.get("src") == "l1" else (c.get("l1") or {}).get("hand")
        if p is not None:
            rows.append((float(c["t_apply"]), c["kind"], round(float(p), 6)))   # 6 decimals: the fixture's inputs
    rows.sort(key=lambda x: x[0])
    hand = r.get("condition") in HAND_CONDS
    start, done = hand_window(d) if hand else (None, None)
    ticks = []
    for t, kind, p in rows:
        where = ""
        if kind == "hold" and start is not None and done is not None:
            where = "before" if t < start else ("present" if t <= done else "after")
        ticks.append(["m" if kind == "monitor" else "h", p, where])
    return {"hand": hand, "ticks": ticks}


class _Hand:
    """The recorded raw answers, one per question."""
    lo, dev = 0.05, "cpu"

    def __init__(self, ps):
        self.ps, self.k = ps, 0

    def raw(self, rgb):
        self.k += 1
        return self.ps[self.k - 1]


def answers(s: dict) -> list:
    lib = Generic(type("Sup", (), {"task": "replay"})(), lambda req: {"kind": "error", "reason": ""}, Path("."),
                  checker=_Hand([p for _, p, _ in s["ticks"]]))
    out = []
    for k, _, _ in s["ticks"]:
        a = lib.monitor({"top": 0}, {}, "") if k == "m" else lib.hold({"top": 0}, {}, "")
        out.append(None if a is None else [round(a["hand"], 9), bool(a["confident"])])   # compared to 1e-9
    return out


def counts(shifts: list, answered: list) -> dict:
    c = {"hand_hold": [0, 0], "hand_hold_after": [0, 0], "no_hand_hold": [0, 0]}
    for s, ans in zip(shifts, answered):
        for (k, _, where), a in zip(s["ticks"], ans):
            if k != "h":
                continue
            waits = a is not None and a[0] >= CLEAR_GATE
            keys = ["hand_hold"] + (["hand_hold_after"] if where == "after" else []) if s["hand"] else ["no_hand_hold"]
            for key in keys:
                c[key][0] += waits
                c[key][1] += 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="the training shift directories")
    a = ap.parse_args()
    seen, shifts = set(), []
    for d in sorted(glob.glob(a.glob)):
        key = (os.path.basename(os.path.dirname(d)), os.path.basename(d))
        if key in seen or not os.path.isfile(f"{d}/jev_calls.jsonl"):
            continue
        seen.add(key)
        s = shift(d)
        if s is not None:
            shifts.append(s)
    answered = [answers(s) for s in shifts]
    c = counts(shifts, answered)
    r1 = sum(p >= CLEAR_GATE for s in shifts if s["hand"] for k, p, _ in s["ticks"] if k == "h")
    print(f"shifts {len(shifts)} ({sum(s['hand'] for s in shifts)} with a hand); hold ticks that keep waiting: "
          + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in c.items()) + f"; the round-1 rule (raw >= 0.3) on hand shifts {r1}",
          file=sys.stderr)
    json.dump({"clear_gate": CLEAR_GATE, "counts": c, "shifts": shifts, "answers": answered}, sys.stdout,
              separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
