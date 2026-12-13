"""Scripted decision cases through the Python build, for the Rust build to match (jl-skills/tests/decide.rs).

    python make_recovery_cases.py > ../jl-skills/tests/fixtures/recovery-cases.json

Each case is a routine (its description, the items its looks see, the requests it fails or answers with another
kind) and a list of failed attempts (a step index changes the routine's current step). For each attempt the Python
build's decision (action, reflex, confident), its recovery report (run at once) and the requests it sent are recorded,
and the errors it counted at the end. The routine answers as the Rust test's scripted routine does.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jl_generic.library import Generic  # noqa: E402

SPHERE = {"family": "sphere", "object": {"kind": "sphere", "radius": 0.0125, "mass": 0.02},
          "regions": {"pick": {"center": [0.4, 0.1], "half": [0.08, 0.08], "surface_z": 0.02},
                      "place": {"center": [0.22, -0.14], "half": [0.03, 0.03], "surface_z": 0.027}},
          "step": None, "cameras": ["top", "wrist_l", "wrist_r"], "work_order": None, "robot_xy": None}
BOX = {"family": "box", "object": {"kind": "box", "size": [0.06, 0.04, 0.06], "mass": 0.1, "faces": [0, 1, 2]},
       "regions": {"pick": {"center": [0.4, 0.1], "half": [0.08, 0.06], "surface_z": 0.02},
                   "place": {"center": [0.30, 0.10], "half": [0.10, 0.08], "surface_z": 0.02},
                   "aside": {"center": [0.3, 0.3], "half": [0.05, 0.05], "surface_z": 0.02}},
       "step": {"index": 0, "count": 2, "positions": 0, "clear_region": "aside", "check_region": None,
                "aside_region": "aside", "grip_depth": 0.03},
       "cameras": ["top", "wrist_l", "wrist_r"], "work_order": "move the part", "robot_xy": None}


def item(x, y, h=0.06, partial=False):
    return {"center": [x, y, 0.08], "major": 0.06, "minor": 0.04, "height": h, "yaw": 0.0, "cells": 120,
            "partial": partial}


def cloud() -> list:
    """A table with a ball on it (pick region), and the place region's floor with one box on it."""
    pts = []
    for i in range(60):
        for j in range(60):
            pts.append([0.28 + 0.004 * i, -0.02 + 0.004 * j, 0.02])
    for i in range(30):
        for j in range(12):
            th, ph, r = i * 2 * math.pi / 30, j * 0.1, 0.0125
            pts.append([0.4 + r * math.sin(ph) * math.cos(th), 0.1 + r * math.sin(ph) * math.sin(th),
                        0.0325 + r * math.cos(ph)])
    for i in range(24):
        for j in range(24):
            pts.append([0.12 + 0.005 * i, -0.2 + 0.005 * j, 0.027])
    for i in range(6):
        for j in range(6):
            pts.append([0.21 + 0.005 * i, -0.15 + 0.005 * j, 0.06])
    return pts


def box_at(step: int, positions: int = 0, check: str | None = None) -> dict:
    d = copy.deepcopy(BOX)
    d["step"].update({"index": step, "count": 3, "positions": positions, "check_region": check})
    if check:
        d["regions"][check] = {"center": [0.30, 0.10], "half": [0.05, 0.05], "surface_z": 0.02}
    return d


NOT_SEEN = "item not seen at the pick region"
NO_IK = "no collision-free ik (pre-grasp: ik failed)"
# stand-ins (a tall jar standing on its bottom face only): a look plants an item matched to the master's size only after
# a not-seen or partly-seen failure, never a sliver of the master's footprint or an item far from the pick region
JAR = {"family": "box", "object": {"kind": "box", "size": [0.072, 0.068, 0.155], "mass": 0.4, "faces": [2]},
       "regions": {"pick": {"center": [0.48, 0.08], "half": [0.14, 0.105], "surface_z": 0.78},
                   "place": {"center": [0.42, 0.33], "half": [0.015, 0.015], "surface_z": 0.784}},
       "step": {"index": 0, "count": 1, "positions": 0, "clear_region": None, "check_region": None,
                "aside_region": None, "grip_depth": 0.06},
       "cameras": ["top", "wrist_l", "wrist_r"], "work_order": "stand the jar in the crate", "robot_xy": None}
LYING = "the item is lying on its side"


def blob(x, y, major, minor, h):
    return {"center": [x, y, 0.78 + h], "major": major, "minor": minor, "height": h, "yaw": 0.0, "cells": 150,
            "partial": False}


WALL = blob(0.566, 0.279, 0.076, 0.008, 0.1138)        # a thin wall-like blob beside the crate, outside the pick region
LYING_JAR = blob(0.5021, 0.116, 0.1623, 0.0786, 0.068)  # the jar on its side: no match on its one allowed face
STANDING_JAR = blob(0.47, 0.09, 0.073, 0.069, 0.152)   # a jar standing in the pick region
CASES = [
    {"name": "sphere ladders", "desc": SPHERE, "items": {"items": [item(0.41, 0.11)], "target": None},
     "attempts": [{"reason": r} for r in [
         "ball not seen at the pick station", "ball not seen at the pick station", NO_IK, NO_IK, NO_IK,
         "no free spot", "slipped out", "placement not verified", "ball not seen at the pick station"]]},
    {"name": "sphere seen in place", "desc": SPHERE, "items": {"items": [item(0.21, -0.13)], "target": None},
     "attempts": [{"reason": r} for r in ["placement not verified", NO_IK]]},
    {"name": "box ladders", "desc": box_at(0), "items": {"items": [item(0.40, 0.10), item(0.33, 0.11, 0.12)],
                                                         "target": 0},
     "attempts": [{"reason": r} for r in [
         NOT_SEEN, "item only partly seen", "item only partly seen", "nothing between the fingers",
         "nothing between the fingers", "the place is not empty", "taken by another part", "no free spot"]]},
    {"name": "box steps", "desc": box_at(0, positions=3, check="place_check"),
     "items": {"items": [item(0.40, 0.10)], "target": None},
     "attempts": [{"reason": "place: first position is taken"}, {"reason": "place: first position is taken"},
                  {"reason": "placement not verified"},
                  {"reason": NOT_SEEN, "step": 2}, {"reason": "slipped out", "step": 2},
                  {"reason": "slipped out", "step": 2}, {"reason": NO_IK, "step": 2}]},
    {"name": "bridge errors", "desc": SPHERE, "items": {"items": [], "target": None},
     "fail": ["points", "last_attempt"], "wrong": ["wrist_look"],
     "attempts": [{"reason": r} for r in ["ball not seen at the pick station", "ball not seen at the pick station",
                                          "slipped out"]]},
    {"name": "box wrong kinds", "desc": box_at(0), "items": {"items": [item(0.40, 0.10)], "target": 0},
     "wrong": ["look", "arm_pose"],
     "attempts": [{"reason": r} for r in [NOT_SEEN, "item only partly seen", NO_IK]]},
    {"name": "no description", "desc": SPHERE, "items": {"items": [], "target": None}, "fail": ["describe"],
     "attempts": [{"reason": NOT_SEEN}]},
    {"name": "describe of another kind", "desc": SPHERE, "items": {"items": [], "target": None},
     "wrong": ["describe"], "attempts": [{"reason": NOT_SEEN}]},
    {"name": "stand-in: an unknown failure", "desc": JAR, "items": {"items": [WALL, LYING_JAR], "target": None},
     "attempts": [{"reason": LYING}, {"reason": LYING}, {"reason": NOT_SEEN}]},
    {"name": "stand-in: not seen, then unknown", "desc": JAR,
     "items": {"items": [WALL, STANDING_JAR, LYING_JAR], "target": None},
     "attempts": [{"reason": NOT_SEEN}, {"reason": LYING}, {"reason": LYING}, {"reason": "item only partly seen"}]},
    {"name": "stand-in: a sliver and an item far out", "desc": JAR,
     "items": {"items": [blob(0.50, 0.10, 0.076, 0.008, 0.114), blob(0.48, 0.225, 0.072, 0.068, 0.155)],
               "target": None},
     "attempts": [{"reason": NOT_SEEN}, {"reason": "item only partly seen"}]},
    {"name": "stand-in: the routine's own target", "desc": JAR,
     "items": {"items": [WALL, blob(0.48, 0.30, 0.072, 0.068, 0.155)], "target": 1},
     "attempts": [{"reason": LYING}, {"reason": LYING}]},
]


class Script:
    """The Rust test's scripted routine (`Script::answer` in jl-skills/tests/decide.rs)."""

    def __init__(self, case: dict, points: list):
        self.case, self.points, self.desc, self.ops = case, points, copy.deepcopy(case["desc"]), []

    def __call__(self, req: dict) -> dict:
        op = req["op"]
        self.ops.append(op)
        if op in self.case.get("fail", ()):
            return {"kind": "error", "reason": "scripted failure"}
        if op in self.case.get("wrong", ()):
            return {"kind": "done"}
        items = self.case["items"]
        first = items["items"][0] if items["items"] else None
        if op == "describe":
            return {"kind": "description", **copy.deepcopy(self.desc)}
        if op == "last_attempt":
            return {"kind": "attempt", "arm": "left", "approached": True}
        if op == "arm_pose":
            return {"kind": "pose", "position": [0.4, 0.1, 0.2], "yaw": 1.0}
        if op == "points":
            k = max(1, -(-len(self.points) // max(1, int(req["max_points"]))))
            return {"kind": "points", "points": self.points[::k]}
        if op in ("look", "wrist_look", "look_behind"):
            return {"kind": "items", **copy.deepcopy(items)}
        if op == "verify_place":
            return {"kind": "verified", "ok": False, "item": None}
        if op == "place_leftover":
            return {"kind": "leftover", "item": first}
        if op == "place_occupant":
            return {"kind": "occupant", "item": first, "step": 1}
        if op in ("push_aside", "move_aside", "relocate"):
            return {"kind": "step", "ok": True, "reason": ""}
        return {"kind": "done"}


class _Sup:
    task = "scripted"


def run_case(case: dict, points: list) -> dict:
    script = Script(case, points)
    lib = Generic(_Sup(), script, Path("."))
    expect = []
    for n, a in enumerate(case["attempts"], 1):
        if a.get("step") is not None:
            script.desc["step"]["index"] = a["step"]
            script.desc["step"]["positions"] = 0
        before = len(script.ops)
        d = lib.decide("scripted", {"arm": "left"}, {"n": n, "reason": a["reason"]}, [], {}, {}, "")
        if d is None:
            expect.append({"decision": None, "report": None, "ops": script.ops[before:]})
            continue
        run = d.get("run")
        report = run(None, None) if run is not None else None
        expect.append({"decision": [d["action"], d["reflex"], bool(d["confident"])], "report": report,
                       "ops": script.ops[before:]})
    out = {k: v for k, v in case.items() if k != "attempts"}
    out["attempts"] = case["attempts"]
    out["expect"] = expect
    out["errors"] = lib.take_errors()
    return out


def main() -> None:
    points = cloud()
    cases = [run_case(c, points) for c in CASES]
    for c in cases:
        strategies = [e["report"]["strategy"] if e["report"] else (e["decision"] or ["-", "-"])[1] for e in c["expect"]]
        print(f"{c['name']}: {strategies} errors {c['errors']}", file=sys.stderr)
    json.dump({"points": points, "cases": cases}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
