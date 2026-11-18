"""The generic bench library: the five hooks the supervisor calls, for any pick-and-place routine.

monitor / hold: the hand checker (checker.py). accept: the task module's inline-check rules, if any. decide: the
failure adapter (failures.py) -> the ladder planner (ladder.py) -> the recovery code (recover.py), through the
routine bridge (bridge.py).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

from . import tasks
from .checker import Gate, HandChecker
from .failures import classify
from .ladder import HAND_RECENT_TICKS, Facts, Family, Memory, plan
from .recover import Ctx, arm_name, run_for

log = logging.getLogger("bench.generic")

try:  # the supervisor's base class when the robot stack is on the path
    from learning.novel.crystal import Library as _Base
except Exception:  # noqa: BLE001 - offline replay
    _Base = object

NOTE_EVENTS = ["plan_task", "plan", "linear", "plan_failed", "linear_failed"]
INSTANT_S = 0.5
HAND_GATE = 0.65
VERSION = "generic-py-1"


def approach_facts(notes: list[dict]) -> tuple[str | None, bool]:
    """From the routine's notes since its last plan_task: the arm it moved last and whether it planned a pre-grasp."""
    k0 = max([i for i, n in enumerate(notes) if n.get("event") == "plan_task"], default=0)
    arm, approached = None, False
    for n in notes[k0:]:
        fl = n.get("fields") or {}
        side = fl.get("side")
        if isinstance(side, str) and side in ("left", "right"):
            arm = side
        if n.get("event") in ("plan", "plan_failed") and "pre-grasp" in str(fl.get("label") or ""):
            approached = True
    return arm, approached


class Generic(_Base):
    version = VERSION

    def __init__(self, sup, call, models: Path, checker=None):
        self.sup = sup
        self.call = call
        self.models = Path(models)
        self.task_mod = tasks.module_for(getattr(sup, "task", None))
        self.mem = Memory()
        self.filters: dict = {}
        self.state: dict = {}
        self.desc: dict | None = None
        self.gate = Gate()
        self.ticks_since_hand = 10 ** 6
        self._checker = checker
        self.n_default = 0

    # ---------------------------------------------------------------- the routine
    def describe(self) -> dict:
        if self.desc is None:
            r = self.call({"op": "describe"})
            self.desc = r if isinstance(r, dict) and r.get("kind") == "description" else {"family": "other"}
        return self.desc

    def family(self) -> Family:
        try:
            return Family(self.describe().get("family"))
        except ValueError:
            return Family.OTHER

    # ---------------------------------------------------------------- monitor / hold
    def checker(self):
        if self._checker is None:
            self._checker = HandChecker(self.models)
        return self._checker

    def _hand(self, frames) -> float | None:
        if "top" not in (frames or {}):
            return None
        h = self.gate(self.checker().raw(frames["top"]))
        self.ticks_since_hand = 0 if h >= HAND_GATE else min(self.ticks_since_hand + 1, 10 ** 6)
        return h

    def monitor(self, frames, sensors, stage):
        """A sure answer or none: below the band, no hand (keep going); at or above HAND_GATE, a hand (pause); in
        between, no answer (the supervisor keeps going, or asks its slower layer when it has one)."""
        h = self._hand(frames)
        if h is None:
            return None
        lo = self.checker().lo
        if lo <= h < HAND_GATE:
            return None
        return {"probs": {"CONTINUE": 1.0 - h, "PAUSE": h, "ABORT_STAGE": 0.0}, "hand": h, "confident": True}

    def hold(self, frames, sensors, stage):
        m = self.monitor(frames, sensors, stage)
        return None if m is None else {"hand": m["hand"], "confident": True}

    # ---------------------------------------------------------------- inline checks
    def accept(self, wid, reason, sensors, frames, stage):
        return None if self.task_mod is None else self.task_mod.accept(str(wid), str(reason or ""))

    # ---------------------------------------------------------------- decision points
    def facts(self, verdict: dict, fam: Family) -> Facts:
        desc = self.describe()
        step = desc.get("step") or {}
        arm, approached = None, False
        if fam is not Family.OTHER:
            r = self.call({"op": "notes", "since": 0, "events": NOTE_EVENTS})
            if isinstance(r, dict) and r.get("kind") == "notes":
                arm, approached = approach_facts(r["notes"])
        arm = (verdict or {}).get("arm") if (verdict or {}).get("arm") in ("left", "right") else arm
        yaw = None
        if approached and arm is not None:
            r = self.call({"op": "arm_pose", "arm": arm_name(arm)})
            if isinstance(r, dict) and r.get("kind") == "pose" and math.isfinite(float(r["yaw"])):
                yaw = float(r["yaw"])
        return Facts(fam, arm, yaw, approached, self.ticks_since_hand <= HAND_RECENT_TICKS,
                     bool(step.get("clear_region")), bool(step.get("positions")), bool(step.get("aside_region")))

    def decide(self, task, verdict, att, history, sensors, frames, stage):
        verdict, att = verdict or {}, att or {}
        self.desc = None   # the current step's regions and object
        reason = att.get("reason") or verdict.get("reason") or ""
        t0, t1 = att.get("t0"), att.get("t1")
        instant = t0 is not None and t1 is not None and float(t1) - float(t0) < INSTANT_S
        f = classify(reason, str(stage or ""), instant)
        fam = self.family()
        x = self.facts(verdict, fam)
        p = plan(f, x, self.mem)
        ctx = Ctx(self.call, self.describe(), self.filters, self.state, self.task_mod)
        out = {"action": p.action, "reflex": p.reflex, "confident": p.confident, "p": None}
        run = run_for(p, f, x, self.mem, ctx)
        if run is not None:
            out["run"] = run
        return out

    def default_decide(self, task, verdict, att):
        self.n_default += 1
        if self.n_default <= 1:
            return {"action": "RETRY_STAGE", "reflex": "generic:default:retry"}
        return {"action": "GIVE_UP", "reflex": "generic:default:give_up"}
