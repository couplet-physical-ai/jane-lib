"""The generic bench library: the five hooks the supervisor calls, for any pick-and-place routine.

monitor / hold: the hand checker (checker.py) through its bench-relative gate. monitor answers sure or not at all;
hold, which starts only after a sure hand, answers an unsure hand as it reads, not confident. A checker that cannot
answer (an error, a value that is not finite) gives no answer, never a clear one, and is counted; no top frame is no
answer. accept: the
task module's inline-check rules, if any. decide: the failure adapter (failures.py) -> the ladder planner (ladder.py) ->
the recovery code (recover.py), through the routine bridge (bridge.py). The planner's memory and the candidate filters
belong to the routine's current step; a new step starts fresh. Every error handled is counted by kind (`take_errors`,
the same keys as the Rust build's `ErrorKind`).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import NamedTuple

from .checker import HAND_GATE, CheckerError, Gate, HandChecker, device_problem, resolve_device
from .failures import classify
from .ladder import HAND_RECENT_TICKS, MAX_RUN_DECISIONS, Facts, Family, Memory, budget, plan
from .recover import TOP_CAMERA, AskError, Ctx, arm_name, ask, run_for

log = logging.getLogger("bench.generic")

try:  # the supervisor's base class when the robot stack is on the path
    from learning.novel.crystal import Library as _Base
except ImportError:  # offline replay
    _Base = object

INSTANT_S = 0.5


class HandReading(NamedTuple):
    """A gated hand probability and whether it is sure (a failed reading is no reading at all, never one of these)."""
    hand: float
    sure: bool

VERSION = "generic-py-3"
ERROR_KINDS = ("checker", "non_finite", "panic", "bridge", "wire", "unexpected_reply", "input")


class Generic(_Base):
    def __init__(self, sup, call, models: Path, modules=(), checker=None, device: str | None = None):
        """`modules`: the task modules of the build (the one whose task is the run's is used); `device`: the checker's
        device choice (`auto`, `cpu`, `gpu`; default `JL_CHECKER_DEVICE`, else `auto`), as the Rust build's."""
        self.sup = sup
        self.call = call
        self.models = Path(models)
        task = str(getattr(sup, "task", None) or "")
        self.task_mod = next((m for m in modules if m.task == task), None)
        self.step_index = None
        self.mem = Memory()
        self.filters: dict = {}
        self.state: dict = {}
        self.run_decisions = 0
        self.desc: dict | None = None
        self.gate = Gate()
        self._checker = checker
        if checker is not None:
            self.device = str(checker.dev)
        else:
            try:
                self.device = resolve_device(device)
            except Exception as e:  # noqa: BLE001 - no torch, or no GPU when one is required: the checker will not load
                log.warning("hand checker device: %s", e)
                self.device = "cpu"
        self.version = f"{VERSION}+{'gpu' if self.device.startswith('cuda') else 'cpu'}"
        self.errors: dict = {}
        self.n_default = 0
        problem = device_problem() if checker is None and device is None else None
        if problem is not None:   # a setting that cannot be read: logged and counted, never silent
            log.warning("hand checker setting: %s; counted as input", problem)
            self.count("input")

    def count(self, kind: str) -> None:
        self.errors[kind] = min(self.errors.get(kind, 0) + 1, 2 ** 32 - 1)

    def take_errors(self) -> dict:
        """The errors handled since the last call, by kind; the counters start over."""
        out, self.errors = self.errors, {}
        return out

    # ---------------------------------------------------------------- monitor / hold
    def checker(self):
        if self._checker is None:
            self._checker = HandChecker(self.models, device=self.device)
        return self._checker

    def _hand(self, frames, learn: bool) -> float | None:
        top = (frames or {}).get(TOP_CAMERA)
        if top is None:   # no top frame: no answer, not an error
            return None
        try:
            p = self.checker().raw(top)
        except CheckerError as e:
            self.count(e.kind)
            return None
        except Exception as e:  # noqa: BLE001 - the checker does not load (files, torch): no answer, counted
            log.warning("hand checker: %r", e)
            self.count("checker")
            return None
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            self.count("non_finite")
            return None
        return self.gate.apply(p, learn)

    def _read(self, frames, learn: bool) -> HandReading | None:
        """The gated hand, sure (below the band, or at or above HAND_GATE) or unsure (in between); None when there is
        no reading (no top frame, or the checker failed: counted)."""
        h = self._hand(frames, learn)
        if h is None:
            return None
        return HandReading(h, not self.checker().lo <= h < HAND_GATE)

    def monitor(self, frames, sensors, stage):
        """Sure or none: an unsure hand is no answer (the supervisor keeps going, or asks its slower layer)."""
        r = self._read(frames, True)
        if r is None or not r.sure:
            return None
        h = r.hand
        return {"probs": {"CONTINUE": 1.0 - h, "PAUSE": h, "ABORT_STAGE": 0.0}, "hand": h, "confident": True}

    def hold(self, frames, sensors, stage):
        """A hold starts only after a sure hand, so an unsure hand is answered as it reads, not confident: with no
        slower layer the supervisor keeps waiting at its clear gate or above, with one it asks that layer."""
        r = self._read(frames, False)
        return None if r is None else {"hand": r.hand, "confident": r.sure}

    # ---------------------------------------------------------------- inline checks
    def accept(self, wid, reason, sensors, frames, stage):
        return None if self.task_mod is None else self.task_mod.accept(str(wid), str(reason or ""))

    # ---------------------------------------------------------------- decision points
    def _enter_step(self, step) -> None:
        if step != self.step_index:
            self.step_index = step
            self.mem = Memory()
            self.filters = {"step": step}
            self.state.pop("grip0", None)

    def facts(self, verdict: dict) -> Facts:
        """What the routine says beyond the failure text; AskError when it does not describe itself."""
        desc = ask(self.call, {"op": "describe"})
        self.desc = desc
        try:
            fam = Family(desc.get("family"))
        except ValueError:
            fam = Family.OTHER
        step = desc.get("step") or {}
        self._enter_step(None if desc.get("step") is None else int(step["index"]))
        arm, approached = None, False
        if fam is not Family.OTHER:
            try:
                r = ask(self.call, {"op": "last_attempt"})
                arm = None if r.get("arm") is None else str(r["arm"]).lower()
                approached = bool(r.get("approached"))
            except AskError as e:
                self.count(e.kind)
        arm = (verdict or {}).get("arm") if (verdict or {}).get("arm") in ("left", "right") else arm
        yaw = None
        if approached and arm is not None:
            try:
                y = float(ask(self.call, {"op": "arm_pose", "arm": arm_name(arm)})["yaw"])
                if math.isfinite(y):
                    yaw = y
                else:
                    self.count("non_finite")
            except AskError as e:
                self.count(e.kind)
        return Facts(fam, arm, yaw, approached, self.gate.since_hand <= HAND_RECENT_TICKS,
                     bool(step.get("clear_region")), bool(step.get("positions")), bool(step.get("aside_region")))

    def decide(self, task, verdict, att, history, sensors, frames, stage):
        verdict, att = verdict or {}, att or {}
        reason = att.get("reason") or verdict.get("reason") or ""
        t0, t1 = att.get("t0"), att.get("t1")
        instant = t0 is not None and t1 is not None and float(t1) - float(t0) < INSTANT_S
        f = classify(reason, str(stage or ""), instant)
        try:
            x = self.facts(verdict)
        except AskError as e:   # no description: no answer (logged, counted), never "a routine of no family"
            self.count(e.kind)
            log.warning("decide: %s", e)
            return None
        self.run_decisions += 1
        p = budget(f) if self.run_decisions > MAX_RUN_DECISIONS else plan(f, x, self.mem)
        out = {"action": p.action, "reflex": p.reflex, "confident": p.confident, "p": None}
        ctx = Ctx(self.call, self.desc, self.filters, self.state, self.mem, self.task_mod, self.step_index)
        run = run_for(p, f, x, ctx, self.count)
        if run is not None:
            out["run"] = run
        return out

    def default_decide(self, task, verdict, att):
        self.n_default += 1
        if self.n_default <= 1:
            return {"action": "RETRY_STAGE", "reflex": "generic:default:retry"}
        return {"action": "GIVE_UP", "reflex": "generic:default:give_up"}
