"""The Python build's hooks and the bridge on stand-in routines (no robot stack, no model files).

    python -m pytest python/tests

- monitor / hold on frame sequences: a hand that stays, a hand at the start, an unfamiliar bench, a checker that fails;
- a multi-step box order: each step's filter set and memory start fresh;
- bridge errors and replies of another kind are counted, never read as "nothing seen";
- bridge.py: fixed positions are kept per step, a filter set applies only at its step, the arm-choice wrapper restores
  the routine's methods and never raises into the routine.
(The decisions and recovery reports themselves are compared with the Rust build by jl-skills/tests/decide.rs over
make_recovery_cases.py's cases.)
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bridge  # noqa: E402
from jl_generic.checker import HAND_GATE, WINDOW, CheckerError  # noqa: E402
from jl_generic.library import Generic  # noqa: E402
from make_recovery_cases import BOX, CASES, Script, box_at, cloud, item  # noqa: E402


class _Hand:
    """A checker answering a script (the last answer repeats); None: a non-finite output, "raise": an error."""
    lo, dev = 0.05, "cpu"

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def raw(self, rgb):
        v = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if v == "raise":
            raise CheckerError("checker", "bad frame")
        if v is None:
            raise CheckerError("non_finite", "logit nan")
        return v


class _Sup:
    task = "scripted"


def _lib(script) -> Generic:
    return Generic(_Sup(), lambda req: {"kind": "error", "reason": "no routine"}, Path("."), checker=_Hand(script))


def _ticks(lib, kinds, top=True):
    frames = {"top": object()} if top else {}
    out = []
    for k in kinds:
        a = lib.monitor(frames, {}, "") if k == "m" else lib.hold(frames, {}, "")
        out.append(None if a is None else a["hand"])
    return out


def is_hand(h):
    return h is not None and h >= HAND_GATE


def test_a_hand_that_stays_is_never_learned():
    lib = _lib([0.8])
    got = _ticks(lib, "m" * (2 * WINDOW) + "h" * (2 * WINDOW))
    assert all(is_hand(h) for h in got)


def test_a_hand_at_the_start_then_gone():
    lib = _lib([0.8] * 20 + [0.01] * 20)
    got = _ticks(lib, "m" * 40)
    assert all(is_hand(h) for h in got[:20]) and all(h is not None and h < 0.05 for h in got[20:])


def test_an_unfamiliar_bench_is_learned_and_a_hand_still_rises():
    lib = _lib([0.3] * (2 * WINDOW) + [0.8])
    got = _ticks(lib, "m" * (2 * WINDOW + 1))
    assert all(h is not None and h < 0.05 for h in got[10:2 * WINDOW]) and is_hand(got[-1])


def test_an_unsure_hand_is_no_answer_to_monitor_and_an_unconfident_hand_to_hold():
    lib = _lib([0.5])
    assert lib.monitor({"top": 0}, {}, "") is None
    assert lib.hold({"top": 0}, {}, "") == {"hand": 0.5, "confident": False}
    assert lib.take_errors() == {}


def test_hand_gate_on_the_training_shifts():
    """The Python build's answers on the recorded training shifts are the fixture's (which the Rust build matches), and
    the hold ticks that keep the arm waiting: as many as the round-1 rule with a hand present, none after it left or
    without a hand."""
    import json

    from make_hand_replay import answers, counts
    fx = json.loads((Path(__file__).resolve().parents[2] / "jl-skills/tests/fixtures/hand-replay.json").read_text())
    got = [answers(s) for s in fx["shifts"]]
    assert got == fx["answers"]
    c = counts(fx["shifts"], got)
    assert c == fx["counts"]
    assert c["hand_hold_after"][0] == 0 and c["no_hand_hold"][0] == 0 and c["hand_hold"][0] > 0
    r1 = sum(p >= 0.3 for s in fx["shifts"] if s["hand"] for k, p, _ in s["ticks"] if k == "h")
    assert c["hand_hold"][0] == r1


def test_a_failing_checker_gives_no_answer_and_is_counted():
    lib = _lib([None, "raise", 0.8])
    got = _ticks(lib, "mhm")
    none = _ticks(lib, "m", top=False)
    assert got[0] is None and got[1] is None and is_hand(got[2]) and none == [None]
    assert lib.take_errors() == {"non_finite": 1, "checker": 1}
    assert lib.take_errors() == {}
    assert lib.version == "generic-py-3+cpu"


def test_an_unreadable_device_setting_is_counted(monkeypatch):
    monkeypatch.setenv("JL_CHECKER_DEVICE", "tpu")
    lib = Generic(_Sup(), lambda req: {"kind": "error", "reason": "no routine"}, Path("."))
    assert lib.take_errors() == {"input": 1} and lib.version.endswith(("+cpu", "+gpu"))
    monkeypatch.setenv("JL_CHECKER_DEVICE", " CPU ")
    assert Generic(_Sup(), lambda req: {}, Path(".")).take_errors() == {}


def _decide(lib, n, reason):
    d = lib.decide("scripted", {"arm": "left"}, {"n": n, "reason": reason}, [], {}, {}, "")
    rep = d["run"](None, None) if d is not None and d.get("run") else None
    return d, rep


def test_each_step_starts_fresh():
    case = {"desc": box_at(0, positions=3), "items": {"items": [item(0.40, 0.10)], "target": None}}
    script = Script(case, cloud())
    pushed = []

    def call(req):
        if req["op"] == "set_filters":
            pushed.append(copy.deepcopy(req["filters"]))
        return script(req)
    lib = Generic(_Sup(), call, Path("."))
    for n, r in enumerate(["place: first position is taken", "no collision-free ik (pre-grasp: ik failed)",
                           "item not seen at the pick region"], 1):
        _decide(lib, n, r)
    assert pushed[-1]["step"] == 0 and pushed[-1]["skip_positions"] and pushed[-1]["yaw_windows"]
    script.desc["step"].update({"index": 2, "positions": 0})
    d, _ = _decide(lib, 1, "item not seen at the pick region")
    assert d["reflex"] == "generic:perception_miss/not_seen:look_again"
    assert set(pushed[-1]) == {"step", "pick_item"} and pushed[-1]["step"] == 2 and pushed[-1]["pick_item"]["step"] == 2
    assert lib.mem.decisions == 1


@pytest.mark.parametrize("name", [c["name"] for c in CASES if c.get("fail") or c.get("wrong")])
def test_bridge_errors_are_counted(name):
    case = next(c for c in CASES if c["name"] == name)
    script = Script(case, cloud())
    lib = Generic(_Sup(), script, Path("."))
    for n, a in enumerate(case["attempts"], 1):
        d, rep = _decide(lib, n, a["reason"])
        if rep is not None and "error" in rep:
            assert "found" not in rep and rep["error"] in ("bridge", "unexpected_reply")
    assert lib.take_errors()


# ------------------------------------------------------------------------------------------------ bridge.py
class _Box:
    """A box routine as the bridge sees it: steps, the current step, the routine config, its own methods."""

    def __init__(self):
        self.steps = [{"place": {"spots": [[1, 1], [2, 2], [3, 3]]}, "target": {}}, {"target": {}},
                      {"target": {}}]
        self.rc = {"place": {"c": [0, 0]}}
        self.cur = self.steps[0]
        self.calls = []

    def region(self, key):
        return {"c": [0.3, 0.1], "half": [0.1, 0.1], "z": 0.02}

    def wrist_look(self, *a):
        return [], None

    def look(self, key, widen=0.0):
        return [], None

    def plan_grasp(self, side, it, flip=False):
        self.calls.append(("plan_grasp", side))
        return ("pose", 0.0)

    def grasp_poses(self, it, flip=False):
        return [("p", 0.0), ("q", 3.0)]

    def choose_arm(self, it, flip=False, key="place"):
        for side in ("right", "left"):   # the routine's own order
            gp = self.plan_grasp(side, it, flip)
            if gp is not None:
                return side, gp
        return None, None

    def release_poses(self, it, key="place"):
        return ["own"]

    def run_step(self, action):
        return {"success": False}

    def note(self, *a, **k):
        pass


class _BoxSup:
    def __init__(self):
        self.stask = _Box()


def test_bridge_keeps_fixed_positions_per_step_and_gates_filters_by_step():
    sup = _BoxSup()
    st = sup.stask
    assert bridge.call(sup, {"op": "set_filters", "filters": {"step": 0, "skip_positions": [0]}}) == bridge.DONE
    assert st.cur["place"]["spots"] == [[2, 2], [3, 3]]
    bridge.call(sup, {"op": "set_filters", "filters": {"step": 0, "skip_positions": [0, 1]}})
    assert st.cur["place"]["spots"] == [[3, 3]]
    st.cur = st.steps[1]   # a step with no positions of its own is never given any
    bridge.call(sup, {"op": "set_filters", "filters": {"step": 1, "skip_positions": [0], "arm_first": "left"}})
    assert "place" not in st.cur
    assert bridge._flt(st)["arm_first"] == "left"
    st.cur = st.steps[2]   # a set made for step 1 does not apply at step 2
    assert bridge._flt(st) == {}
    assert st.choose_arm(None) == ("right", ("pose", 0.0))


def test_bridge_refuses_more_skipped_positions_than_the_wire_bound():
    sup = _BoxSup()
    st = sup.stask
    r = bridge.call(sup, {"op": "set_filters", "filters": {"step": 0, "skip_positions": [0, 1, 2, 3, 4]}})
    assert r["kind"] == "error" and "at most 4" in r["reason"]
    assert st.cur["place"]["spots"] == [[1, 1], [2, 2], [3, 3]] and not getattr(st, "_jl_filters", None)


def test_bridge_arm_first_uses_the_routines_own_choice_and_restores_it():
    sup = _BoxSup()
    st = sup.stask
    bridge.call(sup, {"op": "set_filters", "filters": {"step": 0, "arm_first": "left"}})
    own = st.plan_grasp
    assert st.choose_arm(None) == ("left", ("pose", 0.0))
    assert st.plan_grasp is own


def test_bridge_wrappers_never_raise_into_the_routine():
    sup = _BoxSup()
    st = sup.stask
    bridge.call(sup, {"op": "set_filters", "filters": {"step": 0, "yaw_windows": [{"arm": "left", "center": "x",
                                                                                   "half_width": 1.0}],
                                                       "pick_item": {"item": {"center": "bad"}, "step": 0}}})
    st._jl_side = "left"
    assert st.grasp_poses(None) == [("p", 0.0), ("q", 3.0)]   # a malformed window: the routine's own candidates
    assert st.look("pick") == ([], None)                        # a malformed hint: the routine's own look
    assert bridge.call(sup, {"op": "mark_step_done", "step": 0}) == bridge.DONE
    assert st.run_step("go")["success"] is True and st.run_step("go")["success"] is False


def test_describe_of_a_routine_with_no_family():
    class _S:
        stask = object()
    d = bridge.call(_S(), {"op": "describe"})
    assert d["kind"] == "description" and d["family"] == "other" and d["robot_xy"] is None
    assert bridge.call(_S(), {"op": "nope"})["kind"] == "error"


def test_blockers_follow_the_robot():
    from jl_generic.geometry import blockers
    tgt = item(0.40, 0.10)
    front_x, front_y = item(0.30, 0.10, 0.2), item(0.40, 0.00, 0.2)
    assert blockers(tgt, [front_x, front_y], 0.1) == [front_x]                  # the robot at -x
    assert blockers(tgt, [front_x, front_y], 0.1, robot=[0.40, -0.5]) == [front_y]   # the robot at -y
    assert math.isfinite(blockers(tgt, [], 0.1, robot=[0.40, 0.10]) == [] and 1.0)
