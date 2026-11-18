"""Checks of the generic library (either build): it loads, and a decision point gets a typed answer through the bridge.

A stand-in supervisor with a routine of no known family: every decision is a supervisor action, nothing moves.
"""
from __future__ import annotations

import importlib
import platform

import pytest

ACTIONS = {"RETRY_STAGE", "REGRASP", "REPLAN_TO_OBSERVED", "WAIT_CLEAR", "GIVE_UP"}


class _Routine:
    events: list = []


class _Sup:
    task = "bench-check"
    ccfg = {"l2": "off"}
    stask = _Routine()


def _lib():
    try:
        mod = importlib.import_module(f"{__package__}.r1")
    except ImportError as e:   # the compiled build is for the robot's machines
        pytest.skip(f"library does not load on {platform.machine()}: {e}")
    return mod.make(_Sup())


@pytest.mark.parametrize("reason", [
    "item not seen at the pick spot by the pole camera",
    "no straight-line path (descend)",
    "placement not verified (pole camera)",
    "the place is not empty",
    "something nobody wrote down",
])
def test_decide_answers(reason):
    lib = _lib()
    for n in range(12):
        d = lib.decide("bench-check", {"reason": reason}, {"n": n + 1, "reason": reason, "t0": 0.0, "t1": 2.0},
                       [], {}, {}, "")
        assert d is not None and d["action"] in ACTIONS
        if d["action"] == "GIVE_UP":
            break
    assert d["action"] == "GIVE_UP"
