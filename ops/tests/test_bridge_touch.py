"""The routine bridge (python/bridge.py) on fakes: the wrist requests go to the supervisor's own typed wire.

    python3 -m unittest ops/tests/test_bridge_touch.py -v

Stdlib + numpy (bridge.py imports numpy); no extension, no robot.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import bridge  # noqa: E402

OPS = ("wrist_force", "zero_wrist", "move_until_contact", "press_and_slide", "spiral_search")


class Routine:
    events: list = []


class Sup:
    """A supervisor without a wrist reading (every cell before the force sensing)."""

    def __init__(self) -> None:
        self.task = "P4a"
        self.stask = Routine()


class Touch:
    """The supervisor's `touch` as floor/touch.py's `Touch.call` answers: {"op", fields} -> {"kind": op, ...}."""

    def __init__(self) -> None:
        self.asked: list = []

    def call(self, req: dict) -> dict:
        self.asked.append(dict(req))
        op = req["op"]
        if op == "wrist_force":
            return {"kind": op, "ok": True, "arm": req["arm"], "force_n": [0.0, 0.0, 1.5],
                    "torque_nm": [0.0, 0.0, 0.0], "hand_force_n": [0.0, 0.0, -9.0], "spread_n": [0.0, 0.0, 0.0],
                    "zeroed": True}
        return {"kind": op, "ok": False, "reason": "no contact within the travel", "t_s": 1.0}


class TouchSup(Sup):
    def __init__(self) -> None:
        super().__init__()
        self.touch = Touch()


class WristRequests(unittest.TestCase):
    def test_routed_to_the_supervisors_touch_as_sent(self) -> None:
        sup = TouchSup()
        req = {"op": "move_until_contact", "arm": "left", "direction": [0.0, 0.0, -1.0], "force_n": 3.0,
               "speed": 0.01, "max_travel": 0.1}
        out = bridge.call(sup, req)
        self.assertEqual(sup.touch.asked, [req])
        self.assertEqual(out["kind"], "move_until_contact")
        self.assertFalse(out["ok"])
        r = json.loads(bridge.handle(sup, json.dumps({"op": "wrist_force", "arm": "right"})))
        self.assertEqual((r["kind"], r["ok"], r["arm"], r["force_n"]), ("wrist_force", True, "right", [0.0, 0.0, 1.5]))

    def test_without_a_wrist_reading_every_op_answers_not_ok(self) -> None:
        for op in OPS:
            self.assertEqual(bridge.call(Sup(), {"op": op, "arm": "left"}),
                             {"kind": op, "ok": False, "reason": "no wrist reading"})

    def test_no_routine_is_needed(self) -> None:
        sup = TouchSup()
        del sup.stask
        self.assertTrue(bridge.call(sup, {"op": "wrist_force", "arm": "left"})["ok"])

    def test_every_other_request_is_unchanged(self) -> None:
        sup = TouchSup()
        self.assertEqual(bridge.call(sup, {"op": "touch"})["kind"], "error")
        self.assertEqual(bridge.call(sup, {"op": "ask_look", "question": "hand", "fresh": False})["kind"],
                         "look_answer")
        self.assertEqual(sup.touch.asked, [])


if __name__ == "__main__":
    unittest.main()
