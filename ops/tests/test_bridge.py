"""The routine bridge (python/bridge.py) on fakes: the look skill's request (ask_look) with and without the skill.

    python3 -m unittest ops/tests/test_bridge.py -v

Stdlib + numpy (bridge.py imports numpy); no extension, no GPU.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import bridge  # noqa: E402


class Routine:
    events: list = []


class Sup:
    """A supervisor without the look skill."""

    def __init__(self) -> None:
        self.task = "P4a"
        self.stask = Routine()


class LookSup(Sup):
    """A supervisor with the look skill: answers as floor/vlm.py `LookSupervisor.look` does."""

    def __init__(self, answers: dict) -> None:
        super().__init__()
        self.answers, self.asked = answers, []

    def look(self, question: str, fresh: bool = False):
        self.asked.append((question, fresh))
        r = self.answers.get(question)
        if isinstance(r, Exception):
            raise r
        return r


def none(q: str) -> dict:
    return {"kind": "look_answer", "question": q, "answer": None, "p": None, "age_s": 0.0}


class AskLook(unittest.TestCase):
    def test_without_the_skill_no_answer(self) -> None:
        for q in ("monitor", "hand", "label"):
            self.assertEqual(bridge.call(Sup(), {"op": "ask_look", "question": q, "fresh": True}), none(q))

    def test_no_routine_is_still_asked(self) -> None:
        sup = LookSup({"hand": {"choice": "no", "p": 0.8, "probs": None, "age_s": 0.0}})
        del sup.stask
        out = bridge.call(sup, {"op": "ask_look", "question": "hand", "fresh": True})
        self.assertEqual(out["answer"], "no")

    def test_answers_cached_fresh_and_label(self) -> None:
        sup = LookSup({
            "where": {"choice": "bench", "p": 0.91, "probs": {"bench": 0.91}, "t": 3.0, "age_s": 0.4},
            "go_on": {"choice": "STOP", "p": 0.7, "probs": None, "age_s": 0.0},
            "label": {"choice": "part 12-B", "p": None, "probs": None, "age_s": 0.0},
            "placed": None,
            "upright": {"choice": None, "p": None},
        })
        out = bridge.call(sup, {"op": "ask_look", "question": "where", "fresh": False})
        self.assertEqual(out, {"kind": "look_answer", "question": "where", "answer": "bench", "p": 0.91, "age_s": 0.4})
        out = bridge.call(sup, {"op": "ask_look", "question": "go_on", "fresh": True})
        self.assertEqual((out["answer"], out["p"], out["age_s"]), ("STOP", 0.7, 0.0))
        out = bridge.call(sup, {"op": "ask_look", "question": "label", "fresh": True})
        self.assertEqual(out, {"kind": "look_answer", "question": "label", "answer": {"text": "part 12-B"}, "p": None,
                               "age_s": 0.0})
        self.assertEqual(bridge.call(sup, {"op": "ask_look", "question": "placed", "fresh": True}), none("placed"))
        self.assertEqual(bridge.call(sup, {"op": "ask_look", "question": "upright", "fresh": False}), none("upright"))
        self.assertEqual(sup.asked, [("where", False), ("go_on", True), ("label", True), ("placed", True),
                                     ("upright", False)])

    def test_the_wire_text_round_trips(self) -> None:
        sup = LookSup({"monitor": {"choice": "PAUSE", "p": 0.66, "age_s": 0.0}})
        text = bridge.handle(sup, json.dumps({"op": "ask_look", "question": "monitor", "fresh": True}))
        self.assertEqual(json.loads(text), {"kind": "look_answer", "question": "monitor", "answer": "PAUSE",
                                            "p": 0.66, "age_s": 0.0})

    def test_never_raises(self) -> None:
        sup = LookSup({"hand": RuntimeError("model gone")})
        out = bridge.call(sup, {"op": "ask_look", "question": "hand", "fresh": True})
        self.assertEqual(out["kind"], "error")
        self.assertIn("ask_look", out["reason"])
        out = bridge.call(Sup(), {"op": "ask_look"})
        self.assertEqual(out["kind"], "error")

    def test_the_routines_own_look_is_unchanged(self) -> None:
        self.assertIs(bridge._OPS["look"], bridge.look)
        self.assertIs(bridge._OPS["ask_look"], bridge.ask_look)


if __name__ == "__main__":
    unittest.main()
