"""The Python shim (jane_lib) as the supervisor sees it: hook answers, failure counting, the checker, recovery code.

    JL_SHIM=DIR JL_MODELS=DIR python -m unittest ops/tests/test_shim.py -v

JL_SHIM: the directory holding jane_lib.abi3.so; JL_MODELS: the r1 models (hand_r1.json, resnet18.safetensors).
Stdlib + numpy (+ Pillow for the fixture frame).
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("JL_SHIM", "."))
import jane_lib  # noqa: E402

MODELS = os.environ.get("JL_MODELS", "models")
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "replay"
KINDS = ["checker", "non_finite", "panic", "bridge", "wire", "unexpected_reply", "input", "busy"]


class Routine:
    events: list = []


class Sup:
    def __init__(self) -> None:
        self.ccfg: dict = {}
        self.task = "P4a"
        self.stask = Routine()
        self.wide = None


def frame(h: int = 240, w: int = 320, v: int = 0) -> np.ndarray:
    return np.full((h, w, 3), v, np.uint8)


class Module(unittest.TestCase):
    def test_build_info_is_stamped_keys(self) -> None:
        info = jane_lib.build_info()
        for k in ("version", "build_id", "git", "target", "cpu", "toolchain", "lock_sha256", "profile"):
            self.assertIn(k, info)

    def test_error_kinds_are_the_closed_set(self) -> None:
        self.assertEqual(list(jane_lib.ERROR_KINDS), KINDS)

    def test_version_names_the_loader_and_build_the_build(self) -> None:
        lib = jane_lib.make(Sup(), "r1", MODELS, loader="r2")
        self.assertEqual((lib.version, lib.build), ("r2", "r1-rs"))
        lib = jane_lib.make(Sup(), "r1", MODELS)  # no loader name: the build's own
        self.assertEqual((lib.version, lib.build), ("r1-rs", "r1-rs"))

    def test_unknown_library_is_refused(self) -> None:
        with self.assertRaises(Exception):  # noqa: B017 - ValueError or RuntimeError, either is a refusal
            jane_lib.make(Sup(), "no-such-library", MODELS)

    def test_missing_models_are_no_answer_and_counted(self) -> None:
        # r1 loads its checker at the first question (as the Python r1 does): no answer, counted as a checker failure
        lib = jane_lib.make(Sup(), "r1", "/nonexistent/models")
        self.assertIsNone(lib.monitor({"top": frame()}, {}, None))
        self.assertEqual(lib.take_errors(), {"checker": 1})


class NullLibrary(unittest.TestCase):
    def test_no_answers_and_the_routines_give_up(self) -> None:
        lib = jane_lib.make(Sup(), "null", None)
        self.assertIsNone(lib.monitor({"top": frame()}, {}, None))
        self.assertIsNone(lib.hold({"top": frame()}, {}, None))
        self.assertIsNone(lib.decide("P4a", {"reason": "x"}, {"reason": "x"}, [], {}, {}, None))
        d = lib.default_decide("P4a", {"reason": "x"}, {"reason": "x"})
        self.assertEqual(d["action"], "GIVE_UP")
        self.assertNotIn("confident", d)
        self.assertEqual(lib.take_errors(), {})


class R1Library(unittest.TestCase):
    def setUp(self) -> None:
        self.lib = jane_lib.make(Sup(), "r1", MODELS)

    def test_monitor_answers_a_frame(self) -> None:
        m = self.lib.monitor({"top": frame()}, {}, None)
        self.assertEqual(set(m["probs"]), {"CONTINUE", "PAUSE", "ABORT_STAGE"})
        self.assertTrue(0.0 <= m["hand"] <= 1.0)
        self.assertIsInstance(m["confident"], bool)
        h = self.lib.hold({"top": frame()}, {}, None)
        self.assertEqual(h["hand"], m["hand"])
        self.assertEqual(self.lib.take_errors(), {})

    def test_no_top_frame_is_no_answer_not_an_error(self) -> None:
        self.assertIsNone(self.lib.monitor({}, {}, None))
        self.assertIsNone(self.lib.monitor(None, {}, None))
        self.assertEqual(self.lib.take_errors(), {})

    def test_unreadable_frames_are_no_answer_and_counted(self) -> None:
        self.assertIsNone(self.lib.monitor({"top": np.zeros((4,), np.float64)}, {}, None))
        self.assertIsNone(self.lib.hold({"top": "not an image"}, {}, None))
        self.assertIsNone(self.lib.monitor({"top": np.zeros((8, 8, 2), np.uint8)}, {}, None))
        self.assertIsNone(self.lib.hold([np.zeros((8, 8, 3), np.uint8)], {}, None))  # not a dict of cameras
        self.assertEqual(self.lib.take_errors(), {"input": 4})
        self.assertEqual(self.lib.take_errors(), {})  # reset

    def test_accept_outside_its_checks_is_no_answer(self) -> None:
        self.assertIsNone(self.lib.accept("not-a-check", "anything", {}, {}, None))
        self.assertEqual(self.lib.take_errors(), {})

    def test_the_task_gate(self) -> None:
        self.assertIsNone(self.lib.decide("other", {"reason": "x"}, {"reason": "x"}, [], {}, {}, None))

    def test_recovery_runs_once(self) -> None:
        rows = [json.loads(x) for x in (FIXTURE / "points.jsonl").read_text().splitlines() if x.strip()]
        row = next(r for r in rows if r["kind"] == "decide" and (r["want"]["decide"] or {}).get("run"))
        sup = Sup()
        lib = jane_lib.make(sup, "r1", MODELS)
        v = {"reason": row["args"]["failure"]}
        d = lib.decide("P4a", v, dict(v), [], row["args"]["sensors"], {}, row["args"]["stage"])
        self.assertTrue(callable(d["run"]))
        report = d["run"](sup, None)  # the offline routine has no robot: its calls fail, the code reports them
        self.assertIsInstance(report, dict)
        with self.assertRaises(RuntimeError):
            d["run"](sup, None)
        self.assertLessEqual(set(lib.take_errors()), set(KINDS))


class Checker(unittest.TestCase):
    def test_exact_reuse_and_device(self) -> None:
        c = jane_lib.HandChecker(MODELS, reuse="exact")
        f = frame(v=40)
        p1, p2 = c.p_hand(f), c.p_hand(f.copy())
        self.assertEqual(p1, p2)
        s = c.stats()
        self.assertEqual(s["calls"], 2)
        self.assertEqual(s["forwards"], 1)
        self.assertTrue(c.device.startswith(("cpu", "gpu")))
        on_gpu = c.device.startswith("gpu")   # the GPU's multiprocessors, compute capability and driver are recorded
        self.assertEqual([s[k] is not None for k in ("gpu_sms", "gpu_cc", "gpu_driver")], [on_gpu] * 3)
        self.assertEqual(s["gpu_failures"], 0)
        lo, hi = c.band()
        self.assertLess(lo, hi)

    def test_reuse_off_runs_every_frame(self) -> None:
        c = jane_lib.HandChecker(MODELS, reuse="off")
        f = frame(v=40)
        c.p_hand(f)
        c.p_hand(f)
        self.assertEqual(c.stats()["forwards"], 2)

    def test_missing_models_raise(self) -> None:
        with self.assertRaises(Exception):  # noqa: B017
            jane_lib.HandChecker("/nonexistent/models")


class Bridge:
    """The generic library's bridge module: every request is answered with an error (no routine here)."""

    @staticmethod
    def handle(sup, text: str) -> str:
        return json.dumps({"kind": "error", "reason": "no routine"})


class CheckerSettings(unittest.TestCase):
    """The checker's settings from the environment: recorded in the generic build, unreadable values counted."""

    VARS = ("JL_CHECKER_DEVICE", "JL_CHECKER_THREADS", "JL_CHECKER_REUSE")
    GPU = r"(\+sms=\d+\+cc=\d+\.\d+\+driver=\d+\.\d+)?"   # on a GPU: what its numbers depend on

    def setUp(self) -> None:
        self.saved = {k: os.environ.get(k) for k in self.VARS}

    def tearDown(self) -> None:
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_the_build_records_threads_and_reuse(self) -> None:
        os.environ["JL_CHECKER_REUSE"] = "delta:0.5"
        lib = jane_lib.make_generic(Sup(), Bridge, MODELS)
        self.assertRegex(lib.build, r"^generic-rs-\d+\+(cpu|gpu)\+threads=\d+\+reuse=delta:0\.5" + self.GPU + "$")
        self.assertEqual(lib.take_errors(), {})
        os.environ.pop("JL_CHECKER_REUSE")
        lib = jane_lib.make_generic(Sup(), Bridge, MODELS)
        self.assertRegex(lib.build, r"\+reuse=exact" + self.GPU + "$")
        self.assertEqual(lib.build.startswith("generic-rs-3+gpu"), "sms=" in lib.build)

    def test_unreadable_values_are_counted_never_silent(self) -> None:
        os.environ.update({"JL_CHECKER_DEVICE": "cpu", "JL_CHECKER_THREADS": "many", "JL_CHECKER_REUSE": "delta:x"})
        with self.assertLogs("jane_lib", "WARNING") as logs:
            lib = jane_lib.make_generic(Sup(), Bridge, MODELS)
        self.assertRegex(lib.build, r"\+reuse=exact" + self.GPU + "$")   # the default stands in
        self.assertEqual(lib.take_errors(), {"input": 2})
        self.assertEqual(lib.take_errors(), {})
        self.assertTrue(any("JL_CHECKER_REUSE" in m for m in logs.output), logs.output)
        r1 = jane_lib.make(Sup(), "r1", MODELS)   # the round-1 port reads the same settings: counted too
        self.assertEqual(r1.take_errors(), {"input": 2})
        os.environ["JL_CHECKER_DEVICE"] = "tpu"
        self.assertEqual(jane_lib.make(Sup(), "null", None).take_errors(), {})   # no checker, nothing to count
        self.assertEqual(jane_lib.make_generic(Sup(), Bridge, MODELS).take_errors(), {"input": 3})


class LibraryCheckerStats(unittest.TestCase):
    """Library.checker_stats(): the checker behind each build, read from Python (C2 compares the two compiled builds)."""

    KEYS = {"calls", "frame_hits", "input_hits", "delta_hits", "forwards", "gpu_forwards", "gpu_failures", "gpu_bytes",
            "device"}

    def test_generic_reports_its_own_checker(self) -> None:
        lib = jane_lib.make_generic(Sup(), Bridge, MODELS)
        s0 = lib.checker_stats()
        self.assertLessEqual(self.KEYS, set(s0))
        self.assertEqual((s0["calls"], s0["forwards"]), (0, 0))
        f = frame(v=50)
        for _ in range(3):
            lib.monitor({"top": f}, {}, "")
        s = lib.checker_stats()
        self.assertEqual((s["calls"], s["forwards"], s["frame_hits"]), (3, 1, 2))
        self.assertTrue(s["device"].startswith(("cpu", "gpu")))
        other = jane_lib.make_generic(Sup(), Bridge, MODELS)   # another library: its own checker
        self.assertEqual(other.checker_stats()["calls"], 0)

    def test_r1_reports_the_shared_checker_and_null_has_none(self) -> None:
        lib = jane_lib.make(Sup(), "r1", MODELS)
        lib.monitor({"top": frame(v=60)}, {}, "")
        s = lib.checker_stats()
        self.assertLessEqual(self.KEYS, set(s))
        self.assertEqual(s["calls"], jane_lib.checker_stats(MODELS)["calls"])
        self.assertIsNone(jane_lib.make(Sup(), "null", None).checker_stats())


if __name__ == "__main__":
    unittest.main()
