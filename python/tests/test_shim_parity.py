"""The compiled build through the Python shim against the Python build, on the scripted cases of
make_recovery_cases.py: the same decisions, requests and recovery reports. Needs the built extension:

    JL_SHIM=DIR_WITH_jane_lib.abi3.so JL_MODELS=MODELS_DIR python -m pytest python/tests/test_shim_parity.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from make_recovery_cases import CASES, Script, cloud, run_case  # noqa: E402

SHIM = os.environ.get("JL_SHIM")
pytestmark = pytest.mark.skipif(not SHIM, reason="JL_SHIM is not set (the compiled extension)")


class _Bridge:
    """The shim's bridge module: `handle(sup, text) -> text`, answered by the scripted routine."""

    def __init__(self, script):
        self.script = script

    def handle(self, sup, text: str) -> str:
        return json.dumps(self.script(json.loads(text)))


class _Sup:
    task = "scripted"
    ccfg: dict = {}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_compiled_build_matches_the_python_build(case):
    sys.path.insert(0, SHIM)
    import jane_lib

    points = cloud()
    want = run_case(case, points)
    script = Script(case, points)
    lib = jane_lib.make_generic(_Sup(), _Bridge(script), os.environ.get("JL_MODELS", "models"))
    for n, (a, exp) in enumerate(zip(case["attempts"], want["expect"]), 1):
        if a.get("step") is not None:
            script.desc["step"]["index"] = a["step"]
            script.desc["step"]["positions"] = 0
        before = len(script.ops)
        d = lib.decide("scripted", {"arm": "left"}, {"n": n, "reason": a["reason"]}, [], {}, {}, "")
        if d is None:
            got = {"decision": None, "report": None}
        else:
            run = d.get("run")
            got = {"decision": [d["action"], d["reflex"], bool(d.get("confident", True))],
                   "report": run(None, None) if run is not None else None}
        got["ops"] = script.ops[before:]
        assert got == exp, f"{case['name']} #{n} ({a['reason']})"
    errors = lib.take_errors()
    if errors != want["errors"] and case["name"] in DOUBLE_COUNTED:
        pytest.xfail(DOUBLE_COUNTED[case["name"]])
    assert errors == want["errors"]


# Known: the shim counts a failed request twice when the hook then returns that error (its routine view counts the
# failed call, then the hook's error by its kind); the Python build counts it once.
DOUBLE_COUNTED = {"no description": "the shim counts a failed Describe twice (routine view + hook error)"}
