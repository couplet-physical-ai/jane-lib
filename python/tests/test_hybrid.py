"""The hybrid package (package/hybrid_rs.py, assembled by assemble.hybrid) dispatches by procedure: for the round-1
port's own procedure it is the round-1 port (r1-rs), for any other procedure, or none, the generic library
(generic-rs), and each answers every recorded point exactly as that library does. Needs the built extension:

    JL_SHIM=DIR_WITH_jane_lib.abi3.so JL_MODELS=MODELS_DIR python -m pytest python/tests/test_hybrid.py

JL_MODELS: hand_r1.json + resnet18.safetensors (as ops/ci.sh lays them out). The points are the committed train
fixture of the round-1 replay (ops/tests/fixtures/replay): its decision points, inline checks and a third of its
monitor points with their frames, put to one library per recorded shift, in log order. The known procedure's id comes
from the task modules (`jl_tasks`), never spelled here.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import assemble  # noqa: E402
from jl_tasks import modules  # noqa: E402

SHIM = os.environ.get("JL_SHIM")
MODELS = Path(os.environ.get("JL_MODELS", "models"))
FIXTURE = ROOT / "ops" / "tests" / "fixtures" / "replay"
OTHER = "another-procedure"   # a procedure with no task module
MONITOR_EVERY = 3
pytestmark = pytest.mark.skipif(not SHIM, reason="JL_SHIM is not set (the compiled extension)")


class _Routine:
    events: list = []


class _Sup:
    def __init__(self, task, ccfg: dict) -> None:
        if task is not None:
            self.task = task
        self.ccfg = dict(ccfg)
        self.stask = _Routine()
        self.wide = None


def known() -> str:
    """The known procedure: the one task module the round-1 port was written for."""
    (m,) = modules()
    return m.task


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    """The assembled hybrid package, imported as the supervisor imports a library (its own copy of the extension)."""
    root = tmp_path_factory.mktemp("hybrid")
    name = f"hybrid_{uuid.uuid4().hex[:8]}"
    assemble.hybrid(root / name, MODELS, Path(SHIM) / "jane_lib.abi3.so")
    (root / name / "__init__.py").write_text("")
    sys.path.insert(0, str(root))
    loader = importlib.import_module(f"{name}.library.r1")
    return {"dir": root / name, "loader": loader, "jl": loader.jane_lib, "bridge": loader.bridge,
            "models": root / name / "models"}


@pytest.fixture(scope="module")
def points():
    rows = [json.loads(x) for x in (FIXTURE / "points.jsonl").read_text().splitlines() if x.strip()]
    mon = [r for r in rows if r["kind"] == "monitor"]
    keep = {id(r) for r in mon[::MONITOR_EVERY]}
    return [r for r in rows if r["kind"] != "monitor" or id(r) in keep]


def _frames(row: dict, cache: dict) -> dict:
    from PIL import Image

    out = {}
    for cam, rel in (row.get("frames") or {}).items():
        if rel not in cache:
            with Image.open(FIXTURE / rel) as im:
                cache[rel] = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        out[cam] = cache[rel]
    return out


def _plain(a):
    """An answer as data: callables (recovery code) as a marker, the rest as given."""
    if isinstance(a, dict):
        return {k: _plain(v) for k, v in sorted(a.items())}
    if isinstance(a, (list, tuple)):
        return [_plain(v) for v in a]
    return "<callable>" if callable(a) else a


def answers(make, task, points: list) -> list:
    """Every point put to a library made per recorded shift for `task` (as the supervisor makes one per shift and
    passes its own task to decide), in log order: [(kind, answer as JSON)]."""
    libs, cache, out = {}, {}, []
    for r in points:
        if r["cell"] not in libs:
            libs[r["cell"]] = make(_Sup(task, r["ccfg"]))
        lib, a, fr = libs[r["cell"]], r["args"], _frames(r, cache)
        if r["kind"] == "monitor":
            got = [("monitor", lib.monitor(fr, a["sensors"], a["stage"])), ("hold", lib.hold(fr, a["sensors"], a["stage"]))]
        elif r["kind"] == "accept":
            got = [("accept", lib.accept(a["id"], a["check"], a["sensors"], fr, a["stage"]))]
        else:
            v = {"ok": False, "reason": a["failure"]}
            att = {"n": 1, "reason": a["failure"], "success": False}
            got = [("decide", lib.decide(task, v, att, [], a["sensors"], fr, a["stage"])),
                   ("default_decide", lib.default_decide(task, v, att))]
        out += [(k, json.dumps(_plain(x), sort_keys=True)) for k, x in got]
    return out


def _r1(pkg):
    """r1-rs, as its loader (jl-r1/package/r1.py) makes it."""
    return lambda sup: pkg["jl"].make(sup, "r1", pkg["models"], loader="r1")


def _generic(pkg):
    """generic-rs, as its loader (package/generic_rs.py) makes it."""
    return lambda sup: pkg["jl"].make_generic(sup, pkg["bridge"], pkg["models"], loader="r1")


def _decisions(ans: list) -> list:
    return [x for k, x in ans if k == "decide"]


def test_the_package_carries_both_libraries_heads(pkg):
    m = pkg["models"]
    assert sorted(p.name for p in m.iterdir()) == ["hand.json", "hand_r1.json", "resnet18.safetensors"]
    assert (m / "hand.json").read_bytes() == (m / "hand_r1.json").read_bytes()
    assert (pkg["dir"] / "library" / "bridge.py").is_file()


def test_the_gate_is_the_round1_ports(pkg):
    jl = pkg["jl"]
    assert jl.r1_decides(known())
    assert not jl.r1_decides(OTHER)
    assert not jl.r1_decides(None)
    assert not jl.r1_decides()


@pytest.mark.parametrize("task", ["known", OTHER, None])
def test_the_object_is_the_one_library(pkg, task):
    task = known() if task == "known" else task
    lib = pkg["loader"].make(_Sup(task, {"l2": "off"}))
    assert lib.version == "r1"
    if task == known():
        assert lib.build == "r1-rs"
    else:
        assert lib.build.startswith("generic-rs")


def test_the_known_procedure_answers_as_r1_rs(pkg, points):
    got = answers(pkg["loader"].make, known(), points)
    assert got == answers(_r1(pkg), known(), points)
    # the dispatch is visible: on these points the generic library decides otherwise
    assert _decisions(got) != _decisions(answers(_generic(pkg), known(), points))


@pytest.mark.parametrize("task", [OTHER, None])
def test_any_other_procedure_answers_as_generic_rs(pkg, points, task):
    got = answers(pkg["loader"].make, task, points)
    assert got == answers(_generic(pkg), task, points)
    # the dispatch is visible: the round-1 port's gate gives no decision here, the generic library does
    assert all(x == "null" for x in _decisions(answers(_r1(pkg), task, points)))
    assert any(x != "null" for x in _decisions(got))
