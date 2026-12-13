"""The hybrid bench library (compiled build): the round-1 port for the procedure it was written for, the generic
library for every other procedure.

`make(sup)` is what the supervisor loads (installed as `library/r1.py`, the slot the supervisor loads a bench library
from). The supervisor makes one library per shift, with `sup.task` = the shift's procedure; `make` asks the round-1
port's own procedure gate (`jane_lib.r1_decides`) once and returns that library whole:

- the round-1 port's procedure: the round-1 port (`jane_lib.make(sup, "r1", ...)`), as r1-rs's loader makes it;
- any other procedure, or none: the generic library (`jane_lib.make_generic(sup, bridge, ...)`), as generic-rs's
  loader makes it.

Nothing else chooses between them. Both are in the `jane_lib` extension next to this file; `bridge.py` is the generic
library's adapter to the routine. `models/` holds the hand checker for both: `resnet18.safetensors` with `hand.json`
(the generic library's name for the head) and `hand_r1.json` (the round-1 port's). As in r1-rs's loader, a build
stamped x86-64-v3 (`jane_lib.build.json`) checks the CPU first, so an older CPU gets an ImportError that names what is
missing instead of a crash.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
# x86-64-v3, as /proc/cpuinfo names the flags (abm = LZCNT)
NEEDS = ("avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave")


def _built_for_v3() -> bool:
    try:
        return json.loads((HERE / "jane_lib.build.json").read_text()).get("cpu") == "x86-64-v3"
    except (OSError, ValueError):
        return False


def _missing_flags() -> list[str]:
    if platform.machine() not in ("x86_64", "AMD64"):
        return [f"an x86_64 CPU (this is {platform.machine()})"]
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return []  # cannot tell: let the loader decide
    flags = next((ln.split(":", 1)[1].split() for ln in text.splitlines() if ln.startswith("flags")), [])
    return [f for f in NEEDS if f not in flags]


if _built_for_v3():
    _missing = _missing_flags()
    if _missing:
        raise ImportError(f"jane_lib needs CPU support for {', '.join(_missing)} (built for x86-64-v3)")

from . import bridge, jane_lib  # noqa: E402  (after the CPU check)


def procedure(sup) -> str | None:
    """The shift's procedure id as the supervisor gives it (`sup.task`), None when it has none."""
    task = getattr(sup, "task", None)
    return task if isinstance(task, str) else None


def make(sup):
    # version = this loader's name (r1, r2, ...): a copy of this file as rK.py reports rK; lib.build names the build
    # that answers (r1-rs, or generic-rs-...)
    loader = __name__.rpartition(".")[2]
    if jane_lib.r1_decides(procedure(sup)):
        return jane_lib.make(sup, "r1", MODELS, loader=loader)
    return jane_lib.make_generic(sup, bridge, MODELS, loader=loader)
