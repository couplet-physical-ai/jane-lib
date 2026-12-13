"""The bench library, round 1, compiled (r1-rs): the Rust port of r1 behind the robot's library interface.

`make(sup)` is what the supervisor loads. The brain is the `jane_lib` extension next to this file; `models/` holds the
hand checker (resnet18.safetensors + hand_r1.json). The shipped x86_64 build uses x86-64-v3 instructions: when the
stamp next to the extension (`jane_lib.build.json`, written by the build) says so and this is an x86_64 machine, the
CPU is checked first, so an older CPU gets an ImportError that names what is missing instead of a crash. A build
without the stamp (one built on and for this machine, any architecture) is loaded as it is.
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

from . import jane_lib  # noqa: E402  (after the CPU check)


def make(sup):
    # version = this loader's name (r1, r2, ...): a copy of this file as rK.py reports rK; lib.build is "r1-rs"
    return jane_lib.make(sup, "r1", MODELS, loader=__name__.rpartition(".")[2])
