"""The bench library, round 1, compiled (r1-rs): the Rust port of r1 behind the robot's library interface.

`make(sup)` is what the supervisor loads. The brain is the `jane_lib` extension next to this file (built for x86_64
with x86-64-v3 instructions); `models/` holds the hand checker (resnet18.safetensors + hand_r1.json). Before loading
the extension this module checks that the CPU has the instructions it was built for, so an older CPU gets an
ImportError that names what is missing instead of a crash.
"""
from __future__ import annotations

import platform
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
# x86-64-v3, as /proc/cpuinfo names the flags (abm = LZCNT)
NEEDS = ("avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave")


def _missing_flags() -> list[str]:
    if platform.machine() not in ("x86_64", "AMD64"):
        return [f"an x86_64 CPU (this is {platform.machine()})"]
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return []  # cannot tell: let the loader decide
    flags = next((ln.split(":", 1)[1].split() for ln in text.splitlines() if ln.startswith("flags")), [])
    return [f for f in NEEDS if f not in flags]


_missing = _missing_flags()
if _missing:
    raise ImportError(f"jane_lib needs CPU support for {', '.join(_missing)} (built for x86-64-v3)")

from . import jane_lib  # noqa: E402  (after the CPU check)


def make(sup):
    return jane_lib.make(sup, "r1", MODELS)
