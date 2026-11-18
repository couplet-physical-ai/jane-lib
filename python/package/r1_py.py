"""The bench library, round 1 (generic, Python build): skills for any pick-and-place task.

The design is the jane-lib repository's docs/design-generic.md. The brain is the `jl_generic` package next to this
file (failure adapter, ladders, recovery code, geometry, hand checker); `bridge.py` is the one adapter to the routine.
`make(sup)` is what the supervisor loads.
"""
from __future__ import annotations

from pathlib import Path

from . import bridge
from .jl_generic.library import Generic

MODELS = Path(__file__).resolve().parents[1] / "models"


def make(sup):
    return Generic(sup, lambda req: bridge.call(sup, req), MODELS)
