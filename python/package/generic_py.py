"""The generic bench library (Python build): skills for any pick-and-place task.

The design is the jane-lib repository's docs/design-generic.md. The brain is the `jl_generic` package next to this
file (failure adapter, ladders, recovery code, geometry, hand checker on the CPU), the task modules are `jl_tasks`;
`bridge.py` is the one adapter to the routine. `make(sup)` is what the supervisor loads (installed as `library/r1.py`,
the slot the supervisor loads a bench library from).
"""
from __future__ import annotations

from pathlib import Path

from . import bridge, jl_tasks
from .jl_generic.library import Generic

MODELS = Path(__file__).resolve().parents[1] / "models"


def make(sup):
    return Generic(sup, lambda req: bridge.call(sup, req), MODELS, jl_tasks.modules(), device="cpu")
