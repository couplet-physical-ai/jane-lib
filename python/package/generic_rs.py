"""The generic bench library (compiled build): skills for any pick-and-place task.

The design is the jane-lib repository's docs/design-generic.md. The brain is the compiled `jane_lib` extension next to
this file (jl-skills and jl-tasks of the jane-lib workspace); `bridge.py` is the one
adapter to the routine. `make(sup)` is what the supervisor loads (installed as `library/r1.py`, the slot the supervisor
loads a bench library from).
"""
from __future__ import annotations

from pathlib import Path

from . import bridge, jane_lib

MODELS = Path(__file__).resolve().parents[1] / "models"


def make(sup):
    # version = this loader's name (r1, r2, ...): a copy of this file as rK.py reports rK; lib.build names the build
    return jane_lib.make_generic(sup, bridge, MODELS, loader=__name__.rpartition(".")[2])
