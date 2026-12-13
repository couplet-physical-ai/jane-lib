"""Task modules (as the jl-tasks crates): only what is specific to one task. A task without a module gets the generic
library as it is. The package entry passes `modules()` to the library; the library names no task."""
from __future__ import annotations

from .p4a import P4a


def modules() -> list:
    return [P4a()]
