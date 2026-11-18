"""Task modules: only what is specific to one task. A task without a module gets the generic library as it is."""
from __future__ import annotations

import re


class P4a:
    """Pick the ball from its dish, place it in the boat."""
    task = "P4a"
    check_ids = ("T1.recentre_iterate",)
    go_mm, stop_mm = 4.0, 6.0   # the wrist camera's centring check: go on at or below 4 mm, stop at or above 6 mm

    @staticmethod
    def radius_band(r0: float) -> tuple[float, float]:
        return (0.007, 0.017)

    def accept(self, wid: str, reason: str):
        if wid not in self.check_ids:
            return None
        m = re.search(r"still ([0-9.]+) mm", reason)
        if not m:
            return None
        mm = float(m.group(1))
        if mm <= self.go_mm:
            return {"go_on": True, "p": 0.85, "confident": True, "rule": f"p4a:centred<={self.go_mm:g}mm"}
        if mm >= self.stop_mm:
            return {"go_on": False, "p": 0.15, "confident": True, "rule": f"p4a:centred>={self.stop_mm:g}mm"}
        return {"go_on": True, "p": 0.55, "confident": False, "rule": "p4a:centred:unsure"}


MODULES = {"P4a": P4a}


def module_for(task):
    cls = MODULES.get(str(task or ""))
    return None if cls is None else cls()
