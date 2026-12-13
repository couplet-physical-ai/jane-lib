"""P4a: pick the ball from its dish, place it in the boat. Only what is specific to this task (as jl-tasks/p4a)."""
from __future__ import annotations

TASK = "P4a"
CENTRING_CHECK = "T1.recentre_iterate"
RADIUS_BAND = (0.007, 0.017)     # m: the radii of the balls this bench uses
CENTRING_GO = 0.004              # m: go on when the ball is at most this far off the aim
CENTRING_STOP = 0.006            # m: stop when it is at least this far off; in between the rule is not sure
CENTRING_P = (0.85, 0.15, 0.55)  # P(going on is right): centred, off the aim, in between


def _off_aim(reason: str) -> float | None:
    """The distance (m) after "still " and before " mm" in the routine's centring text."""
    _, sep, after = reason.partition("still ")
    num, sep2, _ = after.partition(" mm")
    if not sep or not sep2:
        return None
    try:
        v = float(num.strip())
    except ValueError:
        return None
    return v / 1000.0 if v == v and abs(v) != float("inf") else None


class P4a:
    task = TASK

    @staticmethod
    def radius_band(r0: float) -> tuple[float, float]:
        return RADIUS_BAND

    @staticmethod
    def accept(check: str, reason: str):
        if check != CENTRING_CHECK:
            return None
        off = _off_aim(reason)
        if off is None:
            return None
        p_go, p_stop, p_unsure = CENTRING_P
        if off <= CENTRING_GO:
            return {"go_on": True, "p": p_go, "confident": True, "rule": "p4a:centred<=4mm"}
        if off >= CENTRING_STOP:
            return {"go_on": False, "p": p_stop, "confident": True, "rule": "p4a:centred>=6mm"}
        return {"go_on": True, "p": p_unsure, "confident": False, "rule": "p4a:centred:unsure"}
