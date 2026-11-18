"""Adapters between the bench library (Rust) and the routine's own Python values.

Only what has to stay Python because the routine is Python: a pose subclass whose pre-grasp sits lower, and the
numpy generators (by stream number) the routine's perception takes.
"""
import numpy as np

_LOWPRE = {}


def low_pre_pose(pose, h):
    """The same grasp pose, whose pre-grasp (the routine asks pose.translated(dz=0.07)) sits ``h`` above it."""
    base = type(pose)
    if getattr(base, "_r1_low_pre", None) is not None:
        base = base.__mro__[1]
    key = (base, round(float(h), 4))
    cls = _LOWPRE.get(key)
    if cls is None:
        def translated(self, dx=0.0, dy=0.0, dz=0.0, *, local=False, _h=float(h), _b=base):
            if not local and dx == 0.0 and dy == 0.0 and abs(float(dz) - 0.07) < 1e-9:
                dz = _h
            return _b.translated(self, dx, dy, dz, local=local)

        cls = type(f"LowPre{base.__name__}", (base,), {"translated": translated, "_r1_low_pre": float(h)})
        _LOWPRE[key] = cls
    return cls(pose.position, pose.quat)


def rng(stream):
    return np.random.default_rng(int(stream))


def sample_indices(n, k, stream):
    return np.random.default_rng(int(stream)).choice(int(n), int(k), replace=False)


def points(a):
    """(N, 3) float64, C-contiguous."""
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1, 3))
