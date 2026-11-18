"""Synthetic geometry cases for the cross-build check: points (fixed generator) and the Python build's answers.

    python make_geometry_cases.py OUT.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jl_generic import geometry as G  # noqa: E402


def table(rng, cx, cy, half, z, tilt=(0.0, 0.0), n=1500, noise=0.0008):
    xy = rng.uniform(-half, half, (n, 2)) + [cx, cy]
    zz = z + tilt[0] * (xy[:, 0] - cx) + tilt[1] * (xy[:, 1] - cy) + rng.normal(0, noise, n)
    return np.column_stack([xy, zz])


def cap(rng, c, r, n=300, noise=0.0003):
    th = rng.uniform(0, 2 * math.pi, n)
    ph = rng.uniform(0, math.radians(70), n)
    pts = np.column_stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)]) * r + c
    return pts + rng.normal(0, noise, pts.shape)


def block(rng, cx, cy, hx, hy, z, n=200):
    xy = rng.uniform([-hx, -hy], [hx, hy], (n, 2)) + [cx, cy]
    return np.column_stack([xy, np.full(n, z)])


def main(out: str) -> None:
    rng = np.random.default_rng(20261118)
    cases = []
    z0 = 0.02
    pts = table(rng, 0.4, 0.1, 0.12, z0, tilt=(0.02, -0.01))
    cases.append({"kind": "plane", "points": pts})
    pts = np.vstack([table(rng, 0.4, 0.1, 0.12, z0), cap(rng, [0.42, 0.08, z0 + 0.0125], 0.0125)])
    cases.append({"kind": "spheres", "points": pts, "rmin": 0.007, "rmax": 0.017})
    pts = np.vstack([table(rng, 0.3, -0.1, 0.15, z0), cap(rng, [0.25, -0.12, z0 + 0.0095], 0.0095),
                     cap(rng, [0.35, -0.05, z0 + 0.015], 0.015), block(rng, 0.3, -0.2, 0.02, 0.02, z0 + 0.03)])
    cases.append({"kind": "spheres", "points": pts, "rmin": 0.007, "rmax": 0.017})
    # a cloud past the plane fit's sample (the hypotheses are counted on every third point)
    pts = np.vstack([table(rng, 0.4, 0.1, 0.1, z0, tilt=(0.01, 0.005), n=6000), cap(rng, [0.38, 0.12, z0 + 0.008], 0.008)])
    cases.append({"kind": "spheres", "points": pts, "rmin": 0.007, "rmax": 0.017})
    pts = np.vstack([table(rng, 0.2, 0.2, 0.06, z0, n=2500), block(rng, 0.19, 0.21, 0.02, 0.015, z0 + 0.02)])
    cases.append({"kind": "spots", "points": pts, "center": [0.2, 0.2], "half": [0.06, 0.05], "footprint": 0.018,
                  "avoid": [[[0.2, 0.2], 0.01]]})
    for c in cases:
        c["points"] = np.round(c["points"], 5)
        P = c["points"]
        near = P[np.abs(P[:, 2] - z0) < 0.004]
        pl = G.fit_plane(near)
        c["expect_plane"] = None if pl is None else {"normal": list(pl.normal), "d": pl.d, "inliers": pl.inliers}
        if c["kind"] == "spheres":
            ss = G.find_spheres(P, pl, c["rmin"], c["rmax"])
            c["expect_spheres"] = [{"center": list(s.center), "radius": s.radius, "points": s.points} for s in ss]
        if c["kind"] == "spots":
            c["expect_spots"] = [list(s) for s in G.free_spots(P, pl, c["center"], c["half"], c["footprint"],
                                                                 avoid=[(tuple(a[0]), a[1]) for a in c["avoid"]])]
        c["points"] = c["points"].tolist()
    Path(out).write_text(json.dumps(cases))
    for c in cases:
        print(c["kind"], c.get("expect_plane"), c.get("expect_spheres"), c.get("expect_spots"))


if __name__ == "__main__":
    main(sys.argv[1])
