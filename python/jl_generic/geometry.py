"""Geometry on camera points (world frame, metres): a plane fit, a free-radius sphere fit, a sphere search, a
free-spot search, and the item-list helpers (a relaxed size match, the items standing in front of an item).

Deterministic: the only random draws come from a small linear congruential generator with a fixed start, so the
Python and the compiled builds give the same answers on the same points.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass

import numpy as np

PLANE_TOL = 0.003      # m: inlier distance of the plane fit
PLANE_ROUNDS = 64      # three-point hypotheses
PLANE_SAMPLE_PTS = 2000  # a hypothesis is counted on every k-th point; the best one's inliers come from all points
SPHERE_CELL = 0.004    # m: grid cell of the blob split above the support
SPHERE_MIN_PTS = 20
SPHERE_RMS = 0.0015    # m
SPOT_CELL = 0.005      # m: occupancy grid of the free-spot search
SPOT_HEIGHT = 0.008    # m above the support counts as occupied
SPHERE_ABOVE = (0.003, 0.05)   # m: a sphere search keeps points this far above the support plane
SIZE_HEIGHT_FRAC, SIZE_HEIGHT_MIN = 0.3, 0.01   # relaxed size match: height tolerance (fraction, or m if larger)
SIZE_FACE_SLACK = 0.03         # m: relaxed size match: the top face may exceed the size's by this much
SIZE_FACE_MIN_FRAC = 0.5       # relaxed size match: each top-face extent is at least this fraction of the size's
                               # (a wall, a rim or a board seen edge-on is a sliver of its footprint, not the item)


class Lcg:
    """64-bit linear congruential generator (Knuth's MMIX constants)."""

    def __init__(self, state: int = 0x2545F4914F6CDD1D):
        self.s = state & 0xFFFFFFFFFFFFFFFF

    def below(self, n: int) -> int:
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self.s >> 33) % max(1, n)


@dataclass(frozen=True)
class Plane:
    normal: tuple[float, float, float]
    d: float
    inliers: int

    def height(self, p) -> float:
        return float(self.normal[0] * p[0] + self.normal[1] * p[1] + self.normal[2] * p[2] + self.d)


@dataclass(frozen=True)
class Sphere:
    center: tuple[float, float, float]
    radius: float
    points: int
    rms: float


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _plane_from(p1, p2, p3):
    p1, p2, p3 = (tuple(float(v) for v in p) for p in (p1, p2, p3))
    u = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
    v = (p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2])
    c = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    k = math.sqrt(_dot(c, c))
    if k < 1e-12:
        return None
    sign = -1.0 if c[2] < 0.0 else 1.0
    n = (sign * c[0] / k, sign * c[1] / k, sign * c[2] / k)
    return n, -_dot(n, p1)


def _height(P: np.ndarray, plane: Plane) -> np.ndarray:
    """Signed height of every point above a plane, in the same order of operations as the compiled build."""
    n = plane.normal
    return P[:, 0] * n[0] + P[:, 1] * n[1] + P[:, 2] * n[2] + plane.d


def _off_plane(P: np.ndarray, n, d: float) -> np.ndarray:
    """|n . p + d| per point, in the same order of operations as the compiled build."""
    return np.abs(P[:, 0] * n[0] + P[:, 1] * n[1] + P[:, 2] * n[2] + d)


def unpack_points(v) -> np.ndarray:
    """A point cloud from the wire: a list of [x, y, z], or packed {"f32le": base64 over little-endian float32 x, y, z}.
    A malformed pack raises ValueError (never an empty cloud)."""
    if isinstance(v, dict):
        if set(v) != {"f32le"}:
            raise ValueError(f"packed points: unexpected keys {sorted(v)}")
        raw = base64.b64decode(v["f32le"], validate=True)
        if len(raw) % 12:
            raise ValueError(f"packed points: {len(raw)} bytes is not a whole number of points")
        a = np.frombuffer(raw, "<f4").astype(float).reshape(-1, 3)
        if not np.isfinite(a).all():
            raise ValueError("packed points: a coordinate is not finite")
        return a
    return np.asarray(v or [], float).reshape(-1, 3)


def fit_plane(pts: np.ndarray, max_tilt_deg: float = 20.0) -> Plane | None:
    """A near-horizontal support plane: RANSAC on three-point hypotheses, then least squares (height on x, y) on the
    inliers."""
    P = np.asarray(pts, float).reshape(-1, 3)
    n_pts = len(P)
    if n_pts < 30:
        return None
    rng = Lcg()
    cos_max = math.cos(math.radians(max_tilt_deg))
    best, best_n = None, 0
    S = P[::max(1, -(-n_pts // PLANE_SAMPLE_PTS))]
    for _ in range(PLANE_ROUNDS):
        i, j, k = rng.below(n_pts), rng.below(n_pts), rng.below(n_pts)
        h = _plane_from(P[i], P[j], P[k])
        if h is None or h[0][2] < cos_max:
            continue
        cnt = int(np.count_nonzero(_off_plane(S, h[0], h[1]) < PLANE_TOL))
        if cnt > best_n:
            best, best_n = h, cnt
    if best is None:
        return None
    inl = P[_off_plane(P, best[0], best[1]) < PLANE_TOL]
    A = np.hstack([inl[:, :2], np.ones((len(inl), 1))])
    try:
        a, b, c = np.linalg.solve(A.T @ A, A.T @ inl[:, 2])
    except np.linalg.LinAlgError:
        return None
    s = math.sqrt(a * a + b * b + 1.0)
    return Plane((-a / s, -b / s, 1.0 / s), -c / s, len(inl))


def fit_sphere(pts: np.ndarray, rmin: float, rmax: float) -> Sphere | None:
    """Free-radius sphere: the algebraic fit, then Gauss-Newton on centre and radius. None when it leaves [rmin, rmax]
    or does not converge to a finite answer."""
    P = np.asarray(pts, float).reshape(-1, 3)
    if len(P) < SPHERE_MIN_PTS:
        return None
    A = np.hstack([2 * P, np.ones((len(P), 1))])
    b = (P ** 2).sum(axis=1)
    try:
        sol = np.linalg.solve(A.T @ A, A.T @ b)
    except np.linalg.LinAlgError:
        return None
    c = sol[:3]
    r2 = float(sol[3] + c @ c)
    r = math.sqrt(r2) if r2 > 0 else 0.5 * (rmin + rmax)
    for _ in range(20):
        v = P - c
        d = np.linalg.norm(v, axis=1)
        d = np.where(d < 1e-9, 1e-9, d)
        J = np.hstack([-v / d[:, None], -np.ones((len(P), 1))])
        try:
            step = np.linalg.solve(J.T @ J, -(J.T @ (d - r)))
        except np.linalg.LinAlgError:
            return None
        c = c + step[:3]
        r = r + float(step[3])
        if not (math.isfinite(r) and rmin * 0.5 < r < rmax * 2):
            return None
        if float(np.linalg.norm(step)) < 1e-7:
            break
    if not (rmin <= r <= rmax):
        return None
    res = np.linalg.norm(P - c, axis=1) - r
    return Sphere((float(c[0]), float(c[1]), float(c[2])), float(r), len(P), float(math.sqrt(float(np.mean(res ** 2)))))


def _components(cells: dict) -> list[list]:
    """4-connected components of grid cells -> lists of cell keys (deterministic order)."""
    seen, out = set(), []
    for start in sorted(cells):
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in ((cur[0] + 1, cur[1]), (cur[0] - 1, cur[1]), (cur[0], cur[1] + 1), (cur[0], cur[1] - 1)):
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        out.append(comp)
    return out


def find_spheres(pts: np.ndarray, plane: Plane | None, rmin: float, rmax: float, *,
                 exclude: list | None = None) -> list[Sphere]:
    """Spheres resting on (or a little above) the support: points 3-50 mm above it, split into blobs on a grid, a
    free-radius fit per blob; kept when the fit is tight and the centre sits about one radius above the support.
    ``exclude``: squares ((x, y), half) whose points are ignored. Best (most points) first."""
    P = np.asarray(pts, float).reshape(-1, 3)
    if plane is not None and len(P):
        h = _height(P, plane)
        P = P[(h > SPHERE_ABOVE[0]) & (h < SPHERE_ABOVE[1])]
    for (ex, ey), eh in exclude or ():
        P = P[~((np.abs(P[:, 0] - ex) < eh) & (np.abs(P[:, 1] - ey) < eh))]
    if len(P) < SPHERE_MIN_PTS:
        return []
    keys = np.floor(P[:, :2] / SPHERE_CELL).astype(np.int64)
    cells: dict = {}
    for idx, (kx, ky) in enumerate(keys.tolist()):
        cells.setdefault((kx, ky), []).append(idx)
    out = []
    for comp in _components(cells):
        idx = [i for c in comp for i in cells[c]]
        if len(idx) < SPHERE_MIN_PTS:
            continue
        s = fit_sphere(P[idx], rmin, rmax)
        if s is None or s.rms > SPHERE_RMS:
            continue
        if plane is not None:
            hz = plane.height(s.center)
            if hz < s.radius - 0.004 or hz > s.radius + 0.03:
                continue
        out.append(s)
    out.sort(key=lambda s: -s.points)
    return out


def free_spots(pts: np.ndarray, plane: Plane | None, center_xy, half_xy, footprint: float, *,
               avoid: list | None = None, n: int = 3) -> list[tuple[float, float]]:
    """Free spots in a rectangular region: cells more than SPOT_HEIGHT above the support (or below it: a hole) are
    occupied, the region's border counts as occupied; a spot needs every occupied cell at least ``footprint`` away.
    Ordered by distance to the region centre, thinned to one per footprint; ``avoid`` = [((x, y), radius)] spots to
    leave out (a spot that already failed)."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hx, hy = float(half_xy[0]), float(half_xy[1])
    nx, ny = max(1, int(math.ceil(2 * hx / SPOT_CELL))), max(1, int(math.ceil(2 * hy / SPOT_CELL)))
    occ = np.zeros((nx, ny), bool)
    seen = np.zeros((nx, ny), bool)
    P = np.asarray(pts, float).reshape(-1, 3)
    if len(P):
        ix = np.floor((P[:, 0] - (cx - hx)) / SPOT_CELL).astype(np.int64)
        iy = np.floor((P[:, 1] - (cy - hy)) / SPOT_CELL).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        h = _height(P, plane) if plane is not None else np.zeros(len(P))
        seen[ix[ok], iy[ok]] = True
        bad = ok & (np.abs(h) > SPOT_HEIGHT)
        occ[ix[bad], iy[bad]] = True
    occ_cells = np.argwhere(occ | ~seen)
    cand = []
    for i in range(nx):
        for j in range(ny):
            x, y = cx - hx + (i + 0.5) * SPOT_CELL, cy - hy + (j + 0.5) * SPOT_CELL
            border = min(x - (cx - hx), (cx + hx) - x, y - (cy - hy), (cy + hy) - y)
            if border < footprint:
                continue
            if len(occ_cells):
                ox = cx - hx + (occ_cells[:, 0] + 0.5) * SPOT_CELL
                oy = cy - hy + (occ_cells[:, 1] + 0.5) * SPOT_CELL
                if float(np.min(np.hypot(ox - x, oy - y))) < footprint:
                    continue
            if any(math.hypot(x - a[0][0], y - a[0][1]) < a[1] for a in avoid or ()):
                continue
            cand.append((math.hypot(x - cx, y - cy), x, y))
    cand.sort()
    out: list[tuple[float, float]] = []
    for _, x, y in cand:
        if all(math.hypot(x - a, y - b) >= footprint for a, b in out):
            out.append((round4(x), round4(y)))
        if len(out) >= n:
            break
    return out


def footprint_reach(size, faces) -> float:
    """Half the largest top-face extent of a known size over its allowed faces (m; 0 without a face): how far outside a
    region the centre of an item of that size can lie while its footprint still reaches into the region."""
    reach = 0.0
    for hk in faces:
        if not 0 <= int(hk) < len(size):
            continue
        for j, v in enumerate(size):
            if j != int(hk):
                reach = max(reach, 0.5 * float(v))
    return reach


def size_distance(item: dict, size, faces) -> float:
    """How far a perceived box item (top-face extents, height) is from a known size standing on any allowed face, with
    a relaxed tolerance (m; inf = not this item): its height within SIZE_HEIGHT_FRAC (or SIZE_HEIGHT_MIN), each
    top-face extent at most SIZE_FACE_SLACK above and at least SIZE_FACE_MIN_FRAC of the size's on that face."""
    best = math.inf
    for hk in faces:
        hgt = float(size[hk])
        rest = sorted((float(size[j]) for j in range(3) if j != hk), reverse=True)
        if abs(item["height"] - hgt) > max(SIZE_HEIGHT_MIN, SIZE_HEIGHT_FRAC * hgt):
            continue
        if item["major"] > rest[0] + SIZE_FACE_SLACK or item["minor"] > rest[1] + SIZE_FACE_SLACK:
            continue
        if item["major"] < SIZE_FACE_MIN_FRAC * rest[0] or item["minor"] < SIZE_FACE_MIN_FRAC * rest[1]:
            continue
        d = abs(item["height"] - hgt) + 0.5 * (abs(item["major"] - rest[0]) + abs(item["minor"] - rest[1]))
        best = min(best, d)
    return best


BLOCK_AHEAD = 0.15     # m: a blocking item is at most this far in front of the target
BLOCK_ASIDE = 0.07     # m: ... and at most this far aside
BLOCK_MAX_H = 0.35     # m: taller, it is not an item (a post, a wall)


def round4(x: float) -> float:
    """Rounded to 0.1 mm (ties to even, as the Rust build)."""
    return round(x * 1e4) / 1e4


def toward_robot(target: dict, robot) -> tuple[float, float]:
    """The unit direction from ``target`` towards the robot (``robot``: where it stands, world x, y); without one, the
    bench's own layout (the robot at -x)."""
    if robot is None:
        return (-1.0, 0.0)
    vx, vy = robot[0] - target["center"][0], robot[1] - target["center"][1]
    n = math.sqrt(vx * vx + vy * vy)
    return (vx / n, vy / n) if math.isfinite(n) and n > 1e-9 else (-1.0, 0.0)


def blockers(target: dict, items: list[dict], min_height: float, robot=None) -> list[dict]:
    """Items standing between the robot and ``target`` (up to BLOCK_AHEAD in front of it towards the robot, within
    BLOCK_ASIDE aside) and taller than ``min_height``; nearest the target first."""
    ux, uy = toward_robot(target, robot)
    out = []
    for it in items:
        dx, dy = it["center"][0] - target["center"][0], it["center"][1] - target["center"][1]
        along, across = dx * ux + dy * uy, abs(dx * uy - dy * ux)
        if it["height"] >= min_height and 0.0 < along < BLOCK_AHEAD and across < BLOCK_ASIDE \
                and it["height"] <= BLOCK_MAX_H:
            out.append((along, it))
    out.sort(key=lambda t: t[0])
    return [it for _, it in out]
