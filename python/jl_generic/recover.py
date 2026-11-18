"""Recovery code: carries a plan out against the live routine through the bridge, after the supervisor's back-off and
before the next attempt. It only plans, looks, adjusts the routine's parameters (the candidate filters) or runs the
routine's own looking and clearing moves; it never commands a joint."""
from __future__ import annotations

import math

import numpy as np

from . import geometry as G
from .failures import Failure, Occupancy, Stage
from .ladder import Family, Facts, Memory, Plan, Strategy

SEARCH_EXTRA = 0.13     # m round the pick region searched for a moved or dropped item
WRIST_WIDEN = 0.06      # m
TARGET_DISC = 0.03      # m: the located item's disc kept by the pick filter
RADIUS_BAND = (0.55, 1.4)   # a sphere's measured radius may differ from the routine's by these factors
ADOPT_RADIUS = 0.002    # m: adopt a measured radius this far from the routine's
SPOT_MARGIN = 0.005     # m round an item's footprint
PUSH_MAX = 2            # blocking items pushed per recovery
PUSH_DIST = 0.14        # m
SEARCH_POINTS = 20000
SPOT_POINTS = 15000


def arm_name(a: str | None) -> str | None:
    """The wire name of an arm."""
    return None if a is None else a.capitalize()


class Ctx:
    """The library's state the recovery code reads and changes: the routine's description, the filter set, the
    library's own notes on the object, the task module, and the call into the bridge."""

    def __init__(self, call, desc: dict, filters: dict, state: dict, task_mod):
        self.call, self.desc, self.filters, self.state, self.task_mod = call, desc, filters, state, task_mod

    def ask(self, req: dict) -> dict:
        r = self.call(req)
        if not isinstance(r, dict) or r.get("kind") == "error":
            raise RuntimeError(str((r or {}).get("reason") if isinstance(r, dict) else r))
        return r

    def region(self, key: str) -> dict | None:
        return (self.desc.get("regions") or {}).get(key)

    def step(self) -> dict:
        return self.desc.get("step") or {}

    def push_filters(self) -> None:
        self.ask({"op": "set_filters", "filters": dict(self.filters)})


def _square(reg: dict, extra: float = 0.0) -> dict:
    return {"center": list(reg["center"]), "half": [reg["half"][0] + extra, reg["half"][1] + extra]}


def _items(r: dict) -> tuple[list, int | None]:
    return list(r.get("items") or []), r.get("target")


def _relaxed(ctx: Ctx, items: list) -> dict | None:
    obj = ctx.desc.get("object") or {}
    if obj.get("kind") != "box":
        return None
    best, k_best = math.inf, -1
    for k, i in enumerate(items):
        d = G.size_distance(i, obj["size"], obj.get("faces") or (0, 1, 2))
        if d < best:
            best, k_best = d, k
    return items[k_best] if math.isfinite(best) else None


def _hint(ctx: Ctx, item: dict | None) -> None:
    ctx.filters["pick_item"] = None if item is None else {"item": item, "step": int(ctx.step().get("index") or 0)}


def _points(ctx: Ctx, key: str, widen: float, below: float, above: float, n: int) -> np.ndarray:
    r = ctx.ask({"op": "points", "camera": "top", "key": key, "widen": widen, "below": below, "above": above,
                 "max_points": n})
    if r.get("kind") != "points":
        raise RuntimeError("unexpected reply to points")
    return G.unpack_points(r.get("points"))


# ------------------------------------------------------------------------------------------------ looking
def look_again(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """The pole camera over the pick region widened by SEARCH_EXTRA: find the item by shape, tell the routine where."""
    if x.family is Family.BOX:
        items, target = _items(ctx.ask({"op": "look", "key": "pick", "widen": SEARCH_EXTRA}))
        it = items[target] if target is not None else _relaxed(ctx, items)
        _hint(ctx, it)
        ctx.push_filters()
        return {"found": it is not None, "items": len(items), "how": "routine" if target is not None else "size"}
    return sphere_search(ctx)


def sphere_search(ctx: Ctx) -> dict:
    pick, place = ctx.region("pick"), ctx.region("place")
    obj = ctx.desc.get("object") or {}
    if pick is None or obj.get("kind") != "sphere":
        return {"skipped": "no pick station"}
    r0 = float(ctx.state.setdefault("radius0", float(obj["radius"])))
    m0 = float(ctx.state.setdefault("mass0", float(obj["mass"])))
    lo, hi = ctx.task_mod.radius_band(r0) if ctx.task_mod is not None else (RADIUS_BAND[0] * r0, RADIUS_BAND[1] * r0)
    pts = _points(ctx, "pick", SEARCH_EXTRA + 0.02, 0.08, 0.08, SEARCH_POINTS)
    z0 = pick["surface_z"]
    near = pts[np.abs(pts[:, 2] - z0) < 0.03]
    plane = G.fit_plane(near) if len(near) > 100 else None
    excl = [((place["center"][0], place["center"][1]), max(place["half"]) + 0.03)] if place else []
    c0 = pick["center"]
    h0 = max(pick["half"])
    half = h0 + SEARCH_EXTRA
    inside = pts[(np.abs(pts[:, 0] - c0[0]) < half) & (np.abs(pts[:, 1] - c0[1]) < half)]
    found = G.find_spheres(inside, plane, lo, hi, exclude=excl)
    out = {"found": [[round(v, 4) for v in s.center] + [round(1e3 * s.radius, 1)] for s in found[:4]],
           "plane": plane is not None}
    if not found:
        return out

    def rank(s):
        d = max(abs(s.center[0] - c0[0]), abs(s.center[1] - c0[1]))
        return (0 if d < h0 else 1, math.hypot(s.center[0] - c0[0], s.center[1] - c0[1]))
    s = min(found, key=rank)
    out["item"] = [round(v, 4) for v in s.center]
    d = max(abs(s.center[0] - c0[0]), abs(s.center[1] - c0[1]))
    if d < h0 and abs(s.radius - r0) > ADOPT_RADIUS:
        r_new = round(s.radius * 2000) / 2000.0
        ctx.ask({"op": "set_object", "radius": r_new, "mass": m0 * (r_new / r0) ** 3})
        out["radius_mm"] = round(1e3 * r_new, 1)
    need = d + 0.03
    if need > h0:
        ctx.ask({"op": "set_region_half", "key": "pick", "half": [need, need]})
        out["widen_m"] = round(need, 3)
    ctx.filters["pick_zone"] = {"squares": [_square(pick)], "discs": [{"xy": [s.center[0], s.center[1]],
                                                                       "radius": TARGET_DISC}]}
    ctx.filters["drop_zone"] = {"squares": [_square(place, 0.02)] if place else [], "discs": []}
    ctx.push_filters()
    ctx.ask({"op": "mark_search_region"})
    return out


def wrist_look(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """The routine's own wrist-camera look over the pick region (box: then behind tall items)."""
    if x.family is Family.BOX:
        hint = ctx.filters.get("pick_item")
        near = None if hint is None else hint["item"]["center"][:2]
        items, target = _items(ctx.ask({"op": "wrist_look", "key": "pick", "widen": WRIST_WIDEN, "near": near,
                                        "arm": None, "placed": False}))
        how = "wrist"
        if target is None:
            items, target = _items(ctx.ask({"op": "look_behind", "key": "pick", "widen": WRIST_WIDEN}))
            how = "behind"
        it = items[target] if target is not None else _relaxed(ctx, items)
        _hint(ctx, it)
        ctx.push_filters()
        return {"found": it is not None, "how": how}
    pick = ctx.region("pick")
    if pick is None or x.arm is None:
        return {"skipped": "no pick station or arm"}
    items, _ = _items(ctx.ask({"op": "wrist_look", "key": "pick", "widen": WRIST_WIDEN, "near": list(pick["center"]),
                               "arm": arm_name(x.arm), "placed": False}))
    if items:
        zone = ctx.filters.get("pick_zone") or {"squares": [_square(pick)], "discs": []}
        zone = {"squares": zone["squares"], "discs": [*zone["discs"], {"xy": items[0]["center"][:2],
                                                                      "radius": TARGET_DISC}]}
        ctx.filters["pick_zone"] = zone
        ctx.push_filters()
    return {"found": bool(items)}


def check_place(ctx: Ctx, f: Failure, x: Facts, mem: Memory) -> dict:
    """A second view of the place (a wrist camera): when the item is there, the step is done."""
    if x.family is Family.BOX:
        key = ctx.step().get("check_region") or "place"
        _, target = _items(ctx.ask({"op": "wrist_look", "key": key, "widen": 0.0, "near": None, "arm": None,
                                    "placed": True}))
        if target is not None:   # the routine reports the step done on its next attempt (sent once)
            ctx.filters["done_step"] = int(ctx.step().get("index") or 0)
            ctx.push_filters()
            ctx.filters["done_step"] = None
        return {"in_place": target is not None}
    place = ctx.region("place")
    if place is None or x.arm is None:
        return {"skipped": "no place station or arm"}
    items, _ = _items(ctx.ask({"op": "wrist_look", "key": "place", "widen": 0.0, "near": list(place["center"]),
                               "arm": arm_name(x.arm), "placed": True}))
    c, h = place["center"], max(place["half"])
    mem.place_seen = any(max(abs(i["center"][0] - c[0]), abs(i["center"][1] - c[1])) < h for i in items)
    return {"in_place": mem.place_seen}


# ------------------------------------------------------------------------------------------------ choices
def yaw_window(ctx: Ctx, f: Failure, x: Facts, mem: Memory) -> dict:
    ctx.filters["yaw_windows"] = [{"arm": arm_name(a), "center": y, "half_width": math.radians(50.0)}
                                  for a, y in mem.yaw_windows]
    ctx.push_filters()
    return {"windows_deg": [[a, round(math.degrees(y), 1)] for a, y in mem.yaw_windows]}


def other_arm(ctx: Ctx, f: Failure, x: Facts) -> dict:
    other = "right" if x.arm == "left" else "left"
    ctx.filters["arm_first"] = arm_name(other)
    ctx.push_filters()
    return {"arm_first": other}


def regrasp_deeper(ctx: Ctx, f: Failure, x: Facts, mem: Memory) -> dict:
    d0 = float(ctx.state.setdefault("grip0", float(ctx.step().get("grip_depth") or 0.03)))
    ctx.ask({"op": "set_grip_depth", "depth": d0 + mem.grip_extra})
    return {"grip_depth_m": round(d0 + mem.grip_extra, 4)}


def other_spot(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """Free spots in the place region from the pole camera; the routine tries them first."""
    place = ctx.region("place")
    if place is None:
        return {"skipped": "no place region"}
    if int(ctx.step().get("positions") or 0) > 0:
        return {"skipped": "the place has fixed positions"}
    pts = _points(ctx, "place", 0.0, 0.03, 0.15, SPOT_POINTS)
    near = pts[np.abs(pts[:, 2] - place["surface_z"]) < 0.004]
    plane = G.fit_plane(near) if len(near) > 50 else None
    obj = ctx.desc.get("object") or {}
    if obj.get("kind") == "box":
        foot = 0.5 * math.hypot(obj["size"][0], obj["size"][1]) + SPOT_MARGIN
    elif obj.get("kind") == "sphere":
        foot = float(obj["radius"]) + SPOT_MARGIN
    else:
        foot = 0.02
    failed_here = f.stage in (Stage.PLACE, Stage.TRANSPORT)
    avoid = [((place["center"][0], place["center"][1]), 0.01)] if failed_here else []
    spots = G.free_spots(pts, plane, place["center"], place["half"], foot, avoid=avoid)
    ctx.filters["prefer_spots"] = [list(s) for s in spots]
    if x.family is Family.SPHERE:
        ctx.filters["exclude_spots"] = [{"xy": list(place["center"]), "radius": 0.006}] if failed_here else []
    ctx.push_filters()
    return {"spots": [list(s) for s in spots], "footprint_mm": round(1e3 * foot, 1)}


# ------------------------------------------------------------------------------------------------ clearing
def clear_spot(ctx: Ctx, f: Failure, x: Facts, mem: Memory) -> dict:
    occ = f.occupancy
    if occ is Occupancy.POSITION_TAKEN:
        ctx.filters["skip_positions"] = list(mem.skip_positions)
        ctx.push_filters()
        return {"skip_positions": list(mem.skip_positions)}
    if occ is Occupancy.LEFTOVER:
        it = ctx.ask({"op": "place_leftover"}).get("item")
        to = ctx.step().get("clear_region")
        if it is None or not to:
            return {"leftover": it is not None}
        mv = ctx.ask({"op": "move_aside", "item": it, "key": to})
        return {"leftover": True, "moved": mv.get("ok"), "why": mv.get("reason")}
    if occ is Occupancy.OTHER_PART:
        r = ctx.ask({"op": "place_occupant"})
        if r.get("item") is None or r.get("step") is None:
            return {"occupant": False}
        mv = ctx.ask({"op": "relocate", "item": r["item"], "step": int(r["step"])})
        return {"occupant": True, "to_step": r["step"], "moved": mv.get("ok"), "why": mv.get("reason")}
    return {"skipped": "nothing to clear"}


def clear_way(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """Taller items in front of the item: the routine's own sideways push, else its own move to the aside region."""
    items, target = _items(ctx.ask({"op": "look", "key": "pick", "widen": 0.0}))
    if target is not None:
        tgt = items[target]
    elif ctx.filters.get("pick_item") is not None:
        tgt = ctx.filters["pick_item"]["item"]
    else:
        part = [i for i in items if i.get("partial")]
        tgt = max(part, key=lambda i: i["cells"]) if part else None
    if tgt is None:
        return {"target": False}
    obj = ctx.desc.get("object") or {}
    h_item = min(obj["size"]) if obj.get("kind") == "box" else tgt["height"]
    others = [i for i in items if i is not tgt and i != tgt]
    bl = G.blockers(tgt, others, max(tgt["height"], h_item) + 0.02)
    aside = ctx.step().get("aside_region")
    done = []
    for b in bl[:PUSH_MAX]:
        mv = ctx.ask({"op": "push_aside", "item": b, "away_from_y": tgt["center"][1], "dist": PUSH_DIST})
        how = "push"
        if not mv.get("ok") and aside:
            mv = ctx.ask({"op": "move_aside", "item": b, "key": aside})
            how = "move"
        done.append({"how": how, "ok": mv.get("ok"), "why": mv.get("reason")})
    return {"target": True, "cleared": done}


def run_for(plan: Plan, f: Failure, x: Facts, mem: Memory, ctx: Ctx):
    """The recovery callable for a plan (None: the supervisor action alone)."""
    s = plan.strategy
    if x.family is Family.OTHER:
        return None
    table = {
        Strategy.LOOK_AGAIN: lambda: look_again(ctx, f, x),
        Strategy.WRIST_LOOK: lambda: wrist_look(ctx, f, x),
        Strategy.CHECK_PLACE: lambda: check_place(ctx, f, x, mem),
        Strategy.YAW_WINDOW: lambda: yaw_window(ctx, f, x, mem),
        Strategy.OTHER_ARM: lambda: other_arm(ctx, f, x),
        Strategy.REGRASP_DEEPER: lambda: regrasp_deeper(ctx, f, x, mem),
        Strategy.OTHER_SPOT: lambda: other_spot(ctx, f, x),
        Strategy.CLEAR_SPOT: lambda: clear_spot(ctx, f, x, mem),
        Strategy.CLEAR_WAY: lambda: clear_way(ctx, f, x),
    }
    fn = table.get(s)
    if fn is None:
        return None

    def run(sup, ex):
        out = {"strategy": s.value}
        try:
            out.update(fn() or {})
        except Exception as e:  # noqa: BLE001 - a failed recovery is a plain retry
            out["error"] = repr(e)[:300]
        return out
    return run
