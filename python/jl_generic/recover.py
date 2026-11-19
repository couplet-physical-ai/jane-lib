"""Recovery code: carries a plan out against the live routine through the bridge, after the supervisor's back-off and
before the next attempt. It only plans, looks, adjusts the routine's parameters (the candidate filters) or runs the
routine's own looking and clearing moves; it never commands a joint.

What it did is a report: {"strategy": name, ...what it measured and changed} (lengths in metres, angles in radians), or
{"strategy": name, "skipped": why}, or {"strategy": name, "error": kind, "text": text} when the bridge failed (the
error is counted). The same reports as the Rust build's `RecoveryReport`."""
from __future__ import annotations

import math

import numpy as np

from . import geometry as G
from .failures import Cause, Failure, Occupancy, Stage
from .ladder import Family, Facts, Memory, Plan, Strategy

PICK, PLACE, TOP_CAMERA = "pick", "place", "top"
SEARCH_EXTRA = 0.13         # m round the pick region searched for a moved or dropped item
SEARCH_MARGIN = 0.02        # m: the camera points of a sphere search reach this much further
SEARCH_BAND = 0.08          # m kept below and above the pick surface
SUPPORT_BAND = 0.03         # m: points this close to the pick surface are fitted as its plane
SUPPORT_MIN_POINTS = 100
SUPPORT_MAX_TILT_DEG = 20.0
PLACE_MARGIN = 0.03         # m: the place region is left out of a sphere search with this margin
WRIST_WIDEN = 0.06          # m
TARGET_DISC = 0.03          # m: the located item's disc kept by the pick filter
DROP_MARGIN = 0.02          # m: the drop zone round the place region
RADIUS_BAND = (0.55, 1.4)   # a sphere's measured radius may differ from the routine's by these factors
ADOPT_RADIUS = 0.002        # m: adopt a measured radius this far from the routine's
RADIUS_STEP = 0.0005        # m: an adopted radius is rounded to this step
WIDEN_MARGIN = 0.03         # m: a widened pick region reaches this far past the found item
DEFAULT_GRIP = 0.03         # m: the grip depth when the routine does not say
SPOT_MARGIN = 0.005         # m round an item's footprint
DEFAULT_FOOTPRINT = 0.02    # m: an item of unknown shape
SPOT_BELOW, SPOT_ABOVE = 0.03, 0.15   # m kept below / above the place surface for a free-spot search
SPOT_SURFACE_BAND = 0.004   # m: points this close to the place surface are fitted as its plane
SPOT_MIN_POINTS = 50
FAILED_SPOT_AVOID = 0.01    # m: the place centre is avoided by this much after a failure there
FAILED_SPOT_EXCLUDE = 0.006  # m: sphere routines leave the place centre out by this much after a failure there
SPOTS = 3
PUSH_MAX = 2                # blocking items pushed per recovery
PUSH_DIST = 0.14            # m
BLOCK_MARGIN = 0.02         # m: a blocking item stands this much above the target
SEARCH_POINTS = 20000
SPOT_POINTS = 15000
YAW_HALF = math.radians(50.0)
ERROR_TEXT_MAX = 300

# the reply kind each request is answered with
REPLY = {"describe": "description", "last_attempt": "attempt", "arm_pose": "pose", "points": "points",
         "look": "items", "wrist_look": "items", "look_behind": "items", "verify_place": "verified",
         "place_leftover": "leftover", "place_occupant": "occupant", "set_region_half": "done", "set_object": "done",
         "set_grip_depth": "done", "set_filters": "done", "mark_search_region": "done", "mark_step_done": "done",
         "push_aside": "step", "move_aside": "step", "relocate": "step"}


class AskError(Exception):
    """A request the routine did not answer as asked (`kind`: "bridge" or "unexpected_reply")."""

    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind = kind


def ask(call, req: dict) -> dict:
    """One request and its reply; AskError when the routine raised or answered with another kind."""
    op = req["op"]
    r = call(req)
    if not isinstance(r, dict) or r.get("kind") == "error":
        raise AskError("bridge", f"{op}: {(r or {}).get('reason') if isinstance(r, dict) else r}")
    if r.get("kind") != REPLY[op]:
        raise AskError("unexpected_reply", f"{op}: unexpected reply {r.get('kind')}")
    return r


def arm_name(a: str | None) -> str | None:
    """The wire name of an arm: the routine's own (`left`, `right`), as the Rust build's `Arm` spells it."""
    return None if a is None else a.lower()


class Ctx:
    """The library's state the recovery code reads and changes: the routine's description, the step's filter set and
    memory, the library's own notes on the object, the task module, and the call into the bridge."""

    def __init__(self, call, desc: dict, filters: dict, state: dict, mem: Memory, task_mod, step):
        self.call, self.desc, self.filters, self.state, self.mem, self.task_mod, self.step_index = (
            call, desc, filters, state, mem, task_mod, step)

    def ask(self, req: dict) -> dict:
        return ask(self.call, req)

    def region(self, key: str) -> dict | None:
        return (self.desc.get("regions") or {}).get(key)

    def step(self) -> dict:
        return self.desc.get("step") or {}

    def push_filters(self) -> None:
        self.ask({"op": "set_filters", "filters": dict(self.filters)})


def _square(reg: dict, extra: float = 0.0) -> dict:
    return {"center": list(reg["center"]), "half": [reg["half"][0] + extra, reg["half"][1] + extra]}


def _target(r: dict):
    items, t = list(r.get("items") or []), r.get("target")
    return items[t] if isinstance(t, int) and 0 <= t < len(items) else None


STAND_IN_CAUSES = (Cause.NOT_SEEN, Cause.PARTLY_SEEN)


def stand_in_allowed(f: Failure) -> bool:
    """Whether a look may plant a stand-in for the item (an item matched to the item master's size, not the routine's
    own target): only when the routine said it did not see the item, or saw it only in part. After any other failure
    the routine explained what it saw in its own words (a known cause, or one the taxonomy cannot type, such as an item
    in a pose it does not pick from); a stand-in would answer for the routine's own look and skip its checks on a
    missing target, so the routine looks again itself."""
    return f.cause in STAND_IN_CAUSES


def _relaxed(ctx: Ctx, items: list) -> dict | None:
    """The item closest to the item master's size among those whose top-face centre lies in the routine's own
    (unwidened) pick region grown by G.footprint_reach (an item of the master's size centred there still reaches into
    the region); None without a box master or a pick region."""
    obj = ctx.desc.get("object") or {}
    if obj.get("kind") != "box":
        return None
    pick = ctx.region(PICK)
    if pick is None:
        return None
    faces = obj.get("faces") or (0, 1, 2)
    reach = G.footprint_reach(obj["size"], faces)
    best, k_best = math.inf, -1
    for k, i in enumerate(items):
        if (abs(i["center"][0] - pick["center"][0]) > pick["half"][0] + reach
                or abs(i["center"][1] - pick["center"][1]) > pick["half"][1] + reach):
            continue
        d = G.size_distance(i, obj["size"], faces)
        if d < best:
            best, k_best = d, k
    return items[k_best] if math.isfinite(best) else None


def _target_of(ctx: Ctx, r: dict, f: Failure):
    """The target of a look: the routine's own; else, after a failure that allows one (stand_in_allowed), the item
    closest to the item master's size (_relaxed). -> (target, the routine's own, a stand-in was looked for)."""
    t = _target(r)
    allowed = stand_in_allowed(f)
    if t is None and allowed:
        return _relaxed(ctx, list(r.get("items") or [])), False, True
    return t, t is not None, allowed


def _hint(ctx: Ctx, item: dict | None) -> None:
    ctx.filters["pick_item"] = None if item is None else {"item": item, "step": ctx.step_index or 0}


def _points(ctx: Ctx, key: str, widen: float, below: float, above: float, n: int) -> np.ndarray:
    r = ctx.ask({"op": "points", "camera": TOP_CAMERA, "key": key, "widen": widen, "below": below, "above": above,
                 "max_points": n})
    return G.unpack_points(r.get("points"))


# ------------------------------------------------------------------------------------------------ looking
def look_again(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """The pole camera over the pick region widened by SEARCH_EXTRA: find the item by shape, tell the routine where.
    Box routines: the routine's own target there, or a stand-in when the failure allows one, becomes the pick hint;
    with neither, any earlier hint is cleared and the routine looks again on its own terms (no `how` in the report when
    no stand-in was looked for)."""
    if x.family is Family.BOX:
        r = ctx.ask({"op": "look", "key": PICK, "widen": SEARCH_EXTRA})
        it, routine, allowed = _target_of(ctx, r, f)
        _hint(ctx, it)
        ctx.push_filters()
        out = {"found": it is not None, "items": len(r.get("items") or [])}
        if routine or allowed:
            out["how"] = "routine" if routine else "size"
        return out
    return sphere_search(ctx)


def sphere_search(ctx: Ctx) -> dict:
    pick, place = ctx.region(PICK), ctx.region(PLACE)
    obj = ctx.desc.get("object") or {}
    if pick is None:
        return {"skipped": "no_pick_region"}
    if obj.get("kind") != "sphere":
        return {"skipped": "not_a_sphere"}
    r0 = float(ctx.state.setdefault("radius0", float(obj["radius"])))
    m0 = float(ctx.state.setdefault("mass0", float(obj["mass"])))
    band = ctx.task_mod.radius_band(r0) if ctx.task_mod is not None else None
    lo, hi = band if band is not None else (r0 * RADIUS_BAND[0], r0 * RADIUS_BAND[1])
    pts = _points(ctx, PICK, SEARCH_EXTRA + SEARCH_MARGIN, SEARCH_BAND, SEARCH_BAND, SEARCH_POINTS)
    near = pts[np.abs(pts[:, 2] - pick["surface_z"]) < SUPPORT_BAND]
    plane = G.fit_plane(near, SUPPORT_MAX_TILT_DEG) if len(near) > SUPPORT_MIN_POINTS else None
    excl = [((place["center"][0], place["center"][1]), max(place["half"]) + PLACE_MARGIN)] if place else []
    c0 = pick["center"]
    h0 = max(pick["half"])
    half = h0 + SEARCH_EXTRA
    inside = pts[(np.abs(pts[:, 0] - c0[0]) < half) & (np.abs(pts[:, 1] - c0[1]) < half)]
    found = G.find_spheres(inside, plane, lo, hi, exclude=excl)
    out = {"found": [[G.round4(v) for v in s.center] + [G.round4(s.radius)] for s in found[:4]],
           "plane": plane is not None}
    if not found:
        return out

    def cheb(s):
        return max(abs(s.center[0] - c0[0]), abs(s.center[1] - c0[1]))

    s = min(found, key=lambda s: (0 if cheb(s) < h0 else 1, math.hypot(s.center[0] - c0[0], s.center[1] - c0[1])))
    d = cheb(s)
    if d < h0 and abs(s.radius - r0) > ADOPT_RADIUS:
        r_new = round(s.radius / RADIUS_STEP) * RADIUS_STEP
        ctx.ask({"op": "set_object", "radius": r_new, "mass": m0 * (r_new / r0) ** 3})
        out["radius"] = G.round4(r_new)
    need = d + WIDEN_MARGIN
    if need > h0:
        ctx.ask({"op": "set_region_half", "key": PICK, "half": [need, need]})
        out["widen"] = round(need * 1e3) / 1e3
    ctx.filters["pick_zone"] = {"squares": [_square(pick)], "discs": [{"xy": [s.center[0], s.center[1]],
                                                                       "radius": TARGET_DISC}]}
    ctx.filters["drop_zone"] = {"squares": [_square(place, DROP_MARGIN)] if place else [], "discs": []}
    ctx.push_filters()
    ctx.ask({"op": "mark_search_region"})
    out["item"] = [G.round4(v) for v in s.center]
    return out


def wrist_look(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """The routine's own wrist-camera look over the pick region (box: then behind tall items)."""
    if x.family is Family.BOX:
        hint = ctx.filters.get("pick_item")
        near = None if hint is None else hint["item"]["center"][:2]
        r = ctx.ask({"op": "wrist_look", "key": PICK, "widen": WRIST_WIDEN, "near": near, "arm": None,
                     "placed": False})
        how = "wrist"
        if _target(r) is None:
            r = ctx.ask({"op": "look_behind", "key": PICK, "widen": WRIST_WIDEN})
            how = "behind"
        it, _, _ = _target_of(ctx, r, f)
        _hint(ctx, it)
        ctx.push_filters()
        return {"found": it is not None, "how": how}
    pick = ctx.region(PICK)
    if pick is None or x.arm is None:
        return {"skipped": "no_pick_region_or_arm"}
    items = ctx.ask({"op": "wrist_look", "key": PICK, "widen": WRIST_WIDEN, "near": list(pick["center"]),
                     "arm": arm_name(x.arm), "placed": False}).get("items") or []
    if items:
        zone = ctx.filters.get("pick_zone") or {"squares": [_square(pick)], "discs": []}
        zone = {"squares": zone["squares"], "discs": [*zone["discs"], {"xy": items[0]["center"][:2],
                                                                      "radius": TARGET_DISC}]}
        ctx.filters["pick_zone"] = zone
        ctx.push_filters()
    return {"found": bool(items)}


def check_place(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """A second view of the place (a wrist camera): when the item is there, the step is done."""
    if x.family is Family.BOX:
        key = ctx.step().get("check_region") or PLACE
        r = ctx.ask({"op": "wrist_look", "key": key, "widen": 0.0, "near": None, "arm": None, "placed": True})
        in_place = _target(r) is not None
        if in_place:   # the routine reports the step done on its next attempt
            ctx.ask({"op": "mark_step_done", "step": ctx.step_index or 0})
        return {"in_place": in_place}
    place = ctx.region(PLACE)
    if place is None or x.arm is None:
        return {"skipped": "no_place_region_or_arm"}
    items = ctx.ask({"op": "wrist_look", "key": PLACE, "widen": 0.0, "near": list(place["center"]),
                     "arm": arm_name(x.arm), "placed": True}).get("items") or []
    c, h = place["center"], max(place["half"])
    in_place = any(max(abs(i["center"][0] - c[0]), abs(i["center"][1] - c[1])) < h for i in items)
    if in_place:
        ctx.mem.place_seen = True
    return {"in_place": in_place}


# ------------------------------------------------------------------------------------------------ choices
def yaw_window(ctx: Ctx, f: Failure, x: Facts) -> dict:
    ws = list(ctx.mem.yaw_windows)
    ctx.filters["yaw_windows"] = [{"arm": arm_name(a), "center": y, "half_width": YAW_HALF} for a, y in ws]
    ctx.push_filters()
    return {"windows": [[arm_name(a), G.round4(y)] for a, y in ws]}


def other_arm(ctx: Ctx, f: Failure, x: Facts) -> dict:
    other = "right" if x.arm == "left" else "left"
    ctx.filters["arm_first"] = arm_name(other)
    ctx.push_filters()
    return {"arm_first": arm_name(other)}


def regrasp_deeper(ctx: Ctx, f: Failure, x: Facts) -> dict:
    st = ctx.step()
    d0 = float(ctx.state.setdefault("grip0", float(st["grip_depth"]) if st.get("grip_depth") is not None
                                    else DEFAULT_GRIP))
    depth = d0 + ctx.mem.grip_extra
    ctx.ask({"op": "set_grip_depth", "depth": depth})
    return {"grip_depth": G.round4(depth)}


def other_spot(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """Free spots in the place region from the pole camera; the routine tries them first."""
    place = ctx.region(PLACE)
    if place is None:
        return {"skipped": "no_place_region"}
    if int(ctx.step().get("positions") or 0) > 0:
        return {"skipped": "fixed_positions"}
    pts = _points(ctx, PLACE, 0.0, SPOT_BELOW, SPOT_ABOVE, SPOT_POINTS)
    near = pts[np.abs(pts[:, 2] - place["surface_z"]) < SPOT_SURFACE_BAND]
    plane = G.fit_plane(near, SUPPORT_MAX_TILT_DEG) if len(near) > SPOT_MIN_POINTS else None
    obj = ctx.desc.get("object") or {}
    if obj.get("kind") == "box":
        foot = 0.5 * math.hypot(obj["size"][0], obj["size"][1]) + SPOT_MARGIN
    elif obj.get("kind") == "sphere":
        foot = float(obj["radius"]) + SPOT_MARGIN
    else:
        foot = DEFAULT_FOOTPRINT
    failed_here = f.stage in (Stage.PLACE, Stage.TRANSPORT)
    avoid = [((place["center"][0], place["center"][1]), FAILED_SPOT_AVOID)] if failed_here else []
    spots = [list(s) for s in G.free_spots(pts, plane, place["center"], place["half"], foot, avoid=avoid, n=SPOTS)]
    ctx.filters["prefer_spots"] = spots
    if x.family is Family.SPHERE:
        ctx.filters["exclude_spots"] = ([{"xy": list(place["center"]), "radius": FAILED_SPOT_EXCLUDE}]
                                        if failed_here else [])
    ctx.push_filters()
    return {"spots": spots, "footprint": G.round4(foot)}


# ------------------------------------------------------------------------------------------------ clearing
def clear_spot(ctx: Ctx, f: Failure, x: Facts) -> dict:
    occ = f.occupancy
    if occ is Occupancy.POSITION_TAKEN:
        ctx.filters["skip_positions"] = list(ctx.mem.skip_positions)
        ctx.push_filters()
        return {"skip_positions": list(ctx.mem.skip_positions)}
    if occ is Occupancy.LEFTOVER:
        it = ctx.ask({"op": "place_leftover"}).get("item")
        to = ctx.step().get("clear_region")
        if it is None or not to:
            return {"leftover": it is not None}
        mv = ctx.ask({"op": "move_aside", "item": it, "key": to})
        return {"leftover": True, "moved": bool(mv["ok"]), "why": str(mv["reason"])}
    if occ is Occupancy.OTHER_PART:
        r = ctx.ask({"op": "place_occupant"})
        if r.get("item") is None or r.get("step") is None:
            return {"occupant": False}
        mv = ctx.ask({"op": "relocate", "item": r["item"], "step": int(r["step"])})
        return {"occupant": True, "to_step": int(r["step"]), "moved": bool(mv["ok"]), "why": str(mv["reason"])}
    return {"skipped": "nothing_to_clear"}


def clear_way(ctx: Ctx, f: Failure, x: Facts) -> dict:
    """Taller items in front of the item: the routine's own sideways push, else its own move to the aside region."""
    r = ctx.ask({"op": "look", "key": PICK, "widen": 0.0})
    items = list(r.get("items") or [])
    tgt = _target(r)
    if tgt is None and ctx.filters.get("pick_item") is not None:
        tgt = ctx.filters["pick_item"]["item"]
    if tgt is None:
        part = [i for i in items if i.get("partial")]
        tgt = max(part, key=lambda i: i["cells"]) if part else None
    if tgt is None:
        return {"target": False}
    obj = ctx.desc.get("object") or {}
    h_item = min(obj["size"]) if obj.get("kind") == "box" else tgt["height"]
    others = [i for i in items if i != tgt]
    bl = G.blockers(tgt, others, max(tgt["height"], h_item) + BLOCK_MARGIN, ctx.desc.get("robot_xy"))
    aside = ctx.step().get("aside_region")
    done = []
    for b in bl[:PUSH_MAX]:
        mv = ctx.ask({"op": "push_aside", "item": b, "away_from_y": tgt["center"][1], "dist": PUSH_DIST})
        how = "push"
        if not mv["ok"] and aside:
            mv = ctx.ask({"op": "move_aside", "item": b, "key": aside})
            how = "move"
        done.append({"how": how, "ok": bool(mv["ok"]), "why": str(mv["reason"])})
    return {"target": True, "cleared": done}


TABLE = {
    Strategy.LOOK_AGAIN: look_again, Strategy.WRIST_LOOK: wrist_look, Strategy.CHECK_PLACE: check_place,
    Strategy.YAW_WINDOW: yaw_window, Strategy.OTHER_ARM: other_arm, Strategy.REGRASP_DEEPER: regrasp_deeper,
    Strategy.OTHER_SPOT: other_spot, Strategy.CLEAR_SPOT: clear_spot, Strategy.CLEAR_WAY: clear_way,
}


def run_for(plan: Plan, f: Failure, x: Facts, ctx: Ctx, count):
    """The recovery callable for a plan (None: the supervisor action alone); `count(kind)` counts a bridge error."""
    fn = TABLE.get(plan.strategy)
    if fn is None or x.family is Family.OTHER:
        return None
    s = plan.strategy

    def run(sup, ex):
        out = {"strategy": s.value}
        try:
            out.update(fn(ctx, f, x))
        except AskError as e:
            count(e.kind)
            out = {"strategy": s.value, "error": e.kind, "text": str(e)[:ERROR_TEXT_MAX]}
        return out
    return run
