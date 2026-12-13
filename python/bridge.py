"""The routine bridge: typed requests from the bench library to the live routine, answered with what the routine reports.

A pure adapter, and the one place where the routine's API names appear. It holds no decisions, thresholds or retries:
every number it uses arrives in the request, and every answer is the routine's own (its perception, its item matcher,
its planner, its checks). The candidate filters are data (jl-core `FilterSet`) laid over the routine's own candidate
lists; each wrapped routine method falls back to the routine's own result when a filter would leave nothing or when
applying it fails, so the bridge never raises into the routine.

Wire format (jl-core `RoutineRequest` / `RoutineReply`): a request is {"op": <snake_case name>, ...fields}, a reply
{"kind": <snake_case name>, ...fields}; a routine error comes back as {"kind": "error", "reason": text}. A point
cloud is packed: {"f32le": base64 over little-endian float32 x, y, z}.
`handle(sup, text) -> text` is the compiled library's entry; `call(sup, obj) -> obj` is the same without JSON.

Two routine families are served:
- sphere: a routine with `stations` and `observe_top` (one sphere moved from a pick station to a place station);
- box: a routine with `steps`, `region` and `wrist_look` (box items in taught regions, one or more steps).
A filter set made for one step of a box routine applies only while the routine is at that step.

`ask_look` (the look skill, D61) is answered by the supervisor's `look`, whatever the family: no answer without it.
The wrist requests (jl-core `TouchRequest`: wrist_force, zero_wrist, move_until_contact, press_and_slide,
spiral_search) are the supervisor's own typed wire, `sup.touch.call`; a supervisor without a wrist reading answers each
with {"kind": <op>, "ok": false, "reason": "no wrist reading"}.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import math
import sys

import numpy as np

ARMS = ("left", "right")
MAX_SKIP_POSITIONS = 4   # the filter set's bound on skipped fixed positions (jl-core MAX_SKIP_POSITIONS)


# ------------------------------------------------------------------------------------------------ wire
def handle(sup, text: str) -> str:
    return json.dumps(call(sup, json.loads(text)), default=_plain)


def call(sup, req: dict) -> dict:
    op = str(req.get("op", ""))
    if op in ("wrist_force", "zero_wrist", "move_until_contact", "press_and_slide", "spiral_search"):
        return sup.touch.call(req) if hasattr(sup, "touch") else {"kind": op, "ok": False, "reason": "no wrist reading"}
    fn = _OPS.get(op)
    if fn is None:
        return {"kind": "error", "reason": f"unknown request {op}"}
    try:
        return fn(sup, getattr(sup, "stask", None) if op == "ask_look" else sup.stask, req)
    except Exception as e:  # noqa: BLE001 - the routine raised: the library reads it as "no information"
        return {"kind": "error", "reason": f"{op}: {e!r}"[:400]}


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def family(st) -> str:
    if all(hasattr(st, k) for k in ("steps", "region", "wrist_look", "look")):
        return "box"
    if all(hasattr(st, k) for k in ("stations", "observe_top", "grasp_candidates")):
        return "sphere"
    return "other"


def _unsupported(what: str):
    raise NotImplementedError(f"{what} is not available on this routine")


def _arm(a) -> str | None:
    return None if a is None else str(a).lower()


DONE = {"kind": "done"}


# ------------------------------------------------------------------------------------------------ conversions
def _item_of_box(c) -> dict:
    return {"center": [float(x) for x in c.center], "major": float(c.major), "minor": float(c.minor),
            "height": float(c.height), "yaw": float(c.yaw), "cells": int(c.cells),
            "partial": bool(c.extra.get("partial", False))}


def _item_of_sphere(b) -> dict:
    r = float(getattr(b, "radius", 0.0) or 0.0)
    return {"center": [float(x) for x in b.center], "major": 2 * r, "minor": 2 * r, "height": 2 * r, "yaw": 0.0,
            "cells": int(getattr(b, "inliers", 0) or 0), "partial": False}


def _box_class(st):
    for cls in type(st).__mro__:
        mod = sys.modules.get(cls.__module__)
        if mod is not None and hasattr(mod, "Cuboid"):
            return mod.Cuboid
    return _unsupported("box items")


def _box_of_item(st, it: dict):
    return _box_class(st)(np.asarray(it["center"], float), float(it["major"]), float(it["minor"]), float(it["height"]),
                          float(it["yaw"]), int(it["cells"]), extra={"partial": bool(it.get("partial"))})


def _items_box(cs, it) -> dict:
    cs = list(cs or [])
    if it is not None and not any(c is it for c in cs):
        cs.append(it)
    return {"kind": "items", "items": [_item_of_box(c) for c in cs],
            "target": next((k for k, c in enumerate(cs) if c is it), None)}


def _to_stage_xy(st, xy) -> list:
    m = np.linalg.inv(np.asarray(st.world_T_stage, float))
    p = m @ np.array([float(xy[0]), float(xy[1]), 0.0, 1.0])
    return [float(p[0]), float(p[1])]


def _region(st, key: str) -> dict:
    if family(st) == "sphere":
        s = st.stations[key]
        return {"center": [float(s.center[0]), float(s.center[1])], "half": [float(s.half_size)] * 2,
                "surface_z": float(s.surface_z)}
    r = st.region(key)
    return {"center": [float(r["c"][0]), float(r["c"][1])], "half": [float(r["half"][0]), float(r["half"][1])],
            "surface_z": float(r["z"])}


# ------------------------------------------------------------------------------------------------ queries
def _work_order(sup):
    try:
        from learning.vla.jev.supervisor import TASK_TEXT
    except ImportError:
        return None
    return TASK_TEXT.get(getattr(sup, "task", None)) or None


def _cameras(st) -> list:
    names = getattr(getattr(getattr(st, "bench", None), "cameras", None), "names", None)
    return [str(c) for c in names] if names is not None else []


def _robot_xy(st):
    """Where the robot stands: the midpoint of its arm bases (world x, y), when the routine describes them."""
    arms = getattr(getattr(st, "desc", None), "arms", None)
    try:
        b = [np.asarray(arms[s].base_pose, float)[:2] for s in ARMS]
    except (TypeError, KeyError, AttributeError, IndexError, ValueError):
        return None
    xy = (b[0] + b[1]) / 2.0
    return [float(xy[0]), float(xy[1])] if np.isfinite(xy).all() else None


def _place_of(st) -> dict:
    """The current step's place, the way the routine reads it (the step's own, else the routine's)."""
    return st.cur.get("place") or st.rc.get("place") or {}


def describe(sup, st, a) -> dict:
    fam = family(st)
    out = {"kind": "description", "family": fam, "object": {"kind": "unknown"}, "regions": {}, "step": None,
           "cameras": _cameras(st), "work_order": _work_order(sup), "robot_xy": None}
    if fam == "sphere":
        out["object"] = {"kind": "sphere", "radius": float(st.r), "mass": float(st.mass)}
        out["regions"] = {k: _region(st, k) for k in st.stations}
    elif fam == "box":
        tg = st.cur["target"]
        out["object"] = {"kind": "box", "size": [float(v) for v in st.size], "mass": float(st.mass),
                         "faces": [int(f) for f in tg.get("faces", (0, 1, 2))]}
        out["robot_xy"] = _robot_xy(st)
        place = _place_of(st)
        keys = ["pick", "place", "place_check", "aside", place.get("clear")]
        for k in dict.fromkeys(x for x in keys if x):
            if k in st.cur or k in st.rc:
                out["regions"][k] = _region(st, k)
        k = _step_now(st)
        if k is not None:
            out["step"] = {"index": k, "count": len(st.steps), "positions": len(_spots0(st, k, place)),
                           "clear_region": place.get("clear"),
                           "check_region": "place_check" if "place_check" in st.cur else None,
                           "aside_region": "aside" if ("aside" in st.cur or "aside" in st.rc) else None,
                           "grip_depth": float(st.cur.get("grip_depth", st.rc.get("grip_depth", 0.03)))}
    return out


NOTE_EVENTS = ("plan_task", "plan", "linear", "plan_failed", "linear_failed")


def last_attempt(sup, st, a) -> dict:
    """What the routine's notes say of its last attempt (since its last plan_task note): the arm it moved last and
    whether it planned a pre-grasp."""
    ev = [e for e in (getattr(st, "events", None) or []) if e.get("event") in NOTE_EVENTS]
    k0 = max([i for i, e in enumerate(ev) if e.get("event") == "plan_task"], default=0)
    arm, approached = None, False
    for e in ev[k0:]:
        side = e.get("side")
        if isinstance(side, str) and side in ARMS:
            arm = side
        if e.get("event") in ("plan", "plan_failed") and "pre-grasp" in str(e.get("label") or ""):
            approached = True
    return {"kind": "attempt", "arm": arm, "approached": approached}


def arm_pose(sup, st, a) -> dict:
    side = _arm(a["arm"])
    q = np.asarray(getattr(st.bench.refresh(), side).q, float)
    T = np.asarray(st.models[side].tcp_pose(q).matrix, float)
    return {"kind": "pose", "position": [float(x) for x in T[:3, 3]], "yaw": float(math.atan2(T[1, 0], T[0, 0]))}


def points(sup, st, a) -> dict:
    from lab_autonomy import perception as P

    reg = _region(st, a["key"])
    pts, _ = P.deproject(st.read_fresh(a["camera"]))
    pts = np.asarray(pts, float)
    c, h, z = np.asarray(reg["center"]), np.asarray(reg["half"]) + float(a["widen"]), reg["surface_z"]
    m = (np.abs(pts[:, 0] - c[0]) < h[0]) & (np.abs(pts[:, 1] - c[1]) < h[1]) \
        & (pts[:, 2] > z - float(a["below"])) & (pts[:, 2] < z + float(a["above"]))
    sel = pts[m]
    k = max(1, math.ceil(len(sel) / max(1, int(a["max_points"]))))
    return {"kind": "points", "points": pack_points(sel[::k])}


def pack_points(pts) -> dict:
    """A point cloud in the wire's packed form: base64 over little-endian float32 x, y, z (non-finite points dropped)."""
    a = np.asarray(pts, float).reshape(-1, 3)
    a = a[np.isfinite(a).all(axis=1)]
    return {"f32le": base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode("ascii")}


def look(sup, st, a) -> dict:
    if family(st) == "box":
        return _items_box(*st.look(a["key"], widen=float(a["widen"])))
    sc = st.observe_top()
    balls = [b for b in sc.balls if (b.extra or {}).get("station") == a["key"]]
    return {"kind": "items", "items": [_item_of_sphere(b) for b in balls], "target": None}


def wrist_look(sup, st, a) -> dict:
    near = a.get("near")
    if family(st) == "box":
        saved = getattr(st, "_no_colour", False)
        st._no_colour = bool(a.get("placed")) or saved   # a placed item is known by its shape, as the routine's check
        try:
            cs, it = st.wrist_look(a["key"], float(a["widen"]), None if near is None else np.asarray(near, float))
        finally:
            st._no_colour = saved
        return _items_box(cs, it)
    if family(st) != "sphere" or near is None or a.get("arm") is None:
        return _unsupported("a wrist look without an arm and a point")
    reg = _region(st, a["key"])
    sc = st.look_with_wrist(_arm(a["arm"]), np.array([near[0], near[1], reg["surface_z"]]), label="look again")
    if sc is None:
        return {"kind": "items", "items": [], "target": None}
    return {"kind": "items", "items": [_item_of_sphere(b) for b in sc.balls], "target": None}


def look_behind(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("looking behind items")
    cs, _ = st.look(a["key"])
    return _items_box(*st.look_behind(cs, float(a["widen"])))


def verify_place(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("a separate placement check")
    ok, it = st.verify_place()
    return {"kind": "verified", "ok": bool(ok), "item": None if it is None else _item_of_box(it)}


def place_leftover(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("place leftovers")
    it = st.place_leftover()
    return {"kind": "leftover", "item": None if it is None else _item_of_box(it)}


def place_occupant(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("place occupants")
    it, j = st.place_occupant()
    return {"kind": "occupant", "item": None if it is None else _item_of_box(it), "step": None if j is None else int(j)}


# ------------------------------------------------------------------------------------------------ parameters
def set_region_half(sup, st, a) -> dict:
    key, half = a["key"], [float(x) for x in a["half"]]
    if family(st) == "sphere":
        st.stations[key] = dataclasses.replace(st.stations[key], half_size=max(half))
    elif family(st) == "box":
        where = st.cur if key in st.cur else st.rc
        where[key] = {**where[key], "half": half}
    else:
        _unsupported("regions")
    return DONE


def set_object(sup, st, a) -> dict:
    if family(st) != "sphere":
        return _unsupported("a sphere object model")
    st.r, st.mass = float(a["radius"]), float(a["mass"])
    return DONE


def set_grip_depth(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("a grip depth")
    st.cur["grip_depth"] = float(a["depth"])
    return DONE


def mark_step_done(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("a step seen done")
    if not getattr(st, "_jl_wrapped", False):
        st._jl_wrapped = True
        _wrap_box(st)
    st._jl_done_step = int(a["step"])
    return DONE


def mark_search_region(sup, st, a) -> dict:
    if family(st) != "sphere":
        return _unsupported("the supervisor's search region")
    sup.wide = (st.stations["pick"], st.stations.get("place"))
    return DONE


def _spots0(st, k, place=None) -> list:
    """The fixed place positions step `k` started with (cached per step: a skip rewrites the step's own list)."""
    cache = st.__dict__.setdefault("_jl_spots0", {})
    if k not in cache:
        cache[k] = list((place if place is not None else _place_of(st)).get("spots") or [])
    return cache[k]


def set_filters(sup, st, a) -> dict:
    """Data the routine's own candidate choices are filtered by (the whole set, replacing the previous one)."""
    f = dict(a.get("filters") or {})
    if len(f.get("skip_positions") or ()) > MAX_SKIP_POSITIONS:   # the wire's bound: refused whole, nothing applied
        raise ValueError(f"{len(f['skip_positions'])} skip_positions, at most {MAX_SKIP_POSITIONS}")
    st._jl_filters = f
    if family(st) == "box" and (f.get("step") is None or f.get("step") == _step_now(st)):
        spots0 = _spots0(st, _step_now(st))
        if spots0:   # a step with no fixed positions is never given any
            skip = {int(k) for k in f.get("skip_positions") or ()}
            keep = [p for k, p in enumerate(spots0) if k not in skip]
            st.cur["place"] = {**_place_of(st), "spots": keep or list(spots0)}
    if not getattr(st, "_jl_wrapped", False):
        st._jl_wrapped = True
        {"box": _wrap_box, "sphere": _wrap_sphere}.get(family(st), lambda s: None)(st)
    return DONE


def _yaw_ok(yaw: float, side, windows) -> bool:
    for w in windows:
        if side is not None and _arm(w["arm"]) == side:
            if abs((float(yaw) - float(w["center"]) + math.pi) % (2 * math.pi) - math.pi) <= float(w["half_width"]):
                return False
    return True


def _in_zone(xy, zone) -> bool:
    for sq in zone.get("squares") or []:
        if abs(xy[0] - sq["center"][0]) < sq["half"][0] and abs(xy[1] - sq["center"][1]) < sq["half"][1]:
            return True
    return any(math.hypot(xy[0] - d["xy"][0], xy[1] - d["xy"][1]) < d["radius"] for d in zone.get("discs") or [])


def _step_now(st):
    """The routine's current step (box routines: the position of the current step in its order), else None."""
    if family(st) != "box":
        return None
    k = next((k for k, s in enumerate(st.steps) if s is st.cur), None)
    if k is None and st.cur in st.steps:
        k = st.steps.index(st.cur)
    return k


def _flt(st) -> dict:
    """The filter set, while the routine is at the step it was made for (a set with no step: always)."""
    f = getattr(st, "_jl_filters", None) or {}
    return f if f.get("step") is None or f.get("step") == _step_now(st) else {}


def _with_only(st, name: str, arm: str, refused, run):
    """`run()` while the routine's per-arm method `name` answers `refused` for every arm but `arm` (the method is
    restored after); None when the routine raised."""
    had = name in st.__dict__
    orig = getattr(st, name, None)
    if orig is None:
        return None

    def only(side, *a, **k):
        return orig(side, *a, **k) if side == arm else refused
    setattr(st, name, only)
    try:
        return run()
    except Exception:  # noqa: BLE001 - the routine's own choice follows
        return None
    finally:
        if had:
            setattr(st, name, orig)
        else:
            delattr(st, name)


def _wrap_sphere(st) -> None:
    o_gc, o_pick, o_ca, o_ot = st.grasp_candidates, st.pick, st.choose_arm, st.observe_top
    st._jl_side = None

    def pick(side, ball):
        st._jl_side = side
        try:
            return o_pick(side, ball)
        finally:
            st._jl_side = None

    def grasp_candidates(ball_c, yaws=None):
        c = o_gc(ball_c, yaws)
        try:
            keep = [(p, y) for p, y in c if _yaw_ok(y, st._jl_side, _flt(st).get("yaw_windows") or [])]
        except Exception:  # noqa: BLE001 - the routine's own candidates
            return c
        return keep or c

    def choose_arm(ball, spot, floor_z, hmap):
        first = _arm(_flt(st).get("arm_first"))
        if first in ARMS:   # the routine's own arm choice with only that arm, then as it is
            side = _with_only(st, "ik_any", first, (None, None), lambda: o_ca(ball, spot, floor_z, hmap))
            if side == first:
                return side
        return o_ca(ball, spot, floor_z, hmap)

    def observe_top(*a, **k):
        sc = o_ot(*a, **k)
        if sc is None:
            return sc
        try:
            f = _flt(st)
            balls, spots = sc.balls, getattr(sc, "spots", None)
            if f.get("pick_zone"):
                drop = f.get("drop_zone") or {}
                balls = [b for b in balls if (b.extra or {}).get("station") != "pick"
                         or (_in_zone(b.center[:2], f["pick_zone"]) and not _in_zone(b.center[:2], drop))]
            if spots:
                ex = f.get("exclude_spots") or []
                keep = [s for s in spots if not any(math.hypot(s["xy"][0] - d["xy"][0], s["xy"][1] - d["xy"][1])
                                                    < d["radius"] for d in ex)] or spots
                pref = f.get("prefer_spots") or []
                if pref:   # the preferred spots first, in their order
                    keep = sorted(keep, key=lambda s: min(math.hypot(s["xy"][0] - p[0], s["xy"][1] - p[1])
                                                          for p in pref))
                spots = keep
        except Exception:  # noqa: BLE001 - the routine's own scene
            return sc
        sc.balls = balls
        if spots is not None:
            sc.spots = spots
        return sc

    st.grasp_candidates, st.pick, st.choose_arm, st.observe_top = grasp_candidates, pick, choose_arm, observe_top


def _wrap_box(st) -> None:
    o_pg, o_gp, o_ca, o_rp, o_look, o_step = (st.plan_grasp, st.grasp_poses, st.choose_arm, st.release_poses, st.look,
                                              st.run_step)
    st._jl_side = None

    def plan_grasp(side, it, flip=False):
        st._jl_side = side
        try:
            return o_pg(side, it, flip)
        finally:
            st._jl_side = None

    def grasp_poses(it, flip=False):
        c = o_gp(it, flip)
        try:
            keep = [(p, y) for p, y in c if _yaw_ok(y, st._jl_side, _flt(st).get("yaw_windows") or [])]
        except Exception:  # noqa: BLE001 - the routine's own candidates
            return c
        return keep or c

    def choose_arm(it, flip=False, key="place"):
        first = _arm(_flt(st).get("arm_first"))
        if first in ARMS:   # the routine's own arm choice (its grasp and release planning) with only that arm first
            side, gp = _with_only(st, "plan_grasp", first, None, lambda: o_ca(it, flip, key)) or (None, None)
            if side == first:
                return side, gp
        return o_ca(it, flip, key)

    def release_poses(it, key="place"):
        pref = (_flt(st).get("prefer_spots") or []) if key == "place" else []
        out, saved = [], st.spot
        try:
            for xy in pref:   # the routine's own release poses at the preferred spots first
                st.spot = _to_stage_xy(st, xy)
                out += o_rp(it, key)
        except Exception:  # noqa: BLE001
            out = []
        finally:
            st.spot = saved
        return out + o_rp(it, key)

    def look(key, *, widen=0.0):
        cs, it = o_look(key, widen=widen)
        hint = _flt(st).get("pick_item")
        if it is None and key == "pick" and hint and int(hint.get("step", -1)) == _step_now(st):
            try:
                hit = _box_of_item(st, hint["item"])
            except Exception:  # noqa: BLE001 - the routine's own look
                return cs, it
            return [*cs, hit], hit
        return cs, it

    def run_step(action):
        done = getattr(st, "_jl_done_step", None)
        if done is not None and done == _step_now(st):   # the library's second view saw this step done
            st._jl_done_step = None
            try:
                st.note("step_done_seen", step=done, how="a second view of the place")
            except Exception:  # noqa: BLE001
                pass
            return {"success": True, "reason": "", "attempts": 0}
        return o_step(action)

    st.plan_grasp, st.grasp_poses, st.choose_arm, st.release_poses, st.look, st.run_step = (
        plan_grasp, grasp_poses, choose_arm, release_poses, look, run_step)


# ------------------------------------------------------------------------------------------------ the look skill
def ask_look(sup, st, a) -> dict:
    """The look skill's answer to a typed question (vlm/key.py QUESTIONS), from the supervisor's `look` when the cell
    has the skill; otherwise no answer. `fresh`: asked now, else the cached answer. A label comes back as {"text": ...}.
    Choice and probability are the skill's own; jl-core checks the choice belongs to the question."""
    q = str(a["question"])
    out = {"kind": "look_answer", "question": q, "answer": None, "p": None, "age_s": 0.0}
    fn = getattr(sup, "look", None)
    if fn is None:
        return out
    r = fn(q, fresh=bool(a.get("fresh")))
    if not isinstance(r, dict) or not isinstance(r.get("choice"), str) or not r["choice"]:
        return out
    p = r.get("p")
    out["answer"] = {"text": r["choice"]} if q == "label" else r["choice"]
    out["p"] = None if p is None else float(p)
    out["age_s"] = float(r.get("age_s") or 0.0)
    return out


# ------------------------------------------------------------------------------------------------ clearing moves
def _step(r) -> dict:
    return {"kind": "step", "ok": bool(r.ok), "reason": str(r.reason or "")}


def push_aside(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("pushing items aside")
    return _step(st.push_aside(_box_of_item(st, a["item"]), float(a["away_from_y"]), float(a["dist"])))


def move_aside(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("moving items aside")
    return _step(st.move_aside(_box_of_item(st, a["item"]), key=a["key"]))


def relocate(sup, st, a) -> dict:
    if family(st) != "box":
        return _unsupported("relocating items")
    return _step(st.relocate(_box_of_item(st, a["item"]), int(a["step"])))


_OPS = {
    "describe": describe, "last_attempt": last_attempt, "arm_pose": arm_pose, "points": points, "look": look,
    "wrist_look": wrist_look, "look_behind": look_behind, "verify_place": verify_place,
    "place_leftover": place_leftover, "place_occupant": place_occupant, "set_region_half": set_region_half,
    "set_object": set_object, "set_grip_depth": set_grip_depth, "set_filters": set_filters,
    "mark_search_region": mark_search_region, "mark_step_done": mark_step_done, "push_aside": push_aside, "move_aside": move_aside,
    "relocate": relocate, "ask_look": ask_look,
}
