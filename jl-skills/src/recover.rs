//! Recovery code: carries a plan out against the live routine through its bridge.
//!
//! It runs after the supervisor's back-off and before the next attempt. It only plans, looks, adjusts the routine's
//! parameters (the candidate filters) or runs the routine's own looking and clearing moves; it never commands a joint.

use std::sync::{Arc, Mutex, MutexGuard};

use jl_core::FailureStage as Stage;
use jl_core::{
    Arm, BoxItem, Description, Disc, FilterSet, ItemHint, ObjectModel, Region, Report, Routine, RoutineFamily as Family,
    RoutineReply, RoutineRequest, Square, YawWindow, Zone,
};
use serde_json::{Map, Value, json};

use crate::failures::{Failure, Occupancy};
use crate::geometry::{self as g, AvoidDisc, ExcludeSquare};
use crate::ladder::{Facts, Memory, Plan, Strategy};
use crate::tasks::TaskModule;

/// Searched round the pick region for a moved or dropped item (m).
pub const SEARCH_EXTRA: f64 = 0.13;
/// Widening of a wrist look (m).
pub const WRIST_WIDEN: f64 = 0.06;
/// The located item's disc kept by the pick filter (m).
pub const TARGET_DISC: f64 = 0.03;
/// A sphere's measured radius may differ from the routine's by these factors.
pub const RADIUS_BAND: (f64, f64) = (0.55, 1.4);
/// A measured radius this far from the routine's is adopted (m).
pub const ADOPT_RADIUS: f64 = 0.002;
/// Margin round an item's footprint (m).
pub const SPOT_MARGIN: f64 = 0.005;
/// Blocking items pushed per recovery.
pub const PUSH_MAX: usize = 2;
/// Push distance (m).
pub const PUSH_DIST: f64 = 0.14;
/// Points asked for a sphere search.
pub const SEARCH_POINTS: u32 = 20_000;
/// Points asked for a free-spot search.
pub const SPOT_POINTS: u32 = 15_000;
/// A yaw window's half width (rad, 50 degrees).
pub const YAW_HALF: f64 = 50.0 * std::f64::consts::PI / 180.0;

/// The library's object notes: the routine's own model before any change.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObjectState {
    /// The routine's sphere radius before any change (m).
    pub radius0: Option<f64>,
    /// Its mass before any change (kg).
    pub mass0: Option<f64>,
    /// The step's grip depth before any change (m).
    pub grip0: Option<f64>,
}

/// What the hooks and the recovery code share for one run.
#[derive(Debug, Default)]
pub struct Shared {
    /// The routine's description at the last decision point.
    pub desc: Option<Description>,
    /// The candidate filters (sent whole on every change).
    pub filters: FilterSet,
    /// Object notes.
    pub state: ObjectState,
    /// The planner's memory.
    pub mem: Memory,
}

/// The shared state, locked (a poisoned lock is taken over: the state stays usable).
pub fn lock(s: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    match s.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

type Res = Result<Map<String, Value>, String>;

fn ask<R: Routine>(r: &mut R, req: &RoutineRequest) -> Result<RoutineReply, String> {
    r.bridge(req).map_err(|e| e.0)
}

fn push_filters<R: Routine>(r: &mut R, s: &Shared) -> Result<(), String> {
    ask(r, &RoutineRequest::SetFilters { filters: s.filters.clone() }).map(|_| ())
}

fn items_of(reply: RoutineReply) -> (Vec<BoxItem>, Option<usize>) {
    match reply {
        RoutineReply::Items { items, target } => {
            let t = target.and_then(|t| usize::try_from(t).ok()).filter(|&t| t < items.len());
            (items, t)
        }
        RoutineReply::Description(_)
        | RoutineReply::Notes { .. }
        | RoutineReply::Pose { .. }
        | RoutineReply::Points { .. }
        | RoutineReply::Verified { .. }
        | RoutineReply::Leftover { .. }
        | RoutineReply::Occupant { .. }
        | RoutineReply::Step { .. }
        | RoutineReply::Done => (Vec::new(), None),
    }
}

fn step_of(reply: &RoutineReply) -> (bool, String) {
    match reply {
        RoutineReply::Step { ok, reason } => (*ok, reason.clone()),
        RoutineReply::Description(_)
        | RoutineReply::Notes { .. }
        | RoutineReply::Pose { .. }
        | RoutineReply::Points { .. }
        | RoutineReply::Items { .. }
        | RoutineReply::Verified { .. }
        | RoutineReply::Leftover { .. }
        | RoutineReply::Occupant { .. }
        | RoutineReply::Done => (false, "unexpected reply".to_owned()),
    }
}

fn region<'a>(s: &'a Shared, key: &str) -> Option<&'a Region> {
    s.desc.as_ref().and_then(|d| d.regions.get(key))
}

fn step_index(s: &Shared) -> u32 {
    s.desc.as_ref().and_then(|d| d.step.as_ref()).map_or(0, |st| st.index)
}

fn object(s: &Shared) -> Option<&ObjectModel> {
    s.desc.as_ref().map(|d| &d.object)
}

fn square(r: &Region, extra: f64) -> Square {
    Square { center: r.center, half: [r.half[0] + extra, r.half[1] + extra] }
}

const fn max_half(r: &Region) -> f64 {
    r.half[0].max(r.half[1])
}

fn relaxed(s: &Shared, items: &[BoxItem]) -> Option<BoxItem> {
    let Some(ObjectModel::Box { size, faces, .. }) = object(s) else { return None };
    let mut best = (f64::INFINITY, None);
    for it in items {
        let d = g::size_distance(it, *size, faces);
        if d < best.0 {
            best = (d, Some(*it));
        }
    }
    best.1.filter(|_| best.0.is_finite())
}

fn set_hint(s: &mut Shared, item: Option<BoxItem>) {
    let step = step_index(s);
    s.filters.pick_item = item.map(|item| ItemHint { item, step });
}

fn points<R: Routine>(r: &mut R, key: &str, widen: f64, below: f64, above: f64, n: u32) -> Result<Vec<[f64; 3]>, String> {
    let req = RoutineRequest::Points {
        camera: "top".to_owned(),
        key: key.to_owned(),
        widen,
        below,
        above,
        max_points: n,
    };
    match ask(r, &req)? {
        RoutineReply::Points { points } => Ok(points.0),
        RoutineReply::Description(_)
        | RoutineReply::Notes { .. }
        | RoutineReply::Pose { .. }
        | RoutineReply::Items { .. }
        | RoutineReply::Verified { .. }
        | RoutineReply::Leftover { .. }
        | RoutineReply::Occupant { .. }
        | RoutineReply::Step { .. }
        | RoutineReply::Done => Err("unexpected reply to points".to_owned()),
    }
}

const fn arm_str(a: Arm) -> &'static str {
    a.as_str()
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => Map::new(),
    }
}

// ------------------------------------------------------------------------------------------------ looking

fn look_again<R: Routine>(r: &mut R, s: &mut Shared, x: &Facts, task: Option<&dyn TaskModule>) -> Res {
    match x.family {
        Family::Box => {
            let (items, target) = items_of(ask(r, &RoutineRequest::Look { key: "pick".to_owned(), widen: SEARCH_EXTRA })?);
            let it = target.and_then(|t| items.get(t).copied()).or_else(|| relaxed(s, &items));
            set_hint(s, it);
            push_filters(r, s)?;
            Ok(obj(json!({"found": it.is_some(), "items": items.len(),
                          "how": if target.is_some() { "routine" } else { "size" }})))
        }
        Family::Sphere | Family::Other => sphere_search(r, s, task),
    }
}

fn sphere_search<R: Routine>(r: &mut R, s: &mut Shared, task: Option<&dyn TaskModule>) -> Res {
    let (Some(pick), place) = (region(s, "pick").copied(), region(s, "place").copied()) else {
        return Ok(obj(json!({"skipped": "no pick station"})));
    };
    let Some(&ObjectModel::Sphere { radius, mass }) = object(s) else {
        return Ok(obj(json!({"skipped": "no pick station"})));
    };
    let r0 = *s.state.radius0.get_or_insert(radius);
    let m0 = *s.state.mass0.get_or_insert(mass);
    let (lo, hi) = task.and_then(|t| t.radius_band(r0)).unwrap_or((RADIUS_BAND.0 * r0, RADIUS_BAND.1 * r0));
    let pts = points(r, "pick", SEARCH_EXTRA + 0.02, 0.08, 0.08, SEARCH_POINTS)?;
    let near: Vec<[f64; 3]> = pts.iter().filter(|p| (p[2] - pick.surface_z).abs() < 0.03).copied().collect();
    let support = if near.len() > 100 { g::fit_plane(&near, 20.0) } else { None };
    let excl: Vec<ExcludeSquare> = place.iter().map(|p| (p.center, max_half(p) + 0.03)).collect();
    let c0 = pick.center;
    let h0 = max_half(&pick);
    let half = h0 + SEARCH_EXTRA;
    let inside: Vec<[f64; 3]> =
        pts.iter().filter(|p| (p[0] - c0[0]).abs() < half && (p[1] - c0[1]).abs() < half).copied().collect();
    let found = g::find_spheres(&inside, support.as_ref(), lo, hi, &excl);
    let mut out = obj(json!({
        "found": found.iter().take(4).map(|f| vec![g::round4(f.center[0]), g::round4(f.center[1]), g::round4(f.center[2]),
                                                   (f.radius * 1e4).round_ties_even() / 10.0]).collect::<Vec<_>>(),
        "plane": support.is_some(),
    }));
    let cheb = |sp: &g::Sphere| (sp.center[0] - c0[0]).abs().max((sp.center[1] - c0[1]).abs());
    let rank = |sp: &g::Sphere| (u8::from(cheb(sp) >= h0), (sp.center[0] - c0[0]).hypot(sp.center[1] - c0[1]));
    let Some(best) = found.iter().min_by(|a, b| {
        let (ka, kb) = (rank(a), rank(b));
        ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
    }) else {
        return Ok(out);
    };
    out.insert("item".to_owned(), json!(best.center.map(g::round4)));
    let d = cheb(best);
    if d < h0 && (best.radius - r0).abs() > ADOPT_RADIUS {
        let r_new = (best.radius * 2000.0).round_ties_even() / 2000.0;
        let m_new = m0 * (r_new / r0).powi(3);
        ask(r, &RoutineRequest::SetObject { radius: r_new, mass: m_new })?;
        out.insert("radius_mm".to_owned(), json!((r_new * 1e4).round_ties_even() / 10.0));
    }
    let need = d + 0.03;
    if need > h0 {
        ask(r, &RoutineRequest::SetRegionHalf { key: "pick".to_owned(), half: [need, need] })?;
        out.insert("widen_m".to_owned(), json!((need * 1e3).round_ties_even() / 1e3));
    }
    s.filters.pick_zone = Some(Zone {
        squares: vec![square(&pick, 0.0)],
        discs: vec![Disc { xy: [best.center[0], best.center[1]], radius: TARGET_DISC }],
    });
    s.filters.drop_zone = Some(Zone { squares: place.iter().map(|p| square(p, 0.02)).collect(), discs: Vec::new() });
    push_filters(r, s)?;
    ask(r, &RoutineRequest::MarkSearchRegion)?;
    Ok(out)
}

fn wrist_look<R: Routine>(r: &mut R, s: &mut Shared, x: &Facts) -> Res {
    match x.family {
        Family::Box => {
            let near = s.filters.pick_item.map(|h| [h.item.center[0], h.item.center[1]]);
            let req = RoutineRequest::WristLook {
                key: "pick".to_owned(),
                widen: WRIST_WIDEN,
                near,
                arm: None,
                placed: false,
            };
            let (first, first_target) = items_of(ask(r, &req)?);
            let (items, target, how) = if first_target.is_none() {
                let (behind, behind_target) =
                    items_of(ask(r, &RoutineRequest::LookBehind { key: "pick".to_owned(), widen: WRIST_WIDEN })?);
                (behind, behind_target, "behind")
            } else {
                (first, first_target, "wrist")
            };
            let it = target.and_then(|t| items.get(t).copied()).or_else(|| relaxed(s, &items));
            set_hint(s, it);
            push_filters(r, s)?;
            Ok(obj(json!({"found": it.is_some(), "how": how})))
        }
        Family::Sphere | Family::Other => {
            let (Some(pick), Some(arm)) = (region(s, "pick").copied(), x.arm) else {
                return Ok(obj(json!({"skipped": "no pick station or arm"})));
            };
            let req = RoutineRequest::WristLook {
                key: "pick".to_owned(),
                widen: WRIST_WIDEN,
                near: Some(pick.center),
                arm: Some(arm),
                placed: false,
            };
            let (items, _) = items_of(ask(r, &req)?);
            if let Some(first) = items.first() {
                let mut zone = s.filters.pick_zone.clone().unwrap_or_else(|| Zone {
                    squares: vec![square(&pick, 0.0)],
                    discs: Vec::new(),
                });
                zone.discs.push(Disc { xy: [first.center[0], first.center[1]], radius: TARGET_DISC });
                s.filters.pick_zone = Some(zone);
                push_filters(r, s)?;
            }
            Ok(obj(json!({"found": !items.is_empty()})))
        }
    }
}

fn check_place<R: Routine>(r: &mut R, s: &mut Shared, x: &Facts) -> Res {
    match x.family {
        Family::Box => {
            let key = s
                .desc
                .as_ref()
                .and_then(|d| d.step.as_ref())
                .and_then(|st| st.check_region.clone())
                .unwrap_or_else(|| "place".to_owned());
            let req = RoutineRequest::WristLook { key, widen: 0.0, near: None, arm: None, placed: true };
            let (_, target) = items_of(ask(r, &req)?);
            if target.is_some() {
                // the routine reports the step done on its next attempt (sent once)
                s.filters.done_step = Some(step_index(s));
                push_filters(r, s)?;
                s.filters.done_step = None;
            }
            Ok(obj(json!({"in_place": target.is_some()})))
        }
        Family::Sphere | Family::Other => {
            let (Some(place), Some(arm)) = (region(s, "place").copied(), x.arm) else {
                return Ok(obj(json!({"skipped": "no place station or arm"})));
            };
            let req = RoutineRequest::WristLook {
                key: "place".to_owned(),
                widen: 0.0,
                near: Some(place.center),
                arm: Some(arm),
                placed: true,
            };
            let (items, _) = items_of(ask(r, &req)?);
            let h = max_half(&place);
            s.mem.place_seen = items.iter().any(|i| {
                (i.center[0] - place.center[0]).abs().max((i.center[1] - place.center[1]).abs()) < h
            });
            Ok(obj(json!({"in_place": s.mem.place_seen})))
        }
    }
}

// ------------------------------------------------------------------------------------------------ choices

fn yaw_window<R: Routine>(r: &mut R, s: &mut Shared) -> Res {
    s.filters.yaw_windows =
        s.mem.yaw_windows.iter().map(|&(arm, center)| YawWindow { arm, center, half_width: YAW_HALF }).collect();
    push_filters(r, s)?;
    let w: Vec<Value> = s
        .mem
        .yaw_windows
        .iter()
        .map(|&(a, y)| json!([arm_str(a), (y.to_degrees() * 10.0).round_ties_even() / 10.0]))
        .collect();
    Ok(obj(json!({"windows_deg": w})))
}

fn other_arm<R: Routine>(r: &mut R, s: &mut Shared, x: &Facts) -> Res {
    let other = x.arm.map_or(Arm::Left, Arm::other);
    s.filters.arm_first = Some(other);
    push_filters(r, s)?;
    Ok(obj(json!({"arm_first": arm_str(other)})))
}

fn regrasp_deeper<R: Routine>(r: &mut R, s: &mut Shared) -> Res {
    let step_depth = s.desc.as_ref().and_then(|d| d.step.as_ref()).map_or(0.03, |st| st.grip_depth);
    let d0 = *s.state.grip0.get_or_insert(step_depth);
    let depth = d0 + s.mem.grip_extra;
    ask(r, &RoutineRequest::SetGripDepth { depth })?;
    Ok(obj(json!({"grip_depth_m": g::round4(depth)})))
}

fn other_spot<R: Routine>(r: &mut R, s: &mut Shared, f: &Failure, x: &Facts) -> Res {
    let Some(place) = region(s, "place").copied() else {
        return Ok(obj(json!({"skipped": "no place region"})));
    };
    if s.desc.as_ref().and_then(|d| d.step.as_ref()).is_some_and(|st| st.positions > 0) {
        return Ok(obj(json!({"skipped": "the place has fixed positions"})));
    }
    let pts = points(r, "place", 0.0, 0.03, 0.15, SPOT_POINTS)?;
    let near: Vec<[f64; 3]> = pts.iter().filter(|p| (p[2] - place.surface_z).abs() < 0.004).copied().collect();
    let support = if near.len() > 50 { g::fit_plane(&near, 20.0) } else { None };
    let foot = match object(s) {
        Some(&ObjectModel::Box { size, .. }) => 0.5f64.mul_add(size[0].hypot(size[1]), SPOT_MARGIN),
        Some(&ObjectModel::Sphere { radius, .. }) => radius + SPOT_MARGIN,
        Some(ObjectModel::Unknown) | None => 0.02,
    };
    let failed_here = matches!(f.stage, Stage::Place | Stage::Transport);
    let avoid: Vec<AvoidDisc> = if failed_here { vec![(place.center, 0.01)] } else { Vec::new() };
    let spots = g::free_spots(&pts, support.as_ref(), place.center, place.half, foot, &avoid, 3);
    s.filters.prefer_spots.clone_from(&spots);
    if matches!(x.family, Family::Sphere) {
        s.filters.exclude_spots =
            if failed_here { vec![Disc { xy: place.center, radius: 0.006 }] } else { Vec::new() };
    }
    push_filters(r, s)?;
    Ok(obj(json!({"spots": spots, "footprint_mm": (foot * 1e4).round_ties_even() / 10.0})))
}

// ------------------------------------------------------------------------------------------------ clearing

fn clear_spot<R: Routine>(r: &mut R, s: &mut Shared, f: &Failure) -> Res {
    match f.occupancy {
        Some(Occupancy::PositionTaken) => {
            s.filters.skip_positions.clone_from(&s.mem.skip_positions);
            push_filters(r, s)?;
            Ok(obj(json!({"skip_positions": s.mem.skip_positions})))
        }
        Some(Occupancy::Leftover) => {
            let item = match ask(r, &RoutineRequest::PlaceLeftover)? {
                RoutineReply::Leftover { item } => item,
                RoutineReply::Description(_)
                | RoutineReply::Notes { .. }
                | RoutineReply::Pose { .. }
                | RoutineReply::Points { .. }
                | RoutineReply::Items { .. }
                | RoutineReply::Verified { .. }
                | RoutineReply::Occupant { .. }
                | RoutineReply::Step { .. }
                | RoutineReply::Done => None,
            };
            let to = s.desc.as_ref().and_then(|d| d.step.as_ref()).and_then(|st| st.clear_region.clone());
            let (Some(item), Some(key)) = (item, to) else {
                return Ok(obj(json!({"leftover": item.is_some()})));
            };
            let (ok, why) = step_of(&ask(r, &RoutineRequest::MoveAside { item, key })?);
            Ok(obj(json!({"leftover": true, "moved": ok, "why": why})))
        }
        Some(Occupancy::OtherPart) => {
            let (item, step) = match ask(r, &RoutineRequest::PlaceOccupant)? {
                RoutineReply::Occupant { item, step } => (item, step),
                RoutineReply::Description(_)
                | RoutineReply::Notes { .. }
                | RoutineReply::Pose { .. }
                | RoutineReply::Points { .. }
                | RoutineReply::Items { .. }
                | RoutineReply::Verified { .. }
                | RoutineReply::Leftover { .. }
                | RoutineReply::Step { .. }
                | RoutineReply::Done => (None, None),
            };
            let (Some(item), Some(step)) = (item, step) else {
                return Ok(obj(json!({"occupant": false})));
            };
            let (ok, why) = step_of(&ask(r, &RoutineRequest::Relocate { item, step })?);
            Ok(obj(json!({"occupant": true, "to_step": step, "moved": ok, "why": why})))
        }
        Some(Occupancy::NoPosition | Occupancy::NoSpot) | None => Ok(obj(json!({"skipped": "nothing to clear"}))),
    }
}

fn clear_way<R: Routine>(r: &mut R, s: &Shared) -> Res {
    let (items, target) = items_of(ask(r, &RoutineRequest::Look { key: "pick".to_owned(), widen: 0.0 })?);
    let tgt = target
        .and_then(|t| items.get(t).copied())
        .or_else(|| s.filters.pick_item.map(|h| h.item))
        .or_else(|| items.iter().filter(|i| i.partial).max_by_key(|i| i.cells).copied());
    let Some(tgt) = tgt else {
        return Ok(obj(json!({"target": false})));
    };
    let h_item = match object(s) {
        Some(ObjectModel::Box { size, .. }) => size.iter().copied().fold(f64::INFINITY, f64::min),
        Some(ObjectModel::Sphere { .. } | ObjectModel::Unknown) | None => tgt.height,
    };
    let others: Vec<BoxItem> = items.iter().filter(|&&i| i != tgt).copied().collect();
    let bl: Vec<BoxItem> = g::blockers(&tgt, &others, tgt.height.max(h_item) + 0.02).into_iter().copied().collect();
    let aside = s.desc.as_ref().and_then(|d| d.step.as_ref()).and_then(|st| st.aside_region.clone());
    let mut done = Vec::new();
    for b in bl.iter().take(PUSH_MAX) {
        let req = RoutineRequest::PushAside { item: *b, away_from_y: tgt.center[1], dist: PUSH_DIST };
        let (pushed, push_why) = step_of(&ask(r, &req)?);
        let (ok, why, how) = match (pushed, aside.clone()) {
            (false, Some(key)) => {
                let (moved, move_why) = step_of(&ask(r, &RoutineRequest::MoveAside { item: *b, key })?);
                (moved, move_why, "move")
            }
            (true, _) | (false, None) => (pushed, push_why, "push"),
        };
        done.push(json!({"how": how, "ok": ok, "why": why}));
    }
    Ok(obj(json!({"target": true, "cleared": done})))
}

fn run_strategy<R: Routine>(
    r: &mut R,
    s: &mut Shared,
    strategy: Strategy,
    f: &Failure,
    x: &Facts,
    task: Option<&dyn TaskModule>,
) -> Option<Res> {
    Some(match strategy {
        Strategy::LookAgain => look_again(r, s, x, task),
        Strategy::WristLook => wrist_look(r, s, x),
        Strategy::CheckPlace => check_place(r, s, x),
        Strategy::YawWindow => yaw_window(r, s),
        Strategy::OtherArm => other_arm(r, s, x),
        Strategy::RegraspDeeper => regrasp_deeper(r, s),
        Strategy::OtherSpot => other_spot(r, s, f, x),
        Strategy::ClearSpot => clear_spot(r, s, f),
        Strategy::ClearWay => clear_way(r, s),
        Strategy::WaitClear | Strategy::Regrasp | Strategy::Settle | Strategy::GiveUp => return None,
    })
}

/// Whether a plan carries recovery code (else the supervisor's action alone).
#[must_use]
pub const fn has_recovery(plan: &Plan, x: &Facts) -> bool {
    !matches!(x.family, Family::Other)
        && !matches!(plan.strategy, Strategy::WaitClear | Strategy::Regrasp | Strategy::Settle | Strategy::GiveUp)
}

/// The recovery code of a plan, run once against the live routine.
pub fn recovery<R: Routine>(
    shared: Arc<Mutex<Shared>>,
    plan: Plan,
    f: Failure,
    x: Facts,
    task: Option<Arc<dyn TaskModule>>,
) -> impl FnOnce(&mut R) -> Report + Send + 'static {
    move |r: &mut R| {
        let mut s = lock(&shared);
        let mut out = Map::new();
        out.insert("strategy".to_owned(), json!(plan.strategy.as_str()));
        match run_strategy(r, &mut s, plan.strategy, &f, &x, task.as_deref()) {
            Some(Ok(m)) => out.extend(m),
            Some(Err(e)) => {
                out.insert("error".to_owned(), json!(e.chars().take(300).collect::<String>()));
            }
            None => {}
        }
        Value::Object(out)
    }
}
