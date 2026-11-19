//! Recovery code: carries a plan out against the live routine through its bridge.
//!
//! It runs after the supervisor's back-off and before the next attempt. It only plans, looks, adjusts the routine's
//! parameters (the candidate filters) or runs the routine's own looking and clearing moves; it never commands a joint.
//! What it did is a typed [`RecoveryReport`] (serialized once, as the decision's report); a bridge error ends it with
//! a [`Outcome::Failed`] report (a reply of another kind is counted here; a routine error is the shim's to count).

use std::sync::{Arc, Mutex, MutexGuard};

use jl_core::FailureStage as Stage;
use jl_core::bounded::{Limit, Tally};
use jl_core::{
    Arm, AskError, BoxItem, CameraPoints, Description, Disc, ErrorCounts, ErrorKind, FilterSet, ItemHint, Items, Look,
    LookBehind, MarkSearchRegion, MarkStepDone, Metres, MoveAside, ObjectModel, PlaceLeftover, PlaceOccupant,
    PositionIndex, PushAside, Radians, Region, RegionKey, Relocate, Report, Routine, RoutineFamily as Family,
    SetFilters, SetGripDepth, SetObject, SetRegionHalf, Square, StepIndex, WristLook, YawWindow, Zone,
};
use serde::Serialize;

use crate::failures::{Cause, Failure, Occupancy};
use crate::geometry::{self as g, AvoidDisc, ExcludeSquare};
use crate::ladder::{Facts, MAX_RUN_DECISIONS, Memory, Plan, Strategy};
use crate::tasks::TaskModule;

/// The routine's pick region key.
pub const PICK: RegionKey = RegionKey::PICK;
/// The routine's place region key.
pub const PLACE: RegionKey = RegionKey::PLACE;
/// The camera the library's own perception reads.
pub const TOP_CAMERA: &str = jl_core::CameraId::TOP;

/// Searched round the pick region for a moved or dropped item.
pub const SEARCH_EXTRA: Metres = Metres::new(0.13);
/// The camera points of a sphere search reach this much further than the search.
pub const SEARCH_MARGIN: Metres = Metres::new(0.02);
/// A sphere search keeps points this far below and above the pick surface.
pub const SEARCH_BAND: Metres = Metres::new(0.08);
/// Points within this height of the pick surface are fitted as its support plane.
pub const SUPPORT_BAND: Metres = Metres::new(0.03);
/// A support plane needs more points than this.
pub const SUPPORT_MIN_POINTS: usize = 100;
/// The largest tilt of a fitted support plane.
pub const SUPPORT_MAX_TILT: Radians = Radians::from_degrees(20.0);
/// The place region is left out of a sphere search with this margin.
pub const PLACE_MARGIN: Metres = Metres::new(0.03);
/// Widening of a wrist look.
pub const WRIST_WIDEN: Metres = Metres::new(0.06);
/// The located item's disc kept by the pick filter.
pub const TARGET_DISC: Metres = Metres::new(0.03);
/// The drop zone round the place region.
pub const DROP_MARGIN: Metres = Metres::new(0.02);
/// A sphere's measured radius may differ from the routine's by these factors.
pub const RADIUS_BAND: (f64, f64) = (0.55, 1.4);
/// A measured radius this far from the routine's is adopted.
pub const ADOPT_RADIUS: Metres = Metres::new(0.002);
/// An adopted radius is rounded to this step.
pub const RADIUS_STEP: Metres = Metres::new(0.0005);
/// A widened pick region reaches this far past the found item.
pub const WIDEN_MARGIN: Metres = Metres::new(0.03);
/// The grip depth when the routine does not say.
pub const DEFAULT_GRIP: Metres = Metres::new(0.03);
/// Margin round an item's footprint.
pub const SPOT_MARGIN: Metres = Metres::new(0.005);
/// The footprint of an item of unknown shape.
pub const DEFAULT_FOOTPRINT: Metres = Metres::new(0.02);
/// Free-spot search: camera points kept below and above the place surface.
pub const SPOT_BELOW: Metres = Metres::new(0.03);
/// Free-spot search: camera points kept above the place surface.
pub const SPOT_ABOVE: Metres = Metres::new(0.15);
/// Free-spot search: points within this height of the place surface are fitted as its plane.
pub const SPOT_SURFACE_BAND: Metres = Metres::new(0.004);
/// Free-spot search: a place plane needs more points than this.
pub const SPOT_MIN_POINTS: usize = 50;
/// Free-spot search: the place centre is avoided by this much after a failure there.
pub const FAILED_SPOT_AVOID: Metres = Metres::new(0.01);
/// Sphere routines: the place centre is left out by this much after a failure there.
pub const FAILED_SPOT_EXCLUDE: Metres = Metres::new(0.006);
/// Free spots offered.
pub const SPOTS: usize = 3;
/// Blocking items pushed per recovery.
pub const PUSH_MAX: usize = 2;
/// Push distance.
pub const PUSH_DIST: Metres = Metres::new(0.14);
/// A blocking item stands this much above the target.
pub const BLOCK_MARGIN: Metres = Metres::new(0.02);
/// Points asked for a sphere search.
pub const SEARCH_POINTS: u32 = 20_000;
/// Points asked for a free-spot search.
pub const SPOT_POINTS: u32 = 15_000;
/// A yaw window's half width.
pub const YAW_HALF: Radians = Radians::from_degrees(50.0);
/// A recovery report's error text is cut to this many characters.
pub const ERROR_TEXT_MAX: usize = 300;

/// The library's object notes: the routine's own model before any change.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObjectState {
    /// The routine's sphere radius before any change.
    pub radius0: Option<Metres>,
    /// Its mass before any change (kg).
    pub mass0: Option<f64>,
    /// The step's grip depth before any change.
    pub grip0: Option<Metres>,
}

/// What the hooks and the recovery code share for one run.
#[derive(Debug, Default)]
pub struct Shared {
    /// The routine's description at the last decision point.
    pub desc: Option<Description>,
    step: Option<StepIndex>,
    /// The candidate filters of the current step (sent whole on every change).
    pub filters: FilterSet,
    /// Object notes.
    pub state: ObjectState,
    /// The planner's memory of the current step.
    pub mem: Memory,
    run_decisions: Limit<{ MAX_RUN_DECISIONS + 1 }>,
    /// Errors handled since the supervisor last asked.
    pub errors: ErrorCounts,
}

impl Shared {
    /// Enters the routine's current step (None: a routine with no steps). A new step starts a fresh memory, filter
    /// set and grip-depth note; the run's object notes, decision budget and error counts stay.
    pub fn enter_step(&mut self, step: Option<StepIndex>) {
        if self.step != step {
            self.step = step;
            self.mem = Memory::default();
            self.filters = FilterSet {
                step,
                ..FilterSet::default()
            };
            self.state.grip0 = None;
        }
    }

    /// The current step (None: a routine with no steps).
    #[must_use]
    pub const fn step(&self) -> Option<StepIndex> {
        self.step
    }

    /// Counts one decision against the run's budget: the plan, or a give-up when the budget is used.
    pub fn plan(&mut self, f: &Failure, x: &Facts) -> Plan {
        match self.run_decisions.bump() {
            Tally::Reached(_) => Plan::budget(f.class()),
            Tally::Within(_) => crate::ladder::plan(f, x, &mut self.mem),
        }
    }
}

/// The shared state, locked.
///
/// A poisoned lock (a panic while it was held) is taken over with a fresh state (the error counts kept), never with
/// the half-updated one; the panic itself is counted by the shim, which caught it.
pub fn lock(s: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    match s.lock() {
        Ok(g) => g,
        Err(p) => {
            let mut g = p.into_inner();
            let errors = std::mem::take(&mut g.errors);
            *g = Shared {
                errors,
                ..Shared::default()
            };
            s.clear_poison();
            g
        }
    }
}

// ------------------------------------------------------------------------------------------------ reports

/// What a recovery did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RecoveryReport {
    /// The strategy (its stable name).
    pub strategy: &'static str,
    /// The outcome.
    #[serde(flatten)]
    pub outcome: Outcome,
}

/// A recovery's outcome. Lengths are metres, angles radians.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Outcome {
    /// It ran.
    Done(Detail),
    /// It did not apply to this routine.
    Skipped {
        /// Why.
        skipped: Skip,
    },
    /// The routine's bridge failed.
    Failed {
        /// The error kind.
        error: ErrorKind,
        /// The error text.
        text: String,
    },
}

/// Why a recovery did not apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Skip {
    /// The routine has no pick region.
    NoPickRegion,
    /// The routine's object is not a sphere.
    NotASphere,
    /// No pick region or no arm.
    NoPickRegionOrArm,
    /// No place region or no arm.
    NoPlaceRegionOrArm,
    /// No place region.
    NoPlaceRegion,
    /// The place has fixed positions.
    FixedPositions,
    /// Nothing to clear for this failure.
    NothingToClear,
}

/// How a look found the item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum How {
    /// The routine's own matcher.
    Routine,
    /// The item master's size.
    Size,
    /// The wrist camera.
    Wrist,
    /// Behind the items in front.
    Behind,
    /// The routine's own push.
    Push,
    /// The routine's own move to the aside region.
    Move,
}

/// A clearing move.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Cleared {
    /// Push or move.
    pub how: How,
    /// It succeeded.
    pub ok: bool,
    /// The routine's text.
    pub why: String,
}

/// What a recovery measured and changed.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Detail {
    /// A look (box routines; sphere wrist looks: `how` absent).
    Look {
        /// The item was found.
        found: bool,
        /// Items seen.
        #[serde(skip_serializing_if = "Option::is_none")]
        items: Option<usize>,
        /// How.
        #[serde(skip_serializing_if = "Option::is_none")]
        how: Option<How>,
    },
    /// A sphere search.
    SphereSearch {
        /// Spheres found (x, y, z, radius), at most four.
        found: Vec<[f64; 4]>,
        /// A support plane was fitted.
        plane: bool,
        /// The sphere taken for the item.
        #[serde(skip_serializing_if = "Option::is_none")]
        item: Option<[f64; 3]>,
        /// The radius adopted.
        #[serde(skip_serializing_if = "Option::is_none")]
        radius: Option<Metres>,
        /// The pick region's new half extent.
        #[serde(skip_serializing_if = "Option::is_none")]
        widen: Option<Metres>,
    },
    /// A second view of the place.
    CheckPlace {
        /// The item is in its place.
        in_place: bool,
    },
    /// Yaw windows.
    YawWindows {
        /// (arm, window centre).
        windows: Vec<(Arm, Radians)>,
    },
    /// The other arm first.
    OtherArm {
        /// The arm.
        arm_first: Arm,
    },
    /// A deeper grip.
    Grip {
        /// The grip depth set.
        grip_depth: Metres,
    },
    /// Free spots.
    Spots {
        /// Spot centres (x, y), best first.
        spots: Vec<[f64; 2]>,
        /// The footprint they leave free.
        footprint: Metres,
    },
    /// Fixed positions skipped.
    SkipPositions {
        /// Their indices.
        skip_positions: Vec<PositionIndex>,
    },
    /// A leftover in the place.
    Leftover {
        /// One was seen.
        leftover: bool,
        /// The routine moved it.
        #[serde(skip_serializing_if = "Option::is_none")]
        moved: Option<bool>,
        /// The routine's text.
        #[serde(skip_serializing_if = "Option::is_none")]
        why: Option<String>,
    },
    /// Another step's item in the place.
    Occupant {
        /// One was seen.
        occupant: bool,
        /// Its step.
        #[serde(skip_serializing_if = "Option::is_none")]
        to_step: Option<StepIndex>,
        /// The routine moved it.
        #[serde(skip_serializing_if = "Option::is_none")]
        moved: Option<bool>,
        /// The routine's text.
        #[serde(skip_serializing_if = "Option::is_none")]
        why: Option<String>,
    },
    /// Items in front of the target cleared.
    ClearWay {
        /// A target was known.
        target: bool,
        /// The clearing moves.
        #[serde(skip_serializing_if = "Option::is_none")]
        cleared: Option<Vec<Cleared>>,
    },
}

type Res = Result<Outcome, AskError>;

#[expect(clippy::unnecessary_wraps, reason = "the one way a strategy ends with what it did")]
const fn done(d: Detail) -> Res {
    Ok(Outcome::Done(d))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the one way a strategy ends when it does not apply"
)]
const fn skip(why: Skip) -> Res {
    Ok(Outcome::Skipped { skipped: why })
}

fn metres4(x: f64) -> Metres {
    Metres::new(g::round4(x))
}

fn push_filters<R: Routine>(r: &mut R, s: &Shared) -> Result<(), AskError> {
    r.ask(SetFilters {
        filters: s.filters.clone(),
    })
}

fn region<'a>(s: &'a Shared, key: &RegionKey) -> Option<&'a Region> {
    s.desc.as_ref().and_then(|d| d.regions.get(key))
}

fn step_info(s: &Shared) -> Option<&jl_core::StepInfo> {
    s.desc.as_ref().and_then(|d| d.step.as_ref())
}

fn object(s: &Shared) -> Option<&ObjectModel> {
    s.desc.as_ref().map(|d| &d.object)
}

fn square(r: &Region, extra: Metres) -> Square {
    let e = extra.get();
    Square {
        center: r.center,
        half: [r.half[0] + e, r.half[1] + e],
    }
}

const fn max_half(r: &Region) -> f64 {
    r.half[0].max(r.half[1])
}

/// Whether a look may plant a stand-in for the item: only after a not-seen or partly-seen failure.
///
/// A stand-in is an item matched to the item master's size, not the routine's own target. After any other failure the
/// routine explained what it saw in its own words (a known cause, or one the taxonomy cannot type, such as an item in
/// a pose it does not pick from); a stand-in would answer for the routine's own look and skip its checks on a missing
/// target, so the routine looks again itself.
#[must_use]
pub const fn stand_in_allowed(f: &Failure) -> bool {
    match f.cause {
        Cause::NotSeen | Cause::PartlySeen => true,
        Cause::NoPath
        | Cause::NoStraightLine
        | Cause::NoIk
        | Cause::StartInCollision
        | Cause::Capacity
        | Cause::Stopped
        | Cause::Missed
        | Cause::Slipped
        | Cause::OffAim
        | Cause::FixtureBlocked
        | Cause::Occupied(_)
        | Cause::NotVerified
        | Cause::RoutineError
        | Cause::Unknown => false,
    }
}

/// The stand-in: the item closest to the item master's size near the pick region (None without a master or a region).
///
/// Only items whose top-face centre lies in the routine's own (unwidened) pick region grown by
/// [`g::footprint_reach`] are candidates: an item of the master's size centred there still reaches into the region.
fn relaxed(s: &Shared, items: &[BoxItem]) -> Option<BoxItem> {
    let Some(ObjectModel::Box { size, faces, .. }) = object(s) else {
        return None;
    };
    let pick = region(s, &PICK)?;
    let reach = g::footprint_reach(*size, faces);
    let mut best = (f64::INFINITY, None);
    for it in items {
        let inside = (it.center[0] - pick.center[0]).abs() <= pick.half[0] + reach
            && (it.center[1] - pick.center[1]).abs() <= pick.half[1] + reach;
        if !inside {
            continue;
        }
        let d = g::size_distance(it, *size, faces);
        if d < best.0 {
            best = (d, Some(*it));
        }
    }
    best.1.filter(|_| best.0.is_finite())
}

fn set_hint(s: &mut Shared, item: Option<BoxItem>) {
    let step = s.step().unwrap_or(StepIndex::FIRST);
    s.filters.pick_item = item.map(|item| ItemHint { item, step });
}

fn points<R: Routine>(
    r: &mut R,
    key: &RegionKey,
    widen: Metres,
    below: Metres,
    above: Metres,
    n: u32,
) -> Result<Vec<[f64; 3]>, AskError> {
    let req = CameraPoints {
        camera: jl_core::CameraId::new(TOP_CAMERA),
        key: key.clone(),
        widen: widen.get(),
        below: below.get(),
        above: above.get(),
        max_points: n,
    };
    Ok(r.ask(req)?.points.0)
}

/// The target of a look: the routine's own, else a stand-in ([`relaxed`]) after a failure that allows one.
///
/// -> (target, the routine's own, a stand-in was looked for: [`stand_in_allowed`]).
fn target_of(s: &Shared, items: &Items, f: &Failure) -> (Option<BoxItem>, bool, bool) {
    let t = items.target_item();
    let allowed = stand_in_allowed(f);
    let stand_in = || if allowed { relaxed(s, &items.items) } else { None };
    (t.or_else(stand_in), t.is_some(), allowed)
}

// ------------------------------------------------------------------------------------------------ looking

/// Looks again: box routines with the pole camera, sphere routines by a sphere search.
///
/// Box routines: the pole camera over the pick region widened by [`SEARCH_EXTRA`]; the routine's own target there, or
/// a stand-in when the failure allows one, becomes the pick hint. With neither, any earlier hint is cleared and the
/// routine looks again on its own terms (`how` absent from the report when no stand-in was looked for).
fn look_again<R: Routine>(r: &mut R, s: &mut Shared, f: &Failure, x: &Facts, task: Option<&dyn TaskModule>) -> Res {
    match x.family {
        Family::Box => {
            let items = r.ask(Look {
                key: PICK,
                widen: SEARCH_EXTRA.get(),
            })?;
            let (it, routine, allowed) = target_of(s, &items, f);
            set_hint(s, it);
            push_filters(r, s)?;
            let how = if routine {
                Some(How::Routine)
            } else if allowed {
                Some(How::Size)
            } else {
                None
            };
            done(Detail::Look {
                found: it.is_some(),
                items: Some(items.items.len()),
                how,
            })
        }
        Family::Sphere | Family::Other => sphere_search(r, s, task),
    }
}

/// The spheres the top camera sees round the pick region (within the radius band, resting on the support plane when
/// one is fitted, the place region left out), and whether a support plane was fitted.
fn spheres_round<R: Routine>(
    r: &mut R,
    pick: &Region,
    place: Option<&Region>,
    (lo, hi): (Metres, Metres),
) -> Result<(Vec<g::Sphere>, bool), AskError> {
    let pts = points(
        r,
        &PICK,
        SEARCH_EXTRA + SEARCH_MARGIN,
        SEARCH_BAND,
        SEARCH_BAND,
        SEARCH_POINTS,
    )?;
    let near: Vec<[f64; 3]> = pts
        .iter()
        .filter(|p| (p[2] - pick.surface_z).abs() < SUPPORT_BAND.get())
        .copied()
        .collect();
    let support = if near.len() > SUPPORT_MIN_POINTS {
        g::fit_plane(&near, SUPPORT_MAX_TILT)
    } else {
        None
    };
    let excl: Vec<ExcludeSquare> = place
        .iter()
        .map(|p| (p.center, max_half(p) + PLACE_MARGIN.get()))
        .collect();
    let c0 = pick.center;
    let half = max_half(pick) + SEARCH_EXTRA.get();
    let inside: Vec<[f64; 3]> = pts
        .iter()
        .filter(|p| (p[0] - c0[0]).abs() < half && (p[1] - c0[1]).abs() < half)
        .copied()
        .collect();
    Ok((
        g::find_spheres(&inside, support.as_ref(), lo.get(), hi.get(), &excl),
        support.is_some(),
    ))
}

fn sphere_search<R: Routine>(r: &mut R, s: &mut Shared, task: Option<&dyn TaskModule>) -> Res {
    let (Some(pick), place) = (region(s, &PICK).copied(), region(s, &PLACE).copied()) else {
        return skip(Skip::NoPickRegion);
    };
    let Some(&ObjectModel::Sphere { radius, mass }) = object(s) else {
        return skip(Skip::NotASphere);
    };
    let r0 = *s.state.radius0.get_or_insert_with(|| Metres::new(radius));
    let m0 = *s.state.mass0.get_or_insert(mass);
    let band = task
        .and_then(|t| t.radius_band(r0))
        .unwrap_or((r0 * RADIUS_BAND.0, r0 * RADIUS_BAND.1));
    let (found, fitted) = spheres_round(r, &pick, place.as_ref(), band)?;
    let c0 = pick.center;
    let h0 = max_half(&pick);
    let listed: Vec<[f64; 4]> = found
        .iter()
        .take(4)
        .map(|f| {
            [
                g::round4(f.center[0]),
                g::round4(f.center[1]),
                g::round4(f.center[2]),
                g::round4(f.radius),
            ]
        })
        .collect();
    let cheb = |sp: &g::Sphere| (sp.center[0] - c0[0]).abs().max((sp.center[1] - c0[1]).abs());
    let rank = |sp: &g::Sphere| {
        (
            u8::from(cheb(sp) >= h0),
            (sp.center[0] - c0[0]).hypot(sp.center[1] - c0[1]),
        )
    };
    let Some(best) = found.iter().min_by(|a, b| {
        let (ka, kb) = (rank(a), rank(b));
        ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
    }) else {
        return done(Detail::SphereSearch {
            found: listed,
            plane: fitted,
            item: None,
            radius: None,
            widen: None,
        });
    };
    let d = cheb(best);
    let adopted = if d < h0 && (best.radius - r0.get()).abs() > ADOPT_RADIUS.get() {
        let r_new = (best.radius / RADIUS_STEP.get()).round_ties_even() * RADIUS_STEP.get();
        let m_new = m0 * (r_new / r0.get()).powi(3);
        r.ask(SetObject {
            radius: r_new,
            mass: m_new,
        })?;
        Some(metres4(r_new))
    } else {
        None
    };
    let need = d + WIDEN_MARGIN.get();
    let widen = if need > h0 {
        r.ask(SetRegionHalf {
            key: PICK,
            half: [need, need],
        })?;
        Some(Metres::new((need * 1e3).round_ties_even() / 1e3))
    } else {
        None
    };
    s.filters.pick_zone = Some(Zone {
        squares: vec![square(&pick, Metres::ZERO)],
        discs: vec![Disc {
            xy: [best.center[0], best.center[1]],
            radius: TARGET_DISC.get(),
        }],
    });
    s.filters.drop_zone = Some(Zone {
        squares: place.iter().map(|p| square(p, DROP_MARGIN)).collect(),
        discs: Vec::new(),
    });
    push_filters(r, s)?;
    r.ask(MarkSearchRegion)?;
    done(Detail::SphereSearch {
        found: listed,
        plane: fitted,
        item: Some(best.center.map(g::round4)),
        radius: adopted,
        widen,
    })
}

fn wrist_look<R: Routine>(r: &mut R, s: &mut Shared, f: &Failure, x: &Facts) -> Res {
    match x.family {
        Family::Box => {
            let near = s.filters.pick_item.map(|h| [h.item.center[0], h.item.center[1]]);
            let req = WristLook {
                key: PICK,
                widen: WRIST_WIDEN.get(),
                near,
                arm: None,
                placed: false,
            };
            let first = r.ask(req)?;
            let (items, how) = if first.target_item().is_none() {
                (
                    r.ask(LookBehind {
                        key: PICK,
                        widen: WRIST_WIDEN.get(),
                    })?,
                    How::Behind,
                )
            } else {
                (first, How::Wrist)
            };
            let (it, _, _) = target_of(s, &items, f);
            set_hint(s, it);
            push_filters(r, s)?;
            done(Detail::Look {
                found: it.is_some(),
                items: None,
                how: Some(how),
            })
        }
        Family::Sphere | Family::Other => {
            let (Some(pick), Some(arm)) = (region(s, &PICK).copied(), x.arm) else {
                return skip(Skip::NoPickRegionOrArm);
            };
            let req = WristLook {
                key: PICK,
                widen: WRIST_WIDEN.get(),
                near: Some(pick.center),
                arm: Some(arm),
                placed: false,
            };
            let items = r.ask(req)?.items;
            if let Some(first) = items.first() {
                let mut zone = s.filters.pick_zone.clone().unwrap_or_else(|| Zone {
                    squares: vec![square(&pick, Metres::ZERO)],
                    discs: Vec::new(),
                });
                zone.discs.push(Disc {
                    xy: [first.center[0], first.center[1]],
                    radius: TARGET_DISC.get(),
                });
                s.filters.pick_zone = Some(zone);
                push_filters(r, s)?;
            }
            done(Detail::Look {
                found: !items.is_empty(),
                items: None,
                how: None,
            })
        }
    }
}

fn check_place<R: Routine>(r: &mut R, s: &mut Shared, x: &Facts) -> Res {
    match x.family {
        Family::Box => {
            let key = step_info(s).and_then(|st| st.check_region.clone()).unwrap_or(PLACE);
            let seen = r.ask(WristLook {
                key,
                widen: 0.0,
                near: None,
                arm: None,
                placed: true,
            })?;
            let in_place = seen.target_item().is_some();
            if in_place {
                // the routine reports the step done on its next attempt
                r.ask(MarkStepDone {
                    step: s.step().unwrap_or(StepIndex::FIRST),
                })?;
            }
            done(Detail::CheckPlace { in_place })
        }
        Family::Sphere | Family::Other => {
            let (Some(place), Some(arm)) = (region(s, &PLACE).copied(), x.arm) else {
                return skip(Skip::NoPlaceRegionOrArm);
            };
            let req = WristLook {
                key: PLACE,
                widen: 0.0,
                near: Some(place.center),
                arm: Some(arm),
                placed: true,
            };
            let items = r.ask(req)?.items;
            let h = max_half(&place);
            let in_place = items.iter().any(|i| {
                (i.center[0] - place.center[0])
                    .abs()
                    .max((i.center[1] - place.center[1]).abs())
                    < h
            });
            if in_place {
                s.mem.see_in_place();
            }
            done(Detail::CheckPlace { in_place })
        }
    }
}

// ------------------------------------------------------------------------------------------------ choices

fn yaw_window<R: Routine>(r: &mut R, s: &mut Shared) -> Res {
    let windows = s.mem.yaw_windows().to_vec();
    s.filters.yaw_windows = windows
        .iter()
        .map(|&(arm, center)| YawWindow {
            arm,
            center: center.get(),
            half_width: YAW_HALF.get(),
        })
        .collect();
    push_filters(r, s)?;
    done(Detail::YawWindows {
        windows: windows
            .iter()
            .map(|&(a, y)| (a, Radians::new(g::round4(y.get()))))
            .collect(),
    })
}

fn other_arm<R: Routine>(r: &mut R, s: &mut Shared, x: &Facts) -> Res {
    let other = x.arm.map_or(Arm::Left, Arm::other);
    s.filters.arm_first = Some(other);
    push_filters(r, s)?;
    done(Detail::OtherArm { arm_first: other })
}

fn regrasp_deeper<R: Routine>(r: &mut R, s: &mut Shared) -> Res {
    let step_depth = step_info(s).map_or(DEFAULT_GRIP, |st| Metres::new(st.grip_depth));
    let d0 = *s.state.grip0.get_or_insert(step_depth);
    let depth = d0 + s.mem.grip_extra();
    r.ask(SetGripDepth { depth: depth.get() })?;
    done(Detail::Grip {
        grip_depth: metres4(depth.get()),
    })
}

fn other_spot<R: Routine>(r: &mut R, s: &mut Shared, f: &Failure, x: &Facts) -> Res {
    let Some(place) = region(s, &PLACE).copied() else {
        return skip(Skip::NoPlaceRegion);
    };
    if step_info(s).is_some_and(|st| st.positions > 0) {
        return skip(Skip::FixedPositions);
    }
    let pts = points(r, &PLACE, Metres::ZERO, SPOT_BELOW, SPOT_ABOVE, SPOT_POINTS)?;
    let near: Vec<[f64; 3]> = pts
        .iter()
        .filter(|p| (p[2] - place.surface_z).abs() < SPOT_SURFACE_BAND.get())
        .copied()
        .collect();
    let support = if near.len() > SPOT_MIN_POINTS {
        g::fit_plane(&near, SUPPORT_MAX_TILT)
    } else {
        None
    };
    let foot = match object(s) {
        Some(&ObjectModel::Box { size, .. }) => Metres::new(0.5 * size[0].hypot(size[1])) + SPOT_MARGIN,
        Some(&ObjectModel::Sphere { radius, .. }) => Metres::new(radius) + SPOT_MARGIN,
        Some(ObjectModel::Unknown) | None => DEFAULT_FOOTPRINT,
    };
    let failed_here = matches!(f.stage, Stage::Place | Stage::Transport);
    let avoid: Vec<AvoidDisc> = if failed_here {
        vec![(place.center, FAILED_SPOT_AVOID.get())]
    } else {
        Vec::new()
    };
    let spots = g::free_spots(
        &pts,
        support.as_ref(),
        place.center,
        place.half,
        foot.get(),
        &avoid,
        SPOTS,
    );
    s.filters.prefer_spots.clone_from(&spots);
    if matches!(x.family, Family::Sphere) {
        s.filters.exclude_spots = if failed_here {
            vec![Disc {
                xy: place.center,
                radius: FAILED_SPOT_EXCLUDE.get(),
            }]
        } else {
            Vec::new()
        };
    }
    push_filters(r, s)?;
    done(Detail::Spots {
        spots,
        footprint: metres4(foot.get()),
    })
}

// ------------------------------------------------------------------------------------------------ clearing

fn clear_spot<R: Routine>(r: &mut R, s: &mut Shared, f: &Failure) -> Res {
    let Cause::Occupied(occ) = f.cause else {
        return skip(Skip::NothingToClear);
    };
    match occ {
        Occupancy::PositionTaken => {
            s.filters.skip_positions = s.mem.skip_positions().clone();
            push_filters(r, s)?;
            done(Detail::SkipPositions {
                skip_positions: s.mem.skip_positions().as_slice().to_vec(),
            })
        }
        Occupancy::Leftover => {
            let item = r.ask(PlaceLeftover)?.item;
            let to = step_info(s).and_then(|st| st.clear_region.clone());
            let (Some(item), Some(key)) = (item, to) else {
                return done(Detail::Leftover {
                    leftover: item.is_some(),
                    moved: None,
                    why: None,
                });
            };
            let mv = r.ask(MoveAside { item, key })?;
            done(Detail::Leftover {
                leftover: true,
                moved: Some(mv.ok),
                why: Some(mv.reason),
            })
        }
        Occupancy::OtherPart => {
            let occ = r.ask(PlaceOccupant)?;
            let (Some(item), Some(step)) = (occ.item, occ.step) else {
                return done(Detail::Occupant {
                    occupant: false,
                    to_step: None,
                    moved: None,
                    why: None,
                });
            };
            let mv = r.ask(Relocate { item, step })?;
            done(Detail::Occupant {
                occupant: true,
                to_step: Some(step),
                moved: Some(mv.ok),
                why: Some(mv.reason),
            })
        }
        Occupancy::NoPosition | Occupancy::NoSpot => skip(Skip::NothingToClear),
    }
}

fn clear_way<R: Routine>(r: &mut R, s: &Shared) -> Res {
    let seen = r.ask(Look { key: PICK, widen: 0.0 })?;
    let tgt = seen
        .target_item()
        .or_else(|| s.filters.pick_item.map(|h| h.item))
        .or_else(|| seen.items.iter().filter(|i| i.partial).max_by_key(|i| i.cells).copied());
    let Some(tgt) = tgt else {
        return done(Detail::ClearWay {
            target: false,
            cleared: None,
        });
    };
    let h_item = match object(s) {
        Some(ObjectModel::Box { size, .. }) => size.iter().copied().fold(f64::INFINITY, f64::min),
        Some(ObjectModel::Sphere { .. } | ObjectModel::Unknown) | None => tgt.height,
    };
    let others: Vec<BoxItem> = seen.items.iter().filter(|&&i| i != tgt).copied().collect();
    let robot = s.desc.as_ref().and_then(|d| d.robot_xy);
    let min_h = tgt.height.max(h_item) + BLOCK_MARGIN.get();
    let bl: Vec<BoxItem> = g::blockers(&tgt, &others, min_h, robot).into_iter().copied().collect();
    let aside = step_info(s).and_then(|st| st.aside_region.clone());
    let mut cleared = Vec::new();
    for b in bl.iter().take(PUSH_MAX) {
        let pushed = r.ask(PushAside {
            item: *b,
            away_from_y: tgt.center[1],
            dist: PUSH_DIST.get(),
        })?;
        let c = match (pushed.ok, aside.clone()) {
            (false, Some(key)) => {
                let mv = r.ask(MoveAside { item: *b, key })?;
                Cleared {
                    how: How::Move,
                    ok: mv.ok,
                    why: mv.reason,
                }
            }
            (true, _) | (false, None) => Cleared {
                how: How::Push,
                ok: pushed.ok,
                why: pushed.reason,
            },
        };
        cleared.push(c);
    }
    done(Detail::ClearWay {
        target: true,
        cleared: Some(cleared),
    })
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
        Strategy::LookAgain => look_again(r, s, f, x, task),
        Strategy::WristLook => wrist_look(r, s, f, x),
        Strategy::CheckPlace => check_place(r, s, x),
        Strategy::YawWindow => yaw_window(r, s),
        Strategy::OtherArm => other_arm(r, s, x),
        Strategy::RegraspDeeper => regrasp_deeper(r, s),
        Strategy::OtherSpot => other_spot(r, s, f, x),
        Strategy::ClearSpot => clear_spot(r, s, f),
        Strategy::ClearWay => clear_way(r, s),
        Strategy::WaitClear | Strategy::Regrasp | Strategy::Settle => return None,
    })
}

/// The strategy of a plan that carries recovery code (None: the supervisor's action alone).
#[must_use]
pub const fn recovery_strategy(plan: &Plan, x: &Facts) -> Option<Strategy> {
    match (plan.strategy(), x.family) {
        (None | Some(Strategy::WaitClear | Strategy::Regrasp | Strategy::Settle), _) | (_, Family::Other) => None,
        (Some(s), Family::Box | Family::Sphere) => Some(s),
    }
}

/// Runs a strategy's recovery code once against the live routine: its report (None: the strategy has none).
///
/// A bridge error ends it with a [`Outcome::Failed`] report (a reply of another kind is counted here, a routine error
/// by the shim).
pub fn run_recovery<R: Routine>(
    routine: &mut R,
    shared: &mut Shared,
    strategy: Strategy,
    failure: &Failure,
    facts: &Facts,
    task: Option<&dyn TaskModule>,
) -> Option<RecoveryReport> {
    let outcome = match run_strategy(routine, shared, strategy, failure, facts, task)? {
        Ok(outcome) => outcome,
        Err(error) => {
            if matches!(error, AskError::UnexpectedReply { .. }) {
                shared.errors.count(ErrorKind::UnexpectedReply);
            }
            Outcome::Failed {
                error: error.kind(),
                text: error.to_string().chars().take(ERROR_TEXT_MAX).collect(),
            }
        }
    };
    Some(RecoveryReport {
        strategy: strategy.as_str(),
        outcome,
    })
}

/// The recovery code of a strategy, run once against the live routine (after the supervisor's back-off).
pub fn recovery<R: Routine>(
    shared: Arc<Mutex<Shared>>,
    strategy: Strategy,
    f: Failure,
    x: Facts,
    task: Option<Arc<dyn TaskModule>>,
) -> impl FnOnce(&mut R) -> Report + Send + 'static {
    move |r: &mut R| {
        let mut s = lock(&shared);
        run_recovery(r, &mut s, strategy, &f, &x, task.as_deref())
            .and_then(|rep| serde_json::to_value(&rep).ok())
            .unwrap_or_else(|| serde_json::json!({ "strategy": strategy.as_str() }))
    }
}
