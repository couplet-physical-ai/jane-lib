//! Recovery strategies, per-class ladders, the bounded memory of a run, and the planner.
//!
//! The planner picks the next strategy for a failure. Pure: no routine, no camera; the recovery code that carries a
//! plan out is in [`crate::recover`].

use jl_core::FailureStage as Stage;
use jl_core::bounded::{Limit, NoRepeat, Tally};
use jl_core::{Action, Arm, RoutineFamily as Family};
use serde::Serialize;

use crate::failures::{Cause, Class, Failure, Occupancy};

/// Decisions per run; the next one gives up.
pub const MAX_DECISIONS: u32 = 8;
/// Yaw windows per arm.
pub const MAX_YAW_WINDOWS: usize = 2;
/// Fixed place positions skipped at most.
pub const MAX_SKIPS: usize = 4;
/// Monitor ticks (about 3 s) after a hand was seen during which a hand counts as recent.
pub const HAND_RECENT_TICKS: u32 = 9;
/// Grip depth added per deeper regrasp, and its cap (m).
pub const GRIP_STEP: f64 = 0.01;
/// The cap of the added grip depth (m).
pub const GRIP_EXTRA_MAX: f64 = 0.02;

/// A recovery strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum Strategy {
    /// Hold until no hand is seen.
    WaitClear,
    /// A second view of the place.
    CheckPlace,
    /// The pole camera over a wider region; find the item by shape.
    LookAgain,
    /// The routine's own wrist-camera look (and look behind).
    WristLook,
    /// Leave out grasp yaws round the one whose approach failed.
    YawWindow,
    /// The other arm first.
    OtherArm,
    /// Release and grasp again (the routine's other approach side).
    Regrasp,
    /// Regrasp with a deeper grip.
    RegraspDeeper,
    /// Other free spots in the place region first.
    OtherSpot,
    /// The routine's own clearing of the place.
    ClearSpot,
    /// The routine's own clearing of items in front of the item.
    ClearWay,
    /// A plain retry.
    Settle,
    /// Stop.
    GiveUp,
}

impl Strategy {
    /// A short stable name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WaitClear => "wait_clear",
            Self::CheckPlace => "check_place",
            Self::LookAgain => "look_again",
            Self::WristLook => "wrist_look",
            Self::YawWindow => "yaw_window",
            Self::OtherArm => "other_arm",
            Self::Regrasp => "regrasp",
            Self::RegraspDeeper => "regrasp_deeper",
            Self::OtherSpot => "other_spot",
            Self::ClearSpot => "clear_spot",
            Self::ClearWay => "clear_way",
            Self::Settle => "settle",
            Self::GiveUp => "give_up",
        }
    }

    /// The supervisor action it takes.
    #[must_use]
    pub const fn action(self) -> Action {
        match self {
            Self::WaitClear => Action::WaitClear,
            Self::LookAgain | Self::WristLook => Action::ReplanToObserved,
            Self::Regrasp | Self::RegraspDeeper => Action::Regrasp,
            Self::CheckPlace
            | Self::YawWindow
            | Self::OtherArm
            | Self::OtherSpot
            | Self::ClearSpot
            | Self::ClearWay
            | Self::Settle => Action::RetryStage,
            Self::GiveUp => Action::GiveUp,
        }
    }
}

use Strategy as S;

/// The ordered strategies for a failure (exhaustive over causes and stages).
#[must_use]
pub const fn ladder(f: &Failure) -> &'static [Strategy] {
    match f.cause {
        Cause::NotSeen => &[S::CheckPlace, S::LookAgain, S::WristLook, S::GiveUp],
        Cause::PartlySeen => &[S::WristLook, S::ClearWay, S::LookAgain, S::GiveUp],
        Cause::NoPath | Cause::NoStraightLine | Cause::NoIk | Cause::StartInCollision => match f.stage {
            Stage::Approach => &[S::YawWindow, S::OtherArm, S::Regrasp, S::GiveUp],
            Stage::Grasp => &[S::YawWindow, S::OtherArm, S::GiveUp],
            Stage::Lift => &[S::OtherArm, S::Regrasp, S::GiveUp],
            Stage::Transport | Stage::Place => &[S::OtherSpot, S::OtherArm, S::GiveUp],
            Stage::Verify => &[S::CheckPlace, S::GiveUp],
            Stage::PerceptionMiss => &[S::LookAgain, S::GiveUp],
            Stage::Reach => &[S::Regrasp, S::ClearWay, S::LookAgain, S::GiveUp],
            Stage::Collision => &[S::Settle, S::GiveUp],
        },
        Cause::Capacity => &[S::OtherArm, S::YawWindow, S::GiveUp],
        Cause::Stopped => &[S::LookAgain, S::OtherArm, S::GiveUp],
        Cause::Missed | Cause::OffAim => &[S::Regrasp, S::LookAgain, S::RegraspDeeper, S::GiveUp],
        Cause::Slipped => &[S::RegraspDeeper, S::LookAgain, S::GiveUp],
        Cause::FixtureBlocked => &[S::LookAgain, S::GiveUp],
        Cause::Occupied => &[S::ClearSpot, S::OtherSpot, S::GiveUp],
        Cause::NotVerified => &[S::CheckPlace, S::LookAgain, S::GiveUp],
        Cause::RoutineError | Cause::Unknown => &[S::Settle, S::LookAgain, S::GiveUp],
    }
}

/// What the decision point and the routine say, beyond the failure text.
#[derive(Debug, Clone, Copy, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent facts of one decision point, read by name"
)]
pub struct Facts {
    /// The routine family.
    pub family: Family,
    /// The arm the failed attempt used.
    pub arm: Option<Arm>,
    /// Its tool yaw now (rad), when the attempt reached a pre-grasp.
    pub arm_yaw: Option<f64>,
    /// The attempt planned or reached a pre-grasp.
    pub approached: bool,
    /// The hand checker saw a hand in the last few seconds.
    pub hand_recent: bool,
    /// The place has a region to clear leftovers to.
    pub has_clear_region: bool,
    /// The place has fixed positions.
    pub has_positions: bool,
    /// The task has a region to set a blocking item aside.
    pub has_aside_region: bool,
}

/// What one run has tried, so that nothing is tried twice for the same class.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum TriedKey {
    /// A strategy for a class.
    Plain(Class, Strategy),
    /// A yaw window for a class, an arm and a 30-degree yaw bucket.
    Yaw(Class, Arm, i64),
}

/// The memory of one procedure run. Every counter is bounded.
#[derive(Debug, Clone)]
pub struct Memory {
    /// Decisions made (the limit is the give-up).
    pub decisions: Limit<{ MAX_DECISIONS + 1 }>,
    /// Strategies tried, per class.
    pub tried: NoRepeat<TriedKey>,
    /// A wait for a clear work area was taken.
    pub waited: bool,
    /// A second view of the place was taken.
    pub place_checked: bool,
    /// A second view saw the item in its place (sphere routines: the next decision stops).
    pub place_seen: bool,
    /// The stage of the last failure.
    pub last_stage: Option<Stage>,
    /// Yaw windows, (arm, yaw rad).
    pub yaw_windows: Vec<(Arm, f64)>,
    /// Fixed place positions skipped.
    pub skip_positions: Vec<u32>,
    /// Grip depth added (m).
    pub grip_extra: f64,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            decisions: Limit::new(),
            tried: NoRepeat::new(),
            waited: false,
            place_checked: false,
            place_seen: false,
            last_stage: None,
            yaw_windows: Vec::new(),
            skip_positions: Vec::new(),
            grip_extra: 0.0,
        }
    }
}

/// Why a give-up gives up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GiveUpWhy {
    /// The run's decision budget is used.
    Budget,
    /// A second view saw the item in its place.
    InPlace,
    /// Nothing is left to try for this failure.
    Exhausted,
}

/// The planner's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// The strategy.
    pub strategy: Strategy,
    /// The failure class.
    pub class: Class,
    /// Usable without the slower layer.
    pub confident: bool,
    /// Why it gives up (give-ups only).
    pub why: Option<GiveUpWhy>,
}

impl Plan {
    /// The reflex id (`generic:<stage>/<cause>:<strategy>`).
    #[must_use]
    pub fn reflex(&self) -> String {
        format!("generic:{}:{}", self.class.key(), self.strategy.as_str())
    }

    const fn give_up(class: Class, confident: bool, why: GiveUpWhy) -> Self {
        Self {
            strategy: S::GiveUp,
            class,
            confident,
            why: Some(why),
        }
    }
}

fn applicable(s: Strategy, f: &Failure, x: &Facts, m: &Memory) -> bool {
    let boxy = matches!(x.family, Family::Box);
    let sphere = matches!(x.family, Family::Sphere);
    match s {
        S::WaitClear => x.hand_recent && !m.waited,
        S::CheckPlace => {
            let after_place = matches!(f.cause, Cause::NotVerified)
                || matches!(m.last_stage, Some(Stage::Place | Stage::Verify | Stage::Transport));
            (boxy || sphere) && after_place && !m.place_checked
        }
        S::LookAgain | S::Settle | S::Regrasp | S::GiveUp => true,
        S::WristLook => boxy || (sphere && x.arm.is_some()),
        S::YawWindow => {
            (boxy || sphere) && x.approached && x.arm.is_some() && x.arm_yaw.is_some() && yaw_room(m, x.arm)
        }
        S::OtherArm => (boxy || sphere) && x.arm.is_some(),
        S::RegraspDeeper | S::ClearWay => boxy,
        S::OtherSpot => (boxy && !x.has_positions) || sphere,
        S::ClearSpot => {
            boxy && match f.occupancy {
                Some(Occupancy::OtherPart | Occupancy::PositionTaken) => true,
                Some(Occupancy::Leftover) => x.has_clear_region,
                Some(Occupancy::NoPosition | Occupancy::NoSpot) | None => false,
            }
        }
    }
}

fn yaw_room(m: &Memory, arm: Option<Arm>) -> bool {
    arm.is_some_and(|arm| m.yaw_windows.iter().filter(|(a, _)| *a == arm).count() < MAX_YAW_WINDOWS)
}

fn yaw_bucket(yaw: f64) -> i64 {
    // |degrees / 30| is far inside i64 for any finite yaw; a non-finite yaw has no window (applicable() needs one)
    let b = (yaw.to_degrees() / 30.0).round_ties_even();
    if b.is_finite() && b.abs() < 1e9 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a rounded value checked to be finite and below 1e9"
        )]
        #[expect(clippy::as_conversions, reason = "f64 -> i64 of a checked, rounded value")]
        let k = b as i64;
        k
    } else {
        0
    }
}

fn tried_key(s: Strategy, f: &Failure, x: &Facts) -> TriedKey {
    match (s, x.arm) {
        (S::YawWindow, Some(arm)) => TriedKey::Yaw(f.class(), arm, yaw_bucket(x.arm_yaw.unwrap_or(0.0))),
        _ => TriedKey::Plain(f.class(), s),
    }
}

/// The next strategy for a failure; updates the memory. Always answers, and reaches [`Strategy::GiveUp`] within
/// [`MAX_DECISIONS`] + 1 calls whatever the failures.
pub fn plan(failure: &Failure, facts: &Facts, mem: &mut Memory) -> Plan {
    let (f, x) = (failure, facts);
    let class = f.class();
    match mem.decisions.bump() {
        Tally::Reached(_) => return Plan::give_up(class, false, GiveUpWhy::Budget),
        Tally::Within(_) => {}
    }
    if mem.place_seen {
        mem.last_stage = Some(f.stage);
        return Plan::give_up(class, true, GiveUpWhy::InPlace);
    }
    let wait: &[Strategy] = if x.hand_recent { &[S::WaitClear] } else { &[] };
    let mut chosen = None;
    for &s in wait.iter().chain(ladder(f)) {
        if !applicable(s, f, x, mem) {
            continue;
        }
        if matches!(s, S::GiveUp) {
            chosen = Some(s);
            break;
        }
        let key = tried_key(s, f, x);
        let repeat_ok = matches!(s, S::ClearSpot)
            && matches!(f.occupancy, Some(Occupancy::PositionTaken))
            && mem.skip_positions.len() < MAX_SKIPS;
        match mem.tried.try_insert(key) {
            Ok(_) => {}
            Err(_) if repeat_ok => {}
            Err(_) => continue,
        }
        chosen = Some(s);
        break;
    }
    mem.last_stage = Some(f.stage);
    let Some(s) = chosen.filter(|s| !matches!(s, S::GiveUp)) else {
        return Plan::give_up(class, false, GiveUpWhy::Exhausted);
    };
    match s {
        S::WaitClear => mem.waited = true,
        S::CheckPlace => mem.place_checked = true,
        S::YawWindow => {
            if let (Some(arm), Some(yaw)) = (x.arm, x.arm_yaw) {
                mem.yaw_windows.push((arm, yaw));
            }
        }
        S::RegraspDeeper => mem.grip_extra = (mem.grip_extra + GRIP_STEP).min(GRIP_EXTRA_MAX),
        S::ClearSpot if matches!(f.occupancy, Some(Occupancy::PositionTaken)) => {
            let n = u32::try_from(mem.skip_positions.len()).unwrap_or(u32::MAX);
            mem.skip_positions.push(n);
        }
        S::ClearSpot
        | S::LookAgain
        | S::WristLook
        | S::OtherArm
        | S::Regrasp
        | S::OtherSpot
        | S::ClearWay
        | S::Settle
        | S::GiveUp => {}
    }
    Plan {
        strategy: s,
        class,
        confident: true,
        why: None,
    }
}
