//! Recovery strategies, per-class ladders, the bounded memory of one step, and the planner.
//!
//! The planner picks the next strategy for a failure, or gives up. Pure: no routine, no camera; the recovery code
//! that carries a plan out is in [`crate::recover`]. The memory is per step of an order: the library starts a fresh one
//! when the routine's step changes (one-step routines keep one memory for the run).

use jl_core::FailureStage as Stage;
use jl_core::bounded::{Limit, NoRepeat, Tally};
use jl_core::{Action, Arm, Confidence, Metres, Radians, RoutineFamily as Family};
use serde::Serialize;

use crate::failures::{Cause, Class, Failure, Occupancy};

/// Decisions per step; the next one gives up.
pub const MAX_DECISIONS: u32 = 8;
/// Decisions per run (every step together); the next one gives up.
pub const MAX_RUN_DECISIONS: u32 = 24;
/// Yaw windows per arm.
pub const MAX_YAW_WINDOWS: usize = 2;
/// Fixed place positions skipped at most.
pub const MAX_SKIPS: usize = 4;
/// Monitor ticks (about 3 s) after a hand was seen during which a hand counts as recent.
pub const HAND_RECENT_TICKS: u32 = 9;
/// Grip depth added per deeper regrasp.
pub const GRIP_STEP: Metres = Metres::new(0.01);
/// The cap of the added grip depth.
pub const GRIP_EXTRA_MAX: Metres = Metres::new(0.02);
/// Width of the yaw buckets that tell one yaw window from another.
pub const YAW_BUCKET: Radians = Radians::from_degrees(30.0);

/// A list that holds at most `N` items (a push beyond is refused).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bounded<T, const N: usize>(Vec<T>);

impl<T, const N: usize> Default for Bounded<T, N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T, const N: usize> Bounded<T, N> {
    /// Adds an item; false (and nothing added) when full.
    pub fn push(&mut self, t: T) -> bool {
        if self.0.len() < N {
            self.0.push(t);
            true
        } else {
            false
        }
    }

    /// The items.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    /// How many.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// None yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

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
        }
    }
}

use Strategy as S;

/// The ordered strategies for a failure (exhaustive over causes and stages); after the last, the planner gives up.
#[must_use]
pub const fn ladder(f: &Failure) -> &'static [Strategy] {
    match f.cause {
        Cause::NotSeen => &[S::CheckPlace, S::LookAgain, S::WristLook],
        Cause::PartlySeen => &[S::WristLook, S::ClearWay, S::LookAgain],
        Cause::NoPath | Cause::NoStraightLine | Cause::NoIk | Cause::StartInCollision => match f.stage {
            Stage::Approach => &[S::YawWindow, S::OtherArm, S::Regrasp],
            Stage::Grasp => &[S::YawWindow, S::OtherArm],
            Stage::Lift => &[S::OtherArm, S::Regrasp],
            Stage::Transport | Stage::Place => &[S::OtherSpot, S::OtherArm],
            Stage::Verify => &[S::CheckPlace],
            Stage::PerceptionMiss => &[S::LookAgain],
            Stage::Reach => &[S::Regrasp, S::ClearWay, S::LookAgain],
            Stage::Collision => &[S::Settle],
        },
        Cause::Capacity => &[S::OtherArm, S::YawWindow],
        Cause::Stopped => &[S::LookAgain, S::OtherArm],
        Cause::Missed | Cause::OffAim => &[S::Regrasp, S::LookAgain, S::RegraspDeeper],
        Cause::Slipped => &[S::RegraspDeeper, S::LookAgain],
        Cause::FixtureBlocked => &[S::LookAgain],
        Cause::Occupied(_) => &[S::ClearSpot, S::OtherSpot],
        Cause::NotVerified => &[S::CheckPlace, S::LookAgain],
        Cause::RoutineError | Cause::Unknown => &[S::Settle, S::LookAgain],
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
    /// Its tool yaw now, when the attempt reached a pre-grasp.
    pub arm_yaw: Option<Radians>,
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

/// What one step has tried, so that nothing is tried twice for the same class.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum TriedKey {
    /// A strategy for a class.
    Plain(Class, Strategy),
    /// A yaw window for a class, an arm and a yaw bucket ([`YAW_BUCKET`]).
    Yaw(Class, Arm, i64),
}

/// The memory of one step. Every counter and list is bounded; it changes only through [`plan`] (and
/// [`Memory::see_in_place`]).
#[derive(Debug, Clone)]
pub struct Memory {
    decisions: Limit<{ MAX_DECISIONS + 1 }>,
    tried: NoRepeat<TriedKey>,
    waited: bool,
    place_checked: bool,
    place_seen: bool,
    last_stage: Option<Stage>,
    yaw_windows: Bounded<(Arm, Radians), { 2 * MAX_YAW_WINDOWS }>,
    skip_positions: Bounded<u32, MAX_SKIPS>,
    grip_extra: Metres,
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
            yaw_windows: Bounded::default(),
            skip_positions: Bounded::default(),
            grip_extra: Metres::ZERO,
        }
    }
}

impl Memory {
    /// Decisions made in this step.
    #[must_use]
    pub const fn decisions(&self) -> u32 {
        self.decisions.count()
    }

    /// Yaw windows taken: (arm, the tool yaw whose approach failed).
    #[must_use]
    pub fn yaw_windows(&self) -> &[(Arm, Radians)] {
        self.yaw_windows.as_slice()
    }

    /// Fixed place positions skipped.
    #[must_use]
    pub fn skip_positions(&self) -> &[u32] {
        self.skip_positions.as_slice()
    }

    /// Grip depth added.
    #[must_use]
    pub const fn grip_extra(&self) -> Metres {
        self.grip_extra
    }

    /// A second view saw the item in its place (sphere routines: the next decision stops).
    #[must_use]
    pub const fn place_seen(&self) -> bool {
        self.place_seen
    }

    /// Records that a second view saw the item in its place.
    pub const fn see_in_place(&mut self) {
        self.place_seen = true;
    }

    /// Strategies tried.
    #[must_use]
    pub fn tried(&self) -> usize {
        self.tried.len()
    }
}

/// Why a give-up gives up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GiveUpWhy {
    /// The step's (or the run's) decision budget is used.
    Budget,
    /// A second view saw the item in its place.
    InPlace,
    /// Nothing is left to try for this failure.
    Exhausted,
}

/// The planner's answer: a strategy to try, or a give-up (a give-up carries no strategy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    /// Try a strategy (usable without the slower layer).
    Try {
        /// The strategy.
        strategy: Strategy,
        /// The failure class.
        class: Class,
    },
    /// Stop.
    GiveUp {
        /// The failure class.
        class: Class,
        /// Why.
        why: GiveUpWhy,
        /// Usable without the slower layer.
        confidence: Confidence,
    },
}

impl Plan {
    /// The reflex id (`generic:<stage>/<cause>:<strategy or give_up>`).
    #[must_use]
    pub fn reflex(&self) -> String {
        match self {
            Self::Try { strategy, class } => format!("generic:{}:{}", class.key(), strategy.as_str()),
            Self::GiveUp { class, .. } => format!("generic:{}:give_up", class.key()),
        }
    }

    /// The strategy (None: a give-up).
    #[must_use]
    pub const fn strategy(&self) -> Option<Strategy> {
        match self {
            Self::Try { strategy, .. } => Some(*strategy),
            Self::GiveUp { .. } => None,
        }
    }

    /// The failure class.
    #[must_use]
    pub const fn class(&self) -> Class {
        match self {
            Self::Try { class, .. } | Self::GiveUp { class, .. } => *class,
        }
    }

    /// Usable without the slower layer.
    #[must_use]
    pub const fn confidence(&self) -> Confidence {
        match self {
            Self::Try { .. } => Confidence::Confident,
            Self::GiveUp { confidence, .. } => *confidence,
        }
    }

    /// A give-up because a budget is used.
    #[must_use]
    pub const fn budget(class: Class) -> Self {
        Self::GiveUp {
            class,
            why: GiveUpWhy::Budget,
            confidence: Confidence::Unsure,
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
        S::LookAgain | S::Settle | S::Regrasp => true,
        S::WristLook => boxy || (sphere && x.arm.is_some()),
        S::YawWindow => {
            (boxy || sphere) && x.approached && x.arm.is_some() && x.arm_yaw.is_some() && yaw_room(m, x.arm)
        }
        S::OtherArm => (boxy || sphere) && x.arm.is_some(),
        S::RegraspDeeper | S::ClearWay => boxy,
        S::OtherSpot => (boxy && !x.has_positions) || sphere,
        S::ClearSpot => {
            let Cause::Occupied(occ) = f.cause else { return false };
            boxy && match occ {
                Occupancy::OtherPart | Occupancy::PositionTaken => true,
                Occupancy::Leftover => x.has_clear_region,
                Occupancy::NoPosition | Occupancy::NoSpot => false,
            }
        }
    }
}

fn yaw_room(m: &Memory, arm: Option<Arm>) -> bool {
    arm.is_some_and(|arm| m.yaw_windows().iter().filter(|(a, _)| *a == arm).count() < MAX_YAW_WINDOWS)
}

fn yaw_bucket(yaw: Radians) -> i64 {
    // |yaw / bucket| is far inside i64 for any finite yaw; a non-finite yaw has no window (applicable() needs one)
    let b = (yaw.degrees() / YAW_BUCKET.degrees()).round_ties_even();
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
    if let (S::YawWindow, Some(arm)) = (s, x.arm) {
        TriedKey::Yaw(f.class(), arm, yaw_bucket(x.arm_yaw.unwrap_or(Radians::ZERO)))
    } else {
        TriedKey::Plain(f.class(), s)
    }
}

/// The next strategy for a failure, or a give-up; updates the memory. Always answers, and gives up within
/// [`MAX_DECISIONS`] + 1 calls whatever the failures.
pub fn plan(failure: &Failure, facts: &Facts, mem: &mut Memory) -> Plan {
    let (f, x) = (failure, facts);
    let class = f.class();
    match mem.decisions.bump() {
        Tally::Reached(_) => return Plan::budget(class),
        Tally::Within(_) => {}
    }
    if mem.place_seen {
        mem.last_stage = Some(f.stage);
        return Plan::GiveUp {
            class,
            why: GiveUpWhy::InPlace,
            confidence: Confidence::Confident,
        };
    }
    let wait: &[Strategy] = if x.hand_recent { &[S::WaitClear] } else { &[] };
    let position_taken = matches!(f.cause, Cause::Occupied(Occupancy::PositionTaken));
    let mut chosen = None;
    for &s in wait.iter().chain(ladder(f)) {
        if !applicable(s, f, x, mem) {
            continue;
        }
        let repeat_ok = matches!(s, S::ClearSpot) && position_taken && mem.skip_positions.len() < MAX_SKIPS;
        match mem.tried.try_insert(tried_key(s, f, x)) {
            Ok(_) => {}
            Err(_) if repeat_ok => {}
            Err(_) => continue,
        }
        chosen = Some(s);
        break;
    }
    mem.last_stage = Some(f.stage);
    let Some(s) = chosen else {
        return Plan::GiveUp {
            class,
            why: GiveUpWhy::Exhausted,
            confidence: Confidence::Unsure,
        };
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
        S::ClearSpot if position_taken => {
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
        | S::Settle => {}
    }
    Plan::Try { strategy: s, class }
}
