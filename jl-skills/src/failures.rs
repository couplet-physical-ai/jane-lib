//! The failure taxonomy's causes and its one adapter: the routine's own failure text becomes a typed [`Failure`].
//!
//! This module is the only place in the library that reads failure text; everything after it matches on enums.

use jl_core::FailureMap;
use jl_core::FailureStage as Stage;
use serde::Serialize;

/// Why an attempt failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum Cause {
    /// The item was not seen where the routine looks.
    NotSeen,
    /// The item was seen only in part (something in front of it).
    PartlySeen,
    /// No collision-free plan.
    NoPath,
    /// No straight-line path.
    NoStraightLine,
    /// No inverse kinematics solution (no arm, no pose).
    NoIk,
    /// The plan started in collision.
    StartInCollision,
    /// The routine's capacity check refused the motion.
    Capacity,
    /// The motion was stopped (timeout, trip).
    Stopped,
    /// The fingers closed past the item.
    Missed,
    /// The item slipped out.
    Slipped,
    /// Centring on the item did not converge.
    OffAim,
    /// No grasp with the fingers clear of the fixture.
    FixtureBlocked,
    /// The place is taken.
    Occupied,
    /// The placement check did not see the item placed.
    NotVerified,
    /// The routine raised.
    RoutineError,
    /// Nothing known.
    Unknown,
}

impl Cause {
    /// A short stable name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotSeen => "not_seen",
            Self::PartlySeen => "partly_seen",
            Self::NoPath => "no_path",
            Self::NoStraightLine => "no_straight_line",
            Self::NoIk => "no_ik",
            Self::StartInCollision => "start_in_collision",
            Self::Capacity => "capacity",
            Self::Stopped => "stopped",
            Self::Missed => "missed",
            Self::Slipped => "slipped",
            Self::OffAim => "off_aim",
            Self::FixtureBlocked => "fixture_blocked",
            Self::Occupied => "occupied",
            Self::NotVerified => "not_verified",
            Self::RoutineError => "routine_error",
            Self::Unknown => "unknown",
        }
    }
}

/// What took the place, for [`Cause::Occupied`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum Occupancy {
    /// Something left in the place (to the task's clear region).
    Leftover,
    /// Another step's part (to its own place).
    OtherPart,
    /// The first of several positions is taken.
    PositionTaken,
    /// Every position is taken.
    NoPosition,
    /// No free spot in the place fixture.
    NoSpot,
}

/// A classified failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// The generic stage.
    pub stage: Stage,
    /// The cause.
    pub cause: Cause,
    /// What took the place (occupied only).
    pub occupancy: Option<Occupancy>,
    /// The motion's label, when the text names one.
    pub label: String,
    /// The id of a routine branch that was skipped, when the text carries one.
    pub branch: String,
    /// The attempt ended before any motion.
    pub instant: bool,
}

/// A failure class: what ladders and the memory are indexed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Class(pub Stage, pub Cause);

impl Class {
    /// `stage/cause`.
    #[must_use]
    pub fn key(self) -> String {
        format!("{}/{}", self.0.as_str(), self.1.as_str())
    }
}

impl Failure {
    /// Its class.
    #[must_use]
    pub const fn class(&self) -> Class {
        Class(self.stage, self.cause)
    }
}

const HEADS: [(&str, Cause); 4] = [
    ("no collision-free path (", Cause::NoPath),
    ("no straight-line path (", Cause::NoStraightLine),
    ("no collision-free ik (", Cause::NoIk),
    ("capacity check failed (", Cause::Capacity),
];

const PLAIN: &[(&str, Stage, Cause, Option<Occupancy>)] = &[
    ("only partly seen", Stage::PerceptionMiss, Cause::PartlySeen, None),
    ("found at the pick", Stage::PerceptionMiss, Cause::NotSeen, None),
    ("not seen at the pick", Stage::PerceptionMiss, Cause::NotSeen, None),
    ("not found at the pick", Stage::PerceptionMiss, Cause::NotSeen, None),
    ("fixture walls", Stage::Grasp, Cause::FixtureBlocked, None),
    ("no arm reaches", Stage::Reach, Cause::NoIk, None),
    ("pre-grasp unreachable", Stage::Approach, Cause::NoIk, None),
    ("grasp missed", Stage::Grasp, Cause::Missed, None),
    ("off the aim", Stage::Grasp, Cause::OffAim, None),
    ("nothing between the fingers", Stage::Lift, Cause::Slipped, None),
    ("slipped out", Stage::Lift, Cause::Slipped, None),
    ("no free spot", Stage::Place, Cause::Occupied, Some(Occupancy::NoSpot)),
    (
        "no free position",
        Stage::Place,
        Cause::Occupied,
        Some(Occupancy::NoPosition),
    ),
    (
        "first position is taken",
        Stage::Place,
        Cause::Occupied,
        Some(Occupancy::PositionTaken),
    ),
    (
        "place is not empty",
        Stage::Place,
        Cause::Occupied,
        Some(Occupancy::Leftover),
    ),
    (
        "taken by another part",
        Stage::Place,
        Cause::Occupied,
        Some(Occupancy::OtherPart),
    ),
    ("no collision-free release", Stage::Place, Cause::NoIk, None),
    ("placement not verified", Stage::Verify, Cause::NotVerified, None),
    ("cannot be slid aside", Stage::Reach, Cause::NoPath, None),
    ("push failed", Stage::Reach, Cause::NoPath, None),
    ("nowhere to set the front item down", Stage::Reach, Cause::NoPath, None),
    ("cannot be moved", Stage::Reach, Cause::NoPath, None),
    ("trajectory timeout", Stage::Collision, Cause::Stopped, None),
    (" trip", Stage::Collision, Cause::Stopped, None),
    ("raised", Stage::Collision, Cause::RoutineError, None),
];

const LABEL_STAGE: [(&str, Stage); 15] = [
    ("look", Stage::PerceptionMiss),
    ("push", Stage::Reach),
    ("down beside", Stage::Reach),
    ("pre-grasp", Stage::Approach),
    ("hover", Stage::Approach),
    ("centre", Stage::Approach),
    ("release", Stage::Place),
    ("pre-place", Stage::Place),
    ("retreat", Stage::Place),
    ("back to pick", Stage::Place),
    ("set down", Stage::Place),
    ("transport", Stage::Transport),
    ("lift", Stage::Lift),
    ("descend", Stage::Approach),
    ("park", Stage::Collision),
];

const CAPTION_STAGE: [(&str, Stage); 8] = [
    ("look", Stage::PerceptionMiss),
    ("observe", Stage::PerceptionMiss),
    ("grasp", Stage::Grasp),
    ("lift", Stage::Lift),
    ("transport", Stage::Transport),
    ("release", Stage::Place),
    ("place", Stage::Place),
    ("clear", Stage::Reach),
];

fn caption_stage(caption: &str, default: Stage) -> Stage {
    let cap = caption.to_ascii_lowercase();
    CAPTION_STAGE
        .iter()
        .find(|(w, _)| cap.contains(w))
        .map_or(default, |&(_, s)| s)
}

fn label_stage(label: &str, caption: &str) -> Stage {
    let lab = label.to_ascii_lowercase();
    LABEL_STAGE
        .iter()
        .find(|(w, _)| lab.contains(w))
        .map_or_else(|| caption_stage(caption, Stage::Collision), |&(_, s)| s)
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `<word>:<id>: rest` (a skipped routine branch's id before the routine's text) -> (id, rest); else ("", text).
#[must_use]
pub fn strip_branch(text: &str) -> (&str, &str) {
    let Some((head, tail)) = text.split_once(':') else {
        return ("", text);
    };
    if head.is_empty() || !head.chars().all(is_word) {
        return ("", text);
    }
    let Some((id, rest)) = tail.split_once(": ") else {
        return ("", text);
    };
    if id.is_empty() || !id.chars().all(|c| is_word(c) || c == '.' || c == ':') {
        return ("", text);
    }
    (id, rest)
}

/// The first head found -> (label, the rest up to the closing parenthesis (lowercased), cause).
fn labelled<'a>(text: &'a str, low: &'a str) -> Option<(&'a str, &'a str, Cause)> {
    for &(head, cause) in &HEADS {
        let Some(i) = low.find(head) else { continue };
        let j = i.checked_add(head.len())?;
        let after = text.get(j..)?;
        let k = after.find([':', ')']).unwrap_or(after.len());
        if k == 0 {
            continue;
        }
        let label = after.get(..k)?.trim();
        let rest = low.get(j.checked_add(k)?..)?;
        let rest = rest.find(')').and_then(|e| rest.get(..e)).unwrap_or(rest);
        return Some((label, rest, cause));
    }
    None
}

/// The routine's failure text (and its caption when the text names no stage) -> a [`Failure`]. Total: every text gets
/// a stage and a cause.
#[must_use]
pub fn classify(reason: &str, caption: &str, instant: bool) -> Failure {
    let (branch, text) = strip_branch(reason.trim());
    let low = text.to_ascii_lowercase();
    if let Some((label, rest, cause)) = labelled(text, &low) {
        let cause = match cause {
            Cause::NoPath if rest.starts_with(": start in collision") => Cause::StartInCollision,
            Cause::NoPath if rest.contains("ik failed") => Cause::NoIk,
            other @ (Cause::NotSeen
            | Cause::PartlySeen
            | Cause::NoPath
            | Cause::NoStraightLine
            | Cause::NoIk
            | Cause::StartInCollision
            | Cause::Capacity
            | Cause::Stopped
            | Cause::Missed
            | Cause::Slipped
            | Cause::OffAim
            | Cause::FixtureBlocked
            | Cause::Occupied
            | Cause::NotVerified
            | Cause::RoutineError
            | Cause::Unknown) => other,
        };
        return Failure {
            stage: label_stage(label, caption),
            cause,
            occupancy: None,
            label: label.to_owned(),
            branch: branch.to_owned(),
            instant,
        };
    }
    for &(sub, stage, cause, occupancy) in PLAIN {
        if low.contains(sub) {
            let stage = match cause {
                Cause::RoutineError | Cause::Stopped => caption_stage(caption, stage),
                Cause::NotSeen
                | Cause::PartlySeen
                | Cause::NoPath
                | Cause::NoStraightLine
                | Cause::NoIk
                | Cause::StartInCollision
                | Cause::Capacity
                | Cause::Missed
                | Cause::Slipped
                | Cause::OffAim
                | Cause::FixtureBlocked
                | Cause::Occupied
                | Cause::NotVerified
                | Cause::Unknown => stage,
            };
            return Failure {
                stage,
                cause,
                occupancy,
                label: String::new(),
                branch: branch.to_owned(),
                instant,
            };
        }
    }
    let default = if instant {
        Stage::PerceptionMiss
    } else {
        Stage::Collision
    };
    Failure {
        stage: caption_stage(caption, default),
        cause: Cause::Unknown,
        occupancy: None,
        label: String::new(),
        branch: branch.to_owned(),
        instant,
    }
}

/// The generic library's [`FailureMap`]: the text adapter above, with no caption.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextAdapter;

impl FailureMap for TextAdapter {
    type Kind = Class;

    fn classify(&self, reason: &str) -> Option<Class> {
        Some(classify(reason, "", false).class())
    }

    fn stage(&self, kind: Class) -> Stage {
        kind.0
    }
}
