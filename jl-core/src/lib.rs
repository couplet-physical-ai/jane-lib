//! `jl-core`: the typed decision points of the bench library.
//!
//! The robot's supervisor asks its fast layer (the library) five kinds of question. This crate gives each one a
//! type, so a library is a Rust value whose answers cannot be malformed:
//!
//! | hook | input | answer |
//! |---|---|---|
//! | [`Library::monitor`] | [`Observation`] | [`MonitorAnswer`] (continue / pause / abort probabilities, hand) |
//! | [`Library::hold`] | [`Observation`] | [`HoldAnswer`] (is a hand still in the work area) |
//! | [`Library::accept`] | [`AcceptQuery`] | [`AcceptAnswer`] (go on or stop after an inline check) |
//! | [`Library::decide`] | [`DecisionPoint`] | [`Decision`] (the next step after a failed attempt) |
//! | [`Library::default_decide`] | [`DecisionPoint`] | [`Decision`] (what to do when nothing else answers) |
//!
//! `None` from a hook means "no answer": the supervisor then asks its slower layer, or falls back to the routine's
//! own behaviour.
//!
//! What the crate guarantees by construction:
//! - probabilities are finite and inside `[0, 1]` ([`Prob`]);
//! - a give-up cannot carry recovery code, only a retry can ([`Decision`], [`Step`]);
//! - counters saturate instead of overflowing and report when their limit is reached ([`bounded`]), and lists that
//!   cross the wire hold at most their bound ([`bounded::Bounded`], e.g. [`SkipPositions`]);
//! - region keys, step indices and place-position indices are types of their own ([`RegionKey`], [`StepIndex`],
//!   [`PositionIndex`]; plain strings and integers on the wire);
//! - a retry key can be tried once only ([`bounded::NoRepeat`]);
//! - a bridge request is paired with its reply type, and a reply of another kind is one error ([`Request`],
//!   [`Routine::ask`]);
//! - lengths, angles and times are [`Metres`], [`Radians`] and [`Seconds`] (a bare `f64` only on the wire);
//! - the errors a library handled are counted by [`ErrorKind`] ([`Library::take_errors`]);
//! - the failure taxonomy is one exhaustive enum ([`FailureStage`]); string matching on failure text belongs in one
//!   place per library (`jl_skills::failures`, `jl_r1::cluster`).
//!
//! The [`Routine`] trait is what the robot's routine exposes to a library at run time: typed requests and their
//! replies ([`bridge`]), and the wrist force reading and force moves ([`touch`], [`Routine::touch`]). The Python
//! shim (`jl-py`) implements it over the live routine; no library code touches Python.
#![forbid(unsafe_code)]

pub mod answer;
pub mod bounded;
pub mod bridge;
pub mod errors;
pub mod failure;
pub mod geometry;
pub mod library;
pub mod obs;
pub mod point;
pub mod prob;
pub mod routine;
pub mod touch;
pub mod units;

pub use answer::{
    AcceptAnswer, AcceptVerdict, Confidence, Decision, GiveUpDecision, Goal, HoldAnswer, MonitorAnswer, MonitorProbs,
    Recovery, ReflexId, Report, RetryDecision, RetryKind, RuleId, Skill, SkillDecision, Step, WaitDecision,
};
pub use bridge::{
    ArmPose, AskError, AskLook, AttemptFacts, BoxItem, CameraPoints, Describe, Description, Disc, FilterSet, ItemHint,
    Items, LOOK_TEXT_MAX, LastAttempt, Leftover, Look, LookAnswer, LookBehind, LookChoice, LookError, LookQuestion,
    LookText, MAX_SKIP_POSITIONS, MarkSearchRegion, MarkStepDone, MoveAside, ObjectModel, Occupant, PlaceLeftover,
    PlaceOccupant, PointCloud, PositionIndex, PushAside, Region, RegionKey, Relocate, Request, RoutineFamily,
    RoutineReply, RoutineRequest, SetFilters, SetGripDepth, SetObject, SetRegionHalf, SkipPositions, Square, StepIndex,
    StepInfo, StepOutcome, ToolPose, Verified, VerifyPlace, WristLook, YawWindow, Zone,
};
pub use errors::{ErrorCounts, ErrorKind};
pub use failure::FailureStage;
pub use geometry::{Joints, Plane, Points, PointsWireError, Transform, Yaw};
pub use library::{HookResult, Library, LibraryError};
pub use obs::Caption;
pub use obs::{ArmSensors, CameraId, Channels, Frame, Frames, Note, Observation, SensorValue, Sensors};
pub use point::{
    AcceptQuery, Action, Arm, Attempt, AttemptRecord, CheckId, DecisionPoint, MonitorChoice, TaskId, Verdict,
};
pub use prob::{Band, Prob};
pub use routine::{Detached, Routine, RoutineError, RoutineResult, StationId};
pub use touch::{
    ContactMove, MoveUntilContact, PressAndSlide, SlideMove, SpiralMove, SpiralSearch, TouchAsk, TouchReply,
    TouchRequest, WristForce, WristLoad, WristReading, WristZeroed, ZeroWrist,
};
pub use units::{Metres, Radians, Seconds};

/// A value outside the domain of a jl-core newtype (a probability outside `[0, 1]`, a frame whose pixel count does not
/// match its shape, an unknown action name).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ValueError {
    /// A probability that is not finite or not inside `[0, 1]`.
    #[error("not a probability: {0}")]
    Prob(String),
    /// A band whose low edge is above its high edge.
    #[error("band low edge above high edge: {0}")]
    Band(String),
    /// A frame whose buffer does not hold height x width x channels bytes.
    #[error("frame shape {0}")]
    FrameShape(String),
    /// Probabilities over all choices that do not sum to 1 (their sum).
    #[error("not a distribution: sums to {0}")]
    Distribution(String),
    /// An action, choice or arm name that is not one of the known ones.
    #[error("unknown name: {0}")]
    Name(String),
}
