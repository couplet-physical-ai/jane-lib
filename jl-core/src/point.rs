//! Decision points: what the supervisor knows when it asks the library for the next step or an inline check.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ValueError;
use crate::obs::Observation;

/// The procedure the robot is running (its id as the work order names it).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskId(String);

impl TaskId {
    /// A task id.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The id text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// One of the robot's two arms. One spelling everywhere: the routine's name ([`Arm::as_str`]) is also the wire's
/// (`"left"`, `"right"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Arm {
    /// The left arm.
    Left,
    /// The right arm.
    Right,
}

impl Arm {
    /// Both arms, left first (the routine's enumeration order).
    pub const BOTH: [Self; 2] = [Self::Left, Self::Right];

    /// The other arm.
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    /// The routine's name for it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    /// From the routine's name.
    ///
    /// # Errors
    /// [`ValueError::Name`] for anything but `left` / `right`.
    pub fn parse(s: &str) -> Result<Self, ValueError> {
        match s {
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            other => Err(ValueError::Name(format!("arm {other:?}"))),
        }
    }
}

/// The next step after a failed attempt (the supervisor's typed action set).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    /// Run the failed stage again.
    RetryStage,
    /// Release and grasp again.
    Regrasp,
    /// Look again and plan to what is observed now.
    ReplanToObserved,
    /// Wait until the work area is clear, then go on.
    WaitClear,
    /// Stop this attempt sequence.
    GiveUp,
}

impl Action {
    /// The supervisor's wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RetryStage => "RETRY_STAGE",
            Self::Regrasp => "REGRASP",
            Self::ReplanToObserved => "REPLAN_TO_OBSERVED",
            Self::WaitClear => "WAIT_CLEAR",
            Self::GiveUp => "GIVE_UP",
        }
    }

    /// From the supervisor's wire name.
    ///
    /// # Errors
    /// [`ValueError::Name`] for an unknown name.
    pub fn parse(s: &str) -> Result<Self, ValueError> {
        match s {
            "RETRY_STAGE" => Ok(Self::RetryStage),
            "REGRASP" => Ok(Self::Regrasp),
            "REPLAN_TO_OBSERVED" => Ok(Self::ReplanToObserved),
            "WAIT_CLEAR" => Ok(Self::WaitClear),
            "GIVE_UP" => Ok(Self::GiveUp),
            other => Err(ValueError::Name(format!("action {other:?}"))),
        }
    }
}

/// The monitor's three choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MonitorChoice {
    /// Keep going.
    Continue,
    /// Pause (a person is in the work area).
    Pause,
    /// Abort the current stage.
    AbortStage,
}

impl MonitorChoice {
    /// All three, in the supervisor's order.
    pub const ALL: [Self; 3] = [Self::Continue, Self::Pause, Self::AbortStage];

    /// The supervisor's wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Continue => "CONTINUE",
            Self::Pause => "PAUSE",
            Self::AbortStage => "ABORT_STAGE",
        }
    }
}

/// The routine's verdict on the failed attempt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verdict {
    /// The arm the attempt used, when the routine names one.
    pub arm: Option<Arm>,
    /// The routine's own failure text, when the verdict carries one.
    pub reason: Option<String>,
    /// Every other field of the verdict, as the routine wrote it.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The attempt that just failed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
    /// Attempt number (1-based), when the supervisor gave one.
    pub n: Option<std::num::NonZeroU32>,
    /// The routine's own failure text.
    pub reason: String,
    /// The routine's challenge branches that were skipped during the attempt and would have run (their ids).
    pub skipped_branches: Vec<String>,
    /// Every other field, as the supervisor recorded it.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One earlier attempt of the same sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptRecord {
    /// Attempt number.
    pub attempt: u32,
    /// It succeeded.
    pub ok: bool,
    /// The routine's failure text (the supervisor keeps 120 characters).
    pub reason: String,
    /// The step chosen after it, when one was.
    pub next: Option<Action>,
}

/// A decision point: a failed attempt and what is observed now.
#[derive(Debug, Clone, Default)]
pub struct DecisionPoint<'a> {
    /// The procedure.
    pub task: Option<TaskId>,
    /// The routine's verdict.
    pub verdict: Verdict,
    /// The failed attempt.
    pub attempt: Attempt,
    /// The earlier attempts, oldest first.
    pub history: Vec<AttemptRecord>,
    /// Frames, sensors and caption now.
    pub obs: Observation<'a>,
}

impl DecisionPoint<'_> {
    /// The failure text a library reads: the attempt's own, else the verdict's, else empty.
    #[must_use]
    pub fn failure_text(&self) -> &str {
        if self.attempt.reason.is_empty() {
            self.verdict.reason.as_deref().unwrap_or("")
        } else {
            &self.attempt.reason
        }
    }
}

/// The id of an inline check the routine asks about (the routine names its own checks).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CheckId(String);

impl CheckId {
    /// A check id.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The id text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// An inline check: the routine measured something and asks whether to go on.
#[derive(Debug, Clone)]
pub struct AcceptQuery<'a> {
    /// Which check.
    pub check: CheckId,
    /// The routine's own text for it (what it measured).
    pub reason: String,
    /// Frames, sensors (the check's own readings merged in) and caption.
    pub obs: Observation<'a>,
}
