//! Typed answers to the five questions, and the recovery code a retry may carry.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::point::{Action, MonitorChoice};
use crate::prob::Prob;

/// What a recovery step reports back (kept in the attempt's record; free-form JSON).
pub type Report = serde_json::Value;

/// Recovery code: runs once, against the live routine.
///
/// It runs after the supervisor's back-off (or before it, as `pre`) and before the next attempt. It may plan, look, adjust the routine's parameters, or run the routine's own looking and
/// clearing primitives through its own planner and checks. Never direct motion.
pub struct Recovery<R>(Box<dyn FnOnce(&mut R) -> Report + Send>);

impl<R> Recovery<R> {
    /// Wraps a closure.
    pub fn new(f: impl FnOnce(&mut R) -> Report + Send + 'static) -> Self {
        Self(Box::new(f))
    }

    /// Runs it (consumes it: a recovery runs at most once).
    pub fn run(self, routine: &mut R) -> Report {
        (self.0)(routine)
    }
}

impl<R> fmt::Debug for Recovery<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Recovery(..)")
    }
}

/// Whether an answer may be used without asking the slower layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Confidence {
    /// Use it.
    Confident,
    /// Ask the slower layer when it is available; use it otherwise.
    Unsure,
}

impl Confidence {
    /// `true` for [`Confidence::Confident`].
    #[must_use]
    pub const fn is_confident(self) -> bool {
        match self {
            Self::Confident => true,
            Self::Unsure => false,
        }
    }

    /// From a flag.
    #[must_use]
    pub const fn from_flag(confident: bool) -> Self {
        if confident { Self::Confident } else { Self::Unsure }
    }
}

/// The id of the reflex that produced a decision (for the logs and the night's mining).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReflexId(String);

impl ReflexId {
    /// A reflex id.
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

/// The id of the rule that answered an inline check.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RuleId(String);

impl RuleId {
    /// A rule id.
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

/// The monitor's probabilities over its three choices.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MonitorProbs {
    /// Keep going.
    pub continue_: Prob,
    /// Pause.
    pub pause: Prob,
    /// Abort the stage.
    pub abort_stage: Prob,
}

impl MonitorProbs {
    /// The probability of one choice.
    #[must_use]
    pub const fn of(&self, c: MonitorChoice) -> Prob {
        match c {
            MonitorChoice::Continue => self.continue_,
            MonitorChoice::Pause => self.pause,
            MonitorChoice::AbortStage => self.abort_stage,
        }
    }
}

/// The monitor's answer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MonitorAnswer {
    /// Choice probabilities.
    pub probs: MonitorProbs,
    /// P(a person's hand is in the work area), when checked.
    pub hand: Option<Prob>,
    /// Usable without the slower layer.
    pub confident: bool,
}

/// The hold question's answer (is a hand still in the work area).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HoldAnswer {
    /// P(hand in the work area), when checked.
    pub hand: Option<Prob>,
    /// Usable without the slower layer.
    pub confident: bool,
}

/// An inline check's answer.
#[derive(Debug)]
pub struct AcceptAnswer<R> {
    /// Go on (true) or stop (false).
    pub go_on: bool,
    /// P(going on is right), when the rule states one.
    pub p: Option<Prob>,
    /// Usable without the slower layer.
    pub confidence: Confidence,
    /// The rule that answered.
    pub rule: RuleId,
    /// A corrective motion to run before going on (its result also gates going on).
    pub run: Option<Recovery<R>>,
}

/// The three kinds of retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RetryKind {
    /// Run the failed stage again.
    RetryStage,
    /// Release and grasp again.
    Regrasp,
    /// Look again and plan to what is observed now.
    ReplanToObserved,
}

impl RetryKind {
    /// The supervisor action.
    #[must_use]
    pub const fn action(self) -> Action {
        match self {
            Self::RetryStage => Action::RetryStage,
            Self::Regrasp => Action::Regrasp,
            Self::ReplanToObserved => Action::ReplanToObserved,
        }
    }
}

/// The step a decision takes. Only a retry can carry recovery code: a give-up or a wait has nothing to run, by
/// construction.
#[derive(Debug)]
pub enum Step<R> {
    /// Another attempt.
    Retry {
        /// Which retry.
        kind: RetryKind,
        /// Runs now, before the back-off.
        pre: Option<Recovery<R>>,
        /// Runs after the back-off, right before the next attempt.
        run: Option<Recovery<R>>,
        /// Skip the back-off (the arms stay where they are).
        keep_pose: bool,
    },
    /// Wait until the work area is clear.
    WaitClear,
    /// Stop.
    GiveUp,
}

/// A decision: the step, the reflex that chose it, and how sure it is.
#[derive(Debug)]
pub struct Decision<R> {
    step: Step<R>,
    reflex: ReflexId,
    confidence: Confidence,
    p: Option<Prob>,
}

impl<R> Decision<R> {
    /// Starts a retry decision (confident, no recovery code yet).
    #[must_use]
    pub const fn retry(kind: RetryKind, reflex: ReflexId) -> RetryDecision<R> {
        RetryDecision {
            kind,
            reflex,
            pre: None,
            run: None,
            keep_pose: false,
            confidence: Confidence::Confident,
            p: None,
        }
    }

    /// A give-up decision (confident).
    #[must_use]
    pub const fn give_up(reflex: ReflexId) -> GiveUpDecision {
        GiveUpDecision {
            reflex,
            confidence: Confidence::Confident,
        }
    }

    /// A wait-until-clear decision (confident).
    #[must_use]
    pub const fn wait_clear(reflex: ReflexId) -> WaitDecision {
        WaitDecision {
            reflex,
            confidence: Confidence::Confident,
        }
    }

    /// The supervisor action.
    #[must_use]
    pub const fn action(&self) -> Action {
        match &self.step {
            Step::Retry { kind, .. } => kind.action(),
            Step::WaitClear => Action::WaitClear,
            Step::GiveUp => Action::GiveUp,
        }
    }

    /// The reflex id.
    #[must_use]
    pub const fn reflex(&self) -> &ReflexId {
        &self.reflex
    }

    /// Confidence.
    #[must_use]
    pub const fn confidence(&self) -> Confidence {
        self.confidence
    }

    /// The stated probability, if any.
    #[must_use]
    pub const fn p(&self) -> Option<Prob> {
        self.p
    }

    /// The step (with any recovery code).
    #[must_use]
    pub const fn step(&self) -> &Step<R> {
        &self.step
    }

    /// Takes the decision apart (the shim hands the recovery code to the supervisor).
    #[must_use]
    pub fn into_parts(self) -> (Step<R>, ReflexId, Confidence, Option<Prob>) {
        (self.step, self.reflex, self.confidence, self.p)
    }
}

/// A retry decision under construction.
#[derive(Debug)]
pub struct RetryDecision<R> {
    kind: RetryKind,
    reflex: ReflexId,
    pre: Option<Recovery<R>>,
    run: Option<Recovery<R>>,
    keep_pose: bool,
    confidence: Confidence,
    p: Option<Prob>,
}

impl<R> RetryDecision<R> {
    /// Recovery code run after the back-off, before the next attempt.
    #[must_use]
    pub fn run(mut self, f: impl FnOnce(&mut R) -> Report + Send + 'static) -> Self {
        self.run = Some(Recovery::new(f));
        self
    }

    /// Recovery code run now, before the back-off.
    #[must_use]
    pub fn pre(mut self, f: impl FnOnce(&mut R) -> Report + Send + 'static) -> Self {
        self.pre = Some(Recovery::new(f));
        self
    }

    /// Skip the back-off.
    #[must_use]
    pub const fn keep_pose(mut self) -> Self {
        self.keep_pose = true;
        self
    }

    /// Mark it not confident.
    #[must_use]
    pub const fn unsure(mut self) -> Self {
        self.confidence = Confidence::Unsure;
        self
    }

    /// Set the confidence.
    #[must_use]
    pub const fn confidence(mut self, c: Confidence) -> Self {
        self.confidence = c;
        self
    }

    /// State a probability.
    #[must_use]
    pub const fn p(mut self, p: Prob) -> Self {
        self.p = Some(p);
        self
    }
}

impl<R> From<RetryDecision<R>> for Decision<R> {
    fn from(d: RetryDecision<R>) -> Self {
        Self {
            step: Step::Retry {
                kind: d.kind,
                pre: d.pre,
                run: d.run,
                keep_pose: d.keep_pose,
            },
            reflex: d.reflex,
            confidence: d.confidence,
            p: d.p,
        }
    }
}

/// A give-up decision under construction (it has no recovery code to attach).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GiveUpDecision {
    reflex: ReflexId,
    confidence: Confidence,
}

impl GiveUpDecision {
    /// A give-up decision (confident).
    #[must_use]
    pub const fn new(reflex: ReflexId) -> Self {
        Self {
            reflex,
            confidence: Confidence::Confident,
        }
    }

    /// Mark it not confident.
    #[must_use]
    pub const fn unsure(mut self) -> Self {
        self.confidence = Confidence::Unsure;
        self
    }
}

impl<R> From<GiveUpDecision> for Decision<R> {
    fn from(d: GiveUpDecision) -> Self {
        Self {
            step: Step::GiveUp,
            reflex: d.reflex,
            confidence: d.confidence,
            p: None,
        }
    }
}

/// A wait-until-clear decision under construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaitDecision {
    reflex: ReflexId,
    confidence: Confidence,
}

impl WaitDecision {
    /// A wait-until-clear decision (confident).
    #[must_use]
    pub const fn new(reflex: ReflexId) -> Self {
        Self {
            reflex,
            confidence: Confidence::Confident,
        }
    }

    /// Mark it not confident.
    #[must_use]
    pub const fn unsure(mut self) -> Self {
        self.confidence = Confidence::Unsure;
        self
    }
}

impl<R> From<WaitDecision> for Decision<R> {
    fn from(d: WaitDecision) -> Self {
        Self {
            step: Step::WaitClear,
            reflex: d.reflex,
            confidence: d.confidence,
            p: None,
        }
    }
}
