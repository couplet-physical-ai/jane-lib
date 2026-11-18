//! The library: the five hooks the supervisor calls.

use std::collections::BTreeMap;

use crate::answer::{AcceptAnswer, Decision, GiveUpDecision, HoldAnswer, MonitorAnswer, ReflexId};
use crate::errors::ErrorKind;
use crate::obs::Observation;
use crate::point::{AcceptQuery, DecisionPoint};
use crate::routine::Routine;

/// A hook could not answer (a model failed to load, the checker failed, an input was malformed).
///
/// The shim gives the supervisor no answer for it (never a hold, never a confident clear) and counts it by its
/// [`ErrorKind`] (`Library.take_errors()`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{kind}: {text}")]
pub struct LibraryError {
    /// What went wrong (the counted kind).
    pub kind: ErrorKind,
    /// The detail, for the log.
    pub text: String,
}

impl LibraryError {
    /// An error of `kind`.
    #[must_use]
    pub fn new(kind: ErrorKind, text: impl Into<String>) -> Self {
        Self {
            kind,
            text: text.into(),
        }
    }
}

impl From<crate::bridge::AskError> for LibraryError {
    fn from(e: crate::bridge::AskError) -> Self {
        Self::new(e.kind(), e.to_string())
    }
}

impl From<crate::routine::RoutineError> for LibraryError {
    fn from(e: crate::routine::RoutineError) -> Self {
        Self::new(ErrorKind::Bridge, e.to_string())
    }
}

/// Result of a hook: `Ok(None)` is "no answer".
pub type HookResult<T> = Result<Option<T>, LibraryError>;

/// The bench library. One instance lives for one procedure run (it may keep state across its decision points);
/// `R` is the routine it can consult and adjust.
pub trait Library<R: Routine> {
    /// The library version the supervisor reports.
    fn version(&self) -> &str;

    /// The monitor question: keep going, pause or abort, and is a hand in the work area.
    ///
    /// # Errors
    /// The hook could not answer (treated as no answer).
    fn monitor(&mut self, obs: &Observation<'_>) -> HookResult<MonitorAnswer>;

    /// The hold question while waiting: is a hand still in the work area. By default the monitor's hand answer.
    ///
    /// # Errors
    /// The hook could not answer (treated as no answer).
    fn hold(&mut self, obs: &Observation<'_>) -> HookResult<HoldAnswer> {
        Ok(self.monitor(obs)?.map(|m| HoldAnswer {
            hand: m.hand,
            confident: m.confident,
        }))
    }

    /// An inline check: go on or stop.
    ///
    /// # Errors
    /// The hook could not answer (treated as no answer).
    fn accept(&mut self, query: &AcceptQuery<'_>, routine: &mut R) -> HookResult<AcceptAnswer<R>>;

    /// A decision point: the next step after a failed attempt.
    ///
    /// # Errors
    /// The hook could not answer (treated as no answer).
    fn decide(&mut self, point: &DecisionPoint<'_>, routine: &mut R) -> HookResult<Decision<R>>;

    /// The errors the library handled since the last call, counted by kind (a hook that met one still answered:
    /// none, or a degraded decision); the counters start over. By default none.
    fn take_errors(&mut self) -> BTreeMap<ErrorKind, u32> {
        BTreeMap::new()
    }

    /// The step when nothing answered and no slower layer is available. By default the routine's own behaviour:
    /// give up.
    fn default_decide(&mut self, point: &DecisionPoint<'_>, routine: &mut R) -> Decision<R> {
        let _ = (point, routine);
        GiveUpDecision::new(ReflexId::new("default:give_up")).into()
    }
}
