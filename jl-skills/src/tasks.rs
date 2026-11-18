//! What a task module may declare: only what is specific to one task. A task without a module gets the generic
//! library as it is.

use jl_core::{CheckId, Confidence, Metres, Prob, RuleId, TaskId};

/// An inline-check rule's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckRule {
    /// Go on (true) or stop.
    pub go_on: bool,
    /// P(going on is right).
    pub p: Prob,
    /// Usable without the slower layer.
    pub confidence: Confidence,
    /// The rule's id.
    pub rule: RuleId,
}

/// A task module.
pub trait TaskModule: Send + Sync + std::fmt::Debug {
    /// The task id it serves.
    fn task(&self) -> TaskId;

    /// The band a sphere's measured radius may lie in, given the routine's radius (None: the generic band).
    fn radius_band(&self, _r0: Metres) -> Option<(Metres, Metres)> {
        None
    }

    /// An inline check of this task (`check` = the check's id, `reason` = the routine's text); None: no rule.
    fn accept(&self, _check: &CheckId, _reason: &str) -> Option<CheckRule> {
        None
    }
}
