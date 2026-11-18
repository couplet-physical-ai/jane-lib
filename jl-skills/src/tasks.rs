//! What a task module may declare: only what is specific to one task. A task without a module gets the generic
//! library as it is.

/// An inline-check rule's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckRule {
    /// Go on (true) or stop.
    pub go_on: bool,
    /// P(going on is right).
    pub p: f64,
    /// Usable without the slower layer.
    pub confident: bool,
    /// The rule's id.
    pub rule: String,
}

/// A task module.
pub trait TaskModule: Send + Sync + std::fmt::Debug {
    /// The task id it serves.
    fn task(&self) -> &str;

    /// The band a sphere's measured radius may lie in, given the routine's radius `r0` (None: the generic band).
    fn radius_band(&self, r0: f64) -> Option<(f64, f64)> {
        let _ = r0;
        None
    }

    /// An inline check of this task (`check` = the check's id, `reason` = the routine's text); None: no rule.
    fn accept(&self, check: &str, reason: &str) -> Option<CheckRule> {
        let _ = (check, reason);
        None
    }
}
