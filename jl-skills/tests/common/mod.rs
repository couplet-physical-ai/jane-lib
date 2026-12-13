//! What the end-to-end tests share: a routine that answers only through its bridge.
#![allow(dead_code, reason = "each test binary uses a part")]

use jl_core::{
    Arm, AttemptFacts, Band, Frame, Note, Prob, Routine, RoutineError, RoutineReply, RoutineRequest, RoutineResult,
};
use jl_skills::checker::CheckerError;
use jl_skills::library::HandModel;

/// Answers one bridge request.
pub(crate) type Handler = Box<dyn FnMut(&RoutineRequest) -> RoutineResult<RoutineReply> + Send>;

fn no<T>() -> RoutineResult<T> {
    Err(RoutineError::Unsupported("not available here".to_owned()))
}

/// A routine that answers through a handler (the request protocol is all a routine is to the generic library). Records the requests' op names, and
/// counts the bridge calls that failed (what the shim counts as `bridge` errors on the robot).
pub(crate) struct BridgeOnly {
    /// The answers.
    pub(crate) handler: Handler,
    /// The op names asked, in order.
    pub(crate) ops: Vec<String>,
    /// Bridge calls that failed.
    pub(crate) failed: u32,
}

impl std::fmt::Debug for BridgeOnly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BridgeOnly")
            .field("ops", &self.ops.len())
            .finish_non_exhaustive()
    }
}

impl BridgeOnly {
    /// A routine answering with `handler`.
    pub(crate) fn new(handler: Handler) -> Self {
        Self {
            handler,
            ops: Vec::new(),
            failed: 0,
        }
    }
}

/// The wire name of a request.
pub(crate) fn op_name(req: &RoutineRequest) -> String {
    req.op().to_owned()
}

/// The routine's note events the bridge reads for [`AttemptFacts`] (as `python/bridge.py` does).
const NOTE_EVENTS: [&str; 5] = ["plan_task", "plan", "linear", "plan_failed", "linear_failed"];

impl Routine for BridgeOnly {
    fn bridge(&mut self, req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        self.ops.push(op_name(req));
        let r = (self.handler)(req);
        if r.is_err() {
            self.failed = self.failed.saturating_add(1);
        }
        r
    }
}

/// What recorded notes say of the last attempt, the way `python/bridge.py`'s `last_attempt` reads them.
pub(crate) fn attempt_facts(notes: &[Note]) -> AttemptFacts {
    let ev: Vec<&Note> = notes
        .iter()
        .filter(|n| NOTE_EVENTS.contains(&n.event.as_str()))
        .collect();
    let k0 = ev.iter().rposition(|n| n.event == "plan_task").unwrap_or(0);
    let (mut arm, mut approached) = (None, false);
    for n in ev.iter().skip(k0) {
        if let Some(a) = n.text("side").and_then(|s| Arm::parse(s).ok()) {
            arm = Some(a);
        }
        if (n.event == "plan" || n.event == "plan_failed") && n.text("label").is_some_and(|l| l.contains("pre-grasp")) {
            approached = true;
        }
    }
    AttemptFacts { arm, approached }
}

/// A hand model that answers from a script, one answer per call (the last one repeats); `None` is a non-finite
/// checker output. Its band is [0.05, 0.95).
#[derive(Debug, Clone)]
pub(crate) struct ScriptedHand {
    /// The answers.
    pub(crate) script: Vec<Option<f64>>,
    /// Calls so far.
    pub(crate) calls: usize,
    band: Band,
}

impl ScriptedHand {
    /// A hand model answering `script`.
    pub(crate) fn new(script: Vec<Option<f64>>) -> Result<Self, String> {
        let p = |v: f64| Prob::new(v).map_err(|e| e.to_string());
        let band = Band::new(p(0.05)?, p(0.95)?).map_err(|e| e.to_string())?;
        Ok(Self { script, calls: 0, band })
    }

    /// A hand model that is never asked (decision tests).
    pub(crate) fn none() -> Result<Self, String> {
        Self::new(Vec::new())
    }
}

impl HandModel for ScriptedHand {
    fn p_hand(&mut self, _frame: &Frame<'_>) -> Result<Prob, CheckerError> {
        let k = self.calls.min(self.script.len().saturating_sub(1));
        self.calls = self.calls.saturating_add(1);
        let raw = self.script.get(k).copied().flatten().unwrap_or(f64::NAN);
        Prob::new(raw).map_err(|_| CheckerError::NonFinite(f32::NAN))
    }

    fn band(&self) -> Band {
        self.band
    }
}
