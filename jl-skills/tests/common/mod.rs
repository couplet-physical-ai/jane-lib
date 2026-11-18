//! What the end-to-end tests share: a routine that answers only through its bridge.
#![allow(dead_code, reason = "each test binary uses a part")]

use std::collections::BTreeMap;
use std::sync::Arc;

use jl_core::{
    Arm, AttemptFacts, Band, CandidateFilters, CollisionSpec, Frame, GraspCandidate, Joints, Note, Plane, Points, Prob,
    Routine, RoutineError, RoutineReply, RoutineRequest, RoutineResult, SphereHit, SphereSearch, Station, StationId,
    Transform, Yaw,
};
use jl_skills::checker::CheckerError;
use jl_skills::library::HandModel;

/// Answers one bridge request.
pub(crate) type Handler = Box<dyn FnMut(&RoutineRequest) -> RoutineResult<RoutineReply> + Send>;

fn no<T>() -> RoutineResult<T> {
    Err(RoutineError("not available here".to_owned()))
}

/// A routine whose bridge answers through a handler; every other call fails. Records the requests' op names, and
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
    type Pose = ();
    type ArmChoice = ();
    type HeightMap = ();

    fn notes(&self) -> RoutineResult<Vec<Note>> {
        no()
    }
    fn note(&mut self, _event: &str, _fields: serde_json::Map<String, serde_json::Value>) -> RoutineResult<()> {
        no()
    }
    fn warn(&self, _message: &str) {}
    fn joints(&mut self, _arm: Arm) -> RoutineResult<Joints> {
        no()
    }
    fn tcp_transform(&self, _arm: Arm, _q: &Joints) -> RoutineResult<Transform> {
        no()
    }
    fn object_radius(&self) -> RoutineResult<f64> {
        no()
    }
    fn object_mass(&self) -> RoutineResult<f64> {
        no()
    }
    fn set_object(&mut self, _radius: f64, _mass: f64) -> RoutineResult<()> {
        no()
    }
    fn gripper_max_opening(&self) -> RoutineResult<f64> {
        no()
    }
    fn tip_clearance(&self) -> RoutineResult<f64> {
        no()
    }
    fn finger_top(&self, _xy: [f64; 2], _yaw: Yaw, _opening: f64, _hm: &()) -> RoutineResult<f64> {
        no()
    }
    fn station(&self, _id: &StationId) -> RoutineResult<Option<Station>> {
        no()
    }
    fn set_station_half(&mut self, _id: &StationId, _half_size: f64) -> RoutineResult<()> {
        no()
    }
    fn search_region(&self) -> RoutineResult<Option<Station>> {
        no()
    }
    fn set_search_region(&mut self, _pick: &StationId, _place: &StationId) -> RoutineResult<()> {
        no()
    }
    fn scene_height_map(&self, _id: &StationId) -> RoutineResult<Option<()>> {
        no()
    }
    fn scene_floor_z(&self, _id: &StationId) -> RoutineResult<Option<f64>> {
        no()
    }
    fn scene_plane(&self, _id: &StationId) -> RoutineResult<Option<Plane>> {
        no()
    }
    fn grasp_candidates(&mut self, _center: [f64; 3]) -> RoutineResult<Vec<GraspCandidate<()>>> {
        no()
    }
    fn translated(&self, _pose: &(), _d: [f64; 3]) -> RoutineResult<()> {
        no()
    }
    fn with_pre_height(&self, _pose: &(), _height: f64) -> RoutineResult<()> {
        no()
    }
    fn ik(&mut self, _arm: Arm, _pose: &(), _near: &Joints, _col: &CollisionSpec) -> RoutineResult<Option<Joints>> {
        no()
    }
    fn cartesian(
        &mut self,
        _arm: Arm,
        _start: &Joints,
        _target: &(),
        _step: f64,
        _col: &CollisionSpec,
    ) -> RoutineResult<Option<Vec<Joints>>> {
        no()
    }
    fn clearance(&mut self, _arm: Arm, _q: &Joints, _col: &CollisionSpec) -> RoutineResult<BTreeMap<String, f64>> {
        no()
    }
    fn reaches(&mut self, _arm: Arm, _pose: &(), _near: &Joints) -> RoutineResult<bool> {
        no()
    }
    fn choice_target(&self, _choice: &()) -> RoutineResult<[f64; 3]> {
        no()
    }
    fn place_plan_exists(&mut self, _arm: Arm, _choice: &(), _q_grasp: &Joints) -> RoutineResult<bool> {
        no()
    }
    fn look(&mut self, _camera: &str) -> RoutineResult<Points> {
        no()
    }
    fn fit_plane(&self, _points: &Points, _stream: u64) -> RoutineResult<Option<Plane>> {
        no()
    }
    fn detect_spheres(
        &self,
        _points: &Points,
        _radius: f64,
        _support: Option<&Plane>,
        _search: SphereSearch,
    ) -> RoutineResult<Vec<SphereHit>> {
        no()
    }
    fn sample_indices(&self, _n: usize, _k: usize, _stream: u64) -> RoutineResult<Vec<usize>> {
        no()
    }
    fn bridge(&mut self, req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        self.ops.push(op_name(req));
        let r = (self.handler)(req);
        if r.is_err() {
            self.failed = self.failed.saturating_add(1);
        }
        r
    }
    fn install_filters(&mut self, _filters: Arc<dyn CandidateFilters<Self>>) -> RoutineResult<bool> {
        no()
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
