//! What the end-to-end tests share: a routine that answers only through its bridge.
#![allow(dead_code, reason = "each test binary uses a part")]

use std::collections::BTreeMap;
use std::sync::Arc;

use jl_core::{
    Arm, CandidateFilters, CollisionSpec, GraspCandidate, Joints, Note, Plane, Points, Routine, RoutineError,
    RoutineReply, RoutineRequest, RoutineResult, SphereHit, SphereSearch, Station, StationId, Transform, Yaw,
};

/// Answers one bridge request.
pub(crate) type Handler = Box<dyn FnMut(&RoutineRequest) -> RoutineResult<RoutineReply> + Send>;

fn no<T>() -> RoutineResult<T> {
    Err(RoutineError("not available here".to_owned()))
}

/// A routine whose bridge answers through a handler; every other call fails. Records the requests' op names.
pub(crate) struct BridgeOnly {
    /// The answers.
    pub(crate) handler: Handler,
    /// The op names asked, in order.
    pub(crate) ops: Vec<String>,
}

impl std::fmt::Debug for BridgeOnly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BridgeOnly").field("ops", &self.ops.len()).finish_non_exhaustive()
    }
}

impl BridgeOnly {
    /// A routine answering with `handler`.
    pub(crate) fn new(handler: Handler) -> Self {
        Self { handler, ops: Vec::new() }
    }
}

/// The wire name of a request.
pub(crate) fn op_name(req: &RoutineRequest) -> String {
    serde_json::to_value(req)
        .ok()
        .and_then(|v| v.get("op").and_then(serde_json::Value::as_str).map(str::to_owned))
        .unwrap_or_default()
}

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
        (self.handler)(req)
    }
    fn install_filters(&mut self, _filters: Arc<dyn CandidateFilters<Self>>) -> RoutineResult<bool> {
        no()
    }
}

