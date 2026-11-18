//! What the robot's routine exposes to a library at run time: its notes, encoders, object model, stations, planners
//! (planning only, never motion), perception and candidate filters.
//!
//! The Python shim implements [`Routine`] over the live routine instance; [`Detached`] is the stand-in with no
//! robot behind it (every call fails, so code paths that need the robot take their failure branch). Values the routine
//! owns and a library only passes back (poses, the arm-choice arguments, height maps) are opaque associated types.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::bridge::{AskError, Request, RoutineReply, RoutineRequest};
use crate::geometry::{Joints, Plane, Points, Transform, Yaw};
use crate::obs::Note;
use crate::point::Arm;

/// A failed routine call (the routine's own error text).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct RoutineError(pub String);

/// Result of a routine call.
pub type RoutineResult<T> = Result<T, RoutineError>;

/// A station's name as the routine knows it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StationId(String);

impl StationId {
    /// A station id.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A taught station: a square search region on a work surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Station {
    /// Centre (world x, y).
    pub center_xy: [f64; 2],
    /// Half the square's side (m).
    pub half_size: f64,
    /// Work-surface height (m).
    pub surface_z: f64,
}

/// What the environment part of a collision check ignores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IgnoreEnv {
    /// As the routine's own check sets it.
    Inherit,
    /// The fingers may touch the environment.
    Fingers,
    /// The environment is ignored.
    All,
}

/// Extra spheres a collision check avoids.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DynamicSpec {
    /// As the routine's own check sets it.
    Inherit,
    /// None at all (removes the routine's own).
    Remove,
    /// These spheres (centre, radius).
    Spheres(Vec<([f64; 3], f64)>),
}

/// A collision check built on the routine's own one for an arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionSpec {
    /// Avoid the objects the routine knows of.
    pub avoid_objects: bool,
    /// Finger opening assumed by the check (m per finger).
    pub finger_opening: f64,
    /// Environment exemption.
    pub ignore_env: IgnoreEnv,
    /// Extra spheres.
    pub dynamic: DynamicSpec,
}

/// A grasp candidate: the routine's own pose value and its yaw.
#[derive(Debug, Clone)]
pub struct GraspCandidate<P> {
    /// The grasp pose (the routine's value).
    pub pose: P,
    /// Its yaw about world z.
    pub yaw: Yaw,
}

/// A grasp candidate a filter kept: its index in the routine's list and, when the filter changed it, the new pose.
#[derive(Debug, Clone)]
pub struct Kept<P> {
    /// Index into the routine's candidates.
    pub index: usize,
    /// The replacement pose (`None`: the routine's own).
    pub pose: Option<P>,
}

/// One object the routine's top look detected (for the observation filter).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// World centre.
    pub center: [f64; 3],
    /// The station the routine attributed it to.
    pub station: Option<String>,
}

/// Parameters of a known-radius sphere search in the routine's perception.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SphereSearch {
    /// Minimum inliers of a detection.
    pub min_inliers: u32,
    /// At most this many detections.
    pub max_spheres: u32,
    /// Hypotheses per round.
    pub iters: u32,
    /// Stream number of the search's random generator (the same stream gives the same draws).
    pub stream: u64,
}

/// A sphere the routine's perception found.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SphereHit {
    /// World centre.
    pub center: [f64; 3],
    /// The radius searched for.
    pub radius: f64,
    /// Inlier count.
    pub inliers: u64,
    /// Residual (m).
    pub rms: f64,
}

/// Filters a library installs on the routine's own candidate choices (arm, grasp poses, top-look detections).
///
/// The routine keeps calling its own methods; each one passes its result through these. Every method must be total: on
/// any doubt return the routine's own result unchanged.
pub trait CandidateFilters<R: Routine>: Send + Sync {
    /// The routine starts picking with `arm`.
    fn pick_begin(&self, arm: Option<Arm>);
    /// The routine finished (or abandoned) a pick.
    fn pick_end(&self);
    /// The routine chose `chosen` for a pick-and-place; returns the arm to use.
    fn choose_arm(&self, routine: &mut R, chosen: Option<Arm>, choice: &R::ArmChoice) -> Option<Arm>;
    /// The routine's grasp candidates; returns the ones to use (indices into `cands`, each with a replacement pose
    /// when the filter changed it), or `None` to use them all unchanged.
    fn grasp_candidates(&self, routine: &mut R, cands: &[GraspCandidate<R::Pose>]) -> Option<Vec<Kept<R::Pose>>>;
    /// The routine's top-look detections; returns the indices to keep, or `None` to keep them all.
    fn observe(&self, routine: &mut R, found: &[Detection]) -> Option<Vec<usize>>;
}

/// The routine as a library sees it. Every call may fail (the routine raised); a library treats a failure as "no
/// information" and keeps going.
pub trait Routine {
    /// The routine's pose value (passed back unchanged).
    type Pose: Clone;
    /// The arguments of the routine's arm choice (object, place spot, floor, height map).
    type ArmChoice;
    /// A station height map.
    type HeightMap;

    // ---------------------------------------------------------------- notes
    /// The routine's notes since the procedure started, oldest first.
    ///
    /// # Errors
    /// The routine raised.
    fn notes(&self) -> RoutineResult<Vec<Note>>;
    /// Writes a note into the routine's log.
    ///
    /// # Errors
    /// The routine raised.
    fn note(&mut self, event: &str, fields: serde_json::Map<String, serde_json::Value>) -> RoutineResult<()>;
    /// A warning for the robot's log (never fails).
    fn warn(&self, message: &str);

    // ---------------------------------------------------------------- robot state
    /// An arm's encoder readings now.
    ///
    /// # Errors
    /// The routine raised.
    fn joints(&mut self, arm: Arm) -> RoutineResult<Joints>;
    /// The tool-centre pose of an arm at `q` (forward kinematics).
    ///
    /// # Errors
    /// The routine raised.
    fn tcp_transform(&self, arm: Arm, q: &Joints) -> RoutineResult<Transform>;

    // ---------------------------------------------------------------- object model
    /// The radius of the object the routine handles (m).
    ///
    /// # Errors
    /// The routine raised.
    fn object_radius(&self) -> RoutineResult<f64>;
    /// Its mass (kg).
    ///
    /// # Errors
    /// The routine raised.
    fn object_mass(&self) -> RoutineResult<f64>;
    /// Sets the object model for the next attempts.
    ///
    /// # Errors
    /// The routine raised.
    fn set_object(&mut self, radius: f64, mass: f64) -> RoutineResult<()>;
    /// The gripper's largest opening per finger (m).
    ///
    /// # Errors
    /// The routine raised.
    fn gripper_max_opening(&self) -> RoutineResult<f64>;
    /// The fingertip clearance the routine keeps above a floor (m).
    ///
    /// # Errors
    /// The routine raised.
    fn tip_clearance(&self) -> RoutineResult<f64>;
    /// The highest point under the open fingers at a grasp (m).
    ///
    /// # Errors
    /// The routine raised.
    fn finger_top(&self, xy: [f64; 2], yaw: Yaw, opening: f64, hm: &Self::HeightMap) -> RoutineResult<f64>;

    // ---------------------------------------------------------------- stations and scene
    /// A station, if the routine has it.
    ///
    /// # Errors
    /// The routine raised.
    fn station(&self, id: &StationId) -> RoutineResult<Option<Station>>;
    /// Widens (or narrows) a station's square for the next attempts.
    ///
    /// # Errors
    /// The routine raised.
    fn set_station_half(&mut self, id: &StationId, half_size: f64) -> RoutineResult<()>;
    /// The supervisor's current look-wider region (first of its pair), if one is set.
    ///
    /// # Errors
    /// The routine raised.
    fn search_region(&self) -> RoutineResult<Option<Station>>;
    /// Sets the supervisor's look-wider region to the routine's current `pick` / `place` stations.
    ///
    /// # Errors
    /// The routine raised.
    fn set_search_region(&mut self, pick: &StationId, place: &StationId) -> RoutineResult<()>;
    /// The scene's height map of a station.
    ///
    /// # Errors
    /// The routine raised.
    fn scene_height_map(&self, id: &StationId) -> RoutineResult<Option<Self::HeightMap>>;
    /// The scene's floor height of a station.
    ///
    /// # Errors
    /// The routine raised.
    fn scene_floor_z(&self, id: &StationId) -> RoutineResult<Option<f64>>;
    /// The scene's support plane of a station.
    ///
    /// # Errors
    /// The routine raised.
    fn scene_plane(&self, id: &StationId) -> RoutineResult<Option<Plane>>;

    // ---------------------------------------------------------------- planning (no motion)
    /// The routine's grasp candidates for an object centre (through any installed filter).
    ///
    /// # Errors
    /// The routine raised.
    fn grasp_candidates(&mut self, center: [f64; 3]) -> RoutineResult<Vec<GraspCandidate<Self::Pose>>>;
    /// A pose translated in the world frame.
    ///
    /// # Errors
    /// The routine raised.
    fn translated(&self, pose: &Self::Pose, d: [f64; 3]) -> RoutineResult<Self::Pose>;
    /// The same grasp pose whose pre-grasp sits `height` above it (instead of the routine's own height).
    ///
    /// # Errors
    /// The routine raised.
    fn with_pre_height(&self, pose: &Self::Pose, height: f64) -> RoutineResult<Self::Pose>;
    /// Inverse kinematics with a collision check, starting from `near`.
    ///
    /// # Errors
    /// The routine raised.
    fn ik(&mut self, arm: Arm, pose: &Self::Pose, near: &Joints, col: &CollisionSpec) -> RoutineResult<Option<Joints>>;
    /// A straight-line Cartesian path from `start` to `target` in steps of `step` m, collision-checked.
    ///
    /// # Errors
    /// The routine raised.
    fn cartesian(
        &mut self,
        arm: Arm,
        start: &Joints,
        target: &Self::Pose,
        step: f64,
        col: &CollisionSpec,
    ) -> RoutineResult<Option<Vec<Joints>>>;
    /// The collision checker's clearance terms at `q` (m, by term name).
    ///
    /// # Errors
    /// The routine raised.
    fn clearance(&mut self, arm: Arm, q: &Joints, col: &CollisionSpec) -> RoutineResult<BTreeMap<String, f64>>;
    /// The arm's kinematic chain reaches `pose` starting from `near` (no collision check).
    ///
    /// # Errors
    /// The routine raised.
    fn reaches(&mut self, arm: Arm, pose: &Self::Pose, near: &Joints) -> RoutineResult<bool>;
    /// The object centre of an arm choice.
    ///
    /// # Errors
    /// The routine raised.
    fn choice_target(&self, choice: &Self::ArmChoice) -> RoutineResult<[f64; 3]>;
    /// The routine finds a release plan for the arm choice's place spot from the grasp configuration `q_grasp`.
    ///
    /// # Errors
    /// The routine raised.
    fn place_plan_exists(&mut self, arm: Arm, choice: &Self::ArmChoice, q_grasp: &Joints) -> RoutineResult<bool>;

    // ---------------------------------------------------------------- perception
    /// A fresh frame of a camera, deprojected to world points.
    ///
    /// # Errors
    /// The routine raised.
    fn look(&mut self, camera: &str) -> RoutineResult<Points>;
    /// The routine's horizontal-plane fit (RANSAC + least squares), drawing from generator stream `stream`.
    ///
    /// # Errors
    /// The routine raised.
    fn fit_plane(&self, points: &Points, stream: u64) -> RoutineResult<Option<Plane>>;
    /// The routine's known-radius sphere search.
    ///
    /// # Errors
    /// The routine raised.
    fn detect_spheres(
        &self,
        points: &Points,
        radius: f64,
        support: Option<&Plane>,
        search: SphereSearch,
    ) -> RoutineResult<Vec<SphereHit>>;
    /// `k` distinct indices out of `n`, drawn from the routine's generator stream `stream`.
    ///
    /// # Errors
    /// The routine raised.
    fn sample_indices(&self, n: usize, k: usize, stream: u64) -> RoutineResult<Vec<usize>>;

    // ---------------------------------------------------------------- the rest of the routine
    /// A routine capability outside the methods above (see [`crate::bridge`]).
    ///
    /// # Errors
    /// The routine raised, or it has no such capability.
    fn bridge(&mut self, req: &RoutineRequest) -> RoutineResult<RoutineReply>;

    /// A bridge request with its typed reply (see [`crate::bridge::Request`]).
    ///
    /// # Errors
    /// [`AskError::Routine`]: the routine raised or could not carry it out; [`AskError::UnexpectedReply`]: it
    /// answered with a reply of another kind.
    fn ask<Q: Request>(&mut self, q: Q) -> Result<Q::Reply, AskError>
    where
        Self: Sized,
    {
        let req: RoutineRequest = q.into();
        let op = req.op();
        let reply = self.bridge(&req).map_err(|error| AskError::Routine { op, error })?;
        let got = reply.kind();
        Q::reply(reply).ok_or(AskError::UnexpectedReply { op, got })
    }

    // ---------------------------------------------------------------- candidate filters
    /// Installs candidate filters on this routine instance. `Ok(false)`: the routine has no such choices to filter.
    ///
    /// # Errors
    /// The routine raised.
    fn install_filters(&mut self, filters: Arc<dyn CandidateFilters<Self>>) -> RoutineResult<bool>
    where
        Self: Sized;
}

/// A routine with no robot behind it: every call fails with "not attached" (replay, offline checks, benches).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Detached;

fn detached<T>() -> RoutineResult<T> {
    Err(RoutineError("no routine attached".to_owned()))
}

impl Routine for Detached {
    type Pose = ();
    type ArmChoice = ();
    type HeightMap = ();

    fn notes(&self) -> RoutineResult<Vec<Note>> {
        detached()
    }
    fn note(&mut self, _event: &str, _fields: serde_json::Map<String, serde_json::Value>) -> RoutineResult<()> {
        detached()
    }
    fn warn(&self, _message: &str) {}
    fn joints(&mut self, _arm: Arm) -> RoutineResult<Joints> {
        detached()
    }
    fn tcp_transform(&self, _arm: Arm, _q: &Joints) -> RoutineResult<Transform> {
        detached()
    }
    fn object_radius(&self) -> RoutineResult<f64> {
        detached()
    }
    fn object_mass(&self) -> RoutineResult<f64> {
        detached()
    }
    fn set_object(&mut self, _radius: f64, _mass: f64) -> RoutineResult<()> {
        detached()
    }
    fn gripper_max_opening(&self) -> RoutineResult<f64> {
        detached()
    }
    fn tip_clearance(&self) -> RoutineResult<f64> {
        detached()
    }
    fn finger_top(&self, _xy: [f64; 2], _yaw: Yaw, _opening: f64, _hm: &()) -> RoutineResult<f64> {
        detached()
    }
    fn station(&self, _id: &StationId) -> RoutineResult<Option<Station>> {
        detached()
    }
    fn set_station_half(&mut self, _id: &StationId, _half_size: f64) -> RoutineResult<()> {
        detached()
    }
    fn search_region(&self) -> RoutineResult<Option<Station>> {
        detached()
    }
    fn set_search_region(&mut self, _pick: &StationId, _place: &StationId) -> RoutineResult<()> {
        detached()
    }
    fn scene_height_map(&self, _id: &StationId) -> RoutineResult<Option<()>> {
        detached()
    }
    fn scene_floor_z(&self, _id: &StationId) -> RoutineResult<Option<f64>> {
        detached()
    }
    fn scene_plane(&self, _id: &StationId) -> RoutineResult<Option<Plane>> {
        detached()
    }
    fn grasp_candidates(&mut self, _center: [f64; 3]) -> RoutineResult<Vec<GraspCandidate<()>>> {
        detached()
    }
    fn translated(&self, _pose: &(), _d: [f64; 3]) -> RoutineResult<()> {
        detached()
    }
    fn with_pre_height(&self, _pose: &(), _height: f64) -> RoutineResult<()> {
        detached()
    }
    fn ik(&mut self, _arm: Arm, _pose: &(), _near: &Joints, _col: &CollisionSpec) -> RoutineResult<Option<Joints>> {
        detached()
    }
    fn cartesian(
        &mut self,
        _arm: Arm,
        _start: &Joints,
        _target: &(),
        _step: f64,
        _col: &CollisionSpec,
    ) -> RoutineResult<Option<Vec<Joints>>> {
        detached()
    }
    fn clearance(&mut self, _arm: Arm, _q: &Joints, _col: &CollisionSpec) -> RoutineResult<BTreeMap<String, f64>> {
        detached()
    }
    fn reaches(&mut self, _arm: Arm, _pose: &(), _near: &Joints) -> RoutineResult<bool> {
        detached()
    }
    fn choice_target(&self, _choice: &()) -> RoutineResult<[f64; 3]> {
        detached()
    }
    fn place_plan_exists(&mut self, _arm: Arm, _choice: &(), _q_grasp: &Joints) -> RoutineResult<bool> {
        detached()
    }
    fn look(&mut self, _camera: &str) -> RoutineResult<Points> {
        detached()
    }
    fn fit_plane(&self, _points: &Points, _stream: u64) -> RoutineResult<Option<Plane>> {
        detached()
    }
    fn detect_spheres(
        &self,
        _points: &Points,
        _radius: f64,
        _support: Option<&Plane>,
        _search: SphereSearch,
    ) -> RoutineResult<Vec<SphereHit>> {
        detached()
    }
    fn sample_indices(&self, _n: usize, _k: usize, _stream: u64) -> RoutineResult<Vec<usize>> {
        detached()
    }
    fn bridge(&mut self, _req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        detached()
    }
    fn install_filters(&mut self, _filters: Arc<dyn CandidateFilters<Self>>) -> RoutineResult<bool> {
        detached()
    }
}
