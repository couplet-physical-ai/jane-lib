//! [`PyRoutine`]: jl-core's [`Routine`] over the live supervisor (`sup`) and its routine instance (`sup.stask`).

use std::collections::BTreeMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use jl_core::{
    Arm, ErrorCounts, ErrorKind, Joints, Note, Plane, Points, Routine, RoutineError, RoutineReply, RoutineRequest,
    RoutineResult, StationId, TouchReply, TouchRequest, Transform, Yaw,
};
use jl_r1::{
    CandidateFilters, CollisionSpec, Detection, DynamicSpec, GraspCandidate, IgnoreEnv, SphereHit, SphereSearch,
    Station, TransferRoutine,
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::conv;

/// The routine as the library sees it: the supervisor, lazily its routine instance, and the bridge adapter
/// (`handle(sup, request_json) -> reply_json`) for capabilities outside the typed methods.
///
/// The bridge wire (the FFI contract): a request is jl-core's `RoutineRequest` as JSON (`{"op": ..., fields}`), a
/// reply its `RoutineReply` (`{"kind": ..., fields}`), or `{"kind": "error", "reason": text}` for a routine that
/// raised (read as a `RoutineError` with that text). A point cloud (`points`) may be a list of `[x, y, z]` or packed
/// as `{"f32le": "<base64>"}`: standard base64 (padded) over little-endian `f32` x, y, z triples; a malformed pack
/// (bad base64, a length that is not a whole number of points, a coordinate that is not finite) is refused with
/// jl-core's `PointsWireError`, never read as an empty cloud.
#[derive(Debug)]
pub struct PyRoutine {
    sup: Py<PyAny>,
    link: Link,
}

/// Error counts shared by a library object, its routine views and its recovery code.
pub(crate) type Counts = Arc<Mutex<ErrorCounts>>;

/// What a library object hands its routine views and recovery code: the routine adapter (`bridge.py`, for the
/// generic library) and the shared error counts.
#[derive(Debug)]
pub struct Link {
    pub(crate) bridge: Option<Py<PyAny>>,
    pub(crate) errors: Counts,
}

impl Link {
    /// A link with no counts yet.
    #[must_use]
    pub fn new(bridge: Option<Py<PyAny>>) -> Self {
        Self {
            bridge,
            errors: Arc::default(),
        }
    }

    /// The same link (the same counts).
    #[must_use]
    pub fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            bridge: self.bridge.as_ref().map(|b| b.clone_ref(py)),
            errors: Arc::clone(&self.errors),
        }
    }

    /// Counts one error.
    pub fn count(&self, kind: ErrorKind) {
        self.errors.lock().unwrap_or_else(PoisonError::into_inner).count(kind);
    }
}

/// A routine-owned Python value a library passes back unchanged (a pose, a height map).
#[derive(Debug)]
pub struct PyObj(pub Py<PyAny>);

impl Clone for PyObj {
    fn clone(&self) -> Self {
        Python::attach(|py| Self(self.0.clone_ref(py)))
    }
}

impl PyObj {
    #[must_use]
    pub(crate) fn bind<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        self.0.bind(py)
    }
}

/// The routine's arm-choice arguments, kept as the routine passed them.
#[derive(Debug)]
pub struct PyArmChoice {
    object: Py<PyAny>,
    spot: Py<PyAny>,
    floor_z: Py<PyAny>,
    hmap: Py<PyAny>,
}

fn err(e: &PyErr) -> RoutineError {
    Python::attach(|py| RoutineError::Raised(e.value(py).repr().map_or_else(|_| e.to_string(), |r| r.to_string())))
}

fn helpers(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    static MODULE: OnceLock<Py<PyModule>> = OnceLock::new();
    if let Some(m) = MODULE.get() {
        return Ok(m.bind(py).clone());
    }
    let code =
        CString::new(include_str!("helpers.py")).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let m = PyModule::from_code(py, &code, c"jane_lib_helpers.py", c"jane_lib_helpers")?;
    let _ = MODULE.set(m.clone().unbind());
    Ok(m)
}

fn np_vec<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice(py, v)
}

fn joints_of(obj: &Bound<'_, PyAny>) -> PyResult<Joints> {
    let np = obj.py().import("numpy")?;
    let a = np
        .getattr("asarray")?
        .call1((obj, np.getattr("float64")?))?
        .call_method0("ravel")?;
    Ok(Joints::new(a.extract::<Vec<f64>>()?))
}

fn points_of(obj: &Bound<'_, PyAny>) -> PyResult<Points> {
    let py = obj.py();
    let a = helpers(py)?.getattr("points")?.call1((obj,))?;
    let arr = a.extract::<PyReadonlyArray2<'_, f64>>()?;
    let s = arr
        .as_slice()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (rows, _) = s.as_chunks::<3>();
    Ok(Points(rows.to_vec()))
}

fn points_np<'py>(py: Python<'py>, p: &Points) -> PyResult<Bound<'py, PyAny>> {
    let flat: Vec<f64> = p.0.iter().flatten().copied().collect();
    let n = p.len();
    PyArray1::from_vec(py, flat).reshape([n, 3]).map(Bound::into_any)
}

fn plane_of(obj: &Bound<'_, PyAny>) -> PyResult<Plane> {
    let n: Vec<f64> = obj.getattr("normal")?.call_method0("tolist")?.extract()?;
    let (Some(&x), Some(&y), Some(&z)) = (n.first(), n.get(1), n.get(2)) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "plane normal has fewer than 3 values",
        ));
    };
    Ok(Plane {
        normal: [x, y, z],
        d: obj.getattr("d")?.extract()?,
        inliers: obj.getattr("inliers")?.extract()?,
        z_at: obj.getattr("z_at")?.extract()?,
    })
}

fn plane_py<'py>(py: Python<'py>, p: &Plane) -> PyResult<Bound<'py, PyAny>> {
    let perception = py.import("lab_autonomy.perception")?;
    perception
        .getattr("Plane")?
        .call1((np_vec(py, &p.normal), p.d, p.inliers, p.z_at))
}

fn station_of(obj: &Bound<'_, PyAny>) -> PyResult<Station> {
    let c: Vec<f64> = obj
        .py()
        .import("numpy")?
        .getattr("asarray")?
        .call1((obj.getattr("center")?,))?
        .call_method0("tolist")?
        .extract()?;
    let (Some(&x), Some(&y)) = (c.first(), c.get(1)) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "station centre has fewer than 2 values",
        ));
    };
    // the original reads `float(station.surface_z)`: a station without one is an error, never a NaN
    let surface_z = obj.getattr("surface_z")?.extract::<f64>()?;
    Ok(Station {
        center_xy: [x, y],
        half_size: obj.getattr("half_size")?.extract()?,
        surface_z,
    })
}

impl PyRoutine {
    /// A view of the supervisor `sup` (with the bridge adapter, when the library has one).
    #[must_use]
    pub const fn new(sup: Py<PyAny>, link: Link) -> Self {
        Self { sup, link }
    }

    /// Another view of the same supervisor.
    #[must_use]
    pub fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            sup: self.sup.clone_ref(py),
            link: self.link.clone_ref(py),
        }
    }

    fn with<T>(&self, f: impl FnOnce(Python<'_>, &Bound<'_, PyAny>) -> PyResult<T>) -> RoutineResult<T> {
        Python::attach(|py| f(py, self.sup.bind(py)).map_err(|e| err(&e))).inspect_err(|_| {
            self.link.count(ErrorKind::Bridge);
        })
    }

    fn with_st<T>(
        &self,
        f: impl FnOnce(Python<'_>, &Bound<'_, PyAny>, &Bound<'_, PyAny>) -> PyResult<T>,
    ) -> RoutineResult<T> {
        self.with(|py, sup| {
            let st = sup.getattr("stask")?;
            f(py, sup, &st)
        })
    }

    /// `st._ck(side, avoid_balls=..., finger_q=...)` with the spec's overrides.
    fn ck<'py>(st: &Bound<'py, PyAny>, arm: Arm, col: &CollisionSpec) -> PyResult<Bound<'py, PyDict>> {
        let py = st.py();
        let kw = PyDict::new(py);
        kw.set_item("avoid_balls", col.avoid_objects)?;
        kw.set_item("finger_q", col.finger_opening)?;
        let base = st.call_method("_ck", (arm.as_str(),), Some(&kw))?;
        let ck = PyDict::new(py);
        ck.call_method1("update", (base,))?;
        match col.ignore_env {
            IgnoreEnv::Inherit => {}
            IgnoreEnv::Fingers => ck.set_item("ignore_env", "fingers")?,
            IgnoreEnv::All => ck.set_item("ignore_env", true)?,
        }
        match &col.dynamic {
            DynamicSpec::Inherit => {}
            DynamicSpec::Remove => {
                if ck.contains("dynamic")? {
                    ck.del_item("dynamic")?;
                }
            }
            DynamicSpec::Spheres(s) => {
                let np = py.import("numpy")?;
                let centers = PyList::new(py, s.iter().map(|(c, _)| c.to_vec()))?;
                let radii = PyList::new(py, s.iter().map(|(_, r)| *r))?;
                let c = np.getattr("array")?.call1((centers,))?;
                let r = np.getattr("array")?.call1((radii,))?;
                ck.set_item("dynamic", PyTuple::new(py, [c, r])?)?;
            }
        }
        Ok(ck)
    }

    fn planner<'py>(st: &Bound<'py, PyAny>, arm: Arm) -> PyResult<Bound<'py, PyAny>> {
        st.getattr("planners")?.get_item(arm.as_str())
    }
}

impl TransferRoutine for PyRoutine {
    type Pose = PyObj;
    type ArmChoice = PyArmChoice;
    type HeightMap = PyObj;

    fn notes(&self) -> RoutineResult<Vec<Note>> {
        self.with_st(|_py, _sup, st| {
            let ev = match st.getattr("events") {
                Ok(e) if e.is_truthy()? => e,
                Ok(_) | Err(_) => return Ok(Vec::new()),
            };
            Ok(ev.try_iter()?.flatten().map(|e| conv::note(&e)).collect())
        })
    }

    fn note(&mut self, event: &str, fields: serde_json::Map<String, serde_json::Value>) -> RoutineResult<()> {
        self.with_st(|py, _sup, st| {
            let kw = PyDict::new(py);
            for (k, v) in &fields {
                kw.set_item(k, conv::from_json(py, v)?)?;
            }
            st.call_method("note", (event,), Some(&kw))?;
            Ok(())
        })
    }

    fn warn(&self, message: &str) {
        let _ = self.with(|py, _sup| {
            py.import("logging")?
                .call_method1("getLogger", ("jane_lib",))?
                .call_method1("warning", (message,))?;
            Ok(())
        });
    }

    fn joints(&mut self, arm: Arm) -> RoutineResult<Joints> {
        self.with(|_py, sup| {
            joints_of(
                &sup.getattr("bench")?
                    .call_method0("refresh")?
                    .getattr(arm.as_str())?
                    .getattr("q")?,
            )
        })
    }

    fn tcp_transform(&self, arm: Arm, q: &Joints) -> RoutineResult<Transform> {
        self.with_st(|py, _sup, st| {
            let m = st
                .getattr("models")?
                .get_item(arm.as_str())?
                .call_method1("tcp_pose", (np_vec(py, q.as_slice()),))?;
            let rows: Vec<Vec<f64>> = m.getattr("matrix")?.call_method0("tolist")?.extract()?;
            let mut t = [[0.0_f64; 4]; 4];
            for (dst, src) in t.iter_mut().zip(rows.iter()) {
                for (d, s) in dst.iter_mut().zip(src.iter()) {
                    *d = *s;
                }
            }
            Ok(Transform(t))
        })
    }

    fn object_radius(&self) -> RoutineResult<f64> {
        self.with_st(|_py, _sup, st| st.getattr("r")?.extract())
    }

    fn object_mass(&self) -> RoutineResult<f64> {
        self.with_st(|_py, _sup, st| st.getattr("mass")?.extract())
    }

    fn set_object(&mut self, radius: f64, mass: f64) -> RoutineResult<()> {
        self.with_st(|_py, _sup, st| {
            st.setattr("r", radius)?;
            st.setattr("mass", mass)
        })
    }

    fn gripper_max_opening(&self) -> RoutineResult<f64> {
        self.with(|py, _sup| {
            py.import("lab_autonomy.transfer")?
                .getattr("GRIPPER")?
                .getattr("max_opening_per_finger")?
                .extract()
        })
    }

    fn tip_clearance(&self) -> RoutineResult<f64> {
        self.with_st(|_py, _sup, st| st.getattr("tip_clear")?.extract())
    }

    fn finger_top(&self, xy: [f64; 2], yaw: Yaw, opening: f64, hm: &PyObj) -> RoutineResult<f64> {
        self.with_st(|py, _sup, st| {
            st.call_method1("finger_top", (np_vec(py, &xy), yaw.rad(), opening, hm.bind(py)))?
                .extract()
        })
    }

    fn station(&self, id: &StationId) -> RoutineResult<Option<Station>> {
        self.with_st(|_py, _sup, st| {
            let s = st.getattr("stations")?.call_method1("get", (id.as_str(),))?;
            if s.is_none() {
                Ok(None)
            } else {
                station_of(&s).map(Some)
            }
        })
    }

    fn set_station_half(&mut self, id: &StationId, half_size: f64) -> RoutineResult<()> {
        self.with_st(|py, _sup, st| {
            let stations = st.getattr("stations")?;
            let cur = stations.get_item(id.as_str())?;
            let kw = PyDict::new(py);
            kw.set_item("half_size", half_size)?;
            let new = py.import("dataclasses")?.call_method("replace", (cur,), Some(&kw))?;
            stations.set_item(id.as_str(), new)
        })
    }

    fn search_region(&self) -> RoutineResult<Option<Station>> {
        self.with(|_py, sup| {
            let w = match sup.getattr("wide") {
                Ok(w) if w.is_truthy()? => w,
                Ok(_) | Err(_) => return Ok(None),
            };
            station_of(&w.get_item(0)?).map(Some)
        })
    }

    fn set_search_region(&mut self, pick: &StationId, place: &StationId) -> RoutineResult<()> {
        self.with_st(|py, sup, st| {
            let stations = st.getattr("stations")?;
            let t = PyTuple::new(
                py,
                [
                    stations.get_item(pick.as_str())?,
                    stations.call_method1("get", (place.as_str(),))?,
                ],
            )?;
            sup.setattr("wide", t)
        })
    }

    fn scene_height_map(&self, id: &StationId) -> RoutineResult<Option<PyObj>> {
        self.with_st(|_py, _sup, st| {
            let scene = match st.getattr("scene") {
                Ok(s) if !s.is_none() => s,
                Ok(_) | Err(_) => return Ok(None),
            };
            let hm = scene.getattr("hmaps")?.call_method1("get", (id.as_str(),))?;
            Ok(if hm.is_none() { None } else { Some(PyObj(hm.unbind())) })
        })
    }

    fn scene_floor_z(&self, id: &StationId) -> RoutineResult<Option<f64>> {
        self.with_st(|_py, _sup, st| {
            let scene = match st.getattr("scene") {
                Ok(s) if !s.is_none() => s,
                Ok(_) | Err(_) => return Ok(None),
            };
            let z = scene.getattr("floor_z")?.call_method1("get", (id.as_str(),))?;
            if z.is_none() { Ok(None) } else { z.extract().map(Some) }
        })
    }

    fn scene_plane(&self, id: &StationId) -> RoutineResult<Option<Plane>> {
        self.with_st(|_py, _sup, st| {
            let scene = match st.getattr("scene") {
                Ok(s) if s.is_truthy()? => s,
                Ok(_) | Err(_) => return Ok(None),
            };
            let p = scene.getattr("planes")?.call_method1("get", (id.as_str(),))?;
            if p.is_truthy()? {
                plane_of(&p).map(Some)
            } else {
                Ok(None)
            }
        })
    }

    fn grasp_candidates(&mut self, center: [f64; 3]) -> RoutineResult<Vec<GraspCandidate<PyObj>>> {
        self.with_st(|py, _sup, st| {
            let cands = st.call_method1("grasp_candidates", (np_vec(py, &center),))?;
            let mut out = Vec::new();
            for c in cands.try_iter()? {
                let c = c?;
                out.push(GraspCandidate {
                    pose: PyObj(c.get_item(0)?.unbind()),
                    yaw: Yaw::from_rad(c.get_item(1)?.extract()?),
                });
            }
            Ok(out)
        })
    }

    fn translated(&self, pose: &PyObj, d: [f64; 3]) -> RoutineResult<PyObj> {
        self.with(|py, _sup| {
            let kw = PyDict::new(py);
            let [dx, dy, dz] = d;
            kw.set_item("dx", dx)?;
            kw.set_item("dy", dy)?;
            kw.set_item("dz", dz)?;
            Ok(PyObj(pose.bind(py).call_method("translated", (), Some(&kw))?.unbind()))
        })
    }

    fn with_pre_height(&self, pose: &PyObj, height: f64) -> RoutineResult<PyObj> {
        self.with(|py, _sup| {
            Ok(PyObj(
                helpers(py)?
                    .getattr("low_pre_pose")?
                    .call1((pose.bind(py), height))?
                    .unbind(),
            ))
        })
    }

    fn ik(&mut self, arm: Arm, pose: &PyObj, near: &Joints, col: &CollisionSpec) -> RoutineResult<Option<Joints>> {
        self.with_st(|py, _sup, st| {
            let kw = PyDict::new(py);
            kw.set_item("collision_kwargs", Self::ck(st, arm, col)?)?;
            let q =
                Self::planner(st, arm)?.call_method("ik", (pose.bind(py), np_vec(py, near.as_slice())), Some(&kw))?;
            if q.is_none() { Ok(None) } else { joints_of(&q).map(Some) }
        })
    }

    fn cartesian(
        &mut self,
        arm: Arm,
        start: &Joints,
        target: &PyObj,
        step: f64,
        col: &CollisionSpec,
    ) -> RoutineResult<Option<Vec<Joints>>> {
        self.with_st(|py, _sup, st| {
            let kw = Self::ck(st, arm, col)?;
            kw.set_item("step", step)?;
            let path = Self::planner(st, arm)?.call_method(
                "cartesian",
                (np_vec(py, start.as_slice()), target.bind(py)),
                Some(&kw),
            )?;
            if path.is_none() {
                return Ok(None);
            }
            let mut out = Vec::new();
            for q in path.try_iter()? {
                out.push(joints_of(&q?)?);
            }
            Ok(Some(out))
        })
    }

    fn clearance(&mut self, arm: Arm, q: &Joints, col: &CollisionSpec) -> RoutineResult<BTreeMap<String, f64>> {
        self.with_st(|py, _sup, st| {
            let kw = Self::ck(st, arm, col)?;
            let qs = np_vec(py, q.as_slice()).reshape([1, q.len()])?;
            let terms = Self::planner(st, arm)?
                .getattr("checker")?
                .call_method("terms_batch", (qs,), Some(&kw))?;
            let mut out = BTreeMap::new();
            for (k, v) in terms.cast::<PyDict>()?.iter() {
                out.insert(k.extract::<String>()?, v.get_item(0)?.extract::<f64>()?);
            }
            Ok(out)
        })
    }

    fn reaches(&mut self, arm: Arm, pose: &PyObj, near: &Joints) -> RoutineResult<bool> {
        self.with_st(|py, _sup, st| {
            let pl = Self::planner(st, arm)?;
            let tgt = pl.getattr("_base_inv")?.call_method1("__matmul__", (pose.bind(py),))?;
            let kw = PyDict::new(py);
            kw.set_item("restarts", 0)?;
            kw.set_item("max_iters", 200)?;
            kw.set_item("tol_m", 1e-3)?;
            kw.set_item("tol_rad", 1.0_f64.to_radians())?;
            let r = pl
                .getattr("chain")?
                .call_method("ik", (tgt, np_vec(py, near.as_slice())), Some(&kw))?;
            r.getattr("success")?.is_truthy()
        })
    }

    fn choice_target(&self, choice: &PyArmChoice) -> RoutineResult<[f64; 3]> {
        self.with(|py, _sup| {
            let c: Vec<f64> = py
                .import("numpy")?
                .getattr("asarray")?
                .call1((choice.object.bind(py).getattr("center")?,))?
                .call_method0("tolist")?
                .extract()?;
            match *c.as_slice() {
                [cx, cy, cz, ..] => Ok([cx, cy, cz]),
                [] | [_] | [_, _] => Err(pyo3::exceptions::PyValueError::new_err(
                    "object centre has fewer than 3 values",
                )),
            }
        })
    }

    fn place_plan_exists(&mut self, arm: Arm, choice: &PyArmChoice, q_grasp: &Joints) -> RoutineResult<bool> {
        self.with_st(|py, _sup, st| {
            let r = st.call_method1(
                "place_plan",
                (
                    arm.as_str(),
                    choice.spot.bind(py),
                    choice.floor_z.bind(py),
                    choice.hmap.bind(py),
                    np_vec(py, q_grasp.as_slice()),
                ),
            )?;
            Ok(!r.is_none())
        })
    }

    fn look(&mut self, camera: &str) -> RoutineResult<Points> {
        self.with_st(|py, _sup, st| {
            let fr = st.call_method1("read_fresh", (camera,))?;
            let res = py.import("lab_autonomy.perception")?.call_method1("deproject", (fr,))?;
            points_of(&res.get_item(0)?)
        })
    }

    fn fit_plane(&self, points: &Points, stream: u64) -> RoutineResult<Option<Plane>> {
        self.with(|py, _sup| {
            let kw = PyDict::new(py);
            kw.set_item("rng", helpers(py)?.call_method1("rng", (stream,))?)?;
            let p =
                py.import("lab_autonomy.perception")?
                    .call_method("fit_plane", (points_np(py, points)?,), Some(&kw))?;
            if p.is_none() { Ok(None) } else { plane_of(&p).map(Some) }
        })
    }

    fn detect_spheres(
        &self,
        points: &Points,
        radius: f64,
        support: Option<&Plane>,
        search: SphereSearch,
    ) -> RoutineResult<Vec<SphereHit>> {
        self.with(|py, _sup| {
            let kw = PyDict::new(py);
            match support {
                Some(p) => kw.set_item("support", plane_py(py, p)?)?,
                None => kw.set_item("support", py.None())?,
            }
            kw.set_item("min_inliers", search.min_inliers)?;
            kw.set_item("max_spheres", search.max_spheres)?;
            kw.set_item("iters", search.iters)?;
            kw.set_item("rng", helpers(py)?.call_method1("rng", (search.stream,))?)?;
            let dets = py.import("lab_autonomy.perception")?.call_method(
                "detect_spheres",
                (points_np(py, points)?, radius),
                Some(&kw),
            )?;
            let mut out = Vec::new();
            for det in dets.try_iter()? {
                let det = det?;
                let c: Vec<f64> = det.getattr("center")?.call_method0("tolist")?.extract()?;
                let (Some(&cx), Some(&cy), Some(&cz)) = (c.first(), c.get(1), c.get(2)) else {
                    continue;
                };
                out.push(SphereHit {
                    center: [cx, cy, cz],
                    radius: det.getattr("radius")?.extract()?,
                    inliers: det.getattr("inliers")?.extract()?,
                    rms: det.getattr("rms")?.extract()?,
                });
            }
            Ok(out)
        })
    }

    fn sample_indices(&self, n: usize, k: usize, stream: u64) -> RoutineResult<Vec<usize>> {
        self.with(|py, _sup| {
            helpers(py)?
                .call_method1("sample_indices", (n, k, stream))?
                .call_method0("tolist")?
                .extract()
        })
    }

    fn install_filters(&mut self, filters: Arc<dyn CandidateFilters<Self>>) -> RoutineResult<bool> {
        let me = Python::attach(|py| self.clone_ref(py));
        self.with_st(|py, _sup, st| crate::filters::install(py, &me, st, filters))
    }
}

impl PyRoutine {
    /// One request over the bridge (`handle(sup, request_json) -> reply_json`): the reply as JSON, or the routine's
    /// error (`{"kind": "error", ...}`), counted.
    fn handle(&self, wire: Result<String, serde_json::Error>) -> RoutineResult<serde_json::Value> {
        let wire = wire.map_err(|e| {
            self.link.count(ErrorKind::Wire);
            RoutineError::Wire(e.to_string())
        })?;
        let reply = self.with(|py, sup| {
            let Some(b) = self.link.bridge.as_ref() else {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "this library has no routine bridge",
                ));
            };
            b.bind(py).call_method1("handle", (sup, wire))?.extract::<String>()
        })?;
        let value: serde_json::Value = serde_json::from_str(&reply).map_err(|e| self.reply_err(&e))?;
        if value.get("kind").and_then(serde_json::Value::as_str) == Some("error") {
            self.link.count(ErrorKind::Bridge);
            let why = value
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("the routine raised");
            return Err(RoutineError::Raised(why.to_owned()));
        }
        Ok(value)
    }

    fn reply_err(&self, e: &serde_json::Error) -> RoutineError {
        self.link.count(ErrorKind::Wire);
        RoutineError::Wire(format!("bridge reply: {e}"))
    }
}

impl Routine for PyRoutine {
    fn bridge(&mut self, req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        let value = self.handle(serde_json::to_string(req))?;
        serde_json::from_value(value).map_err(|e| self.reply_err(&e))
    }

    /// The wrist requests travel on the same bridge (`bridge.py` hands them to the supervisor's `touch.call`).
    fn touch(&mut self, req: &TouchRequest) -> RoutineResult<TouchReply> {
        let value = self.handle(serde_json::to_string(req))?;
        serde_json::from_value(value).map_err(|e| self.reply_err(&e))
    }
}

impl PyArmChoice {
    /// From the routine's `choose_arm(ball, spot, floor_z, hmap)` arguments.
    pub(crate) fn from_args(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let get = |i: usize, name: &str| -> PyResult<Py<PyAny>> {
            if let Ok(v) = args.get_item(i) {
                return Ok(v.unbind());
            }
            kwargs.map(|k| k.get_item(name)).transpose()?.flatten().map_or_else(
                || {
                    Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "choose_arm: missing {name}"
                    )))
                },
                |v| Ok(v.unbind()),
            )
        };
        Ok(Self {
            object: get(0, "ball")?,
            spot: get(1, "spot")?,
            floor_z: get(2, "floor_z")?,
            hmap: get(3, "hmap")?,
        })
    }
}

/// The routine's top-look detections: centre and the station the routine attributed each to.
pub(crate) fn detections(balls: &Bound<'_, PyAny>) -> PyResult<Vec<Detection>> {
    let py = balls.py();
    let np = py.import("numpy")?;
    let mut out = Vec::new();
    for b in balls.try_iter()? {
        let b = b?;
        let c: Vec<f64> = np
            .getattr("asarray")?
            .call1((b.getattr("center")?, np.getattr("float64")?))?
            .call_method0("tolist")?
            .extract()?;
        let station = b.getattr("extra")?.call_method1("get", ("station",))?;
        let station = if station.is_none() {
            None
        } else {
            Some(StationId::new(station.str()?.to_string()))
        };
        let &[cx, cy, cz] = c.as_slice() else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a detection centre of {} values, not 3",
                c.len()
            )));
        };
        out.push(Detection {
            center: [cx, cy, cz],
            station,
        });
    }
    Ok(out)
}
