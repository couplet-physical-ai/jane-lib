//! Conversions between the supervisor's Python values and jl-core types.

use jl_core::{
    AcceptAnswer, AcceptVerdict, Action, Arm, ArmSensors, Attempt, AttemptRecord, Channels, Decision, Frame, Frames,
    HoldAnswer, MonitorAnswer, MonitorChoice, Note, Prob, SensorValue, Sensors, Step, Verdict, WristLoad,
};
use numpy::{PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::{Map, Number, Value};

use crate::PyRecovery;
use crate::routine::{Link, PyRoutine};

const MAX_DEPTH: u32 = 24;

/// A Python value as JSON (None, bools, ints, floats, strings, lists/tuples, dicts, numpy arrays and scalars);
/// anything else becomes its repr. NaN / infinite floats become null.
pub(crate) fn to_json(obj: &Bound<'_, PyAny>) -> Value {
    to_json_depth(obj, 0)
}

fn to_json_depth(obj: &Bound<'_, PyAny>, depth: u32) -> Value {
    if depth > MAX_DEPTH {
        return Value::String(repr(obj));
    }
    let next = depth.saturating_add(1);
    if obj.is_none() {
        return Value::Null;
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Value::Bool(b.is_true());
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(i) = obj.extract::<i64>() {
            return Value::Number(i.into());
        }
        return obj
            .extract::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .map_or(Value::Null, Value::Number);
    }
    if obj.is_instance_of::<PyFloat>() {
        return obj
            .extract::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .map_or(Value::Null, Value::Number);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return s
            .to_str()
            .map_or_else(|_| Value::String(repr(obj)), |s| Value::String(s.to_owned()));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut m = Map::new();
        for (k, v) in d.iter() {
            let key = k.cast::<PyString>().map_or_else(|_| repr(&k), ToString::to_string);
            m.insert(key, to_json_depth(&v, next));
        }
        return Value::Object(m);
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return obj.try_iter().map_or_else(
            |_| Value::String(repr(obj)),
            |it| Value::Array(it.flatten().map(|v| to_json_depth(&v, next)).collect()),
        );
    }
    // numpy arrays and scalars: their Python equivalents
    if obj.hasattr("tolist").unwrap_or(false)
        && let Ok(v) = obj.call_method0("tolist")
    {
        return to_json_depth(&v, next);
    }
    Value::String(repr(obj))
}

fn repr(obj: &Bound<'_, PyAny>) -> String {
    obj.repr()
        .map_or_else(|_| "<unrepresentable>".to_owned(), |r| r.to_string())
}

/// JSON as a Python value (ints stay ints, floats stay floats).
pub(crate) fn from_json<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                // every JSON number that is no integer is an f64 (serde_json has no other kind)
                match n.as_f64() {
                    Some(f) => f.into_pyobject(py)?.into_any(),
                    None => PyString::new(py, &n.to_string()).into_any(),
                }
            }
        }
        Value::String(s) => PyString::new(py, s).into_any(),
        Value::Array(a) => {
            let items = a.iter().map(|x| from_json(py, x)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        Value::Object(m) => {
            let d = PyDict::new(py);
            for (k, x) in m {
                d.set_item(k, from_json(py, x)?)?;
            }
            d.into_any()
        }
    })
}

/// The frames dict's arrays, borrowed read-only and made contiguous `uint8` (a copy only when they are not). `None`
/// is no frames.
///
/// # Errors
/// `frames` is neither a dict nor `None` (a counted `input` failure), or an array cannot be read.
pub(crate) fn frame_arrays<'py>(frames: &Bound<'py, PyAny>) -> PyResult<Vec<(String, PyReadonlyArray3<'py, u8>)>> {
    let py = frames.py();
    if frames.is_none() {
        return Ok(Vec::new());
    }
    let d = frames.cast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "frames is a {}, not a dict of camera arrays",
            frames
                .get_type()
                .name()
                .map_or_else(|_| "?".to_owned(), |n| n.to_string())
        ))
    })?;
    let mut out = Vec::with_capacity(d.len());
    for (k, v) in d.iter() {
        let name = k.str()?.to_string();
        let arr = match v.extract::<PyReadonlyArray3<'py, u8>>() {
            Ok(a) if a.is_c_contiguous() => a,
            Ok(_) | Err(_) => {
                // the slow path only (the robot's frames are contiguous uint8 already)
                let np = py.import("numpy")?;
                let a = np
                    .getattr("asarray")?
                    .call1((v,))?
                    .call_method1("astype", (np.getattr("uint8")?,))?;
                let c = np.getattr("ascontiguousarray")?.call1((a,))?;
                c.extract::<PyReadonlyArray3<'py, u8>>()?
            }
        };
        out.push((name, arr));
    }
    Ok(out)
}

/// One array as a frame over its own buffer.
///
/// # Errors
/// A frame that is not `H x W x 3` or `H x W x 4` (`ValueError`, which the hooks count as `input`).
fn frame_of<'a>(name: &str, arr: &'a PyReadonlyArray3<'_, u8>) -> PyResult<Frame<'a>> {
    let bad = |why: String| PyValueError::new_err(format!("frame {name}: {why}"));
    let &[h, w, c] = arr.shape() else {
        return Err(bad(format!("shape {:?}", arr.shape())));
    };
    let ch = Channels::from_count(c).map_err(|e| bad(e.to_string()))?;
    let px = arr.as_slice().map_err(|e| bad(e.to_string()))?;
    Frame::new(h, w, ch, px).map_err(|e| bad(e.to_string()))
}

/// Borrowed frames over the arrays from [`frame_arrays`] (no copy), for hooks that run holding the interpreter lock.
///
/// # Errors
/// A frame that is not `H x W x 3` or `H x W x 4` (`ValueError`, which the hooks count as `input`).
pub(crate) fn frames_view<'a>(arrays: &'a [(String, PyReadonlyArray3<'_, u8>)]) -> PyResult<Frames<'a>> {
    let mut f = Frames::new();
    for (name, arr) in arrays {
        f.insert(jl_core::CameraId::new(name.clone()), frame_of(name, arr)?);
    }
    Ok(f)
}

/// A frame copied out of the supervisor's array.
#[derive(Debug)]
pub(crate) struct OwnedFrame {
    camera: jl_core::CameraId,
    height: usize,
    width: usize,
    channels: Channels,
    pixels: Vec<u8>,
}

/// The arrays from [`frame_arrays`] copied into buffers of the shim's own, for hooks that run with the interpreter
/// lock released (monitor, hold): numpy's borrow flag keeps other Rust code from writing an array, not another
/// Python thread (a camera reader that refills its buffer), so a borrowed frame could change while the checker reads
/// it. A 640 x 480 RGB frame is 0.9 MB, one copy (see `ops/README.md` for the measured cost).
///
/// # Errors
/// A frame that is not `H x W x 3` or `H x W x 4` (`ValueError`, which the hooks count as `input`).
pub(crate) fn frames_copied(arrays: &[(String, PyReadonlyArray3<'_, u8>)]) -> PyResult<Vec<OwnedFrame>> {
    arrays
        .iter()
        .map(|(name, arr)| {
            let f = frame_of(name, arr)?;
            Ok(OwnedFrame {
                camera: jl_core::CameraId::new(name.clone()),
                height: f.height(),
                width: f.width(),
                channels: f.channels(),
                pixels: f.pixels().to_vec(),
            })
        })
        .collect()
}

/// Frames over the copies from [`frames_copied`].
///
/// # Errors
/// Never for copies of valid frames (each was checked when it was copied); `ValueError` otherwise.
pub(crate) fn owned_view(frames: &[OwnedFrame]) -> PyResult<Frames<'_>> {
    let mut f = Frames::new();
    for o in frames {
        let frame = Frame::new(o.height, o.width, o.channels, &o.pixels)
            .map_err(|e| PyValueError::new_err(format!("frame {}: {e}", o.camera)))?;
        f.insert(o.camera.clone(), frame);
    }
    Ok(f)
}

fn opt_f64(d: &Bound<'_, PyDict>, key: &str) -> Option<f64> {
    d.get_item(key)
        .ok()
        .flatten()
        .filter(|v| !v.is_none())
        .and_then(|v| v.extract::<f64>().ok())
}

fn opt_bool(d: &Bound<'_, PyDict>, key: &str) -> Option<bool> {
    d.get_item(key)
        .ok()
        .flatten()
        .filter(|v| !v.is_none())
        .and_then(|v| v.is_truthy().ok())
}

/// One arm's sensor keys: gripper opening (mm), gripper effort, closed on an object, arm moving.
type ArmKeys = [&'static str; 4];
const LEFT_KEYS: ArmKeys = [
    "left_gripper_opening_mm",
    "left_gripper_effort",
    "left_gripper_closed_on_object",
    "left_arm_moving",
];
const RIGHT_KEYS: ArmKeys = [
    "right_gripper_opening_mm",
    "right_gripper_effort",
    "right_gripper_closed_on_object",
    "right_arm_moving",
];

fn arm_sensors(d: &Bound<'_, PyDict>, [opening, effort, closed, moving]: ArmKeys) -> ArmSensors {
    ArmSensors {
        gripper_opening: opt_f64(d, opening).map(jl_core::Metres::from_mm),
        gripper_effort: opt_f64(d, effort),
        closed_on_object: opt_bool(d, closed),
        arm_moving: opt_bool(d, moving),
    }
}

fn opt_vec(d: &Bound<'_, PyDict>, key: &str) -> Option<Vec<f64>> {
    d.get_item(key)
        .ok()
        .flatten()
        .filter(|v| !v.is_none())
        .and_then(|v| v.extract::<Vec<f64>>().ok())
}

/// One wrist's force reading (`<arm>_wrist_force_n`, `<arm>_wrist_torque_nm`: `[x, y, z]`), when reported.
fn wrist(d: &Bound<'_, PyDict>, arm: Arm) -> Option<WristLoad> {
    let (force, torque) = WristLoad::keys(arm);
    WristLoad::from_values(&opt_vec(d, force)?, opt_vec(d, torque).as_deref())
}

fn is_wrist_key(key: &str) -> bool {
    Arm::BOTH.into_iter().any(|a| {
        let (f, t) = WristLoad::keys(a);
        key == f || key == t
    })
}

/// The sensor block.
pub(crate) fn sensors(obj: &Bound<'_, PyAny>) -> Sensors {
    let Ok(d) = obj.cast::<PyDict>() else {
        return Sensors::default();
    };
    let mut s = Sensors {
        left: arm_sensors(d, LEFT_KEYS),
        right: arm_sensors(d, RIGHT_KEYS),
        left_wrist: wrist(d, Arm::Left),
        right_wrist: wrist(d, Arm::Right),
        ..Sensors::default()
    };
    for (k, v) in d.iter() {
        let Ok(key) = k.extract::<String>() else { continue };
        if LEFT_KEYS.contains(&key.as_str()) || RIGHT_KEYS.contains(&key.as_str()) || is_wrist_key(&key) {
            continue;
        }
        let val = match to_json(&v) {
            Value::Null => SensorValue::Missing,
            Value::Bool(b) => SensorValue::Flag(b),
            Value::Number(n) => n.as_f64().map_or(SensorValue::Missing, SensorValue::Number),
            Value::String(t) => SensorValue::Text(t),
            other @ (Value::Array(_) | Value::Object(_)) => SensorValue::Text(other.to_string()),
        };
        s.extra.insert(key, val);
    }
    s
}

/// The caption (None / non-text = empty).
pub(crate) fn stage(obj: &Bound<'_, PyAny>) -> jl_core::Caption {
    jl_core::Caption::new(obj.extract::<String>().unwrap_or_default())
}

fn json_object(obj: &Bound<'_, PyAny>) -> Map<String, Value> {
    match to_json(obj) {
        Value::Object(m) => m,
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => Map::new(),
    }
}

/// The routine's verdict dict.
pub(crate) fn verdict(obj: &Bound<'_, PyAny>) -> Verdict {
    let mut m = json_object(obj);
    let arm = m
        .remove("arm")
        .and_then(|v| v.as_str().and_then(|s| Arm::parse(s).ok()));
    let reason = match m.remove("reason") {
        Some(Value::String(s)) => Some(s),
        Some(Value::Null) | None => None,
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => {
            Some(other.to_string())
        }
    };
    Verdict { arm, reason, extra: m }
}

/// The supervisor's attempt record.
pub(crate) fn attempt(obj: &Bound<'_, PyAny>) -> Attempt {
    let mut m = json_object(obj);
    let n = m
        .remove("n")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .and_then(std::num::NonZeroU32::new);
    let reason = match m.remove("reason") {
        Some(Value::String(s)) => s,
        Some(Value::Null) | None => String::new(),
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => other.to_string(),
    };
    // the supervisor reports skipped branches as a `*_fired` list of {"id": ...} records
    let skipped_branches = m
        .iter()
        .filter(|(k, _)| k.ends_with("_fired"))
        .filter_map(|(_, v)| v.as_array())
        .flatten()
        .filter_map(|w| w.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    Attempt {
        n,
        reason,
        skipped_branches,
        extra: m,
    }
}

/// The supervisor's history rows.
pub(crate) fn history(obj: &Bound<'_, PyAny>) -> Vec<AttemptRecord> {
    let Value::Array(rows) = to_json(obj) else {
        return Vec::new();
    };
    rows.iter()
        .map(|r| AttemptRecord {
            attempt: r
                .get("attempt")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0),
            ok: r.get("result").and_then(Value::as_str) == Some("ok"),
            reason: r.get("reason").and_then(Value::as_str).unwrap_or("").to_owned(),
            next: r
                .get("jev_next")
                .and_then(Value::as_str)
                .and_then(|s| Action::parse(s).ok()),
        })
        .collect()
}

/// One of the routine's notes.
pub(crate) fn note(obj: &Bound<'_, PyAny>) -> Note {
    let mut fields = json_object(obj);
    let event = match fields.remove("event") {
        Some(Value::String(s)) => s,
        Some(Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) | None => {
            String::new()
        }
    };
    Note { event, fields }
}

fn prob_or_none(py: Python<'_>, p: Option<Prob>) -> PyResult<Bound<'_, PyAny>> {
    match p {
        Some(p) => Ok(p.get().into_pyobject(py)?.into_any()),
        None => Ok(py.None().into_bound(py)),
    }
}

/// `{"probs": {CONTINUE, PAUSE, ABORT_STAGE}, "hand": p, "confident": bool}` (the supervisor's monitor answer).
pub(crate) fn monitor_dict<'py>(py: Python<'py>, a: &MonitorAnswer) -> PyResult<Bound<'py, PyDict>> {
    let probs = PyDict::new(py);
    for c in MonitorChoice::ALL {
        probs.set_item(c.as_str(), a.probs.of(c).get())?;
    }
    let d = PyDict::new(py);
    d.set_item("probs", probs)?;
    d.set_item("hand", prob_or_none(py, a.hand)?)?;
    d.set_item("confident", a.confidence.is_confident())?;
    Ok(d)
}

/// `{"hand": p, "confident": bool}`.
pub(crate) fn hold_dict<'py>(py: Python<'py>, a: &HoldAnswer) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("hand", prob_or_none(py, a.hand)?)?;
    d.set_item("confident", a.confidence.is_confident())?;
    Ok(d)
}

/// `{"go_on", "p", "confident", "rule"[, "run"]}`.
pub(crate) fn accept_dict<'py>(
    py: Python<'py>,
    a: AcceptAnswer<PyRoutine>,
    link: &Link,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("go_on", a.go_on())?;
    d.set_item("p", prob_or_none(py, a.p)?)?;
    d.set_item("confident", a.confidence.is_confident())?;
    d.set_item("rule", a.rule.as_str())?;
    if let AcceptVerdict::GoOn { run: Some(run) } = a.verdict {
        d.set_item(
            "run",
            Bound::new(py, PyRecovery::new(run, "accept", link.clone_ref(py)))?,
        )?;
    }
    Ok(d)
}

/// `{"action", "reflex", "confident"[, "p", "run", "pre", "skip_back_off", "skill"]}` (the supervisor's decision
/// dict). A skill step is its retry's action plus `"skill": {"name", "goal"}`.
pub(crate) fn decision_dict<'py>(
    py: Python<'py>,
    dec: Decision<PyRoutine>,
    link: &Link,
) -> PyResult<Bound<'py, PyDict>> {
    let action = dec.action();
    let (step, reflex, confidence, p) = dec.into_parts();
    let d = PyDict::new(py);
    d.set_item("action", action.as_str())?;
    d.set_item("reflex", reflex.as_str())?;
    d.set_item("confident", confidence.is_confident())?;
    if let Some(p) = p {
        d.set_item("p", p.get())?;
    }
    match step {
        Step::Retry {
            kind: _,
            pre,
            run,
            keep_pose,
        } => {
            if let Some(run) = run {
                d.set_item("run", Bound::new(py, PyRecovery::new(run, "run", link.clone_ref(py)))?)?;
            }
            if let Some(pre) = pre {
                d.set_item("pre", Bound::new(py, PyRecovery::new(pre, "pre", link.clone_ref(py)))?)?;
            }
            if keep_pose {
                d.set_item("skip_back_off", true)?;
            }
        }
        Step::RunSkill { skill, goal, then: _ } => {
            let s = PyDict::new(py);
            s.set_item("name", skill.as_str())?;
            s.set_item("goal", goal.as_str())?;
            d.set_item("skill", s)?;
        }
        Step::WaitClear | Step::GiveUp => {}
    }
    Ok(d)
}
