//! `jane_lib`: the `PyO3` (abi3) shim between the robot's Python supervisor and the Rust bench library.
//!
//! The library package keeps a tiny `rK.py` whose `make(sup)` calls [`make`]; the returned object has the five hooks
//! the supervisor calls (`monitor`, `hold`, `accept`, `decide`, `default_decide`) with the supervisor's own argument
//! lists and answer dicts. Frames are read in place from the supervisor's numpy arrays (no copy when they are
//! contiguous `uint8`). Recovery code comes back as a callable `run(sup, ex)` like the supervisor expects.
//!
//! `unsafe`: this crate writes none. It denies `unsafe_code` instead of forbidding it only because the `PyO3` macros
//! expand to `unsafe` FFI glue (documented by `PyO3`); every hand-written line is safe Rust.
#![deny(unsafe_code)]

mod conv;
mod filters;
mod routine;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

use jl_core::{
    AcceptQuery, CheckId, Decision, DecisionPoint, GiveUpDecision, Library, LibraryError, Observation, Recovery,
    ReflexId, TaskId,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub use routine::PyRoutine;

type BoxedLibrary = Box<dyn Library<PyRoutine> + Send>;
type Factory = Box<dyn Fn() -> Result<BoxedLibrary, LibraryError> + Send + Sync>;

/// The library object the supervisor holds (`crystal.Library`'s interface).
///
/// One hook runs at a time: a hook that arrives while another runs (a monitor tick during a decision's routine
/// calls) gets `RuntimeError("library busy")` at once instead of waiting; the robot is stopped during a decision, so
/// the supervisor's no-answer path is the right one. Waiting would need the interpreter lock released around the
/// wait, which a held guard cannot cross.
#[pyclass(frozen, name = "Library", module = "jane_lib")]
pub struct PyLibrary {
    inner: Mutex<BoxedLibrary>,
    /// Builds a fresh library: after a panic the old one's state is not trusted.
    factory: Factory,
    resets: AtomicU32,
    sup: Py<PyAny>,
    bridge: Option<Py<PyAny>>,
    version: String,
}

impl std::fmt::Debug for PyLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyLibrary")
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

fn lib_err(e: &LibraryError) -> PyErr {
    PyRuntimeError::new_err(e.0.clone())
}

/// Runs a hook body, turning a Rust panic into `RuntimeError`, an `Exception` the supervisor's `except Exception`
/// around a hook catches (`PyO3`'s own `PanicException` derives from `BaseException` and would unwind the supervisor).
fn guarded<T>(what: &str, body: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|payload| {
        let msg = payload
            .downcast_ref::<&str>()
            .map(|m| (*m).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "no message".to_owned());
        Err(PyRuntimeError::new_err(format!(
            "jane_lib {what}: the library panicked: {msg}"
        )))
    })
}

impl PyLibrary {
    fn new(factory: Factory, sup: Py<PyAny>, bridge: Option<Py<PyAny>>) -> PyResult<Self> {
        let inner = factory().map_err(|e| lib_err(&e))?;
        let version = inner.version().to_owned();
        Ok(Self {
            inner: Mutex::new(inner),
            factory,
            resets: AtomicU32::new(0),
            sup,
            bridge,
            version,
        })
    }

    /// The library, or `RuntimeError` when another hook holds it. A library poisoned by a panic is replaced by a
    /// fresh one (its counters and memory start over) and the reset is counted (`resets`).
    fn lock(&self) -> PyResult<MutexGuard<'_, BoxedLibrary>> {
        match self.inner.try_lock() {
            Ok(g) => Ok(g),
            Err(TryLockError::WouldBlock) => Err(PyRuntimeError::new_err("library busy (another hook is running)")),
            Err(TryLockError::Poisoned(p)) => {
                let mut g = p.into_inner();
                *g = (self.factory)().map_err(|e| lib_err(&e))?;
                self.inner.clear_poison();
                self.resets.fetch_add(1, Ordering::Relaxed);
                Ok(g)
            }
        }
    }

    fn routine(&self, py: Python<'_>) -> PyRoutine {
        PyRoutine::new(self.sup.clone_ref(py), self.bridge.as_ref().map(|b| b.clone_ref(py)))
    }
}

fn task_id(task: &Bound<'_, PyAny>) -> Option<TaskId> {
    task.extract::<String>().ok().map(TaskId::new)
}

#[pymethods]
impl PyLibrary {
    /// The library version (reported in the shift's results).
    #[getter]
    fn version(&self) -> &str {
        &self.version
    }

    /// How many times a panic made the library start over.
    #[getter]
    fn resets(&self) -> u32 {
        self.resets.load(Ordering::Relaxed)
    }

    /// The supervisor this library was made for.
    #[getter]
    fn sup(&self, py: Python<'_>) -> Py<PyAny> {
        self.sup.clone_ref(py)
    }

    /// `monitor(frames, sensors, stage) -> {"probs", "hand", "confident"} | None`.
    fn monitor<'py>(
        &self,
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        sensors: &Bound<'py, PyAny>,
        stage: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        guarded("monitor", || {
            let arrays = conv::frame_arrays(frames)?;
            let obs = Observation {
                frames: conv::frames_view(&arrays),
                sensors: conv::sensors(sensors),
                stage: conv::stage(stage),
            };
            // the checker runs without the interpreter lock (monitor and hold never call back into Python)
            let ans = py
                .detach(|| self.lock().map(|mut lib| lib.monitor(&obs)))?
                .map_err(|e| lib_err(&e))?;
            ans.map(|a| conv::monitor_dict(py, &a)).transpose()
        })
    }

    /// `hold(frames, sensors, stage) -> {"hand", "confident"} | None`.
    fn hold<'py>(
        &self,
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        sensors: &Bound<'py, PyAny>,
        stage: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        guarded("hold", || {
            let arrays = conv::frame_arrays(frames)?;
            let obs = Observation {
                frames: conv::frames_view(&arrays),
                sensors: conv::sensors(sensors),
                stage: conv::stage(stage),
            };
            let ans = py
                .detach(|| self.lock().map(|mut lib| lib.hold(&obs)))?
                .map_err(|e| lib_err(&e))?;
            ans.map(|a| conv::hold_dict(py, &a)).transpose()
        })
    }

    /// `accept(wid, reason, sensors, frames, stage) -> {"go_on", "p", "confident", "rule"[, "run"]} | None`.
    fn accept<'py>(
        &self,
        py: Python<'py>,
        wid: &Bound<'py, PyAny>,
        reason: &Bound<'py, PyAny>,
        sensors: &Bound<'py, PyAny>,
        frames: &Bound<'py, PyAny>,
        stage: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        guarded("accept", || {
            let arrays = conv::frame_arrays(frames)?;
            let query = AcceptQuery {
                check: CheckId::new(wid.str()?.to_string()),
                reason: reason.str()?.to_string(),
                obs: Observation {
                    frames: conv::frames_view(&arrays),
                    sensors: conv::sensors(sensors),
                    stage: conv::stage(stage),
                },
            };
            let mut routine = self.routine(py);
            let ans = self.lock()?.accept(&query, &mut routine).map_err(|e| lib_err(&e))?;
            ans.map(|a| conv::accept_dict(py, a, self.bridge.as_ref())).transpose()
        })
    }

    /// `decide(task, verdict, att, history, sensors, frames, stage) -> {"action", "reflex", "confident", ...} | None`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the supervisor's own decide() argument list, unchanged"
    )]
    fn decide<'py>(
        &self,
        py: Python<'py>,
        task: &Bound<'py, PyAny>,
        verdict: &Bound<'py, PyAny>,
        att: &Bound<'py, PyAny>,
        history: &Bound<'py, PyAny>,
        sensors: &Bound<'py, PyAny>,
        frames: &Bound<'py, PyAny>,
        stage: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        guarded("decide", || {
            let arrays = conv::frame_arrays(frames)?;
            let point = DecisionPoint {
                task: task_id(task),
                verdict: conv::verdict(verdict),
                attempt: conv::attempt(att),
                history: conv::history(history),
                obs: Observation {
                    frames: conv::frames_view(&arrays),
                    sensors: conv::sensors(sensors),
                    stage: conv::stage(stage),
                },
            };
            let mut routine = self.routine(py);
            let ans = self.lock()?.decide(&point, &mut routine).map_err(|e| lib_err(&e))?;
            ans.map(|d| conv::decision_dict(py, d, self.bridge.as_ref()))
                .transpose()
        })
    }

    /// `default_decide(task, verdict, att) -> {"action", "reflex", ...}` (never fails: a busy library gives up).
    fn default_decide<'py>(
        &self,
        py: Python<'py>,
        task: &Bound<'py, PyAny>,
        verdict: &Bound<'py, PyAny>,
        att: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        guarded("default_decide", || {
            let point = DecisionPoint {
                task: task_id(task),
                verdict: conv::verdict(verdict),
                attempt: conv::attempt(att),
                ..DecisionPoint::default()
            };
            let mut routine = self.routine(py);
            let d = self.lock().map_or_else(
                |_| GiveUpDecision::new(ReflexId::new("default:give_up")).into(),
                |mut lib| lib.default_decide(&point, &mut routine),
            );
            let dict = conv::decision_dict(py, d, self.bridge.as_ref())?;
            // the supervisor reads only the action and the reflex here; the dict has no confidence, like the base hook's
            dict.del_item("confident")?;
            Ok(dict)
        })
    }

    fn __repr__(&self) -> String {
        format!("<jane_lib.Library {}>", self.version)
    }
}

/// Recovery code handed to the supervisor: `run(sup, ex)` runs it once against the live routine.
#[pyclass(frozen, name = "Recovery", module = "jane_lib")]
pub struct PyRecovery {
    inner: Mutex<Option<Recovery<PyRoutine>>>,
    what: &'static str,
    bridge: Option<Py<PyAny>>,
}

impl std::fmt::Debug for PyRecovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyRecovery")
            .field("what", &self.what)
            .finish_non_exhaustive()
    }
}

impl PyRecovery {
    pub(crate) const fn new(r: Recovery<PyRoutine>, what: &'static str, bridge: Option<Py<PyAny>>) -> Self {
        Self {
            inner: Mutex::new(Some(r)),
            what,
            bridge,
        }
    }
}

#[pymethods]
impl PyRecovery {
    #[pyo3(signature = (sup, ex = None))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        sup: Py<PyAny>,
        ex: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = ex; // the executor: recovery code reaches the robot through the routine only
        let taken = match self.inner.lock() {
            Ok(mut g) => g.take(),
            Err(p) => p.into_inner().take(),
        };
        let Some(rec) = taken else {
            return Err(PyRuntimeError::new_err(format!("{} already ran", self.what)));
        };
        let mut routine = PyRoutine::new(sup, self.bridge.as_ref().map(|b| b.clone_ref(py)));
        let report = guarded(self.what, || Ok(rec.run(&mut routine)))?;
        conv::from_json(py, &report)
    }

    fn __repr__(&self) -> String {
        format!("<jane_lib.Recovery {}>", self.what)
    }
}

/// The empty library (`crystal.Library`'s defaults): no answers, and the routine's own give-up at a decision point.
#[derive(Debug, Default)]
struct NullLibrary;

impl Library<PyRoutine> for NullLibrary {
    fn version(&self) -> &'static str {
        "rs-null"
    }
    fn monitor(&mut self, _obs: &Observation<'_>) -> jl_core::HookResult<jl_core::MonitorAnswer> {
        Ok(None)
    }
    fn accept(
        &mut self,
        _q: &AcceptQuery<'_>,
        _r: &mut PyRoutine,
    ) -> jl_core::HookResult<jl_core::AcceptAnswer<PyRoutine>> {
        Ok(None)
    }
    fn decide(&mut self, _p: &DecisionPoint<'_>, _r: &mut PyRoutine) -> jl_core::HookResult<Decision<PyRoutine>> {
        Ok(None)
    }
}

/// The supervisor's crystal config (`sup.ccfg`) as JSON.
fn ccfg(sup: &Bound<'_, PyAny>) -> serde_json::Map<String, serde_json::Value> {
    match sup.getattr("ccfg").map(|c| conv::to_json(&c)) {
        Ok(serde_json::Value::Object(m)) => m,
        Ok(_) | Err(_) => serde_json::Map::new(),
    }
}

/// Says once, in the supervisor's log (`logging` channel `jane_lib`), where the hand checker runs: info on the GPU,
/// a warning with the reason on the CPU. A checker that does not load is reported here and again at each tick.
fn log_checker_device(py: Python<'_>, models: &std::path::Path) {
    let (level, msg) = match jl_r1::checker_device(models) {
        Ok(d) if d.starts_with("gpu") => ("info", format!("hand checker on {d}")),
        Ok(d) => ("warning", format!("hand checker on {d}")),
        Err(e) => ("warning", format!("hand checker does not load: {e}")),
    };
    let logged = py
        .import("logging")
        .and_then(|l| l.call_method1("getLogger", ("jane_lib",)))
        .and_then(|lg| lg.call_method1(level, (msg,)));
    if let Err(e) = logged {
        e.print(py);
    }
}

/// Makes a library for the supervisor `sup`: `library` = `"r1"` (the round-1 port) or `"null"` (no answers);
/// `models` = the package's `models/` directory.
#[pyfunction]
#[pyo3(signature = (sup, library = "r1", models = None))]
fn make(py: Python<'_>, sup: Py<PyAny>, library: &str, models: Option<PathBuf>) -> PyResult<PyLibrary> {
    let cfg = ccfg(sup.bind(py));
    let factory: Factory = match library {
        "null" => Box::new(|| -> Result<BoxedLibrary, LibraryError> { Ok(Box::new(NullLibrary)) }),
        "r1" => {
            let models = models.ok_or_else(|| PyValueError::new_err("the r1 library needs its models directory"))?;
            log_checker_device(py, &models);
            Box::new(move || -> Result<BoxedLibrary, LibraryError> {
                Ok(Box::new(jl_r1::R1::<PyRoutine>::new(&cfg, &models)?))
            })
        }
        other => return Err(PyValueError::new_err(format!("unknown library {other:?}"))),
    };
    PyLibrary::new(factory, sup, None)
}

/// Makes the generic library for the supervisor `sup`: `bridge` = the routine adapter module (its
/// `handle(sup, request_json) -> reply_json`), `models_dir` = the package's `models/` directory.
#[pyfunction]
fn make_generic(py: Python<'_>, sup: Py<PyAny>, bridge: Py<PyAny>, models_dir: PathBuf) -> PyResult<PyLibrary> {
    let mut cfg = ccfg(sup.bind(py));
    // The task id only selects a task module from the linked registry (`jl-tasks/*`); the generic skills never branch
    // on it, and a task with no module gets the full generic set.
    if let Ok(task) = sup.bind(py).getattr("task").and_then(|t| t.extract::<String>()) {
        cfg.insert("task".to_owned(), serde_json::Value::String(task));
    }
    let factory: Factory =
        Box::new(move || jl_skills::make_generic_with::<PyRoutine>(&cfg, &models_dir, jl_tasks::modules()));
    PyLibrary::new(factory, sup, Some(bridge))
}

/// Build facts of this extension (target, profile, versions).
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", env!("CARGO_PKG_VERSION"))?;
    // stamped by ops/build-ext.sh; "unknown" in a plain cargo build
    for (key, value) in [
        ("build_id", option_env!("JL_BUILD_ID")),
        ("git", option_env!("JL_GIT_SHA")),
        ("target", option_env!("JL_TARGET")),
        ("cpu", option_env!("JL_CPU")),
        ("toolchain", option_env!("JL_TOOLCHAIN")),
        ("lock_sha256", option_env!("JL_LOCK_SHA256")),
    ] {
        d.set_item(key, value.unwrap_or("unknown"))?;
    }
    d.set_item("profile", if cfg!(debug_assertions) { "debug" } else { "release" })?;
    Ok(d)
}

/// The hand checker on its own (parity checks against the fit-time code).
#[pyclass(frozen, name = "HandChecker", module = "jane_lib")]
#[derive(Debug)]
pub struct PyHandChecker(jl_skills::checker::HandChecker);

fn one_frame<'a>(arr: &'a numpy::PyReadonlyArray3<'_, u8>) -> PyResult<jl_core::Frame<'a>> {
    use numpy::PyUntypedArrayMethods;
    let shape = arr.shape();
    let (Some(&h), Some(&w), Some(&c)) = (shape.first(), shape.get(1), shape.get(2)) else {
        return Err(PyValueError::new_err("frame must be HxWxC"));
    };
    let ch = jl_core::Channels::from_count(c).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let px = arr.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    jl_core::Frame::new(h, w, ch, px).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymethods]
impl PyHandChecker {
    /// `reuse`: `"exact"` (the default: reuse the last answer for an identical frame or resized image), `"off"`, or
    /// `"delta:<mean abs diff>"`.
    #[new]
    #[pyo3(signature = (models_dir, reuse = "exact"))]
    #[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts arguments as owned values")]
    fn py_new(models_dir: PathBuf, reuse: &str) -> PyResult<Self> {
        use jl_skills::checker::Reuse;
        let reuse = match reuse {
            "off" => Reuse::Off,
            "exact" => Reuse::Exact,
            d => Reuse::Delta(
                d.strip_prefix("delta:")
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(|| PyValueError::new_err(format!("reuse {d:?}: off, exact or delta:<x>")))?,
            ),
        };
        jl_skills::checker::HandChecker::load(&models_dir)
            .map(|c| Self(c.with_reuse(reuse)))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// The 512 backbone features, always computed (no reuse).
    #[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts arguments as owned values")]
    fn features_uncached(&self, py: Python<'_>, frame: numpy::PyReadonlyArray3<'_, u8>) -> PyResult<Vec<f32>> {
        let f = one_frame(&frame)?;
        py.detach(|| self.0.features_uncached(&f))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// How the checker answered so far: calls, frame / input / delta reuse hits, forwards (on the GPU), GPU failures.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.0.stats();
        let d = PyDict::new(py);
        d.set_item("calls", s.calls)?;
        d.set_item("frame_hits", s.frame_hits)?;
        d.set_item("input_hits", s.input_hits)?;
        d.set_item("delta_hits", s.delta_hits)?;
        d.set_item("forwards", s.forwards)?;
        d.set_item("gpu_forwards", s.gpu_forwards)?;
        d.set_item("gpu_failures", s.gpu_failures)?;
        Ok(d)
    }

    /// Where the backbone runs (and on the CPU, why not on the GPU).
    #[getter]
    fn device(&self) -> String {
        self.0.device()
    }

    /// P(hand) of a contiguous HxWx3/4 uint8 frame.
    #[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts arguments as owned values")]
    fn p_hand(&self, py: Python<'_>, frame: numpy::PyReadonlyArray3<'_, u8>) -> PyResult<f64> {
        let f = one_frame(&frame)?;
        py.detach(|| self.0.p_hand(&f))
            .map(jl_core::Prob::get)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// The 512 backbone features.
    #[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts arguments as owned values")]
    fn features(&self, py: Python<'_>, frame: numpy::PyReadonlyArray3<'_, u8>) -> PyResult<Vec<f32>> {
        let f = one_frame(&frame)?;
        py.detach(|| self.0.features(&f))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// The resized frame (height, width, RGB bytes).
    #[expect(clippy::needless_pass_by_value, reason = "PyO3 extracts arguments as owned values")]
    fn resized(&self, frame: numpy::PyReadonlyArray3<'_, u8>) -> PyResult<(usize, usize, Vec<u8>)> {
        let f = one_frame(&frame)?;
        let r = self.0.resized(&f).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((r.height, r.width, r.data))
    }
}

/// The Python module.
#[pymodule]
fn jane_lib(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyLibrary>()?;
    m.add_class::<PyRecovery>()?;
    m.add_class::<PyHandChecker>()?;
    m.add_function(wrap_pyfunction!(make, m)?)?;
    m.add_function(wrap_pyfunction!(make_generic, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    Ok(())
}
