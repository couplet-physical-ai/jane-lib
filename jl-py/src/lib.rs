//! `jane_lib`: the `PyO3` (abi3) shim between the robot's Python supervisor and the Rust bench library.
//!
//! The library package keeps a tiny `rK.py` whose `make(sup)` calls [`make`]; the returned object has the five hooks
//! the supervisor calls (`monitor`, `hold`, `accept`, `decide`, `default_decide`) with the supervisor's own argument
//! lists and answer dicts. Frames are read in place from the supervisor's numpy arrays (no copy when they are
//! contiguous `uint8`) by the hooks that hold the interpreter lock; monitor and hold release it for the checker and
//! read copies (`conv::frames_copied`). Recovery code comes back as a callable `run(sup, ex)` like the supervisor
//! expects.
//!
//! `unsafe`: this crate writes none. It denies `unsafe_code` instead of forbidding it only because the `PyO3` macros
//! expand to `unsafe` FFI glue (documented by `PyO3`); every hand-written line is safe Rust.
#![deny(unsafe_code)]

mod conv;
mod filters;
mod routine;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use jl_core::{
    AcceptQuery, CheckId, Decision, DecisionPoint, ErrorKind, GiveUpDecision, Library, LibraryError, Observation,
    Recovery, ReflexId, TaskId,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub use routine::{Link, PyRoutine};

type BoxedLibrary = Box<dyn Library<PyRoutine> + Send>;
type Factory = Box<dyn Fn() -> Result<BoxedLibrary, LibraryError> + Send + Sync>;

/// The generic library's current hand checker (the factory puts each new one here).
type CheckerSlot = Arc<Mutex<Option<Arc<jl_skills::checker::HandChecker>>>>;

/// Where a library's hand checker can be read from for `Library.checker_stats()`.
enum CheckerSource {
    /// No checker (the empty library).
    None,
    /// The round-1 port's checker, shared by every r1 library of one models directory in the process.
    R1(PathBuf),
    /// The generic library's own checker (a fresh one after a panic made the library start over).
    Generic(CheckerSlot),
}

/// The library object the supervisor holds (`crystal.Library`'s interface).
///
/// Failures are answers of their own: a hook that cannot answer returns `None` (no answer: never a hold, never a
/// confident clear) and the failure is counted by kind, read and reset with `take_errors()` (the closed set of kinds:
/// `jane_lib.ERROR_KINDS`, jl-core's `ErrorKind`):
/// - `panic`: the library panicked (caught here; the library is rebuilt fresh and `resets` counts it);
/// - `input`: a hook argument the shim cannot read (frames that are not images);
/// - the hook's own error, by its kind (`checker`, `non_finite`, `unexpected_reply`, `input`);
/// - `busy`: a hook that arrived while another held the library (a monitor tick from inside a decision's routine
///   calls) gets no answer at once instead of waiting (a held guard cannot cross a released interpreter lock);
/// - `bridge` / `wire`: every routine call that failed through this library's routine views or recovery code,
///   counted once there (a hook that then returns that error adds nothing);
/// - and the library's own counts (`Library::take_errors`: failures it handled and answered anyway).
///
/// The first failure of each kind is also logged (`logging` channel `jane_lib`, warning). `default_decide` always
/// answers (a library that cannot gives up; counted). Recovery code that panics raises `RuntimeError` to the
/// supervisor's executor (a failed recovery) and is counted as `panic`.
#[pyclass(frozen, name = "Library", module = "jane_lib")]
pub struct PyLibrary {
    inner: Mutex<BoxedLibrary>,
    /// Builds a fresh library: after a panic the old one's state is not trusted.
    factory: Factory,
    resets: AtomicU32,
    sup: Py<PyAny>,
    link: Link,
    /// Kinds already logged (each kind's first failure is logged, the rest only counted).
    logged: Mutex<Vec<ErrorKind>>,
    /// The loader's name (`r1`, `r2`, ...) when the loader gave it, else [`Self::build`].
    version: String,
    /// The build that answers (`r1-rs`, `generic-rs-3+gpu+threads=2+reuse=exact`, ...).
    build: String,
    /// Its hand checker, for `checker_stats()`.
    checker: CheckerSource,
}

impl std::fmt::Debug for PyLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyLibrary")
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

fn lib_err(e: &LibraryError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Why a hook did not answer.
#[derive(Debug)]
struct Failure {
    kind: ErrorKind,
    text: String,
}

impl From<LibraryError> for Failure {
    fn from(e: LibraryError) -> Self {
        Self {
            kind: e.kind,
            text: e.text,
        }
    }
}

impl Failure {
    /// A hook argument the shim could not read, or an answer it could not write.
    fn input(e: &PyErr) -> Self {
        Self {
            kind: ErrorKind::Input,
            text: e.to_string(),
        }
    }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|m| (*m).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".to_owned())
}

/// Runs recovery code, turning a Rust panic into `RuntimeError` (an `Exception`: `PyO3`'s own `PanicException`
/// derives from `BaseException` and would unwind the supervisor) and counting it.
fn guarded<T>(what: &str, link: &Link, body: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|payload| {
        link.count(ErrorKind::Panic);
        Err(PyRuntimeError::new_err(format!(
            "jane_lib {what}: the library panicked: {}",
            panic_text(&*payload)
        )))
    })
}

/// The library, or why not.
enum Held<'a> {
    Lib(MutexGuard<'a, BoxedLibrary>),
    /// Another hook holds it.
    Busy,
    /// It was poisoned by a panic and a fresh one could not be built.
    Broken(LibraryError),
}

/// One line in the supervisor's log (`logging` channel `jane_lib`). A logging failure is printed, never raised.
fn log(py: Python<'_>, level: &str, msg: &str) {
    let logged = py
        .import("logging")
        .and_then(|l| l.call_method1("getLogger", ("jane_lib",)))
        .and_then(|lg| lg.call_method1(level, (msg,)));
    if let Err(e) = logged {
        e.print(py);
    }
}

impl PyLibrary {
    fn new(
        factory: Factory,
        sup: Py<PyAny>,
        bridge: Option<Py<PyAny>>,
        loader: Option<String>,
        checker: CheckerSource,
    ) -> PyResult<Self> {
        let inner = factory().map_err(|e| lib_err(&e))?;
        let build = inner.version().to_owned();
        let version = loader.filter(|l| !l.is_empty()).unwrap_or_else(|| build.clone());
        Ok(Self {
            inner: Mutex::new(inner),
            factory,
            resets: AtomicU32::new(0),
            sup,
            link: Link::new(bridge),
            logged: Mutex::new(Vec::new()),
            version,
            build,
            checker,
        })
    }

    /// The library, unless another hook holds it. A library poisoned by a panic is replaced by a fresh one (its
    /// counters and memory start over) and the reset is counted (`resets`).
    fn hold_lib(&self) -> Held<'_> {
        match self.inner.try_lock() {
            Ok(g) => Held::Lib(g),
            Err(TryLockError::WouldBlock) => Held::Busy,
            Err(TryLockError::Poisoned(p)) => {
                let mut g = p.into_inner();
                match (self.factory)() {
                    Ok(fresh) => *g = fresh,
                    Err(e) => return Held::Broken(e),
                }
                self.inner.clear_poison();
                self.resets.fetch_add(1, Ordering::Relaxed);
                Held::Lib(g)
            }
        }
    }

    /// The library for one hook, or the failure (busy, broken).
    fn lib(&self) -> Result<MutexGuard<'_, BoxedLibrary>, Failure> {
        match self.hold_lib() {
            Held::Lib(g) => Ok(g),
            Held::Busy => Err(Failure {
                kind: ErrorKind::Busy,
                text: "another hook holds the library".to_owned(),
            }),
            Held::Broken(e) => Err(e.into()),
        }
    }

    fn routine(&self, py: Python<'_>) -> PyRoutine {
        PyRoutine::new(self.sup.clone_ref(py), self.link.clone_ref(py))
    }

    /// Counts a failure and logs the first of its kind. A routine failure (`bridge`, `wire`) is counted where it
    /// happened, by the routine view the library called (every routine call goes through one), so a hook that
    /// returns it is not counted a second time.
    fn failed(&self, py: Python<'_>, what: &str, f: &Failure) {
        if !matches!(f.kind, ErrorKind::Bridge | ErrorKind::Wire) {
            self.link.count(f.kind);
        }
        let first = {
            let mut seen = self.logged.lock().unwrap_or_else(PoisonError::into_inner);
            let first = !seen.contains(&f.kind);
            if first {
                seen.push(f.kind);
            }
            first
        };
        if first {
            log(
                py,
                "warning",
                &format!("jane_lib {what}: no answer ({}: {}); counted", f.kind.as_str(), f.text),
            );
        }
    }

    /// Runs a hook: its answer, or `None` with the failure counted (a panic is caught here: `panic`).
    fn answer<T>(&self, py: Python<'_>, what: &str, body: impl FnOnce() -> Result<Option<T>, Failure>) -> Option<T> {
        let failure = match catch_unwind(AssertUnwindSafe(body)) {
            Ok(Ok(ans)) => return ans,
            Ok(Err(f)) => f,
            Err(payload) => Failure {
                kind: ErrorKind::Panic,
                text: panic_text(&*payload),
            },
        };
        self.failed(py, what, &failure);
        None
    }
}

fn task_id(task: &Bound<'_, PyAny>) -> Option<TaskId> {
    task.extract::<String>().ok().map(TaskId::new)
}

#[pymethods]
impl PyLibrary {
    /// The library version the shift's results report: the loader's name (`r1`, `r2`, ...), so the results, the
    /// night's records and the library history name the same thing; the build that answers is [`Self::build`].
    #[getter]
    fn version(&self) -> &str {
        &self.version
    }

    /// The build that answers: `r1-rs` (the round-1 port) or `generic-rs-N` with the checker's device and settings
    /// (`generic-rs-3+gpu+threads=2+reuse=exact`); `jane_lib.build_info()` gives the commit and toolchain.
    #[getter]
    fn build(&self) -> &str {
        &self.build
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

    /// How this library's hand checker answered so far (`jane_lib.checker_stats`'s keys, plus `device`: where it runs
    /// and, on the CPU, why), or None for a library with no checker. The round-1 port's checker is shared by every r1
    /// library of its models directory in the process (and loads here if no question loaded it yet); the generic
    /// library has its own, which starts over when a panic made the library start over.
    fn checker_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let (stats, device) = match &self.checker {
            CheckerSource::None => return Ok(None),
            CheckerSource::R1(models) => (
                jl_r1::checker_stats(models).map_err(|e| lib_err(&e))?,
                jl_r1::checker_device(models).map_err(|e| lib_err(&e))?,
            ),
            CheckerSource::Generic(slot) => {
                let c = slot.lock().unwrap_or_else(PoisonError::into_inner).clone();
                match c {
                    Some(c) => (c.stats(), c.device()),
                    None => return Ok(None),
                }
            }
        };
        let d = stats_dict(py, &stats)?;
        d.set_item("device", device)?;
        Ok(Some(d))
    }

    /// The failures since the last call, counted by kind (`{kind: n}`, kinds with no failure left out), then reset:
    /// the shim's own counts merged with the library's (`Library::take_errors`). A library busy at this moment keeps
    /// its own counts for the next call.
    fn take_errors(&self) -> BTreeMap<&'static str, u32> {
        let mut counts = std::mem::take(&mut *self.link.errors.lock().unwrap_or_else(PoisonError::into_inner));
        if let Held::Lib(mut lib) = self.hold_lib() {
            counts.merge(&lib.take_errors());
        }
        counts.take().into_iter().map(|(k, n)| (k.as_str(), n)).collect()
    }

    /// `monitor(frames, sensors, stage) -> {"probs", "hand", "confident"} | None`.
    fn monitor<'py>(
        &self,
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        sensors: &Bound<'py, PyAny>,
        stage: &Bound<'py, PyAny>,
    ) -> Option<Bound<'py, PyDict>> {
        self.answer(py, "monitor", || {
            // the checker runs without the interpreter lock (monitor and hold never call back into Python), so it
            // reads copies of the frames: another Python thread may write into an array it handed over
            let copies = conv::frame_arrays(frames)
                .and_then(|arrays| conv::frames_copied(&arrays))
                .map_err(|e| Failure::input(&e))?;
            let obs = Observation {
                frames: conv::owned_view(&copies).map_err(|e| Failure::input(&e))?,
                sensors: conv::sensors(sensors),
                stage: conv::stage(stage),
            };
            let ans = py.detach(|| self.lib().and_then(|mut lib| lib.monitor(&obs).map_err(Failure::from)))?;
            ans.map(|a| conv::monitor_dict(py, &a))
                .transpose()
                .map_err(|e| Failure::input(&e))
        })
    }

    /// `hold(frames, sensors, stage) -> {"hand", "confident"} | None`.
    fn hold<'py>(
        &self,
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        sensors: &Bound<'py, PyAny>,
        stage: &Bound<'py, PyAny>,
    ) -> Option<Bound<'py, PyDict>> {
        self.answer(py, "hold", || {
            // read without the interpreter lock, as monitor: copies of the frames
            let copies = conv::frame_arrays(frames)
                .and_then(|arrays| conv::frames_copied(&arrays))
                .map_err(|e| Failure::input(&e))?;
            let obs = Observation {
                frames: conv::owned_view(&copies).map_err(|e| Failure::input(&e))?,
                sensors: conv::sensors(sensors),
                stage: conv::stage(stage),
            };
            let ans = py.detach(|| self.lib().and_then(|mut lib| lib.hold(&obs).map_err(Failure::from)))?;
            ans.map(|a| conv::hold_dict(py, &a))
                .transpose()
                .map_err(|e| Failure::input(&e))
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
    ) -> Option<Bound<'py, PyDict>> {
        self.answer(py, "accept", || {
            let arrays = conv::frame_arrays(frames).map_err(|e| Failure::input(&e))?;
            let text = |o: &Bound<'py, PyAny>| o.str().map(|s| s.to_string()).map_err(|e| Failure::input(&e));
            let query = AcceptQuery {
                check: CheckId::new(text(wid)?),
                reason: text(reason)?,
                obs: Observation {
                    frames: conv::frames_view(&arrays).map_err(|e| Failure::input(&e))?,
                    sensors: conv::sensors(sensors),
                    stage: conv::stage(stage),
                },
            };
            let mut routine = self.routine(py);
            let ans = self.lib()?.accept(&query, &mut routine)?;
            ans.map(|a| conv::accept_dict(py, a, &self.link))
                .transpose()
                .map_err(|e| Failure::input(&e))
        })
    }

    /// `decide(task, verdict, att, history, sensors, frames, stage) -> {"action", "reflex", "confident", ...} | None`.
    ///
    /// The history and the sensors are converted for every library, as the typed decision point carries them;
    /// neither built-in library reads them yet. They are kept for the libraries that will: the conversion costs about
    /// 7.5 us a decision with eight history rows and under 1 us a tick for the sensors (aarch64 dev machine).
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
    ) -> Option<Bound<'py, PyDict>> {
        self.answer(py, "decide", || {
            let arrays = conv::frame_arrays(frames).map_err(|e| Failure::input(&e))?;
            let point = DecisionPoint {
                task: task_id(task),
                verdict: conv::verdict(verdict),
                attempt: conv::attempt(att),
                history: conv::history(history),
                obs: Observation {
                    frames: conv::frames_view(&arrays).map_err(|e| Failure::input(&e))?,
                    sensors: conv::sensors(sensors),
                    stage: conv::stage(stage),
                },
            };
            let mut routine = self.routine(py);
            let ans = self.lib()?.decide(&point, &mut routine)?;
            ans.map(|d| conv::decision_dict(py, d, &self.link))
                .transpose()
                .map_err(|e| Failure::input(&e))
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
        let point = DecisionPoint {
            task: task_id(task),
            verdict: conv::verdict(verdict),
            attempt: conv::attempt(att),
            ..DecisionPoint::default()
        };
        let mut routine = self.routine(py);
        let decided = catch_unwind(AssertUnwindSafe(|| {
            self.lib().map(|mut lib| lib.default_decide(&point, &mut routine))
        }))
        .unwrap_or_else(|payload| {
            Err(Failure {
                kind: ErrorKind::Panic,
                text: panic_text(&*payload),
            })
        });
        let d = decided.unwrap_or_else(|f| {
            self.failed(py, "default_decide", &f);
            GiveUpDecision::new(ReflexId::new("default:give_up")).into()
        });
        guarded("default_decide", &self.link, || {
            let dict = conv::decision_dict(py, d, &self.link)?;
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
    link: Link,
}

impl std::fmt::Debug for PyRecovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyRecovery")
            .field("what", &self.what)
            .finish_non_exhaustive()
    }
}

impl PyRecovery {
    pub(crate) const fn new(r: Recovery<PyRoutine>, what: &'static str, link: Link) -> Self {
        Self {
            inner: Mutex::new(Some(r)),
            what,
            link,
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
        let mut routine = PyRoutine::new(sup, self.link.clone_ref(py));
        let report = guarded(self.what, &self.link, || Ok(rec.run(&mut routine)))?;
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

/// The supervisor's crystal config (`sup.ccfg`) as JSON: none when it has none (as the original's
/// `getattr(sup, "ccfg", {}) or {}`); a value that is not a mapping is logged and read as none.
fn ccfg(sup: &Bound<'_, PyAny>) -> serde_json::Map<String, serde_json::Value> {
    let Ok(c) = sup.getattr("ccfg") else {
        return serde_json::Map::new();
    };
    match conv::to_json(&c) {
        serde_json::Value::Object(m) => m,
        serde_json::Value::Null => serde_json::Map::new(),
        other @ (serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_)
        | serde_json::Value::Array(_)) => {
            let what = if other.is_array() {
                "a list"
            } else if other.is_string() {
                "a string"
            } else {
                "a scalar"
            };
            log(
                sup.py(),
                "warning",
                &format!("sup.ccfg is {what}, not a mapping: no config read"),
            );
            serde_json::Map::new()
        }
    }
}

/// Says once, in the supervisor's log (`logging` channel `jane_lib`), where the hand checker runs: info on the GPU,
/// a warning with the reason on the CPU. A checker that does not load is reported here and again at each tick.
fn log_checker_device(py: Python<'_>, models: &std::path::Path) {
    // once per process and models directory: every library of one models directory shares one checker
    static LOGGED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    {
        let mut seen = LOGGED.lock().unwrap_or_else(PoisonError::into_inner);
        if seen.iter().any(|p| p == models) {
            return;
        }
        seen.push(models.to_owned());
    }
    let (level, msg) = match jl_r1::checker_device(models) {
        Ok(d) if d.starts_with("gpu") => ("info", format!("hand checker on {d}")),
        Ok(d) => ("warning", format!("hand checker on {d}")),
        Err(e) => ("warning", format!("hand checker does not load: {e}")),
    };
    log(py, level, &msg);
}

/// Logs the hand checker's settings in the environment that cannot be read (`JL_CHECKER_DEVICE`, `_THREADS`,
/// `_REUSE`: each replaced by its default; logged once per process and value) and counts each as `input` on `lib`, so
/// every library made under them reports them in its first `take_errors()`; never silently.
fn count_env_problems(py: Python<'_>, lib: &PyLibrary) {
    static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    for problem in jl_skills::checker::env_problems() {
        lib.link.count(ErrorKind::Input);
        let text = problem.to_string();
        let first = {
            let mut seen = LOGGED.lock().unwrap_or_else(PoisonError::into_inner);
            let first = !seen.contains(&text);
            if first {
                seen.push(text.clone());
            }
            first
        };
        if first {
            log(
                py,
                "warning",
                &format!("hand checker setting: {text}; counted as input"),
            );
        }
    }
}

/// Whether the round-1 port decides for the procedure `task` (its own gate, `jl_r1::decides_for`).
///
/// The hybrid package's loader makes the round-1 port for such a procedure and the generic library for every other.
#[pyfunction]
#[pyo3(signature = (task = None))]
fn r1_decides(task: Option<&str>) -> bool {
    jl_r1::decides_for(task)
}

/// Makes a library for the supervisor `sup`: `library` = `"r1"` (the round-1 port) or `"null"` (no answers);
/// `models` = the package's `models/` directory; `loader` = the loader module's name (`r1`, `r2`, ...), reported as
/// the library's `version`.
#[pyfunction]
#[pyo3(signature = (sup, library = "r1", models = None, loader = None))]
fn make(
    py: Python<'_>,
    sup: Py<PyAny>,
    library: &str,
    models: Option<PathBuf>,
    loader: Option<String>,
) -> PyResult<PyLibrary> {
    let cfg = ccfg(sup.bind(py));
    let (factory, checker): (Factory, CheckerSource) = match library {
        "null" => (
            Box::new(|| -> Result<BoxedLibrary, LibraryError> { Ok(Box::new(NullLibrary)) }),
            CheckerSource::None,
        ),
        "r1" => {
            let models = models.ok_or_else(|| PyValueError::new_err("the r1 library needs its models directory"))?;
            log_checker_device(py, &models);
            let source = CheckerSource::R1(models.clone());
            (
                Box::new(move || -> Result<BoxedLibrary, LibraryError> {
                    Ok(Box::new(jl_r1::R1::<PyRoutine>::new(&cfg, &models)?))
                }),
                source,
            )
        }
        other => return Err(PyValueError::new_err(format!("unknown library {other:?}"))),
    };
    let checks = !matches!(checker, CheckerSource::None);
    let lib = PyLibrary::new(factory, sup, None, loader, checker)?;
    if checks {
        count_env_problems(py, &lib);
    }
    Ok(lib)
}

/// Makes the generic library for the supervisor `sup`: `bridge` = the routine adapter module (its
/// `handle(sup, request_json) -> reply_json`), `models_dir` = the package's `models/` directory, `loader` = the
/// loader module's name (`r1`, `r2`, ...), reported as the library's `version`.
#[pyfunction]
#[pyo3(signature = (sup, bridge, models_dir, loader = None))]
fn make_generic(
    py: Python<'_>,
    sup: Py<PyAny>,
    bridge: Py<PyAny>,
    models_dir: PathBuf,
    loader: Option<String>,
) -> PyResult<PyLibrary> {
    let mut cfg = ccfg(sup.bind(py));
    // The task id only selects a task module from the linked registry (`jl-tasks/*`); the generic skills never branch
    // on it, and a task with no module gets the full generic set.
    if let Ok(task) = sup.bind(py).getattr("task").and_then(|t| t.extract::<String>()) {
        cfg.insert("task".to_owned(), serde_json::Value::String(task));
    }
    let slot: CheckerSlot = Arc::new(Mutex::new(None));
    let current = Arc::clone(&slot);
    let factory: Factory = Box::new(move || {
        let checker = Arc::new(jl_skills::hand_model(&models_dir)?);
        *current.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&checker));
        Ok(jl_skills::make_generic_on::<PyRoutine>(
            &cfg,
            checker,
            jl_tasks::modules(),
        ))
    });
    let lib = PyLibrary::new(factory, sup, Some(bridge), loader, CheckerSource::Generic(slot))?;
    count_env_problems(py, &lib);
    Ok(lib)
}

/// Build facts of this extension (target, profile, versions).
fn stats_dict<'py>(py: Python<'py>, s: &jl_skills::checker::CheckerStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("calls", s.calls)?;
    d.set_item("frame_hits", s.frame_hits)?;
    d.set_item("input_hits", s.input_hits)?;
    d.set_item("delta_hits", s.delta_hits)?;
    d.set_item("forwards", s.forwards)?;
    d.set_item("gpu_forwards", s.gpu_forwards)?;
    d.set_item("gpu_failures", s.gpu_failures)?;
    d.set_item("gpu_bytes", s.gpu_bytes)?;
    // the GPU the checker loaded on (None on the CPU): what its numbers depend on besides the code
    d.set_item("gpu_sms", s.gpu.map(|g| g.sms))?;
    d.set_item("gpu_cc", s.gpu.map(|g| format!("{}.{}", g.compute.0, g.compute.1)))?;
    d.set_item("gpu_driver", s.gpu.map(|g| g.driver))?;
    Ok(d)
}

/// How the r1 library's hand checker for `models` answered so far in this process (every r1 library of one models
/// directory shares it): calls, frame / input / delta reuse hits, forwards (on the GPU), GPU failures, the GPU
/// backbone's device memory, and the GPU it loaded on (multiprocessors, compute capability, driver; None on the CPU).
#[pyfunction]
#[expect(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts the argument as an owned path"
)]
fn checker_stats(py: Python<'_>, models: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let s = jl_r1::checker_stats(&models).map_err(|e| lib_err(&e))?;
    stats_dict(py, &s)
}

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
        let reuse = jl_skills::checker::Reuse::parse(reuse)
            .ok_or_else(|| PyValueError::new_err(format!("reuse {reuse:?}: off, exact or delta:<x>, x >= 0")))?;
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
        stats_dict(py, &self.0.stats())
    }

    /// The confidence band `(lo, hi)`: confident iff `p < lo` or `p >= hi`.
    const fn band(&self) -> (f64, f64) {
        let b = self.0.band();
        (b.lo().get(), b.hi().get())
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
    // the closed set of failure kinds `Library.take_errors()` counts (jl-core's ErrorKind, in order)
    m.add("ERROR_KINDS", ErrorKind::ALL.map(ErrorKind::as_str).to_vec())?;
    m.add_class::<PyLibrary>()?;
    m.add_class::<PyRecovery>()?;
    m.add_class::<PyHandChecker>()?;
    m.add_function(wrap_pyfunction!(make, m)?)?;
    m.add_function(wrap_pyfunction!(make_generic, m)?)?;
    m.add_function(wrap_pyfunction!(r1_decides, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(checker_stats, m)?)?;
    Ok(())
}
