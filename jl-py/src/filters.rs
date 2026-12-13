//! Candidate filters on the routine instance: its own `pick`, `choose_arm`, `grasp_candidates` and `observe_top`
//! wrapped so each result passes through the library's [`CandidateFilters`]. A filter never raises into the routine:
//! on any error the routine's own result stands.

use std::sync::Arc;

use jl_core::{Arm, Yaw};
use jl_r1::{CandidateFilters, GraspCandidate};
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyList, PyTuple};

use crate::routine::{PyArmChoice, PyObj, PyRoutine, detections};

type Filters = Arc<dyn CandidateFilters<PyRoutine>>;

fn arm_of(v: &Bound<'_, PyAny>) -> Option<Arm> {
    v.extract::<String>().ok().and_then(|s| Arm::parse(&s).ok())
}

fn warn(py: Python<'_>, what: &str, e: &PyErr) {
    let msg = format!(
        "library {what}: {}",
        e.value(py).repr().map_or_else(|_| e.to_string(), |r| r.to_string())
    );
    if let Ok(l) = py
        .import("logging")
        .and_then(|m| m.call_method1("getLogger", ("jane_lib",)))
    {
        let _ = l.call_method1("warning", (msg,));
    }
}

fn wrap_pick(py: Python<'_>, f: Filters, o_pick: Py<PyAny>) -> PyResult<Bound<'_, PyCFunction>> {
    PyCFunction::new_closure(
        py,
        Some(c"pick"),
        None,
        move |args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
            let py = args.py();
            f.pick_begin(args.get_item(0).ok().as_ref().and_then(arm_of));
            let r = o_pick.bind(py).call(args, kwargs);
            f.pick_end();
            r.map(Bound::unbind)
        },
    )
}

fn wrap_choose_arm<'py>(
    py: Python<'py>,
    me: &PyRoutine,
    f: Filters,
    o_ca: Py<PyAny>,
) -> PyResult<Bound<'py, PyCFunction>> {
    let sup_ca = me.clone_ref(py);
    PyCFunction::new_closure(
        py,
        Some(c"choose_arm"),
        None,
        move |args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
            let py = args.py();
            let side = o_ca.bind(py).call(args, kwargs)?;
            let choice = match PyArmChoice::from_args(args, kwargs) {
                Ok(c) => c,
                Err(e) => {
                    warn(py, "choose_arm", &e);
                    return Ok(side.unbind());
                }
            };
            let chosen = arm_of(&side);
            let mut routine = sup_ca.clone_ref(py);
            let new = f.choose_arm(&mut routine, chosen, &choice);
            if new == chosen {
                return Ok(side.unbind());
            }
            Ok(match new {
                Some(a) => a.as_str().into_pyobject(py)?.into_any().unbind(),
                None => py.None(),
            })
        },
    )
}

fn wrap_grasp_candidates<'py>(
    py: Python<'py>,
    me: &PyRoutine,
    f: Filters,
    o_gc: Py<PyAny>,
) -> PyResult<Bound<'py, PyCFunction>> {
    let sup_gc = me.clone_ref(py);
    PyCFunction::new_closure(
        py,
        Some(c"grasp_candidates"),
        None,
        move |args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
            let py = args.py();
            let c = o_gc.bind(py).call(args, kwargs)?;
            let mut items = Vec::new();
            let mut cands = Vec::new();
            let parsed: PyResult<()> = (|| {
                for item in c.try_iter()? {
                    let item = item?;
                    cands.push(GraspCandidate {
                        pose: PyObj(item.get_item(0)?.unbind()),
                        yaw: Yaw::from_rad(item.get_item(1)?.extract()?),
                    });
                    items.push(item);
                }
                Ok(())
            })();
            if let Err(e) = parsed {
                warn(py, "grasp filter", &e);
                return Ok(c.unbind());
            }
            let mut routine = sup_gc.clone_ref(py);
            let Some(keep) = f.grasp_candidates(&mut routine, &cands) else {
                return Ok(c.unbind());
            };
            let mut out = Vec::with_capacity(keep.len());
            for k in keep {
                let Some(orig) = items.get(k.index) else { continue };
                match k.pose {
                    None => out.push(orig.clone()),
                    Some(p) => out.push(PyTuple::new(py, [p.0.into_bound(py), orig.get_item(1)?])?.into_any()),
                }
            }
            Ok(PyList::new(py, out)?.into_any().unbind())
        },
    )
}

fn wrap_observe_top<'py>(
    py: Python<'py>,
    me: &PyRoutine,
    f: Filters,
    o_ot: Py<PyAny>,
) -> PyResult<Bound<'py, PyCFunction>> {
    let sup_ot = me.clone_ref(py);
    PyCFunction::new_closure(
        py,
        Some(c"observe_top"),
        None,
        move |args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>| -> PyResult<Py<PyAny>> {
            let py = args.py();
            let sc = o_ot.bind(py).call(args, kwargs)?;
            if sc.is_none() {
                return Ok(sc.unbind());
            }
            let res: PyResult<()> = (|| {
                let balls = sc.getattr("balls")?;
                let found = detections(&balls)?;
                let mut routine = sup_ot.clone_ref(py);
                if let Some(keep) = f.observe(&mut routine, &found) {
                    let items = keep.iter().map(|&i| balls.get_item(i)).collect::<PyResult<Vec<_>>>()?;
                    sc.setattr("balls", PyList::new(py, items)?)?;
                }
                Ok(())
            })();
            if let Err(e) = res {
                warn(py, "observe filter", &e);
            }
            Ok(sc.unbind())
        },
    )
}

/// Installs the wrappers; `Ok(false)` when the routine has none of these choices (not a pick-and-place routine).
pub(crate) fn install(py: Python<'_>, me: &PyRoutine, st: &Bound<'_, PyAny>, filters: Filters) -> PyResult<bool> {
    for name in ["choose_arm", "grasp_candidates", "observe_top", "pick"] {
        if !st.hasattr(name)? {
            return Ok(false);
        }
    }
    let choose_arm = wrap_choose_arm(py, me, Arc::clone(&filters), st.getattr("choose_arm")?.unbind())?;
    let grasp_candidates =
        wrap_grasp_candidates(py, me, Arc::clone(&filters), st.getattr("grasp_candidates")?.unbind())?;
    let observe_top = wrap_observe_top(py, me, Arc::clone(&filters), st.getattr("observe_top")?.unbind())?;
    let pick = wrap_pick(py, filters, st.getattr("pick")?.unbind())?;
    st.setattr("choose_arm", choose_arm)?;
    st.setattr("grasp_candidates", grasp_candidates)?;
    st.setattr("observe_top", observe_top)?;
    st.setattr("pick", pick)?;
    Ok(true)
}
