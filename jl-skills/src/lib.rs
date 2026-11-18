//! `jl-skills`: the task-agnostic skill library (failure stages, recovery strategies, geometry, learned checkers).
//!
//! - [`failures`]: the failure taxonomy's causes and the one adapter from the routine's failure text;
//! - [`ladder`]: recovery strategies, per-class ladders, the bounded memory of a run, the planner;
//! - [`recover`]: the recovery code that carries a plan out through the routine's bridge;
//! - [`geometry`]: plane and sphere fits, the sphere search, the free-spot search, item-list helpers;
//! - [`library`]: the five hooks ([`library::Generic`]);
//! - [`tasks`]: what a task module may declare.
//!
//! [`make_generic`] is the entry point the Python shim calls. The design is `docs/design-generic.md`; the faithful port of
//! the round-1 library lives in `jl-r1`.
#![forbid(unsafe_code)]

pub mod failures;
pub mod geometry;
pub mod ladder;
pub mod library;
pub mod recover;
pub mod tasks;

use std::path::Path;
use std::sync::Arc;

pub use jl_core;
use jl_core::{Library, LibraryError, Routine};

use crate::library::{Generic, HandModel};
use crate::tasks::TaskModule;

/// The task id the shim puts in the config (`cfg["task"]`).
#[must_use]
pub fn task_of(cfg: &serde_json::Map<String, serde_json::Value>) -> Option<&str> {
    cfg.get("task").and_then(serde_json::Value::as_str)
}

/// The hand model of a package's `models/` directory, when it loads.
#[must_use]
pub fn hand_model(models: &Path) -> Option<Box<dyn HandModel>> {
    let _ = models;
    None
}

/// The generic library for one procedure run, with the task modules a build links (the one whose task id is the
/// run's is used).
///
/// # Errors
/// [`LibraryError`] when the library cannot be built.
pub fn make_generic_with<R: Routine + 'static>(
    cfg: &serde_json::Map<String, serde_json::Value>,
    models: &Path,
    modules: Vec<Arc<dyn TaskModule>>,
) -> Result<Box<dyn Library<R> + Send>, LibraryError> {
    let task = task_of(cfg).and_then(|t| modules.into_iter().find(|m| m.task() == t));
    Ok(Box::new(Generic::new(task, hand_model(models))))
}

/// The generic library for one procedure run, with no task module.
///
/// # Errors
/// [`LibraryError`] when the library cannot be built.
pub fn make_generic<R: Routine + 'static>(
    cfg: &serde_json::Map<String, serde_json::Value>,
    models: &Path,
) -> Result<Box<dyn Library<R> + Send>, LibraryError> {
    make_generic_with(cfg, models, Vec::new())
}
