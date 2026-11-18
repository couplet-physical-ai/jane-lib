//! `jl-skills`: the task-agnostic skill library (failure stages, recovery strategies, geometry, learned checkers).
//!
//! - [`failures`]: the failure taxonomy's causes and the one adapter from the routine's failure text;
//! - [`ladder`]: recovery strategies, per-class ladders, the bounded memory of a run, the planner;
//! - [`recover`]: the recovery code that carries a plan out through the routine's bridge;
//! - [`geometry`]: plane and sphere fits, the sphere search, the free-spot search, item-list helpers;
//! - [`library`]: the five hooks ([`library::Generic`]);
//! - [`tasks`]: what a task module may declare;
//! - [`checker`]: the hand checker (candle), the hand model of [`library::Generic`];
//! - [`look`]: the look skill's typed answers, asked through the routine bridge.
//!
//! [`make_generic`] is the entry point the Python shim calls. The design is `docs/design-generic.md`; the faithful port of
//! the round-1 library lives in `jl-r1`.
#![forbid(unsafe_code)]

pub mod checker;
pub mod failures;
pub mod geometry;
pub mod ladder;
pub mod library;
pub mod look;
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

impl HandModel for checker::HandChecker {
    fn raw(&mut self, frame: &jl_core::Frame<'_>) -> Result<f64, String> {
        self.p_hand(frame).map(jl_core::Prob::get).map_err(|e| e.to_string())
    }

    fn band(&self) -> (f64, f64) {
        let b = Self::band(self);
        (b.lo().get(), b.hi().get())
    }
}

/// The hand model of a package's `models/` directory (`resnet18.safetensors` and `hand.json`).
///
/// # Errors
/// [`LibraryError`] when the files are missing or malformed.
pub fn hand_model(models: &Path) -> Result<Box<dyn HandModel>, LibraryError> {
    match checker::HandChecker::load(models) {
        Ok(c) => Ok(Box::new(c)),
        Err(e) => Err(e.into()),
    }
}

/// The generic library for one procedure run, with the task modules a build links (the one whose task id is the
/// run's is used).
///
/// # Errors
/// [`LibraryError`] when the hand model does not load.
pub fn make_generic_with<R: Routine + 'static>(
    cfg: &serde_json::Map<String, serde_json::Value>,
    models: &Path,
    modules: Vec<Arc<dyn TaskModule>>,
) -> Result<Box<dyn Library<R> + Send>, LibraryError> {
    let task = task_of(cfg).and_then(|t| modules.into_iter().find(|m| m.task() == t));
    Ok(Box::new(Generic::new(task, Some(hand_model(models)?))))
}

/// The generic library for one procedure run, with no task module.
///
/// # Errors
/// [`LibraryError`] when the hand model does not load.
pub fn make_generic<R: Routine + 'static>(
    cfg: &serde_json::Map<String, serde_json::Value>,
    models: &Path,
) -> Result<Box<dyn Library<R> + Send>, LibraryError> {
    make_generic_with(cfg, models, Vec::new())
}
