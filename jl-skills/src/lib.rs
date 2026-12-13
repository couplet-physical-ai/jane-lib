//! `jl-skills`: the task-agnostic skill library (failure stages, recovery strategies, geometry, learned checkers).
//!
//! - [`failures`]: the failure taxonomy's causes and the one adapter from the routine's failure text;
//! - [`ladder`]: recovery strategies, per-class ladders, the bounded memory of a run, the planner;
//! - [`recover`]: the recovery code that carries a plan out through the routine's bridge;
//! - [`geometry`]: plane and sphere fits, the sphere search, the free-spot search, item-list helpers;
//! - [`library`]: the five hooks ([`library::Generic`]);
//! - [`tasks`]: what a task module may declare;
//! - [`checker`]: the hand checker, the hand model of [`library::Generic`];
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
    fn p_hand(&mut self, frame: &jl_core::Frame<'_>) -> Result<jl_core::Prob, checker::CheckerError> {
        Self::p_hand(self, frame)
    }

    fn band(&self) -> jl_core::Band {
        Self::band(self)
    }

    fn device(&self) -> &'static str {
        if Self::device(self).starts_with("gpu") {
            "gpu"
        } else {
            "cpu"
        }
    }

    fn settings(&self) -> Option<String> {
        Some(Self::settings(self))
    }
}

/// One checker shared with whoever reports on it (the shim's `Library.checker_stats()`).
impl HandModel for Arc<checker::HandChecker> {
    fn p_hand(&mut self, frame: &jl_core::Frame<'_>) -> Result<jl_core::Prob, checker::CheckerError> {
        checker::HandChecker::p_hand(self, frame)
    }

    fn band(&self) -> jl_core::Band {
        checker::HandChecker::band(self)
    }

    fn device(&self) -> &'static str {
        HandModel::device(&**self)
    }

    fn settings(&self) -> Option<String> {
        HandModel::settings(&**self)
    }
}

/// The hand checker of a package's `models/` directory (`resnet18.safetensors` and `hand.json`).
///
/// # Errors
/// [`LibraryError`] when the files are missing or malformed.
pub fn hand_model(models: &Path) -> Result<checker::HandChecker, LibraryError> {
    checker::HandChecker::load(models).map_err(LibraryError::from)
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
    Ok(make_generic_on(cfg, Arc::new(hand_model(models)?), modules))
}

/// The generic library for one procedure run on a loaded hand checker (shared with the caller, who may report on it:
/// [`checker::HandChecker::stats`]), with the task modules a build links.
#[must_use]
pub fn make_generic_on<R: Routine + 'static>(
    cfg: &serde_json::Map<String, serde_json::Value>,
    checker: Arc<checker::HandChecker>,
    modules: Vec<Arc<dyn TaskModule>>,
) -> Box<dyn Library<R> + Send> {
    let task = task_of(cfg).and_then(|t| modules.into_iter().find(|m| m.task().as_str() == t));
    Box::new(Generic::new(task, checker))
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
