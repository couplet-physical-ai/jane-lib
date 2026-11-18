//! `jl-skills`: the task-agnostic skill library (failure stages, recovery strategies, geometry, learned checkers).
//!
//! Skeleton: the generic skills are written by the jl-generic work item on top of `jl-core`; [`make_generic`] is the
//! entry point the Python shim calls. The faithful port of the round-1 library lives in `jl-r1`.
#![forbid(unsafe_code)]

pub mod checker;

use std::path::Path;

pub use jl_core;
use jl_core::{Library, LibraryError, Routine};

/// The generic library for one procedure run, from the supervisor's config and the package's `models/` directory.
///
/// # Errors
/// [`LibraryError`] while the generic library is not built yet, or when its models do not load.
pub fn make_generic<R: Routine + 'static>(
    cfg: &serde_json::Map<String, serde_json::Value>,
    models: &Path,
) -> Result<Box<dyn Library<R> + Send>, LibraryError> {
    let _ = (cfg, models);
    Err(LibraryError("the generic library is not built yet".to_owned()))
}
