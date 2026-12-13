//! `jl-tasks`: the task modules linked into a build.
//!
//! A task module adds one procedure's facts and inline-check rules on top of the generic skills; a procedure with
//! no module gets the full generic set. Adding a task is a new `jl-tasks/<name>` crate and one line here; nothing
//! outside `jl-tasks/` names a task.
#![forbid(unsafe_code)]

use std::sync::Arc;

use jl_skills::tasks::TaskModule;

/// Every linked task module.
#[must_use]
pub fn modules() -> Vec<Arc<dyn TaskModule>> {
    vec![jl_task_p4a::module()]
}
