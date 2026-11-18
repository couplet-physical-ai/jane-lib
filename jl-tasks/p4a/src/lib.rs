//! `jl-task-p4a`: what is specific to the P4a procedure (pick the ball from the dish, place it in the boat). The
//! per-task pattern: a task module declares its id, objects and stations and links the generic skills; it holds no
//! decision logic of its own.
#![forbid(unsafe_code)]

use jl_core::{StationId, TaskId};

/// The procedure id.
#[must_use]
pub fn task() -> TaskId {
    TaskId::new("P4a")
}

/// The station the object is picked from.
#[must_use]
pub fn pick_station() -> StationId {
    StationId::new("pick")
}

/// The station the object is placed at.
#[must_use]
pub fn place_station() -> StationId {
    StationId::new("place")
}

/// The object's nominal radius (m): a 25 mm sphere.
pub const OBJECT_RADIUS_M: f64 = 0.0125;
