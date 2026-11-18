//! `jl-task-p4a`: what is specific to the P4a procedure (pick the ball from its dish, place it in the boat).
//!
//! The per-task pattern: a task module declares only what the generic skills cannot know from the routine (here: the
//! radius band of the balls the bench uses, and the wrist camera's centring check rule) and holds no decision logic of
//! its own. A task with no module gets the generic skills as they are.
#![forbid(unsafe_code)]

use std::sync::Arc;

use jl_core::{StationId, TaskId};
use jl_skills::tasks::{CheckRule, TaskModule};

/// The procedure id.
#[must_use]
pub fn task() -> TaskId {
    TaskId::new(TASK)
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

/// The procedure id text.
pub const TASK: &str = "P4a";
/// The object's nominal radius (m): a 25 mm sphere.
pub const OBJECT_RADIUS_M: f64 = 0.0125;
/// The radii of the balls this bench uses (m): a ball of another size may be in the dish.
pub const RADIUS_BAND_M: (f64, f64) = (0.007, 0.017);
/// The wrist camera's centring check: its id.
pub const CENTRING_CHECK: &str = "T1.recentre_iterate";
/// Go on when the ball is at most this far off the aim (mm).
pub const CENTRING_GO_MM: f64 = 4.0;
/// Stop when it is at least this far off (mm); between the two the rule is not sure.
pub const CENTRING_STOP_MM: f64 = 6.0;

/// The P4a task module.
#[derive(Debug, Clone, Copy, Default)]
pub struct P4a;

/// The number after "still " and before " mm" in the routine's centring text.
fn off_aim_mm(reason: &str) -> Option<f64> {
    let (_, after) = reason.split_once("still ")?;
    let (num, _) = after.split_once(" mm")?;
    num.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

impl TaskModule for P4a {
    fn task(&self) -> &str {
        TASK
    }

    fn radius_band(&self, _r0: f64) -> Option<(f64, f64)> {
        Some(RADIUS_BAND_M)
    }

    fn accept(&self, check: &str, reason: &str) -> Option<CheckRule> {
        if check != CENTRING_CHECK {
            return None;
        }
        let mm = off_aim_mm(reason)?;
        Some(if mm <= CENTRING_GO_MM {
            CheckRule {
                go_on: true,
                p: 0.85,
                confident: true,
                rule: "p4a:centred<=4mm".to_owned(),
            }
        } else if mm >= CENTRING_STOP_MM {
            CheckRule {
                go_on: false,
                p: 0.15,
                confident: true,
                rule: "p4a:centred>=6mm".to_owned(),
            }
        } else {
            CheckRule {
                go_on: true,
                p: 0.55,
                confident: false,
                rule: "p4a:centred:unsure".to_owned(),
            }
        })
    }
}

/// The module, for a build's module list.
#[must_use]
pub fn module() -> Arc<dyn TaskModule> {
    Arc::new(P4a)
}
