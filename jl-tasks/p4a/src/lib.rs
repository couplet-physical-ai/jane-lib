//! `jl-task-p4a`: what is specific to the P4a procedure (pick the ball from its dish, place it in the boat).
//!
//! The per-task pattern: a task module declares only what the generic skills cannot know from the routine (here: the
//! radius band of the balls the bench uses, and the wrist camera's centring check rule) and holds no decision logic of
//! its own. A task with no module gets the generic skills as they are.
#![forbid(unsafe_code)]

use std::sync::Arc;

use jl_core::{CheckId, Confidence, Metres, Prob, RuleId, StationId, TaskId};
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
/// The object's nominal radius: a 25 mm sphere.
pub const OBJECT_RADIUS: Metres = Metres::new(0.0125);
/// The radii of the balls this bench uses: a ball of another size may be in the dish.
pub const RADIUS_BAND: (Metres, Metres) = (Metres::new(0.007), Metres::new(0.017));
/// The wrist camera's centring check: its id.
pub const CENTRING_CHECK: &str = "T1.recentre_iterate";
/// Go on when the ball is at most this far off the aim.
pub const CENTRING_GO: Metres = Metres::new(0.004);
/// Stop when it is at least this far off; between the two the rule is not sure.
pub const CENTRING_STOP: Metres = Metres::new(0.006);
/// P(going on is right) when centred, off the aim, and in between.
pub const CENTRING_P: (f64, f64, f64) = (0.85, 0.15, 0.55);

/// The P4a task module.
#[derive(Debug, Clone, Copy, Default)]
pub struct P4a;

/// The distance after "still " and before " mm" in the routine's centring text.
fn off_aim(reason: &str) -> Option<Metres> {
    let (_, after) = reason.split_once("still ")?;
    let (num, _) = after.split_once(" mm")?;
    num.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Metres::from_mm)
}

fn rule(go_on: bool, p: f64, confidence: Confidence, id: &str) -> Option<CheckRule> {
    Some(CheckRule {
        go_on,
        p: Prob::new(p).ok()?,
        confidence,
        rule: RuleId::new(id),
    })
}

impl TaskModule for P4a {
    fn task(&self) -> TaskId {
        task()
    }

    fn radius_band(&self, _r0: Metres) -> Option<(Metres, Metres)> {
        Some(RADIUS_BAND)
    }

    fn accept(&self, check: &CheckId, reason: &str) -> Option<CheckRule> {
        if check.as_str() != CENTRING_CHECK {
            return None;
        }
        let off = off_aim(reason)?;
        let (p_go, p_stop, p_unsure) = CENTRING_P;
        if off <= CENTRING_GO {
            rule(true, p_go, Confidence::Confident, "p4a:centred<=4mm")
        } else if off >= CENTRING_STOP {
            rule(false, p_stop, Confidence::Confident, "p4a:centred>=6mm")
        } else {
            rule(true, p_unsure, Confidence::Unsure, "p4a:centred:unsure")
        }
    }
}

/// The module, for a build's module list.
#[must_use]
pub fn module() -> Arc<dyn TaskModule> {
    Arc::new(P4a)
}
