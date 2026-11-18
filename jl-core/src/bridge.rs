//! Requests for routine capabilities the pick-and-place [`Routine`](crate::Routine) methods do not model.
//!
//! Boxed items in taught regions, multi-step orders, and the routine's own looking and clearing primitives (which move the
//! robot only through the routine's own planner and checks).
//!
//! Both enums are exhaustive and closed (no catch-all case, unknown fields refused). JSON appears only on the
//! wire inside the Python shim; a library builds and matches these types.
//!
//! The set of requests is owned by the generic skills (jl-skills); changes come as a small PR to jl-core.

use serde::{Deserialize, Serialize};

/// A boxed item the routine perceived (a cuboid: top-face centre, extents, height, yaw).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxItem {
    /// World xyz of the top face centre (m).
    pub center: [f64; 3],
    /// Top-face extents (m).
    pub major: f64,
    /// Top-face extents (m).
    pub minor: f64,
    /// Top above the support (m).
    pub height: f64,
    /// Major axis direction (rad, world).
    pub yaw: f64,
    /// Height-map cells it covers.
    pub cells: u64,
}

/// A taught region of the order (pick, place, aside ...).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    /// Centre (world x, y).
    pub center: [f64; 2],
    /// Half extents (m).
    pub half: [f64; 2],
    /// Work-surface height (m).
    pub surface_z: f64,
}

/// One step of a multi-step order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrderStep {
    /// The item's name in the item master.
    pub item: String,
    /// Item size as it stands (m).
    pub size: [f64; 3],
    /// Region keys this step uses.
    pub regions: Vec<String>,
}

/// A request to the routine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum RoutineRequest {
    /// The order: its steps and the current one.
    Order,
    /// Make step `index` of the order the current one.
    UseStep {
        /// Step index.
        index: u32,
    },
    /// A taught region, widened by `widen` m.
    Region {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
    },
    /// The top camera's look at a region: items seen and the one matching the item master.
    Look {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
    },
    /// A wrist-camera look straight down over a region (optionally near a point).
    WristLook {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
        /// Look near this world point.
        near: Option<[f64; 3]>,
    },
    /// A look behind the items in front of the target.
    LookBehind {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
    },
    /// Push a blocking item aside, away from world y `away_from_y`, by `dist` m.
    PushAside {
        /// The item.
        item: BoxItem,
        /// Push away from this world y.
        away_from_y: f64,
        /// Push distance (m).
        dist: f64,
    },
    /// Move a blocking item to a region.
    MoveAside {
        /// The item.
        item: BoxItem,
        /// Destination region key.
        key: String,
    },
    /// Move the occupant of the place region to another slot.
    Relocate {
        /// The occupant.
        item: BoxItem,
        /// Slot index.
        slot: u32,
    },
    /// Check the placement with the top camera.
    VerifyPlace,
}

/// The routine's reply to a [`RoutineRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RoutineReply {
    /// The order.
    Order {
        /// Its steps.
        steps: Vec<OrderStep>,
        /// The current step.
        current: u32,
    },
    /// A region.
    Region {
        /// The region.
        region: Region,
    },
    /// Items seen by a look, and the index of the one matching the item master.
    Items {
        /// Items seen.
        items: Vec<BoxItem>,
        /// The target among them.
        target: Option<u32>,
    },
    /// A primitive ran: whether it succeeded and the routine's own text.
    Step {
        /// It succeeded.
        ok: bool,
        /// The routine's text.
        reason: String,
    },
    /// The placement check.
    Verified {
        /// The item is placed.
        ok: bool,
        /// The item the check saw.
        item: Option<BoxItem>,
    },
    /// Done (no data).
    Done,
}
