//! Requests for routine capabilities the pick-and-place [`Routine`](crate::Routine) methods do not model.
//!
//! What any pick-and-place routine exposes to a library: a description of itself (its family, object model, taught
//! regions and current step), its notes, an arm's tool pose, camera points over a region, its own looks, its own
//! placement check and clearing moves (which move the robot only through the routine's own planner and checks), and
//! the parameters a library may change for the next attempt (regions, object model, grip depth, candidate filters).
//!
//! Both enums are exhaustive and closed (no catch-all case, unknown fields refused). JSON appears only on the wire
//! inside the Python shim (the routine bridge module shipped with the library); a library builds and matches these
//! types.
//!
//! The set of requests is owned by the generic skills (jl-skills); changes come as a small PR to jl-core.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::geometry::Points;
use crate::obs::Note;
use crate::point::Arm;

/// An item the routine perceived: a box's top face (centre, extents, height above the support, yaw); a sphere is
/// reported as its bounding box (extents and height = its diameter).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxItem {
    /// World xyz of the top face centre (a sphere: its centre) (m).
    pub center: [f64; 3],
    /// Top-face extents (m).
    pub major: f64,
    /// Top-face extents (m).
    pub minor: f64,
    /// Top above the support (m).
    pub height: f64,
    /// Major axis direction (rad, world).
    pub yaw: f64,
    /// Height-map cells (or points) it covers.
    pub cells: u64,
    /// Its top face is only partly seen (behind another item, at a region edge).
    #[serde(default)]
    pub partial: bool,
}

/// A taught region (pick, place, aside ...): a rectangle on a work surface.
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

/// The routine family, from what the routine exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutineFamily {
    /// One sphere moved from a pick station to a place station.
    Sphere,
    /// Box items in taught regions, one or more steps.
    Box,
    /// Anything else: a library has the supervisor's actions only.
    Other,
}

/// The object model the routine plans with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObjectModel {
    /// A sphere.
    Sphere {
        /// Radius (m).
        radius: f64,
        /// Mass (kg).
        mass: f64,
    },
    /// A box from the item master.
    Box {
        /// Size as it stands (m).
        size: [f64; 3],
        /// Mass (kg).
        mass: f64,
        /// Which dimensions may stand up (indices into `size`).
        faces: Vec<u8>,
    },
    /// Not known.
    Unknown,
}

/// The current step of an order (box routines).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepInfo {
    /// Its index in the order.
    pub index: u32,
    /// Steps in the order.
    pub count: u32,
    /// Fixed positions the place has (0: one place).
    pub positions: u32,
    /// The region leftovers in the place go to, if the task has one.
    pub clear_region: Option<String>,
    /// The region the place is checked over, if not the place itself.
    pub check_region: Option<String>,
    /// The region a blocking item may be set down in, if the task has one.
    pub aside_region: Option<String>,
    /// Grip depth below the item's top (m, as the routine is set).
    pub grip_depth: f64,
}

/// The routine's description of itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Description {
    /// Its family.
    pub family: RoutineFamily,
    /// The object model.
    pub object: ObjectModel,
    /// Its taught regions by key (box routines: the current step's).
    pub regions: BTreeMap<String, Region>,
    /// The current step (box routines).
    pub step: Option<StepInfo>,
    /// Camera names.
    pub cameras: Vec<String>,
    /// The work order's text, when the supervisor has it.
    pub work_order: Option<String>,
}

/// A square of a zone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Square {
    /// Centre (world x, y).
    pub center: [f64; 2],
    /// Half extents (m).
    pub half: [f64; 2],
}

/// A disc of a zone or a spot to leave out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Disc {
    /// Centre (world x, y).
    pub xy: [f64; 2],
    /// Radius (m).
    pub radius: f64,
}

/// A union of squares and discs on the work surface.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Zone {
    /// Squares.
    pub squares: Vec<Square>,
    /// Discs.
    pub discs: Vec<Disc>,
}

/// Grasp yaws of one arm to leave out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct YawWindow {
    /// The arm.
    pub arm: Arm,
    /// Window centre (rad, world).
    pub center: f64,
    /// Half its width (rad).
    pub half_width: f64,
}

/// Where the item was last seen, for the step it belongs to: the routine uses it when its own look finds nothing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemHint {
    /// The item.
    pub item: BoxItem,
    /// The step it belongs to.
    pub step: u32,
}

/// Data the routine's own candidate choices are filtered by. Each choice keeps the routine's own result when a
/// filter would leave nothing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FilterSet {
    /// Grasp yaws to leave out, per arm.
    pub yaw_windows: Vec<YawWindow>,
    /// The arm the routine tries first (its own planning decides whether it can).
    pub arm_first: Option<Arm>,
    /// Place spots to leave out.
    pub exclude_spots: Vec<Disc>,
    /// Place spots the routine tries first.
    pub prefer_spots: Vec<[f64; 2]>,
    /// The item when the routine's own look misses it.
    pub pick_item: Option<ItemHint>,
    /// Pick detections are kept only inside this zone.
    pub pick_zone: Option<Zone>,
    /// ... and never inside this one.
    pub drop_zone: Option<Zone>,
    /// Fixed place positions to skip (indices into the step's positions).
    pub skip_positions: Vec<u32>,
    /// A step a second view saw done: the routine reports it done on its next attempt.
    pub done_step: Option<u32>,
}

/// A request to the routine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum RoutineRequest {
    /// Its description (current step).
    Describe,
    /// Its notes from index `since`, only the named events (all when empty).
    Notes {
        /// First note index.
        since: u32,
        /// Event names.
        events: Vec<String>,
    },
    /// An arm's tool pose now (encoders and forward kinematics).
    ArmPose {
        /// The arm.
        arm: Arm,
    },
    /// A fresh frame of a camera as world points, inside a region widened by `widen` and between `below` and `above`
    /// its surface, thinned to at most `max_points`.
    Points {
        /// Camera name.
        camera: String,
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
        /// Depth below the surface kept (m).
        below: f64,
        /// Height above the surface kept (m).
        above: f64,
        /// At most this many points.
        max_points: u32,
    },
    /// The routine's own top-camera look at a region: the items seen and the one it takes for the target.
    Look {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
    },
    /// The routine's own wrist-camera look straight down over a region (near a point, with an arm when the routine
    /// needs one); `placed`: looking for the item as placed (its shape only).
    WristLook {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
        /// Look near this world point.
        near: Option<[f64; 2]>,
        /// The arm to look with.
        arm: Option<Arm>,
        /// The item is looked for as placed.
        placed: bool,
    },
    /// The routine's own look behind the items in front of the target.
    LookBehind {
        /// Region key.
        key: String,
        /// Widening (m).
        widen: f64,
    },
    /// The routine's own placement check.
    VerifyPlace,
    /// The routine's own check for something left in the place.
    PlaceLeftover,
    /// The routine's own check for another step's item in the place.
    PlaceOccupant,
    /// Resize a region for the next attempts.
    SetRegionHalf {
        /// Region key.
        key: String,
        /// Half extents (m).
        half: [f64; 2],
    },
    /// Set the sphere model for the next attempts.
    SetObject {
        /// Radius (m).
        radius: f64,
        /// Mass (kg).
        mass: f64,
    },
    /// Set the grip depth for the next attempts.
    SetGripDepth {
        /// Depth below the item's top (m).
        depth: f64,
    },
    /// Replace the candidate filters.
    SetFilters {
        /// The filters.
        filters: FilterSet,
    },
    /// Tell the supervisor its look-wider region is the routine's current pick region.
    MarkSearchRegion,
    /// The routine's own push of a blocking item aside, away from world y `away_from_y`, by `dist` m.
    PushAside {
        /// The item.
        item: BoxItem,
        /// Push away from this world y.
        away_from_y: f64,
        /// Push distance (m).
        dist: f64,
    },
    /// The routine's own move of an item to a region.
    MoveAside {
        /// The item.
        item: BoxItem,
        /// Destination region key.
        key: String,
    },
    /// The routine's own move of another step's item to that step's place.
    Relocate {
        /// The item.
        item: BoxItem,
        /// Its step.
        step: u32,
    },
}

/// The routine's reply to a [`RoutineRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RoutineReply {
    /// Its description.
    Description(Description),
    /// Notes.
    Notes {
        /// The notes, oldest first.
        notes: Vec<Note>,
    },
    /// A tool pose.
    Pose {
        /// Position (world, m).
        position: [f64; 3],
        /// Yaw about world z (rad).
        yaw: f64,
    },
    /// Camera points.
    Points {
        /// The points.
        points: Points,
    },
    /// Items seen by a look, and the index of the one the routine takes for the target.
    Items {
        /// Items seen.
        items: Vec<BoxItem>,
        /// The target among them.
        target: Option<u32>,
    },
    /// The placement check.
    Verified {
        /// The item is placed.
        ok: bool,
        /// The item the check saw.
        item: Option<BoxItem>,
    },
    /// Something left in the place.
    Leftover {
        /// The item, if any.
        item: Option<BoxItem>,
    },
    /// Another step's item in the place.
    Occupant {
        /// The item, if any.
        item: Option<BoxItem>,
        /// Its step.
        step: Option<u32>,
    },
    /// A clearing move ran: whether it succeeded and the routine's own text.
    Step {
        /// It succeeded.
        ok: bool,
        /// The routine's text.
        reason: String,
    },
    /// Done (no data).
    Done,
}
