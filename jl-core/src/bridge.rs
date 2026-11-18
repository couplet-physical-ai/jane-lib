//! Requests for routine capabilities the pick-and-place [`Routine`](crate::Routine) methods do not model.
//!
//! What any pick-and-place routine exposes to a library: a description of itself (its family, object model, taught
//! regions and current step), what its notes say of the last attempt, an arm's tool pose, camera points over a region,
//! its own looks, its own placement check and clearing moves (which move the robot only through the routine's own
//! planner and checks), and the parameters a library may change for the next attempt (regions, object model, grip
//! depth, candidate filters, a step seen done).
//!
//! Each request is a type paired with its reply type ([`Request`]); a library sends one with
//! [`Routine::ask`](crate::Routine::ask) and gets the typed reply, or an [`AskError`] (the routine raised, or answered
//! with another kind). Both wire enums are exhaustive and closed (no catch-all case, unknown fields refused). JSON
//! appears only on the wire inside the Python shim (the routine bridge module shipped with the library); a library
//! builds and matches these types. Lengths are metres and angles radians on the wire (each field says).
//!
//! The set of requests is owned by the generic skills (jl-skills); changes come as a small PR to jl-core.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::errors::ErrorKind;
use crate::geometry::Points;
use crate::point::Arm;
use crate::routine::RoutineError;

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
    /// Where the robot stands: the midpoint of its arm bases (world x, y), when the routine says.
    #[serde(default)]
    pub robot_xy: Option<[f64; 2]>,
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

/// Data the routine's own candidate choices are filtered by.
///
/// Each choice keeps the routine's own result when a filter would leave nothing. A set made for one step of an order
/// (`step`) applies only while the routine is at that step; a set with no step (a one-step routine) always applies.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FilterSet {
    /// The step the set was made for (None: every step).
    pub step: Option<u32>,
    /// Grasp yaws to leave out, per arm.
    pub yaw_windows: Vec<YawWindow>,
    /// The arm the routine's own arm choice considers first (its own planning decides whether it can).
    pub arm_first: Option<Arm>,
    /// Place spots to leave out.
    pub exclude_spots: Vec<Disc>,
    /// Place spots the routine tries first, best first.
    pub prefer_spots: Vec<[f64; 2]>,
    /// The item when the routine's own look misses it.
    pub pick_item: Option<ItemHint>,
    /// Pick detections are kept only inside this zone.
    pub pick_zone: Option<Zone>,
    /// ... and never inside this one.
    pub drop_zone: Option<Zone>,
    /// Fixed place positions to skip (indices into the step's positions).
    pub skip_positions: Vec<u32>,
}

// ------------------------------------------------------------------------------------------------ requests

/// The routine's description of itself (current step). Reply: [`Description`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Describe;

/// What the routine's notes say of its last attempt. Reply: [`AttemptFacts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LastAttempt;

/// An arm's tool pose now (encoders and forward kinematics). Reply: [`ToolPose`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmPose {
    /// The arm.
    pub arm: Arm,
}

/// A fresh frame of a camera as world points, inside a region widened by `widen` and between `below` and `above`
/// its surface, thinned to at most `max_points`. Reply: [`PointCloud`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraPoints {
    /// Camera name.
    pub camera: String,
    /// Region key.
    pub key: String,
    /// Widening (m).
    pub widen: f64,
    /// Depth below the surface kept (m).
    pub below: f64,
    /// Height above the surface kept (m).
    pub above: f64,
    /// At most this many points.
    pub max_points: u32,
}

/// The routine's own top-camera look at a region: the items seen and the one it takes for the target. Reply:
/// [`Items`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Look {
    /// Region key.
    pub key: String,
    /// Widening (m).
    pub widen: f64,
}

/// The routine's own wrist-camera look straight down over a region (near a point, with an arm when the routine needs
/// one); `placed`: looking for the item as placed (its shape only). Reply: [`Items`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WristLook {
    /// Region key.
    pub key: String,
    /// Widening (m).
    pub widen: f64,
    /// Look near this world point.
    pub near: Option<[f64; 2]>,
    /// The arm to look with.
    pub arm: Option<Arm>,
    /// The item is looked for as placed.
    pub placed: bool,
}

/// The routine's own look behind the items in front of the target. Reply: [`Items`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookBehind {
    /// Region key.
    pub key: String,
    /// Widening (m).
    pub widen: f64,
}

/// The routine's own placement check. Reply: [`Verified`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyPlace;

/// The routine's own check for something left in the place. Reply: [`Leftover`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaceLeftover;

/// The routine's own check for another step's item in the place. Reply: [`Occupant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaceOccupant;

/// Resize a region for the next attempts. Reply: done.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetRegionHalf {
    /// Region key.
    pub key: String,
    /// Half extents (m).
    pub half: [f64; 2],
}

/// Set the sphere model for the next attempts. Reply: done.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetObject {
    /// Radius (m).
    pub radius: f64,
    /// Mass (kg).
    pub mass: f64,
}

/// Set the grip depth for the next attempts. Reply: done.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetGripDepth {
    /// Depth below the item's top (m).
    pub depth: f64,
}

/// Replace the candidate filters. Reply: done.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetFilters {
    /// The filters.
    pub filters: FilterSet,
}

/// Tell the supervisor its look-wider region is the routine's current pick region. Reply: done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkSearchRegion;

/// A second view saw step `step` done: the routine reports that step done on its next attempt there (once), with a
/// note. Reply: done.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkStepDone {
    /// The step.
    pub step: u32,
}

/// The routine's own push of a blocking item aside, away from world y `away_from_y`, by `dist` m. Reply:
/// [`StepOutcome`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PushAside {
    /// The item.
    pub item: BoxItem,
    /// Push away from this world y.
    pub away_from_y: f64,
    /// Push distance (m).
    pub dist: f64,
}

/// The routine's own move of an item to a region. Reply: [`StepOutcome`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoveAside {
    /// The item.
    pub item: BoxItem,
    /// Destination region key.
    pub key: String,
}

/// The routine's own move of another step's item to that step's place. Reply: [`StepOutcome`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relocate {
    /// The item.
    pub item: BoxItem,
    /// Its step.
    pub step: u32,
}

/// A request to the routine (the wire form: `{"op": <snake_case name>, ...fields}`). A library builds the request
/// types and calls [`crate::Routine::ask`], which pairs each with its reply type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum RoutineRequest {
    /// [`Describe`].
    Describe,
    /// [`LastAttempt`].
    LastAttempt,
    /// [`ArmPose`].
    ArmPose(ArmPose),
    /// [`CameraPoints`].
    Points(CameraPoints),
    /// [`Look`].
    Look(Look),
    /// [`WristLook`].
    WristLook(WristLook),
    /// [`LookBehind`].
    LookBehind(LookBehind),
    /// [`VerifyPlace`].
    VerifyPlace,
    /// [`PlaceLeftover`].
    PlaceLeftover,
    /// [`PlaceOccupant`].
    PlaceOccupant,
    /// [`SetRegionHalf`].
    SetRegionHalf(SetRegionHalf),
    /// [`SetObject`].
    SetObject(SetObject),
    /// [`SetGripDepth`].
    SetGripDepth(SetGripDepth),
    /// [`SetFilters`].
    SetFilters(SetFilters),
    /// [`MarkSearchRegion`].
    MarkSearchRegion,
    /// [`MarkStepDone`].
    MarkStepDone(MarkStepDone),
    /// [`PushAside`].
    PushAside(PushAside),
    /// [`MoveAside`].
    MoveAside(MoveAside),
    /// [`Relocate`].
    Relocate(Relocate),
}

impl RoutineRequest {
    /// The wire name (`op`).
    #[must_use]
    pub const fn op(&self) -> &'static str {
        match self {
            Self::Describe => "describe",
            Self::LastAttempt => "last_attempt",
            Self::ArmPose(_) => "arm_pose",
            Self::Points(_) => "points",
            Self::Look(_) => "look",
            Self::WristLook(_) => "wrist_look",
            Self::LookBehind(_) => "look_behind",
            Self::VerifyPlace => "verify_place",
            Self::PlaceLeftover => "place_leftover",
            Self::PlaceOccupant => "place_occupant",
            Self::SetRegionHalf(_) => "set_region_half",
            Self::SetObject(_) => "set_object",
            Self::SetGripDepth(_) => "set_grip_depth",
            Self::SetFilters(_) => "set_filters",
            Self::MarkSearchRegion => "mark_search_region",
            Self::MarkStepDone(_) => "mark_step_done",
            Self::PushAside(_) => "push_aside",
            Self::MoveAside(_) => "move_aside",
            Self::Relocate(_) => "relocate",
        }
    }
}

// ------------------------------------------------------------------------------------------------ replies

/// What the routine's notes say of its last attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptFacts {
    /// The arm it moved last, if any.
    pub arm: Option<Arm>,
    /// It planned (or reached) a pre-grasp.
    pub approached: bool,
}

/// A tool pose.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolPose {
    /// Position (world, m).
    pub position: [f64; 3],
    /// Yaw about world z (rad).
    pub yaw: f64,
}

/// Camera points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointCloud {
    /// The points.
    pub points: Points,
}

/// Items seen by a look, and the index of the one the routine takes for the target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Items {
    /// Items seen.
    pub items: Vec<BoxItem>,
    /// The target among them.
    pub target: Option<u32>,
}

impl Items {
    /// The target item (None when there is none or its index is out of range).
    #[must_use]
    pub fn target_item(&self) -> Option<BoxItem> {
        self.target
            .and_then(|t| usize::try_from(t).ok())
            .and_then(|t| self.items.get(t).copied())
    }
}

/// The placement check.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Verified {
    /// The item is placed.
    pub ok: bool,
    /// The item the check saw.
    pub item: Option<BoxItem>,
}

/// Something left in the place.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leftover {
    /// The item, if any.
    pub item: Option<BoxItem>,
}

/// Another step's item in the place.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Occupant {
    /// The item, if any.
    pub item: Option<BoxItem>,
    /// Its step.
    pub step: Option<u32>,
}

/// A clearing move ran: whether it succeeded and the routine's own text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepOutcome {
    /// It succeeded.
    pub ok: bool,
    /// The routine's text.
    pub reason: String,
}

/// The routine's reply to a [`RoutineRequest`] (the wire form: `{"kind": <snake_case name>, ...fields}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RoutineReply {
    /// [`Description`].
    Description(Description),
    /// [`AttemptFacts`].
    Attempt(AttemptFacts),
    /// [`ToolPose`].
    Pose(ToolPose),
    /// [`PointCloud`].
    Points(PointCloud),
    /// [`Items`].
    Items(Items),
    /// [`Verified`].
    Verified(Verified),
    /// [`Leftover`].
    Leftover(Leftover),
    /// [`Occupant`].
    Occupant(Occupant),
    /// [`StepOutcome`].
    Step(StepOutcome),
    /// Done (no data).
    Done,
}

impl RoutineReply {
    /// The wire name (`kind`).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Description(_) => "description",
            Self::Attempt(_) => "attempt",
            Self::Pose(_) => "pose",
            Self::Points(_) => "points",
            Self::Items(_) => "items",
            Self::Verified(_) => "verified",
            Self::Leftover(_) => "leftover",
            Self::Occupant(_) => "occupant",
            Self::Step(_) => "step",
            Self::Done => "done",
        }
    }
}

// ------------------------------------------------------------------------------------------------ pairing

/// A request type paired with its reply type: [`crate::Routine::ask`] sends it and returns the typed reply, or one
/// [`AskError::UnexpectedReply`] when the routine answers with another kind.
pub trait Request: Into<RoutineRequest> {
    /// The reply type.
    type Reply;

    /// The typed reply, when `reply` is of this request's kind (None: another kind).
    fn reply(reply: RoutineReply) -> Option<Self::Reply>;
}

macro_rules! paired {
    ($req:ident unit => $kind:ident($reply:ty)) => {
        impl From<$req> for RoutineRequest {
            fn from(_: $req) -> Self {
                Self::$req
            }
        }
        paired!(@reply $req => $kind($reply));
    };
    ($req:ident unit => done) => {
        impl From<$req> for RoutineRequest {
            fn from(_: $req) -> Self {
                Self::$req
            }
        }
        paired!(@done $req);
    };
    ($req:ident as $op:ident => $kind:ident($reply:ty)) => {
        impl From<$req> for RoutineRequest {
            fn from(q: $req) -> Self {
                Self::$op(q)
            }
        }
        paired!(@reply $req => $kind($reply));
    };
    ($req:ident as $op:ident => done) => {
        impl From<$req> for RoutineRequest {
            fn from(q: $req) -> Self {
                Self::$op(q)
            }
        }
        paired!(@done $req);
    };
    (@reply $req:ident => $kind:ident($reply:ty)) => {
        impl Request for $req {
            type Reply = $reply;
            fn reply(reply: RoutineReply) -> Option<$reply> {
                if let RoutineReply::$kind(r) = reply { Some(r) } else { None }
            }
        }
    };
    (@done $req:ident) => {
        impl Request for $req {
            type Reply = ();
            fn reply(reply: RoutineReply) -> Option<()> {
                matches!(reply, RoutineReply::Done).then_some(())
            }
        }
    };
}

paired!(Describe unit => Description(Description));
paired!(LastAttempt unit => Attempt(AttemptFacts));
paired!(ArmPose as ArmPose => Pose(ToolPose));
paired!(CameraPoints as Points => Points(PointCloud));
paired!(Look as Look => Items(Items));
paired!(WristLook as WristLook => Items(Items));
paired!(LookBehind as LookBehind => Items(Items));
paired!(VerifyPlace unit => Verified(Verified));
paired!(PlaceLeftover unit => Leftover(Leftover));
paired!(PlaceOccupant unit => Occupant(Occupant));
paired!(SetRegionHalf as SetRegionHalf => done);
paired!(SetObject as SetObject => done);
paired!(SetGripDepth as SetGripDepth => done);
paired!(SetFilters as SetFilters => done);
paired!(MarkSearchRegion unit => done);
paired!(MarkStepDone as MarkStepDone => done);
paired!(PushAside as PushAside => Step(StepOutcome));
paired!(MoveAside as MoveAside => Step(StepOutcome));
paired!(Relocate as Relocate => Step(StepOutcome));

/// A request the routine did not answer as asked.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AskError {
    /// The routine raised, or could not carry the request out.
    #[error("{op}: {error}")]
    Routine {
        /// The request's wire name.
        op: &'static str,
        /// The routine's error.
        error: RoutineError,
    },
    /// The routine answered with a reply of another kind.
    #[error("{op}: unexpected reply {got}")]
    UnexpectedReply {
        /// The request's wire name.
        op: &'static str,
        /// The reply's wire name.
        got: &'static str,
    },
}

impl AskError {
    /// Its error kind (for the library's counts).
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Routine { .. } => ErrorKind::Bridge,
            Self::UnexpectedReply { .. } => ErrorKind::UnexpectedReply,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ArmPose, AskError, Describe, FilterSet, Items, Look, MarkStepDone, Request, RoutineReply, RoutineRequest,
        SetFilters,
    };
    use crate::point::Arm;
    use crate::{Detached, ErrorKind, Routine};

    fn wire(q: impl Into<RoutineRequest>) -> String {
        serde_json::to_string(&q.into()).unwrap_or_default()
    }

    #[test]
    fn the_wire_is_flat() {
        assert_eq!(wire(Describe), r#"{"op":"describe"}"#);
        assert_eq!(wire(ArmPose { arm: Arm::Left }), r#"{"op":"arm_pose","arm":"Left"}"#);
        assert_eq!(
            wire(Look {
                key: "pick".to_owned(),
                widen: 0.1
            }),
            r#"{"op":"look","key":"pick","widen":0.1}"#
        );
        assert_eq!(wire(MarkStepDone { step: 2 }), r#"{"op":"mark_step_done","step":2}"#);
        let f = wire(SetFilters {
            filters: FilterSet {
                step: Some(1),
                ..FilterSet::default()
            },
        });
        assert!(f.starts_with(r#"{"op":"set_filters","filters":{"step":1,"#), "{f}");
        let back: Result<RoutineRequest, _> = serde_json::from_str(r#"{"op":"look","key":"pick","widen":0.1}"#);
        assert_eq!(
            back.ok(),
            Some(RoutineRequest::Look(Look {
                key: "pick".to_owned(),
                widen: 0.1
            }))
        );
        let bad: Result<RoutineRequest, _> = serde_json::from_str(r#"{"op":"look","key":"pick","widen":0.1,"x":1}"#);
        assert!(bad.is_err());
        let r: Result<RoutineReply, _> = serde_json::from_str(r#"{"kind":"items","items":[],"target":null}"#);
        assert_eq!(
            r.ok(),
            Some(RoutineReply::Items(Items {
                items: Vec::new(),
                target: None
            }))
        );
        let old: Result<FilterSet, _> = serde_json::from_str(r#"{"done_step":1}"#);
        assert!(old.is_err());
    }

    #[test]
    fn a_wrong_kind_is_one_error() {
        assert_eq!(Look::reply(RoutineReply::Done), None);
        assert!(
            Look::reply(RoutineReply::Items(Items {
                items: Vec::new(),
                target: None
            }))
            .is_some()
        );
        let e = Detached.ask(Describe);
        assert!(matches!(e, Err(AskError::Routine { op: "describe", .. })), "{e:?}");
        assert_eq!(e.err().map(|e| e.kind()), Some(ErrorKind::Bridge));
        let e = AskError::UnexpectedReply {
            op: "look",
            got: RoutineReply::Done.kind(),
        };
        assert_eq!(e.kind(), ErrorKind::UnexpectedReply);
        assert_eq!(e.to_string(), "look: unexpected reply done");
    }
}
