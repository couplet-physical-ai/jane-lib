//! Requests for routine capabilities the pick-and-place [`Routine`](crate::Routine) methods do not model.
//!
//! What any pick-and-place routine exposes to a library: a description of itself (its family, object model, taught
//! regions and current step), what its notes say of the last attempt, an arm's tool pose, camera points over a region,
//! its own looks, its own placement check and clearing moves (which move the robot only through the routine's own
//! planner and checks), and the parameters a library may change for the next attempt (regions, object model, grip
//! depth, candidate filters, a step seen done). A library may also ask the look skill (a fine-tuned vision-language
//! model in front of the supervisor's slower layer, when the cell has one) a typed question about the frames
//! ([`AskLook`] -> [`LookAnswer`]); without the skill the answer is empty, so a library that asks runs unchanged.
//!
//! Each request is a type paired with its reply type ([`Request`]); a library sends one with
//! [`Routine::ask`](crate::Routine::ask) and gets the typed reply, or an [`AskError`] (the routine raised, or answered
//! with another kind). Both wire enums are exhaustive and closed (no catch-all case, unknown fields refused). JSON
//! appears only on the wire inside the Python shim (the routine bridge module shipped with the library); a library
//! builds and matches these types. Lengths are metres and angles radians on the wire (each field says).
//!
//! The set of requests is owned by the generic skills (jl-skills); changes come as a small PR to jl-core.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::bounded::Bounded;
use crate::errors::ErrorKind;
use crate::geometry::Points;
use crate::obs::CameraId;
use crate::point::Arm;
use crate::prob::Prob;
use crate::routine::RoutineError;
use crate::units::Seconds;

// ------------------------------------------------------------------------------------------------ ids

/// A taught region's key as the routine names it (`pick`, `place`, an aside region ...). A plain string on the wire.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RegionKey(Cow<'static, str>);

impl RegionKey {
    /// The region items are picked from.
    pub const PICK: Self = Self(Cow::Borrowed("pick"));
    /// The region items are placed in.
    pub const PLACE: Self = Self(Cow::Borrowed("place"));

    /// A region key.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(Cow::Owned(name.into()))
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RegionKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A step's index in an order (0 is the first step), as the routine counts. A plain integer on the wire.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StepIndex(u32);

impl StepIndex {
    /// The first step (and the one step of a routine with no steps).
    pub const FIRST: Self = Self(0);

    /// The step at `index`.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// The index.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for StepIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A fixed place position's index among its step's positions (0 is the first). A plain integer on the wire.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PositionIndex(u32);

impl PositionIndex {
    /// The position at `index`.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// The index.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for PositionIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The most fixed place positions a filter set skips (a longer list is refused on the wire).
pub const MAX_SKIP_POSITIONS: usize = 4;

/// Fixed place positions to skip, at most [`MAX_SKIP_POSITIONS`].
pub type SkipPositions = Bounded<PositionIndex, MAX_SKIP_POSITIONS>;

// ------------------------------------------------------------------------------------------------ data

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
    pub index: StepIndex,
    /// Steps in the order.
    pub count: u32,
    /// Fixed positions the place has (0: one place).
    pub positions: u32,
    /// The region leftovers in the place go to, if the task has one.
    pub clear_region: Option<RegionKey>,
    /// The region the place is checked over, if not the place itself.
    pub check_region: Option<RegionKey>,
    /// The region a blocking item may be set down in, if the task has one.
    pub aside_region: Option<RegionKey>,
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
    pub regions: BTreeMap<RegionKey, Region>,
    /// The current step (box routines).
    pub step: Option<StepInfo>,
    /// Camera names.
    pub cameras: Vec<CameraId>,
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
    pub step: StepIndex,
}

/// Data the routine's own candidate choices are filtered by.
///
/// Each choice keeps the routine's own result when a filter would leave nothing. A set made for one step of an order
/// (`step`) applies only while the routine is at that step; a set with no step (a one-step routine) always applies.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FilterSet {
    /// The step the set was made for (None: every step).
    pub step: Option<StepIndex>,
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
    /// Fixed place positions to skip (indices into the step's positions; at most [`MAX_SKIP_POSITIONS`]).
    pub skip_positions: SkipPositions,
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
    pub camera: CameraId,
    /// Region key.
    pub key: RegionKey,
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
    pub key: RegionKey,
    /// Widening (m).
    pub widen: f64,
}

/// The routine's own wrist-camera look straight down over a region (near a point, with an arm when the routine needs
/// one); `placed`: looking for the item as placed (its shape only). Reply: [`Items`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WristLook {
    /// Region key.
    pub key: RegionKey,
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
    pub key: RegionKey,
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
    pub key: RegionKey,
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
    pub step: StepIndex,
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
    pub key: RegionKey,
}

/// The routine's own move of another step's item to that step's place. Reply: [`StepOutcome`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relocate {
    /// The item.
    pub item: BoxItem,
    /// Its step.
    pub step: StepIndex,
}

// ------------------------------------------------------------------------------------------------ the look skill

/// A question the look skill answers: exactly the question enum of the skill's key (`vlm/key.py` `QUESTIONS`),
/// `snake_case` on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookQuestion {
    /// What should the robot do right now (continue, pause, abort the stage).
    Monitor,
    /// Is a person's hand or arm inside the bench work area in the top camera.
    Hand,
    /// The routine stopped without success: what next.
    Next,
    /// The routine's own check is unsure about its last motion: is it safe to go on.
    GoOn,
    /// Where is the item the robot works on.
    Where,
    /// Is the item resting at its destination.
    Placed,
    /// Is the item standing upright.
    Upright,
    /// Is something other than the item and the robot blocking the robot's path.
    Obstacle,
    /// What does the label on the item say (free text, [`LookChoice::Text`]).
    Label,
}

const MONITOR_CHOICES: &[LookChoice] = &[LookChoice::Continue, LookChoice::Pause, LookChoice::AbortStage];
const YES_NO: &[LookChoice] = &[LookChoice::Yes, LookChoice::No];
const NEXT_CHOICES: &[LookChoice] = &[
    LookChoice::RetryStage,
    LookChoice::Regrasp,
    LookChoice::ReplanToObserved,
    LookChoice::WaitClear,
    LookChoice::GiveUp,
];
const GO_ON_CHOICES: &[LookChoice] = &[LookChoice::GoOn, LookChoice::Stop];
const WHERE_CHOICES: &[LookChoice] = &[
    LookChoice::Gripper,
    LookChoice::Source,
    LookChoice::Target,
    LookChoice::Bench,
    LookChoice::Unseen,
];

impl LookQuestion {
    /// Every question, in the key's order.
    pub const ALL: [Self; 9] = [
        Self::Monitor,
        Self::Hand,
        Self::Next,
        Self::GoOn,
        Self::Where,
        Self::Placed,
        Self::Upright,
        Self::Obstacle,
        Self::Label,
    ];

    /// The wire name (`snake_case`, the key's name).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Monitor => "monitor",
            Self::Hand => "hand",
            Self::Next => "next",
            Self::GoOn => "go_on",
            Self::Where => "where",
            Self::Placed => "placed",
            Self::Upright => "upright",
            Self::Obstacle => "obstacle",
            Self::Label => "label",
        }
    }

    /// The question's typed choices, in the key's order (empty for [`Self::Label`], whose answer is free text).
    #[must_use]
    pub const fn choices(self) -> &'static [LookChoice] {
        match self {
            Self::Monitor => MONITOR_CHOICES,
            Self::Hand | Self::Placed | Self::Upright | Self::Obstacle => YES_NO,
            Self::Next => NEXT_CHOICES,
            Self::GoOn => GO_ON_CHOICES,
            Self::Where => WHERE_CHOICES,
            Self::Label => &[],
        }
    }

    /// `choice` is an answer to this question: one of its [`Self::choices`], or text for [`Self::Label`].
    #[must_use]
    pub fn admits(self, choice: &LookChoice) -> bool {
        match choice {
            LookChoice::Text(_) => matches!(self, Self::Label),
            LookChoice::Continue
            | LookChoice::Pause
            | LookChoice::AbortStage
            | LookChoice::Yes
            | LookChoice::No
            | LookChoice::RetryStage
            | LookChoice::Regrasp
            | LookChoice::ReplanToObserved
            | LookChoice::WaitClear
            | LookChoice::GiveUp
            | LookChoice::GoOn
            | LookChoice::Stop
            | LookChoice::Gripper
            | LookChoice::Source
            | LookChoice::Target
            | LookChoice::Bench
            | LookChoice::Unseen => self.choices().contains(choice),
        }
    }
}

/// The longest label text a [`LookText`] carries (characters).
pub const LOOK_TEXT_MAX: usize = 80;

/// The look skill's free-text answer (the `label` question): 1 to [`LOOK_TEXT_MAX`] characters. The supervisor passes
/// it through its vocabulary lint before it reaches the wire.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct LookText(String);

impl LookText {
    /// A label text.
    ///
    /// # Errors
    /// [`LookError::Text`] when it is empty or longer than [`LOOK_TEXT_MAX`] characters.
    pub fn new(text: impl Into<String>) -> Result<Self, LookError> {
        let text = text.into();
        let n = text.chars().count();
        if n == 0 || n > LOOK_TEXT_MAX {
            return Err(LookError::Text(n));
        }
        Ok(Self(text))
    }

    /// The text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for LookText {
    type Error = LookError;
    fn try_from(text: String) -> Result<Self, LookError> {
        Self::new(text)
    }
}

impl From<LookText> for String {
    fn from(t: LookText) -> Self {
        t.0
    }
}

/// An answer of the look skill: every choice word of the key's questions (their exact wire strings), or the `label`
/// question's text (`{"text": ...}` on the wire).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LookChoice {
    /// `monitor`: nothing unexpected.
    #[serde(rename = "CONTINUE")]
    Continue,
    /// `monitor`: a person's hand or arm is near the gripper or in its path.
    #[serde(rename = "PAUSE")]
    Pause,
    /// `monitor`: what it carries fell or was knocked out, or what it reaches for was moved.
    #[serde(rename = "ABORT_STAGE")]
    AbortStage,
    /// `hand`, `placed`, `upright`, `obstacle`: yes.
    #[serde(rename = "yes")]
    Yes,
    /// `hand`, `placed`, `upright`, `obstacle`: no.
    #[serde(rename = "no")]
    No,
    /// `next`: things are where expected, repeat.
    #[serde(rename = "RETRY_STAGE")]
    RetryStage,
    /// `next`: the item slipped or dropped but is reachable.
    #[serde(rename = "REGRASP")]
    Regrasp,
    /// `next`: the item or the target was moved.
    #[serde(rename = "REPLAN_TO_OBSERVED")]
    ReplanToObserved,
    /// `next`: a person's hand is in the work area.
    #[serde(rename = "WAIT_CLEAR")]
    WaitClear,
    /// `next`: retrying cannot help.
    #[serde(rename = "GIVE_UP")]
    GiveUp,
    /// `go_on`: safe to go on with the next step.
    #[serde(rename = "GO_ON")]
    GoOn,
    /// `go_on`: not safe.
    #[serde(rename = "STOP")]
    Stop,
    /// `where`: held up by the robot.
    #[serde(rename = "gripper")]
    Gripper,
    /// `where`: in its starting container.
    #[serde(rename = "source")]
    Source,
    /// `where`: at its destination.
    #[serde(rename = "target")]
    Target,
    /// `where`: loose on the bench.
    #[serde(rename = "bench")]
    Bench,
    /// `where`: not visible.
    #[serde(rename = "unseen")]
    Unseen,
    /// `label`: the text read on the item.
    #[serde(rename = "text")]
    Text(LookText),
}

impl LookChoice {
    /// The wire string of a choice word (None for [`Self::Text`], which is `{"text": ...}` on the wire).
    #[must_use]
    pub const fn word(&self) -> Option<&'static str> {
        Some(match self {
            Self::Continue => "CONTINUE",
            Self::Pause => "PAUSE",
            Self::AbortStage => "ABORT_STAGE",
            Self::Yes => "yes",
            Self::No => "no",
            Self::RetryStage => "RETRY_STAGE",
            Self::Regrasp => "REGRASP",
            Self::ReplanToObserved => "REPLAN_TO_OBSERVED",
            Self::WaitClear => "WAIT_CLEAR",
            Self::GiveUp => "GIVE_UP",
            Self::GoOn => "GO_ON",
            Self::Stop => "STOP",
            Self::Gripper => "gripper",
            Self::Source => "source",
            Self::Target => "target",
            Self::Bench => "bench",
            Self::Unseen => "unseen",
            Self::Text(_) => return None,
        })
    }
}

/// A look-skill answer that is not well formed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LookError {
    /// A choice that is not one of its question's choices (or text for another question than `label`).
    #[error("{choice} is not an answer to {question}")]
    Choice {
        /// The question's wire name.
        question: &'static str,
        /// The choice (its wire string, or `text`).
        choice: &'static str,
    },
    /// A label text that is empty or too long (its length in characters).
    #[error("label text of {0} characters (want 1 to 80)")]
    Text(usize),
    /// An answer age that is not a finite number of seconds at least zero.
    #[error("answer age {0} s")]
    Age(String),
}

/// Ask the look skill a typed question about the frames of the call in progress. Reply: [`LookAnswer`].
///
/// `fresh`: asked now, inside the library's timed call (its latency is the library's); otherwise the latest cached
/// answer (the questions the supervisor asks in the background). Wire op `ask_look` (not `look`: that is the routine's
/// own look).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AskLook {
    /// The question.
    pub question: LookQuestion,
    /// Ask now instead of reading the cached answer.
    pub fresh: bool,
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
    /// [`AskLook`].
    AskLook(AskLook),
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
            Self::AskLook(_) => "ask_look",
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
    pub step: Option<StepIndex>,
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

/// The look skill's answer to an [`AskLook`].
///
/// `answer` None: the cell has no look skill, the question is not answered there, or the skill abstained. Built from
/// the wire only through [`LookAnswer::checked`]: a choice that does not belong to the question, a probability outside
/// `[0, 1]` or a bad age is a wire error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LookAnswerWire")]
pub struct LookAnswer {
    /// The question answered.
    pub question: LookQuestion,
    /// The answer (None: no answer).
    pub answer: Option<LookChoice>,
    /// The skill's probability of its answer (None: none given, e.g. a label text).
    pub p: Option<Prob>,
    /// How old the frames it answered are (s, 0 for a fresh answer).
    pub age_s: f64,
}

impl LookAnswer {
    /// No answer to `question` (no skill in this cell, or it abstained).
    #[must_use]
    pub const fn none(question: LookQuestion) -> Self {
        Self {
            question,
            answer: None,
            p: None,
            age_s: 0.0,
        }
    }

    /// The answer, if it is well formed.
    ///
    /// # Errors
    /// [`LookError::Choice`] when the answer does not belong to the question, [`LookError::Age`] when the age is not
    /// finite or below zero.
    pub fn checked(self) -> Result<Self, LookError> {
        if let Some(c) = &self.answer
            && !self.question.admits(c)
        {
            return Err(LookError::Choice {
                question: self.question.as_str(),
                choice: c.word().unwrap_or("text"),
            });
        }
        if !(self.age_s.is_finite() && self.age_s >= 0.0) {
            return Err(LookError::Age(format!("{}", self.age_s)));
        }
        Ok(self)
    }

    /// The age as [`Seconds`].
    #[must_use]
    pub const fn age(&self) -> Seconds {
        Seconds::new(self.age_s)
    }
}

/// [`LookAnswer`] as it arrives on the wire, before [`LookAnswer::checked`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LookAnswerWire {
    question: LookQuestion,
    answer: Option<LookChoice>,
    p: Option<Prob>,
    age_s: f64,
}

impl TryFrom<LookAnswerWire> for LookAnswer {
    type Error = LookError;
    fn try_from(w: LookAnswerWire) -> Result<Self, LookError> {
        Self {
            question: w.question,
            answer: w.answer,
            p: w.p,
            age_s: w.age_s,
        }
        .checked()
    }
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
    /// [`LookAnswer`].
    LookAnswer(LookAnswer),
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
            Self::LookAnswer(_) => "look_answer",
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
paired!(AskLook as AskLook => LookAnswer(LookAnswer));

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
        ArmPose, AskError, AskLook, Describe, Description, FilterSet, Items, LOOK_TEXT_MAX, Look, LookAnswer,
        LookChoice, LookError, LookQuestion, LookText, MAX_SKIP_POSITIONS, MarkStepDone, PositionIndex, RegionKey,
        Request, RoutineReply, RoutineRequest, SetFilters, StepIndex,
    };
    use crate::point::Arm;
    use crate::prob::Prob;
    use crate::{Detached, ErrorKind, Routine};

    fn wire(q: impl Into<RoutineRequest>) -> String {
        serde_json::to_string(&q.into()).unwrap_or_default()
    }

    #[test]
    fn the_wire_is_flat() {
        assert_eq!(wire(Describe), r#"{"op":"describe"}"#);
        assert_eq!(wire(ArmPose { arm: Arm::Left }), r#"{"op":"arm_pose","arm":"left"}"#);
        for a in Arm::BOTH {
            let text = serde_json::to_string(&a).unwrap_or_default();
            assert_eq!(text, format!("\"{}\"", a.as_str()));
            assert_eq!(serde_json::from_str::<Arm>(&text).ok(), Some(a));
        }
        assert!(serde_json::from_str::<Arm>(r#""Left""#).is_err());
        assert_eq!(
            wire(Look {
                key: RegionKey::PICK,
                widen: 0.1
            }),
            r#"{"op":"look","key":"pick","widen":0.1}"#
        );
        assert_eq!(
            wire(MarkStepDone {
                step: StepIndex::new(2)
            }),
            r#"{"op":"mark_step_done","step":2}"#
        );
        let f = wire(SetFilters {
            filters: FilterSet {
                step: Some(StepIndex::new(1)),
                ..FilterSet::default()
            },
        });
        assert!(f.starts_with(r#"{"op":"set_filters","filters":{"step":1,"#), "{f}");
        let back: Result<RoutineRequest, _> = serde_json::from_str(r#"{"op":"look","key":"pick","widen":0.1}"#);
        assert_eq!(
            back.ok(),
            Some(RoutineRequest::Look(Look {
                key: RegionKey::PICK,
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
    fn ids_are_plain_on_the_wire_and_skips_are_bounded() {
        let mut f = FilterSet {
            step: Some(StepIndex::new(3)),
            ..FilterSet::default()
        };
        for i in 0..8 {
            let added = f.skip_positions.push(PositionIndex::new(i));
            assert_eq!(added, usize::try_from(i).is_ok_and(|i| i < MAX_SKIP_POSITIONS), "{i}");
        }
        let text = serde_json::to_string(&f).unwrap_or_default();
        assert!(
            text.contains(r#""step":3"#) && text.contains(r#""skip_positions":[0,1,2,3]"#),
            "{text}"
        );
        let back: Option<FilterSet> = serde_json::from_str(&text).ok();
        assert_eq!(back.as_ref(), Some(&f));
        let five = r#"{"step":0,"skip_positions":[0,1,2,3,4]}"#;
        let too_many: Result<FilterSet, _> = serde_json::from_str(five);
        assert!(too_many.is_err_and(|e| e.to_string().contains("5 items, at most 4")));
        let negative: Result<FilterSet, _> = serde_json::from_str(r#"{"skip_positions":[-1]}"#);
        assert!(negative.is_err());

        let d: Result<Description, _> = serde_json::from_str(
            r#"{"family":"box","object":{"kind":"unknown"},"cameras":["top"],"work_order":null,
                "regions":{"pick":{"center":[0.4,0.1],"half":[0.1,0.1],"surface_z":0.0}},
                "step":{"index":1,"count":2,"positions":3,"clear_region":"aside","check_region":null,
                        "aside_region":"aside","grip_depth":0.03}}"#,
        );
        let d = d.map_err(|e| e.to_string());
        assert!(d.is_ok(), "{d:?}");
        if let Ok(d) = d {
            assert!(d.regions.contains_key(&RegionKey::PICK) && !d.regions.contains_key(&RegionKey::PLACE));
            assert_eq!(d.step.as_ref().map(|s| s.index), Some(StepIndex::new(1)));
            assert_eq!(
                d.step.and_then(|s| s.clear_region).as_ref().map(RegionKey::as_str),
                Some("aside")
            );
            assert_eq!(d.cameras.first().map(crate::CameraId::as_str), Some("top"));
        }
        assert_eq!(RegionKey::new("pick"), RegionKey::PICK);
        assert_eq!(
            serde_json::to_string(&RegionKey::PLACE).ok().as_deref(),
            Some(r#""place""#)
        );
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

    /// Every choice word of `vlm/key.py` `QUESTIONS`, per question in the key's order (the wire strings).
    const KEY: [(&str, &[&str]); 9] = [
        ("monitor", &["CONTINUE", "PAUSE", "ABORT_STAGE"]),
        ("hand", &["yes", "no"]),
        (
            "next",
            &["RETRY_STAGE", "REGRASP", "REPLAN_TO_OBSERVED", "WAIT_CLEAR", "GIVE_UP"],
        ),
        ("go_on", &["GO_ON", "STOP"]),
        ("where", &["gripper", "source", "target", "bench", "unseen"]),
        ("placed", &["yes", "no"]),
        ("upright", &["yes", "no"]),
        ("obstacle", &["yes", "no"]),
        ("label", &[]),
    ];

    fn reply(text: &str) -> Option<RoutineReply> {
        serde_json::from_str(text).ok()
    }

    #[test]
    fn the_look_questions_and_choices_are_the_keys() {
        for (q, (name, words)) in LookQuestion::ALL.into_iter().zip(KEY) {
            assert_eq!(q.as_str(), name);
            assert_eq!(serde_json::to_string(&q).ok(), Some(format!("\"{name}\"")));
            let back: Option<LookQuestion> = serde_json::from_str(&format!("\"{name}\"")).ok();
            assert_eq!(back, Some(q));
            let got: Vec<&str> = q.choices().iter().filter_map(LookChoice::word).collect();
            assert_eq!(got, words, "{name}");
            for c in q.choices() {
                let w = serde_json::to_string(c).unwrap_or_default();
                assert_eq!(Some(w.trim_matches('"')), c.word());
                let back: Option<LookChoice> = serde_json::from_str(&w).ok();
                assert_eq!(back.as_ref(), Some(c));
                assert!(q.admits(c));
            }
        }
        let bad: Result<LookQuestion, _> = serde_json::from_str(r#""goOn""#);
        assert!(bad.is_err());
        let bad: Result<LookChoice, _> = serde_json::from_str(r#""continue""#);
        assert!(bad.is_err());
    }

    #[test]
    fn the_look_request_and_its_answer_round_trip() {
        let q = AskLook {
            question: LookQuestion::GoOn,
            fresh: true,
        };
        assert_eq!(wire(q), r#"{"op":"ask_look","question":"go_on","fresh":true}"#);
        let back: Option<RoutineRequest> =
            serde_json::from_str(r#"{"op":"ask_look","question":"go_on","fresh":true}"#).ok();
        assert_eq!(back.as_ref().map(RoutineRequest::op), Some("ask_look"));
        assert_eq!(back, Some(RoutineRequest::AskLook(q)));
        let extra: Result<RoutineRequest, _> =
            serde_json::from_str(r#"{"op":"ask_look","question":"go_on","fresh":true,"cams":["top"]}"#);
        assert!(extra.is_err());
        // the routine's own look keeps its name
        assert!(serde_json::from_str::<RoutineRequest>(r#"{"op":"look","question":"go_on","fresh":true}"#).is_err());

        let answers = [
            LookAnswer {
                question: LookQuestion::GoOn,
                answer: Some(LookChoice::Stop),
                p: Prob::new(0.75).ok(),
                age_s: 0.0,
            },
            LookAnswer {
                question: LookQuestion::Where,
                answer: Some(LookChoice::Bench),
                p: Some(Prob::ONE),
                age_s: 0.4,
            },
            LookAnswer {
                question: LookQuestion::Label,
                answer: LookText::new("part 12-B").ok().map(LookChoice::Text),
                p: None,
                age_s: 0.0,
            },
            LookAnswer::none(LookQuestion::Monitor),
        ];
        for a in answers {
            let r = RoutineReply::LookAnswer(a);
            assert_eq!(r.kind(), "look_answer");
            let text = serde_json::to_string(&r).unwrap_or_default();
            assert!(text.starts_with(r#"{"kind":"look_answer","question":"#), "{text}");
            assert_eq!(reply(&text).as_ref(), Some(&r), "{text}");
            assert!(AskLook::reply(r).is_some());
        }
        let text = r#"{"kind":"look_answer","question":"label","answer":{"text":"B-12"},"p":null,"age_s":0.0}"#;
        assert_eq!(
            reply(text).and_then(|r| serde_json::to_string(&r).ok()).as_deref(),
            Some(text)
        );
        let none = r#"{"kind":"look_answer","question":"hand","answer":null,"p":null,"age_s":0.0}"#;
        assert_eq!(
            reply(none),
            Some(RoutineReply::LookAnswer(LookAnswer::none(LookQuestion::Hand)))
        );
        assert_eq!(AskLook::reply(RoutineReply::Done), None);
    }

    #[test]
    fn a_choice_of_another_question_is_refused() {
        for bad in [
            r#"{"kind":"look_answer","question":"hand","answer":"CONTINUE","p":0.9,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"monitor","answer":"yes","p":0.9,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"go_on","answer":{"text":"GO_ON"},"p":null,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"label","answer":"yes","p":null,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"hand","answer":"maybe","p":0.9,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"hand","answer":"yes","p":1.2,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"hand","answer":"yes","p":0.9,"age_s":-1.0}"#,
            r#"{"kind":"look_answer","question":"hand","answer":"yes","p":0.9,"age_s":0.0,"probs":{}}"#,
            r#"{"kind":"look_answer","question":"label","answer":{"text":""},"p":null,"age_s":0.0}"#,
            r#"{"kind":"look_answer","question":"hand","answer":"yes","p":0.9}"#,
        ] {
            assert_eq!(reply(bad), None, "{bad}");
        }
        let a = LookAnswer {
            question: LookQuestion::Hand,
            answer: Some(LookChoice::Continue),
            p: None,
            age_s: 0.0,
        };
        assert_eq!(
            a.checked(),
            Err(LookError::Choice {
                question: "hand",
                choice: "CONTINUE"
            })
        );
        let a = LookAnswer {
            age_s: f64::NAN,
            ..LookAnswer::none(LookQuestion::Hand)
        };
        assert!(matches!(a.checked(), Err(LookError::Age(_))));
        assert!(LookText::new("x".repeat(LOOK_TEXT_MAX)).is_ok());
        assert_eq!(
            LookText::new("x".repeat(LOOK_TEXT_MAX + 1)),
            Err(LookError::Text(LOOK_TEXT_MAX + 1))
        );
        assert!(!LookQuestion::Label.admits(&LookChoice::Yes));
        assert_eq!(LookQuestion::Label.choices(), []);
    }
}
