//! The failure taxonomy: one exhaustive enum of generic stages, and the one place where failure text becomes it.

use serde::{Deserialize, Serialize};

/// Where in a pick-and-place sequence an attempt failed. Exhaustive: every `match` on it names every stage (the
/// workspace denies `_` arms on enums), so a new stage cannot be silently ignored by any skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FailureStage {
    /// Planning or moving to the pre-grasp / descending to the object.
    Approach,
    /// Closing on the object (missed, slipped, nothing between the fingers).
    Grasp,
    /// Lifting the object off its support.
    Lift,
    /// Carrying the object to the place location.
    Transport,
    /// Releasing at the place location (bad spot, no free spot).
    Place,
    /// Checking the result (placement or centring not verified).
    Verify,
    /// The object was not found where the routine looks (not seen, wrong size, moved).
    PerceptionMiss,
    /// No arm reaches the object and a place location.
    Reach,
    /// A contact or a blocked path (fixture walls, an obstacle).
    Collision,
}

impl FailureStage {
    /// Every stage, in sequence order.
    pub const ALL: [Self; 9] = [
        Self::Approach,
        Self::Grasp,
        Self::Lift,
        Self::Transport,
        Self::Place,
        Self::Verify,
        Self::PerceptionMiss,
        Self::Reach,
        Self::Collision,
    ];

    /// A short stable name (for logs and reflex ids).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approach => "approach",
            Self::Grasp => "grasp",
            Self::Lift => "lift",
            Self::Transport => "transport",
            Self::Place => "place",
            Self::Verify => "verify",
            Self::PerceptionMiss => "perception_miss",
            Self::Reach => "reach",
            Self::Collision => "collision",
        }
    }
}

/// The single adapter of a library from the routine's own failure text to a typed failure. A library has exactly one
/// implementation; nothing else in it matches on failure strings.
///
/// `Kind` is the library's own exhaustive failure enum (it may be finer than [`FailureStage`]); [`Self::stage`] maps
/// it onto the generic taxonomy.
pub trait FailureMap {
    /// The library's failure kinds.
    type Kind: Copy + Eq + std::fmt::Debug;

    /// The routine's failure text to a kind; `None` when the text matches nothing known.
    fn classify(&self, reason: &str) -> Option<Self::Kind>;

    /// The generic stage of a kind.
    fn stage(&self, kind: Self::Kind) -> FailureStage;
}
