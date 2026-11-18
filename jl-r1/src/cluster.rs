//! The round-1 library's failure clusters: the one adapter from the routine's failure text to a typed failure.

/// The round-1 failure clusters (exhaustive; `Other` is "no cluster matched").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cluster {
    /// The object is not where the routine looks (or not the size it looks for).
    NoBall,
    /// No arm reaches both the pick and a free place spot.
    NoArm,
    /// The inline centring check iterated.
    Recentre,
    /// The placement was not verified.
    Verify,
    /// The object was put back on a bad spot.
    Place,
    /// No free place spot.
    NoSpot,
    /// Nothing between the fingers after the lift / grasp missed.
    Slip,
    /// No grasp with both fingers clear of the fixture walls.
    Walls,
    /// Planning or descending to the pre-grasp failed.
    Approach,
    /// None of the above.
    Other,
}

impl Cluster {
    /// The short id used in reflex ids.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoBall => "no_ball",
            Self::NoArm => "no_arm",
            Self::Recentre => "recentre",
            Self::Verify => "verify",
            Self::Place => "place",
            Self::NoSpot => "no_spot",
            Self::Slip => "slip",
            Self::Walls => "walls",
            Self::Approach => "approach",
            Self::Other => "other",
        }
    }
}

/// The routine's own failure reason -> failure cluster id (first match wins, in this order).
#[must_use]
pub fn cluster(reason: &str) -> Cluster {
    let r = reason.to_lowercase();
    let has = |s: &str| r.contains(s);
    if has("no densetone found at the pick station") {
        Cluster::NoBall
    } else if has("no arm reaches both the pick") {
        Cluster::NoArm
    } else if has("recentre_iterate") {
        Cluster::Recentre
    } else if has("retry_after_verify_fail") || has("placement not verified") {
        Cluster::Verify
    } else if has("put_back_bad_spot") {
        Cluster::Place
    } else if has("no free spot") {
        Cluster::NoSpot
    } else if has("nothing between the fingers") || has("grasp missed") {
        Cluster::Slip
    } else if has("fixture walls") {
        Cluster::Walls
    } else if has("retry_after_pick_fail")
        || has("pregrasp_next_yaw")
        || has("pre-grasp")
        || has("no straight-line path")
        || has("no collision-free path")
    {
        Cluster::Approach
    } else {
        Cluster::Other
    }
}
