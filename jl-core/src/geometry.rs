//! Geometry values exchanged with the routine: joint vectors, rigid transforms, point clouds, planes and yaw angles.

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

/// An arm's joint positions (rad), as its encoders report them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Joints(Vec<f64>);

impl Joints {
    /// From joint values.
    #[must_use]
    pub const fn new(q: Vec<f64>) -> Self {
        Self(q)
    }

    /// The values.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    /// Each joint shifted by `d`.
    #[must_use]
    pub fn offset(&self, d: f64) -> Self {
        Self(self.0.iter().map(|q| q + d).collect())
    }

    /// Number of joints.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// No joints.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A 4x4 homogeneous transform (row-major).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform(pub [[f64; 4]; 4]);

impl Transform {
    /// The translation part.
    #[must_use]
    pub const fn translation(&self) -> [f64; 3] {
        let [r0, r1, r2, _] = self.0;
        [r0[3], r1[3], r2[3]]
    }

    /// Yaw of the rotation's x axis about world z: `atan2(R[1][0], R[0][0])`.
    #[must_use]
    pub fn yaw(&self) -> Yaw {
        let [r0, r1, _, _] = self.0;
        Yaw(r1[0].atan2(r0[0]))
    }
}

/// A yaw angle about world z (rad).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Yaw(pub f64);

impl Yaw {
    /// From degrees.
    #[must_use]
    pub const fn from_degrees(deg: f64) -> Self {
        Self(deg.to_radians())
    }

    /// The value in rad.
    #[must_use]
    pub const fn rad(self) -> f64 {
        self.0
    }

    /// The value in degrees.
    #[must_use]
    pub const fn degrees(self) -> f64 {
        self.0.to_degrees()
    }

    /// The absolute wrapped difference `|((a - b + pi) mod 2pi) - pi|`, in `[0, pi]` (floor modulo, as the routine
    /// computes it).
    #[must_use]
    pub fn dist(self, other: Self) -> f64 {
        ((self.0 - other.0 + PI).rem_euclid(TAU) - PI).abs()
    }
}

/// A point cloud in the world frame (m).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Points(pub Vec<[f64; 3]>);

impl Points {
    /// Number of points.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// No points.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The points that pass `keep`, in order.
    #[must_use]
    pub fn filter(&self, keep: impl Fn(&[f64; 3]) -> bool) -> Self {
        Self(self.0.iter().filter(|p| keep(p)).copied().collect())
    }
}

/// A support plane `n . p + d = 0` with an upward unit normal, as the routine's perception fits it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    /// Unit normal (z up).
    pub normal: [f64; 3],
    /// Offset.
    pub d: f64,
    /// Points that supported the fit.
    pub inliers: u64,
    /// Plane height at the fitted region's centre.
    pub z_at: f64,
}

impl Plane {
    /// Signed height of a point above the plane, `n . p + d` (fused multiply-adds: within an ulp or two of the
    /// routine's own dot product).
    #[must_use]
    pub fn height(&self, p: &[f64; 3]) -> f64 {
        let [nx, ny, nz] = self.normal;
        let [x, y, z] = *p;
        z.mul_add(nz, x.mul_add(nx, y * ny)) + self.d
    }
}
