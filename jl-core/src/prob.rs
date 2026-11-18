//! Probabilities and confidence bands.

use serde::{Deserialize, Serialize};

use crate::ValueError;

/// A probability: finite and inside `[0, 1]`. The only way to build one is [`Prob::new`] (or the constants), so an
/// answer can never carry NaN or 1.3.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Prob(f64);

impl Prob {
    /// Zero.
    pub const ZERO: Self = Self(0.0);
    /// One.
    pub const ONE: Self = Self(1.0);

    /// A probability from a float.
    ///
    /// # Errors
    /// [`ValueError::Prob`] when `p` is NaN, infinite or outside `[0, 1]`.
    pub fn new(p: f64) -> Result<Self, ValueError> {
        if p.is_finite() && (0.0..=1.0).contains(&p) {
            Ok(Self(p))
        } else {
            Err(ValueError::Prob(format!("{p}")))
        }
    }

    /// The float value.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// `1 - p` (still a probability).
    #[must_use]
    pub fn complement(self) -> Self {
        Self(1.0 - self.0)
    }

    /// The logistic function of a score: always a probability (NaN scores map to 0.5).
    #[must_use]
    pub fn sigmoid(z: f64) -> Self {
        if z.is_nan() {
            return Self(0.5);
        }
        let p = 1.0 / (1.0 + (-z).exp());
        Self(p.clamp(0.0, 1.0))
    }
}

impl TryFrom<f64> for Prob {
    type Error = ValueError;
    fn try_from(p: f64) -> Result<Self, ValueError> {
        Self::new(p)
    }
}

impl From<Prob> for f64 {
    fn from(p: Prob) -> Self {
        p.0
    }
}

/// An escalation band `[lo, hi)`: a checker whose probability falls inside it is not confident (the slower layer is
/// asked); `p < lo` or `p >= hi` is confident.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Band {
    lo: Prob,
    hi: Prob,
}

impl Band {
    /// A band from its edges.
    ///
    /// # Errors
    /// [`ValueError::Band`] when `lo > hi`.
    pub fn new(lo: Prob, hi: Prob) -> Result<Self, ValueError> {
        if lo <= hi {
            Ok(Self { lo, hi })
        } else {
            Err(ValueError::Band(format!("[{}, {})", lo.get(), hi.get())))
        }
    }

    /// The low edge.
    #[must_use]
    pub const fn lo(self) -> Prob {
        self.lo
    }

    /// The high edge.
    #[must_use]
    pub const fn hi(self) -> Prob {
        self.hi
    }

    /// Confident outside the band: `p < lo` or `p >= hi`.
    #[must_use]
    pub fn is_confident(self, p: Prob) -> bool {
        p < self.lo || p >= self.hi
    }
}
