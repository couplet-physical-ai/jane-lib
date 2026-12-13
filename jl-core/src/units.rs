//! Units: lengths, angles and times as newtypes.
//!
//! A library's facts, memory, constants and reports carry these; a bare `f64` appears only on the wire (the bridge types of [`crate::bridge`]), where the field's doc names its unit.
//!
//! The newtypes do not validate (a measured length may be NaN until checked; [`Metres::is_finite`] and friends say);
//! probabilities, which do validate, are [`crate::Prob`].

use std::f64::consts::{PI, TAU};
use std::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

macro_rules! unit {
    ($(#[$doc:meta])* $name:ident, $unit:literal) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(f64);

        impl $name {
            /// Zero.
            pub const ZERO: Self = Self(0.0);

            #[doc = concat!("A value in ", $unit, ".")]
            #[must_use]
            pub const fn new(v: f64) -> Self {
                Self(v)
            }

            #[doc = concat!("The value in ", $unit, " (for the wire).")]
            #[must_use]
            pub const fn get(self) -> f64 {
                self.0
            }

            /// Not NaN or infinite.
            #[must_use]
            pub const fn is_finite(self) -> bool {
                self.0.is_finite()
            }

            /// The absolute value.
            #[must_use]
            pub const fn abs(self) -> Self {
                Self(self.0.abs())
            }

            /// The larger of two.
            #[must_use]
            pub const fn max(self, o: Self) -> Self {
                Self(self.0.max(o.0))
            }

            /// The smaller of two.
            #[must_use]
            pub const fn min(self, o: Self) -> Self {
                Self(self.0.min(o.0))
            }
        }

        impl Add for $name {
            type Output = Self;
            fn add(self, o: Self) -> Self {
                Self(self.0 + o.0)
            }
        }

        impl Sub for $name {
            type Output = Self;
            fn sub(self, o: Self) -> Self {
                Self(self.0 - o.0)
            }
        }

        impl Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }

        impl Mul<f64> for $name {
            type Output = Self;
            fn mul(self, k: f64) -> Self {
                Self(self.0 * k)
            }
        }
    };
}

unit!(
    /// A length (metres).
    Metres,
    "metres"
);
unit!(
    /// An angle (radians).
    Radians,
    "radians"
);
unit!(
    /// A duration (seconds).
    Seconds,
    "seconds"
);

impl Metres {
    /// A length in millimetres.
    #[must_use]
    pub fn from_mm(mm: f64) -> Self {
        Self(mm / 1000.0)
    }

    /// The length in millimetres (for a report).
    #[must_use]
    pub fn mm(self) -> f64 {
        self.0 * 1000.0
    }
}

impl Radians {
    /// An angle in degrees.
    #[must_use]
    pub const fn from_degrees(deg: f64) -> Self {
        Self(deg.to_radians())
    }

    /// The angle in degrees (for a report).
    #[must_use]
    pub const fn degrees(self) -> f64 {
        self.0.to_degrees()
    }

    /// The same direction in `[-pi, pi)`.
    #[must_use]
    pub fn wrapped(self) -> Self {
        Self((self.0 + PI).rem_euclid(TAU) - PI)
    }

    /// The angle from `o` to `self`, in `[-pi, pi)`.
    #[must_use]
    pub fn diff(self, o: Self) -> Self {
        Self(self.0 - o.0).wrapped()
    }
}

#[cfg(test)]
mod tests {
    use super::{Metres, Radians};

    #[test]
    fn conversions() {
        assert!((Metres::from_mm(12.5).get() - 0.0125).abs() < 1e-15);
        assert!((Metres::new(0.0125).mm() - 12.5).abs() < 1e-12);
        assert!((Radians::from_degrees(180.0).get() - std::f64::consts::PI).abs() < 1e-15);
        let w = Radians::from_degrees(350.0).diff(Radians::from_degrees(10.0));
        assert!((w.degrees() + 20.0).abs() < 1e-9);
    }
}
