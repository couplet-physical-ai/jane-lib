//! Geometry values exchanged with the routine: joint vectors, rigid transforms, point clouds, planes and yaw angles.

use std::f64::consts::{PI, TAU};

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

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
pub struct Yaw(f64);

impl Yaw {
    /// From radians (any value: the routine's own yaws are not wrapped).
    #[must_use]
    pub const fn from_rad(rad: f64) -> Self {
        Self(rad)
    }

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
///
/// Read from the wire as a list of `[x, y, z]`, or packed as `{"f32le": "<base64>"}`: the standard base64 alphabet
/// (with `=` padding) over little-endian `f32` x, y, z triples, 12 bytes a point. A packed cloud crosses the Python
/// boundary in about a millisecond where 20,000 points as JSON numbers take tens. Always written as a list.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Points(pub Vec<[f64; 3]>);

/// Why a packed point cloud was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PointsWireError {
    /// A character outside the base64 alphabet, or padding before the end (its byte offset).
    #[error("not base64 at byte {0}")]
    Base64(usize),
    /// Text whose length is not a multiple of 4.
    #[error("base64 text of {0} characters (not a multiple of 4)")]
    TextLength(usize),
    /// Bytes that are not a whole number of points.
    #[error("{0} bytes is not a whole number of x, y, z triples (12 bytes a point)")]
    Length(usize),
    /// A coordinate that is NaN or infinite (the point's index).
    #[error("point {0} is not finite")]
    NonFinite(usize),
}

/// The value of a base64 character (standard alphabet).
const fn sextet(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c.wrapping_sub(b'A')),
        b'a'..=b'z' => Some(c.wrapping_sub(b'a').wrapping_add(26)),
        b'0'..=b'9' => Some(c.wrapping_sub(b'0').wrapping_add(52)),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Standard base64 (padded) to bytes.
fn base64_bytes(text: &str) -> Result<Vec<u8>, PointsWireError> {
    let b = text.as_bytes();
    let (quads, rest) = b.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(PointsWireError::TextLength(b.len()));
    }
    let mut out = Vec::with_capacity(quads.len().saturating_mul(3));
    let last = quads.len().saturating_sub(1);
    for (i, quad) in quads.iter().enumerate() {
        let at = i.saturating_mul(4);
        let pad = match quad {
            [_, _, b'=', b'='] if i == last => 2,
            [_, _, _, b'='] if i == last => 1,
            _ => 0,
        };
        let mut acc = 0_u32;
        for (j, &c) in quad.iter().enumerate() {
            let v = if j >= 4_usize.saturating_sub(pad) {
                0
            } else {
                sextet(c).ok_or_else(|| PointsWireError::Base64(at.saturating_add(j)))?
            };
            acc = acc.wrapping_shl(6) | u32::from(v);
        }
        let [_, b1, b2, b3] = acc.to_be_bytes();
        let three = [b1, b2, b3];
        out.extend(three.iter().take(3_usize.saturating_sub(pad)));
    }
    Ok(out)
}

impl Points {
    /// A cloud from its packed form (see [`Points`]).
    ///
    /// # Errors
    /// [`PointsWireError`]: not base64, not a whole number of points, or a coordinate that is not finite.
    pub fn from_f32le_base64(text: &str) -> Result<Self, PointsWireError> {
        let bytes = base64_bytes(text)?;
        let (triples, rest) = bytes.as_chunks::<12>();
        if !rest.is_empty() {
            return Err(PointsWireError::Length(bytes.len()));
        }
        triples
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let (xyz, _) = t.as_chunks::<4>();
                let mut p = [0.0_f64; 3];
                for (slot, raw) in p.iter_mut().zip(xyz) {
                    *slot = f64::from(f32::from_le_bytes(*raw));
                }
                if p.iter().all(|v| v.is_finite()) {
                    Ok(p)
                } else {
                    Err(PointsWireError::NonFinite(i))
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Self)
    }
}

struct PointsVisitor;

impl<'de> Visitor<'de> for PointsVisitor {
    type Value = Points;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a list of [x, y, z] or {\"f32le\": base64}")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Points, A::Error> {
        let mut v = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 20));
        while let Some(p) = seq.next_element::<[f64; 3]>()? {
            v.push(p);
        }
        Ok(Points(v))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Points, A::Error> {
        let mut out = None;
        while let Some(key) = map.next_key::<String>()? {
            if key != "f32le" {
                return Err(de::Error::unknown_field(&key, &["f32le"]));
            }
            if out.is_some() {
                return Err(de::Error::duplicate_field("f32le"));
            }
            let text = map.next_value::<String>()?;
            out = Some(Points::from_f32le_base64(&text).map_err(de::Error::custom)?);
        }
        out.ok_or_else(|| de::Error::missing_field("f32le"))
    }
}

impl<'de> Deserialize<'de> for Points {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(PointsVisitor)
    }
}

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

#[cfg(test)]
mod points_wire_tests {
    use super::{Points, PointsWireError};

    fn pack(pts: &[[f32; 3]]) -> String {
        const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let bytes: Vec<u8> = pts.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let mut s = String::new();
        let (quads, rest) = bytes.as_chunks::<3>();
        let mut push = |b: [u8; 3], keep: usize| {
            let n = u32::from_be_bytes([0, b[0], b[1], b[2]]);
            for k in 0..4_u32 {
                let i = usize::try_from(n.wrapping_shr(18_u32.saturating_sub(k.saturating_mul(6))) & 63).unwrap_or(0);
                let k = usize::try_from(k).unwrap_or(0);
                s.push(if k <= keep {
                    char::from(ABC.get(i).copied().unwrap_or(b'A'))
                } else {
                    '='
                });
            }
        };
        for q in quads {
            push(*q, 3);
        }
        match rest {
            [a] => push([*a, 0, 0], 1),
            [a, b] => push([*a, *b, 0], 2),
            _ => {}
        }
        s
    }

    #[test]
    fn packed_and_listed_clouds_read_the_same() -> Result<(), String> {
        let pts = [[0.4_f32, 0.1, 0.02], [-1.5, 2.25, 0.0325], [3.0e-5, -0.0, 7.0]];
        let packed: Points =
            serde_json::from_str(&format!("{{\"f32le\": \"{}\"}}", pack(&pts))).map_err(|e| e.to_string())?;
        let listed: Points =
            serde_json::from_str(&serde_json::to_string(&pts.map(|p| p.map(f64::from))).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if packed != listed {
            return Err(format!("{packed:?} vs {listed:?}"));
        }
        // through a Value as well (the shim parses the reply into a Value first)
        let v = serde_json::json!({"f32le": pack(&pts)});
        let again: Points = serde_json::from_value(v).map_err(|e| e.to_string())?;
        if again == listed {
            Ok(())
        } else {
            Err("value path differs".to_owned())
        }
    }

    #[test]
    fn a_python_pack_reads_back() -> Result<(), String> {
        // `base64.b64encode(b"".join(struct.pack("<fff", *p) for p in pts))` in Python
        let got = Points::from_f32le_base64("zczMPs3MzD0K16M8AADAvwAAEEC4HgU9").map_err(|e| e.to_string())?;
        let want = [[0.4_f32, 0.1, 0.02], [-1.5, 2.25, 0.0325]].map(|p| p.map(f64::from));
        if got.0 == want { Ok(()) } else { Err(format!("{got:?}")) }
    }

    #[test]
    fn malformed_packs_are_refused() {
        assert_eq!(Points::from_f32le_base64("AAA"), Err(PointsWireError::TextLength(3)));
        assert_eq!(Points::from_f32le_base64("AA*A"), Err(PointsWireError::Base64(2)));
        assert_eq!(Points::from_f32le_base64("AA==AAAA"), Err(PointsWireError::Base64(2)));
        assert_eq!(Points::from_f32le_base64("AAAA"), Err(PointsWireError::Length(3)));
        assert_eq!(
            Points::from_f32le_base64(&pack(&[[f32::NAN, 0.0, 0.0]])),
            Err(PointsWireError::NonFinite(0))
        );
        assert_eq!(Points::from_f32le_base64(""), Ok(Points(Vec::new())));
        assert!(serde_json::from_str::<Points>(r#"{"f64le": "AAAA"}"#).is_err());
        assert!(serde_json::from_str::<Points>("{}").is_err());
    }
}
