//! The wrist force reading and the force moves: typed requests on the routine bridge's wire.
//!
//! Each arm has a force/torque sensor between the wrist and the hand. A library reads it in two ways:
//! - with every sensor block ([`crate::Sensors::wrist`]): the push on the hand from outside, in newtons, bench frame,
//!   and the moment at the wrist, in the hand's own frame;
//! - with these requests ([`crate::Routine::ask_touch`], [`TouchRequest`] -> [`TouchReply`]): the reading now, taking
//!   the hand's own load off again, and three force moves of the robot's controls layer (a straight move until the
//!   hand is pushed back, a press-and-slide along a surface, a spiral search for a hole).
//!
//! The requests are an enum of their own, next to [`crate::RoutineRequest`] and on the same wire: the routine bridge
//! routes the five ops to the supervisor's `sup.touch.call`. A request is `{"op": <name>, "arm": "left" | "right",
//! ...}`, the answer `{"kind": <name>, "ok": ..., "reason": ..., ...}`.
//! Every answer has `ok`; it is false, with the reason in plain words, when the move stopped short or the cell has no
//! wrist reading ("no wrist reading"), so a library that asks in such a cell gets an answer, never an error. Lengths
//! are metres, forces newtons, times seconds, angles radians; directions are bench-frame vectors of any length.
//!
//! The fields each answer documents are typed. The controls layer may report more (the frame count, a trace when
//! asked): those arrive in the answer's `more`, as the wire carries them, so a new field never makes an answer a
//! wire error. A number the robot could not read (not finite) arrives as null: a typed field then reads `None`.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};

use crate::point::Arm;

/// A three-component vector on the wire (`[x, y, z]`).
pub type Vec3 = [f64; 3];

/// A vector whose components may arrive as null (a reading that was not finite): `None` unless all three are numbers.
fn vec3<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec3>, D::Error> {
    let v: Option<[Option<f64>; 3]> = Option::deserialize(d)?;
    Ok(v.and_then(|[x, y, z]| Some([x?, y?, z?])))
}

// ------------------------------------------------------------------------------------------------ requests

/// The wrist reading now. Reply: [`WristReading`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WristForce {
    /// The arm.
    pub arm: Arm,
}

/// Take the hand's own load off the reading again (the hand still and touching nothing). Reply: [`WristZeroed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZeroWrist {
    /// The arm.
    pub arm: Arm,
}

/// Move the hand in a straight line along `direction` (bench frame) until it is pushed back with `force_n`, at most
/// `max_travel`. The hand holds where it stopped. Reply: [`ContactMove`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoveUntilContact {
    /// The arm.
    pub arm: Arm,
    /// The direction (bench frame, any length).
    pub direction: Vec3,
    /// The push that stops the move (N).
    #[serde(default = "MoveUntilContact::default_force_n")]
    pub force_n: f64,
    /// Speed (m/s).
    #[serde(default = "MoveUntilContact::default_speed")]
    pub speed: f64,
    /// The longest move (m).
    #[serde(default = "MoveUntilContact::default_max_travel")]
    pub max_travel: f64,
}

impl MoveUntilContact {
    /// The supervisor's defaults: 3 N, 1 cm/s, at most 10 cm.
    #[must_use]
    pub const fn new(arm: Arm, direction: Vec3) -> Self {
        Self {
            arm,
            direction,
            force_n: Self::default_force_n(),
            speed: Self::default_speed(),
            max_travel: Self::default_max_travel(),
        }
    }

    const fn default_force_n() -> f64 {
        3.0
    }

    const fn default_speed() -> f64 {
        0.01
    }

    const fn default_max_travel() -> f64 {
        0.10
    }
}

/// Press a surface while the hand slides along it. Reply: [`SlideMove`].
///
/// Finds the surface whose outward `normal` is given, presses it with `force_n` while the hand slides by `stroke`
/// (bench frame), then lifts off by `lift`. `with_trace`: the answer's `more` carries the trace (`[t, x, y, z, force]`
/// per frame).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressAndSlide {
    /// The arm.
    pub arm: Arm,
    /// The surface's outward normal (bench frame, any length).
    pub normal: Vec3,
    /// The slide (bench frame, m).
    pub stroke: Vec3,
    /// The press (N).
    #[serde(default = "PressAndSlide::default_force_n")]
    pub force_n: f64,
    /// Sliding speed (m/s).
    #[serde(default = "PressAndSlide::default_speed")]
    pub speed: f64,
    /// Lift-off at the end (m).
    #[serde(default = "PressAndSlide::default_lift")]
    pub lift: f64,
    /// Report the trace.
    #[serde(default)]
    pub with_trace: bool,
}

impl PressAndSlide {
    /// The supervisor's defaults: 5 N, 2 cm/s, 1 cm lift-off, no trace.
    #[must_use]
    pub const fn new(arm: Arm, normal: Vec3, stroke: Vec3) -> Self {
        Self {
            arm,
            normal,
            stroke,
            force_n: Self::default_force_n(),
            speed: Self::default_speed(),
            lift: Self::default_lift(),
            with_trace: false,
        }
    }

    const fn default_force_n() -> f64 {
        5.0
    }

    const fn default_speed() -> f64 {
        0.02
    }

    const fn default_lift() -> f64 {
        0.01
    }
}

/// Search for a hole on a spiral. Reply: [`SpiralMove`].
///
/// Presses along `axis` (the direction a part goes in) with `force_n` and moves sideways on a spiral (`pitch` per
/// turn, out to `max_radius`) until the hand sinks `drop`: the part found its hole. `tilt` leans the hand toward the
/// search direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpiralSearch {
    /// The arm.
    pub arm: Arm,
    /// The direction the part goes in (bench frame, any length).
    pub axis: Vec3,
    /// The press (N).
    #[serde(default = "SpiralSearch::default_force_n")]
    pub force_n: f64,
    /// Spiral pitch (m per turn).
    #[serde(default = "SpiralSearch::default_pitch")]
    pub pitch: f64,
    /// The widest the spiral goes (m).
    #[serde(default = "SpiralSearch::default_max_radius")]
    pub max_radius: f64,
    /// Sideways speed (m/s).
    #[serde(default = "SpiralSearch::default_speed")]
    pub speed: f64,
    /// The sink that means found (m).
    #[serde(default = "SpiralSearch::default_drop")]
    pub drop: f64,
    /// Lean of the hand toward the search direction (rad).
    #[serde(default)]
    pub tilt: f64,
}

impl SpiralSearch {
    /// The supervisor's defaults: 4 N, 1 mm pitch, out to 6 mm, 4 mm/s, found at a 2 mm sink, no tilt.
    #[must_use]
    pub const fn new(arm: Arm, axis: Vec3) -> Self {
        Self {
            arm,
            axis,
            force_n: Self::default_force_n(),
            pitch: Self::default_pitch(),
            max_radius: Self::default_max_radius(),
            speed: Self::default_speed(),
            drop: Self::default_drop(),
            tilt: 0.0,
        }
    }

    const fn default_force_n() -> f64 {
        4.0
    }

    const fn default_pitch() -> f64 {
        0.001
    }

    const fn default_max_radius() -> f64 {
        0.006
    }

    const fn default_speed() -> f64 {
        0.004
    }

    const fn default_drop() -> f64 {
        0.002
    }
}

// ------------------------------------------------------------------------------------------------ answers

/// The wrist reading now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WristReading {
    /// A reading was taken.
    pub ok: bool,
    /// Why not (empty when `ok`).
    #[serde(default)]
    pub reason: String,
    /// The arm.
    #[serde(default)]
    pub arm: Option<Arm>,
    /// The push on the hand from outside (N, bench frame; the hand's own load taken off).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub force_n: Option<Vec3>,
    /// The moment at the wrist (N*m, hand frame).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub torque_nm: Option<Vec3>,
    /// The raw load (N, hand frame, the hand's weight included).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub hand_force_n: Option<Vec3>,
    /// The raw load's spread over the last frame (N).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub spread_n: Option<Vec3>,
    /// The hand's own load was taken off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zeroed: Option<bool>,
    /// Anything else reported.
    #[serde(flatten)]
    pub more: BTreeMap<String, serde_json::Value>,
}

/// The hand's own load, taken off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WristZeroed {
    /// Done.
    pub ok: bool,
    /// Why not (empty when `ok`).
    #[serde(default)]
    pub reason: String,
    /// The arm.
    #[serde(default)]
    pub arm: Option<Arm>,
    /// The load taken off (N, bench frame).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub hand_load_n: Option<Vec3>,
    /// Anything else reported.
    #[serde(flatten)]
    pub more: BTreeMap<String, serde_json::Value>,
}

/// A move until contact ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactMove {
    /// It stopped on the push asked for.
    pub ok: bool,
    /// Why not, in plain words (empty when `ok`).
    #[serde(default)]
    pub reason: String,
    /// How long it took (s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_s: Option<f64>,
    /// The hand was pushed back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact: Option<bool>,
    /// The push against the move at the stop (N).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<f64>,
    /// How far it moved (m).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub travel: Option<f64>,
    /// Where the hand stopped (bench frame, m).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub tcp: Option<Vec3>,
    /// Anything else reported.
    #[serde(flatten)]
    pub more: BTreeMap<String, serde_json::Value>,
}

/// A press-and-slide ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlideMove {
    /// The whole stroke ran.
    pub ok: bool,
    /// Why not, in plain words (empty when `ok`).
    #[serde(default)]
    pub reason: String,
    /// How long it took (s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_s: Option<f64>,
    /// The mean press over the stroke (N).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_mean: Option<f64>,
    /// Its spread (N).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_std: Option<f64>,
    /// The share of the stroke in contact (0 to 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub touch_frac: Option<f64>,
    /// How long the press took to settle (s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settle: Option<f64>,
    /// Anything else reported (with `with_trace`: `trace`).
    #[serde(flatten)]
    pub more: BTreeMap<String, serde_json::Value>,
}

/// A spiral search ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpiralMove {
    /// It ran to the end (found or not: see `found`).
    pub ok: bool,
    /// Why not, in plain words (empty when `ok`).
    #[serde(default)]
    pub reason: String,
    /// How long it took (s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_s: Option<f64>,
    /// The hand sank: the part found its hole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub found: Option<bool>,
    /// Where, from the first touch (bench frame, m).
    #[serde(default, deserialize_with = "vec3", skip_serializing_if = "Option::is_none")]
    pub offset: Option<Vec3>,
    /// How far the hand sank (m).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sink: Option<f64>,
    /// The path's length (m).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_len: Option<f64>,
    /// Anything else reported.
    #[serde(flatten)]
    pub more: BTreeMap<String, serde_json::Value>,
}

// ------------------------------------------------------------------------------------------------ the wire enums

/// A wrist request (the wire form: `{"op": <snake_case name>, ...fields}`). A library builds the request types and
/// calls [`crate::Routine::ask_touch`], which pairs each with its reply type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum TouchRequest {
    /// [`WristForce`].
    WristForce(WristForce),
    /// [`ZeroWrist`].
    ZeroWrist(ZeroWrist),
    /// [`MoveUntilContact`].
    MoveUntilContact(MoveUntilContact),
    /// [`PressAndSlide`].
    PressAndSlide(PressAndSlide),
    /// [`SpiralSearch`].
    SpiralSearch(SpiralSearch),
}

impl TouchRequest {
    /// Every wire name (`op`), in the enum's order.
    pub const OPS: [&'static str; 5] = [
        "wrist_force",
        "zero_wrist",
        "move_until_contact",
        "press_and_slide",
        "spiral_search",
    ];

    /// The wire name (`op`).
    #[must_use]
    pub const fn op(&self) -> &'static str {
        match self {
            Self::WristForce(_) => "wrist_force",
            Self::ZeroWrist(_) => "zero_wrist",
            Self::MoveUntilContact(_) => "move_until_contact",
            Self::PressAndSlide(_) => "press_and_slide",
            Self::SpiralSearch(_) => "spiral_search",
        }
    }
}

/// The answer to a [`TouchRequest`] (the wire form: `{"kind": <the request's op>, "ok": ..., ...fields}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TouchReply {
    /// [`WristReading`].
    WristForce(WristReading),
    /// [`WristZeroed`].
    ZeroWrist(WristZeroed),
    /// [`ContactMove`].
    MoveUntilContact(ContactMove),
    /// [`SlideMove`].
    PressAndSlide(SlideMove),
    /// [`SpiralMove`].
    SpiralSearch(SpiralMove),
}

impl TouchReply {
    /// The wire name (`kind`).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::WristForce(_) => "wrist_force",
            Self::ZeroWrist(_) => "zero_wrist",
            Self::MoveUntilContact(_) => "move_until_contact",
            Self::PressAndSlide(_) => "press_and_slide",
            Self::SpiralSearch(_) => "spiral_search",
        }
    }

    /// The reading or move ran as asked (`ok` on the wire).
    #[must_use]
    pub const fn ok(&self) -> bool {
        match self {
            Self::WristForce(r) => r.ok,
            Self::ZeroWrist(r) => r.ok,
            Self::MoveUntilContact(r) => r.ok,
            Self::PressAndSlide(r) => r.ok,
            Self::SpiralSearch(r) => r.ok,
        }
    }
}

/// A wrist request type paired with its reply type: [`crate::Routine::ask_touch`] sends it and returns the typed
/// reply, or one [`crate::AskError::UnexpectedReply`] when the answer is of another kind.
pub trait TouchAsk: Into<TouchRequest> {
    /// The reply type.
    type Reply;

    /// The typed reply, when `reply` is of this request's kind (None: another kind).
    fn reply(reply: TouchReply) -> Option<Self::Reply>;
}

macro_rules! touch_paired {
    ($($req:ident => $reply:ty),* $(,)?) => {
        $(
            impl From<$req> for TouchRequest {
                fn from(q: $req) -> Self {
                    Self::$req(q)
                }
            }

            impl TouchAsk for $req {
                type Reply = $reply;
                fn reply(reply: TouchReply) -> Option<$reply> {
                    if let TouchReply::$req(r) = reply { Some(r) } else { None }
                }
            }
        )*
    };
}

touch_paired!(
    WristForce => WristReading,
    ZeroWrist => WristZeroed,
    MoveUntilContact => ContactMove,
    PressAndSlide => SlideMove,
    SpiralSearch => SpiralMove,
);

// ------------------------------------------------------------------------------------------------ the sensor block

/// One wrist's reading in a sensor block.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WristLoad {
    /// The push on the hand from outside (N, bench frame `[x, y, z]`, z up; the hand's own load taken off at the
    /// start of the shift).
    pub force_n: Vec3,
    /// The moment at the wrist (N*m, hand frame: z along the fingers, y across them), when reported.
    pub torque_nm: Option<Vec3>,
}

impl WristLoad {
    /// The sensor block's keys for an arm: (force, torque).
    #[must_use]
    pub const fn keys(arm: Arm) -> (&'static str, &'static str) {
        match arm {
            Arm::Left => ("left_wrist_force_n", "left_wrist_torque_nm"),
            Arm::Right => ("right_wrist_force_n", "right_wrist_torque_nm"),
        }
    }

    /// From the sensor block's values: the force must be three finite numbers; a torque that is not is left out.
    #[must_use]
    pub fn from_values(force: &[f64], torque: Option<&[f64]>) -> Option<Self> {
        let three = |v: &[f64]| -> Option<Vec3> {
            match *v {
                [x, y, z] if x.is_finite() && y.is_finite() && z.is_finite() => Some([x, y, z]),
                _ => None,
            }
        };
        Some(Self {
            force_n: three(force)?,
            torque_nm: torque.and_then(three),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ContactMove, MoveUntilContact, PressAndSlide, SlideMove, SpiralMove, SpiralSearch, WristForce, WristLoad,
        WristReading, WristZeroed, ZeroWrist,
    };
    use super::{TouchAsk, TouchReply, TouchRequest};
    use crate::point::Arm;
    use crate::{AskError, Detached, ErrorKind, Routine};

    fn wire(q: impl Into<TouchRequest>) -> String {
        serde_json::to_string(&q.into()).unwrap_or_default()
    }

    fn request(text: &str) -> Option<TouchRequest> {
        serde_json::from_str(text).ok()
    }

    fn reply(text: &str) -> Option<TouchReply> {
        serde_json::from_str(text).ok()
    }

    #[test]
    fn the_requests_are_the_supervisors_wire() {
        assert_eq!(
            wire(WristForce { arm: Arm::Left }),
            r#"{"op":"wrist_force","arm":"left"}"#
        );
        assert_eq!(
            wire(ZeroWrist { arm: Arm::Right }),
            r#"{"op":"zero_wrist","arm":"right"}"#
        );
        assert_eq!(
            wire(MoveUntilContact::new(Arm::Left, [0.0, 0.0, -1.0])),
            r#"{"op":"move_until_contact","arm":"left","direction":[0.0,0.0,-1.0],"force_n":3.0,"speed":0.01,"max_travel":0.1}"#
        );
        assert_eq!(
            wire(PressAndSlide::new(Arm::Right, [0.0, 0.0, 1.0], [0.06, 0.0, 0.0])),
            r#"{"op":"press_and_slide","arm":"right","normal":[0.0,0.0,1.0],"stroke":[0.06,0.0,0.0],"force_n":5.0,"speed":0.02,"lift":0.01,"with_trace":false}"#
        );
        assert_eq!(
            wire(SpiralSearch::new(Arm::Left, [0.0, 0.0, -1.0])),
            r#"{"op":"spiral_search","arm":"left","axis":[0.0,0.0,-1.0],"force_n":4.0,"pitch":0.001,"max_radius":0.006,"speed":0.004,"drop":0.002,"tilt":0.0}"#
        );
        for (q, op) in [
            (TouchRequest::from(WristForce { arm: Arm::Left }), "wrist_force"),
            (ZeroWrist { arm: Arm::Left }.into(), "zero_wrist"),
            (
                MoveUntilContact::new(Arm::Left, [1.0, 0.0, 0.0]).into(),
                "move_until_contact",
            ),
            (
                PressAndSlide::new(Arm::Left, [0.0, 0.0, 1.0], [0.0, 0.05, 0.0]).into(),
                "press_and_slide",
            ),
            (SpiralSearch::new(Arm::Left, [0.0, 0.0, -1.0]).into(), "spiral_search"),
        ] {
            assert_eq!(q.op(), op);
            assert!(TouchRequest::OPS.contains(&op), "{op}");
            let text = serde_json::to_string(&q).unwrap_or_default();
            assert_eq!(request(&text).as_ref(), Some(&q), "{text}");
        }
    }

    #[test]
    fn a_short_request_takes_the_supervisors_defaults() {
        assert_eq!(
            request(r#"{"op":"move_until_contact","arm":"left","direction":[0,0,-1]}"#),
            Some(TouchRequest::MoveUntilContact(MoveUntilContact::new(
                Arm::Left,
                [0.0, 0.0, -1.0]
            )))
        );
        assert_eq!(
            request(r#"{"op":"move_until_contact","arm":"left","direction":[0,0,-1],"force_n":8}"#),
            Some(TouchRequest::MoveUntilContact(MoveUntilContact {
                force_n: 8.0,
                ..MoveUntilContact::new(Arm::Left, [0.0, 0.0, -1.0])
            }))
        );
        assert_eq!(
            request(r#"{"op":"spiral_search","arm":"right","axis":[0,0,-1],"tilt":0.1}"#),
            Some(TouchRequest::SpiralSearch(SpiralSearch {
                tilt: 0.1,
                ..SpiralSearch::new(Arm::Right, [0.0, 0.0, -1.0])
            }))
        );
        for bad in [
            r#"{"op":"wrist_force"}"#,
            r#"{"op":"wrist_force","arm":"Left"}"#,
            r#"{"op":"wrist_force","arm":"left","frames":3}"#,
            r#"{"op":"move_until_contact","arm":"left"}"#,
            r#"{"op":"move_until_contact","arm":"left","direction":[0,-1]}"#,
            r#"{"op":"press_and_slide","arm":"left","normal":[0,0,1],"stroke":[0,0,0],"force":5}"#,
            r#"{"op":"touch","arm":"left"}"#,
        ] {
            assert_eq!(request(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_answers_read_as_the_supervisor_writes_them() {
        let rp = reply(
            r#"{"kind":"wrist_force","ok":true,"arm":"left","force_n":[0.1,-0.2,3.0],"torque_nm":[0.0,0.01,0.0],
                "hand_force_n":[0.0,0.0,-9.0],"spread_n":[0.01,0.01,0.02],"zeroed":true}"#,
        );
        let rd = rp.and_then(WristForce::reply);
        assert_eq!(rd.as_ref().and_then(|rd| rd.force_n), Some([0.1, -0.2, 3.0]));
        assert_eq!(rd.as_ref().and_then(|rd| rd.arm), Some(Arm::Left));
        assert_eq!(rd.as_ref().and_then(|rd| rd.zeroed), Some(true));
        assert!(
            rd.as_ref()
                .is_some_and(|rd| rd.ok && rd.reason.is_empty() && rd.more.is_empty())
        );

        let off = r#"{"kind":"wrist_force","ok":false,"reason":"no wrist reading"}"#;
        let rd = reply(off).and_then(WristForce::reply);
        assert!(
            rd.as_ref()
                .is_some_and(|rd| !rd.ok && rd.reason == "no wrist reading" && rd.force_n.is_none())
        );
        for kind in ["zero_wrist", "move_until_contact", "press_and_slide", "spiral_search"] {
            let rp = reply(&format!(
                r#"{{"kind":"{kind}","ok":false,"reason":"no wrist reading"}}"#
            ));
            assert_eq!(rp.as_ref().map(TouchReply::kind), Some(kind), "{kind}");
        }

        let zr = reply(r#"{"kind":"zero_wrist","ok":true,"arm":"right","hand_load_n":[0.0,0.0,-9.045]}"#)
            .and_then(ZeroWrist::reply);
        assert_eq!(zr.and_then(|zr| zr.hand_load_n), Some([0.0, 0.0, -9.045]));

        let mv = reply(
            r#"{"kind":"move_until_contact","ok":true,"reason":"","t_s":1.2,"contact":true,"force":3.1,
                "contact_force":[0.0,0.0,3.1],"travel":0.012,"tcp":[0.4,0.1,0.02],"frames":40}"#,
        )
        .and_then(MoveUntilContact::reply);
        assert_eq!(mv.as_ref().and_then(|mv| mv.tcp), Some([0.4, 0.1, 0.02]));
        assert_eq!(mv.as_ref().and_then(|mv| mv.contact), Some(true));
        assert_eq!(
            mv.as_ref()
                .map(|mv| mv.more.keys().map(String::as_str).collect::<Vec<_>>()),
            Some(vec!["contact_force", "frames"])
        );

        let sl = reply(
            r#"{"kind":"press_and_slide","ok":true,"reason":"","t_s":4.0,"force_cmd":5.0,"force_mean":4.95,
                "force_std":1.6,"force_min":0.0,"force_max":9.0,"touch_frac":0.93,"settle":null,"stroke":0.06,
                "depth":0.001,"trace":[[0.0,0.4,0.1,0.02,4.9]]}"#,
        )
        .and_then(PressAndSlide::reply);
        assert_eq!(sl.as_ref().and_then(|sl| sl.touch_frac), Some(0.93));
        assert_eq!(sl.as_ref().and_then(|sl| sl.settle), None);
        assert!(sl.as_ref().is_some_and(|sl| sl.more.contains_key("trace")));

        let sp = reply(
            r#"{"kind":"spiral_search","ok":true,"reason":"","t_s":6.0,"found":true,"offset":[0.001,null,0.0],
                "sink":0.0021,"path_len":0.03,"frames":200}"#,
        )
        .and_then(SpiralSearch::reply);
        assert_eq!(sp.as_ref().and_then(|sp| sp.found), Some(true));
        assert_eq!(
            sp.as_ref().and_then(|sp| sp.offset),
            None,
            "a component that was not finite: no offset"
        );
        assert_eq!(sp.as_ref().and_then(|sp| sp.sink), Some(0.0021));

        assert!(
            reply(r#"{"kind":"wrist_force","reason":"x"}"#).is_none(),
            "ok is required"
        );
    }

    #[test]
    fn the_answers_round_trip() {
        let answers = [
            TouchReply::WristForce(WristReading {
                ok: true,
                reason: String::new(),
                arm: Some(Arm::Right),
                force_n: Some([0.0, 0.5, 2.0]),
                torque_nm: None,
                hand_force_n: None,
                spread_n: None,
                zeroed: Some(false),
                more: std::collections::BTreeMap::new(),
            }),
            TouchReply::ZeroWrist(WristZeroed {
                ok: false,
                reason: "no wrist reading".to_owned(),
                arm: None,
                hand_load_n: None,
                more: std::collections::BTreeMap::new(),
            }),
            TouchReply::MoveUntilContact(ContactMove {
                ok: false,
                reason: "no contact within the travel".to_owned(),
                t_s: Some(10.0),
                contact: Some(false),
                force: Some(0.2),
                travel: Some(0.1),
                tcp: None,
                more: std::iter::once(("frames".to_owned(), serde_json::json!(300))).collect(),
            }),
            TouchReply::PressAndSlide(SlideMove {
                ok: true,
                reason: String::new(),
                t_s: Some(3.0),
                force_mean: Some(5.0),
                force_std: Some(1.0),
                touch_frac: Some(1.0),
                settle: Some(0.3),
                more: std::collections::BTreeMap::new(),
            }),
            TouchReply::SpiralSearch(SpiralMove {
                ok: true,
                reason: String::new(),
                t_s: Some(2.0),
                found: Some(false),
                offset: Some([0.0, 0.0, 0.0]),
                sink: Some(0.0),
                path_len: Some(0.05),
                more: std::collections::BTreeMap::new(),
            }),
        ];
        for a in answers {
            let text = serde_json::to_string(&a).unwrap_or_default();
            assert!(text.starts_with(&format!(r#"{{"kind":"{}","ok":"#, a.kind())), "{text}");
            assert_eq!(reply(&text).as_ref(), Some(&a), "{text}");
        }
    }

    #[test]
    fn a_routine_without_a_wrist_reading_fails_every_request() {
        let e = Detached.ask_touch(WristForce { arm: Arm::Left });
        assert!(matches!(e, Err(AskError::Routine { op: "wrist_force", .. })), "{e:?}");
        assert_eq!(e.err().map(|x| x.kind()), Some(ErrorKind::Bridge));
        let e = Detached.ask_touch(SpiralSearch::new(Arm::Right, [0.0, 0.0, -1.0]));
        assert!(
            e.as_ref()
                .is_err_and(|x| x.to_string() == "spiral_search: not available: spiral_search: no wrist reading"),
            "{e:?}"
        );
        let other = TouchReply::ZeroWrist(WristZeroed {
            ok: true,
            reason: String::new(),
            arm: None,
            hand_load_n: None,
            more: std::collections::BTreeMap::new(),
        });
        assert!(other.ok());
        assert_eq!(WristForce::reply(other), None);
    }

    #[test]
    fn the_sensor_keys() {
        assert_eq!(
            WristLoad::keys(Arm::Left),
            ("left_wrist_force_n", "left_wrist_torque_nm")
        );
        assert_eq!(
            WristLoad::keys(Arm::Right),
            ("right_wrist_force_n", "right_wrist_torque_nm")
        );
        let w = WristLoad::from_values(&[0.0, 0.0, 2.0], Some(&[0.0, 0.1, 0.0]));
        assert_eq!(w.map(|w| w.force_n), Some([0.0, 0.0, 2.0]));
        assert_eq!(w.and_then(|w| w.torque_nm), Some([0.0, 0.1, 0.0]));
        assert_eq!(WristLoad::from_values(&[0.0, 2.0], None), None);
        assert_eq!(WristLoad::from_values(&[0.0, f64::NAN, 2.0], None), None);
        let w = WristLoad::from_values(&[0.0, 0.0, 2.0], Some(&[f64::INFINITY, 0.0, 0.0]));
        assert_eq!(w.map(|w| w.torque_nm), Some(None));
    }
}
