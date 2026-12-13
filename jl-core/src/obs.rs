//! Observations: what the robot delivers at a question (camera frames, sensors, the routine's caption and notes).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ValueError;
use crate::point::Arm;
use crate::touch::WristLoad;

/// A bench camera's name as the robot reports it (e.g. the top camera or a wrist camera).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CameraId(String);

impl CameraId {
    /// The overhead camera's name (the hand checker reads it).
    pub const TOP: &'static str = "top";

    /// A camera id.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CameraId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Pixel layout of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Channels {
    /// 8-bit RGB.
    Rgb,
    /// 8-bit RGBA (the alpha channel is ignored by every checker).
    Rgba,
}

impl Channels {
    /// Bytes per pixel.
    #[must_use]
    pub const fn count(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    /// From a channel count.
    ///
    /// # Errors
    /// [`ValueError::FrameShape`] for anything but 3 or 4.
    pub fn from_count(n: usize) -> Result<Self, ValueError> {
        match n {
            3 => Ok(Self::Rgb),
            4 => Ok(Self::Rgba),
            other => Err(ValueError::FrameShape(format!("{other} channels"))),
        }
    }
}

/// One camera frame, borrowed (zero-copy) from the robot's buffer: `height x width x channels` bytes, row-major,
/// contiguous.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    height: usize,
    width: usize,
    channels: Channels,
    pixels: &'a [u8],
}

impl fmt::Debug for Frame<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("height", &self.height)
            .field("width", &self.width)
            .field("channels", &self.channels)
            .finish_non_exhaustive()
    }
}

impl<'a> Frame<'a> {
    /// A frame over a pixel buffer.
    ///
    /// # Errors
    /// [`ValueError::FrameShape`] when the buffer length is not `height * width * channels` or a side is zero.
    pub fn new(height: usize, width: usize, channels: Channels, pixels: &'a [u8]) -> Result<Self, ValueError> {
        let want = height.checked_mul(width).and_then(|n| n.checked_mul(channels.count()));
        match want {
            Some(n) if n == pixels.len() && height > 0 && width > 0 => Ok(Self {
                height,
                width,
                channels,
                pixels,
            }),
            Some(_) | None => Err(ValueError::FrameShape(format!(
                "{height}x{width}x{} over {} bytes",
                channels.count(),
                pixels.len()
            ))),
        }
    }

    /// Rows.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Columns.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Pixel layout.
    #[must_use]
    pub const fn channels(&self) -> Channels {
        self.channels
    }

    /// The raw bytes (row-major, `channels` bytes per pixel).
    #[must_use]
    pub const fn pixels(&self) -> &'a [u8] {
        self.pixels
    }

    /// Row `y` as RGB(A) bytes, or `None` past the last row.
    #[must_use]
    pub fn row(&self, y: usize) -> Option<&'a [u8]> {
        let stride = self.width.checked_mul(self.channels.count())?;
        let start = y.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        self.pixels.get(start..end)
    }
}

/// The frames delivered at one question, by camera.
#[derive(Debug, Clone, Default)]
pub struct Frames<'a> {
    cams: Vec<(CameraId, Frame<'a>)>,
}

impl<'a> Frames<'a> {
    /// No frames.
    #[must_use]
    pub const fn new() -> Self {
        Self { cams: Vec::new() }
    }

    /// Adds (or replaces) a camera's frame.
    pub fn insert(&mut self, cam: CameraId, frame: Frame<'a>) {
        if let Some(slot) = self.cams.iter_mut().find(|(c, _)| *c == cam) {
            slot.1 = frame;
        } else {
            self.cams.push((cam, frame));
        }
    }

    /// A camera's frame.
    #[must_use]
    pub fn get(&self, cam: &str) -> Option<&Frame<'a>> {
        self.cams.iter().find(|(c, _)| c.as_str() == cam).map(|(_, f)| f)
    }

    /// Every camera, in delivery order.
    pub fn iter(&self) -> impl Iterator<Item = (&CameraId, &Frame<'a>)> {
        self.cams.iter().map(|(c, f)| (c, f))
    }

    /// Number of cameras.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.cams.len()
    }

    /// No camera delivered a frame.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cams.is_empty()
    }
}

/// One arm's gripper and motion sensors (`None` = not reported).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ArmSensors {
    /// Gripper opening (the sensor reports millimetres; converted on the way in).
    pub gripper_opening: Option<crate::Metres>,
    /// Gripper effort (the robot's own units).
    pub gripper_effort: Option<f64>,
    /// The gripper reports it closed on an object.
    pub closed_on_object: Option<bool>,
    /// The arm is moving.
    pub arm_moving: Option<bool>,
}

/// A sensor value the robot reported that has no typed slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SensorValue {
    /// A number.
    Number(f64),
    /// A flag.
    Flag(bool),
    /// Text.
    Text(String),
    /// Reported as absent.
    Missing,
}

/// The robot's sensor block at a question.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sensors {
    /// Left arm.
    pub left: ArmSensors,
    /// Right arm.
    pub right: ArmSensors,
    /// Everything else the robot reported, by name.
    pub extra: BTreeMap<String, SensorValue>,
    /// The left wrist's force reading (`left_wrist_force_n`, `left_wrist_torque_nm`; `None` = not reported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_wrist: Option<WristLoad>,
    /// The right wrist's force reading (`right_wrist_force_n`, `right_wrist_torque_nm`; `None` = not reported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_wrist: Option<WristLoad>,
}

impl Sensors {
    /// An arm's wrist force reading, when the robot reported one.
    #[must_use]
    pub const fn wrist(&self, arm: Arm) -> Option<&WristLoad> {
        match arm {
            Arm::Left => self.left_wrist.as_ref(),
            Arm::Right => self.right_wrist.as_ref(),
        }
    }
}

/// The routine's own caption of what it is doing (e.g. "grasp: approach").
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Caption(String);

impl Caption {
    /// A caption.
    #[must_use]
    pub fn new(caption: impl Into<String>) -> Self {
        Self(caption.into())
    }

    /// The caption text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One of the routine's own notes (its event log): an event name and its fields.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    /// The event name the routine wrote.
    pub event: String,
    /// Its fields, as the routine wrote them.
    pub fields: serde_json::Map<String, serde_json::Value>,
}

impl Note {
    /// A field.
    #[must_use]
    pub fn field(&self, key: &str) -> Option<&serde_json::Value> {
        self.fields.get(key)
    }

    /// A text field.
    #[must_use]
    pub fn text(&self, key: &str) -> Option<&str> {
        self.fields.get(key).and_then(serde_json::Value::as_str)
    }

    /// A field's truth value as the routine's language reads it (absent, null, false, 0, "" and empty lists are
    /// false).
    #[must_use]
    pub fn truthy(&self, key: &str) -> bool {
        self.fields.get(key).is_some_and(truthy)
    }
}

/// A JSON value's truth value as the routine's language reads it.
#[must_use]
pub fn truthy(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        serde_json::Value::String(s) => !s.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    }
}

/// Everything observed at one question.
#[derive(Debug, Clone, Default)]
pub struct Observation<'a> {
    /// Camera frames (after the robot's own sensing path).
    pub frames: Frames<'a>,
    /// The sensor block.
    pub sensors: Sensors,
    /// The routine's caption.
    pub stage: Caption,
}
