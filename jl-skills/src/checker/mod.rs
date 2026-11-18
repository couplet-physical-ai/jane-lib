//! The hand checker: P(a person's hand is in the work area) from the top camera's frame.
//!
//! A frozen 18-layer `ImageNet` backbone (`resnet18.safetensors`) and a logistic head fit on the robot's own logged
//! frames (`hand_r1.json`: `coef` (512), `intercept`, `band` = the escalation band, `side` = the short side the frame
//! is resized to). Pure Rust inference (candle, CPU). Training stays where it was (the head and any backbone fine-tune
//! are fit offline and exported as safetensors / JSON).
//!
//! Preprocessing is the one the head was fit with: RGB, bilinear resize to short side `side` (bit-exact with the
//! imaging library used at fit time, [`resample`]), scale to `[0, 1]`, `ImageNet` mean / std normalisation.

pub mod resample;
mod resnet;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use jl_core::{Band, Frame, Prob};

pub use resnet::ResNet18;

/// The backbone weights file in a models directory.
pub const BACKBONE_FILE: &str = "resnet18.safetensors";
/// Head files looked for in a models directory, first found wins.
pub const HEAD_FILES: [&str; 2] = ["hand.json", "hand_r1.json"];

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// A checker that cannot load or run.
#[derive(Debug, thiserror::Error)]
pub enum CheckerError {
    /// A file could not be read.
    #[error("read {0}: {1}")]
    Io(PathBuf, std::io::Error),
    /// The head file is malformed.
    #[error("head {0}: {1}")]
    Head(PathBuf, String),
    /// A backbone tensor is missing.
    #[error("backbone tensor {0} missing")]
    Missing(String),
    /// No head file in the models directory.
    #[error("no hand head in {0}")]
    NoHead(PathBuf),
    /// The frame is empty or could not be resized.
    #[error("frame unusable: {0}")]
    Frame(String),
    /// A tensor operation failed.
    #[error("tensor: {0}")]
    Tensor(#[from] candle_core::Error),
}

/// The logistic head.
#[derive(Debug, Clone)]
struct Head {
    coef: Vec<f32>,
    intercept: f64,
    band: Band,
    side: usize,
}

fn head(path: &Path) -> Result<Head, CheckerError> {
    let txt = std::fs::read_to_string(path).map_err(|e| CheckerError::Io(path.to_owned(), e))?;
    let malformed = |m: &str| CheckerError::Head(path.to_owned(), m.to_owned());
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| malformed(&e.to_string()))?;
    let coef = v
        .get("coef")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| malformed("coef"))?
        .iter()
        .map(|c| c.as_f64().map(f64_to_f32))
        .collect::<Option<Vec<f32>>>()
        .ok_or_else(|| malformed("coef values"))?;
    let intercept = v
        .get("intercept")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| malformed("intercept"))?;
    let band = v
        .get("band")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| malformed("band"))?;
    let edge = |i: usize| {
        band.get(i)
            .and_then(serde_json::Value::as_f64)
            .and_then(|x| Prob::new(x).ok())
    };
    let band = Band::new(
        edge(0).ok_or_else(|| malformed("band lo"))?,
        edge(1).ok_or_else(|| malformed("band hi"))?,
    )
    .map_err(|e| malformed(&e.to_string()))?;
    let side = v.get("side").and_then(serde_json::Value::as_u64).unwrap_or(224);
    let side = usize::try_from(side).map_err(|e| malformed(&e.to_string()))?;
    Ok(Head {
        coef,
        intercept,
        band,
        side,
    })
}

/// The nearest `f32` (the head's coefficients are stored as decimal text of `f32` values).
fn f64_to_f32(x: f64) -> f32 {
    num_traits::ToPrimitive::to_f32(&x).unwrap_or(f32::NAN)
}

fn threads() -> usize {
    std::env::var("JL_CHECKER_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .unwrap_or(2)
}

fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(threads()).build().ok())
        .as_ref()
}

/// The hand checker.
#[derive(Debug)]
pub struct HandChecker {
    net: ResNet18,
    head: Head,
}

impl HandChecker {
    /// Loads `resnet18.safetensors` and the first of `hand.json` / `hand_r1.json` from a models directory.
    ///
    /// # Errors
    /// A file is missing or malformed.
    pub fn load(dir: &Path) -> Result<Self, CheckerError> {
        let head_path = HEAD_FILES
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.is_file())
            .ok_or_else(|| CheckerError::NoHead(dir.to_owned()))?;
        Self::load_files(&dir.join(BACKBONE_FILE), &head_path)
    }

    /// Loads from explicit backbone and head files.
    ///
    /// # Errors
    /// A file is missing or malformed.
    pub fn load_files(backbone: &Path, head_path: &Path) -> Result<Self, CheckerError> {
        if !backbone.is_file() {
            return Err(CheckerError::Io(
                backbone.to_owned(),
                std::io::Error::from(std::io::ErrorKind::NotFound),
            ));
        }
        Ok(Self {
            net: ResNet18::load(backbone)?,
            head: head(head_path)?,
        })
    }

    /// The escalation band: confident when `p < lo` or `p >= hi`.
    #[must_use]
    pub const fn band(&self) -> Band {
        self.head.band
    }

    /// The frame resized to the head's short side (before normalisation).
    ///
    /// # Errors
    /// The frame is empty.
    pub fn resized(&self, frame: &Frame<'_>) -> Result<resample::Rgb, CheckerError> {
        let rgb = resample::Rgb::from_frame(frame);
        let (w, h) = resample::short_side_size(rgb.width, rgb.height, self.head.side)
            .ok_or_else(|| CheckerError::Frame("size".to_owned()))?;
        resample::resize(&rgb, w, h).ok_or_else(|| CheckerError::Frame("resize".to_owned()))
    }

    /// The preprocessed input of a frame: `[3, H, W]` channel-first values, `H`, `W`.
    ///
    /// # Errors
    /// The frame is empty.
    pub fn input(&self, frame: &Frame<'_>) -> Result<(Vec<f32>, usize, usize), CheckerError> {
        let im = self.resized(frame)?;
        let (w, h) = (im.width, im.height);
        let plane = w.saturating_mul(h);
        let mut chw = vec![0.0_f32; plane.saturating_mul(3)];
        let (pixels, _) = im.data.as_chunks::<3>();
        for (i, px) in pixels.iter().enumerate() {
            for (c, (&v, (m, s))) in px.iter().zip(MEAN.iter().zip(STD.iter())).enumerate() {
                if let Some(slot) = chw.get_mut(c.saturating_mul(plane).saturating_add(i)) {
                    *slot = (f32::from(v) / 255.0 - m) / s;
                }
            }
        }
        Ok((chw, h, w))
    }

    /// The 512 backbone features of a frame.
    ///
    /// # Errors
    /// The frame is empty or inference failed.
    pub fn features(&self, frame: &Frame<'_>) -> Result<Vec<f32>, CheckerError> {
        let (chw, h, w) = self.input(frame)?;
        let run = || self.net.forward(&chw, h, w);
        pool().map_or_else(run, |p| p.install(run))
    }

    /// P(hand in the work area) of a frame.
    ///
    /// # Errors
    /// The frame is empty or inference failed.
    pub fn p_hand(&self, frame: &Frame<'_>) -> Result<Prob, CheckerError> {
        let f = self.features(frame)?;
        Ok(self.p_from_features(&f))
    }

    /// The head on features: `1 / (1 + exp(-(f . coef + intercept)))`, in single precision like the fit-time code.
    #[must_use]
    pub fn p_from_features(&self, f: &[f32]) -> Prob {
        let dot: f32 = f.iter().zip(&self.head.coef).map(|(a, b)| a * b).sum();
        let z = dot + f64_to_f32(self.head.intercept);
        let p = 1.0 / (1.0 + (-z).exp());
        Prob::new(f64::from(p)).unwrap_or_else(|_| if p.is_nan() { Prob::ZERO } else { Prob::ONE })
    }
}
