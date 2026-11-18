//! The hand checker: P(a person's hand is in the work area) from the top camera's frame.
//!
//! A frozen 18-layer `ImageNet` backbone (`resnet18.safetensors`) and a logistic head fit on the robot's own logged
//! frames (`hand_r1.json`: `coef` (512), `intercept`, `band` = the escalation band, `side` = the short side the frame
//! is resized to). Pure Rust inference on the CPU (Winograd and im2col convolutions over faer matrix products). Training stays where it was (the head and any backbone fine-tune
//! are fit offline and exported as safetensors / JSON).
//!
//! Preprocessing is the one the head was fit with: RGB, bilinear resize to short side `side` (bit-exact with the
//! imaging library used at fit time, [`resample`]), scale to `[0, 1]`, `ImageNet` mean / std normalisation.

pub mod resample;
mod resnet;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use jl_core::{Band, Frame, Prob};

pub use resnet::{Folded, FoldedNet, ResNet18, Shape, Workspace};

/// The backbone weights file in a models directory.
pub const BACKBONE_FILE: &str = "resnet18.safetensors";
/// Head files looked for in a models directory, first found wins.
pub const HEAD_FILES: [&str; 2] = ["hand.json", "hand_r1.json"];

/// Width of the backbone's pooled features.
pub const FEATURES: usize = 512;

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
    /// The weights file is malformed.
    #[error("weights {0}: {1}")]
    Weights(PathBuf, String),
    /// A weight has the wrong shape.
    #[error("weight shape: {0}")]
    Shape(String),
    /// `JL_CHECKER_DEVICE=gpu` and the GPU path is not available.
    #[error("GPU required but unavailable: {0}")]
    Gpu(String),
    /// The head gave a frame a non-finite logit (a malformed head or a non-finite feature).
    #[error("non-finite logit {0}")]
    NonFinite(f32),
}

impl From<CheckerError> for jl_core::LibraryError {
    fn from(e: CheckerError) -> Self {
        let kind = match e {
            CheckerError::NonFinite(_) => jl_core::ErrorKind::NonFinite,
            CheckerError::Io(..)
            | CheckerError::Head(..)
            | CheckerError::Missing(_)
            | CheckerError::NoHead(_)
            | CheckerError::Frame(_)
            | CheckerError::Weights(..)
            | CheckerError::Shape(_)
            | CheckerError::Gpu(_) => jl_core::ErrorKind::Checker,
        };
        Self::new(kind, e.to_string())
    }
}

/// Where the backbone runs: `JL_CHECKER_DEVICE` = `auto` (the default: the GPU when one is usable, else the CPU),
/// `cpu`, or `gpu` (the GPU or a load error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    /// The GPU when usable, else the CPU (the reason is kept, [`HandChecker::device`]).
    Auto,
    /// The CPU.
    Cpu,
    /// The GPU, or fail to load.
    Gpu,
}

impl DeviceChoice {
    /// From `JL_CHECKER_DEVICE`.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("JL_CHECKER_DEVICE").ok().as_deref() {
            Some("cpu") => Self::Cpu,
            Some("gpu") => Self::Gpu,
            Some(_) | None => Self::Auto,
        }
    }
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
    if coef.len() != FEATURES {
        return Err(malformed(&format!(
            "{} coefficients for {FEATURES} features",
            coef.len()
        )));
    }
    if !coef.iter().all(|c| c.is_finite()) || !intercept.is_finite() {
        return Err(malformed("non-finite coefficient or intercept"));
    }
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

/// Threads for one forward pass: `JL_CHECKER_THREADS` (default 2).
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

/// When the checker reuses its last answer instead of running the backbone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reuse {
    /// Never (every call runs the backbone).
    Off,
    /// When the frame, or the resized image the backbone would see, is identical to the last one: the answer is the
    /// one the backbone would give (bit for bit).
    Exact,
    /// Also when the resized image differs from the one the cached answer was computed on by at most this mean
    /// absolute difference (0-255 units). Changes answers slightly; measured, never the default.
    Delta(f32),
}

impl Reuse {
    /// From `JL_CHECKER_REUSE`: `off`, `exact` (the default) or `delta:<mean abs diff>`.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("JL_CHECKER_REUSE").ok().as_deref() {
            Some("off") => Self::Off,
            Some(v) if v.starts_with("delta:") => {
                v.trim_start_matches("delta:").parse().map_or(Self::Exact, Self::Delta)
            }
            Some(_) | None => Self::Exact,
        }
    }
}

/// How the checker answered so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckerStats {
    /// Calls.
    pub calls: u64,
    /// Answered from the last frame (identical bytes).
    pub frame_hits: u64,
    /// Answered from the last resized image (identical bytes).
    pub input_hits: u64,
    /// Answered from a resized image within the reuse delta.
    pub delta_hits: u64,
    /// Backbone runs.
    pub forwards: u64,
    /// Backbone runs on the GPU.
    pub gpu_forwards: u64,
    /// GPU forwards that failed (each moved the checker to the CPU for good).
    pub gpu_failures: u64,
    /// Device memory the GPU backbone holds now (weights + activation buffers; 0 on the CPU).
    pub gpu_bytes: u64,
}

/// The last answer and what it was computed on.
#[derive(Debug, Default)]
struct Last {
    shape: (usize, usize, usize),
    frame: Vec<u8>,
    resized: resample::Rgb,
    feat: Vec<f32>,
}

#[derive(Debug, Default)]
struct State {
    ws: Workspace,
    last: Option<Last>,
    stats: CheckerStats,
    /// The GPU backbone while it works; a failed forward drops it (the CPU takes over for good).
    gpu: Option<jl_gpu::GpuBackbone>,
    /// Where the backbone runs and, on the CPU, why not on the GPU.
    device: String,
}

/// The hand checker.
#[derive(Debug)]
pub struct HandChecker {
    net: ResNet18,
    head: Head,
    reuse: Reuse,
    state: Mutex<State>,
}

/// Mean absolute difference of two equal-size images (0-255 units).
fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    let sum: u64 = a.iter().zip(b).map(|(x, y)| u64::from(x.abs_diff(*y))).sum();
    let n = u64::try_from(a.len().max(1)).unwrap_or(u64::MAX);
    let mean =
        num_traits::ToPrimitive::to_f64(&sum).unwrap_or(f64::MAX) / num_traits::ToPrimitive::to_f64(&n).unwrap_or(1.0);
    f64_to_f32(mean)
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
        Self::load_on(backbone, head_path, DeviceChoice::from_env())
    }

    /// Loads from explicit files onto a device.
    ///
    /// # Errors
    /// A file is missing or malformed; [`CheckerError::Gpu`] for [`DeviceChoice::Gpu`] without a usable GPU.
    pub fn load_on(backbone: &Path, head_path: &Path, choice: DeviceChoice) -> Result<Self, CheckerError> {
        if !backbone.is_file() {
            return Err(CheckerError::Io(
                backbone.to_owned(),
                std::io::Error::from(std::io::ErrorKind::NotFound),
            ));
        }
        let head = head(head_path)?;
        let (net, folded) = ResNet18::load_folded(backbone)?;
        let cpu = || format!("cpu, {} threads", threads());
        let (gpu, device) = match choice {
            DeviceChoice::Cpu => (None, format!("{} (JL_CHECKER_DEVICE=cpu)", cpu())),
            DeviceChoice::Auto | DeviceChoice::Gpu => match jl_gpu::GpuBackbone::new(&folded.spec()) {
                Ok(g) => {
                    let d = format!("gpu {} ({} MB of weights)", g.device(), g.device_bytes() >> 20);
                    (Some(g), d)
                }
                Err(e) if choice == DeviceChoice::Gpu => return Err(CheckerError::Gpu(e.to_string())),
                Err(e) => (None, format!("{} (gpu unavailable: {e})", cpu())),
            },
        };
        drop(folded);
        Ok(Self {
            net,
            head,
            reuse: Reuse::from_env(),
            state: Mutex::new(State {
                gpu,
                device,
                ..State::default()
            }),
        })
    }

    /// Where the backbone runs, and on the CPU why not on the GPU (for the run's log).
    #[must_use]
    pub fn device(&self) -> String {
        self.lock().device.clone()
    }

    /// The same checker with another reuse policy.
    #[must_use]
    pub const fn with_reuse(mut self, reuse: Reuse) -> Self {
        self.reuse = reuse;
        self
    }

    /// The reuse policy.
    #[must_use]
    pub const fn reuse(&self) -> Reuse {
        self.reuse
    }

    /// How the checker answered so far.
    #[must_use]
    pub fn stats(&self) -> CheckerStats {
        let st = self.lock();
        let gpu_bytes = st
            .gpu
            .as_ref()
            .map_or(0, |g| u64::try_from(g.device_bytes()).unwrap_or(u64::MAX));
        CheckerStats { gpu_bytes, ..st.stats }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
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
        let (w, h) = resample::short_side_size(frame.width(), frame.height(), self.head.side)
            .ok_or_else(|| CheckerError::Frame("size".to_owned()))?;
        let run = || resample::resize_frame(frame, w, h);
        pool()
            .map_or_else(run, |p| p.install(run))
            .ok_or_else(|| CheckerError::Frame("resize".to_owned()))
    }

    /// The backbone on a resized image (normalised in place into the workspace): on the GPU while it works, else on
    /// the CPU. A failed GPU forward moves the checker to the CPU for good and is counted.
    fn forward(&self, st: &mut State, im: &resample::Rgb) -> Result<Vec<f32>, CheckerError> {
        let x = ResNet18::input_buffer(&mut st.ws, im.height, im.width);
        for (px, rgb) in x.as_chunks_mut::<3>().0.iter_mut().zip(im.data.as_chunks::<3>().0) {
            for ((slot, &v), (m, s)) in px.iter_mut().zip(rgb).zip(MEAN.iter().zip(STD.iter())) {
                *slot = (f32::from(v) / 255.0 - m) / s;
            }
        }
        if let Some(gpu) = &st.gpu {
            match gpu.features(x, im.height, im.width) {
                Ok(f) => {
                    st.stats.gpu_forwards = st.stats.gpu_forwards.saturating_add(1);
                    return Ok(f);
                }
                Err(e) => {
                    st.stats.gpu_failures = st.stats.gpu_failures.saturating_add(1);
                    st.device = format!("cpu, {} threads (gpu failed at run time: {e})", threads());
                    st.gpu = None;
                }
            }
        }
        self.forward_cpu(&mut st.ws, im)
    }

    fn forward_cpu(&self, ws: &mut Workspace, im: &resample::Rgb) -> Result<Vec<f32>, CheckerError> {
        let n = pool().map_or(1, rayon::ThreadPool::current_num_threads);
        match pool() {
            Some(p) => p.install(|| self.net.forward(ws, im.height, im.width, n)),
            None => self.net.forward(ws, im.height, im.width, n),
        }
    }

    /// The 512 backbone features of a frame (the last answer when the reuse policy allows it).
    ///
    /// # Errors
    /// The frame is empty or inference failed.
    pub fn features(&self, frame: &Frame<'_>) -> Result<Vec<f32>, CheckerError> {
        let shape = (frame.height(), frame.width(), frame.channels().count());
        let mut guard = self.lock();
        let st = &mut *guard;
        st.stats.calls = st.stats.calls.saturating_add(1);
        if self.reuse != Reuse::Off
            && let Some(last) = &st.last
            && last.shape == shape
            && last.frame == frame.pixels()
        {
            st.stats.frame_hits = st.stats.frame_hits.saturating_add(1);
            return Ok(last.feat.clone());
        }
        let im = self.resized(frame)?;
        if let Some(last) = &mut st.last
            && last.resized.width == im.width
            && last.resized.height == im.height
        {
            let hit = match self.reuse {
                Reuse::Off => None,
                Reuse::Exact => (last.resized.data == im.data).then_some(&mut st.stats.input_hits),
                Reuse::Delta(d) => {
                    if last.resized.data == im.data {
                        Some(&mut st.stats.input_hits)
                    } else {
                        (mean_abs_diff(&last.resized.data, &im.data) <= d).then_some(&mut st.stats.delta_hits)
                    }
                }
            };
            if let Some(counter) = hit {
                *counter = counter.saturating_add(1);
                if self.reuse == Reuse::Exact {
                    last.shape = shape;
                    last.frame.clear();
                    last.frame.extend_from_slice(frame.pixels());
                }
                return Ok(last.feat.clone());
            }
        }
        let feat = self.forward(st, &im)?;
        st.stats.forwards = st.stats.forwards.saturating_add(1);
        let last = st.last.get_or_insert_with(Last::default);
        last.shape = shape;
        last.frame.clear();
        last.frame.extend_from_slice(frame.pixels());
        last.resized = im;
        last.feat.clone_from(&feat);
        drop(guard);
        Ok(feat)
    }

    /// The backbone's features of a frame, always computed (timings, parity checks).
    ///
    /// # Errors
    /// The frame is empty or inference failed.
    pub fn features_uncached(&self, frame: &Frame<'_>) -> Result<Vec<f32>, CheckerError> {
        let im = self.resized(frame)?;
        let mut st = self.lock();
        self.forward(&mut st, &im)
    }

    /// P(hand in the work area) of a frame.
    ///
    /// # Errors
    /// The frame is empty or inference failed.
    pub fn p_hand(&self, frame: &Frame<'_>) -> Result<Prob, CheckerError> {
        let f = self.features(frame)?;
        self.p_from_features(&f)
    }

    /// The head on features: `1 / (1 + exp(-(f . coef + intercept)))`, in single precision like the fit-time code.
    ///
    /// # Errors
    /// [`CheckerError::NonFinite`] when the logit is not a finite number (never mapped to "no hand").
    pub fn p_from_features(&self, f: &[f32]) -> Result<Prob, CheckerError> {
        if f.len() != self.head.coef.len() {
            return Err(CheckerError::Shape(format!(
                "{} features for a {}-wide head",
                f.len(),
                self.head.coef.len()
            )));
        }
        let dot: f32 = f.iter().zip(&self.head.coef).map(|(a, b)| a * b).sum();
        let z = dot + f64_to_f32(self.head.intercept);
        if !z.is_finite() {
            return Err(CheckerError::NonFinite(z));
        }
        let p = 1.0 / (1.0 + (-z).exp());
        // the sigmoid of a finite logit is in [0, 1]
        Prob::new(f64::from(p)).map_err(|_| CheckerError::NonFinite(p))
    }
}
