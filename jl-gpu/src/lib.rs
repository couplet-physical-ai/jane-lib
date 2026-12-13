//! `jl-gpu`: the hand checker's backbone (an 18-layer residual network with folded batch norms) on the GPU.
//!
//! Infrastructure, not library code: the API is load the weights, run a forward pass, read the pooled features.
//!
//! - CUDA driver API only, loaded at run time (`libcuda`, which every machine with the NVIDIA driver has): no
//!   toolkit, no NVRTC, no cuBLAS on the boxes. The kernels (`kernels/backbone.cu`) are embedded as PTX for the
//!   virtual architecture `compute_70`, which the driver compiles for the GPU it finds (`ops/gen-ptx.py` regenerates
//!   it; `--check` verifies it is current).
//! - One CUDA stream, created at load. Device memory is the weights, five activation buffers and the split
//!   reduction's slices, checked against [`MAX_DEVICE_BYTES`] before anything is allocated.
//! - Layers with few output tiles (the late ones: a 10 x 7 output is 16 blocks of a 4608-long reduction) split their
//!   reduction across blocks so the whole GPU works on them, and sum the slices in a fixed order (the same result on
//!   every run): on a GPU shared with the robot's own work, a serial tail is what a forward pass waits for.
//! - The same `.so` loads on machines with no GPU: [`GpuBackbone::new`] then returns [`GpuError::NoDriver`] and the
//!   caller runs its CPU path.
//!
//! `unsafe`: kernel launches (`cudarc`'s `launch` is `unsafe`: argument types and buffer sizes are the caller's
//! promise) and the driver-library probe. Each site has a SAFETY comment and its own `#[expect]`. This is the only
//! crate besides the Python shim that may contain `unsafe`. What the launches rely on:
//! - the argument list of every launch is checked against its kernel's parameter list (the tables `CONV_IGEMM`,
//!   `SPLITK_SUM`, `MAX_POOL`, `AVG_POOL`, which a test checks against the embedded PTX's `.entry` declarations)
//!   before the launch;
//! - every size is computed with checked arithmetic (an overflow is a [`GpuError::Shape`], never a wrapped size), and
//!   every buffer extent a kernel indexes is checked before the launch;
//! - every buffer lies within [`MAX_DEVICE_BYTES`], so no extent exceeds [`MAX_FLOATS`] (2^26) values and the kernels'
//!   `int` index arithmetic stays far below `i32::MAX`.
#![deny(unsafe_code)]
#![allow(clippy::many_single_char_names, reason = "the convolution notation: h, w, c, k, n")]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

/// The embedded kernels.
const PTX: &str = include_str!("../kernels/backbone.ptx");
/// Device memory the backbone may hold (weights + activations), shared with the robot's own camera images.
pub const MAX_DEVICE_BYTES: usize = 1 << 28;
/// The most `f32` values any buffer holds ([`MAX_DEVICE_BYTES`] / 4): every index the kernels compute in `int` is
/// below it.
pub const MAX_FLOATS: usize = MAX_DEVICE_BYTES / size_of::<f32>();
const _: () = assert!(MAX_FLOATS <= 1 << 30, "the kernels index buffers with int (below 2^31)");

/// A kernel parameter as the PTX declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Param {
    /// A device pointer (`.param .u64`; a null pointer is a 64-bit 0).
    Ptr,
    /// An `int` (`.param .u32`).
    Int,
}

impl Param {
    /// The PTX parameter type.
    #[cfg(test)]
    const fn ptx(self) -> &'static str {
        match self {
            Self::Ptr => ".u64",
            Self::Int => ".u32",
        }
    }
}

/// A kernel's name and parameter list, in order (`kernels/backbone.cu`).
#[derive(Debug)]
struct Kernel {
    name: &'static str,
    params: &'static [Param],
}

use Param::{Int, Ptr};

/// `conv_igemm(in, h, w, cin, wt, bias, cout, k, stride, pad, oh, ow, res, relu, out, ksplit, part)`.
const CONV_IGEMM: Kernel = Kernel {
    name: "conv_igemm",
    params: &[
        Ptr, Int, Int, Int, Ptr, Ptr, Int, Int, Int, Int, Int, Int, Ptr, Int, Ptr, Int, Ptr,
    ],
};
/// `splitk_sum(part, splits, n, cout, bias, res, relu, out)`.
const SPLITK_SUM: Kernel = Kernel {
    name: "splitk_sum",
    params: &[Ptr, Int, Int, Int, Ptr, Ptr, Int, Ptr],
};
/// `max_pool(in, h, w, c, oh, ow, out)`.
const MAX_POOL: Kernel = Kernel {
    name: "max_pool",
    params: &[Ptr, Int, Int, Int, Int, Int, Ptr],
};
/// `avg_pool(in, n, c, out)`.
const AVG_POOL: Kernel = Kernel {
    name: "avg_pool",
    params: &[Ptr, Int, Int, Ptr],
};
/// Every kernel the backbone launches, in the PTX's order.
#[cfg(test)]
const KERNELS: [&Kernel; 4] = [&CONV_IGEMM, &SPLITK_SUM, &MAX_POOL, &AVG_POOL];

/// One launch argument.
#[derive(Debug)]
enum Arg<'a> {
    /// A buffer the kernel reads.
    In(&'a CudaSlice<f32>),
    /// A buffer the kernel writes.
    Out(&'a mut CudaSlice<f32>),
    /// No buffer: a null pointer (an optional input, or no slice buffer).
    Null,
    /// An `int`.
    Int(i32),
}

impl Arg<'_> {
    const fn param(&self) -> Param {
        match self {
            Self::In(_) | Self::Out(_) | Self::Null => Ptr,
            Self::Int(_) => Int,
        }
    }
}

/// The null pointer argument.
static NULL_PTR: u64 = 0;

/// Why the GPU path is not available or failed.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No CUDA driver library on this machine.
    #[error("no CUDA driver on this machine")]
    NoDriver,
    /// The driver is there but has no device.
    #[error("no CUDA device")]
    NoDevice,
    /// A driver call failed.
    #[error("CUDA: {0}")]
    Driver(String),
    /// The driver library panicked (a missing symbol in an old driver).
    #[error("CUDA driver library: {0}")]
    Init(String),
    /// The network does not fit [`MAX_DEVICE_BYTES`].
    #[error("needs {0} bytes of device memory (cap {MAX_DEVICE_BYTES})")]
    TooBig(usize),
    /// A shape or size the kernels cannot take.
    #[error("shape: {0}")]
    Shape(String),
}

impl From<cudarc::driver::DriverError> for GpuError {
    fn from(e: cudarc::driver::DriverError) -> Self {
        Self::Driver(e.to_string())
    }
}

/// One convolution with its batch norm folded in: weights `[k * k * cin, cout]` row-major (rows ordered
/// `(ky, kx, ci)`), bias `[cout]`.
#[derive(Debug, Clone, Copy)]
pub struct ConvSpec<'a> {
    /// Kernel side.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Zero padding.
    pub pad: usize,
    /// Input channels.
    pub cin: usize,
    /// Output channels.
    pub cout: usize,
    /// The weights.
    pub weight: &'a [f32],
    /// The bias.
    pub bias: &'a [f32],
}

/// A residual block: `relu(c2(relu(c1(x))) + shortcut(x))`, the shortcut being `down(x)` or `x`.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec<'a> {
    /// First convolution (followed by a `ReLU`).
    pub c1: ConvSpec<'a>,
    /// Second convolution (the residual is added before the `ReLU`).
    pub c2: ConvSpec<'a>,
    /// The shortcut's convolution, if any.
    pub down: Option<ConvSpec<'a>>,
}

/// The network: stem convolution + `ReLU`, 3x3 / 2 max pool, the blocks, global average pool.
#[derive(Debug, Clone)]
pub struct NetSpec<'a> {
    /// The stem.
    pub stem: ConvSpec<'a>,
    /// The blocks, in order.
    pub blocks: Vec<BlockSpec<'a>>,
}

#[derive(Debug)]
struct Conv {
    k: usize,
    stride: usize,
    pad: usize,
    cin: usize,
    cout: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[derive(Debug)]
struct Block {
    c1: Conv,
    c2: Conv,
    down: Option<Conv>,
}

/// Activation buffers, grown to the largest activation of the current input size, and the split reduction's slices.
#[derive(Debug)]
struct Buffers {
    len: usize,
    part: CudaSlice<f32>,
    x: CudaSlice<f32>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    t: CudaSlice<f32>,
    s: CudaSlice<f32>,
    feat: CudaSlice<f32>,
}

/// What shapes the backbone's numbers on a GPU besides the code.
///
/// The multiprocessor count sets the reduction splits (the order in which the late layers' sums are added), and the
/// driver compiles the embedded PTX for the device's compute capability. Two GPUs that differ in any of these may
/// differ in the last bits of the features (about 1e-6); one GPU gives the same bits on every run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuInfo {
    /// Multiprocessors (the split's `busy` tiles are twice this).
    pub sms: u32,
    /// Compute capability (major, minor).
    pub compute: (u32, u32),
    /// The CUDA driver's version as the driver reports it (`1000 * major + 10 * minor`: 12080 is 12.8).
    pub driver: u32,
}

impl std::fmt::Display for GpuInfo {
    /// `sms=58+cc=12.0+driver=12.8`, as the library's build string records it.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "sms={}+cc={}.{}+driver={}.{}",
            self.sms,
            self.compute.0,
            self.compute.1,
            self.driver.div_euclid(1000),
            self.driver.rem_euclid(1000).div_euclid(10)
        )
    }
}

/// The backbone on one GPU.
#[derive(Debug)]
pub struct GpuBackbone {
    device: String,
    info: GpuInfo,
    stream: Arc<CudaStream>,
    conv: CudaFunction,
    splitk_sum: CudaFunction,
    max_pool: CudaFunction,
    avg_pool: CudaFunction,
    stem: Conv,
    blocks: Vec<Block>,
    weight_bytes: usize,
    /// Output tiles that keep the GPU busy: twice its multiprocessors.
    busy_tiles: usize,
    buffers: Mutex<Option<Buffers>>,
    _module: Arc<CudaModule>,
}

/// How a convolution's reduction is split: `splits` slices of `per` taps (a multiple of the kernel's 16-tap step).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Split {
    splits: usize,
    per: usize,
}

/// The kernel's reduction step (`TILE_K`).
const TILE_K: usize = 16;
/// At least this many steps per slice (shorter slices cost more in slice traffic than they win).
const MIN_STEPS_PER_SLICE: usize = 8;

/// The split for a convolution with `tiles` output tiles and a reduction of `kk` taps on a GPU that `busy` tiles keep
/// busy.
fn split_for(tiles: usize, kk: usize, busy: usize) -> Result<Split, GpuError> {
    let steps = kk.div_ceil(TILE_K).max(1);
    let want = busy.div_ceil(tiles.max(1));
    let most = steps.div_euclid(MIN_STEPS_PER_SLICE).max(1);
    let splits = want.clamp(1, most);
    let per_steps = steps.div_ceil(splits);
    Ok(Split {
        splits: steps.div_ceil(per_steps),
        per: mul(per_steps, TILE_K, "reduction slice")?,
    })
}

/// A caught panic's message: a `&'static str` (`panic!("literal")`, `expect`) or a `String` (`panic!("{x}")`).
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|m| (*m).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic with no message".to_owned())
}

fn i32_of(n: usize, what: &str) -> Result<i32, GpuError> {
    i32::try_from(n).map_err(|_| GpuError::Shape(format!("{what} {n} too large")))
}

fn u32_of(n: usize, what: &str) -> Result<u32, GpuError> {
    u32::try_from(n).map_err(|_| GpuError::Shape(format!("{what} {n} too large")))
}

/// `a * b`, or a shape error (a size that does not fit never reaches a launch).
fn mul(a: usize, b: usize, what: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .ok_or_else(|| GpuError::Shape(format!("{what}: {a} x {b} overflows")))
}

/// The product of `xs`, or a shape error.
fn prod(xs: &[usize], what: &str) -> Result<usize, GpuError> {
    xs.iter().try_fold(1_usize, |acc, &x| mul(acc, x, what))
}

/// `a + b`, or a shape error.
fn add(a: usize, b: usize, what: &str) -> Result<usize, GpuError> {
    a.checked_add(b)
        .ok_or_else(|| GpuError::Shape(format!("{what}: {a} + {b} overflows")))
}

/// The output side of a convolution or pool: `(n + 2 pad - k) / stride + 1` (1 when the kernel overhangs the input).
fn out_side(n: usize, k: usize, stride: usize, pad: usize) -> Result<usize, GpuError> {
    let padded = add(n, mul(2, pad, "padding")?, "padded side")?;
    let steps = padded
        .saturating_sub(k)
        .checked_div(stride)
        .ok_or_else(|| GpuError::Shape("stride 0".to_owned()))?;
    add(steps, 1, "output side")
}

/// Bytes of the network's weights and biases (saturating: a sum past `usize` is past the cap as well).
fn spec_bytes(spec: &NetSpec<'_>) -> usize {
    let conv = |c: &ConvSpec<'_>| {
        c.weight
            .len()
            .saturating_add(c.bias.len())
            .saturating_mul(size_of::<f32>())
    };
    spec.blocks.iter().fold(conv(&spec.stem), |acc, b| {
        acc.saturating_add(conv(&b.c1))
            .saturating_add(conv(&b.c2))
            .saturating_add(b.down.as_ref().map_or(0, conv))
    })
}

impl GpuBackbone {
    /// Loads the network on GPU 0.
    ///
    /// # Errors
    /// [`GpuError::NoDriver`] / [`GpuError::NoDevice`] on a machine without a usable GPU; a driver error; a network
    /// over [`MAX_DEVICE_BYTES`].
    pub fn new(spec: &NetSpec<'_>) -> Result<Self, GpuError> {
        #[expect(
            unsafe_code,
            reason = "the driver-library probe: dlopen of libcuda by its standard names"
        )]
        // SAFETY: `is_culib_present` only tries to open the CUDA driver library and closes it again; opening a
        // shared library runs its initialisers, which for libcuda register nothing in this process.
        let present = unsafe { cudarc::driver::sys::is_culib_present() };
        if !present {
            return Err(GpuError::NoDriver);
        }
        // a driver too old for a symbol cudarc binds panics inside cudarc: report it as an init failure, with its text
        catch_unwind(AssertUnwindSafe(|| Self::init(spec))).unwrap_or_else(|p| Err(GpuError::Init(panic_text(&*p))))
    }

    fn init(spec: &NetSpec<'_>) -> Result<Self, GpuError> {
        use cudarc::driver::sys::CUdevice_attribute as A;
        if CudaContext::device_count()? < 1 {
            return Err(GpuError::NoDevice);
        }
        let weight_bytes = spec_bytes(spec);
        if weight_bytes > MAX_DEVICE_BYTES.div_euclid(2) {
            return Err(GpuError::TooBig(weight_bytes));
        }
        let ctx = CudaContext::new(0)?;
        let device = ctx.name()?;
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let attr = |a| ctx.attribute(a).ok().and_then(|n| u32::try_from(n).ok());
        let sms = attr(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .filter(|&n| n > 0)
            .unwrap_or(16);
        let compute = (
            attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap_or(0),
            attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap_or(0),
        );
        let mut driver: std::ffi::c_int = 0;
        #[expect(unsafe_code, reason = "the driver's version: a plain driver API call")]
        // SAFETY: `cuDriverGetVersion` writes one int through its pointer, which points to the live local `driver`;
        // the driver library is present (checked in `new`) and a missing symbol panics inside cudarc, which `new`
        // catches.
        let got = unsafe { cudarc::driver::sys::cuDriverGetVersion(&raw mut driver) };
        let driver = if got == cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS {
            u32::try_from(driver).unwrap_or(0)
        } else {
            0
        };
        let info = GpuInfo { sms, compute, driver };
        let conv = |c: &ConvSpec<'_>| -> Result<Conv, GpuError> {
            if c.weight.len() != prod(&[c.k, c.k, c.cin, c.cout], "conv weights")? || c.bias.len() != c.cout {
                return Err(GpuError::Shape(format!(
                    "conv {}x{} {}->{} weights",
                    c.k, c.k, c.cin, c.cout
                )));
            }
            Ok(Conv {
                k: c.k,
                stride: c.stride,
                pad: c.pad,
                cin: c.cin,
                cout: c.cout,
                weight: stream.clone_htod(c.weight)?,
                bias: stream.clone_htod(c.bias)?,
            })
        };
        let stem = conv(&spec.stem)?;
        let blocks = spec
            .blocks
            .iter()
            .map(|b| {
                Ok(Block {
                    c1: conv(&b.c1)?,
                    c2: conv(&b.c2)?,
                    down: b.down.as_ref().map(conv).transpose()?,
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        stream.synchronize()?;
        Ok(Self {
            device,
            info,
            conv: module.load_function(CONV_IGEMM.name)?,
            splitk_sum: module.load_function(SPLITK_SUM.name)?,
            max_pool: module.load_function(MAX_POOL.name)?,
            avg_pool: module.load_function(AVG_POOL.name)?,
            stream,
            stem,
            blocks,
            weight_bytes,
            busy_tiles: usize::try_from(sms).unwrap_or(16).saturating_mul(2),
            buffers: Mutex::new(None),
            _module: module,
        })
    }

    /// The GPU's name.
    #[must_use]
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Its multiprocessors, compute capability and driver version.
    #[must_use]
    pub const fn info(&self) -> GpuInfo {
        self.info
    }

    /// Device memory held (weights + activation buffers).
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        let acts = self
            .buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, |b| {
                b.len
                    .saturating_mul(5)
                    .saturating_add(b.part.len())
                    .saturating_add(b.feat.len())
            });
        self.weight_bytes.saturating_add(acts.saturating_mul(size_of::<f32>()))
    }

    /// The split of one convolution producing `oh x ow`.
    fn split(&self, c: &Conv, oh: usize, ow: usize) -> Result<Split, GpuError> {
        let tiles = mul(
            mul(oh, ow, "output pixels")?.div_ceil(64),
            c.cout.div_ceil(64),
            "output tiles",
        )?;
        split_for(tiles, prod(&[c.k, c.k, c.cin], "taps")?, self.busy_tiles)
    }

    /// The output side of `c` on an `h x w` input.
    fn out_of(c: &Conv, (h, w): (usize, usize)) -> Result<(usize, usize), GpuError> {
        Ok((out_side(h, c.k, c.stride, c.pad)?, out_side(w, c.k, c.stride, c.pad)?))
    }

    /// The largest split-reduction slice storage (values) over the network for an `h x w` input (at least 1).
    fn max_partial(&self, h: usize, w: usize) -> Result<usize, GpuError> {
        let mut most = 1;
        let mut see = |c: &Conv, inp: (usize, usize)| -> Result<(usize, usize), GpuError> {
            let (oh, ow) = Self::out_of(c, inp)?;
            let s = self.split(c, oh, ow)?;
            if s.splits > 1 {
                most = most.max(prod(&[s.splits, oh, ow, c.cout], "slices")?);
            }
            Ok((oh, ow))
        };
        let stem = see(&self.stem, (h, w))?;
        let mut cur = (out_side(stem.0, 3, 2, 1)?, out_side(stem.1, 3, 2, 1)?);
        for blk in &self.blocks {
            let one = see(&blk.c1, cur)?;
            if let Some(d) = &blk.down {
                see(d, cur)?;
            }
            cur = see(&blk.c2, one)?;
        }
        Ok(most)
    }

    /// The largest activation (values) for an `h x w` input.
    fn max_activation(&self, h: usize, w: usize) -> Result<usize, GpuError> {
        let s = &self.stem;
        let (sh, sw) = Self::out_of(s, (h, w))?;
        Ok(prod(&[h, w, 3], "input")?.max(prod(&[sh, sw, s.cout], "stem output")?))
    }

    /// Launches `kernel` (the module's `f`) with `args`, after checking them against the kernel's parameter list.
    ///
    /// # Safety
    /// Every buffer in `args` holds the extents the kernel indexes for the integers in `args` and the grid of `cfg`
    /// (each caller states its case), and lies within [`MAX_DEVICE_BYTES`].
    ///
    /// # Errors
    /// Arguments that are not the kernel's parameter list ([`GpuError::Shape`]), or a driver error.
    #[expect(unsafe_code, reason = "a kernel launch")]
    unsafe fn launch(
        &self,
        f: &CudaFunction,
        kernel: &Kernel,
        args: &mut [Arg<'_>],
        cfg: LaunchConfig,
    ) -> Result<(), GpuError> {
        if !args.iter().map(Arg::param).eq(kernel.params.iter().copied()) {
            return Err(GpuError::Shape(format!(
                "{}: arguments {:?} are not its parameters {:?}",
                kernel.name,
                args.iter().map(Arg::param).collect::<Vec<_>>(),
                kernel.params
            )));
        }
        let mut builder = self.stream.launch_builder(f);
        for a in args.iter_mut() {
            match a {
                Arg::In(buf) => builder.arg(*buf),
                Arg::Out(buf) => builder.arg(&mut **buf),
                Arg::Null => builder.arg(&NULL_PTR),
                Arg::Int(v) => builder.arg(&*v),
            };
        }
        // SAFETY: the argument list is the kernel's parameter list in order and type (checked above; `KERNELS` is
        // checked against the embedded PTX's `.entry` declarations by a test), every reference pushed outlives the
        // builder, and the caller's contract covers the extents the kernel indexes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    fn launch_conv(
        &self,
        c: &Conv,
        input: &CudaSlice<f32>,
        (h, w): (usize, usize),
        out: &mut CudaSlice<f32>,
        residual: Option<&CudaSlice<f32>>,
        relu: bool,
        part: &mut CudaSlice<f32>,
    ) -> Result<(usize, usize), GpuError> {
        let (oh, ow) = Self::out_of(c, (h, w))?;
        let need = prod(&[oh, ow, c.cout], "conv output")?;
        let split = self.split(c, oh, ow)?;
        if out.len() < need
            || input.len() < prod(&[h, w, c.cin], "conv input")?
            || residual.is_some_and(|r| r.len() < need)
            || (split.splits > 1 && part.len() < mul(split.splits, need, "slices")?)
        {
            return Err(GpuError::Shape(format!(
                "conv {h}x{w}x{} -> {oh}x{ow}x{}: buffers too small",
                c.cin, c.cout
            )));
        }
        // one block per 64 pixels x 64 output channels (the kernel's TILE_P x TILE_C) per reduction slice, 256 threads
        let cfg = LaunchConfig {
            grid_dim: (
                u32_of(mul(oh, ow, "output pixels")?.div_ceil(64), "pixel tiles")?,
                u32_of(c.cout.div_ceil(64), "channel tiles")?,
                u32_of(split.splits, "reduction slices")?,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (h_, w_, cin, cout) = (
            i32_of(h, "h")?,
            i32_of(w, "w")?,
            i32_of(c.cin, "cin")?,
            i32_of(c.cout, "cout")?,
        );
        let (k, stride, pad) = (i32_of(c.k, "k")?, i32_of(c.stride, "stride")?, i32_of(c.pad, "pad")?);
        let (oh_, ow_) = (i32_of(oh, "oh")?, i32_of(ow, "ow")?);
        let relu = i32::from(relu);
        let per = i32_of(split.per, "slice")?;
        let res = || residual.map_or(Arg::Null, Arg::In);
        let mut args = [
            Arg::In(input),
            Arg::Int(h_),
            Arg::Int(w_),
            Arg::Int(cin),
            Arg::In(&c.weight),
            Arg::In(&c.bias),
            Arg::Int(cout),
            Arg::Int(k),
            Arg::Int(stride),
            Arg::Int(pad),
            Arg::Int(oh_),
            Arg::Int(ow_),
            res(),
            Arg::Int(relu),
            Arg::Out(&mut *out),
            Arg::Int(per),
            if split.splits > 1 {
                Arg::Out(&mut *part)
            } else {
                Arg::Null
            },
        ];
        #[expect(unsafe_code, reason = "a kernel launch")]
        // SAFETY: (`launch` checks the arguments against `conv_igemm`'s parameter list.) Every buffer was checked
        // above to hold the extents the kernel indexes: input h*w*cin, weights k*k*cin*cout and bias cout (at load),
        // output and residual oh*ow*cout, the slices splits*oh*ow*cout, each size computed with checked arithmetic;
        // the kernel bounds-checks pixels, channels and taps against them, and gridDim.z * per covers the k*k*cin
        // taps. Every buffer lies within MAX_DEVICE_BYTES, so the kernel's int indices stay below MAX_FLOATS (2^26).
        unsafe { self.launch(&self.conv, &CONV_IGEMM, &mut args, cfg) }?;
        if split.splits > 1 {
            let (splits, n) = (i32_of(split.splits, "slices")?, i32_of(need, "outputs")?);
            let cfg = LaunchConfig {
                grid_dim: (u32_of(need.div_ceil(256), "outputs")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = [
                Arg::In(&*part),
                Arg::Int(splits),
                Arg::Int(n),
                Arg::Int(cout),
                Arg::In(&c.bias),
                res(),
                Arg::Int(relu),
                Arg::Out(out),
            ];
            #[expect(unsafe_code, reason = "a kernel launch")]
            // SAFETY: (`launch` checks the arguments against `splitk_sum`'s parameter list.) `part` holds splits*n
            // values (checked above), the bias cout, the residual and the output n = oh*ow*cout; the kernel returns
            // for indices past n. Every buffer lies within MAX_DEVICE_BYTES (int indices below 2^26).
            unsafe { self.launch(&self.splitk_sum, &SPLITK_SUM, &mut args, cfg) }?;
        }
        Ok((oh, ow))
    }

    /// The pooled features of an `h x w` channel-last RGB image, normalised (`hwc.len() == h * w * 3`).
    ///
    /// # Errors
    /// A driver error, or an input of the wrong size.
    pub fn features(&self, hwc: &[f32], h: usize, w: usize) -> Result<Vec<f32>, GpuError> {
        if hwc.len() != prod(&[h, w, 3], "input")? || h < 32 || w < 32 {
            return Err(GpuError::Shape(format!("input {w}x{h} with {} values", hwc.len())));
        }
        let mut guard = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
        let need = self.max_activation(h, w)?;
        let need_part = self.max_partial(h, w)?;
        if guard.as_ref().is_none_or(|b| b.len < need || b.part.len() < need_part) {
            let values = add(
                add(mul(need, 5, "activations")?, need_part, "slices")?,
                4096,
                "features",
            )?;
            let bytes = add(self.weight_bytes, mul(values, size_of::<f32>(), "bytes")?, "bytes")?;
            if bytes > MAX_DEVICE_BYTES {
                return Err(GpuError::TooBig(bytes));
            }
            // the old buffers go first, so the peak is the new set only
            *guard = None;
            let alloc = || self.stream.alloc_zeros::<f32>(need);
            *guard = Some(Buffers {
                len: need,
                part: self.stream.alloc_zeros::<f32>(need_part)?,
                x: alloc()?,
                a: alloc()?,
                b: alloc()?,
                t: alloc()?,
                s: alloc()?,
                feat: self.stream.alloc_zeros::<f32>(4096)?,
            });
        }
        let bufs = guard.as_mut().ok_or_else(|| GpuError::Shape("no buffers".to_owned()))?;
        let Buffers {
            x,
            a,
            b,
            t,
            s,
            feat,
            part,
            ..
        } = bufs;
        self.stream.memcpy_htod(hwc, x)?;
        let (sh, sw) = self.launch_conv(&self.stem, x, (h, w), a, None, true, part)?;
        // max pool: a -> b
        let c = self.stem.cout;
        let (ph, pw) = (out_side(sh, 3, 2, 1)?, out_side(sw, 3, 2, 1)?);
        let n = prod(&[ph, pw, c], "pooled")?;
        {
            let cfg = LaunchConfig {
                grid_dim: (u32_of(n.div_ceil(256), "pool blocks")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = [
                Arg::In(&*a),
                Arg::Int(i32_of(sh, "h")?),
                Arg::Int(i32_of(sw, "w")?),
                Arg::Int(i32_of(c, "c")?),
                Arg::Int(i32_of(ph, "oh")?),
                Arg::Int(i32_of(pw, "ow")?),
                Arg::Out(&mut *b),
            ];
            #[expect(unsafe_code, reason = "a kernel launch")]
            // SAFETY: (`launch` checks the arguments against `max_pool`'s parameter list.) `a` holds the stem's
            // sh*sw*c output and `b` (len >= max activation >= sh*sw*c > ph*pw*c) the pooled output; the kernel
            // returns for indices past oh*ow*c. Both lie within MAX_DEVICE_BYTES (int indices below 2^26).
            unsafe { self.launch(&self.max_pool, &MAX_POOL, &mut args, cfg) }?;
        }
        // the current activation lives in `b`; each block writes `a`, then the two swap
        let mut cur = (ph, pw, c);
        for blk in &self.blocks {
            let (h1, w1) = self.launch_conv(&blk.c1, b, (cur.0, cur.1), t, None, true, part)?;
            let res: &CudaSlice<f32> = match &blk.down {
                Some(d) => {
                    self.launch_conv(d, b, (cur.0, cur.1), s, None, false, part)?;
                    s
                }
                None => b,
            };
            let (h2, w2) = self.launch_conv(&blk.c2, t, (h1, w1), a, Some(res), true, part)?;
            std::mem::swap(a, b);
            cur = (h2, w2, blk.c2.cout);
        }
        let (n, c) = (mul(cur.0, cur.1, "pixels")?, cur.2);
        if c > feat.len() {
            return Err(GpuError::Shape(format!("{c} features")));
        }
        {
            let cfg = LaunchConfig {
                grid_dim: (u32_of(c.div_ceil(128), "channels")?, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = [
                Arg::In(&*b),
                Arg::Int(i32_of(n, "n")?),
                Arg::Int(i32_of(c, "c")?),
                Arg::Out(&mut *feat),
            ];
            #[expect(unsafe_code, reason = "a kernel launch")]
            // SAFETY: (`launch` checks the arguments against `avg_pool`'s parameter list.) `b` holds the last block's
            // n*c output and `feat` at least c values (checked above); the kernel returns for channels past c. Both
            // lie within MAX_DEVICE_BYTES (int indices below 2^26).
            unsafe { self.launch(&self.avg_pool, &AVG_POOL, &mut args, cfg) }?;
        }
        let mut out = self.stream.clone_dtoh(&*feat)?;
        drop(guard);
        out.truncate(c);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuInfo, KERNELS, PTX, Split, panic_text, split_for};

    /// Each `.entry` of the PTX: its name and its parameters' types, in order.
    fn entries(ptx: &str) -> Vec<(String, Vec<String>)> {
        let mut out = Vec::new();
        let mut cur: Option<(String, Vec<String>)> = None;
        for line in ptx.lines().map(str::trim) {
            if let Some(rest) = line.strip_prefix(".visible .entry ") {
                cur = Some((rest.trim_end_matches('(').trim().to_owned(), Vec::new()));
            } else if let Some((name, params)) = cur.as_mut() {
                if let Some(p) = line.strip_prefix(".param ") {
                    params.push(p.split_whitespace().next().unwrap_or_default().to_owned());
                } else if line.starts_with(')') {
                    out.push((std::mem::take(name), std::mem::take(params)));
                    cur = None;
                }
            }
        }
        out
    }

    #[test]
    fn the_launch_tables_are_the_ptx_signatures() {
        let want: Vec<(String, Vec<String>)> = KERNELS
            .iter()
            .map(|k| (k.name.to_owned(), k.params.iter().map(|p| p.ptx().to_owned()).collect()))
            .collect();
        assert_eq!(entries(PTX), want);
    }

    #[test]
    fn an_init_panic_keeps_its_text() {
        // the payloads `panic!("literal")`, `panic!("{x}")` and `panic_any(7_u8)` carry
        let payloads: [Box<dyn std::any::Any + Send>; 3] = [
            Box::new("symbol cuFoo not found"),
            Box::new(format!("driver {}", 470)),
            Box::new(7_u8),
        ];
        let texts: Vec<String> = payloads.iter().map(|p| panic_text(&**p)).collect();
        assert_eq!(
            texts,
            ["symbol cuFoo not found", "driver 470", "a panic with no message"]
        );
    }

    #[test]
    fn gpu_info_reads_like_the_build_string() {
        let i = GpuInfo {
            sms: 58,
            compute: (12, 0),
            driver: 12080,
        };
        assert_eq!(i.to_string(), "sms=58+cc=12.0+driver=12.8");
    }

    #[test]
    fn splits_cover_the_reduction() {
        // layer4 of a 224 x 298 input: 7 x 10 outputs, 512 channels, 3 x 3 x 512 taps, on 58 multiprocessors
        let s = split_for(16, 4608, 116);
        assert_eq!(s.ok(), Some(Split { splits: 8, per: 576 }));
        for (tiles, kk, busy) in [
            (1, 1, 1),
            (16, 4608, 2),
            (1, 27, 1000),
            (900, 147, 116),
            (3, 4608, 1_000_000),
        ] {
            let s = split_for(tiles, kk, busy);
            let covers = |s: &Split| {
                s.splits.checked_mul(s.per).is_some_and(|all| all >= kk)
                    && s.splits
                        .checked_sub(1)
                        .and_then(|n| n.checked_mul(s.per))
                        .is_some_and(|fewer| fewer < kk)
            };
            assert!(s.as_ref().is_ok_and(covers), "{tiles} {kk} {busy}: {s:?}");
        }
    }
}
