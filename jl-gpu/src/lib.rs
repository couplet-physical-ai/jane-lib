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
//! crate besides the Python shim that may contain `unsafe`.
#![deny(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    reason = "sizes of a fixed network: products of layer extents that the device-memory cap bounds far below usize"
)]
#![allow(clippy::many_single_char_names, reason = "the convolution notation: h, w, c, k, n")]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

/// The embedded kernels.
const PTX: &str = include_str!("../kernels/backbone.ptx");
/// Device memory the backbone may hold (weights + activations), shared with the robot's own camera images.
pub const MAX_DEVICE_BYTES: usize = 256 << 20;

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

/// The backbone on one GPU.
#[derive(Debug)]
pub struct GpuBackbone {
    device: String,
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
fn split_for(tiles: usize, kk: usize, busy: usize) -> Split {
    let steps = kk.div_ceil(TILE_K).max(1);
    let want = busy.div_ceil(tiles.max(1));
    let most = (steps / MIN_STEPS_PER_SLICE).max(1);
    let splits = want.clamp(1, most);
    let per_steps = steps.div_ceil(splits);
    Split {
        splits: steps.div_ceil(per_steps),
        per: per_steps * TILE_K,
    }
}

fn i32_of(n: usize, what: &str) -> Result<i32, GpuError> {
    i32::try_from(n).map_err(|_| GpuError::Shape(format!("{what} {n} too large")))
}

fn u32_of(n: usize, what: &str) -> Result<u32, GpuError> {
    u32::try_from(n).map_err(|_| GpuError::Shape(format!("{what} {n} too large")))
}

const fn out_side(n: usize, k: usize, stride: usize, pad: usize) -> usize {
    (n + 2 * pad).saturating_sub(k) / stride + 1
}

fn spec_bytes(spec: &NetSpec<'_>) -> usize {
    let conv = |c: &ConvSpec<'_>| (c.weight.len() + c.bias.len()) * size_of::<f32>();
    conv(&spec.stem)
        + spec
            .blocks
            .iter()
            .map(|b| conv(&b.c1) + conv(&b.c2) + b.down.as_ref().map_or(0, conv))
            .sum::<usize>()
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
        // a driver too old for a symbol cudarc binds panics inside cudarc: report it as an init failure
        catch_unwind(AssertUnwindSafe(|| Self::init(spec)))
            .unwrap_or_else(|p| Err(GpuError::Init(p.downcast_ref::<String>().cloned().unwrap_or_default())))
    }

    fn init(spec: &NetSpec<'_>) -> Result<Self, GpuError> {
        if CudaContext::device_count()? < 1 {
            return Err(GpuError::NoDevice);
        }
        let weight_bytes = spec_bytes(spec);
        if weight_bytes > MAX_DEVICE_BYTES / 2 {
            return Err(GpuError::TooBig(weight_bytes));
        }
        let ctx = CudaContext::new(0)?;
        let device = ctx.name()?;
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let sms = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .ok()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(16);
        let conv = |c: &ConvSpec<'_>| -> Result<Conv, GpuError> {
            if c.weight.len() != c.k * c.k * c.cin * c.cout || c.bias.len() != c.cout {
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
            conv: module.load_function("conv_igemm")?,
            splitk_sum: module.load_function("splitk_sum")?,
            max_pool: module.load_function("max_pool")?,
            avg_pool: module.load_function("avg_pool")?,
            stream,
            stem,
            blocks,
            weight_bytes,
            busy_tiles: 2 * sms,
            buffers: Mutex::new(None),
            _module: module,
        })
    }

    /// The GPU's name.
    #[must_use]
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Device memory held (weights + activation buffers).
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        let acts = self
            .buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, |b| b.len * 5 + b.part.len() + b.feat.len());
        self.weight_bytes + acts * size_of::<f32>()
    }

    /// The split of one convolution producing `oh x ow`.
    fn split(&self, c: &Conv, oh: usize, ow: usize) -> Split {
        let tiles = (oh * ow).div_ceil(64) * c.cout.div_ceil(64);
        split_for(tiles, c.k * c.k * c.cin, self.busy_tiles)
    }

    /// The largest split-reduction slice storage (values) over the network for an `h x w` input (at least 1).
    fn max_partial(&self, h: usize, w: usize) -> usize {
        let mut most = 1;
        let mut see = |c: &Conv, (ih, iw): (usize, usize)| {
            let (oh, ow) = (out_side(ih, c.k, c.stride, c.pad), out_side(iw, c.k, c.stride, c.pad));
            let s = self.split(c, oh, ow);
            if s.splits > 1 {
                most = most.max(s.splits * oh * ow * c.cout);
            }
            (oh, ow)
        };
        let stem = see(&self.stem, (h, w));
        let mut cur = (out_side(stem.0, 3, 2, 1), out_side(stem.1, 3, 2, 1));
        for blk in &self.blocks {
            let one = see(&blk.c1, cur);
            if let Some(d) = &blk.down {
                see(d, cur);
            }
            cur = see(&blk.c2, one);
        }
        most
    }

    /// The largest activation (values) for an `h x w` input.
    fn max_activation(&self, h: usize, w: usize) -> usize {
        let s = &self.stem;
        let (sh, sw) = (out_side(h, s.k, s.stride, s.pad), out_side(w, s.k, s.stride, s.pad));
        (h * w * 3).max(sh * sw * s.cout)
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
        let (oh, ow) = (out_side(h, c.k, c.stride, c.pad), out_side(w, c.k, c.stride, c.pad));
        let need = oh * ow * c.cout;
        let split = self.split(c, oh, ow);
        if out.len() < need
            || input.len() < h * w * c.cin
            || residual.is_some_and(|r| r.len() < need)
            || (split.splits > 1 && part.len() < split.splits * need)
        {
            return Err(GpuError::Shape(format!(
                "conv {h}x{w}x{} -> {oh}x{ow}x{}: buffers too small",
                c.cin, c.cout
            )));
        }
        // one block per 64 pixels x 64 output channels (the kernel's TILE_P x TILE_C) per reduction slice, 256 threads
        let cfg = LaunchConfig {
            grid_dim: (
                u32_of((oh * ow).div_ceil(64), "pixel tiles")?,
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
        let null = 0_u64;
        let mut args = self.stream.launch_builder(&self.conv);
        args.arg(input).arg(&h_).arg(&w_).arg(&cin);
        args.arg(&c.weight).arg(&c.bias).arg(&cout);
        args.arg(&k).arg(&stride).arg(&pad).arg(&oh_).arg(&ow_);
        match residual {
            Some(r) => args.arg(r),
            None => args.arg(&null),
        };
        args.arg(&relu).arg(&mut *out).arg(&per);
        if split.splits > 1 {
            args.arg(&mut *part);
        } else {
            args.arg(&null);
        }
        #[expect(unsafe_code, reason = "a kernel launch")]
        // SAFETY: the arguments match `conv_igemm`'s parameter list in order and type (const float*, int x3, const
        // float* x2, int x6, const float* (or a null pointer as a 64-bit 0), int, float*, int, float* (or null));
        // every buffer was checked above to hold the extents the kernel indexes (input h*w*cin, weights k*k*cin*cout
        // and bias cout at load, output and residual oh*ow*cout, the slices splits*oh*ow*cout); the kernel
        // bounds-checks pixels, channels and taps against those extents; gridDim.z * per covers the k*k*cin taps.
        unsafe { args.launch(cfg) }?;
        if split.splits > 1 {
            let (splits, n) = (i32_of(split.splits, "slices")?, i32_of(need, "outputs")?);
            let mut args = self.stream.launch_builder(&self.splitk_sum);
            args.arg(&*part).arg(&splits).arg(&n).arg(&cout).arg(&c.bias);
            match residual {
                Some(r) => args.arg(r),
                None => args.arg(&null),
            };
            args.arg(&relu).arg(out);
            let cfg = LaunchConfig {
                grid_dim: (u32_of(need.div_ceil(256), "outputs")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            #[expect(unsafe_code, reason = "a kernel launch")]
            // SAFETY: `splitk_sum(const float*, int splits, int n, int cout, const float*, const float* (or null),
            // int, float*)` in order; `part` holds splits*n values (checked above), the bias cout, the residual and
            // the output n = oh*ow*cout; the kernel returns for indices past n.
            unsafe { args.launch(cfg) }?;
        }
        Ok((oh, ow))
    }

    /// The pooled features of an `h x w` channel-last RGB image, normalised (`hwc.len() == h * w * 3`).
    ///
    /// # Errors
    /// A driver error, or an input of the wrong size.
    pub fn features(&self, hwc: &[f32], h: usize, w: usize) -> Result<Vec<f32>, GpuError> {
        if hwc.len() != h * w * 3 || h < 32 || w < 32 {
            return Err(GpuError::Shape(format!("input {w}x{h} with {} values", hwc.len())));
        }
        let mut guard = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
        let need = self.max_activation(h, w);
        let need_part = self.max_partial(h, w);
        if guard.as_ref().is_none_or(|b| b.len < need || b.part.len() < need_part) {
            let bytes = self.weight_bytes + (need * 5 + need_part + 4096) * size_of::<f32>();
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
        let (ph, pw) = (out_side(sh, 3, 2, 1), out_side(sw, 3, 2, 1));
        let n = ph * pw * c;
        {
            let (sh_, sw_, c_, ph_, pw_) = (
                i32_of(sh, "h")?,
                i32_of(sw, "w")?,
                i32_of(c, "c")?,
                i32_of(ph, "oh")?,
                i32_of(pw, "ow")?,
            );
            let mut args = self.stream.launch_builder(&self.max_pool);
            args.arg(&*a)
                .arg(&sh_)
                .arg(&sw_)
                .arg(&c_)
                .arg(&ph_)
                .arg(&pw_)
                .arg(&mut *b);
            let cfg = LaunchConfig {
                grid_dim: (u32_of(n.div_ceil(256), "pool blocks")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            #[expect(unsafe_code, reason = "a kernel launch")]
            // SAFETY: `max_pool(const float*, int h, int w, int c, int oh, int ow, float*)` in order; `a` holds the
            // stem's sh*sw*c output and `b` (len >= max activation >= sh*sw*c > ph*pw*c) the pooled output; the
            // kernel returns for indices past oh*ow*c.
            unsafe { args.launch(cfg) }?;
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
        let (n, c) = (cur.0 * cur.1, cur.2);
        if c > feat.len() {
            return Err(GpuError::Shape(format!("{c} features")));
        }
        {
            let (n_, c_) = (i32_of(n, "n")?, i32_of(c, "c")?);
            let mut args = self.stream.launch_builder(&self.avg_pool);
            args.arg(&*b).arg(&n_).arg(&c_).arg(&mut *feat);
            let cfg = LaunchConfig {
                grid_dim: (u32_of(c.div_ceil(128), "channels")?, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            #[expect(unsafe_code, reason = "a kernel launch")]
            // SAFETY: `avg_pool(const float*, int n, int c, float*)` in order; `b` holds the last block's n*c output
            // and `feat` at least c values (checked above); the kernel returns for channels past c.
            unsafe { args.launch(cfg) }?;
        }
        let mut out = self.stream.clone_dtoh(&*feat)?;
        drop(guard);
        out.truncate(c);
        Ok(out)
    }
}
