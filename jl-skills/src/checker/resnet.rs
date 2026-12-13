//! The 18-layer residual network (`ImageNet` backbone, classifier removed) on the CPU, batch norms folded into the
//! convolutions at load time.
//!
//! Activations are channel-last (`H x W x C`, row-major) in buffers reused across calls (a [`Workspace`]); the large
//! buffers are allocated once, when they first grow to the frame size.
//!
//! - 3x3 stride-1 convolutions (13 of the 20, 85% of the multiply-adds) use Winograd `F(2x2, 3x3)`: a 4x4 input tile
//!   transform, 16 independent matrix products `[tiles, c_in] x [c_in, c_out]` (2.25x fewer multiply-adds than the
//!   direct convolution) and a 2x2 output transform fused with the bias, the residual and the `ReLU`.
//! - The others (the 7x7 stem, the 3x3 stride-2 and 1x1 stride-2 convolutions) are im2col + one matrix product into
//!   an output pre-filled with the bias.
//!
//! Matrix products are faer's (safe API). Weights are transformed / packed once at load, in double precision.
#![allow(
    clippy::many_single_char_names,
    reason = "the convolution and Winograd notation: x (input), k (kernel), s (stride), U, V, M (the transforms)"
)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "index arithmetic of a fixed network over buffers sized from the same shapes a few lines above; an \
              out-of-range index is a bug that must stop the program, not a value to recover from"
)]

use std::collections::HashMap;
use std::path::Path;

use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

use super::CheckerError;

const BN_EPS: f64 = 1e-5;

/// An activation's shape (channel-last).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Rows.
    pub h: usize,
    /// Columns.
    pub w: usize,
    /// Channels.
    pub c: usize,
}

impl Shape {
    const fn len(self) -> usize {
        self.h * self.w * self.c
    }
}

/// Buffers reused across forward passes.
#[derive(Debug, Default)]
pub struct Workspace {
    x: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    t: Vec<f32>,
    s: Vec<f32>,
    cols: Vec<f32>,
    v: Vec<f32>,
    m: Vec<f32>,
}

/// `buf[..n]`, growing the buffer when needed (contents unspecified: every user overwrites what it reads).
fn take(buf: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if buf.len() < n {
        buf.resize(n, 0.0);
    }
    &mut buf[..n]
}

fn par(threads: usize) -> Par {
    if threads > 1 { Par::rayon(threads) } else { Par::Seq }
}

/// One convolution's folded weights.
#[derive(Debug)]
enum Kernel {
    /// `[k * k * c_in, c_out]` row-major (rows ordered `(ky, kx, c_in)`).
    Packed {
        wt: Vec<f32>,
        k: usize,
        stride: usize,
        pad: usize,
    },
    /// Winograd `U = G g G^T`: 16 matrices `[c_in, c_out]` row-major, one after the other.
    Winograd { u: Vec<f32> },
}

/// A convolution's folded weights in the packed form, for building the GPU network.
#[derive(Debug)]
pub struct Folded {
    k: usize,
    stride: usize,
    pad: usize,
    cin: usize,
    cout: usize,
    packed: Vec<f32>,
    bias: Vec<f32>,
}

impl Folded {
    fn spec(&self) -> jl_gpu::ConvSpec<'_> {
        jl_gpu::ConvSpec {
            k: self.k,
            stride: self.stride,
            pad: self.pad,
            cin: self.cin,
            cout: self.cout,
            weight: &self.packed,
            bias: &self.bias,
        }
    }
}

/// The whole network's folded weights (kept only until the GPU network is built).
#[derive(Debug)]
pub struct FoldedNet {
    stem: Folded,
    blocks: Vec<(Folded, Folded, Option<Folded>)>,
}

impl FoldedNet {
    /// The network for [`jl_gpu::GpuBackbone::new`].
    #[must_use]
    pub fn spec(&self) -> jl_gpu::NetSpec<'_> {
        jl_gpu::NetSpec {
            stem: self.stem.spec(),
            blocks: self
                .blocks
                .iter()
                .map(|(c1, c2, down)| jl_gpu::BlockSpec {
                    c1: c1.spec(),
                    c2: c2.spec(),
                    down: down.as_ref().map(Folded::spec),
                })
                .collect(),
        }
    }
}

#[derive(Debug)]
struct Conv {
    kernel: Kernel,
    bias: Vec<f32>,
    cin: usize,
    cout: usize,
}

/// A weight tensor in double precision.
#[derive(Debug, Clone)]
struct Weight {
    dims: Vec<usize>,
    data: Vec<f64>,
}

/// The weights of a safetensors file, by name.
type Weights = HashMap<String, Weight>;

/// Reads every tensor of a safetensors file (`F32` or `F64`) into double precision.
///
/// # Errors
/// The file is unreadable or malformed, or holds another dtype.
fn read_weights(path: &Path) -> Result<Weights, CheckerError> {
    let bytes = std::fs::read(path).map_err(|e| CheckerError::Io(path.to_owned(), e))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| CheckerError::Weights(path.to_owned(), e.to_string()))?;
    let mut out = HashMap::new();
    for (name, view) in st.tensors() {
        let dtype = view.dtype();
        let data: Vec<f64> = if dtype == safetensors::Dtype::F32 {
            view.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect()
        } else if dtype == safetensors::Dtype::F64 {
            view.data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect()
        } else {
            return Err(CheckerError::Weights(
                path.to_owned(),
                format!("{name}: dtype {dtype:?} (F32 or F64 only)"),
            ));
        };
        out.insert(
            name,
            Weight {
                dims: view.shape().to_vec(),
                data,
            },
        );
    }
    Ok(out)
}

fn tensor_f64(t: &Weights, key: &str) -> Result<(Vec<f64>, Vec<usize>), CheckerError> {
    let x = t.get(key).ok_or_else(|| CheckerError::Missing(key.to_owned()))?;
    if x.dims.iter().product::<usize>() != x.data.len() {
        return Err(CheckerError::Shape(format!(
            "{key}: {:?} for {} values",
            x.dims,
            x.data.len()
        )));
    }
    Ok((x.data.clone(), x.dims.clone()))
}

/// The nearest `f32` (folded f64 weights rounded to the precision the network runs in).
fn to_f32(x: f64) -> f32 {
    num_traits::ToPrimitive::to_f32(&x).unwrap_or(f32::NAN)
}

impl Conv {
    fn load(t: &Weights, conv: &str, bn: &str, stride: usize, pad: usize) -> Result<(Self, Folded), CheckerError> {
        Self::load_with(t, conv, bn, stride, pad, true)
    }

    fn load_with(
        t: &Weights,
        conv: &str,
        bn: &str,
        stride: usize,
        pad: usize,
        allow_winograd: bool,
    ) -> Result<(Self, Folded), CheckerError> {
        let (w, dims) = tensor_f64(t, &format!("{conv}.weight"))?;
        let &[cout, cin, kh, kw] = dims.as_slice() else {
            return Err(CheckerError::Shape(format!("{conv}.weight: {dims:?}, not 4-d")));
        };
        if kh != kw {
            return Err(CheckerError::Shape(format!(
                "{conv}.weight: {kh}x{kw}, not a square kernel"
            )));
        }
        let k = kh;
        let (gamma, _) = tensor_f64(t, &format!("{bn}.weight"))?;
        let (beta, _) = tensor_f64(t, &format!("{bn}.bias"))?;
        let (mean, _) = tensor_f64(t, &format!("{bn}.running_mean"))?;
        let (var, _) = tensor_f64(t, &format!("{bn}.running_var"))?;
        if [gamma.len(), beta.len(), mean.len(), var.len()]
            .iter()
            .any(|&n| n != cout)
        {
            return Err(CheckerError::Shape(format!(
                "{bn}: not one value per output channel ({cout})"
            )));
        }
        let scale: Vec<f64> = gamma.iter().zip(&var).map(|(g, v)| g / (v + BN_EPS).sqrt()).collect();
        let bias: Vec<f32> = (0..cout).map(|o| to_f32(mean[o].mul_add(-scale[o], beta[o]))).collect();
        // folded weight (o, i, ky, kx)
        let wf = |o: usize, i: usize, ky: usize, kx: usize| w[((o * cin + i) * k + ky) * k + kx] * scale[o];
        // the packed form (rows ordered (ky, kx, ci)): the direct convolution's, and the GPU's
        let mut packed = vec![0.0_f32; k * k * cin * cout];
        for o in 0..cout {
            for i in 0..cin {
                for ky in 0..k {
                    for kx in 0..k {
                        packed[((ky * k + kx) * cin + i) * cout + o] = to_f32(wf(o, i, ky, kx));
                    }
                }
            }
        }
        // Winograd where its 16 / 9 larger transformed weights stay small (<= 4 MB: layers 1-3); the 512-channel layer
        // runs on a 7x10 grid where a product of so few rows is bound by reading the weights
        let kernel = if allow_winograd && k == 3 && stride == 1 && pad == 1 && cin * cout <= 256 * 256 {
            // U = G g G^T, G = [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]]
            const G: [[f64; 3]; 4] = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]];
            let mut u = vec![0.0_f32; 16 * cin * cout];
            for o in 0..cout {
                for i in 0..cin {
                    for (r, gr) in G.iter().enumerate() {
                        for (s, gs) in G.iter().enumerate() {
                            let mut acc = 0.0_f64;
                            for (ky, a) in gr.iter().enumerate() {
                                for (kx, b) in gs.iter().enumerate() {
                                    acc += a * wf(o, i, ky, kx) * b;
                                }
                            }
                            u[((r * 4 + s) * cin + i) * cout + o] = to_f32(acc);
                        }
                    }
                }
            }
            Kernel::Winograd { u }
        } else {
            Kernel::Packed {
                wt: packed.clone(),
                k,
                stride,
                pad,
            }
        };
        let folded = Folded {
            k,
            stride,
            pad,
            cin,
            cout,
            packed,
            bias: bias.clone(),
        };
        Ok((
            Self {
                kernel,
                bias,
                cin,
                cout,
            },
            folded,
        ))
    }

    const fn out_shape(&self, x: Shape) -> Shape {
        match self.kernel {
            Kernel::Packed { k, stride, pad, .. } => Shape {
                h: (x.h + 2 * pad).saturating_sub(k) / stride + 1,
                w: (x.w + 2 * pad).saturating_sub(k) / stride + 1,
                c: self.cout,
            },
            Kernel::Winograd { .. } => Shape {
                h: x.h,
                w: x.w,
                c: self.cout,
            },
        }
    }

    /// `out = relu?(conv(x) + bias (+ residual))`; `out` must hold `out_shape(x).len()` values.
    fn forward(
        &self,
        x: &[f32],
        xs: Shape,
        out: &mut [f32],
        residual: Option<&[f32]>,
        relu: bool,
        scratch: (&mut Vec<f32>, &mut Vec<f32>),
        threads: usize,
    ) -> Shape {
        debug_assert_eq!(xs.c, self.cin);
        let os = self.out_shape(xs);
        match &self.kernel {
            Kernel::Packed { wt, k, stride, pad } => {
                let (cols, _) = scratch;
                let kk = k * k * self.cin;
                let rows = os.h * os.w;
                let src: &[f32] = if *k == 1 && *stride == 1 && *pad == 0 {
                    x
                } else {
                    let cols = take(cols, rows * kk);
                    im2col(x, xs, cols, os, *k, *stride, *pad);
                    cols
                };
                let out = &mut out[..rows * self.cout];
                out.par_chunks_mut(self.cout)
                    .for_each(|px| px.copy_from_slice(&self.bias));
                faer::linalg::matmul::matmul(
                    MatMut::from_row_major_slice_mut(out, rows, self.cout),
                    Accum::Add,
                    MatRef::from_row_major_slice(&src[..rows * kk], rows, kk),
                    MatRef::from_row_major_slice(wt, kk, self.cout),
                    1.0,
                    par(threads),
                );
                match residual {
                    Some(res) => out
                        .par_chunks_mut(4096)
                        .zip(res[..rows * self.cout].par_chunks(4096))
                        .for_each(|(o, r)| {
                            for (o, r) in o.iter_mut().zip(r) {
                                let val = *o + r;
                                *o = if relu { val.max(0.0) } else { val };
                            }
                        }),
                    None if relu => out
                        .par_chunks_mut(4096)
                        .for_each(|c| c.iter_mut().for_each(|v| *v = v.max(0.0))),
                    None => {}
                }
            }
            Kernel::Winograd { u } => {
                let (vbuf, mbuf) = scratch;
                winograd(self, u, x, xs, out, residual, relu, vbuf, mbuf, threads);
            }
        }
        os
    }
}

/// `cols[(oy * ow + ox) * kk + (ky * k + kx) * c + ci]` = the input under kernel tap `(ky, kx)` (zero outside).
fn im2col(x: &[f32], xs: Shape, cols: &mut [f32], os: Shape, k: usize, s: usize, pad: usize) {
    let c = xs.c;
    let kk = k * k * c;
    cols.par_chunks_mut(os.w * kk).enumerate().for_each(|(oy, row)| {
        for (ox, px) in row.chunks_mut(kk).enumerate() {
            for ky in 0..k {
                let dst = &mut px[ky * k * c..(ky + 1) * k * c];
                let Some(iy) = (oy * s + ky).checked_sub(pad).filter(|&v| v < xs.h) else {
                    dst.fill(0.0);
                    continue;
                };
                let ix0 = (ox * s).wrapping_sub(pad);
                if ox * s >= pad && ix0 + k <= xs.w {
                    // the whole kernel row is inside: one copy of k * c values
                    let base = (iy * xs.w + ix0) * c;
                    dst.copy_from_slice(&x[base..base + k * c]);
                } else {
                    for kx in 0..k {
                        let d = &mut dst[kx * c..(kx + 1) * c];
                        match (ox * s + kx).checked_sub(pad).filter(|&v| v < xs.w) {
                            Some(ix) => d.copy_from_slice(&x[(iy * xs.w + ix) * c..(iy * xs.w + ix + 1) * c]),
                            None => d.fill(0.0),
                        }
                    }
                }
            }
        }
    });
}

/// `o = a - b` over channel vectors.
fn sub_into(o: &mut [f32], a: &[f32], b: &[f32]) {
    for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
        *o = a - b;
    }
}

/// `o = a + b` over channel vectors.
fn add_into(o: &mut [f32], a: &[f32], b: &[f32]) {
    for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
        *o = a + b;
    }
}

/// `o = a + b + c` (`minus`: `a - b - c`) over channel vectors.
fn comb3(o: &mut [f32], a: &[f32], b: &[f32], c: &[f32], minus: bool) {
    let it = o.iter_mut().zip(a).zip(b).zip(c);
    if minus {
        it.for_each(|(((o, a), b), c)| *o = a - b - c);
    } else {
        it.for_each(|(((o, a), b), c)| *o = a + b + c);
    }
}

/// Winograd stage 1: `V[xi][t] = (B^T d B)[xi]` for the 4x4 input tile `d` of every tile `t` (rows `2ty - 1..`,
/// columns `2tx - 1..`), `B^T = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]`.
fn input_transform(x: &[f32], xs: Shape, v: &mut [f32], cin: usize) {
    let (th, tw) = (xs.h.div_ceil(2), xs.w.div_ceil(2));
    let tiles = th * tw;
    // split V into its 16 planes, then hand each tile row its slice of every plane
    let mut rows: Vec<Vec<&mut [f32]>> = (0..th).map(|_| Vec::with_capacity(16)).collect();
    for plane in v.chunks_mut(tiles * cin) {
        for (r, chunk) in rows.iter_mut().zip(plane.chunks_mut(tw * cin)) {
            r.push(chunk);
        }
    }
    let zeros = vec![0.0_f32; cin];
    rows.into_par_iter().enumerate().for_each(|(ty, mut row)| {
        let mut tmp = vec![0.0_f32; 16 * cin];
        let at = |r: usize, s: usize, tx: usize| -> &[f32] {
            let iy = (2 * ty + r).checked_sub(1).filter(|&v| v < xs.h);
            let ix = (2 * tx + s).checked_sub(1).filter(|&v| v < xs.w);
            match (iy, ix) {
                (Some(iy), Some(ix)) => &x[(iy * xs.w + ix) * cin..(iy * xs.w + ix + 1) * cin],
                _ => &zeros,
            }
        };
        for tx in 0..tw {
            // tmp = B^T d (combine rows)
            for s in 0..4 {
                let (d0, d1, d2, d3) = (at(0, s, tx), at(1, s, tx), at(2, s, tx), at(3, s, tx));
                let slot = |r: usize| (r * 4 + s) * cin..(r * 4 + s + 1) * cin;
                sub_into(&mut tmp[slot(0)], d0, d2);
                add_into(&mut tmp[slot(1)], d1, d2);
                sub_into(&mut tmp[slot(2)], d2, d1);
                sub_into(&mut tmp[slot(3)], d1, d3);
            }
            // V = tmp B (combine columns)
            let dst = tx * cin..(tx + 1) * cin;
            for r in 0..4 {
                let e = |s: usize| &tmp[(r * 4 + s) * cin..(r * 4 + s + 1) * cin];
                sub_into(&mut row[r * 4][dst.clone()], e(0), e(2));
                add_into(&mut row[r * 4 + 1][dst.clone()], e(1), e(2));
                sub_into(&mut row[r * 4 + 2][dst.clone()], e(2), e(1));
                sub_into(&mut row[r * 4 + 3][dst.clone()], e(1), e(3));
            }
        }
    });
}

/// Winograd stage 3: `Y = A^T M A` + bias (+ residual), `ReLU`; `A^T = [[1, 1, 1, 0], [0, 1, -1, -1]]`. One tile
/// row (two output rows) per task.
fn output_transform(m: &[f32], xs: Shape, out: &mut [f32], bias: &[f32], residual: Option<&[f32]>, relu: bool) {
    let cout = bias.len();
    let (th, tw) = (xs.h.div_ceil(2), xs.w.div_ceil(2));
    let tiles = th * tw;
    let (oh, ow) = (xs.h, xs.w);
    let out = &mut out[..oh * ow * cout];
    out.par_chunks_mut(2 * ow * cout).enumerate().for_each(|(ty, orows)| {
        let mut q = vec![0.0_f32; 8 * cout];
        let mut y = vec![0.0_f32; cout];
        for tx in 0..tw {
            let t = ty * tw + tx;
            let mm = |r: usize, s: usize| &m[((r * 4 + s) * tiles + t) * cout..((r * 4 + s) * tiles + t + 1) * cout];
            // q[a][s]: rows combined (a = 0: m0 + m1 + m2, a = 1: m1 - m2 - m3)
            for s in 0..4 {
                comb3(&mut q[s * cout..(s + 1) * cout], mm(0, s), mm(1, s), mm(2, s), false);
                comb3(
                    &mut q[(4 + s) * cout..(5 + s) * cout],
                    mm(1, s),
                    mm(2, s),
                    mm(3, s),
                    true,
                );
            }
            for a in 0..2 {
                let oy = 2 * ty + a;
                if oy >= oh {
                    continue;
                }
                for b in 0..2 {
                    let ox = 2 * tx + b;
                    if ox >= ow {
                        continue;
                    }
                    let qa = |s: usize| &q[(a * 4 + s) * cout..(a * 4 + s + 1) * cout];
                    if b == 0 {
                        comb3(&mut y, qa(0), qa(1), qa(2), false);
                    } else {
                        comb3(&mut y, qa(1), qa(2), qa(3), true);
                    }
                    let dst = &mut orows[(a * ow + ox) * cout..(a * ow + ox + 1) * cout];
                    let px = (oy * ow + ox) * cout;
                    match residual {
                        Some(res) => {
                            for (((o, y), bi), r) in dst.iter_mut().zip(&y).zip(bias).zip(&res[px..px + cout]) {
                                let val = y + bi + r;
                                *o = if relu { val.max(0.0) } else { val };
                            }
                        }
                        None => {
                            for ((o, y), bi) in dst.iter_mut().zip(&y).zip(bias) {
                                let val = y + bi;
                                *o = if relu { val.max(0.0) } else { val };
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Winograd `F(2x2, 3x3)`, stride 1, padding 1. Every stage works on whole channel vectors (contiguous in the
/// channel-last layout), so the inner loops are plain element-wise loops.
#[expect(
    clippy::too_many_arguments,
    reason = "one fused kernel: input, output, residual, two scratch buffers"
)]
fn winograd(
    conv: &Conv,
    u: &[f32],
    x: &[f32],
    xs: Shape,
    out: &mut [f32],
    residual: Option<&[f32]>,
    relu: bool,
    vbuf: &mut Vec<f32>,
    mbuf: &mut Vec<f32>,
    threads: usize,
) {
    let (cin, cout) = (conv.cin, conv.cout);
    let (th, tw) = (xs.h.div_ceil(2), xs.w.div_ceil(2));
    let tiles = th * tw;
    // 1. V = B^T d B per tile
    let v = take(vbuf, 16 * tiles * cin);
    input_transform(x, xs, v, cin);
    // 2. M[xi] = V[xi] U[xi]: 16 independent products
    let m = take(mbuf, 16 * tiles * cout);
    let inner = (threads / 16).max(1);
    m.par_chunks_mut(tiles * cout)
        .zip(v.par_chunks(tiles * cin))
        .enumerate()
        .for_each(|(xi, (mx, vx))| {
            faer::linalg::matmul::matmul(
                MatMut::from_row_major_slice_mut(mx, tiles, cout),
                Accum::Replace,
                MatRef::from_row_major_slice(vx, tiles, cin),
                MatRef::from_row_major_slice(&u[xi * cin * cout..(xi + 1) * cin * cout], cin, cout),
                1.0,
                par(inner),
            );
        });
    // 3. Y = A^T M A (+ bias, residual, relu)
    output_transform(m, xs, out, &conv.bias, residual, relu);
}

/// 3x3 / 2 max pool with 1 padding (padding never wins: the input is post-`ReLU`, >= 0).
fn max_pool(x: &[f32], xs: Shape, out: &mut [f32]) -> Shape {
    let os = Shape {
        h: (xs.h + 2 - 3) / 2 + 1,
        w: (xs.w + 2 - 3) / 2 + 1,
        c: xs.c,
    };
    let c = xs.c;
    out[..os.len()]
        .par_chunks_mut(os.w * c)
        .enumerate()
        .for_each(|(oy, row)| {
            for (ox, px) in row.chunks_mut(c).enumerate() {
                px.fill(f32::NEG_INFINITY);
                for ky in 0..3 {
                    let Some(iy) = (oy * 2 + ky).checked_sub(1).filter(|&v| v < xs.h) else {
                        continue;
                    };
                    for kx in 0..3 {
                        let Some(ix) = (ox * 2 + kx).checked_sub(1).filter(|&v| v < xs.w) else {
                            continue;
                        };
                        let src = &x[(iy * xs.w + ix) * c..(iy * xs.w + ix + 1) * c];
                        for (m, v) in px.iter_mut().zip(src) {
                            *m = m.max(*v);
                        }
                    }
                }
            }
        });
    os
}

#[derive(Debug)]
struct Block {
    c1: Conv,
    c2: Conv,
    down: Option<Conv>,
}

/// The backbone.
#[derive(Debug)]
pub struct ResNet18 {
    stem: Conv,
    blocks: Vec<Block>,
}

impl ResNet18 {
    /// Loads the torchvision-named weights (`conv1`, `bn1`, `layer{1..4}.{0,1}.…`) from a safetensors file.
    ///
    /// # Errors
    /// The file is unreadable or a tensor is missing.
    pub fn load(path: &Path) -> Result<Self, CheckerError> {
        Self::load_folded(path).map(|(net, _)| net)
    }

    /// [`Self::load`], also returning the folded weights in the packed form (for the GPU network).
    ///
    /// # Errors
    /// The file is unreadable or a tensor is missing.
    pub fn load_folded(path: &Path) -> Result<(Self, FoldedNet), CheckerError> {
        let t = read_weights(path)?;
        let (stem, f_stem) = Conv::load(&t, "conv1", "bn1", 2, 3)?;
        let mut blocks = Vec::with_capacity(8);
        let mut f_blocks = Vec::with_capacity(8);
        for (layer, first_stride) in [(1_u8, 1_usize), (2, 2), (3, 2), (4, 2)] {
            for idx in 0..2_u8 {
                let p = format!("layer{layer}.{idx}");
                let stride = if idx == 0 { first_stride } else { 1 };
                let (down, f_down) = if idx == 0 && layer > 1 {
                    let (d, f) = Conv::load(
                        &t,
                        &format!("{p}.downsample.0"),
                        &format!("{p}.downsample.1"),
                        stride,
                        0,
                    )?;
                    (Some(d), Some(f))
                } else {
                    (None, None)
                };
                let (c1, f1) = Conv::load(&t, &format!("{p}.conv1"), &format!("{p}.bn1"), stride, 1)?;
                let (c2, f2) = Conv::load(&t, &format!("{p}.conv2"), &format!("{p}.bn2"), 1, 1)?;
                blocks.push(Block { c1, c2, down });
                f_blocks.push((f1, f2, f_down));
            }
        }
        Ok((
            Self { stem, blocks },
            FoldedNet {
                stem: f_stem,
                blocks: f_blocks,
            },
        ))
    }

    /// The normalised input buffer for an `h x w` image (channel-last RGB), to be filled by the caller.
    pub fn input_buffer(ws: &mut Workspace, h: usize, w: usize) -> &mut [f32] {
        take(&mut ws.x, h * w * 3)
    }

    /// The 512 pooled features of the image in [`Self::input_buffer`] (`h x w`, channel-last RGB, normalised).
    ///
    /// # Errors
    /// The image is smaller than the network's receptive steps.
    pub fn forward(&self, ws: &mut Workspace, h: usize, w: usize, threads: usize) -> Result<Vec<f32>, CheckerError> {
        if h < 32 || w < 32 {
            return Err(CheckerError::Frame(format!("input {w}x{h} too small")));
        }
        let Workspace {
            x,
            a,
            b,
            t,
            s,
            cols,
            v,
            m,
        } = ws;
        let xs = Shape { h, w, c: 3 };
        let ss = self.stem.out_shape(xs);
        let ss = self
            .stem
            .forward(&x[..xs.len()], xs, take(a, ss.len()), None, true, (cols, v), threads);
        let ps = Shape {
            h: (ss.h + 2 - 3) / 2 + 1,
            w: (ss.w + 2 - 3) / 2 + 1,
            c: ss.c,
        };
        let mut cs = max_pool(&a[..ss.len()], ss, take(b, ps.len()));
        // the current activation lives in `b`; each block writes its output to `a` and the two swap
        for blk in &self.blocks {
            let s1 = blk.c1.out_shape(cs);
            let s1 = if matches!(blk.c1.kernel, Kernel::Winograd { .. }) {
                blk.c1
                    .forward(&b[..cs.len()], cs, take(t, s1.len()), None, true, (v, m), threads)
            } else {
                blk.c1
                    .forward(&b[..cs.len()], cs, take(t, s1.len()), None, true, (cols, v), threads)
            };
            if let Some(d) = &blk.down {
                let ds = d.out_shape(cs);
                d.forward(&b[..cs.len()], cs, take(s, ds.len()), None, false, (cols, v), threads);
            }
            let res: &[f32] = if blk.down.is_some() {
                &s[..s1.len()]
            } else {
                &b[..cs.len()]
            };
            let s2 = blk.c2.out_shape(s1);
            let out = take(a, s2.len());
            blk.c2
                .forward(&t[..s1.len()], s1, out, Some(res), true, (v, m), threads);
            std::mem::swap(a, b);
            cs = s2;
        }
        // global average pool
        let n = cs.h * cs.w;
        let mut feat = vec![0.0_f32; cs.c];
        for px in b[..cs.len()].chunks(cs.c) {
            for (f, v) in feat.iter_mut().zip(px) {
                *f += v;
            }
        }
        // the mean as torch's average pool computes it: the f32 sum divided by the f32 count
        let n = num_traits::ToPrimitive::to_f32(&n).unwrap_or(f32::NAN);
        for f in &mut feat {
            *f /= n;
        }
        Ok(feat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in [-1, 1).
    fn values(n: usize, mut state: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let top = u16::try_from(state >> 48).unwrap_or(0);
                f32::from(top) / 32768.0 - 1.0
            })
            .collect()
    }

    fn tensors(cin: usize, cout: usize) -> Weights {
        let t = |v: Vec<f32>, dims: &[usize]| Weight {
            dims: dims.to_vec(),
            data: v.into_iter().map(f64::from).collect(),
        };
        let mut m = HashMap::new();
        m.insert("c.weight".to_owned(), t(values(cout * cin * 9, 1), &[cout, cin, 3, 3]));
        m.insert(
            "b.weight".to_owned(),
            t(values(cout, 2).iter().map(|v| v + 1.5).collect(), &[cout]),
        );
        m.insert("b.bias".to_owned(), t(values(cout, 3), &[cout]));
        m.insert("b.running_mean".to_owned(), t(values(cout, 4), &[cout]));
        m.insert(
            "b.running_var".to_owned(),
            t(values(cout, 5).iter().map(|v| v + 1.5).collect(), &[cout]),
        );
        m
    }

    /// The Winograd path equals the direct (im2col) convolution, odd sizes (partial edge tiles), residual and `ReLU`
    /// included.
    #[test]
    fn winograd_matches_direct() -> Result<(), CheckerError> {
        let (cin, cout) = (8, 16);
        let t = tensors(cin, cout);
        let (wino, _) = Conv::load_with(&t, "c", "b", 1, 1, true)?;
        let (direct, _) = Conv::load_with(&t, "c", "b", 1, 1, false)?;
        if !matches!(wino.kernel, Kernel::Winograd { .. }) || !matches!(direct.kernel, Kernel::Packed { .. }) {
            return Err(CheckerError::Frame("kernel forms".to_owned()));
        }
        for (h, w) in [(7, 9), (8, 8), (1, 5), (5, 1)] {
            let xs = Shape { h, w, c: cin };
            let x = values(xs.len(), 6);
            let res = values(h * w * cout, 7);
            for (residual, relu) in [
                (None, false),
                (None, true),
                (Some(&res[..]), true),
                (Some(&res[..]), false),
            ] {
                let mut a = vec![0.0_f32; h * w * cout];
                let mut b = vec![0.0_f32; h * w * cout];
                let (mut s1, mut s2, mut s3, mut s4) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                wino.forward(&x, xs, &mut a, residual, relu, (&mut s1, &mut s2), 1);
                direct.forward(&x, xs, &mut b, residual, relu, (&mut s3, &mut s4), 1);
                let worst = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0_f32, f32::max);
                if worst >= 1e-4 {
                    let r = residual.is_some();
                    return Err(CheckerError::Frame(format!(
                        "{h}x{w} residual={r} relu={relu}: max |d| {worst}"
                    )));
                }
            }
        }
        Ok(())
    }
}
