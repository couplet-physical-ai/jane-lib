//! The 18-layer residual network (`ImageNet` backbone, classifier removed), batch norms folded into the
//! convolutions at load time.
//!
//! Activations are channel-last (`H x W x C`); every convolution is an im2col copy and one matrix product (candle's
//! CPU matmul) against weights packed once at load as `[kh * kw * c_in, c_out]`. Input: the `[3, H, W]`
//! normalised image; output: the 512 pooled features.
#![allow(
    clippy::arithmetic_side_effects,
    reason = "index arithmetic of a fixed network over buffers whose sizes are checked once per layer; the products \
              are bounded by those buffer lengths"
)]

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;

use super::CheckerError;

const BN_EPS: f64 = 1e-5;

/// A channel-last activation.
#[derive(Debug, Clone)]
struct Act {
    h: usize,
    w: usize,
    c: usize,
    data: Vec<f32>,
}

#[derive(Debug)]
struct Conv {
    /// `[k * k * c_in, c_out]`.
    wt: Tensor,
    bias: Vec<f32>,
    k: usize,
    stride: usize,
    pad: usize,
    cin: usize,
}

fn missing(k: &str) -> CheckerError {
    CheckerError::Missing(k.to_owned())
}

impl Conv {
    fn load(
        t: &HashMap<String, Tensor>,
        conv: &str,
        bn: &str,
        stride: usize,
        pad: usize,
    ) -> Result<Self, CheckerError> {
        let get = |k: String| t.get(&k).cloned().ok_or_else(|| missing(&k));
        let w = get(format!("{conv}.weight"))?.to_dtype(DType::F32)?;
        let gamma = get(format!("{bn}.weight"))?.to_dtype(DType::F32)?;
        let beta = get(format!("{bn}.bias"))?.to_dtype(DType::F32)?;
        let mean = get(format!("{bn}.running_mean"))?.to_dtype(DType::F32)?;
        let var = get(format!("{bn}.running_var"))?.to_dtype(DType::F32)?;
        let scale = gamma.broadcast_div(&var.affine(1.0, BN_EPS)?.sqrt()?)?;
        let (cout, cin, kh, kw) = w.dims4()?;
        if kh != kw {
            return Err(missing(&format!("{conv}.weight (square kernel)")));
        }
        let w = w.broadcast_mul(&scale.reshape((cout, 1, 1, 1))?)?;
        // [cout, cin, kh, kw] -> [kh, kw, cin, cout] -> [kh * kw * cin, cout]
        let wt = w.permute((2, 3, 1, 0))?.contiguous()?.reshape((kh * kw * cin, cout))?;
        let bias = beta.sub(&mean.mul(&scale)?)?.to_vec1::<f32>()?;
        Ok(Self {
            wt,
            bias,
            k: kh,
            stride,
            pad,
            cin,
        })
    }

    const fn out_size(&self, n: usize) -> usize {
        (n + 2 * self.pad).saturating_sub(self.k) / self.stride + 1
    }

    /// The convolution (+ bias), optionally followed by a `ReLU`.
    fn forward(&self, x: &Act, relu: bool) -> Result<Act, CheckerError> {
        if x.c != self.cin {
            return Err(CheckerError::Frame(format!("channels {} != {}", x.c, self.cin)));
        }
        let (oh, ow) = (self.out_size(x.h), self.out_size(x.w));
        let kk = self.k * self.k * self.cin;
        let rows = oh * ow;
        let cols = if self.k == 1 && self.stride == 1 && self.pad == 0 {
            x.data.clone()
        } else {
            self.im2col(x, oh, ow)
        };
        let lhs = Tensor::from_vec(cols, (rows, kk), &Device::Cpu)?;
        let mut out = lhs.matmul(&self.wt)?.flatten_all()?.to_vec1::<f32>()?;
        let cout = self.bias.len();
        out.par_chunks_mut(cout).for_each(|px| {
            for (v, b) in px.iter_mut().zip(&self.bias) {
                *v += b;
                if relu && *v < 0.0 {
                    *v = 0.0;
                }
            }
        });
        Ok(Act {
            h: oh,
            w: ow,
            c: cout,
            data: out,
        })
    }

    /// `[oh * ow, k * k * c_in]`: each output pixel's receptive field (zero outside the image).
    fn im2col(&self, x: &Act, oh: usize, ow: usize) -> Vec<f32> {
        let (k, s, pad, c) = (self.k, self.stride, self.pad, x.c);
        let kk = k * k * c;
        let mut cols = vec![0.0_f32; oh * ow * kk];
        cols.par_chunks_mut(ow * kk).enumerate().for_each(|(oy, row)| {
            for (ox, px) in row.chunks_mut(kk).enumerate() {
                for ky in 0..k {
                    let iy = (oy * s + ky).checked_sub(pad).filter(|&v| v < x.h);
                    for kx in 0..k {
                        let ix = (ox * s + kx).checked_sub(pad).filter(|&v| v < x.w);
                        let (Some(iy), Some(ix)) = (iy, ix) else { continue };
                        let src = (iy * x.w + ix) * c;
                        let dst = (ky * k + kx) * c;
                        if let (Some(d), Some(sv)) = (px.get_mut(dst..dst + c), x.data.get(src..src + c)) {
                            d.copy_from_slice(sv);
                        }
                    }
                }
            }
        });
        cols
    }
}

#[derive(Debug)]
struct Block {
    c1: Conv,
    c2: Conv,
    down: Option<Conv>,
}

impl Block {
    fn forward(&self, x: &Act) -> Result<Act, CheckerError> {
        let y = self.c1.forward(x, true)?;
        let mut y = self.c2.forward(&y, false)?;
        let short = match &self.down {
            Some(d) => d.forward(x, false)?,
            None => x.clone(),
        };
        if short.data.len() != y.data.len() {
            return Err(CheckerError::Frame("residual shape".to_owned()));
        }
        y.data
            .par_chunks_mut(4096)
            .zip(short.data.par_chunks(4096))
            .for_each(|(a, b)| {
                for (v, s) in a.iter_mut().zip(b) {
                    *v = (*v + s).max(0.0);
                }
            });
        Ok(y)
    }
}

/// 3x3 / 2 max pool with 1 padding (padding never wins: the input is post-ReLU, >= 0).
fn max_pool(x: &Act) -> Act {
    let (oh, ow, c) = ((x.h + 2 - 3) / 2 + 1, (x.w + 2 - 3) / 2 + 1, x.c);
    let mut out = vec![0.0_f32; oh * ow * c];
    out.par_chunks_mut(ow * c).enumerate().for_each(|(oy, row)| {
        for (ox, px) in row.chunks_mut(c).enumerate() {
            px.fill(f32::NEG_INFINITY);
            for ky in 0..3 {
                let Some(iy) = (oy * 2 + ky).checked_sub(1).filter(|&v| v < x.h) else {
                    continue;
                };
                for kx in 0..3 {
                    let Some(ix) = (ox * 2 + kx).checked_sub(1).filter(|&v| v < x.w) else {
                        continue;
                    };
                    let src = (iy * x.w + ix) * c;
                    if let Some(sv) = x.data.get(src..src + c) {
                        for (m, v) in px.iter_mut().zip(sv) {
                            *m = m.max(*v);
                        }
                    }
                }
            }
        }
    });
    Act {
        h: oh,
        w: ow,
        c,
        data: out,
    }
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
        let t = candle_core::safetensors::load(path, &Device::Cpu)?;
        let stem = Conv::load(&t, "conv1", "bn1", 2, 3)?;
        let mut blocks = Vec::with_capacity(8);
        for (layer, first_stride) in [(1_u8, 1_usize), (2, 2), (3, 2), (4, 2)] {
            for idx in 0..2_u8 {
                let p = format!("layer{layer}.{idx}");
                let stride = if idx == 0 { first_stride } else { 1 };
                let down = if idx == 0 && layer > 1 {
                    Some(Conv::load(
                        &t,
                        &format!("{p}.downsample.0"),
                        &format!("{p}.downsample.1"),
                        stride,
                        0,
                    )?)
                } else {
                    None
                };
                blocks.push(Block {
                    c1: Conv::load(&t, &format!("{p}.conv1"), &format!("{p}.bn1"), stride, 1)?,
                    c2: Conv::load(&t, &format!("{p}.conv2"), &format!("{p}.bn2"), 1, 1)?,
                    down,
                });
            }
        }
        Ok(Self { stem, blocks })
    }

    /// `[3, H, W]` channel-first image -> the 512 pooled features.
    ///
    /// # Errors
    /// A shape or tensor operation failed.
    pub fn forward(&self, chw: &[f32], h: usize, w: usize) -> Result<Vec<f32>, CheckerError> {
        let plane = h * w;
        if chw.len() != 3 * plane {
            return Err(CheckerError::Frame("input size".to_owned()));
        }
        let mut hwc = vec![0.0_f32; 3 * plane];
        for (i, px) in hwc.chunks_mut(3).enumerate() {
            for (c, v) in px.iter_mut().enumerate() {
                *v = chw.get(c * plane + i).copied().unwrap_or(0.0);
            }
        }
        let x = Act { h, w, c: 3, data: hwc };
        let x = self.stem.forward(&x, true)?;
        let mut x = max_pool(&x);
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        let n = x.h * x.w;
        let mut feat = vec![0.0_f32; x.c];
        for px in x.data.chunks(x.c) {
            for (f, v) in feat.iter_mut().zip(px) {
                *f += v;
            }
        }
        let n = f32::from(u16::try_from(n).map_err(|_| CheckerError::Frame("pool size".to_owned()))?);
        for f in &mut feat {
            *f /= n;
        }
        Ok(feat)
    }
}
