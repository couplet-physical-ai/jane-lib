//! The 18-layer residual network (`ImageNet` backbone, classifier removed) in candle, batch norms folded into the
//! convolutions at load time. Input `[1, 3, H, W]` float, output the 512 pooled features.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{D, DType, Device, Tensor};

use super::CheckerError;

const BN_EPS: f64 = 1e-5;

#[derive(Debug)]
struct ConvBn {
    w: Tensor,
    b: Tensor,
    stride: usize,
    padding: usize,
}

impl ConvBn {
    fn load(t: &HashMap<String, Tensor>, conv: &str, bn: &str, stride: usize, padding: usize) -> Result<Self, CheckerError> {
        let get = |k: String| t.get(&k).cloned().ok_or(CheckerError::Missing(k));
        let w = get(format!("{conv}.weight"))?.to_dtype(DType::F32)?;
        let gamma = get(format!("{bn}.weight"))?.to_dtype(DType::F32)?;
        let beta = get(format!("{bn}.bias"))?.to_dtype(DType::F32)?;
        let mean = get(format!("{bn}.running_mean"))?.to_dtype(DType::F32)?;
        let var = get(format!("{bn}.running_var"))?.to_dtype(DType::F32)?;
        let scale = gamma.broadcast_div(&var.affine(1.0, BN_EPS)?.sqrt()?)?;
        let c = scale.dim(0)?;
        let w = w.broadcast_mul(&scale.reshape((c, 1, 1, 1))?)?;
        let b = beta.sub(&mean.mul(&scale)?)?.reshape((1, c, 1, 1))?;
        Ok(Self { w, b, stride, padding })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.conv2d(&self.w, self.padding, self.stride, 1, 1)?.broadcast_add(&self.b)
    }
}

#[derive(Debug)]
struct Block {
    c1: ConvBn,
    c2: ConvBn,
    down: Option<ConvBn>,
}

impl Block {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.c1.forward(x)?.relu()?;
        let y = self.c2.forward(&y)?;
        let s = match &self.down {
            Some(d) => d.forward(x)?,
            None => x.clone(),
        };
        y.add(&s)?.relu()
    }
}

/// The backbone.
#[derive(Debug)]
pub struct ResNet18 {
    stem: ConvBn,
    blocks: Vec<Block>,
}

impl ResNet18 {
    /// Loads the torchvision-named weights (`conv1`, `bn1`, `layer{1..4}.{0,1}.…`) from a safetensors file.
    ///
    /// # Errors
    /// The file is unreadable or a tensor is missing.
    pub fn load(path: &Path) -> Result<Self, CheckerError> {
        let t = candle_core::safetensors::load(path, &Device::Cpu)?;
        let stem = ConvBn::load(&t, "conv1", "bn1", 2, 3)?;
        let mut blocks = Vec::with_capacity(8);
        for (layer, first_stride) in [(1_u8, 1_usize), (2, 2), (3, 2), (4, 2)] {
            for idx in 0..2_u8 {
                let p = format!("layer{layer}.{idx}");
                let stride = if idx == 0 { first_stride } else { 1 };
                let down = if idx == 0 && layer > 1 {
                    Some(ConvBn::load(&t, &format!("{p}.downsample.0"), &format!("{p}.downsample.1"), stride, 0)?)
                } else {
                    None
                };
                blocks.push(Block {
                    c1: ConvBn::load(&t, &format!("{p}.conv1"), &format!("{p}.bn1"), stride, 1)?,
                    c2: ConvBn::load(&t, &format!("{p}.conv2"), &format!("{p}.bn2"), 1, 1)?,
                    down,
                });
            }
        }
        Ok(Self { stem, blocks })
    }

    /// `[1, 3, H, W]` -> `[1, 512]` pooled features.
    ///
    /// # Errors
    /// A tensor operation failed (shape).
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x = self.stem.forward(x)?.relu()?;
        // 3x3 / 2 max pool with 1 padding; after the ReLU every value is >= 0, so zero padding equals -inf padding
        let x = x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?.max_pool2d_with_stride(3, 2)?;
        let mut x = x;
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        x.mean(D::Minus1)?.mean(D::Minus1)
    }
}
