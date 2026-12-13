//! Bilinear resampling of 8-bit RGB frames, bit-exact with the imaging library the checker was fit with.
//!
//! The imaging library is Pillow (`Image.resize(size, BILINEAR)`): a separable two-pass convolution whose support grows with the downscale factor,
//! fixed-point coefficients with 22 fractional bits, rounding and clipping to 8 bits after each pass.

use jl_core::Frame;
use num_traits::ToPrimitive;
use rayon::prelude::*;

/// Fractional bits of the fixed-point coefficients (32 - 8 - 2).
const PRECISION_BITS: u32 = 22;
const ONE: f64 = 4_194_304.0; // 1 << 22
const HALF: i32 = 1 << (PRECISION_BITS - 1);

/// An RGB image, row-major, 3 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rgb {
    /// Columns.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// `height * width * 3` bytes.
    pub data: Vec<u8>,
}

impl Rgb {
    /// The RGB part of a frame (drops alpha).
    #[must_use]
    pub fn from_frame(f: &Frame<'_>) -> Self {
        let mut data = Vec::with_capacity(f.width().saturating_mul(f.height()).saturating_mul(3));
        let ch = f.channels().count();
        for px in f.pixels().chunks_exact(ch) {
            data.extend(px.iter().take(3));
        }
        Self {
            width: f.width(),
            height: f.height(),
            data,
        }
    }
}

/// The bilinear filter.
fn bilinear(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { 1.0 - x } else { 0.0 }
}

/// Per output index: the first input index, the number of taps and their fixed-point weights.
struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    k: Vec<i32>,
}

fn to_f64(n: usize) -> f64 {
    u32::try_from(n).map_or(f64::INFINITY, f64::from)
}

/// `(int)x` in C: truncation toward zero.
fn trunc_i64(x: f64) -> i64 {
    x.trunc().to_i64().unwrap_or(if x < 0.0 { i64::MIN } else { i64::MAX })
}

fn precompute(in_size: usize, out_size: usize) -> Option<Coeffs> {
    let scale = to_f64(in_size) / to_f64(out_size);
    let filterscale = scale.max(1.0);
    let support = filterscale; // the bilinear filter's support is 1
    let ksize = usize::try_from(support.ceil().to_u64()?)
        .ok()?
        .checked_mul(2)?
        .checked_add(1)?;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = Vec::with_capacity(out_size.checked_mul(ksize)?);
    let in_max = i64::try_from(in_size).ok()?;
    let ss = 1.0 / filterscale;
    for xx in 0..out_size {
        let center = (to_f64(xx) + 0.5) * scale;
        let xmin = trunc_i64(center - support + 0.5).max(0);
        let xmax = trunc_i64(center + support + 0.5).min(in_max);
        let n = usize::try_from(xmax.checked_sub(xmin)?.max(0)).ok()?.min(ksize);
        let xmin_u = usize::try_from(xmin).ok()?;
        let mut w = vec![0.0_f64; ksize];
        let mut ww = 0.0_f64;
        for (x, slot) in w.iter_mut().enumerate().take(n) {
            let tap = i64::try_from(x).ok()?.checked_add(xmin)?.to_f64()?;
            let v = bilinear((tap - center + 0.5) * ss);
            *slot = v;
            ww += v;
        }
        for v in w.iter_mut().take(n) {
            if ww != 0.0 {
                *v /= ww;
            }
        }
        for v in &w {
            let fixed = if *v < 0.0 { -0.5 + v * ONE } else { 0.5 + v * ONE };
            k.push(fixed.trunc().to_i32()?);
        }
        bounds.push((xmin_u, n));
    }
    Some(Coeffs { ksize, bounds, k })
}

fn clip8(v: i32) -> u8 {
    if v >= (1_i32 << (PRECISION_BITS + 8)) {
        255
    } else if v <= 0 {
        0
    } else {
        u8::try_from(v >> PRECISION_BITS).unwrap_or(u8::MAX)
    }
}

/// One fixed-point tap sum over pixels `ch` bytes apart (the first 3 bytes of each), `k` aligned with the pixels.
fn taps(px: &[u8], ch: usize, k: &[i32]) -> [u8; 3] {
    let mut s = [HALF; 3];
    for (p, &w) in px.chunks_exact(ch).zip(k) {
        for (acc, &c) in s.iter_mut().zip(p) {
            // cannot overflow: the weights sum to ~2^22 and every sample is <= 255 (< 2^30 in total)
            *acc = acc.wrapping_add(i32::from(c).wrapping_mul(w));
        }
    }
    s.map(clip8)
}

/// Resizes to `out_w x out_h` exactly as the imaging library's bilinear resize (box = the whole image, no reducing
/// gap). `None` for an empty input or output.
#[must_use]
pub fn resize(img: &Rgb, out_w: usize, out_h: usize) -> Option<Rgb> {
    resize_pixels(&img.data, img.width, img.height, 3, out_w, out_h)
}

/// A frame's RGB resized to `out_w x out_h` (as [`resize`]; alpha dropped, the frame read in place).
#[must_use]
pub fn resize_frame(f: &Frame<'_>, out_w: usize, out_h: usize) -> Option<Rgb> {
    resize_pixels(f.pixels(), f.width(), f.height(), f.channels().count(), out_w, out_h)
}

/// The horizontal pass over rows `first..last` (rows run in parallel).
fn horizontal(px: &[u8], width: usize, ch: usize, rows: std::ops::Range<usize>, c: &Coeffs) -> Option<Vec<u8>> {
    let out_w = c.bounds.len();
    let stride = width.checked_mul(ch)?;
    let n_rows = rows.len();
    let mut data = vec![0_u8; n_rows.checked_mul(out_w)?.checked_mul(3)?];
    let src = px.get(rows.start.checked_mul(stride)?..rows.end.checked_mul(stride)?)?;
    let ok = data
        .par_chunks_mut(out_w.checked_mul(3)?.max(1))
        .zip(src.par_chunks(stride.max(1)))
        .all(|(out, row)| {
            out.as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(&c.bounds)
                .enumerate()
                .all(|(xx, (o, &(xmin, n)))| {
                    let (Some(lo), Some(hi)) = (
                        xmin.checked_mul(ch),
                        xmin.checked_add(n).and_then(|e| e.checked_mul(ch)),
                    ) else {
                        return false;
                    };
                    match (row.get(lo..hi), xx.checked_mul(c.ksize).and_then(|k0| c.k.get(k0..))) {
                        (Some(p), Some(k)) => {
                            o.copy_from_slice(&taps(p, ch, k));
                            true
                        }
                        _ => false,
                    }
                })
        });
    ok.then_some(data)
}

/// The vertical pass: each output row accumulates its input rows (whole rows at a time; rows run in parallel).
fn vertical(src: &[u8], width: usize, c: &Coeffs) -> Option<Vec<u8>> {
    let out_h = c.bounds.len();
    let stride = width.checked_mul(3)?;
    let mut data = vec![0_u8; out_h.checked_mul(stride)?];
    let ok = data.par_chunks_mut(stride.max(1)).enumerate().all(|(yy, out)| {
        let Some(&(ymin, n)) = c.bounds.get(yy) else {
            return false;
        };
        let Some(k) = yy.checked_mul(c.ksize).and_then(|k0| c.k.get(k0..)) else {
            return false;
        };
        let mut acc = vec![HALF; stride];
        for (j, &w) in k.iter().enumerate().take(n) {
            let Some(row) = ymin
                .checked_add(j)
                .and_then(|y| y.checked_mul(stride))
                .and_then(|o| src.get(o..o.checked_add(stride)?))
            else {
                return false;
            };
            for (a, &p) in acc.iter_mut().zip(row) {
                // cannot overflow: see `taps`
                *a = a.wrapping_add(i32::from(p).wrapping_mul(w));
            }
        }
        for (o, a) in out.iter_mut().zip(acc) {
            *o = clip8(a);
        }
        true
    });
    ok.then_some(data)
}

fn resize_pixels(px: &[u8], width: usize, height: usize, ch: usize, out_w: usize, out_h: usize) -> Option<Rgb> {
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 || ch < 3 {
        return None;
    }
    let rgb_rows = |rows: std::ops::Range<usize>| -> Option<Vec<u8>> {
        let stride = width.checked_mul(ch)?;
        let src = px.get(rows.start.checked_mul(stride)?..rows.end.checked_mul(stride)?)?;
        Some(src.chunks_exact(ch).flat_map(|p| p.iter().take(3).copied()).collect())
    };
    if width == out_w && height == out_h {
        return Some(Rgb {
            width,
            height,
            data: rgb_rows(0..height)?,
        });
    }
    let need_h = out_w != width;
    let need_v = out_h != height;
    let ch_coeffs = precompute(width, out_w)?;
    let mut cv = precompute(height, out_h)?;
    let first = cv.bounds.first()?.0;
    let last = cv.bounds.last().map(|&(a, n)| a.saturating_add(n))?;
    let (src, src_w) = if need_h {
        for b in &mut cv.bounds {
            b.0 = b.0.checked_sub(first)?;
        }
        (horizontal(px, width, ch, first..last, &ch_coeffs)?, out_w)
    } else {
        (rgb_rows(0..height)?, width)
    };
    if !need_v {
        let h = src.len().checked_div(src_w.checked_mul(3)?)?;
        return Some(Rgb {
            width: src_w,
            height: h,
            data: src,
        });
    }
    Some(Rgb {
        width: src_w,
        height: out_h,
        data: vertical(&src, src_w, &cv)?,
    })
}

/// The output size for "short side = `side`" (aspect kept, each side rounded half to even, at least 1).
#[must_use]
pub fn short_side_size(width: usize, height: usize, side: usize) -> Option<(usize, usize)> {
    let s = to_f64(side) / to_f64(width.min(height));
    let w = (to_f64(width) * s).round_ties_even().to_usize()?.max(1);
    let h = (to_f64(height) * s).round_ties_even().to_usize()?.max(1);
    Some((w, h))
}
