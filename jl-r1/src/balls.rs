//! Balls of unknown radius in the pole camera's points: known-radius proposals from the routine's own sphere search,
//! a free-radius least-squares fit round each, merged by centre.

use jl_core::{Plane, Points, RoutineResult};

use crate::transfer::{SphereSearch, TransferRoutine};
use nalgebra::{DMatrix, DVector};

/// One merged ball.
#[derive(Debug, Clone, PartialEq)]
pub struct Ball {
    /// World centre (of the best-supported proposal).
    pub center: [f64; 3],
    /// Median fitted radius of its proposals (m).
    pub r: f64,
    /// Inliers of the best-supported proposal.
    pub n: u64,
    /// Proposals merged into it.
    pub votes: u32,
    /// Fitted radii of its proposals.
    pub rs: Vec<f64>,
    /// The searched radii that proposed it.
    pub rks: Vec<f64>,
}

/// The searched radii: 7 mm to 17 mm by 1 mm, generated as the routine's numeric range does it (the first two
/// values, then `start + i * (second - start)`).
#[must_use]
#[expect(
    clippy::suboptimal_flops,
    reason = "the same unfused arithmetic as the range the routine generates"
)]
pub fn radii() -> Vec<f64> {
    let start = 0.007_f64;
    let second = start + 0.001;
    let delta = second - start;
    let mut v = vec![start, second];
    v.extend((2..11_u8).map(|i| start + f64::from(i) * delta));
    v
}

#[expect(
    clippy::suboptimal_flops,
    reason = "the routine's own arithmetic: the square root of the plain sum of squares"
)]
fn norm3(v: [f64; 3]) -> f64 {
    let [x, y, z] = v;
    (x * x + y * y + z * z).sqrt()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let [ax, ay, az] = a;
    let [bx, by, bz] = b;
    [ax - bx, ay - by, az - bz]
}

/// `sqrt(dx^2 + dy^2)` as the routine computes a 2-d distance.
#[must_use]
#[expect(
    clippy::imprecise_flops,
    reason = "the routine's own arithmetic: the square root of the plain sum of squares"
)]
pub fn dist2(d: [f64; 2]) -> f64 {
    let [dx, dy] = d;
    (dx * dx + dy * dy).sqrt()
}

/// Least-squares sphere (centre + radius) from points near an initial guess: `(centre, radius, rms)`, or `None` with
/// fewer than 20 points or a radius leaving (2 mm, 50 mm].
#[must_use]
pub fn fit_sphere_free(pts: &[[f64; 3]], c0: [f64; 3], r0: f64) -> Option<([f64; 3], f64, f64)> {
    if pts.len() < 20 {
        return None;
    }
    let mut center = c0;
    let mut radius = r0;
    let rows = pts.len();
    for _ in 0..20 {
        let mut jac = Vec::with_capacity(rows.saturating_mul(4));
        let mut rhs = Vec::with_capacity(rows);
        for p in pts {
            let v = sub3(*p, center);
            let dist = norm3(v).max(1e-9);
            let [vx, vy, vz] = v;
            jac.extend([-vx / dist, -vy / dist, -vz / dist, -1.0]);
            rhs.push(-(dist - radius));
        }
        let jm = DMatrix::from_row_slice(rows, 4, &jac);
        let step = jm.svd(true, true).solve(&DVector::from_vec(rhs), 1e-15).ok()?;
        let at = |k: usize| step.get(k).copied().unwrap_or(f64::NAN);
        let [cx, cy, cz] = center;
        center = [cx + at(0), cy + at(1), cz + at(2)];
        radius += at(3);
        if !radius.is_finite() || radius <= 0.002 || radius > 0.05 {
            return None;
        }
        if step.norm() < 1e-7 {
            break;
        }
    }
    let (c, r) = (center, radius);
    let sq: f64 = pts.iter().map(|p| norm3(sub3(*p, c)) - r).map(|e| e * e).sum();
    let n = f64::from(u32::try_from(pts.len()).ok()?);
    Some((c, r, (sq / n).sqrt()))
}

/// The mean of two values as the routine's numeric library computes a median's middle pair.
#[expect(
    clippy::manual_midpoint,
    reason = "(a + b) / 2 exactly as the routine's median computes it"
)]
fn mean2(a: f64, b: f64) -> f64 {
    (a + b) / 2.0
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => s.get(n / 2).copied().unwrap_or(f64::NAN),
        _ => {
            let hi = s.get(n / 2).copied().unwrap_or(f64::NAN);
            let lo = s.get(n.saturating_sub(1) / 2).copied().unwrap_or(f64::NAN);
            mean2(lo, hi)
        }
    }
}

/// A proposal: a fitted sphere and the radius whose search proposed it.
#[derive(Debug)]
struct Prop {
    center: [f64; 3],
    r: f64,
    n: u64,
    rk: f64,
}

/// Balls of unknown radius resting on (or above) `plane` inside the square `center_xy +- half` (pole-camera points,
/// world frame), best first. `exclude`: squares (centre, half) to ignore (the place fixture).
///
/// # Errors
/// The routine's subsampling failed (a failing sphere search for one radius is skipped, as at fit time).
pub fn find_balls<R: TransferRoutine>(
    routine: &R,
    pts: &Points,
    plane: Option<&Plane>,
    center_xy: [f64; 2],
    half: f64,
    exclude: &[([f64; 2], f64)],
) -> RoutineResult<Vec<Ball>> {
    const MAX_PTS: usize = 20_000;
    let [cx, cy] = center_xy;
    let mut sp = pts.filter(|&[x, y, _]| (x - cx).abs() < half && (y - cy).abs() < half);
    if let Some(pl) = plane
        && !sp.is_empty()
    {
        sp = sp.filter(|p| {
            let h = pl.height(p);
            h > 0.003 && h < 0.05
        });
    }
    for &([ex, ey], eh) in exclude {
        sp = sp.filter(|&[x, y, _]| !((x - ex).abs() < eh && (y - ey).abs() < eh));
    }
    if sp.len() < 30 {
        return Ok(Vec::new());
    }
    if sp.len() > MAX_PTS {
        let idx = routine.sample_indices(sp.len(), MAX_PTS, 0)?;
        sp = Points(idx.iter().filter_map(|&i| sp.0.get(i).copied()).collect());
    }
    let mut props: Vec<Prop> = Vec::new();
    for r in radii() {
        let search = SphereSearch {
            min_inliers: 20,
            max_spheres: 4,
            iters: 200,
            stream: 0,
        };
        let Ok(dets) = routine.detect_spheres(&sp, r, plane, search) else {
            continue;
        };
        for d in dets {
            let near: Vec<[f64; 3]> =
                sp.0.iter()
                    .filter(|p| norm3(sub3(**p, d.center)) < r + 0.004)
                    .copied()
                    .collect();
            let Some((cf, rf, rms)) = fit_sphere_free(&near, d.center, r) else {
                continue;
            };
            if (rf - r).abs() > 0.0015 || rms > 0.0015 || !(0.005 < rf && rf < 0.02) {
                continue;
            }
            if let Some(pl) = plane {
                let hz = pl.height(&cf);
                if hz < rf - 0.004 || hz > rf + 0.03 {
                    continue;
                }
            }
            props.push(Prop {
                center: cf,
                r: rf,
                n: d.inliers,
                rk: r,
            });
        }
    }
    props.sort_by_key(|p| std::cmp::Reverse(p.n));
    let mut out: Vec<Ball> = Vec::new();
    for p in props {
        let [px, py, _] = p.center;
        if let Some(o) = out.iter_mut().find(|o| {
            let [ox, oy, _] = o.center;
            dist2([ox - px, oy - py]) < 0.008
        }) {
            o.votes = o.votes.saturating_add(1);
            o.rs.push(p.r);
            o.rks.push(p.rk);
        } else {
            out.push(Ball {
                center: p.center,
                r: p.r,
                n: p.n,
                votes: 1,
                rs: vec![p.r],
                rks: vec![p.rk],
            });
        }
    }
    for o in &mut out {
        o.r = median(&o.rs);
    }
    out.sort_by_key(|o| (std::cmp::Reverse(o.votes), std::cmp::Reverse(o.n)));
    Ok(out)
}
