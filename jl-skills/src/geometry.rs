//! Geometry on camera points (world frame, metres): plane and sphere fits, the searches, the item-list helpers.
//!
//! A plane fit, a free-radius sphere fit, a sphere search, a free-spot search, a relaxed size match and the items
//! standing in front of an item. Deterministic: the only draws come from a small linear congruential generator with a
//! fixed start, so this build and the Python build give the same answers on the same points.
//!
//! Arithmetic is plain multiply-add, as numpy computes it: a fused `f64::mul_add` changes the last bit against the
//! Python build, and on an x86-64 build without FMA it is a library call that made the recovery code five times slower.
#![expect(
    clippy::suboptimal_flops,
    reason = "plain multiply-add on purpose: see the module documentation"
)]

use std::collections::{BTreeMap, BTreeSet};

use jl_core::{BoxItem, Radians};

/// Inlier distance of the plane fit (m).
pub const PLANE_TOL: f64 = 0.003;
/// Three-point hypotheses of the plane fit.
pub const PLANE_ROUNDS: u32 = 64;
/// Points a hypothesis is counted on (every k-th point of the cloud); the best one's inliers are then taken from every
/// point.
pub const PLANE_SAMPLE_PTS: usize = 2000;
/// Grid cell of the blob split above the support (m).
pub const SPHERE_CELL: f64 = 0.004;
/// Points a sphere fit needs.
pub const SPHERE_MIN_PTS: usize = 20;
/// Largest RMS residual of a kept sphere (m).
pub const SPHERE_RMS: f64 = 0.0015;
/// Occupancy grid cell of the free-spot search (m).
pub const SPOT_CELL: f64 = 0.005;
/// Height above (or below) the support that counts as occupied (m).
pub const SPOT_HEIGHT: f64 = 0.008;
/// A sphere search keeps points this far above the support plane at least (m) ...
pub const SPHERE_ABOVE_MIN: f64 = 0.003;
/// ... and at most (m).
pub const SPHERE_ABOVE_MAX: f64 = 0.05;
/// Relaxed size match: an item's height may differ from the size's by this fraction ...
pub const SIZE_HEIGHT_FRAC: f64 = 0.3;
/// ... or by this much, whichever is larger (m).
pub const SIZE_HEIGHT_MIN: f64 = 0.01;
/// Relaxed size match: an item's top face may exceed the size's by this much (m).
pub const SIZE_FACE_SLACK: f64 = 0.03;
/// Relaxed size match: each top-face extent must be at least this fraction of the size's on the same face (a wall, a
/// rim or a board seen edge-on is a sliver of the size's footprint, not the item).
pub const SIZE_FACE_MIN_FRAC: f64 = 0.5;

/// A count as a float (exact up to 2^32).
#[must_use]
pub fn count_f64(n: usize) -> f64 {
    u32::try_from(n).map_or_else(|_| f64::from(u32::MAX), f64::from)
}

/// 64-bit linear congruential generator (Knuth's MMIX constants).
#[derive(Debug, Clone, Copy)]
pub struct Lcg(u64);

impl Default for Lcg {
    fn default() -> Self {
        Self(0x2545_F491_4F6C_DD1D)
    }
}

impl Lcg {
    /// A draw in `0..n` (0 when `n` is 0).
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let n64 = u64::try_from(n.max(1)).unwrap_or(u64::MAX);
        usize::try_from(self.0.wrapping_shr(33).checked_rem(n64).unwrap_or(0)).unwrap_or(0)
    }
}

/// Solves a small dense system `a x = b` by Gaussian elimination with partial pivoting; None when singular.
#[expect(
    clippy::indexing_slicing,
    reason = "fixed N x N loops: every index is below N by the loop bounds"
)]
#[expect(
    clippy::needless_range_loop,
    reason = "elimination reads one row while it writes another"
)]
#[must_use]
pub fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let piv = (col..N).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-300 || !a[piv][col].is_finite() {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in (col..N).skip(1) {
            let f = a[row][col] / a[col][col];
            for k in col..N {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; N];
    for row in (0..N).rev() {
        let mut acc = b[row];
        for k in (row..N).skip(1) {
            acc -= a[row][k] * x[k];
        }
        x[row] = acc / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// A plane `n . p + d = 0`, normal up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedPlane {
    /// Unit normal.
    pub normal: [f64; 3],
    /// Offset.
    pub d: f64,
    /// Inliers of the fit.
    pub inliers: usize,
}

impl FittedPlane {
    /// Signed height of a point above the plane.
    #[must_use]
    pub fn height(&self, p: &[f64; 3]) -> f64 {
        dot(&self.normal, p) + self.d
    }
}

/// A sphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Centre.
    pub center: [f64; 3],
    /// Radius (m).
    pub radius: f64,
    /// Points of the fit.
    pub points: usize,
    /// RMS residual (m).
    pub rms: f64,
}

const fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: &[f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn plane_from(p1: &[f64; 3], p2: &[f64; 3], p3: &[f64; 3]) -> Option<([f64; 3], f64)> {
    let (u, v) = (sub(p2, p1), sub(p3, p1));
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let len = norm(&cross);
    if len < 1e-12 {
        return None;
    }
    let sign = if cross[2] < 0.0 { -1.0 } else { 1.0 };
    let normal = [sign * cross[0] / len, sign * cross[1] / len, sign * cross[2] / len];
    Some((normal, -dot(&normal, p1)))
}

/// A near-horizontal support plane: RANSAC on three-point hypotheses counted on a fixed stride of the cloud, then least
/// squares (height on x, y) on the best one's inliers among all the points.
#[must_use]
pub fn fit_plane(pts: &[[f64; 3]], max_tilt: Radians) -> Option<FittedPlane> {
    let n_pts = pts.len();
    if n_pts < 30 {
        return None;
    }
    let mut rng = Lcg::default();
    let cos_max = max_tilt.get().cos();
    let mut best: Option<([f64; 3], f64)> = None;
    let mut best_n = 0_usize;
    let stride = n_pts.div_ceil(PLANE_SAMPLE_PTS).max(1);
    for _ in 0..PLANE_ROUNDS {
        let picks = (rng.below(n_pts), rng.below(n_pts), rng.below(n_pts));
        let (Some(p1), Some(p2), Some(p3)) = (pts.get(picks.0), pts.get(picks.1), pts.get(picks.2)) else {
            continue;
        };
        let Some((normal, offset)) = plane_from(p1, p2, p3) else {
            continue;
        };
        if normal[2] < cos_max {
            continue;
        }
        let cnt = pts
            .iter()
            .step_by(stride)
            .filter(|p| (dot(&normal, p) + offset).abs() < PLANE_TOL)
            .count();
        if cnt > best_n {
            best = Some((normal, offset));
            best_n = cnt;
        }
    }
    let (n0, d0) = best?;
    let inl: Vec<&[f64; 3]> = pts.iter().filter(|p| (dot(&n0, p) + d0).abs() < PLANE_TOL).collect();
    // z = a x + b y + c
    let mut ata = [[0.0; 3]; 3];
    let mut atz = [0.0; 3];
    for p in &inl {
        let row = [p[0], p[1], 1.0];
        for (i, ri) in row.iter().enumerate() {
            if let (Some(ai), Some(zi)) = (ata.get_mut(i), atz.get_mut(i)) {
                for (aij, rj) in ai.iter_mut().zip(row.iter()) {
                    *aij += ri * rj;
                }
                *zi += ri * p[2];
            }
        }
    }
    let [a, b, c] = solve(ata, atz)?;
    let s = (a * a + b * b + 1.0).sqrt();
    Some(FittedPlane {
        normal: [-a / s, -b / s, 1.0 / s],
        d: -c / s,
        inliers: inl.len(),
    })
}

fn add_outer4(m: &mut [[f64; 4]; 4], v: &mut [f64; 4], row: [f64; 4], y: f64) {
    for (mi, ri) in m.iter_mut().zip(row.iter()) {
        for (mij, rj) in mi.iter_mut().zip(row.iter()) {
            *mij += ri * rj;
        }
    }
    for (vi, ri) in v.iter_mut().zip(row.iter()) {
        *vi += ri * y;
    }
}

/// Free-radius sphere: the algebraic fit, then Gauss-Newton on centre and radius. None when it leaves `[rmin, rmax]` or
/// does not converge to a finite answer.
#[must_use]
pub fn fit_sphere(pts: &[[f64; 3]], rmin: f64, rmax: f64) -> Option<Sphere> {
    if pts.len() < SPHERE_MIN_PTS {
        return None;
    }
    // algebraic: |p|^2 = 2 c . p + (r^2 - |c|^2)
    let (mut ata, mut atb) = ([[0.0; 4]; 4], [0.0; 4]);
    for p in pts {
        add_outer4(&mut ata, &mut atb, [2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0], dot(p, p));
    }
    let [cx, cy, cz, k] = solve(ata, atb)?;
    let mut center = [cx, cy, cz];
    let r2 = k + dot(&center, &center);
    let mut radius = if r2 > 0.0 { r2.sqrt() } else { f64::midpoint(rmin, rmax) };
    for _ in 0..20 {
        let (mut jtj, mut jtr) = ([[0.0; 4]; 4], [0.0; 4]);
        for p in pts {
            let off = sub(p, &center);
            let dn = norm(&off).max(1e-9);
            add_outer4(
                &mut jtj,
                &mut jtr,
                [-off[0] / dn, -off[1] / dn, -off[2] / dn, -1.0],
                -(dn - radius),
            );
        }
        let step = solve(jtj, jtr)?;
        center = [center[0] + step[0], center[1] + step[1], center[2] + step[2]];
        radius += step[3];
        if !(radius.is_finite() && rmin * 0.5 < radius && radius < rmax * 2.0) {
            return None;
        }
        if norm(&[step[0], step[1], step[2]]).hypot(step[3]) < 1e-7 {
            break;
        }
    }
    if !(rmin..=rmax).contains(&radius) {
        return None;
    }
    let ss: f64 = pts.iter().map(|p| norm(&sub(p, &center)) - radius).map(|e| e * e).sum();
    Some(Sphere {
        center,
        radius,
        points: pts.len(),
        rms: (ss / count_f64(pts.len())).sqrt(),
    })
}

fn cell_of(x: f64, cell: f64) -> i64 {
    let k = (x / cell).floor();
    if k.is_finite() && k.abs() < 1e12 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a floored value checked to be finite and below 1e12"
        )]
        #[expect(clippy::as_conversions, reason = "f64 -> i64 of a checked, floored value")]
        let k = k as i64;
        k
    } else {
        i64::MAX
    }
}

/// 4-connected components of grid cells (deterministic order: by each component's smallest cell).
fn components(cells: &BTreeMap<(i64, i64), Vec<usize>>) -> Vec<Vec<(i64, i64)>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for &start in cells.keys() {
        if !seen.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            comp.push(cur);
            let (x, y) = cur;
            for nb in [
                (x.saturating_add(1), y),
                (x.saturating_sub(1), y),
                (x, y.saturating_add(1)),
                (x, y.saturating_sub(1)),
            ] {
                if cells.contains_key(&nb) && seen.insert(nb) {
                    stack.push(nb);
                }
            }
        }
        out.push(comp);
    }
    out
}

/// A square to leave out: centre (x, y) and half side.
pub type ExcludeSquare = ([f64; 2], f64);

/// Spheres resting on (or a little above) the support, best (most points) first.
///
/// Points 3-50 mm above the support, split into blobs on a grid, a free-radius fit per blob; kept when the fit is tight
/// and the centre sits about one radius above the support. `exclude`: squares whose points are ignored.
#[must_use]
pub fn find_spheres(
    pts: &[[f64; 3]],
    plane: Option<&FittedPlane>,
    rmin: f64,
    rmax: f64,
    exclude: &[ExcludeSquare],
) -> Vec<Sphere> {
    let kept: Vec<[f64; 3]> = pts
        .iter()
        .filter(|p| plane.is_none_or(|pl| pl.height(p) > SPHERE_ABOVE_MIN && pl.height(p) < SPHERE_ABOVE_MAX))
        .filter(|p| {
            exclude
                .iter()
                .all(|(c, h)| !((p[0] - c[0]).abs() < *h && (p[1] - c[1]).abs() < *h))
        })
        .copied()
        .collect();
    if kept.len() < SPHERE_MIN_PTS {
        return Vec::new();
    }
    let mut cells: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (i, p) in kept.iter().enumerate() {
        cells
            .entry((cell_of(p[0], SPHERE_CELL), cell_of(p[1], SPHERE_CELL)))
            .or_default()
            .push(i);
    }
    let mut out = Vec::new();
    for comp in components(&cells) {
        let blob: Vec<[f64; 3]> = comp
            .iter()
            .filter_map(|c| cells.get(c))
            .flatten()
            .filter_map(|&i| kept.get(i).copied())
            .collect();
        if blob.len() < SPHERE_MIN_PTS {
            continue;
        }
        let Some(s) = fit_sphere(&blob, rmin, rmax) else {
            continue;
        };
        if s.rms > SPHERE_RMS {
            continue;
        }
        if let Some(pl) = plane {
            let hz = pl.height(&s.center);
            if hz < s.radius - 0.004 || hz > s.radius + 0.03 {
                continue;
            }
        }
        out.push(s);
    }
    out.sort_by_key(|sp| std::cmp::Reverse(sp.points));
    out
}

/// A spot to leave out: centre (x, y) and radius.
pub type AvoidDisc = ([f64; 2], f64);

fn cells_of(half: f64) -> usize {
    let k = (2.0 * half / SPOT_CELL).ceil();
    if k.is_finite() && (1.0..1e5).contains(&k) {
        #[expect(clippy::cast_possible_truncation, reason = "a ceiled value checked to be in 1..1e5")]
        #[expect(clippy::cast_sign_loss, reason = "a ceiled value checked to be in 1..1e5")]
        #[expect(clippy::as_conversions, reason = "f64 -> usize of a checked, ceiled value")]
        let k = k as usize;
        k
    } else {
        1
    }
}

/// Whole cells spanned by a distance, plus one (a cell farther than this many cells away is farther than `d`).
fn cells_within(d: f64) -> usize {
    let k = (d / SPOT_CELL).ceil();
    if k.is_finite() && (0.0..1e6).contains(&k) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "checked: finite, >= 0, < 1e6"
        )]
        #[expect(clippy::as_conversions, reason = "f64 -> usize of a checked, rounded value")]
        let n = k as usize;
        n.saturating_add(1)
    } else {
        usize::MAX / 4
    }
}

/// Free spots in a rectangular region, nearest its centre first.
///
/// Cells more than [`SPOT_HEIGHT`] above (or below) the support are occupied, cells no point fell in count as occupied,
/// and so does the region's border; a spot needs every occupied cell at least `footprint` away. Ordered by distance to
/// the region centre, thinned to one per footprint, at most `n`.
#[must_use]
pub fn free_spots(
    pts: &[[f64; 3]],
    plane: Option<&FittedPlane>,
    center: [f64; 2],
    half: [f64; 2],
    footprint: f64,
    avoid: &[AvoidDisc],
    n: usize,
) -> Vec<[f64; 2]> {
    let [cx, cy] = center;
    let [hx, hy] = half;
    let (nx, ny) = (cells_of(hx), cells_of(hy));
    let len = nx.saturating_mul(ny);
    let mut occ = vec![false; len];
    let mut seen = vec![false; len];
    for p in pts {
        let ix = cell_of(p[0] - (cx - hx), SPOT_CELL);
        let iy = cell_of(p[1] - (cy - hy), SPOT_CELL);
        let (Ok(ix), Ok(iy)) = (usize::try_from(ix), usize::try_from(iy)) else {
            continue;
        };
        if ix >= nx || iy >= ny {
            continue;
        }
        let k = ix.saturating_mul(ny).saturating_add(iy);
        let h = plane.map_or(0.0, |pl| pl.height(p));
        if let Some(s) = seen.get_mut(k) {
            *s = true;
        }
        if h.abs() > SPOT_HEIGHT
            && let Some(o) = occ.get_mut(k)
        {
            *o = true;
        }
    }
    let at = |i: usize, lo: f64| (count_f64(i) + 0.5) * SPOT_CELL + lo;
    let is_blocked = |i: usize, j: usize| {
        let k = i.saturating_mul(ny).saturating_add(j);
        occ.get(k).copied().unwrap_or(true) || !seen.get(k).copied().unwrap_or(false)
    };
    // a blocked cell farther than `reach` cells in x or y is farther than the footprint: only the window is checked
    // (the same cells and the same distances as checking every blocked cell)
    let reach = cells_within(footprint);
    let mut cand: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            let (x, y) = (at(i, cx - hx), at(j, cy - hy));
            let border = (x - (cx - hx)).min((cx + hx) - x).min(y - (cy - hy)).min((cy + hy) - y);
            if border < footprint {
                continue;
            }
            let (i0, i1) = (
                i.saturating_sub(reach),
                i.saturating_add(reach).saturating_add(1).min(nx),
            );
            let (j0, j1) = (
                j.saturating_sub(reach),
                j.saturating_add(reach).saturating_add(1).min(ny),
            );
            let near_blocked = (i0..i1).any(|bi| {
                (j0..j1).any(|bj| is_blocked(bi, bj) && (at(bi, cx - hx) - x).hypot(at(bj, cy - hy) - y) < footprint)
            });
            if near_blocked {
                continue;
            }
            if avoid.iter().any(|(c, r)| (x - c[0]).hypot(y - c[1]) < *r) {
                continue;
            }
            cand.push(((x - cx).hypot(y - cy), x, y));
        }
    }
    cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)));
    let mut out: Vec<[f64; 2]> = Vec::new();
    for (_, x, y) in cand {
        if out.iter().all(|o| (x - o[0]).hypot(y - o[1]) >= footprint) {
            out.push([round4(x), round4(y)]);
        }
        if out.len() >= n {
            break;
        }
    }
    out
}

/// Rounded to 0.1 mm (half to even, as the Python build).
#[must_use]
pub fn round4(x: f64) -> f64 {
    (x * 1e4).round_ties_even() / 1e4
}

/// Half the largest top-face extent of a known size over its allowed faces (m; 0 without a face).
///
/// How far outside a region the centre of an item of that size can lie while its footprint still reaches into it.
#[must_use]
pub fn footprint_reach(size: [f64; 3], faces: &[u8]) -> f64 {
    let mut reach = 0.0_f64;
    for &hk in faces {
        let hk = usize::from(hk);
        if size.get(hk).is_none() {
            continue;
        }
        for (j, &v) in size.iter().enumerate() {
            if j != hk {
                reach = reach.max(0.5 * v);
            }
        }
    }
    reach
}

/// How far a perceived box item is from a known size standing on any allowed face (m; infinite = not this item).
///
/// A relaxed tolerance: its height within [`SIZE_HEIGHT_FRAC`] (or [`SIZE_HEIGHT_MIN`]), each top-face extent at most
/// [`SIZE_FACE_SLACK`] above and at least [`SIZE_FACE_MIN_FRAC`] of the size's on that face.
#[must_use]
pub fn size_distance(item: &BoxItem, size: [f64; 3], faces: &[u8]) -> f64 {
    let mut best = f64::INFINITY;
    for &hk in faces {
        let hk = usize::from(hk);
        let Some(&hgt) = size.get(hk) else { continue };
        let mut rest: Vec<f64> = size
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != hk)
            .map(|(_, &v)| v)
            .collect();
        rest.sort_by(|a, b| b.total_cmp(a));
        let (Some(&r0), Some(&r1)) = (rest.first(), rest.get(1)) else {
            continue;
        };
        if (item.height - hgt).abs() > (SIZE_HEIGHT_FRAC * hgt).max(SIZE_HEIGHT_MIN) {
            continue;
        }
        if item.major > r0 + SIZE_FACE_SLACK || item.minor > r1 + SIZE_FACE_SLACK {
            continue;
        }
        if item.major < SIZE_FACE_MIN_FRAC * r0 || item.minor < SIZE_FACE_MIN_FRAC * r1 {
            continue;
        }
        let d = f64::midpoint((item.major - r0).abs(), (item.minor - r1).abs()) + (item.height - hgt).abs();
        best = best.min(d);
    }
    best
}

/// A blocking item is at most this far in front of the target (m).
pub const BLOCK_AHEAD: f64 = 0.15;
/// ... and at most this far aside (m).
pub const BLOCK_ASIDE: f64 = 0.07;
/// Taller than this (m), it is not an item (a post, a wall).
pub const BLOCK_MAX_H: f64 = 0.35;

/// The unit direction from `target` towards the robot (`robot`: where the robot stands, world x, y); without one, the
/// bench's own layout (the robot at -x).
#[must_use]
pub fn toward_robot(target: &BoxItem, robot: Option<[f64; 2]>) -> [f64; 2] {
    let Some([rx, ry]) = robot else { return [-1.0, 0.0] };
    let (vx, vy) = (rx - target.center[0], ry - target.center[1]);
    #[expect(
        clippy::imprecise_flops,
        reason = "the plain products both builds compute identically (no libm hypot)"
    )]
    let n = (vx * vx + vy * vy).sqrt();
    if n.is_finite() && n > 1e-9 {
        [vx / n, vy / n]
    } else {
        [-1.0, 0.0]
    }
}

/// Items standing between the robot and `target` (up to [`BLOCK_AHEAD`] in front of it towards the robot, within
/// [`BLOCK_ASIDE`] aside) and taller than `min_height`; nearest the target first.
#[must_use]
pub fn blockers<'a>(
    target: &BoxItem,
    items: &'a [BoxItem],
    min_height: f64,
    robot: Option<[f64; 2]>,
) -> Vec<&'a BoxItem> {
    let [ux, uy] = toward_robot(target, robot);
    let mut out: Vec<(f64, &BoxItem)> = items
        .iter()
        .filter_map(|it| {
            let dx = it.center[0] - target.center[0];
            let dy = it.center[1] - target.center[1];
            let along = dx * ux + dy * uy;
            let across = (dx * uy - dy * ux).abs();
            let blocks = it.height >= min_height
                && 0.0 < along
                && along < BLOCK_AHEAD
                && across < BLOCK_ASIDE
                && it.height <= BLOCK_MAX_H;
            blocks.then_some((along, it))
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.into_iter().map(|(_, it)| it).collect()
}
