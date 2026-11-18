//! The geometry of this build against the Python build's answers on the same synthetic point clouds.

use std::path::Path;

use jl_core::Radians;
use jl_skills::geometry::{AvoidDisc, find_spheres, fit_plane, free_spots};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct PlaneExpect {
    normal: [f64; 3],
    d: f64,
    inliers: usize,
}

#[derive(Debug, Deserialize)]
struct SphereExpect {
    center: [f64; 3],
    radius: f64,
    points: usize,
}

#[derive(Debug, Deserialize)]
struct Case {
    kind: String,
    points: Vec<[f64; 3]>,
    rmin: Option<f64>,
    rmax: Option<f64>,
    center: Option<[f64; 2]>,
    half: Option<[f64; 2]>,
    footprint: Option<f64>,
    avoid: Option<Vec<AvoidDisc>>,
    expect_plane: Option<PlaneExpect>,
    expect_spheres: Option<Vec<SphereExpect>>,
    expect_spots: Option<Vec<[f64; 2]>>,
}

const TOL: f64 = 1e-6;

fn close(a: f64, b: f64, tol: f64, what: &str) -> Result<(), String> {
    if (a - b).abs() <= tol {
        Ok(())
    } else {
        Err(format!("{what}: {a} vs {b}"))
    }
}

#[test]
fn geometry_matches_the_python_build() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geometry-cases.json");
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let cases: Vec<Case> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let z0 = 0.02;
    for (i, c) in cases.iter().enumerate() {
        let near: Vec<[f64; 3]> = c.points.iter().filter(|p| (p[2] - z0).abs() < 0.004).copied().collect();
        let plane = fit_plane(&near, Radians::from_degrees(20.0));
        match (&plane, &c.expect_plane) {
            (Some(p), Some(w)) => {
                for (a, b) in p.normal.iter().zip(&w.normal) {
                    close(*a, *b, TOL, &format!("case {i} normal"))?;
                }
                close(p.d, w.d, TOL, &format!("case {i} offset"))?;
                if p.inliers != w.inliers {
                    return Err(format!("case {i}: inliers {} vs {}", p.inliers, w.inliers));
                }
            }
            (None, None) => {}
            (got, want) => return Err(format!("case {i}: plane {got:?} vs {want:?}")),
        }
        if c.kind == "spheres" {
            let (Some(rmin), Some(rmax), Some(want)) = (c.rmin, c.rmax, c.expect_spheres.as_ref()) else {
                return Err(format!("case {i}: incomplete"));
            };
            let got = find_spheres(&c.points, plane.as_ref(), rmin, rmax, &[]);
            if got.len() != want.len() {
                return Err(format!("case {i}: {} spheres vs {}", got.len(), want.len()));
            }
            for (g, w) in got.iter().zip(want) {
                for (a, b) in g.center.iter().zip(&w.center) {
                    close(*a, *b, TOL, &format!("case {i} centre"))?;
                }
                close(g.radius, w.radius, TOL, &format!("case {i} radius"))?;
                if g.points != w.points {
                    return Err(format!("case {i}: points {} vs {}", g.points, w.points));
                }
            }
        }
        if c.kind == "spots" {
            let (Some(center), Some(half), Some(foot), Some(want)) =
                (c.center, c.half, c.footprint, c.expect_spots.as_ref())
            else {
                return Err(format!("case {i}: incomplete"));
            };
            let got = free_spots(
                &c.points,
                plane.as_ref(),
                center,
                half,
                foot,
                c.avoid.as_deref().unwrap_or(&[]),
                3,
            );
            if got.len() != want.len() {
                return Err(format!("case {i}: spots {got:?} vs {want:?}"));
            }
            for (g, w) in got.iter().zip(want) {
                close(g[0], w[0], 1.1e-4, &format!("case {i} spot x"))?;
                close(g[1], w[1], 1.1e-4, &format!("case {i} spot y"))?;
            }
        }
    }
    Ok(())
}
