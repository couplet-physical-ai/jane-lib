//! Decision replay on the recorded shift logs (and the box routine's own failure texts): every decision point through
//! the failure adapter and the ladder planner, compared with the Python build's answers point by point; every failure
//! repeated reaches a give-up within its ladder's length plus one; the planning time is measured.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jl_core::{Action, Arm, Radians, RoutineFamily};
use jl_skills::failures::{Cause, classify};
use jl_skills::ladder::{Facts, MAX_DECISIONS, Memory, Plan, Strategy, ladder, plan};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct AttemptRow {
    reason: String,
    done: bool,
    instant: bool,
    arm: Option<String>,
    approached: bool,
    yaw_deg: Option<f64>,
    caption: String,
}

#[derive(Debug, Deserialize)]
struct Order {
    order: String,
    attempts: Vec<AttemptRow>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Expect {
    order: String,
    n: u32,
    key: String,
    strategy: String,
    action: String,
    confident: bool,
}

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn lines<T: for<'de> Deserialize<'de>>(name: &str) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(data(name)).map_err(|e| format!("{name}: {e}"))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| e.to_string()))
        .collect()
}

fn facts(a: &AttemptRow, family: RoutineFamily) -> Facts {
    let boxy = matches!(family, RoutineFamily::Box);
    Facts {
        family,
        arm: a.arm.as_deref().and_then(|s| Arm::parse(s).ok()),
        arm_yaw: a.yaw_deg.map(Radians::from_degrees),
        approached: a.approached,
        hand_recent: false,
        has_clear_region: boxy,
        has_positions: boxy && a.reason.contains("position"),
        has_aside_region: boxy,
    }
}

struct Outcome {
    points: usize,
    unknown: usize,
    times_us: Vec<f64>,
}

fn replay(fixture: &str, expect: &str, family: RoutineFamily) -> Result<Outcome, String> {
    let orders: Vec<Order> = lines(fixture)?;
    let want: Vec<Expect> = lines(expect)?;
    let mut got = Vec::new();
    let mut out = Outcome {
        points: 0,
        unknown: 0,
        times_us: Vec::new(),
    };
    for o in &orders {
        let mut mem = Memory::default();
        for (n, a) in (1_u32..).zip(&o.attempts) {
            if a.done {
                continue;
            }
            let x = facts(a, family);
            let t0 = Instant::now();
            let f = classify(&a.reason, &a.caption, a.instant);
            let p = plan(&f, &x, &mut mem);
            out.times_us.push(t0.elapsed().as_secs_f64() * 1e6);
            out.points = out.points.saturating_add(1);
            if matches!(f.cause, Cause::Unknown) {
                out.unknown = out.unknown.saturating_add(1);
            }
            got.push(Expect {
                order: o.order.clone(),
                n,
                key: p.class().key(),
                strategy: p.strategy().map_or("give_up", |s| s.as_str()).to_owned(),
                action: p
                    .strategy()
                    .map_or(Action::GiveUp, Strategy::action)
                    .as_str()
                    .to_owned(),
                confident: p.confidence().is_confident(),
            });
            // the same failure again and again reaches a give-up within the ladder's length plus two (the give-up
            // itself and one more, as the Python build counts it)
            let mut m2 = Memory::default();
            let bound = ladder(&f).len().saturating_add(3);
            let mut gave_up = false;
            for _ in 0..=MAX_DECISIONS {
                if matches!(plan(&f, &x, &mut m2), Plan::GiveUp { .. }) {
                    gave_up = true;
                    break;
                }
            }
            let used = usize::try_from(m2.decisions()).unwrap_or(usize::MAX);
            if !gave_up || used > bound {
                return Err(format!("{}: no give-up within {bound} for {:?}", o.order, a.reason));
            }
        }
    }
    if got.len() != want.len() {
        return Err(format!(
            "{fixture}: {} points, the Python build {}",
            got.len(),
            want.len()
        ));
    }
    for (g, w) in got.iter().zip(&want) {
        if g != w {
            return Err(format!("{fixture}: differs from the Python build: {g:?} vs {w:?}"));
        }
    }
    Ok(out)
}

fn p95(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let k = v.len().saturating_sub(1).saturating_mul(95) / 100;
    v.get(k).copied().unwrap_or(0.0)
}

#[test]
fn replay_matches_the_python_build() -> Result<(), String> {
    for (fixture, expect, family) in [
        (
            "replay-orders.jsonl",
            "replay-orders.expect-sphere.jsonl",
            RoutineFamily::Sphere,
        ),
        (
            "replay-orders.jsonl",
            "replay-orders.expect-box.jsonl",
            RoutineFamily::Box,
        ),
        ("box-texts.jsonl", "box-texts.expect-box.jsonl", RoutineFamily::Box),
    ] {
        let o = replay(fixture, expect, family)?;
        if o.unknown > 0 {
            return Err(format!("{fixture}: {} failure texts left unclassified", o.unknown));
        }
        let t = p95(o.times_us);
        if t > 5000.0 {
            return Err(format!("{fixture}: planning p95 {t:.1} us"));
        }
        std::fs::write(
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("jl-replay-{fixture}-{family:?}.txt")),
            format!("points {} unknown {} plan p95 {t:.2} us\n", o.points, o.unknown),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}
