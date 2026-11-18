//! The decide hook end to end on a scripted routine (both families): every failure text of the fixtures gets a
//! decision, every recovery runs through the bridge without an error, and the time per decision is measured.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use jl_core::{
    Arm, Attempt, BoxItem, DecisionPoint, Description, Library, Note, Points, RoutineError, RoutineReply, RoutineRequest,
    RoutineResult, Step, Verdict,
};
use jl_skills::library::Generic;
use serde::Deserialize;

mod common;

/// The scripted answers of a routine of a given family.
#[derive(Debug)]
struct Scripted {
    desc: Description,
}

fn table_with_ball() -> Vec<[f64; 3]> {
    let mut pts = Vec::new();
    for i in 0_u32..60 {
        for j in 0_u32..60 {
            let x = f64::from(i).mul_add(0.004, 0.28);
            let y = f64::from(j).mul_add(0.004, -0.02);
            pts.push([x, y, 0.02]);
        }
    }
    for i in 0_u32..30 {
        for j in 0_u32..12 {
            let th = f64::from(i) * std::f64::consts::TAU / 30.0;
            let ph = f64::from(j) * 0.1;
            let r = 0.0125;
            pts.push([(r * ph.sin()).mul_add(th.cos(), 0.4), (r * ph.sin()).mul_add(th.sin(), 0.1), r.mul_add(ph.cos(), 0.0325)]);
        }
    }
    pts
}

const fn item(x: f64, y: f64) -> BoxItem {
    BoxItem { center: [x, y, 0.08], major: 0.06, minor: 0.04, height: 0.06, yaw: 0.0, cells: 120, partial: false }
}

impl Scripted {
    fn answer(&self, req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        Ok(match req {
            RoutineRequest::Describe => RoutineReply::Description(self.desc.clone()),
            RoutineRequest::Notes { .. } => RoutineReply::Notes {
                notes: vec![
                    Note { event: "plan_task".to_owned(), fields: serde_json::Map::new() },
                    Note {
                        event: "plan".to_owned(),
                        fields: serde_json::from_str(r#"{"label": "pre-grasp", "side": "left"}"#)
                            .map_err(|e| RoutineError(e.to_string()))?,
                    },
                ],
            },
            RoutineRequest::ArmPose { .. } => RoutineReply::Pose { position: [0.4, 0.1, 0.2], yaw: 1.0 },
            RoutineRequest::Points { .. } => RoutineReply::Points { points: Points(table_with_ball()) },
            RoutineRequest::Look { .. } | RoutineRequest::WristLook { .. } | RoutineRequest::LookBehind { .. } => {
                RoutineReply::Items { items: vec![item(0.40, 0.10), item(0.33, 0.11)], target: Some(0) }
            }
            RoutineRequest::VerifyPlace => RoutineReply::Verified { ok: false, item: None },
            RoutineRequest::PlaceLeftover => RoutineReply::Leftover { item: Some(item(0.2, 0.2)) },
            RoutineRequest::PlaceOccupant => RoutineReply::Occupant { item: Some(item(0.2, 0.2)), step: Some(1) },
            RoutineRequest::PushAside { .. } | RoutineRequest::MoveAside { .. } | RoutineRequest::Relocate { .. } => {
                RoutineReply::Step { ok: true, reason: String::new() }
            }
            RoutineRequest::SetRegionHalf { .. }
            | RoutineRequest::SetObject { .. }
            | RoutineRequest::SetGripDepth { .. }
            | RoutineRequest::SetFilters { .. }
            | RoutineRequest::MarkSearchRegion => RoutineReply::Done,
        })
    }
}

#[derive(Debug, Deserialize)]
struct AttemptRow {
    reason: String,
    done: bool,
}

#[derive(Debug, Deserialize)]
struct Order {
    attempts: Vec<AttemptRow>,
}

const SPHERE_DESC: &str = r#"{"family": "sphere", "object": {"kind": "sphere", "radius": 0.0125, "mass": 0.02},
  "regions": {"pick": {"center": [0.4, 0.1], "half": [0.08, 0.08], "surface_z": 0.02},
              "place": {"center": [0.22, -0.14], "half": [0.03, 0.03], "surface_z": 0.027}},
  "step": null, "cameras": ["top", "wrist_l", "wrist_r"], "work_order": null}"#;
const BOX_DESC: &str = r#"{"family": "box", "object": {"kind": "box", "size": [0.06, 0.04, 0.06], "mass": 0.1, "faces": [0, 1, 2]},
  "regions": {"pick": {"center": [0.4, 0.1], "half": [0.08, 0.06], "surface_z": 0.02},
              "place": {"center": [0.30, 0.10], "half": [0.10, 0.08], "surface_z": 0.02},
              "aside": {"center": [0.3, 0.3], "half": [0.05, 0.05], "surface_z": 0.02}},
  "step": {"index": 0, "count": 2, "positions": 0, "clear_region": "aside", "check_region": null,
           "aside_region": "aside", "grip_depth": 0.03},
  "cameras": ["top", "wrist_l", "wrist_r"], "work_order": "move the part"}"#;

fn p95(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let k = v.len().saturating_sub(1).saturating_mul(95) / 100;
    v.get(k).copied().unwrap_or(0.0)
}

#[test]
fn decide_end_to_end_on_a_scripted_routine() -> Result<(), String> {
    let mut report = String::new();
    for (fixture, desc) in [("replay-orders.jsonl", SPHERE_DESC), ("box-texts.jsonl", BOX_DESC)] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(fixture);
        let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let desc: Description = serde_json::from_str(desc).map_err(|e| format!("description: {e}"))?;
        let (mut t_decide, mut t_recover, mut errors, mut n_run) = (Vec::new(), Vec::new(), 0_u32, 0_u32);
        for line in text.lines() {
            let order: Order = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let mut lib = Generic::new(None, None);
            let script = Scripted { desc: desc.clone() };
            let mut routine = common::BridgeOnly::new(Box::new(move |req| script.answer(req)));
            for (n, a) in (1_u32..).zip(&order.attempts) {
                if a.done {
                    continue;
                }
                let point = DecisionPoint {
                    attempt: Attempt { n, reason: a.reason.clone(), ..Attempt::default() },
                    verdict: Verdict { arm: Some(Arm::Left), ..Verdict::default() },
                    ..DecisionPoint::default()
                };
                let t0 = Instant::now();
                let d = <Generic as Library<common::BridgeOnly>>::decide(&mut lib, &point, &mut routine)
                    .map_err(|e| e.0)?
                    .ok_or("no decision")?;
                t_decide.push(t0.elapsed().as_secs_f64() * 1e3);
                let (step, _, _, _) = d.into_parts();
                if let Step::Retry { run: Some(rec), .. } = step {
                    let t1 = Instant::now();
                    let rep = rec.run(&mut routine);
                    t_recover.push(t1.elapsed().as_secs_f64() * 1e3);
                    n_run = n_run.saturating_add(1);
                    if rep.get("error").is_some() {
                        errors = errors.saturating_add(1);
                        let _ = writeln!(report, "{fixture}: {rep}");
                    }
                }
            }
        }
        let (pd, pr) = (p95(t_decide.clone()), p95(t_recover.clone()));
        let _ = writeln!(
            report,
            "{fixture}: decisions {} p95 {pd:.3} ms; recoveries {n_run} p95 {pr:.3} ms; recovery errors {errors}",
            t_decide.len()
        );
        if pd > 5.0 || errors > 0 {
            return Err(report);
        }
    }
    std::fs::write(std::env::temp_dir().join("jl-decide-timing.txt"), &report).map_err(|e| e.to_string())?;
    Ok(())
}
