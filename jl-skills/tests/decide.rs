//! The decide hook end to end on a scripted routine (both families): every failure text of the fixtures gets a
//! decision, every recovery runs through the bridge without an error, and the time per decision is measured.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use jl_core::{
    Arm, Attempt, AttemptFacts, BoxItem, CandidateFilters, CollisionSpec, DecisionPoint, Description, GraspCandidate,
    Items, Joints, Leftover, Library, LookAnswer, Note, Occupant, Plane, PointCloud, Points, Routine, RoutineError,
    RoutineReply, RoutineRequest, RoutineResult, SphereHit, SphereSearch, Station, StationId, Step, StepOutcome,
    ToolPose, Transform, Verdict, Verified, Yaw,
};
use jl_skills::library::Generic;
use serde::Deserialize;

fn no<T>() -> RoutineResult<T> {
    Err(RoutineError("not scripted".to_owned()))
}

/// A routine whose bridge answers from a script; everything else fails.
#[derive(Debug)]
struct Scripted {
    desc: Description,
    ops: Vec<String>,
}

fn op_name(req: &RoutineRequest) -> String {
    serde_json::to_value(req)
        .ok()
        .and_then(|v| v.get("op").and_then(serde_json::Value::as_str).map(str::to_owned))
        .unwrap_or_default()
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
            pts.push([
                (r * ph.sin()).mul_add(th.cos(), 0.4),
                (r * ph.sin()).mul_add(th.sin(), 0.1),
                r.mul_add(ph.cos(), 0.0325),
            ]);
        }
    }
    pts
}

const fn item(x: f64, y: f64) -> BoxItem {
    BoxItem {
        center: [x, y, 0.08],
        major: 0.06,
        minor: 0.04,
        height: 0.06,
        yaw: 0.0,
        cells: 120,
        partial: false,
    }
}

impl Scripted {
    fn answer(&self, req: &RoutineRequest) -> RoutineReply {
        match req {
            RoutineRequest::Describe => RoutineReply::Description(self.desc.clone()),
            RoutineRequest::LastAttempt => RoutineReply::Attempt(AttemptFacts {
                arm: Some(Arm::Left),
                approached: true,
            }),
            RoutineRequest::ArmPose(_) => RoutineReply::Pose(ToolPose {
                position: [0.4, 0.1, 0.2],
                yaw: 1.0,
            }),
            RoutineRequest::Points(_) => RoutineReply::Points(PointCloud {
                points: Points(table_with_ball()),
            }),
            RoutineRequest::Look(_) | RoutineRequest::WristLook(_) | RoutineRequest::LookBehind(_) => {
                RoutineReply::Items(Items {
                    items: vec![item(0.40, 0.10), item(0.33, 0.11)],
                    target: Some(0),
                })
            }
            RoutineRequest::VerifyPlace => RoutineReply::Verified(Verified { ok: false, item: None }),
            RoutineRequest::PlaceLeftover => RoutineReply::Leftover(Leftover {
                item: Some(item(0.2, 0.2)),
            }),
            RoutineRequest::PlaceOccupant => RoutineReply::Occupant(Occupant {
                item: Some(item(0.2, 0.2)),
                step: Some(1),
            }),
            RoutineRequest::PushAside(_) | RoutineRequest::MoveAside(_) | RoutineRequest::Relocate(_) => {
                RoutineReply::Step(StepOutcome {
                    ok: true,
                    reason: String::new(),
                })
            }
            RoutineRequest::SetRegionHalf(_)
            | RoutineRequest::SetObject(_)
            | RoutineRequest::SetGripDepth(_)
            | RoutineRequest::SetFilters(_)
            | RoutineRequest::MarkSearchRegion
            | RoutineRequest::MarkStepDone(_) => RoutineReply::Done,
            RoutineRequest::AskLook(a) => RoutineReply::LookAnswer(LookAnswer::none(a.question)),
        }
    }
}

impl Routine for Scripted {
    type Pose = ();
    type ArmChoice = ();
    type HeightMap = ();

    fn notes(&self) -> RoutineResult<Vec<Note>> {
        no()
    }
    fn note(&mut self, _event: &str, _fields: serde_json::Map<String, serde_json::Value>) -> RoutineResult<()> {
        no()
    }
    fn warn(&self, _message: &str) {}
    fn joints(&mut self, _arm: Arm) -> RoutineResult<Joints> {
        no()
    }
    fn tcp_transform(&self, _arm: Arm, _q: &Joints) -> RoutineResult<Transform> {
        no()
    }
    fn object_radius(&self) -> RoutineResult<f64> {
        no()
    }
    fn object_mass(&self) -> RoutineResult<f64> {
        no()
    }
    fn set_object(&mut self, _radius: f64, _mass: f64) -> RoutineResult<()> {
        no()
    }
    fn gripper_max_opening(&self) -> RoutineResult<f64> {
        no()
    }
    fn tip_clearance(&self) -> RoutineResult<f64> {
        no()
    }
    fn finger_top(&self, _xy: [f64; 2], _yaw: Yaw, _opening: f64, _hm: &()) -> RoutineResult<f64> {
        no()
    }
    fn station(&self, _id: &StationId) -> RoutineResult<Option<Station>> {
        no()
    }
    fn set_station_half(&mut self, _id: &StationId, _half_size: f64) -> RoutineResult<()> {
        no()
    }
    fn search_region(&self) -> RoutineResult<Option<Station>> {
        no()
    }
    fn set_search_region(&mut self, _pick: &StationId, _place: &StationId) -> RoutineResult<()> {
        no()
    }
    fn scene_height_map(&self, _id: &StationId) -> RoutineResult<Option<()>> {
        no()
    }
    fn scene_floor_z(&self, _id: &StationId) -> RoutineResult<Option<f64>> {
        no()
    }
    fn scene_plane(&self, _id: &StationId) -> RoutineResult<Option<Plane>> {
        no()
    }
    fn grasp_candidates(&mut self, _center: [f64; 3]) -> RoutineResult<Vec<GraspCandidate<()>>> {
        no()
    }
    fn translated(&self, _pose: &(), _d: [f64; 3]) -> RoutineResult<()> {
        no()
    }
    fn with_pre_height(&self, _pose: &(), _height: f64) -> RoutineResult<()> {
        no()
    }
    fn ik(&mut self, _arm: Arm, _pose: &(), _near: &Joints, _col: &CollisionSpec) -> RoutineResult<Option<Joints>> {
        no()
    }
    fn cartesian(
        &mut self,
        _arm: Arm,
        _start: &Joints,
        _target: &(),
        _step: f64,
        _col: &CollisionSpec,
    ) -> RoutineResult<Option<Vec<Joints>>> {
        no()
    }
    fn clearance(&mut self, _arm: Arm, _q: &Joints, _col: &CollisionSpec) -> RoutineResult<BTreeMap<String, f64>> {
        no()
    }
    fn reaches(&mut self, _arm: Arm, _pose: &(), _near: &Joints) -> RoutineResult<bool> {
        no()
    }
    fn choice_target(&self, _choice: &()) -> RoutineResult<[f64; 3]> {
        no()
    }
    fn place_plan_exists(&mut self, _arm: Arm, _choice: &(), _q_grasp: &Joints) -> RoutineResult<bool> {
        no()
    }
    fn look(&mut self, _camera: &str) -> RoutineResult<Points> {
        no()
    }
    fn fit_plane(&self, _points: &Points, _stream: u64) -> RoutineResult<Option<Plane>> {
        no()
    }
    fn detect_spheres(
        &self,
        _points: &Points,
        _radius: f64,
        _support: Option<&Plane>,
        _search: SphereSearch,
    ) -> RoutineResult<Vec<SphereHit>> {
        no()
    }
    fn sample_indices(&self, _n: usize, _k: usize, _stream: u64) -> RoutineResult<Vec<usize>> {
        no()
    }
    fn bridge(&mut self, req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        self.ops.push(op_name(req));
        Ok(self.answer(req))
    }
    fn install_filters(&mut self, _filters: Arc<dyn CandidateFilters<Self>>) -> RoutineResult<bool> {
        no()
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
            let mut routine = Scripted {
                desc: desc.clone(),
                ops: Vec::new(),
            };
            for (n, a) in (1_u32..).zip(&order.attempts) {
                if a.done {
                    continue;
                }
                let point = DecisionPoint {
                    attempt: Attempt {
                        n,
                        reason: a.reason.clone(),
                        ..Attempt::default()
                    },
                    verdict: Verdict {
                        arm: Some(Arm::Left),
                        ..Verdict::default()
                    },
                    ..DecisionPoint::default()
                };
                let t0 = Instant::now();
                let d = <Generic as Library<Scripted>>::decide(&mut lib, &point, &mut routine)
                    .map_err(|e| e.to_string())?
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

#[test]
fn asking_the_look_skill_without_one_is_no_answer() -> Result<(), String> {
    let desc: Description = serde_json::from_str(SPHERE_DESC).map_err(|e| format!("description: {e}"))?;
    let mut routine = Scripted { desc, ops: Vec::new() };
    let got = jl_skills::look::ask(&mut routine, jl_core::LookQuestion::Hand, true);
    if got.is_some() || routine.ops != ["ask_look"] {
        return Err(format!("{got:?} {:?}", routine.ops));
    }
    Ok(())
}
