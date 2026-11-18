//! Time of every hook on recorded training calls, the hand model's forward pass apart from the rest.
//!
//! Needs a replay set (`ops/profile/`): `JL_PROFILE_DIR` holds `shifts.jsonl` (the calls of recorded shifts, in order),
//! `frames.raw` + `frames.json` (camera triples, raw RGB) and `answers.json` (the routine's answers to the bridge);
//! `JL_MODELS_DIR` the models. Writes `JL_PROFILE_OUT` (JSON: per hook p50 / p95 / max of the whole call, of the
//! forward pass and of the rest; recovery code also per strategy). `JL_PROFILE_HOOKS` (comma list) keeps only those
//! hooks. Run: `cargo test --release -p jl-skills --test profile -- --ignored`.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use jl_core::{
    AcceptQuery, ArmSensors, Attempt, Band, CameraId, Channels, CheckId, DecisionPoint, Description, Frame, Frames,
    Items, Leftover, Library, LookAnswer, Note, Observation, Occupant, PointCloud, Points, Prob, RoutineReply,
    RoutineRequest, RoutineResult, Sensors, Step, StepOutcome, TaskId, ToolPose, Verdict, Verified,
};
use jl_skills::checker::{CheckerError, HandChecker};
use jl_skills::library::{Generic, HandModel};
use serde::Deserialize;

/// The hand model, timed: the forward pass of the last call (ns).
struct Timed {
    inner: Arc<Mutex<HandChecker>>,
    last_ns: Arc<AtomicU64>,
}

impl HandModel for Timed {
    fn p_hand(&mut self, frame: &Frame<'_>) -> Result<Prob, CheckerError> {
        let t0 = Instant::now();
        let p = self.inner.lock().unwrap_or_else(PoisonError::into_inner).p_hand(frame);
        self.last_ns.store(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        p
    }

    fn band(&self) -> Band {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).band()
    }
}

#[derive(Debug, Deserialize)]
struct FramesMeta {
    n: usize,
    h: usize,
    w: usize,
    cams: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Answers {
    description: Description,
    pose: ToolPose,
    items: Items,
    points: Vec<[f64; 3]>,
}

#[derive(Debug, Deserialize)]
struct Call {
    hook: String,
    #[serde(default)]
    sensors: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    check: String,
    #[serde(default)]
    reason: String,
    #[serde(default)]
    n: u32,
    t0: Option<f64>,
    t1: Option<f64>,
    #[serde(default)]
    events_upto: usize,
}

#[derive(Debug, Deserialize)]
struct Shift {
    calls: Vec<Call>,
    events: Vec<serde_json::Map<String, serde_json::Value>>,
}

fn env_path(key: &str) -> Result<PathBuf, String> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .ok_or_else(|| format!("{key} is not set"))
}

fn read(p: &Path) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn sensors(m: &BTreeMap<String, serde_json::Value>) -> Sensors {
    let arm = |side: &str| ArmSensors {
        gripper_opening: m
            .get(&format!("{side}_gripper_opening_mm"))
            .and_then(serde_json::Value::as_f64)
            .map(jl_core::Metres::from_mm),
        gripper_effort: m
            .get(&format!("{side}_gripper_effort"))
            .and_then(serde_json::Value::as_f64),
        closed_on_object: m
            .get(&format!("{side}_gripper_closed_on_object"))
            .and_then(serde_json::Value::as_bool),
        arm_moving: m
            .get(&format!("{side}_arm_moving"))
            .and_then(serde_json::Value::as_bool),
    };
    Sensors {
        left: arm("left"),
        right: arm("right"),
        ..Sensors::default()
    }
}

/// The routine's answers for one shift: its recorded events up to the decision point, the fixed scene answers.
fn handler(answers: &Arc<Answers>, events: &Arc<Vec<Note>>, upto: usize) -> common::Handler {
    let (a, ev) = (Arc::clone(answers), Arc::clone(events));
    Box::new(move |req: &RoutineRequest| -> RoutineResult<RoutineReply> {
        Ok(match req {
            RoutineRequest::Describe => RoutineReply::Description(a.description.clone()),
            RoutineRequest::LastAttempt => {
                RoutineReply::Attempt(common::attempt_facts(ev.get(..upto.min(ev.len())).unwrap_or(&[])))
            }
            RoutineRequest::ArmPose(_) => RoutineReply::Pose(a.pose),
            RoutineRequest::Points(q) => {
                let k = a
                    .points
                    .len()
                    .div_ceil(usize::try_from(q.max_points).unwrap_or(1).max(1))
                    .max(1);
                RoutineReply::Points(PointCloud {
                    points: Points(a.points.iter().step_by(k).copied().collect()),
                })
            }
            RoutineRequest::Look(_) | RoutineRequest::WristLook(_) | RoutineRequest::LookBehind(_) => {
                RoutineReply::Items(a.items.clone())
            }
            RoutineRequest::VerifyPlace => RoutineReply::Verified(Verified { ok: false, item: None }),
            RoutineRequest::PlaceLeftover => RoutineReply::Leftover(Leftover { item: None }),
            RoutineRequest::PlaceOccupant => RoutineReply::Occupant(Occupant { item: None, step: None }),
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
            RoutineRequest::AskLook(q) => RoutineReply::LookAnswer(LookAnswer::none(q.question)),
        })
    })
}

#[derive(Debug, Default)]
struct Series {
    total: Vec<f64>,
    forward: Vec<f64>,
    rest: Vec<f64>,
}

impl Series {
    fn push(&mut self, total_ns: u128, forward_ns: u64) {
        let total = f64::from(u32::try_from(total_ns / 1000).unwrap_or(u32::MAX)) / 1000.0;
        let forward = f64::from(u32::try_from(forward_ns / 1000).unwrap_or(u32::MAX)) / 1000.0;
        self.total.push(total);
        self.forward.push(forward);
        self.rest.push((total - forward).max(0.0));
    }
}

fn pct(v: &[f64]) -> serde_json::Value {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let at = |q: usize| {
        s.get(s.len().saturating_sub(1).saturating_mul(q) / 100)
            .copied()
            .unwrap_or(0.0)
    };
    serde_json::json!({"n": s.len(), "p50": at(50), "p95": at(95), "max": s.last().copied().unwrap_or(0.0)})
}

#[test]
#[ignore = "needs a replay set (JL_PROFILE_DIR) and the models (JL_MODELS_DIR)"]
#[expect(
    clippy::too_many_lines,
    reason = "one replay loop over the five hooks, read top to bottom"
)]
fn profile_recorded_calls() -> Result<(), String> {
    let dir = env_path("JL_PROFILE_DIR")?;
    let models = env_path("JL_MODELS_DIR")?;
    let out = env_path("JL_PROFILE_OUT")?;
    let meta: FramesMeta = serde_json::from_str(&read(&dir.join("frames.json"))?).map_err(|e| e.to_string())?;
    let raw = std::fs::read(dir.join("frames.raw")).map_err(|e| e.to_string())?;
    let answers: Arc<Answers> =
        Arc::new(serde_json::from_str(&read(&dir.join("answers.json"))?).map_err(|e| format!("answers: {e}"))?);
    let size = meta.h.saturating_mul(meta.w).saturating_mul(3);
    let frame_at = |k: usize, c: usize| -> Result<Frame<'_>, String> {
        let start = k.saturating_mul(meta.cams.len()).saturating_add(c).saturating_mul(size);
        let px = raw
            .get(start..start.saturating_add(size))
            .ok_or("frames.raw is short")?;
        Frame::new(meta.h, meta.w, Channels::Rgb, px).map_err(|e| e.to_string())
    };
    let checker = Arc::new(Mutex::new(HandChecker::load(&models).map_err(|e| e.to_string())?));
    let last_ns = Arc::new(AtomicU64::new(0));
    let mut by_hook: BTreeMap<String, Series> = BTreeMap::new();
    let mut tick = 0_usize;
    let only: Option<Vec<String>> = std::env::var("JL_PROFILE_HOOKS")
        .ok()
        .map(|v| v.split(',').map(str::to_owned).collect());
    for line in read(&dir.join("shifts.jsonl"))?.lines() {
        let shift: Shift = serde_json::from_str(line).map_err(|e| format!("shift: {e}"))?;
        let events: Arc<Vec<Note>> = Arc::new(
            shift
                .events
                .iter()
                .map(|e| {
                    let mut fields = e.clone();
                    let event = fields
                        .remove("event")
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default();
                    Note { event, fields }
                })
                .collect(),
        );
        let hand = Timed {
            inner: Arc::clone(&checker),
            last_ns: Arc::clone(&last_ns),
        };
        let mut lib = Generic::new(None, hand);
        for c in &shift.calls {
            if only.as_ref().is_some_and(|o| !o.contains(&c.hook)) {
                continue;
            }
            let k = tick.checked_rem(meta.n).unwrap_or(0);
            let mut frames = Frames::new();
            for (i, cam) in meta.cams.iter().enumerate() {
                frames.insert(CameraId::new(cam.clone()), frame_at(k, i)?);
            }
            let obs = Observation {
                frames,
                sensors: sensors(&c.sensors),
                stage: jl_core::Caption::new(c.stage.clone()),
            };
            let mut routine = common::BridgeOnly::new(handler(&answers, &events, c.events_upto));
            last_ns.store(0, Ordering::Relaxed);
            let t0 = Instant::now();
            match c.hook.as_str() {
                "monitor" | "hold" => {
                    tick = tick.saturating_add(1);
                    if c.hook == "monitor" {
                        let _ = <Generic<Timed> as Library<common::BridgeOnly>>::monitor(&mut lib, &obs);
                    } else {
                        let _ = <Generic<Timed> as Library<common::BridgeOnly>>::hold(&mut lib, &obs);
                    }
                }
                "accept" => {
                    let q = AcceptQuery {
                        check: CheckId::new(c.check.clone()),
                        reason: c.reason.clone(),
                        obs,
                    };
                    let _ = <Generic<Timed> as Library<common::BridgeOnly>>::accept(&mut lib, &q, &mut routine);
                }
                "decide" => {
                    let mut extra = serde_json::Map::new();
                    for (key, v) in [("t0", c.t0), ("t1", c.t1)] {
                        if let Some(v) = v {
                            extra.insert(key.to_owned(), serde_json::json!(v));
                        }
                    }
                    let point = DecisionPoint {
                        task: Some(TaskId::new("P4a")),
                        attempt: Attempt {
                            n: std::num::NonZeroU32::new(c.n.max(1)),
                            reason: c.reason.clone(),
                            extra,
                            ..Attempt::default()
                        },
                        verdict: Verdict::default(),
                        obs,
                        ..DecisionPoint::default()
                    };
                    let d = <Generic<Timed> as Library<common::BridgeOnly>>::decide(&mut lib, &point, &mut routine);
                    by_hook
                        .entry("decide".to_owned())
                        .or_default()
                        .push(t0.elapsed().as_nanos(), 0);
                    if let Ok(Some(d)) = d
                        && let (Step::Retry { run: Some(rec), .. }, reflex, _, _) = d.into_parts()
                    {
                        let t1 = Instant::now();
                        let _ = rec.run(&mut routine);
                        let ns = t1.elapsed().as_nanos();
                        by_hook.entry("recovery".to_owned()).or_default().push(ns, 0);
                        by_hook
                            .entry(format!("recovery {}", reflex.as_str()))
                            .or_default()
                            .push(ns, 0);
                    }
                    continue;
                }
                other => return Err(format!("unknown hook {other}")),
            }
            by_hook
                .entry(c.hook.clone())
                .or_default()
                .push(t0.elapsed().as_nanos(), last_ns.load(Ordering::Relaxed));
        }
    }
    let report: serde_json::Map<String, serde_json::Value> = by_hook
        .iter()
        .map(|(k, s)| {
            (
                k.clone(),
                serde_json::json!({"total": pct(&s.total), "forward": pct(&s.forward), "rest": pct(&s.rest)}),
            )
        })
        .collect();
    std::fs::write(&out, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
