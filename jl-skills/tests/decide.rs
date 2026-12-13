//! The hooks end to end on scripted routines and hand models.
//!
//! - decide on both families: every failure text of the fixtures gets a decision, every recovery runs through the
//!   bridge without an error, the time per decision is measured;
//! - a multi-step order: each step starts with a fresh memory and filter set (a step with no decision in between);
//! - a bridge that errors or answers with another kind: the error is counted once (by the library, or by the shim
//!   when the library could not see it), never read as "nothing seen";
//! - monitor and hold on frame sequences: a hand that stays, a hand at the start, an unfamiliar bench, a checker that
//!   fails;
//! - the decisions, requests and recovery reports agree with the Python build's on scripted cases
//!   (`tests/fixtures/recovery-cases.json`, written by `python/make_recovery_cases.py`);
//! - stand-ins: a look plants an item matched to the master's size only after a not-seen or partly-seen failure, never
//!   a sliver of the master's footprint or an item far from the pick region; after any other failure it clears the hint.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use jl_core::{
    Action, Arm, Attempt, AttemptFacts, BoxItem, CameraId, Caption, Channels, DecisionPoint, Description, ErrorCounts,
    ErrorKind, FilterSet, Frame, Frames, Items, Leftover, Library, LookAnswer, Observation, Occupant, PointCloud,
    Points, RoutineError, RoutineReply, RoutineRequest, RoutineResult, Step, StepIndex, StepOutcome, ToolPose, Verdict,
    Verified,
};
use jl_skills::library::{GATE_WINDOW, Generic, HAND_GATE};
use serde::Deserialize;

mod common;

use common::{BridgeOnly, ScriptedHand};

type Lib = Generic<ScriptedHand>;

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

/// The scripted answers of a routine; `fail`: ops that raise, `wrong`: ops answered with another kind.
#[derive(Debug, Clone)]
struct Script {
    desc: Description,
    points: Arc<Vec<[f64; 3]>>,
    items: Items,
    fail: Vec<String>,
    wrong: Vec<String>,
    /// The filter sets pushed, in order.
    pushed: Arc<Mutex<Vec<FilterSet>>>,
}

impl Script {
    fn new(desc: Description) -> Self {
        Self {
            desc,
            points: Arc::new(table_with_ball()),
            items: Items {
                items: vec![item(0.40, 0.10), item(0.33, 0.11)],
                target: Some(0),
            },
            fail: Vec::new(),
            wrong: Vec::new(),
            pushed: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn answer(&self, req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        let op = req.op();
        if self.fail.iter().any(|f| f == op) {
            return Err(RoutineError::Raised("scripted failure".to_owned()));
        }
        if self.wrong.iter().any(|f| f == op) {
            return Ok(RoutineReply::Done);
        }
        let first = self.items.items.first().copied();
        Ok(match req {
            RoutineRequest::Describe => RoutineReply::Description(self.desc.clone()),
            RoutineRequest::LastAttempt => RoutineReply::Attempt(AttemptFacts {
                arm: Some(Arm::Left),
                approached: true,
            }),
            RoutineRequest::ArmPose(_) => RoutineReply::Pose(ToolPose {
                position: [0.4, 0.1, 0.2],
                yaw: 1.0,
            }),
            RoutineRequest::Points(q) => {
                let k = self
                    .points
                    .len()
                    .div_ceil(usize::try_from(q.max_points).unwrap_or(1).max(1))
                    .max(1);
                RoutineReply::Points(PointCloud {
                    points: Points(self.points.iter().step_by(k).copied().collect()),
                })
            }
            RoutineRequest::Look(_) | RoutineRequest::WristLook(_) | RoutineRequest::LookBehind(_) => {
                RoutineReply::Items(self.items.clone())
            }
            RoutineRequest::VerifyPlace => RoutineReply::Verified(Verified { ok: false, item: None }),
            RoutineRequest::PlaceLeftover => RoutineReply::Leftover(Leftover { item: first }),
            RoutineRequest::PlaceOccupant => RoutineReply::Occupant(Occupant {
                item: first,
                step: Some(StepIndex::new(1)),
            }),
            RoutineRequest::PushAside(_) | RoutineRequest::MoveAside(_) | RoutineRequest::Relocate(_) => {
                RoutineReply::Step(StepOutcome {
                    ok: true,
                    reason: String::new(),
                })
            }
            RoutineRequest::SetFilters(q) => {
                self.pushed
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(q.filters.clone());
                RoutineReply::Done
            }
            RoutineRequest::SetRegionHalf(_)
            | RoutineRequest::SetObject(_)
            | RoutineRequest::SetGripDepth(_)
            | RoutineRequest::MarkSearchRegion
            | RoutineRequest::MarkStepDone(_) => RoutineReply::Done,
            RoutineRequest::AskLook(a) => RoutineReply::LookAnswer(LookAnswer::none(a.question)),
        })
    }

    fn routine(&self) -> BridgeOnly {
        let me = self.clone();
        BridgeOnly::new(Box::new(move |req| me.answer(req)))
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

fn desc(text: &str) -> Result<Description, String> {
    serde_json::from_str(text).map_err(|e| format!("description: {e}"))
}

fn p95(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let k = v.len().saturating_sub(1).saturating_mul(95) / 100;
    v.get(k).copied().unwrap_or(0.0)
}

fn point(n: u32, reason: &str) -> DecisionPoint<'static> {
    DecisionPoint {
        attempt: Attempt {
            n: std::num::NonZeroU32::new(n),
            reason: reason.to_owned(),
            ..Attempt::default()
        },
        verdict: Verdict {
            arm: Some(Arm::Left),
            ..Verdict::default()
        },
        ..DecisionPoint::default()
    }
}

/// One decision and its recovery: (action, reflex, confident, report); the hook's error kind when it returned one.
fn decide_and_run(
    lib: &mut Lib,
    routine: &mut BridgeOnly,
    p: &DecisionPoint<'_>,
) -> Result<(String, String, bool, Option<serde_json::Value>), ErrorKind> {
    let d = <Lib as Library<BridgeOnly>>::decide(lib, p, routine)
        .map_err(|e| e.kind)?
        .ok_or(ErrorKind::Input)?;
    let (step, reflex, confidence, _) = d.into_parts();
    let (action, rep) = match step {
        Step::Retry { kind, run, .. } => (kind.action(), run.map(|rec| rec.run(routine))),
        Step::RunSkill { then, .. } => (then.action(), None),
        Step::WaitClear => (Action::WaitClear, None),
        Step::GiveUp => (Action::GiveUp, None),
    };
    Ok((
        action.as_str().to_owned(),
        reflex.as_str().to_owned(),
        confidence.is_confident(),
        rep,
    ))
}

#[test]
fn decide_end_to_end_on_a_scripted_routine() -> Result<(), String> {
    let mut report = String::new();
    for (fixture, text) in [("replay-orders.jsonl", SPHERE_DESC), ("box-texts.jsonl", BOX_DESC)] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(fixture);
        let lines = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let script = Script::new(desc(text)?);
        let (mut t_decide, mut t_recover, mut errors, mut n_run) = (Vec::new(), Vec::new(), 0_u32, 0_u32);
        for line in lines.lines() {
            let order: Order = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let mut lib = Generic::new(None, ScriptedHand::none()?);
            let mut routine = script.routine();
            for (n, a) in (1_u32..).zip(&order.attempts) {
                if a.done {
                    continue;
                }
                let t0 = Instant::now();
                let d = <Lib as Library<BridgeOnly>>::decide(&mut lib, &point(n, &a.reason), &mut routine)
                    .map_err(|e| e.to_string())?
                    .ok_or("no decision")?;
                t_decide.push(t0.elapsed().as_secs_f64() * 1e3);
                if let (Step::Retry { run: Some(rec), .. }, _, _, _) = d.into_parts() {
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
            let taken = <Lib as Library<BridgeOnly>>::take_errors(&mut lib);
            if !taken.is_empty() {
                let _ = writeln!(report, "{fixture}: errors {taken:?}");
                errors = errors.saturating_add(1);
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
    std::fs::write(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join("jl-decide-timing.txt"),
        &report,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// A box order of three steps: step 0 (fixed positions) decides three times, step 1 never decides, step 2 (no
/// positions) decides once. Step 2 starts with a fresh memory and an empty filter set of its own.
#[test]
fn each_step_starts_fresh() -> Result<(), String> {
    let mut d0 = desc(BOX_DESC)?;
    let mut st = d0.step.clone().ok_or("no step")?;
    st.count = 3;
    st.positions = 3;
    d0.step = Some(st.clone());
    let at = Arc::new(Mutex::new(d0));
    let pushed: Arc<Mutex<Vec<FilterSet>>> = Arc::new(Mutex::new(Vec::new()));
    let (a2, p2) = (Arc::clone(&at), Arc::clone(&pushed));
    let mut routine = BridgeOnly::new(Box::new(move |req| {
        let mut s = Script::new(a2.lock().unwrap_or_else(PoisonError::into_inner).clone());
        s.pushed = Arc::clone(&p2);
        s.answer(req)
    }));
    let mut lib = Generic::new(None, ScriptedHand::none()?);
    let step0 = [
        ("place: first position is taken", "generic:place/occupied:clear_spot"),
        (
            "no collision-free ik (pre-grasp: ik failed)",
            "generic:approach/no_ik:yaw_window",
        ),
        (
            "item not seen at the pick region",
            "generic:perception_miss/not_seen:look_again",
        ),
    ];
    for (n, (reason, want)) in (1_u32..).zip(step0) {
        let (_, reflex, _, rep) =
            decide_and_run(&mut lib, &mut routine, &point(n, reason)).map_err(|k| format!("{k:?}"))?;
        if reflex != want || rep.as_ref().is_none_or(|r| r.get("error").is_some()) {
            return Err(format!("step 0: {reason}: {reflex} {rep:?}"));
        }
    }
    let last0 = pushed
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .last()
        .cloned()
        .ok_or("nothing pushed")?;
    if last0.step != Some(StepIndex::FIRST) || last0.skip_positions.is_empty() || last0.yaw_windows.is_empty() {
        return Err(format!("step 0 filters: {last0:?}"));
    }
    // step 1 runs with no decision; the routine is at step 2 at the next decision point
    for index in [1, 2] {
        let mut d = at.lock().unwrap_or_else(PoisonError::into_inner);
        let mut s = st.clone();
        s.index = StepIndex::new(index);
        s.positions = 0;
        d.step = Some(s);
    }
    let (_, reflex, _, rep) = decide_and_run(&mut lib, &mut routine, &point(1, "item not seen at the pick region"))
        .map_err(|k| format!("{k:?}"))?;
    if reflex != "generic:perception_miss/not_seen:look_again" {
        return Err(format!(
            "step 2: LookAgain was tried at step 0 only, got {reflex} {rep:?}"
        ));
    }
    let last2 = pushed
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .last()
        .cloned()
        .ok_or("nothing pushed")?;
    let fresh = FilterSet {
        step: Some(StepIndex::new(2)),
        pick_item: last2.pick_item,
        ..FilterSet::default()
    };
    if last2 != fresh || last2.pick_item.is_none_or(|h| h.step != StepIndex::new(2)) {
        return Err(format!("step 2 filters carry another step's state: {last2:?}"));
    }
    let shared = lib.shared();
    let (decisions, step) = {
        let s = shared.lock().unwrap_or_else(PoisonError::into_inner);
        (s.mem.decisions(), s.step())
    };
    if decisions != 1 || step != Some(StepIndex::new(2)) {
        return Err(format!("step 2 memory: {decisions} decisions at step {step:?}"));
    }
    Ok(())
}

/// The errors a decision met, counted once: by the library ([`Library::take_errors`]), and what the shim counts on the
/// robot (a failed bridge call; a hook that returned an error, by its kind, unless that error is the failed call).
fn counted(lib: &mut Lib, routine: &BridgeOnly, returned: &[ErrorKind]) -> BTreeMap<ErrorKind, u32> {
    let mut counts = ErrorCounts::new();
    counts.merge(&<Lib as Library<BridgeOnly>>::take_errors(lib));
    counts.add(ErrorKind::Bridge, routine.failed);
    for &k in returned.iter().filter(|&&k| k != ErrorKind::Bridge) {
        counts.count(k);
    }
    counts.take()
}

#[test]
fn bridge_errors_are_counted_never_read_as_nothing_seen() -> Result<(), String> {
    let base = Script::new(desc(BOX_DESC)?);
    let p = point(1, "item not seen at the pick region");
    // the description fails or comes back as another kind: no decision; the hook's error carries the kind
    for (fail, wrong, kind) in [
        (vec!["describe"], vec![], ErrorKind::Bridge),
        (vec![], vec!["describe"], ErrorKind::UnexpectedReply),
    ] {
        let mut s = base.clone();
        s.fail = fail.into_iter().map(str::to_owned).collect();
        s.wrong = wrong.into_iter().map(str::to_owned).collect();
        let mut lib = Generic::new(None, ScriptedHand::none()?);
        let mut routine = s.routine();
        let e = <Lib as Library<BridgeOnly>>::decide(&mut lib, &p, &mut routine)
            .err()
            .ok_or_else(|| format!("{kind:?}: a decision without the routine's description"))?;
        if e.kind != kind || !<Lib as Library<BridgeOnly>>::take_errors(&mut lib).is_empty() {
            return Err(format!("{kind:?}: {e:?} (the library counts nothing the shim counts)"));
        }
    }
    // the attempt's notes fail: the decision is made; the failed call is the shim's to count
    let mut s = base.clone();
    s.fail = vec!["last_attempt".to_owned()];
    let mut lib = Generic::new(None, ScriptedHand::none()?);
    let mut routine = s.routine();
    let (_, reflex, _, _) = decide_and_run(&mut lib, &mut routine, &p).map_err(|k| format!("{k:?}"))?;
    let errors = counted(&mut lib, &routine, &[]);
    if errors != BTreeMap::from([(ErrorKind::Bridge, 1)]) || reflex.is_empty() {
        return Err(format!("last_attempt: {reflex} {errors:?}"));
    }
    // a look answered with another kind: a failed recovery report, counted by the library (not "nothing found")
    let mut s = base;
    s.wrong = vec!["look".to_owned()];
    let mut lib = Generic::new(None, ScriptedHand::none()?);
    let (_, _, _, rep) = decide_and_run(&mut lib, &mut s.routine(), &p).map_err(|k| format!("{k:?}"))?;
    let rep = rep.ok_or("no recovery")?;
    if rep.get("error").and_then(serde_json::Value::as_str) != Some("unexpected_reply") || rep.get("found").is_some() {
        return Err(format!("look of another kind: {rep}"));
    }
    let errors = <Lib as Library<BridgeOnly>>::take_errors(&mut lib);
    if errors != BTreeMap::from([(ErrorKind::UnexpectedReply, 1)]) {
        return Err(format!("look of another kind: counted {errors:?}"));
    }
    Ok(())
}

/// Monitor (`true`) or hold ticks on a scripted hand model: the hand answers (None: no answer).
fn ticks(lib: &mut Lib, monitor: &[bool], top: bool) -> Result<Vec<Option<f64>>, String> {
    let px = [0_u8; 3];
    let frame = Frame::new(1, 1, Channels::Rgb, &px).map_err(|e| e.to_string())?;
    let mut frames = Frames::new();
    if top {
        frames.insert(CameraId::new("top"), frame);
    }
    let obs = Observation {
        frames,
        ..Observation::default()
    };
    let mut out = Vec::new();
    for &m in monitor {
        let hand = if m {
            <Lib as Library<BridgeOnly>>::monitor(lib, &obs)
                .map_err(|e| e.to_string())?
                .and_then(|a| a.hand)
        } else {
            <Lib as Library<BridgeOnly>>::hold(lib, &obs)
                .map_err(|e| e.to_string())?
                .and_then(|a| a.hand)
        };
        out.push(hand.map(jl_core::Prob::get));
    }
    Ok(out)
}

fn hand_lib(script: Vec<Option<f64>>) -> Result<Lib, String> {
    Ok(Generic::new(None, ScriptedHand::new(script)?))
}

#[test]
fn monitor_and_hold_on_frame_sequences() -> Result<(), String> {
    let n = GATE_WINDOW.saturating_mul(2);
    let is_hand = |h: &Option<f64>| h.is_some_and(|p| p >= HAND_GATE);
    // a hand that stays in view at a modest raw 0.8, through monitor ticks and then a long hold: always a hand
    let mut lib = hand_lib(vec![Some(0.8)])?;
    if <Lib as Library<BridgeOnly>>::version(&lib) != "generic-rs-3+cpu" {
        return Err("the version names the checker's device".to_owned());
    }
    let mut seq = vec![true; n];
    seq.extend(vec![false; n]);
    let got = ticks(&mut lib, &seq, true)?;
    if !got.iter().all(is_hand) {
        return Err(format!("a constant hand stopped being one: {got:?}"));
    }
    // a hand in view from the first tick, then gone: a hand, then clear answers
    let mut script = vec![Some(0.8); 20];
    script.extend(vec![Some(0.01); 20]);
    let mut lib = hand_lib(script)?;
    let got = ticks(&mut lib, &[true; 40], true)?;
    let (first, rest) = got.split_at(20);
    if !first.iter().all(is_hand) || !rest.iter().all(|h| h.is_some_and(|p| p < 0.05)) {
        return Err(format!("hand at the start: {got:?}"));
    }
    // an unfamiliar bench (raw 0.3 with no hand): unsure at first, then clear; a hand still rises above it
    let mut script = vec![Some(0.3); n];
    script.push(Some(0.8));
    let mut lib = hand_lib(script)?;
    let got = ticks(&mut lib, &vec![true; n.saturating_add(1)], true)?;
    let tail = got.get(10..n).ok_or("short")?;
    if !tail.iter().all(|h| h.is_some_and(|p| p < 0.05)) || !got.last().is_some_and(is_hand) {
        return Err(format!("unfamiliar bench: {got:?}"));
    }
    // an unsure hand: no answer to monitor; to hold, the hand as it reads, not confident (the arm keeps waiting)
    let mut lib = hand_lib(vec![Some(0.5)])?;
    if ticks(&mut lib, &[true], true)? != [None] {
        return Err("monitor answered an unsure hand".to_owned());
    }
    let px = [0_u8; 3];
    let mut frames = Frames::new();
    frames.insert(
        CameraId::new("top"),
        Frame::new(1, 1, Channels::Rgb, &px).map_err(|e| e.to_string())?,
    );
    let obs = Observation {
        frames,
        ..Observation::default()
    };
    let held = <Lib as Library<BridgeOnly>>::hold(&mut lib, &obs).map_err(|e| e.to_string())?;
    if held
        .as_ref()
        .map(|a| (a.hand.map(jl_core::Prob::get), a.confidence.is_confident()))
        != Some((Some(0.5), false))
    {
        return Err(format!("hold on an unsure hand: {held:?}"));
    }
    // a checker that fails (non-finite output): no answer, never a clear one, counted; no top frame: no answer
    let mut lib = hand_lib(vec![None, None, Some(0.8)])?;
    let got = ticks(&mut lib, &[true, false, true], true)?;
    let none = ticks(&mut lib, &[true], false)?;
    let errors = <Lib as Library<BridgeOnly>>::take_errors(&mut lib);
    let want = BTreeMap::from([(ErrorKind::NonFinite, 2)]);
    if got.first() != Some(&None)
        || got.get(1) != Some(&None)
        || !got.get(2).is_some_and(is_hand)
        || none != [None]
        || errors != want
    {
        return Err(format!("failing checker: {got:?} {none:?} {errors:?}"));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ parity

#[derive(Debug, Deserialize)]
struct CaseAttempt {
    reason: String,
    /// The routine moves to this step (with no fixed positions) before the attempt's decision point.
    #[serde(default)]
    step: Option<StepIndex>,
}

#[derive(Debug, Deserialize, PartialEq)]
struct Expected {
    decision: Option<(String, String, bool)>,
    report: Option<serde_json::Value>,
    ops: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    desc: Description,
    items: Items,
    #[serde(default)]
    fail: Vec<String>,
    #[serde(default)]
    wrong: Vec<String>,
    attempts: Vec<CaseAttempt>,
    expect: Vec<Expected>,
    errors: BTreeMap<ErrorKind, u32>,
}

#[derive(Debug, Deserialize)]
struct Cases {
    points: Vec<[f64; 3]>,
    cases: Vec<Case>,
}

#[test]
fn decisions_and_recovery_reports_match_the_python_build() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/recovery-cases.json");
    let all: Cases =
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let points = Arc::new(all.points);
    let mut n_reports = 0_usize;
    for case in &all.cases {
        let mut desc = case.desc.clone();
        let mut lib = Generic::new(None, ScriptedHand::none()?);
        let (mut failed, mut returned) = (0_u32, Vec::new());
        for (n, (a, want)) in (1_u32..).zip(case.attempts.iter().zip(&case.expect)) {
            if let (Some(k), Some(st)) = (a.step, desc.step.as_mut()) {
                st.index = k;
                st.positions = 0;
            }
            let mut s = Script::new(desc.clone());
            s.points = Arc::clone(&points);
            s.items = case.items.clone();
            s.fail.clone_from(&case.fail);
            s.wrong.clone_from(&case.wrong);
            let mut routine = s.routine();
            let got = match decide_and_run(&mut lib, &mut routine, &point(n, &a.reason)) {
                Ok((action, reflex, confident, report)) => Expected {
                    decision: Some((action, reflex, confident)),
                    report,
                    ops: routine.ops.clone(),
                },
                Err(kind) => {
                    returned.push(kind);
                    Expected {
                        decision: None,
                        report: None,
                        ops: routine.ops.clone(),
                    }
                }
            };
            failed = failed.saturating_add(routine.failed);
            if got != *want {
                return Err(format!(
                    "{} #{n} ({}):\n  rust   {got:?}\n  python {want:?}",
                    case.name, a.reason
                ));
            }
            n_reports = n_reports.saturating_add(usize::from(got.report.is_some()));
        }
        // the Python build counts in one place what the shim and the library count between them on the robot
        let shim = BridgeOnly {
            failed,
            ..BridgeOnly::new(Box::new(|_| Err(RoutineError::Raised(String::new()))))
        };
        let errors = counted(&mut lib, &shim, &returned);
        if errors != case.errors {
            return Err(format!(
                "{}: errors {errors:?}, the Python build {:?}",
                case.name, case.errors
            ));
        }
    }
    if all.cases.is_empty() || n_reports == 0 {
        return Err("no cases".to_owned());
    }
    Ok(())
}

#[test]
fn asking_the_look_skill_without_one_is_no_answer() -> Result<(), String> {
    let desc: Description = serde_json::from_str(SPHERE_DESC).map_err(|e| format!("description: {e}"))?;
    let mut routine = Script::new(desc).routine();
    let got = jl_skills::look::ask(&mut routine, jl_core::LookQuestion::Hand, true);
    if got.is_some() || routine.ops != ["ask_look"] {
        return Err(format!("{got:?} {:?}", routine.ops));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ stand-ins

/// A tall jar standing on its bottom face only, picked from a bench region (a first-time task's shape).
const JAR_DESC: &str = r#"{"family": "box", "object": {"kind": "box", "size": [0.072, 0.068, 0.155], "mass": 0.4, "faces": [2]},
  "regions": {"pick": {"center": [0.48, 0.08], "half": [0.14, 0.105], "surface_z": 0.78},
              "place": {"center": [0.42, 0.33], "half": [0.015, 0.015], "surface_z": 0.784}},
  "step": {"index": 0, "count": 1, "positions": 0, "clear_region": null, "check_region": null,
           "aside_region": null, "grip_depth": 0.06},
  "cameras": ["top", "wrist_l", "wrist_r"], "work_order": "stand the jar in the crate"}"#;

const LYING: &str = "the item is lying on its side";
const NOT_SEEN: &str = "item not seen at the pick region";

const fn blob(x: f64, y: f64, major: f64, minor: f64, height: f64) -> BoxItem {
    BoxItem {
        center: [x, y, 0.78 + height],
        major,
        minor,
        height,
        yaw: 0.0,
        cells: 150,
        partial: false,
    }
}

/// The thin wall-like blob next to the crate the widened look saw (76 x 8 mm, 114 mm tall), outside the pick region.
const WALL: BoxItem = blob(0.566, 0.279, 0.076, 0.008, 0.1138);
/// The jar lying on its side (its standing height is its length: no match on its one allowed face).
const LYING_JAR: BoxItem = blob(0.5021, 0.116, 0.1623, 0.0786, 0.068);
/// A jar standing in the pick region that the routine's own matcher did not take.
const STANDING_JAR: BoxItem = blob(0.47, 0.09, 0.073, 0.069, 0.152);

/// The decision points of one run on the jar routine; each attempt is (reason, items the looks see, the routine's
/// target). -> per attempt (reflex, report), and the pick hint after each attempt (the last filter set pushed).
type HintRun = Vec<(String, Option<serde_json::Value>, Option<BoxItem>)>;

fn jar_run(attempts: &[(&str, Vec<BoxItem>, Option<u32>)]) -> Result<HintRun, String> {
    let d = desc(JAR_DESC)?;
    let pushed: Arc<Mutex<Vec<FilterSet>>> = Arc::new(Mutex::new(Vec::new()));
    let mut lib = Generic::new(None, ScriptedHand::none()?);
    let mut out = Vec::new();
    for (n, (reason, items, target)) in (1_u32..).zip(attempts) {
        let mut s = Script::new(d.clone());
        s.items = Items {
            items: items.clone(),
            target: *target,
        };
        s.pushed = Arc::clone(&pushed);
        let mut routine = s.routine();
        let mut p = point(n, reason);
        p.obs.stage = Caption::new("observe the item");
        let (_, reflex, confident, report) =
            decide_and_run(&mut lib, &mut routine, &p).map_err(|k| format!("{reason}: {k:?}"))?;
        if !confident {
            return Err(format!("{reason}: {reflex} not confident"));
        }
        let hint = pushed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last()
            .and_then(|f| f.pick_item.map(|h| h.item));
        out.push((reflex, report, hint));
    }
    Ok(out)
}

fn report_is(got: Option<&serde_json::Value>, want: &serde_json::Value) -> Result<(), String> {
    if got == Some(want) {
        Ok(())
    } else {
        Err(format!("report {got:?}, want {want}"))
    }
}

/// The routine explained the failure in its own words (an unknown cause: the item lies in a pose it does not pick
/// from): settle, then look again with no stand-in, so the thin wall-like blob the widened look sees never becomes the
/// pick hint and the routine's own look (and its check on a lying item) runs.
#[test]
fn an_unknown_failure_plants_no_stand_in() -> Result<(), String> {
    let seen = vec![WALL, LYING_JAR];
    let run = jar_run(&[(LYING, seen.clone(), None), (LYING, seen, None)])?;
    let [(r1, rep1, h1), (r2, rep2, h2)] = run.as_slice() else {
        return Err(format!("{run:?}"));
    };
    if r1 != "generic:perception_miss/unknown:settle" || rep1.is_some() || h1.is_some() {
        return Err(format!("first: {r1} {rep1:?} {h1:?}"));
    }
    if r2 != "generic:perception_miss/unknown:look_again" || h2.is_some() {
        return Err(format!("second: {r2} {h2:?}"));
    }
    report_is(
        rep2.as_ref(),
        &serde_json::json!({"strategy": "look_again", "found": false, "items": 2}),
    )
}

/// A not-seen failure keeps its stand-in (a jar of the master's size standing in the pick region) as before; a later
/// failure the routine explains itself clears it, even with that jar still in view.
#[test]
fn a_not_seen_failure_keeps_its_stand_in_and_an_unknown_one_clears_it() -> Result<(), String> {
    let seen = vec![WALL, STANDING_JAR, LYING_JAR];
    let run = jar_run(&[
        (NOT_SEEN, seen.clone(), None),
        (LYING, seen.clone(), None),
        (LYING, seen, None),
    ])?;
    let [(r1, rep1, h1), (r2, _, h2), (r3, rep3, h3)] = run.as_slice() else {
        return Err(format!("{run:?}"));
    };
    if r1 != "generic:perception_miss/not_seen:look_again" || *h1 != Some(STANDING_JAR) {
        return Err(format!("not seen: {r1} {h1:?}"));
    }
    report_is(
        rep1.as_ref(),
        &serde_json::json!({"strategy": "look_again", "found": true, "items": 3, "how": "size"}),
    )?;
    if r2 != "generic:perception_miss/unknown:settle" || *h2 != Some(STANDING_JAR) {
        return Err(format!("settle: {r2} {h2:?}"));
    }
    if r3 != "generic:perception_miss/unknown:look_again" || h3.is_some() {
        return Err(format!("unknown: {r3} {h3:?}"));
    }
    report_is(
        rep3.as_ref(),
        &serde_json::json!({"strategy": "look_again", "found": false, "items": 3}),
    )
}

/// The relaxed match after a not-seen failure: a sliver of the master's footprint is not the item (each top-face
/// extent at least half the master's), and a stand-in's centre lies in the pick region grown by half the master's
/// largest top-face extent (36 mm here). The routine's own target is taken wherever the widened look found it, after
/// any failure.
#[test]
fn the_relaxed_match_needs_the_footprint_and_the_pick_region() -> Result<(), String> {
    let thin = blob(0.50, 0.10, 0.076, 0.008, 0.114);
    let half_face = blob(0.50, 0.10, 0.037, 0.035, 0.150);
    let just_out = blob(0.48, 0.08 + 0.105 + 0.036 + 0.004, 0.072, 0.068, 0.155);
    let just_in = blob(0.48, 0.08 + 0.105 + 0.036 - 0.004, 0.072, 0.068, 0.155);
    for (items, want) in [
        (vec![thin], None),
        (vec![WALL], None),
        (vec![just_out], None),
        (vec![half_face], Some(half_face)),
        (vec![just_in], Some(just_in)),
        (vec![thin, just_out, just_in], Some(just_in)),
    ] {
        let run = jar_run(&[(NOT_SEEN, items.clone(), None)])?;
        let hint = run.first().and_then(|r| r.2);
        if hint != want {
            return Err(format!("{items:?}: hint {hint:?}, want {want:?}"));
        }
    }
    let far = blob(0.48, 0.30, 0.072, 0.068, 0.155);
    for reason in [NOT_SEEN, LYING] {
        let run = jar_run(&[(reason, vec![WALL, far], Some(1)), (reason, vec![WALL, far], Some(1))])?;
        let hint = run.last().and_then(|r| r.2);
        if hint != Some(far) {
            return Err(format!("{reason}: the routine's own target {hint:?}"));
        }
    }
    Ok(())
}
