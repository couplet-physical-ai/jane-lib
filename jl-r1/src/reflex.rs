//! The round-1 recovery code (run after the back-off, before the next attempt) and its candidate filters.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use jl_core::{Arm, Report, RoutineResult, StationId, Yaw};

use crate::transfer::{
    CandidateFilters, CollisionSpec, Detection, DynamicSpec, GraspCandidate, IgnoreEnv, Kept, Station, TransferRoutine,
};
use serde_json::{Value, json};

use crate::balls::{dist2, find_balls};
use crate::{ApproachStep, Config, lock};

/// Half-width of the yaw window excluded round every failed approach yaw.
const YAW_WINDOW_DEG: f64 = 50.0;
/// Preferred pre-grasp clearance to the lab map (m): the margin 8 mm + the sag's 3-4 mm.
const CLEAR_ROOMY: f64 = 0.012;
/// Searched band round the dish square for a moved / dropped object (m).
const SEARCH_EXTRA: f64 = 0.13;
/// Pre-grasp height above the grasp after a blocked descent (m; the routine's own: 7 cm).
const LOW_PRE: f64 = 0.035;
const PICK: &str = "pick";
const PLACE: &str = "place";
const TOP: &str = jl_core::CameraId::TOP;

fn pick() -> StationId {
    StationId::new(PICK)
}

fn place() -> StationId {
    StationId::new(PLACE)
}

const fn yaw_window() -> f64 {
    YAW_WINDOW_DEG.to_radians()
}

/// Rounds to `nd` decimals for the report (half to even on the binary value).
fn rnd(x: f64, nd: i32) -> f64 {
    let s = 10_f64.powi(nd);
    (x * s).round_ties_even() / s
}

fn arm_json(a: Option<Arm>) -> Value {
    a.map_or(Value::Null, |a| Value::String(a.as_str().to_owned()))
}

/// What the failed approach left in the routine's notes and encoders.
#[derive(Debug, Clone, Default)]
pub(crate) struct ApproachFacts {
    side: Option<Arm>,
    ball: Option<[f64; 3]>,
    shift: (f64, f64),
    clearance: Option<BTreeMap<String, f64>>,
}

/// Notes since the last `plan_task` (all notes when there is none).
fn since_plan<R: TransferRoutine>(routine: &R) -> RoutineResult<Vec<jl_core::Note>> {
    let ev = routine.notes()?;
    let k0 = ev.iter().rposition(|e| e.event == "plan_task").unwrap_or(0);
    Ok(ev.into_iter().skip(k0).collect())
}

fn floats(v: &Value) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(Value::as_f64).collect()
}

impl ApproachFacts {
    /// From the routine's own notes since its last plan: the object it aimed at and the wrist camera's measured
    /// pre-grasp side-step; and the arm's clearance to the lab map where it stopped.
    pub(crate) fn read<R: TransferRoutine>(routine: &mut R, side: Option<Arm>) -> Self {
        let mut out = Self {
            side,
            ..Self::default()
        };
        if let Ok(ev) = since_plan(routine) {
            for e in ev {
                if (e.event == "plan_task" || e.event == "refine_pick") && e.truthy("ball") {
                    match e.field("ball").and_then(floats).as_deref() {
                        Some(&[x, y, z]) => out.ball = Some([x, y, z]),
                        Some(_) | None => break,
                    }
                }
                if e.event == "recentre" && e.text("label") == Some("pre-grasp") && e.truthy("seen") {
                    let sh = e.field("shift_mm").filter(|v| jl_core::obs::truthy(v)).and_then(floats);
                    match sh.as_deref() {
                        Some(&[a, b, ..]) => out.shift = (1e-3 * a, 1e-3 * b),
                        None => out.shift = (0.0, 0.0),
                        Some(_) => break,
                    }
                }
            }
        }
        if let Some(arm) = side
            && let Ok(q) = routine.joints(arm)
            && let Ok(r) = routine.object_radius()
        {
            let col = CollisionSpec {
                avoid_objects: false,
                finger_opening: r + 0.010,
                ignore_env: IgnoreEnv::Fingers,
                dynamic: DynamicSpec::Inherit,
            };
            if let Ok(t) = routine.clearance(arm, &q, &col) {
                out.clearance = Some(t.into_iter().map(|(k, v)| (k, rnd(v, 4))).collect());
            }
        }
        out
    }
}

/// The failed attempt planned a pre-grasp (from the routine's notes since its last plan).
pub(crate) fn approached<R: TransferRoutine>(routine: &R) -> bool {
    since_plan(routine).is_ok_and(|ev| {
        ev.iter()
            .any(|e| e.event == "plan" && e.text("label") == Some("pre-grasp"))
    })
}

/// The arm's tool yaw now.
pub(crate) fn tcp_yaw<R: TransferRoutine>(routine: &mut R, side: Option<Arm>) -> Option<Yaw> {
    let arm = side?;
    let q = routine.joints(arm).ok()?;
    routine.tcp_transform(arm, &q).ok().map(|t| t.yaw())
}

/// The library's run state, shared by the decisions, their recovery code and the candidate filters.
#[derive(Debug, Default)]
pub(crate) struct State {
    pub(crate) fail_side: Option<Arm>,
    avoid_side: Option<Arm>,
    /// Wide-window exclusions per arm.
    pub(crate) bad_yaws: Vec<(Arm, Yaw)>,
    /// The arm the routine is picking / planning with right now.
    cur_side: Option<Arm>,
    /// Arm -> grasp yaws whose approach passed the sag-aware pre-check.
    allowed: BTreeMap<Arm, Vec<Yaw>>,
    /// Arm -> pre-grasp height for the next attempts.
    low_pre: BTreeMap<Arm, f64>,
    pub(crate) last_fail: ApproachFacts,
    /// Located object (world) for the pick filter.
    target: Option<[f64; 3]>,
    /// The routine's own pick station before any widening.
    stn0: Option<Station>,
    installed: bool,
    precheck: bool,
    wide_off: bool,
    /// The routine's object model before any adoption: (radius, mass).
    r0: Option<(f64, f64)>,
    /// Pre-check clearance per feasible yaw (deg -> mm), for the report.
    clear_deg: Option<Value>,
    notes: Vec<Report>,
}

/// The candidate filters (installed once per run on the routine instance).
struct Filters {
    state: Arc<Mutex<State>>,
    enumerate_arms: bool,
}

fn install<R: TransferRoutine + 'static>(state: &Arc<Mutex<State>>, cfg: &Config, routine: &mut R) {
    {
        let mut st = lock(state);
        if st.installed {
            return;
        }
        st.installed = true;
    }
    let f: Arc<dyn CandidateFilters<R>> = Arc::new(Filters {
        state: Arc::clone(state),
        enumerate_arms: cfg.enumerate_arms,
    });
    if let Err(e) = routine.install_filters(f) {
        routine.warn(&format!("r1 install filters: {e}"));
    }
}

/// Planning only: does `side` reach a grasp of the choice's object from which its place spot has a release plan?
/// Grasp IK solutions for up to `n_grasp` yaws are each tried as the place plan's start.
fn side_ok<R: TransferRoutine>(
    state: &Mutex<State>,
    routine: &mut R,
    side: Arm,
    choice: &R::ArmChoice,
    n_grasp: u32,
) -> RoutineResult<bool> {
    let q0 = routine.joints(side)?;
    let col = CollisionSpec {
        avoid_objects: false,
        finger_opening: routine.object_radius()? + 0.010,
        ignore_env: IgnoreEnv::Fingers,
        dynamic: DynamicSpec::Inherit,
    };
    let center = routine.choice_target(choice)?;
    lock(state).cur_side = Some(side);
    let cands = routine.grasp_candidates(center);
    lock(state).cur_side = None;
    let mut n = 0_u32;
    for c in cands? {
        let Some(qg) = routine.ik(side, &c.pose, &q0, &col)? else {
            continue;
        };
        n = n.saturating_add(1);
        if routine.place_plan_exists(side, choice, &qg)? {
            return Ok(true);
        }
        if n >= n_grasp {
            break;
        }
    }
    Ok(false)
}

fn note<R: TransferRoutine>(routine: &mut R, why: &str, side: Arm) -> RoutineResult<()> {
    let mut m = serde_json::Map::new();
    m.insert("why".to_owned(), Value::String(why.to_owned()));
    m.insert("side".to_owned(), Value::String(side.as_str().to_owned()));
    routine.note("r1_arm", m)
}

impl<R: TransferRoutine> CandidateFilters<R> for Filters {
    fn pick_begin(&self, arm: Option<Arm>) {
        lock(&self.state).cur_side = arm;
    }

    fn pick_end(&self) {
        lock(&self.state).cur_side = None;
    }

    fn choose_arm(&self, routine: &mut R, chosen: Option<Arm>, choice: &R::ArmChoice) -> Option<Arm> {
        let avoid = lock(&self.state).avoid_side;
        let res: RoutineResult<Option<Arm>> = (|| {
            if let (Some(a), Some(c)) = (avoid, chosen)
                && a == c
            {
                let other = c.other();
                if side_ok(&self.state, routine, other, choice, 3)? {
                    note(routine, "avoid the arm whose approach failed", other)?;
                    return Ok(Some(other));
                }
            }
            if chosen.is_none() && self.enumerate_arms {
                for sd in Arm::BOTH {
                    if side_ok(&self.state, routine, sd, choice, 3)? {
                        note(routine, "enumerated grasp starts", sd)?;
                        return Ok(Some(sd));
                    }
                }
            }
            Ok(chosen)
        })();
        res.unwrap_or_else(|e| {
            routine.warn(&format!("r1 choose_arm: {e}"));
            chosen
        })
    }

    fn grasp_candidates(&self, routine: &mut R, cands: &[GraspCandidate<R::Pose>]) -> Option<Vec<Kept<R::Pose>>> {
        let (side, low, ok, bad) = {
            let st = lock(&self.state);
            let side = st.cur_side?;
            if st.precheck {
                return None;
            }
            let bad: Vec<Yaw> = if st.wide_off {
                Vec::new()
            } else {
                st.bad_yaws
                    .iter()
                    .filter(|(s, _)| *s == side)
                    .map(|(_, y)| *y)
                    .collect()
            };
            (
                side,
                st.low_pre.get(&side).copied(),
                st.allowed.get(&side).cloned().unwrap_or_default(),
                bad,
            )
        };
        let _ = side; // the filter applies to the arm the routine is picking / planning with
        let mut c: Vec<Kept<R::Pose>> = (0..cands.len()).map(|index| Kept { index, pose: None }).collect();
        let changed = if let Some(h) = low {
            let mut low_c = Vec::with_capacity(cands.len());
            for (index, g) in cands.iter().enumerate() {
                match routine.with_pre_height(&g.pose, h) {
                    Ok(p) => low_c.push(Kept { index, pose: Some(p) }),
                    Err(e) => {
                        // a filter error is the routine's own candidates
                        routine.warn(&format!("r1 grasp filter: {e}"));
                        return None;
                    }
                }
            }
            c = low_c;
            true
        } else {
            false
        };
        let yaw = |k: &Kept<R::Pose>| cands.get(k.index).map(|g| g.yaw);
        if !ok.is_empty() {
            let keep: Vec<Kept<R::Pose>> = c
                .iter()
                .filter(|k| yaw(k).is_some_and(|y| ok.iter().any(|a| y.dist(*a) < 1.0_f64.to_radians())))
                .cloned()
                .collect();
            if !keep.is_empty() {
                return Some(keep);
            }
        }
        if bad.is_empty() {
            return changed.then_some(c);
        }
        let keep: Vec<Kept<R::Pose>> = c
            .iter()
            .filter(|k| yaw(k).is_some_and(|y| bad.iter().all(|b| y.dist(*b) > yaw_window())))
            .cloned()
            .collect();
        if keep.is_empty() {
            changed.then_some(c)
        } else {
            Some(keep)
        }
    }

    fn observe(&self, routine: &mut R, found: &[Detection]) -> Option<Vec<usize>> {
        let (s0, target) = {
            let st = lock(&self.state);
            (st.stn0?, st.target?)
        };
        let plc = match routine.station(&place()) {
            Ok(p) => p,
            Err(e) => {
                routine.warn(&format!("r1 observe filter: {e}"));
                return None;
            }
        };
        let [s0x, s0y] = s0.center_xy;
        let [tx, ty, _] = target;
        let keep = found
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                if b.station.as_ref().map(StationId::as_str) != Some(PICK) {
                    return true;
                }
                let [cx, cy, _] = b.center;
                if let Some(p) = plc {
                    let [px, py] = p.center_xy;
                    if (cx - px).abs().max((cy - py).abs()) < p.half_size + 0.02 {
                        return false;
                    }
                }
                if (cx - s0x).abs().max((cy - s0y).abs()) < s0.half_size {
                    return true;
                }
                dist2([cx - tx, cy - ty]) < 0.03
            })
            .map(|(i, _)| i)
            .collect();
        Some(keep)
    }
}

/// The approach reflex (after the back-off, before the next attempt).
pub(crate) fn run_approach<R: TransferRoutine + 'static>(
    state: &Arc<Mutex<State>>,
    cfg: &Config,
    routine: &mut R,
    n: u32,
) -> Report {
    install(state, cfg, routine);
    let step = cfg.approach_step(n);
    let (fail_side, bad_deg, lf) = {
        let st = lock(state);
        let bad: Vec<Value> = st
            .bad_yaws
            .iter()
            .map(|(s, y)| json!([s.as_str(), rnd(y.degrees(), 1)]))
            .collect();
        (st.fail_side, bad, st.last_fail.clone())
    };
    let mut out = serde_json::Map::new();
    out.insert("approach_step".to_owned(), json!(step.as_str()));
    out.insert("fail_side".to_owned(), arm_json(fail_side));
    out.insert("bad_yaws_deg".to_owned(), Value::Array(bad_deg));
    let side = lf.side.or(fail_side);
    match (&step, side, lf.ball) {
        (ApproachStep::Precheck, Some(side), Some(ball)) => {
            let ok = feasible_yaws(state, routine, side, ball, lf.shift);
            let ok = match ok {
                Ok(v) => Some(v),
                Err(e) => {
                    out.insert("precheck_error".to_owned(), json!(e.text()));
                    None
                }
            };
            out.insert(
                "shift_mm".to_owned(),
                json!([rnd(1e3 * lf.shift.0, 1), rnd(1e3 * lf.shift.1, 1)]),
            );
            out.insert(
                "feasible_deg".to_owned(),
                ok.as_ref().map_or(Value::Null, |v| {
                    json!(v.iter().map(|(y, _)| rnd(y.degrees(), 1)).collect::<Vec<_>>())
                }),
            );
            out.insert(
                "clear_mm".to_owned(),
                lock(state).clear_deg.clone().unwrap_or(Value::Null),
            );
            let mut allowed: Vec<Yaw> = Vec::new();
            if let Some(ok) = ok.filter(|v| !v.is_empty()) {
                // the pre-check is optimistic near a failed yaw: keep only feasible yaws outside +-50 deg of every yaw
                // that failed on this arm, then prefer roomy ones
                let failed: Vec<Yaw> = lock(state)
                    .bad_yaws
                    .iter()
                    .filter(|(s, _)| *s == side)
                    .map(|(_, y)| *y)
                    .collect();
                let wide: Vec<(Yaw, f64)> = ok
                    .iter()
                    .filter(|(y, _)| failed.iter().all(|b| y.dist(*b) > yaw_window()))
                    .copied()
                    .collect();
                let ok = if wide.is_empty() { ok } else { wide };
                let roomy: Vec<(Yaw, f64)> = ok.iter().filter(|(_, c)| *c >= CLEAR_ROOMY).copied().collect();
                allowed = (if roomy.is_empty() { ok } else { roomy })
                    .into_iter()
                    .map(|(y, _)| y)
                    .collect();
                out.insert(
                    "allowed_deg".to_owned(),
                    json!(allowed.iter().map(|y| rnd(y.degrees(), 1)).collect::<Vec<_>>()),
                );
            }
            let mut st = lock(state);
            if allowed.is_empty() {
                // no approach of this arm carries the correction (or the check failed): the other arm if it reaches
                st.allowed.remove(&side);
                st.avoid_side = Some(side);
            } else {
                st.allowed.insert(side, allowed);
                st.avoid_side = None;
            }
        }
        (ApproachStep::LowPre | ApproachStep::LowPreWide, Some(side), _) => {
            {
                let mut st = lock(state);
                st.low_pre.insert(side, LOW_PRE);
                st.avoid_side = None;
                st.wide_off = step == ApproachStep::LowPre;
            }
            out.insert("low_pre_m".to_owned(), json!(LOW_PRE));
        }
        (ApproachStep::OtherArm, _, _) => lock(state).avoid_side = fail_side,
        (ApproachStep::WideYaw, _, _) => lock(state).avoid_side = None,
        (ApproachStep::Precheck | ApproachStep::LowPre | ApproachStep::LowPreWide | ApproachStep::Unknown(_), _, _) => {
        }
    }
    out.insert("clearance".to_owned(), lf.clearance.map_or(Value::Null, |c| json!(c)));
    let report = Value::Object(out);
    lock(state).notes.push(report.clone());
    report
}

/// Planning only (no motion): the grasp yaws whose whole approach passes the routine's own checks WITH the measured
/// sag correction: grasp IK, pre-grasp IK (7 cm up), then the straight descent from where the soft arm really stops
/// (pre-grasp minus the side-step) to the corrected hover (2 cm up) and on to the corrected grasp.
fn feasible_yaws<R: TransferRoutine>(
    state: &Mutex<State>,
    routine: &mut R,
    side: Arm,
    ball: [f64; 3],
    shift: (f64, f64),
) -> RoutineResult<Vec<(Yaw, f64)>> {
    let q0 = routine.joints(side)?;
    let r = routine.object_radius()?;
    let open_q = routine.gripper_max_opening()?.min(r + 0.010);
    let ck_open = CollisionSpec {
        avoid_objects: false,
        finger_opening: open_q,
        ignore_env: IgnoreEnv::Inherit,
        dynamic: DynamicSpec::Spheres(vec![(ball, r + 0.001)]),
    };
    let ck_g = CollisionSpec {
        ignore_env: IgnoreEnv::Fingers,
        dynamic: DynamicSpec::Remove,
        ..ck_open.clone()
    };
    let (sx, sy) = shift;
    let hm = routine.scene_height_map(&pick())?;
    let floor = match &hm {
        Some(_) => Some(routine.scene_floor_z(&pick())?.unwrap_or(ball[2] - r)),
        None => None,
    };
    lock(state).precheck = true;
    let cands = routine.grasp_candidates(ball);
    lock(state).precheck = false;
    let mut ok = Vec::new();
    for c in cands? {
        if let (Some(hm), Some(floor)) = (&hm, floor) {
            let tip = routine.tip_clearance()?;
            if routine.finger_top([ball[0], ball[1]], c.yaw, open_q, hm)? > floor + tip - 0.0015 {
                continue;
            }
        }
        let Some(q_g) = routine.ik(side, &c.pose, &q0, &ck_g)? else {
            continue;
        };
        let pre = routine.translated(&c.pose, [0.0, 0.0, 0.07])?;
        let Some(q_pre) = routine.ik(side, &pre, &q_g, &ck_open)? else {
            continue;
        };
        let stop = routine.translated(&pre, [-sx, -sy, -0.004])?;
        let q_s = routine.ik(side, &stop, &q_pre, &ck_g)?.unwrap_or_else(|| q_pre.clone());
        let hover = routine.translated(&c.pose, [sx, sy, 0.02])?;
        let Some(path) = routine.cartesian(side, &q_s, &hover, 0.004, &ck_g)? else {
            continue;
        };
        let Some(last) = path.last() else { continue };
        let grasp = routine.translated(&c.pose, [sx, sy, 0.0])?;
        if routine.cartesian(side, last, &grasp, 0.004, &ck_g)?.is_none() {
            continue;
        }
        // clearance to the lab map (fingers exempt) at the planned pre-grasp and at the sagged start: the real arm
        // stopped 2-3 mm closer than planned
        let env = |t: RoutineResult<BTreeMap<String, f64>>| t.ok().and_then(|m| m.get("env").copied());
        let c_pre = env(routine.clearance(side, &q_pre, &ck_g));
        let c_s = env(routine.clearance(side, &q_s, &ck_g));
        let (c_pre, c_s) = match (c_pre, c_s) {
            (Some(a), Some(b)) => (a, b),
            (Some(_) | None, _) => (1.0, 1.0),
        };
        ok.push((c.yaw, c_pre.min(c_s)));
    }
    let failed: Vec<Yaw> = lock(state)
        .bad_yaws
        .iter()
        .filter(|(s, _)| *s == side)
        .map(|(_, y)| *y)
        .collect();
    let ok: Vec<(Yaw, f64)> = ok
        .into_iter()
        .filter(|(y, _)| failed.iter().all(|b| y.dist(*b) > 10.0_f64.to_radians()))
        .collect();
    let mut clear = serde_json::Map::new();
    for (y, c) in &ok {
        clear.insert(format!("{:?}", rnd(y.degrees(), 1)), json!(rnd(1e3 * c, 1)));
    }
    lock(state).clear_deg = Some(Value::Object(clear));
    Ok(ok)
}

/// The no-arm reflex: re-perceive (and adapt), then a planning-only reach diagnosis for the log.
pub(crate) fn run_no_arm<R: TransferRoutine + 'static>(
    state: &Arc<Mutex<State>>,
    cfg: &Config,
    routine: &mut R,
) -> Report {
    install(state, cfg, routine);
    let mut out = serde_json::Map::new();
    out.insert("enumerate".to_owned(), json!(cfg.enumerate_arms));
    match search(state, routine, true) {
        Ok(s) => {
            let ball = s.get("ball").and_then(floats);
            out.insert("search".to_owned(), Value::Object(s));
            if let Some(&[x, y, z]) = ball.as_deref() {
                match reach_diag(state, routine, [x, y, z]) {
                    Ok(d) => {
                        out.insert("reach".to_owned(), d);
                    }
                    Err(e) => {
                        out.insert("reach_error".to_owned(), json!(e.text()));
                    }
                }
            }
        }
        Err(e) => {
            out.insert("search_error".to_owned(), json!(e.text()));
        }
    }
    Value::Object(out)
}

/// Planning-only evidence for the log: per arm, how many grasp yaws solve kinematically, collision-free without the
/// lab map, and collision-free with it (fingers exempt, as the routine checks).
fn reach_diag<R: TransferRoutine>(state: &Mutex<State>, routine: &mut R, ball: [f64; 3]) -> RoutineResult<Value> {
    lock(state).precheck = true;
    let cands = routine.grasp_candidates(ball);
    lock(state).precheck = false;
    let cands = cands?;
    let r = routine.object_radius()?;
    let mut out = serde_json::Map::new();
    for side in Arm::BOTH {
        let q0 = routine.joints(side)?;
        let base = CollisionSpec {
            avoid_objects: false,
            finger_opening: r + 0.010,
            ignore_env: IgnoreEnv::Fingers,
            dynamic: DynamicSpec::Inherit,
        };
        let all = CollisionSpec {
            ignore_env: IgnoreEnv::All,
            ..base.clone()
        };
        let (mut n_kin, mut n_noenv, mut n_env) = (0_u32, 0_u32, 0_u32);
        for c in &cands {
            if routine.ik(side, &c.pose, &q0, &base)?.is_some() {
                n_env = n_env.saturating_add(1);
                n_noenv = n_noenv.saturating_add(1);
                n_kin = n_kin.saturating_add(1);
                continue;
            }
            if routine.ik(side, &c.pose, &q0, &all)?.is_some() {
                n_noenv = n_noenv.saturating_add(1);
                n_kin = n_kin.saturating_add(1);
                continue;
            }
            let mut reach = false;
            for d in [0.0, 0.5, -0.5] {
                if routine.reaches(side, &c.pose, &q0.offset(d))? {
                    reach = true;
                    break;
                }
            }
            if reach {
                n_kin = n_kin.saturating_add(1);
            }
        }
        out.insert(
            side.as_str().to_owned(),
            json!({"kinematic": n_kin, "free_no_map": n_noenv, "free": n_env, "of": cands.len()}),
        );
    }
    Ok(Value::Object(out))
}

/// The search reflex.
pub(crate) fn run_search<R: TransferRoutine + 'static>(
    state: &Arc<Mutex<State>>,
    cfg: &Config,
    routine: &mut R,
    why: &str,
) -> Report {
    install(state, cfg, routine);
    let mut out = serde_json::Map::new();
    out.insert("why".to_owned(), json!(why));
    match search(state, routine, true) {
        Ok(s) => out.extend(s),
        Err(e) => {
            routine.warn(&format!("r1 search failed: {e}"));
            out.insert("error".to_owned(), json!(e.text()));
        }
    }
    Value::Object(out)
}

/// `m * k^3` with the routine's own power function.
#[expect(
    clippy::suboptimal_flops,
    reason = "the routine's float power (pow(k, 3.0)), not repeated multiplication"
)]
fn cubed_mass(m: f64, k: f64) -> f64 {
    m * k.powf(3.0)
}

fn max_abs2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let [ax, ay] = a;
    let [bx, by] = b;
    (ax - bx).abs().max((ay - by).abs())
}

/// Radius: the routine's detector fits spheres of its configured radius only; an object in the dish that the
/// routine's own radius did not propose, more than 2 mm off it, is adopted (mass scaled by volume).
fn adopt_radius<R: TransferRoutine>(
    state: &Mutex<State>,
    routine: &mut R,
    b: &crate::balls::Ball,
    c0: [f64; 2],
    half: f64,
    r_routine: f64,
    out: &mut serde_json::Map<String, Value>,
) -> RoutineResult<()> {
    let [bx, by, _] = b.center;
    let inside = max_abs2([bx, by], c0) < half;
    let r_first = lock(state).r0.map_or(r_routine, |(r, _)| r);
    let own_r = b.rks.iter().any(|rk| (rk - r_first).abs() <= 0.0011);
    out.insert("inside_dish".to_owned(), json!(inside));
    if inside && !own_r && (b.r - r_routine).abs() > 0.002 {
        let r_new = (b.r * 2000.0).round_ties_even() / 2000.0; // 0.5 mm
        let r0 = lock(state).r0;
        let (r_old, m_old) = if let Some(v) = r0 {
            v
        } else {
            let v = (r_routine, routine.object_mass()?);
            lock(state).r0 = Some(v);
            v
        };
        routine.set_object(r_new, cubed_mass(m_old, r_new / r_old))?;
        out.insert("adopt_r_mm".to_owned(), json!(rnd(1e3 * r_new, 1)));
    }
    Ok(())
}

/// Pole camera, the routine's perception: find the object (any radius 7-17 mm) in the dish or on the bench round
/// it; adopt its radius when it differs from the routine's; widen the pick search to cover it.
fn search<R: TransferRoutine>(
    state: &Mutex<State>,
    routine: &mut R,
    adapt: bool,
) -> RoutineResult<serde_json::Map<String, Value>> {
    let stn0 = lock(state).stn0;
    let s0 = if let Some(s) = stn0 {
        s
    } else {
        let s = match routine.search_region()? {
            Some(w) => w,
            None => routine
                .station(&pick())?
                .ok_or_else(|| jl_core::RoutineError::Raised("KeyError('pick')".to_owned()))?,
        };
        lock(state).stn0 = Some(s);
        s
    };
    let pts = routine.look(TOP)?;
    let c0 = s0.center_xy;
    let [c0x, c0y] = c0;
    let half = s0.half_size + SEARCH_EXTRA;
    let sp = pts.filter(|&[x, y, z]| {
        (x - c0x).abs() < half + 0.02 && (y - c0y).abs() < half + 0.02 && (z - s0.surface_z).abs() < 0.08
    });
    let mut pl = if sp.len() > 100 {
        routine.fit_plane(&sp.filter(|&[_, _, z]| (z - s0.surface_z).abs() < 0.03), 0)?
    } else {
        None
    };
    if pl.is_none() {
        pl = routine.scene_plane(&pick())?;
    }
    let plc = routine.station(&place())?;
    let excl: Vec<([f64; 2], f64)> = plc.map(|p| (p.center_xy, p.half_size + 0.03)).into_iter().collect();
    let balls = find_balls(routine, &sp, pl.as_ref(), c0, half, &excl)?;
    let r_routine = routine.object_radius()?;
    let mut out = serde_json::Map::new();
    out.insert(
        "found".to_owned(),
        json!(
            balls
                .iter()
                .take(4)
                .map(|b| {
                    let [x, y, z] = b.center;
                    json!([rnd(x, 4), rnd(y, 4), rnd(z, 4), rnd(1e3 * b.r, 1), b.votes])
                })
                .collect::<Vec<_>>()
        ),
    );
    out.insert("r_routine_mm".to_owned(), json!(rnd(1e3 * r_routine, 1)));
    if balls.is_empty() {
        return Ok(out);
    }
    // the object: one in the dish first (nearest the dish centre), else the nearest on the bench
    let key = |b: &crate::balls::Ball| {
        let [x, y, _] = b.center;
        let inside = max_abs2([x, y], c0) < s0.half_size;
        (u8::from(!inside), dist2([x - c0x, y - c0y]))
    };
    let voted: Vec<&crate::balls::Ball> = balls.iter().filter(|b| b.votes >= 2).collect();
    let cand: Vec<&crate::balls::Ball> = if voted.is_empty() {
        balls.iter().collect()
    } else {
        voted
    };
    let Some(b) = cand.into_iter().min_by(|a, b| {
        let (ka, kb) = (key(a), key(b));
        ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
    }) else {
        return Ok(out);
    };
    let [bx, by, bz] = b.center;
    out.insert("ball".to_owned(), json!([rnd(bx, 4), rnd(by, 4), rnd(bz, 4)]));
    out.insert("r_mm".to_owned(), json!(rnd(1e3 * b.r, 1)));
    if !adapt {
        return Ok(out);
    }
    adopt_radius(state, routine, b, c0, s0.half_size, r_routine, &mut out)?;
    // where: outside the routine's pick square -> widen it to cover the object (+3 cm), keep the dish square for the
    // filter; the supervisor's table-level filter is replaced by this one
    let need = max_abs2([bx, by], c0) + 0.03;
    lock(state).target = Some(b.center);
    let cur = routine
        .station(&pick())?
        .ok_or_else(|| jl_core::RoutineError::Raised("KeyError('pick')".to_owned()))?;
    if need > cur.half_size {
        routine.set_station_half(&pick(), need)?;
        out.insert("widen_m".to_owned(), json!(rnd(need, 3)));
    }
    routine.set_search_region(&pick(), &place())?;
    Ok(out)
}
