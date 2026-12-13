//! `jl-r1`: the faithful port of the round-1 library (P4a), making the same decisions as its Python original.
//!
//! - monitor / hold: the hand checker (`jl_skills::checker`) on the top frame; confident outside `[0.05, 0.5)`.
//! - accept: the centring check's measured offset (`still N mm`): <= 4 mm go on, >= 6 mm stop, between: unsure.
//! - decide (P4a only; any other procedure gets no answer): the routine's failure text -> a cluster
//!   ([`cluster::cluster`], the one string adapter) -> a reflex: retry with recovery code (other arm, yaw-window
//!   exclusions and a sag-aware approach pre-check, re-perceive and adopt the measured object, enumerate grasp
//!   starts for the arm choice) or give up after the counted retries that never recovered.
//! - `default_decide`: retry (giving up never succeeds).
//!
//! Recovery code only plans, looks and changes the routine's parameters and candidate filters for the next attempt.
#![forbid(unsafe_code)]

pub mod balls;
pub mod cluster;
mod reflex;
pub mod transfer;

pub use transfer::{
    CandidateFilters, CollisionSpec, Detection, DynamicSpec, GraspCandidate, IgnoreEnv, Kept, SphereHit, SphereSearch,
    Station, TransferRoutine,
};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

pub use jl_core;
use jl_core::bounded::{Counter, Limit, Tally};
use jl_core::{
    AcceptAnswer, AcceptQuery, Arm, Confidence, Decision, DecisionPoint, ErrorKind, GiveUpDecision, HookResult,
    Library, LibraryError, MonitorAnswer, MonitorProbs, Observation, Prob, ReflexId, RetryKind, RuleId,
};
use jl_skills::checker::HandChecker;
use regex::Regex;

use cluster::{Cluster, cluster};
use reflex::{ApproachFacts, State};

/// The procedure this library decides for: the P4a task module's id (jl-tasks spells every procedure id, so this
/// library's gate follows the task modules, as the generic library's does).
pub use jl_task_p4a::TASK;

/// The procedure gate: whether this library decides for `task`.
///
/// Only [`TASK`]; any other procedure, or none, gets no decision. A package that serves other procedures with another
/// library dispatches on this same test.
#[must_use]
pub fn decides_for(task: Option<&str>) -> bool {
    task == Some(TASK)
}
/// Centring offset at or below which the check goes on (mm).
pub const ACCEPT_GO_MM: f64 = 4.0;
/// Centring offset at or above which the check stops (mm).
pub const ACCEPT_STOP_MM: f64 = 6.0;
const CHECKS: [&str; 2] = ["T1.recentre_iterate", "B.recentre_iterate"];

/// One step of the approach recovery plan (`crystal.r1_approach`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApproachStep {
    /// The sag-aware approach pre-check (the default).
    Precheck,
    /// A lower pre-grasp, keeping only the routine's own narrow yaw exclusion.
    LowPre,
    /// A lower pre-grasp with the wide yaw exclusion.
    LowPreWide,
    /// The other arm.
    OtherArm,
    /// The wide yaw exclusion only.
    WideYaw,
    /// A name this library does not know (recorded, no change).
    Unknown(String),
}

impl ApproachStep {
    fn parse(s: &str) -> Self {
        match s {
            "precheck" => Self::Precheck,
            "low_pre" => Self::LowPre,
            "low_pre_wide" => Self::LowPreWide,
            "other_arm" => Self::OtherArm,
            "wide_yaw" => Self::WideYaw,
            other => Self::Unknown(other.to_owned()),
        }
    }

    /// The configured name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Precheck => "precheck",
            Self::LowPre => "low_pre",
            Self::LowPreWide => "low_pre_wide",
            Self::OtherArm => "other_arm",
            Self::WideYaw => "wide_yaw",
            Self::Unknown(s) => s,
        }
    }
}

/// The library's configuration (from the supervisor's `crystal` config).
#[derive(Debug, Clone)]
pub struct Config {
    /// The approach recovery plan, one step per approach failure (the last repeats).
    pub approach_plan: Vec<ApproachStep>,
    /// Enumerate grasp starts when the routine's arm choice finds no arm.
    pub enumerate_arms: bool,
}

impl Config {
    /// From the `crystal` config: `r1_approach` (list of names, default `["precheck"]`), `r1_enumerate` (default
    /// true; any value's truth as the supervisor's language reads it).
    #[must_use]
    pub fn from_ccfg(cfg: &serde_json::Map<String, serde_json::Value>) -> Self {
        let plan: Vec<ApproachStep> = cfg
            .get("r1_approach")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|v| ApproachStep::parse(v.as_str().unwrap_or("")))
                    .collect()
            })
            .unwrap_or_default();
        let approach_plan = if plan.is_empty() {
            vec![ApproachStep::Precheck]
        } else {
            plan
        };
        let enumerate_arms = cfg.get("r1_enumerate").is_none_or(jl_core::obs::truthy);
        Self {
            approach_plan,
            enumerate_arms,
        }
    }

    /// The plan step for the `n`-th approach failure (1-based; the last step repeats).
    #[must_use]
    pub fn approach_step(&self, n: u32) -> ApproachStep {
        let len = self.approach_plan.len();
        let i = usize::try_from(n).unwrap_or(usize::MAX).min(len).saturating_sub(1);
        self.approach_plan.get(i).cloned().unwrap_or(ApproachStep::WideYaw)
    }
}

/// The hand checkers loaded in this process, by models directory (loaded once, shared by every library instance).
static CHECKERS: LazyLock<Mutex<HashMap<PathBuf, Arc<HandChecker>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn checker(models: &Path) -> Result<Arc<HandChecker>, LibraryError> {
    let mut g = CHECKERS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(c) = g.get(models) {
        return Ok(Arc::clone(c));
    }
    let c = Arc::new(HandChecker::load(models)?);
    g.insert(models.to_owned(), Arc::clone(&c));
    drop(g);
    Ok(c)
}

/// How the hand checker of a models directory answered so far (calls, reuse hits, forwards; loading it if needed).
///
/// # Errors
/// The checker does not load.
pub fn checker_stats(models: &Path) -> Result<jl_skills::checker::CheckerStats, LibraryError> {
    checker(models).map(|c| c.stats())
}

/// Where the hand checker of a models directory runs (loading it if needed): `gpu <name> ...` or `cpu, N threads
/// (gpu unavailable: <why>)`, for the run's log.
///
/// # Errors
/// The checker does not load.
pub fn checker_device(models: &Path) -> Result<String, LibraryError> {
    checker(models).map(|c| c.device())
}

/// What the decision counters allow.
#[derive(Debug, Default)]
struct Counts {
    approach: Counter,
    no_arm: Limit<2>,
    walls: Limit<3>,
}

/// The round-1 library.
#[derive(Debug)]
pub struct R1<R> {
    cfg: Arc<Config>,
    models: PathBuf,
    counts: Counts,
    state: Arc<Mutex<State>>,
    _routine: std::marker::PhantomData<fn(R)>,
}

pub(crate) fn lock(s: &Mutex<State>) -> MutexGuard<'_, State> {
    s.lock().unwrap_or_else(PoisonError::into_inner)
}

static STILL_MM: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"still ([0-9.]+) mm").ok());

impl<R: TransferRoutine + 'static> R1<R> {
    /// The library for one procedure run: the supervisor's `crystal` config and the package's `models/` directory
    /// (the hand checker loads on first use, like the original).
    ///
    /// # Errors
    /// Never at present (kept for loaders that check their files up front).
    pub fn new(cfg: &serde_json::Map<String, serde_json::Value>, models: &Path) -> Result<Self, LibraryError> {
        Ok(Self {
            cfg: Arc::new(Config::from_ccfg(cfg)),
            models: models.to_owned(),
            counts: Counts::default(),
            state: Arc::new(Mutex::new(State::default())),
            _routine: std::marker::PhantomData,
        })
    }

    fn approach(&mut self, side: Option<Arm>, routine: &mut R) -> Decision<R> {
        let n = self.counts.approach.bump();
        let facts = ApproachFacts::read(routine, side);
        let y = if reflex::approached(routine) {
            reflex::tcp_yaw(routine, side)
        } else {
            None
        };
        {
            let mut st = lock(&self.state);
            st.fail_side = side;
            st.last_fail = facts;
            if let (Some(y), Some(s)) = (y, side) {
                st.bad_yaws.push((s, y));
            }
        }
        let step = self.cfg.approach_step(n);
        let (state, cfg) = (Arc::clone(&self.state), Arc::clone(&self.cfg));
        Decision::retry(
            RetryKind::RetryStage,
            ReflexId::new(format!("r1:approach:{}", step.as_str())),
        )
        .run(move |r: &mut R| reflex::run_approach(&state, &cfg, r, n))
        .into()
    }

    fn search(&self, kind: RetryKind, k: Cluster, confidence: Confidence) -> Decision<R> {
        let (state, cfg) = (Arc::clone(&self.state), Arc::clone(&self.cfg));
        Decision::retry(
            kind,
            ReflexId::new(format!(
                "r1:{}:{}",
                k.as_str(),
                if k == Cluster::Walls { "relook" } else { "search" }
            )),
        )
        .confidence(confidence)
        .run(move |r: &mut R| reflex::run_search(&state, &cfg, r, k.as_str()))
        .into()
    }
}

fn hand_answer(c: &HandChecker, obs: &Observation<'_>) -> HookResult<(Prob, bool)> {
    let Some(top) = obs.frames.get(jl_core::CameraId::TOP) else {
        return Ok(None);
    };
    let p = c.p_hand(top)?;
    Ok(Some((p, c.band().is_confident(p))))
}

impl<R: TransferRoutine + 'static> Library<R> for R1<R> {
    fn version(&self) -> &'static str {
        "r1-rs"
    }

    fn monitor(&mut self, obs: &Observation<'_>) -> HookResult<MonitorAnswer> {
        let c = checker(&self.models)?;
        Ok(hand_answer(&c, obs)?.map(|(p, confident)| MonitorAnswer {
            probs: MonitorProbs::from_pause(p),
            hand: Some(p),
            confidence: Confidence::from_flag(confident),
        }))
    }

    fn hold(&mut self, obs: &Observation<'_>) -> HookResult<jl_core::HoldAnswer> {
        let c = checker(&self.models)?;
        Ok(hand_answer(&c, obs)?.map(|(p, confident)| jl_core::HoldAnswer {
            hand: Some(p),
            confidence: Confidence::from_flag(confident),
        }))
    }

    fn accept(&mut self, q: &AcceptQuery<'_>, _routine: &mut R) -> HookResult<AcceptAnswer<R>> {
        if !CHECKS.contains(&q.check.as_str()) {
            return Ok(None);
        }
        let re = STILL_MM
            .as_ref()
            .ok_or_else(|| LibraryError::new(ErrorKind::Input, "pattern"))?;
        let Some(m) = re.captures(&q.reason).and_then(|c| c.get(1)) else {
            return Ok(None);
        };
        let mm: f64 = m
            .as_str()
            .parse()
            .map_err(|e: std::num::ParseFloatError| LibraryError::new(ErrorKind::Input, e.to_string()))?;
        let ans = |go_on: bool, p: f64, confident: bool, rule: String| {
            Prob::new(p)
                .map_err(|e| LibraryError::new(ErrorKind::NonFinite, e.to_string()))
                .map(|p| AcceptAnswer::new(go_on, Some(p), Confidence::from_flag(confident), RuleId::new(rule)))
        };
        let a = if mm <= ACCEPT_GO_MM {
            ans(true, 0.85, true, format!("recentre<= {ACCEPT_GO_MM:.1}mm"))?
        } else if mm >= ACCEPT_STOP_MM {
            ans(false, 0.15, true, format!("recentre>= {ACCEPT_STOP_MM:.1}mm"))?
        } else {
            ans(true, 0.55, false, "recentre:uncertain".to_owned())?
        };
        Ok(Some(a))
    }

    fn decide(&mut self, p: &DecisionPoint<'_>, routine: &mut R) -> HookResult<Decision<R>> {
        if !decides_for(p.task.as_ref().map(jl_core::TaskId::as_str)) {
            return Ok(None);
        }
        let k = cluster(p.failure_text());
        let side = p.verdict.arm;
        let d = match k {
            Cluster::Approach => self.approach(side, routine),
            Cluster::NoBall => self.search(RetryKind::ReplanToObserved, k, Confidence::Confident),
            Cluster::Slip | Cluster::Place => self.search(RetryKind::Regrasp, k, Confidence::Confident),
            Cluster::Verify => self.search(RetryKind::RetryStage, k, Confidence::Confident),
            Cluster::NoArm => match self.counts.no_arm.bump() {
                // r0: 41 re-looks, 0 recovered; the arm-choice enumeration already ran once
                Tally::Reached(_) => GiveUpDecision::new(ReflexId::new("r1:no_arm:give_up")).unsure().into(),
                Tally::Within(_) => {
                    let (state, cfg) = (Arc::clone(&self.state), Arc::clone(&self.cfg));
                    Decision::retry(RetryKind::RetryStage, ReflexId::new("r1:no_arm:enumerate"))
                        .run(move |r: &mut R| reflex::run_no_arm(&state, &cfg, r))
                        .into()
                }
            },
            Cluster::Recentre => Decision::retry(RetryKind::RetryStage, ReflexId::new("r1:recentre:retry")).into(),
            Cluster::Walls => match self.counts.walls.bump() {
                // r0: 14 re-looks, 0 recovered
                Tally::Reached(_) => GiveUpDecision::new(ReflexId::new("r1:walls:give_up")).unsure().into(),
                Tally::Within(_) => self.search(RetryKind::RetryStage, k, Confidence::Unsure),
            },
            Cluster::NoSpot | Cluster::Other => return Ok(None),
        };
        Ok(Some(d))
    }

    fn default_decide(&mut self, _p: &DecisionPoint<'_>, _routine: &mut R) -> Decision<R> {
        // r0: a retry recovered 23/182 decisions, giving up never succeeds; the routine's own default is worse
        Decision::retry(RetryKind::RetryStage, ReflexId::new("default:retry")).into()
    }
}
