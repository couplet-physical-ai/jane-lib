//! The generic bench library: the five hooks the supervisor calls, for any pick-and-place routine.
//!
//! monitor / hold: a hand model on the top frame, through a bench-relative gate ([`Gate`]); a sure answer or none (an
//! unsure hand would hold the arm like a sure one when no slower layer is asked). accept: the task module's
//! inline-check rules, if any. decide: the failure adapter ([`crate::failures`]) -> the ladder planner
//! ([`crate::ladder`]) -> the recovery code ([`crate::recover`]), through the routine's bridge.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use jl_core::{
    AcceptAnswer, AcceptQuery, Arm, Confidence, Decision, DecisionPoint, Frame, HoldAnswer, HookResult, Library,
    LibraryError,
    MonitorAnswer, MonitorProbs, Note, Observation, Prob, ReflexId, RetryKind, Routine, RoutineFamily as Family,
    RoutineReply, RoutineRequest, RuleId,
};

use crate::failures::classify;
use crate::ladder::{Facts, HAND_RECENT_TICKS, Plan, Strategy, plan};
use crate::recover::{Shared, has_recovery, lock, recovery};
use crate::tasks::TaskModule;

/// The library's version string.
pub const VERSION: &str = "generic-rs-1";
/// The routine notes a decision reads.
pub const NOTE_EVENTS: [&str; 5] = ["plan_task", "plan", "linear", "plan_failed", "linear_failed"];
/// An attempt shorter than this (s) made no motion.
pub const INSTANT_S: f64 = 0.5;
/// A gated hand probability at or above this counts as a hand seen.
pub const HAND_GATE: f64 = 0.65;
/// Gate window (ticks).
pub const GATE_WINDOW: usize = 30;
/// Ticks before the gate subtracts anything.
pub const GATE_MIN_TICKS: usize = 5;
/// The gate's largest bias.
pub const GATE_B_MAX: f64 = 0.6;

/// P(a person's hand is in the work area) from a frame, before the gate, and the escalation band.
pub trait HandModel: Send {
    /// The raw probability.
    ///
    /// # Errors
    /// The model could not run on the frame.
    fn raw(&mut self, frame: &Frame<'_>) -> Result<f64, String>;
    /// The band inside which an answer is not confident (low, high).
    fn band(&self) -> (f64, f64);
}

/// The bench-relative gate: the running minimum `b` of the raw probability over the last [`GATE_WINDOW`] ticks (capped
/// at [`GATE_B_MAX`], once [`GATE_MIN_TICKS`] ticks are in); answers `(p - b) / (1 - b)`.
#[derive(Debug, Clone, Default)]
pub struct Gate {
    hist: VecDeque<f64>,
}

impl Gate {
    /// The gated probability of a raw one.
    pub fn apply(&mut self, p: f64) -> f64 {
        let b = if self.hist.len() >= GATE_MIN_TICKS {
            self.hist.iter().copied().fold(f64::INFINITY, f64::min).min(GATE_B_MAX)
        } else {
            0.0
        };
        if self.hist.len() >= GATE_WINDOW {
            self.hist.pop_front();
        }
        self.hist.push_back(p);
        ((p - b) / (1.0 - b)).clamp(0.0, 1.0)
    }
}

/// From the routine's notes since its last `plan_task`: the arm it moved last and whether it planned a pre-grasp.
#[must_use]
pub fn approach_facts(notes: &[Note]) -> (Option<Arm>, bool) {
    let k0 = notes.iter().rposition(|n| n.event == "plan_task").unwrap_or(0);
    let mut arm = None;
    let mut approached = false;
    for n in notes.iter().skip(k0) {
        if let Some(a) = n.text("side").and_then(|s| Arm::parse(s).ok()) {
            arm = Some(a);
        }
        if (n.event == "plan" || n.event == "plan_failed") && n.text("label").is_some_and(|l| l.contains("pre-grasp")) {
            approached = true;
        }
    }
    (arm, approached)
}

fn prob(p: f64) -> Prob {
    Prob::new(p.clamp(0.0, 1.0)).unwrap_or(Prob::ZERO)
}

fn json_f64(v: Option<&serde_json::Value>) -> Option<f64> {
    v.and_then(serde_json::Value::as_f64)
}

/// The generic library for one procedure run.
pub struct Generic {
    shared: Arc<Mutex<Shared>>,
    task: Option<Arc<dyn TaskModule>>,
    hand: Option<Box<dyn HandModel>>,
    gate: Gate,
    ticks_since_hand: u32,
    n_default: u32,
}

impl std::fmt::Debug for Generic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Generic").field("task", &self.task).field("ticks_since_hand", &self.ticks_since_hand).finish_non_exhaustive()
    }
}

impl Generic {
    /// A library for one run: the task's module (if any) and the hand model (if it loaded).
    #[must_use]
    pub fn new(task: Option<Arc<dyn TaskModule>>, hand: Option<Box<dyn HandModel>>) -> Self {
        Self {
            shared: Arc::new(Mutex::new(Shared::default())),
            task,
            hand,
            gate: Gate::default(),
            ticks_since_hand: u32::MAX,
            n_default: 0,
        }
    }

    fn hand_now(&mut self, obs: &Observation<'_>) -> Option<(f64, (f64, f64))> {
        let frame = obs.frames.get("top")?;
        let model = self.hand.as_mut()?;
        let raw = model.raw(frame).ok()?;
        let h = self.gate.apply(raw);
        self.ticks_since_hand = if h >= HAND_GATE { 0 } else { self.ticks_since_hand.saturating_add(1) };
        Some((h, model.band()))
    }

    fn facts<R: Routine>(&self, routine: &mut R, verdict_arm: Option<Arm>) -> Facts {
        let mut s = lock(&self.shared);
        s.desc = match routine.bridge(&RoutineRequest::Describe) {
            Ok(RoutineReply::Description(d)) => Some(d),
            Ok(_) | Err(_) => None,
        };
        let family = s.desc.as_ref().map_or(Family::Other, |d| d.family);
        let step = s.desc.as_ref().and_then(|d| d.step.clone());
        drop(s);
        let (mut arm, mut approached) = (None, false);
        if !matches!(family, Family::Other) {
            let req = RoutineRequest::Notes { since: 0, events: NOTE_EVENTS.iter().map(|&e| e.to_owned()).collect() };
            if let Ok(RoutineReply::Notes { notes }) = routine.bridge(&req) {
                (arm, approached) = approach_facts(&notes);
            }
        }
        let arm = verdict_arm.or(arm);
        let arm_yaw = match (approached, arm) {
            (true, Some(a)) => match routine.bridge(&RoutineRequest::ArmPose { arm: a }) {
                Ok(RoutineReply::Pose { yaw, .. }) => Some(yaw).filter(|y| y.is_finite()),
                Ok(_) | Err(_) => None,
            },
            (true | false, _) => None,
        };
        Facts {
            family,
            arm,
            arm_yaw,
            approached,
            hand_recent: self.ticks_since_hand <= HAND_RECENT_TICKS,
            has_clear_region: step.as_ref().is_some_and(|st| st.clear_region.is_some()),
            has_positions: step.as_ref().is_some_and(|st| st.positions > 0),
            has_aside_region: step.as_ref().is_some_and(|st| st.aside_region.is_some()),
        }
    }
}

fn decision_of<R: Routine>(p: Plan, run: Option<impl FnOnce(&mut R) -> jl_core::Report + Send + 'static>) -> Decision<R> {
    let reflex = ReflexId::new(p.reflex());
    let kind = match p.strategy {
        Strategy::GiveUp => {
            let d = Decision::<R>::give_up(reflex);
            return if p.confident { d.into() } else { d.unsure().into() };
        }
        Strategy::WaitClear => return Decision::<R>::wait_clear(reflex).into(),
        Strategy::LookAgain | Strategy::WristLook => RetryKind::ReplanToObserved,
        Strategy::Regrasp | Strategy::RegraspDeeper => RetryKind::Regrasp,
        Strategy::CheckPlace
        | Strategy::YawWindow
        | Strategy::OtherArm
        | Strategy::OtherSpot
        | Strategy::ClearSpot
        | Strategy::ClearWay
        | Strategy::Settle => RetryKind::RetryStage,
    };
    let d = Decision::retry(kind, reflex).confidence(Confidence::from_flag(p.confident));
    match run {
        Some(f) => d.run(f).into(),
        None => d.into(),
    }
}

impl<R: Routine + 'static> Library<R> for Generic {
    fn version(&self) -> &str {
        VERSION
    }

    fn monitor(&mut self, obs: &Observation<'_>) -> HookResult<MonitorAnswer> {
        // A sure answer or none: below the band no hand, at or above HAND_GATE a hand; in between no answer (the
        // supervisor keeps going, or asks its slower layer when it has one).
        let Some((h, (lo, _))) = self.hand_now(obs) else { return Ok(None) };
        if (lo..HAND_GATE).contains(&h) {
            return Ok(None);
        }
        let p = prob(h);
        Ok(Some(MonitorAnswer {
            probs: MonitorProbs { continue_: prob(1.0 - h), pause: p, abort_stage: Prob::ZERO },
            hand: Some(p),
            confident: true,
        }))
    }

    fn hold(&mut self, obs: &Observation<'_>) -> HookResult<HoldAnswer> {
        Ok(<Self as Library<R>>::monitor(self, obs)?.map(|m| HoldAnswer { hand: m.hand, confident: true }))
    }

    fn accept(&mut self, query: &AcceptQuery<'_>, _routine: &mut R) -> HookResult<AcceptAnswer<R>> {
        let Some(rule) = self.task.as_ref().and_then(|t| t.accept(query.check.as_str(), &query.reason)) else {
            return Ok(None);
        };
        Ok(Some(AcceptAnswer {
            go_on: rule.go_on,
            p: Some(prob(rule.p)),
            confidence: Confidence::from_flag(rule.confident),
            rule: RuleId::new(rule.rule),
            run: None,
        }))
    }

    fn decide(&mut self, point: &DecisionPoint<'_>, routine: &mut R) -> HookResult<Decision<R>> {
        let x = &point.attempt.extra;
        let instant = match (json_f64(x.get("t0")), json_f64(x.get("t1"))) {
            (Some(t0), Some(t1)) => t1 - t0 < INSTANT_S,
            _ => false,
        };
        let f = classify(point.failure_text(), point.obs.stage.as_str(), instant);
        let facts = self.facts(routine, point.verdict.arm);
        let p = {
            let mut s = lock(&self.shared);
            plan(&f, &facts, &mut s.mem)
        };
        let run = has_recovery(&p, &facts).then(|| recovery::<R>(Arc::clone(&self.shared), p, f, facts, self.task.clone()));
        Ok(Some(decision_of(p, run)))
    }

    fn default_decide(&mut self, _point: &DecisionPoint<'_>, _routine: &mut R) -> Decision<R> {
        self.n_default = self.n_default.saturating_add(1);
        if self.n_default <= 1 {
            Decision::retry(RetryKind::RetryStage, ReflexId::new("generic:default:retry")).into()
        } else {
            Decision::<R>::give_up(ReflexId::new("generic:default:give_up")).into()
        }
    }
}

/// A library error from text.
#[must_use]
pub fn lib_error(e: impl std::fmt::Display) -> LibraryError {
    LibraryError(e.to_string())
}
