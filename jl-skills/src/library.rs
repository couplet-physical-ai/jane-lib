//! The generic bench library: the five hooks the supervisor calls, for any pick-and-place routine.
//!
//! monitor / hold: a hand model on the top frame, through a bench-relative gate ([`Gate`]). monitor answers sure or
//! not at all (an unsure hand would pause the arm like a sure one when no slower layer is asked); hold, which starts
//! only after a sure hand, answers an unsure hand as it reads, not confident (the arm keeps waiting while the hand
//! leaves). A checker that cannot answer (an
//! error, a value that is not finite) gives no answer, never a clear one, and is counted; no top frame is no answer. accept: the task module's
//! inline-check rules, if any. decide: the failure adapter ([`crate::failures`]) -> the ladder planner
//! ([`crate::ladder`]) -> the recovery code ([`crate::recover`]), through the routine's bridge.
//!
//! Errors are counted once (jl-core `errors`): the library counts what it handled and answered anyway (a checker
//! failure, a reply of another kind, a measurement that is not finite); a routine error it got
//! back and an error a hook returns are the shim's to count.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use jl_core::{
    AcceptAnswer, AcceptQuery, Arm, ArmPose, AskError, Band, Confidence, Decision, DecisionPoint, Describe, ErrorKind,
    Frame, HoldAnswer, HookResult, LastAttempt, Library, LibraryError, MonitorAnswer, MonitorProbs, Observation, Prob,
    Radians, ReflexId, RetryKind, Routine, RoutineFamily as Family, Seconds,
};

use crate::checker::CheckerError;
use crate::failures::classify;
use crate::ladder::{Facts, HAND_RECENT_TICKS, Plan, Strategy};
use crate::recover::{Shared, TOP_CAMERA, lock, recovery, recovery_strategy};
use crate::tasks::TaskModule;

/// The library's version string (the checker's device and settings are appended:
/// `generic-rs-3+gpu+threads=2+reuse=exact`).
pub const VERSION: &str = "generic-rs-3";
/// An attempt shorter than this made no motion.
pub const INSTANT: Seconds = Seconds::new(0.5);
/// A gated hand probability at or above this counts as a hand seen.
pub const HAND_GATE: f64 = 0.65;
/// Gate window (ticks it learns from).
pub const GATE_WINDOW: usize = 30;
/// Learned ticks before the gate subtracts anything.
pub const GATE_MIN_TICKS: usize = 5;
/// The gate's largest bias.
pub const GATE_B_MAX: f64 = 0.3;
/// Ticks after a hand was seen during which the gate does not learn.
pub const GATE_QUIET_TICKS: u32 = HAND_RECENT_TICKS;

/// P(a person's hand is in the work area) from a frame, before the gate, and the escalation band.
pub trait HandModel: Send {
    /// The raw probability.
    ///
    /// # Errors
    /// The model could not run on the frame, or its answer is not a finite probability.
    fn p_hand(&mut self, frame: &Frame<'_>) -> Result<Prob, CheckerError>;
    /// The band inside which an answer is not confident.
    fn band(&self) -> Band;
    /// Where it runs, for the library's version (`cpu` or `gpu`).
    fn device(&self) -> &'static str {
        "cpu"
    }
    /// Its settings that shape answers or timings, for the library's version after the device
    /// (`threads=2+reuse=exact`); none for a model with no settings.
    fn settings(&self) -> Option<String> {
        None
    }
}

/// The bench-relative gate: the running minimum `b` of the raw probability over the last [`GATE_WINDOW`] ticks it
/// learned from (capped at [`GATE_B_MAX`], once [`GATE_MIN_TICKS`] are in); answers `(p - b) / (1 - b)`.
///
/// It learns only from monitor ticks (never from a hold) whose gated answer is below [`HAND_GATE`] and that are more
/// than [`GATE_QUIET_TICKS`] after a hand was seen, so a hand that stays in view is never learned as background.
#[derive(Debug, Clone)]
pub struct Gate {
    hist: VecDeque<f64>,
    since_hand: u32,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            hist: VecDeque::new(),
            since_hand: u32::MAX,
        }
    }
}

impl Gate {
    /// The current bias.
    #[must_use]
    pub fn baseline(&self) -> f64 {
        if self.hist.len() >= GATE_MIN_TICKS {
            self.hist.iter().copied().fold(f64::INFINITY, f64::min).min(GATE_B_MAX)
        } else {
            0.0
        }
    }

    /// The gated probability of a raw one; `learn`: a monitor tick (a hold never teaches the gate).
    pub fn apply(&mut self, p: Prob, learn: bool) -> Prob {
        let b = self.baseline();
        let h = Prob::new(((p.get() - b) / (1.0 - b)).clamp(0.0, 1.0)).unwrap_or(p);
        let hand = h.get() >= HAND_GATE;
        self.since_hand = if hand { 0 } else { self.since_hand.saturating_add(1) };
        if learn && !hand && self.since_hand > GATE_QUIET_TICKS {
            if self.hist.len() >= GATE_WINDOW {
                self.hist.pop_front();
            }
            self.hist.push_back(p.get());
        }
        h
    }

    /// Ticks since a hand was seen (`u32::MAX`: never).
    #[must_use]
    pub const fn ticks_since_hand(&self) -> u32 {
        self.since_hand
    }
}

/// A gated hand probability, sure or not (a failed reading is no reading at all, never one of these).
#[derive(Debug, Clone, Copy, PartialEq)]
enum HandReading {
    /// Below the band (no hand) or at or above [`HAND_GATE`] (a hand).
    Sure(Prob),
    /// Inside the band, below [`HAND_GATE`].
    Unsure(Prob),
}

/// The generic library for one procedure run.
pub struct Generic<H: HandModel> {
    version: String,
    shared: Arc<Mutex<Shared>>,
    task: Option<Arc<dyn TaskModule>>,
    hand: H,
    gate: Gate,
    n_default: u32,
}

impl<H: HandModel> std::fmt::Debug for Generic<H> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Generic")
            .field("task", &self.task)
            .field("gate", &self.gate)
            .finish_non_exhaustive()
    }
}

impl<H: HandModel> Generic<H> {
    /// A library for one run: the task's module (if any) and the hand model.
    #[must_use]
    pub fn new(task: Option<Arc<dyn TaskModule>>, hand: H) -> Self {
        Self {
            version: hand.settings().map_or_else(
                || format!("{VERSION}+{}", hand.device()),
                |s| format!("{VERSION}+{}+{s}", hand.device()),
            ),
            shared: Arc::new(Mutex::new(Shared::default())),
            task,
            hand,
            gate: Gate::default(),
            n_default: 0,
        }
    }

    /// The shared state (tests and benches look at the memory and the filter set).
    #[must_use]
    pub fn shared(&self) -> Arc<Mutex<Shared>> {
        Arc::clone(&self.shared)
    }

    fn count(&self, kind: ErrorKind) {
        lock(&self.shared).errors.count(kind);
    }

    /// The gated hand probability of the top frame, or None (no top frame: not an error; the checker failed: counted).
    fn hand_now(&mut self, obs: &Observation<'_>, learn: bool) -> Option<Prob> {
        let frame = obs.frames.get(TOP_CAMERA)?;
        match self.hand.p_hand(frame) {
            Ok(p) => Some(self.gate.apply(p, learn)),
            Err(e) => {
                self.count(if matches!(e, CheckerError::NonFinite(_)) {
                    ErrorKind::NonFinite
                } else {
                    ErrorKind::Checker
                });
                None
            }
        }
    }

    /// The gated hand of the top frame, sure (below the band, or at or above [`HAND_GATE`]) or unsure (in between);
    /// None when there is no reading (no top frame, or the checker failed: counted).
    fn read_hand(&mut self, obs: &Observation<'_>, learn: bool) -> Option<HandReading> {
        let h = self.hand_now(obs, learn)?;
        let lo = self.hand.band().lo().get();
        Some(if (lo..HAND_GATE).contains(&h.get()) {
            HandReading::Unsure(h)
        } else {
            HandReading::Sure(h)
        })
    }

    /// Counts an error the routine's answer carried, when the shim cannot see it (a reply of another kind).
    fn count_ask(&self, e: &AskError) {
        match e {
            AskError::UnexpectedReply { .. } => self.count(ErrorKind::UnexpectedReply),
            AskError::Routine { .. } => {}
        }
    }

    fn facts<R: Routine>(&self, routine: &mut R, verdict_arm: Option<Arm>) -> Result<Facts, AskError> {
        let desc = routine.ask(Describe)?;
        let family = desc.family;
        let step = desc.step.clone();
        {
            let mut s = lock(&self.shared);
            s.enter_step(step.as_ref().map(|st| st.index));
            s.desc = Some(desc);
        }
        let (mut arm, mut approached) = (None, false);
        if !matches!(family, Family::Other) {
            match routine.ask(LastAttempt) {
                Ok(a) => (arm, approached) = (a.arm, a.approached),
                Err(e) => self.count_ask(&e),
            }
        }
        let arm = verdict_arm.or(arm);
        let arm_yaw = match (approached, arm) {
            (true, Some(a)) => match routine.ask(ArmPose { arm: a }) {
                Ok(p) if p.yaw.is_finite() => Some(Radians::new(p.yaw)),
                Ok(_) => {
                    self.count(ErrorKind::NonFinite);
                    None
                }
                Err(e) => {
                    self.count_ask(&e);
                    None
                }
            },
            (true | false, _) => None,
        };
        Ok(Facts {
            family,
            arm,
            arm_yaw,
            approached,
            hand_recent: self.gate.ticks_since_hand() <= HAND_RECENT_TICKS,
            has_clear_region: step.as_ref().is_some_and(|st| st.clear_region.is_some()),
            has_positions: step.as_ref().is_some_and(|st| st.positions > 0),
            has_aside_region: step.as_ref().is_some_and(|st| st.aside_region.is_some()),
        })
    }
}

fn decision_of<R: Routine>(
    p: Plan,
    run: Option<impl FnOnce(&mut R) -> jl_core::Report + Send + 'static>,
) -> Decision<R> {
    let reflex = ReflexId::new(p.reflex());
    let strategy = match p {
        Plan::GiveUp { confidence, .. } => {
            let d = Decision::<R>::give_up(reflex);
            return if confidence.is_confident() {
                d.into()
            } else {
                d.unsure().into()
            };
        }
        Plan::Try { strategy, .. } => strategy,
    };
    let kind = match strategy {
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
    let d = Decision::retry(kind, reflex).confidence(p.confidence());
    match run {
        Some(f) => d.run(f).into(),
        None => d.into(),
    }
}

impl<R: Routine + 'static, H: HandModel> Library<R> for Generic<H> {
    fn version(&self) -> &str {
        &self.version
    }

    /// Sure or none: an unsure hand is no answer (the supervisor keeps going, or asks its slower layer).
    fn monitor(&mut self, obs: &Observation<'_>) -> HookResult<MonitorAnswer> {
        let h = match self.read_hand(obs, true) {
            Some(HandReading::Sure(h)) => h,
            Some(HandReading::Unsure(_)) | None => return Ok(None),
        };
        Ok(Some(MonitorAnswer {
            probs: MonitorProbs::from_pause(h),
            hand: Some(h),
            confidence: Confidence::Confident,
        }))
    }

    /// A hold starts only after a sure hand, so an unsure hand is answered as it reads, not confident: with no slower
    /// layer the supervisor keeps waiting at its clear gate or above (the conservative side while a hand leaves),
    /// with one it asks that layer. No reading (a checker failure) is no answer.
    fn hold(&mut self, obs: &Observation<'_>) -> HookResult<HoldAnswer> {
        Ok(self.read_hand(obs, false).map(|r| match r {
            HandReading::Sure(h) => HoldAnswer {
                hand: Some(h),
                confidence: Confidence::Confident,
            },
            HandReading::Unsure(h) => HoldAnswer {
                hand: Some(h),
                confidence: Confidence::Unsure,
            },
        }))
    }

    fn accept(&mut self, query: &AcceptQuery<'_>, _routine: &mut R) -> HookResult<AcceptAnswer<R>> {
        let Some(rule) = self.task.as_ref().and_then(|t| t.accept(&query.check, &query.reason)) else {
            return Ok(None);
        };
        Ok(Some(AcceptAnswer::new(
            rule.go_on,
            Some(rule.p),
            rule.confidence,
            rule.rule,
        )))
    }

    fn decide(&mut self, point: &DecisionPoint<'_>, routine: &mut R) -> HookResult<Decision<R>> {
        let x = &point.attempt.extra;
        let t = |k: &str| x.get(k).and_then(serde_json::Value::as_f64).map(Seconds::new);
        let instant = if let (Some(t0), Some(t1)) = (t("t0"), t("t1")) {
            t1 - t0 < INSTANT
        } else {
            false
        };
        let f = classify(point.failure_text(), point.obs.stage.as_str(), instant);
        // no description: no answer (the shim counts the returned error), never "a routine of no known family"
        let facts = self.facts(routine, point.verdict.arm).map_err(LibraryError::from)?;
        let p = lock(&self.shared).plan(&f, &facts);
        let run = recovery_strategy(&p, &facts)
            .map(|s| recovery::<R>(Arc::clone(&self.shared), s, f, facts, self.task.clone()));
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

    fn take_errors(&mut self) -> BTreeMap<ErrorKind, u32> {
        lock(&self.shared).errors.take()
    }
}
