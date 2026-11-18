//! `jl-r1`: the faithful port of the round-1 library (work in progress: the hooks land next).
#![forbid(unsafe_code)]

use std::marker::PhantomData;
use std::path::Path;

pub use jl_core;
use jl_core::{
    AcceptAnswer, AcceptQuery, Decision, DecisionPoint, HookResult, Library, LibraryError, MonitorAnswer, Observation,
    Routine,
};

/// The round-1 library.
#[derive(Debug)]
pub struct R1<R> {
    _routine: PhantomData<fn(R)>,
}

impl<R: Routine> R1<R> {
    /// Loads the library from the supervisor's config and the package's `models/` directory.
    ///
    /// # Errors
    /// [`LibraryError`] while the port is not complete.
    pub fn new(cfg: &serde_json::Map<String, serde_json::Value>, models: &Path) -> Result<Self, LibraryError> {
        let _ = (cfg, models);
        Err(LibraryError("the round-1 port is not complete yet".to_owned()))
    }
}

impl<R: Routine> Library<R> for R1<R> {
    fn version(&self) -> &'static str {
        "r1"
    }
    fn monitor(&mut self, _obs: &Observation<'_>) -> HookResult<MonitorAnswer> {
        Ok(None)
    }
    fn accept(&mut self, _q: &AcceptQuery<'_>, _r: &mut R) -> HookResult<AcceptAnswer<R>> {
        Ok(None)
    }
    fn decide(&mut self, _p: &DecisionPoint<'_>, _r: &mut R) -> HookResult<Decision<R>> {
        Ok(None)
    }
}
