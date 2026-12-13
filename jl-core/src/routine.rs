//! The routine as a library sees it: one protocol, typed requests and their replies over one adapter
//! ([`crate::bridge`]).
//!
//! The Python shim implements [`Routine`] over the live routine instance (its adapter answers the requests);
//! [`Detached`] is the stand-in with no robot behind it (every request fails, so code paths that need the robot take
//! their failure branch). A library that needs more of one routine family than requests can carry (the faithful port
//! of round 1 drives a transfer routine's planners and perception directly) declares that in its own crate.

use serde::{Deserialize, Serialize};

use crate::bridge::{AskError, Request, RoutineReply, RoutineRequest};
use crate::touch::{TouchAsk, TouchReply, TouchRequest};

/// A failed routine call.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RoutineError {
    /// The routine raised (its own text, as the routine's language prints the error).
    #[error("{0}")]
    Raised(String),
    /// The routine cannot serve the call (no robot behind it, no such capability, no adapter).
    #[error("not available: {0}")]
    Unsupported(String),
    /// A request or a reply could not be encoded or decoded.
    #[error("unreadable: {0}")]
    Wire(String),
}

impl RoutineError {
    /// The detail: for [`Self::Raised`] the routine's own text, unchanged (reports quote it).
    #[must_use]
    pub fn text(&self) -> &str {
        match self {
            Self::Raised(t) | Self::Unsupported(t) | Self::Wire(t) => t,
        }
    }

    /// The counted kind ([`crate::ErrorKind`]): [`Self::Wire`] is `wire`, the rest `bridge`.
    #[must_use]
    pub const fn kind(&self) -> crate::ErrorKind {
        match self {
            Self::Raised(_) | Self::Unsupported(_) => crate::ErrorKind::Bridge,
            Self::Wire(_) => crate::ErrorKind::Wire,
        }
    }
}

/// Result of a routine call.
pub type RoutineResult<T> = Result<T, RoutineError>;

/// A station's name as the routine knows it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StationId(String);

impl StationId {
    /// A station id.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The routine as a library sees it. Every request may fail (the routine raised, or cannot serve it); a library
/// treats a failure as "no information" and keeps going.
pub trait Routine {
    /// One request to the routine (see [`crate::bridge`]).
    ///
    /// # Errors
    /// The routine raised, or it has no such capability.
    fn bridge(&mut self, req: &RoutineRequest) -> RoutineResult<RoutineReply>;

    /// A request with its typed reply (see [`crate::bridge::Request`]).
    ///
    /// # Errors
    /// [`AskError::Routine`]: the routine raised or could not carry it out; [`AskError::UnexpectedReply`]: it
    /// answered with a reply of another kind.
    fn ask<Q: Request>(&mut self, q: Q) -> Result<Q::Reply, AskError>
    where
        Self: Sized,
    {
        let req: RoutineRequest = q.into();
        let op = req.op();
        let reply = self.bridge(&req).map_err(|error| AskError::Routine { op, error })?;
        let got = reply.kind();
        Q::reply(reply).ok_or(AskError::UnexpectedReply { op, got })
    }

    /// One wrist request: the force reading or a force move (see [`crate::touch`]). A routine with no wrist reading
    /// behind it fails every one (the default).
    ///
    /// # Errors
    /// The routine raised, or it has no wrist reading.
    fn touch(&mut self, req: &TouchRequest) -> RoutineResult<TouchReply> {
        Err(RoutineError::Unsupported(format!("{}: no wrist reading", req.op())))
    }

    /// A wrist request with its typed reply (see [`crate::touch::TouchAsk`]).
    ///
    /// # Errors
    /// [`AskError::Routine`]: the routine raised or has no wrist reading; [`AskError::UnexpectedReply`]: it answered
    /// with a reply of another kind.
    fn ask_touch<Q: TouchAsk>(&mut self, q: Q) -> Result<Q::Reply, AskError>
    where
        Self: Sized,
    {
        let req: TouchRequest = q.into();
        let op = req.op();
        let reply = self.touch(&req).map_err(|error| AskError::Routine { op, error })?;
        let got = reply.kind();
        Q::reply(reply).ok_or(AskError::UnexpectedReply { op, got })
    }
}

/// A routine with no robot behind it: every request fails with "not attached" (replay, offline checks, benches).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Detached;

impl Routine for Detached {
    fn bridge(&mut self, _req: &RoutineRequest) -> RoutineResult<RoutineReply> {
        Err(RoutineError::Unsupported("no routine attached".to_owned()))
    }
}
