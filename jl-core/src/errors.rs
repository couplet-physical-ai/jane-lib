//! Error kinds a library handles and counts.
//!
//! A hook that met an error still answers (none, or a degraded decision), and the error is counted so the
//! supervisor's report can say what went wrong how often. The kinds are the keys of
//! [`crate::Library::take_errors`] (`snake_case` on the wire). The Python shim adds its own
//! counts (wire and panics at the boundary); a library written in Python reports the same keys.
//!
//! Who counts what (each event once):
//! - the shim (`jane_lib.Library.take_errors()`): a panic at the boundary, a hook argument it cannot read (`input`), a
//!   hook that returned an error (by the error's kind, except `bridge` / `wire`, counted where they happened), a hook
//!   that found the library busy, and every routine call that failed on its way through the shim's routine (`bridge`:
//!   the routine raised or answered an error; `wire`: a reply it could not decode);
//! - the library ([`crate::Library::take_errors`]): only what the shim cannot see, i.e. errors it handled itself and
//!   answered anyway (a checker failure it fell back from, an `unexpected_reply` from [`crate::Routine::ask`]). A
//!   library never counts a routine error it got back from the routine: the shim already did.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// What went wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// A learned checker could not run (a malformed frame, a model error).
    Checker,
    /// A checker or a measurement produced a value that is not finite.
    NonFinite,
    /// A panic was caught (the library's state was rebuilt).
    Panic,
    /// The routine raised on a bridge request, or the request could not be carried out.
    Bridge,
    /// A bridge message could not be encoded or decoded.
    Wire,
    /// The routine answered a request with a reply of another kind.
    UnexpectedReply,
    /// A hook's input was malformed.
    Input,
    /// A hook arrived while another hook held the library (re-entry from the routine during a decision).
    Busy,
}

impl ErrorKind {
    /// Every kind.
    pub const ALL: [Self; 8] = [
        Self::Checker,
        Self::NonFinite,
        Self::Panic,
        Self::Bridge,
        Self::Wire,
        Self::UnexpectedReply,
        Self::Input,
        Self::Busy,
    ];

    /// The wire name (`snake_case`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checker => "checker",
            Self::NonFinite => "non_finite",
            Self::Panic => "panic",
            Self::Bridge => "bridge",
            Self::Wire => "wire",
            Self::UnexpectedReply => "unexpected_reply",
            Self::Input => "input",
            Self::Busy => "busy",
        }
    }
}

impl std::fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error counts by kind; each counter saturates at `u32::MAX`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ErrorCounts(BTreeMap<ErrorKind, u32>);

impl ErrorCounts {
    /// No errors.
    #[must_use]
    pub const fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// One more error of `kind`.
    pub fn count(&mut self, kind: ErrorKind) {
        self.add(kind, 1);
    }

    /// `n` more errors of `kind`.
    pub fn add(&mut self, kind: ErrorKind, n: u32) {
        if n > 0 {
            let c = self.0.entry(kind).or_insert(0);
            *c = c.saturating_add(n);
        }
    }

    /// Adds every count of `other`.
    pub fn merge(&mut self, other: &BTreeMap<ErrorKind, u32>) {
        for (&k, &n) in other {
            self.add(k, n);
        }
    }

    /// The count of `kind`.
    #[must_use]
    pub fn get(&self, kind: ErrorKind) -> u32 {
        self.0.get(&kind).copied().unwrap_or(0)
    }

    /// No error counted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The counts so far; the counters start over.
    pub fn take(&mut self) -> BTreeMap<ErrorKind, u32> {
        std::mem::take(&mut self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{ErrorCounts, ErrorKind};

    #[test]
    fn counts_saturate_and_take_resets() {
        let mut c = ErrorCounts::new();
        c.count(ErrorKind::Bridge);
        c.add(ErrorKind::Bridge, u32::MAX);
        c.add(ErrorKind::Checker, 0);
        assert_eq!(c.get(ErrorKind::Bridge), u32::MAX);
        assert_eq!(c.get(ErrorKind::Checker), 0);
        let t = c.take();
        assert_eq!(t.len(), 1);
        assert!(c.is_empty());
        let keys: Vec<String> = ErrorKind::ALL
            .iter()
            .map(|k| serde_json::to_string(k).unwrap_or_default())
            .collect();
        let names: Vec<String> = ErrorKind::ALL.iter().map(|k| format!("\"{}\"", k.as_str())).collect();
        assert_eq!(keys, names);
    }
}
