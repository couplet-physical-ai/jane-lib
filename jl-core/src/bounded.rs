//! Bounded counters by construction.
//!
//! Retry counts that cannot overflow, limits whose give-up branch the type system makes every caller handle, and keys that can be tried once only (no identical failing retry).

use std::collections::BTreeSet;

/// A saturating event counter (never overflows, never panics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counter(u32);

impl Counter {
    /// Zero.
    #[must_use]
    pub const fn new() -> Self {
        Self(0)
    }

    /// Counts one more and returns the new count.
    pub const fn bump(&mut self) -> u32 {
        self.0 = self.0.saturating_add(1);
        self.0
    }

    /// The count.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The result of counting against a limit: still within it, or reached it. A caller must match both, so the
/// give-up branch always exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tally {
    /// The count after this event is below the limit (the value is the count).
    Within(u32),
    /// The count after this event reached the limit (the value is the count).
    Reached(u32),
}

/// A counter with a limit fixed at compile time: `bump` answers [`Tally::Reached`] from the `LIMIT`-th event on.
/// `LIMIT` must be at least 1 (a zero limit does not compile).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Limit<const LIMIT: u32>(Counter);

impl<const LIMIT: u32> Limit<LIMIT> {
    const NONZERO: () = assert!(LIMIT >= 1, "a limit of zero would give up before the first event");

    /// Nothing counted yet.
    #[must_use]
    pub const fn new() -> Self {
        let () = Self::NONZERO;
        Self(Counter::new())
    }

    /// Counts one event against the limit.
    pub const fn bump(&mut self) -> Tally {
        let n = self.0.bump();
        if n >= LIMIT {
            Tally::Reached(n)
        } else {
            Tally::Within(n)
        }
    }

    /// The count so far.
    #[must_use]
    pub const fn count(self) -> u32 {
        self.0.get()
    }

    /// The limit.
    #[must_use]
    pub const fn limit(self) -> u32 {
        LIMIT
    }
}

/// A set of retry keys each of which may be tried once: the second try of an identical key is refused, so a
/// library cannot repeat a step that already failed unchanged.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NoRepeat<K: Ord> {
    tried: BTreeSet<K>,
}

/// Proof that a key was fresh when it was recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fresh<K>(K);

impl<K> Fresh<K> {
    /// The key.
    pub fn into_inner(self) -> K {
        self.0
    }
}

/// The key was already tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("this exact step was already tried")]
pub struct Repeat;

impl<K: Ord + Clone> NoRepeat<K> {
    /// Nothing tried.
    #[must_use]
    pub const fn new() -> Self {
        Self { tried: BTreeSet::new() }
    }

    /// Records a key.
    ///
    /// # Errors
    /// [`Repeat`] when the key was tried before.
    pub fn try_insert(&mut self, key: K) -> Result<Fresh<K>, Repeat> {
        if self.tried.insert(key.clone()) {
            Ok(Fresh(key))
        } else {
            Err(Repeat)
        }
    }

    /// The key was tried.
    #[must_use]
    pub fn contains(&self, key: &K) -> bool {
        self.tried.contains(key)
    }

    /// How many distinct keys were tried.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tried.len()
    }

    /// Nothing tried yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tried.is_empty()
    }
}
