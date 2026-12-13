//! Bounded counters by construction.
//!
//! Retry counts that cannot overflow, limits whose give-up branch the type system makes every caller handle, keys
//! that can be tried once only (no identical failing retry), and lists that hold at most N items (also on the wire).

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A list that holds at most `N` items: a push beyond is refused, and so is a longer list on the wire (a JSON array
/// of up to `N` items).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bounded<T, const N: usize>(Vec<T>);

impl<T, const N: usize> Default for Bounded<T, N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T, const N: usize> Bounded<T, N> {
    /// The most items it holds.
    pub const CAPACITY: usize = N;

    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Adds an item; false (and nothing added) when full.
    pub fn push(&mut self, t: T) -> bool {
        if self.0.len() < N {
            self.0.push(t);
            true
        } else {
            false
        }
    }

    /// The items.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    /// How many.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// None yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Full: the next push is refused.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.0.len() >= N
    }

    /// The items, in order.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.0.iter()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a Bounded<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// A list longer than its bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{len} items, at most {max}")]
pub struct TooMany {
    /// Its length.
    pub len: usize,
    /// The bound.
    pub max: usize,
}

impl<T, const N: usize> TryFrom<Vec<T>> for Bounded<T, N> {
    type Error = TooMany;
    fn try_from(v: Vec<T>) -> Result<Self, TooMany> {
        if v.len() > N {
            Err(TooMany { len: v.len(), max: N })
        } else {
            Ok(Self(v))
        }
    }
}

impl<T: Serialize, const N: usize> Serialize for Bounded<T, N> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(s)
    }
}

impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for Bounded<T, N> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from(Vec::<T>::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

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
