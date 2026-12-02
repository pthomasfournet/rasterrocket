//! Values computed from document objects by higher layers, memoised for the
//! lifetime of the [`Document`](crate::Document) under a byte budget.
//!
//! An entry is keyed by what it derives from, an object or a content
//! digest ([`ContentKey`]), and by the type of the value, so independent
//! layers deriving different types from one source do not collide.  Each
//! entry is a [`OnceLock`]: concurrent first requests for one key compute
//! the value once, while requests for other keys proceed without waiting.
//!
//! Every entry is weighed ([`Derived::heap_bytes`]) at each request for it,
//! so a value that fills lazily after a request is counted at its size from
//! the next, or at once when its holder reweighs it.  While the weights sum to more than the budget, the entries
//! least recently requested are dropped, all but the one just requested;
//! a value dropped is derived again on its next request, and a caller
//! holding it keeps its [`Arc`].

use std::{
    any::{Any, TypeId},
    sync::{Arc, OnceLock},
};

use sha2::{Digest, Sha256};

use crate::{budget::BudgetCache, object::ObjectId};

/// Bytes of derived values a document retains: past this, the values least
/// recently requested are dropped.
pub const DERIVED_BUDGET: usize = 64 << 20;

/// A value derived from document objects, which the store weighs.
pub trait Derived: Any + Send + Sync {
    /// Bytes the value holds on the heap beyond its own size, counting what
    /// it shares with other values as its own.
    fn heap_bytes(&self) -> usize;
}

/// The digest of content a value is derived from: values derived from
/// equal content under one key are shared, whichever objects hold it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContentKey([u8; 32]);

impl ContentKey {
    /// The key of the sequence `parts`: the SHA-256 digest of each part
    /// preceded by its length, so that no two different sequences share an
    /// encoding.
    #[must_use]
    pub fn of(parts: &[&[u8]]) -> Self {
        let mut hasher = Sha256::new();
        for part in parts {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        Self(hasher.finalize().into())
    }
}

/// What an entry derives from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Source {
    /// One object.
    Object(ObjectId),
    /// Content of the digest given, wherever it is held.
    Content(ContentKey),
}

/// A memoised derivation: `None` records that it failed.
type Cell = OnceLock<Option<Arc<dyn Any + Send + Sync>>>;

/// The key of an entry: its source and the type of its value.
type Key = (Source, TypeId);

/// Bytes an entry costs beside its value: the map's entry and cell.
const ENTRY_BYTES: usize = 64 + size_of::<Cell>();

/// Per-document store of derived values.
pub(crate) struct DerivedCache {
    cells: BudgetCache<Key, Cell>,
}

impl Default for DerivedCache {
    fn default() -> Self {
        Self::with_budget(DERIVED_BUDGET)
    }
}

impl DerivedCache {
    /// A store dropping entries past `budget` bytes.
    pub(crate) fn with_budget(budget: usize) -> Self {
        Self {
            cells: BudgetCache::new(budget),
        }
    }

    /// The value of type `T` derived from `source`, computed by `make` on
    /// the first request and after the entry was dropped.  A `None` from
    /// `make` is memoised as well.
    pub(crate) fn get_or_derive<T: Derived>(
        &self,
        source: Source,
        make: impl FnOnce() -> Option<T>,
    ) -> Option<Arc<T>> {
        let key = (source, TypeId::of::<T>());
        let cell = self.cells.get(key);
        let value = cell
            .get_or_init(|| make().map(|v| Arc::new(v) as Arc<dyn Any + Send + Sync>))
            .clone()
            .map(|v| {
                v.downcast::<T>()
                    .unwrap_or_else(|_| unreachable!("the key's TypeId fixes the stored type"))
            });
        self.cells.weigh(key, &cell, Self::weight(value.as_deref()));
        value
    }

    /// Weigh again `value`, of type `T` derived from `source`, after it
    /// grew, when it is still the value held for `source`.
    pub(crate) fn reweigh<T: Derived>(&self, source: Source, value: &Arc<T>) {
        let key = (source, TypeId::of::<T>());
        let Some(cell) = self.cells.peek(key) else {
            return;
        };
        let held = cell
            .get()
            .and_then(Option::as_ref)
            .is_some_and(|v| std::ptr::addr_eq(Arc::as_ptr(v), Arc::as_ptr(value)));
        if held {
            self.cells.weigh(key, &cell, Self::weight(Some(&**value)));
        }
    }

    /// The weight of an entry holding `value`.
    fn weight<T: Derived>(value: Option<&T>) -> usize {
        ENTRY_BYTES + value.map_or(0, |v| size_of::<T>() + v.heap_bytes())
    }

    /// Sum of the weights of the entries held.
    pub(crate) fn bytes(&self) -> usize {
        self.cells.bytes()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell as StdCell;

    use super::*;

    /// A value holding `0` heap bytes beside its number.
    #[derive(Debug, PartialEq)]
    struct Small(u32);

    impl Derived for Small {
        fn heap_bytes(&self) -> usize {
            0
        }
    }

    /// A value of the given heap size.
    struct Weighing(usize);

    impl Derived for Weighing {
        fn heap_bytes(&self) -> usize {
            self.0
        }
    }

    impl Derived for &'static str {
        fn heap_bytes(&self) -> usize {
            0
        }
    }

    const fn object(n: u32) -> Source {
        Source::Object((n, 0))
    }

    #[test]
    fn derives_once_per_object_and_type() {
        let cache = DerivedCache::default();
        let calls = StdCell::new(0);
        let make = || {
            calls.set(calls.get() + 1);
            Some(Small(7))
        };
        assert_eq!(
            cache.get_or_derive(object(1), make).as_deref(),
            Some(&Small(7))
        );
        assert_eq!(
            cache.get_or_derive(object(1), make).as_deref(),
            Some(&Small(7))
        );
        assert_eq!(calls.get(), 1);

        // Another type derived from the same object is a separate entry.
        assert_eq!(
            cache.get_or_derive(object(1), || Some("text")).as_deref(),
            Some(&"text")
        );
        // Another object is a separate entry.
        assert_eq!(
            cache.get_or_derive(object(2), make).as_deref(),
            Some(&Small(7))
        );
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn memoises_failure() {
        let cache = DerivedCache::default();
        let calls = StdCell::new(0);
        let fail = || {
            calls.set(calls.get() + 1);
            None::<Small>
        };
        assert!(cache.get_or_derive(object(3), fail).is_none());
        assert!(cache.get_or_derive(object(3), fail).is_none());
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn equal_content_is_derived_once() {
        let cache = DerivedCache::default();
        let calls = StdCell::new(0);
        let make = || {
            calls.set(calls.get() + 1);
            Some(Weighing(1 << 20))
        };
        let a = ContentKey::of(&[b"profile", &[4]]);
        let b = ContentKey::of(&[b"profile", &[4]]);
        let first = cache.get_or_derive(Source::Content(a), make).unwrap();
        let second = cache.get_or_derive(Source::Content(b), make).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(calls.get(), 1);
        // A different split of the same bytes is other content.
        let c = ContentKey::of(&[b"profil", b"e", &[4]]);
        let _ = cache.get_or_derive(Source::Content(c), make);
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn the_least_recently_requested_are_dropped_past_the_budget() {
        let entry = ENTRY_BYTES + size_of::<Weighing>();
        let cache = DerivedCache::with_budget(3 * (1000 + entry));
        let calls = StdCell::new(0);
        let make = || {
            calls.set(calls.get() + 1);
            Some(Weighing(1000))
        };
        for n in 1..=3 {
            let _ = cache.get_or_derive(object(n), make);
        }
        assert_eq!(cache.bytes(), 3 * (1000 + entry));
        // Object 1 is requested again, so object 2 is the oldest when a
        // fourth entry passes the budget.
        let _ = cache.get_or_derive(object(1), make);
        let _ = cache.get_or_derive(object(4), make);
        assert_eq!(calls.get(), 4);
        assert_eq!(cache.bytes(), 3 * (1000 + entry));
        let _ = cache.get_or_derive(object(1), make);
        let _ = cache.get_or_derive(object(3), make);
        let _ = cache.get_or_derive(object(4), make);
        assert_eq!(calls.get(), 4, "1, 3 and 4 are held");
        let _ = cache.get_or_derive(object(2), make);
        assert_eq!(calls.get(), 5, "2 was dropped and is derived again");
    }

    #[test]
    fn a_value_over_the_budget_is_held_until_another_is_requested() {
        let cache = DerivedCache::with_budget(1000);
        let calls = StdCell::new(0);
        let make = || {
            calls.set(calls.get() + 1);
            Some(Weighing(5000))
        };
        let _ = cache.get_or_derive(object(1), make);
        let _ = cache.get_or_derive(object(1), make);
        assert_eq!(calls.get(), 1);
        let _ = cache.get_or_derive(object(2), make);
        assert!(cache.bytes() < 5000 + 1000, "object 1 is dropped");
        let _ = cache.get_or_derive(object(1), make);
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn a_value_that_grew_is_reweighed_while_held() {
        struct Growing(OnceLock<Vec<u8>>);
        impl Derived for Growing {
            fn heap_bytes(&self) -> usize {
                self.0.get().map_or(0, Vec::len)
            }
        }
        let cache = DerivedCache::default();
        let value = cache
            .get_or_derive(object(1), || Some(Growing(OnceLock::new())))
            .unwrap();
        let before = cache.bytes();
        let _ = value.0.set(vec![0; 4096]);
        cache.reweigh(object(1), &value);
        assert_eq!(cache.bytes(), before + 4096);
        // A value no longer held is not counted.
        let stranger = Arc::new(Growing(OnceLock::from(vec![0; 1 << 20])));
        cache.reweigh(object(1), &stranger);
        assert_eq!(cache.bytes(), before + 4096);
    }

    #[test]
    fn a_value_is_reweighed_at_each_request() {
        struct Growing(OnceLock<Vec<u8>>);
        impl Derived for Growing {
            fn heap_bytes(&self) -> usize {
                self.0.get().map_or(0, Vec::len)
            }
        }
        let cache = DerivedCache::default();
        let value = cache
            .get_or_derive(object(1), || Some(Growing(OnceLock::new())))
            .unwrap();
        let before = cache.bytes();
        let _ = value.0.set(vec![0; 4096]);
        let _ = cache.get_or_derive(object(1), || Some(Growing(OnceLock::new())));
        assert_eq!(cache.bytes(), before + 4096);
    }
}
