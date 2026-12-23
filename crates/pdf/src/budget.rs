//! A map of shared values held under a byte budget.
//!
//! Each value is weighed by its user after a request ([`BudgetCache::weigh`]),
//! so a value that fills after it is created is counted at its size from
//! then on.  While the weights sum to more than the budget, the values
//! least recently requested are dropped, all but the one just weighed; a
//! value dropped is created afresh on its next request, and a holder of
//! its [`Arc`] keeps it.

use std::{
    collections::{BTreeMap, HashMap},
    hash::Hash,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

/// Values by key, held while their weights sum to at most a budget.
pub struct BudgetCache<K, V> {
    entries: Mutex<Entries<K, V>>,
    /// Bytes past which values are dropped.
    budget: usize,
}

/// One value held.
struct Entry<V> {
    value: Arc<V>,
    /// Weight at the last [`BudgetCache::weigh`], counted in
    /// [`Entries::total`].
    bytes: usize,
    /// Stamp of the last request, the entry's key in [`Entries::recency`].
    stamp: u64,
}

/// The values held and their order of use.
struct Entries<K, V> {
    map: HashMap<K, Entry<V>>,
    /// Every entry's key by the stamp of its last request, oldest first.
    recency: BTreeMap<u64, K>,
    /// Sum of the entries' weights.
    total: usize,
    /// Stamp of the last request.
    clock: u64,
}

impl<K: Copy + Eq + Hash, V> Entries<K, V> {
    /// [`BudgetCache::weigh`] under `budget`; the values dropped.
    fn weigh(&mut self, key: K, value: &Arc<V>, bytes: usize, budget: usize) -> Vec<Arc<V>> {
        if let Some(entry) = self.map.get_mut(&key)
            && Arc::ptr_eq(&entry.value, value)
        {
            self.total = self.total - entry.bytes + bytes;
            entry.bytes = bytes;
        }
        let mut dropped = Vec::new();
        while self.total > budget {
            let Some((&stamp, &oldest)) = self.recency.iter().find(|&(_, k)| *k != key) else {
                break;
            };
            let _ = self.recency.remove(&stamp);
            if let Some(entry) = self.map.remove(&oldest) {
                self.total -= entry.bytes;
                dropped.push(entry.value);
            }
        }
        dropped
    }
}

impl<K: Copy + Eq + Hash, V: Default> BudgetCache<K, V> {
    /// An empty map dropping values past `budget` bytes.
    #[must_use]
    pub fn new(budget: usize) -> Self {
        Self {
            entries: Mutex::new(Entries {
                map: HashMap::new(),
                recency: BTreeMap::new(),
                total: 0,
                clock: 0,
            }),
            budget,
        }
    }

    /// The value of `key`, made by `V::default` when none is held,
    /// recorded as the one most recently requested.  It weighs nothing
    /// until weighed.
    pub fn get(&self, key: K) -> Arc<V> {
        let mut entries = self.lock();
        entries.clock += 1;
        let stamp = entries.clock;
        let entry = entries.map.entry(key).or_insert_with(|| Entry {
            value: Arc::default(),
            bytes: 0,
            stamp: 0,
        });
        let old = std::mem::replace(&mut entry.stamp, stamp);
        let value = Arc::clone(&entry.value);
        let _ = entries.recency.remove(&old);
        let _ = entries.recency.insert(stamp, key);
        value
    }

    /// The value held for `key`, if any, without recording a request.
    pub fn peek(&self, key: K) -> Option<Arc<V>> {
        self.lock().map.get(&key).map(|e| Arc::clone(&e.value))
    }

    /// Weigh the value of `key` at `bytes` when `value` is still the value
    /// held for it, then drop the values least recently requested, other
    /// than that of `key`, while the weights sum to more than the budget.
    pub fn weigh(&self, key: K, value: &Arc<V>, bytes: usize) {
        // The values dropped are released after the lock.
        let dropped = self.lock().weigh(key, value, bytes, self.budget);
        drop(dropped);
    }

    /// Sum of the weights of the values held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.lock().total
    }

    /// Number of values held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().map.len()
    }

    /// Whether no value is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn lock(&self) -> MutexGuard<'_, Entries<K, V>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_shared_until_dropped() {
        let cache = BudgetCache::<u32, u8>::new(100);
        let a = cache.get(1);
        assert!(Arc::ptr_eq(&a, &cache.get(1)));
        cache.weigh(1, &a, 60);
        let b = cache.get(2);
        cache.weigh(2, &b, 60);
        // 1 is the oldest, and is dropped; 2 stays though alone it fits.
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes(), 60);
        assert!(!Arc::ptr_eq(&a, &cache.get(1)), "1 is made afresh");
        assert!(Arc::ptr_eq(&b, &cache.get(2)));
    }

    #[test]
    fn a_stale_value_is_not_weighed() {
        let cache = BudgetCache::<u32, u8>::new(100);
        let a = cache.get(1);
        cache.weigh(1, &a, 80);
        let b = cache.get(2);
        cache.weigh(2, &b, 80);
        // `a` is no longer held for key 1: its weight is not counted.
        let fresh = cache.get(1);
        cache.weigh(1, &a, 1000);
        assert_eq!(cache.bytes(), 80);
        cache.weigh(1, &fresh, 10);
        assert_eq!(cache.bytes(), 90);
    }
}
