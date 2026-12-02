//! The parsed objects of a [`Document`](crate::Document), by object number.
//!
//! The document is immutable and its cross-reference table holds one entry
//! per number, so a number names one object for the document's lifetime and
//! a parsed object is kept for it.  A stream object holds a copy of its
//! undecoded body, so the bodies kept are bounded: beyond a byte budget the
//! streams parsed first are dropped, and parsed again when next asked for.
//! An object handed out stays alive with its holder, whatever the cache
//! drops.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, PoisonError},
};

use crate::object::Object;

/// Bytes of stream bodies the cache retains, summed over stream objects.
///
/// A whole-document render reads each page's streams in turn, so the
/// streams of the pages being rendered fit many times over; a stream whose
/// body alone exceeds the budget is not retained.
#[cfg(not(fuzzing))]
const STREAM_BUDGET: usize = 128 * 1024 * 1024;

/// The stream budget under `cfg(fuzzing)`, where inputs of a few megabytes
/// are to reach eviction.
#[cfg(fuzzing)]
const STREAM_BUDGET: usize = 1024 * 1024;

/// Bytes charged for a stream object besides its body, so that streams
/// with empty bodies are bounded in number too.
const STREAM_OVERHEAD: usize = 256;

#[derive(Default)]
struct State {
    objects: HashMap<u32, Arc<Object>>,
    /// The numbers of the stream objects in `objects` with the bytes each
    /// is charged, oldest first.
    streams: VecDeque<(u32, usize)>,
    /// Sum of the charges in `streams`.
    stream_bytes: usize,
}

/// Parsed objects keyed by object number (see the module documentation).
pub(crate) struct ObjectCache {
    state: Mutex<State>,
    stream_budget: usize,
}

impl Default for ObjectCache {
    fn default() -> Self {
        Self::with_stream_budget(STREAM_BUDGET)
    }
}

impl ObjectCache {
    fn with_stream_budget(stream_budget: usize) -> Self {
        Self {
            state: Mutex::new(State::default()),
            stream_budget,
        }
    }

    /// The object kept for `num`.
    pub(crate) fn get(&self, num: u32) -> Option<Arc<Object>> {
        // A panic while the lock was held leaves a memo of immutable
        // parses, which is safe to keep using.
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.objects.get(&num).cloned()
    }

    /// Keep `obj` for `num` and return the object kept: `obj`, or the one
    /// another thread kept for `num` meanwhile.  A stream whose charge
    /// exceeds the budget is returned without being kept; keeping any other
    /// stream drops the streams kept first until the budget holds.
    pub(crate) fn insert(&self, num: u32, obj: Object) -> Arc<Object> {
        let charge = match &obj {
            Object::Stream(stream) => Some(stream.content.len().saturating_add(STREAM_OVERHEAD)),
            _ => None,
        };
        let obj = Arc::new(obj);
        if charge.is_some_and(|charge| charge > self.stream_budget) {
            return obj;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(kept) = state.objects.get(&num) {
            return Arc::clone(kept);
        }
        if let Some(charge) = charge {
            while state.stream_bytes + charge > self.stream_budget {
                let Some((oldest, bytes)) = state.streams.pop_front() else {
                    break;
                };
                state.stream_bytes -= bytes;
                let _ = state.objects.remove(&oldest);
            }
            state.streams.push_back((num, charge));
            state.stream_bytes += charge;
        }
        let _ = state.objects.insert(num, Arc::clone(&obj));
        obj
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dictionary, Stream};

    fn stream(len: usize) -> Object {
        Object::Stream(Stream::new(Dictionary::new(), vec![0; len]))
    }

    fn charge(len: usize) -> usize {
        len + STREAM_OVERHEAD
    }

    /// Streams past the budget drop the streams kept first; other objects
    /// stay.
    #[test]
    fn the_oldest_streams_are_dropped_past_the_budget() {
        let cache = ObjectCache::with_stream_budget(2 * charge(100));
        let _ = cache.insert(1, Object::Integer(7));
        let _ = cache.insert(2, stream(100));
        let _ = cache.insert(3, stream(100));
        assert!(cache.get(2).is_some() && cache.get(3).is_some());
        let _ = cache.insert(4, stream(100));
        assert!(cache.get(2).is_none());
        assert!(cache.get(3).is_some() && cache.get(4).is_some());
        assert_eq!(cache.get(1).as_deref(), Some(&Object::Integer(7)));
        let state = cache.state.lock().unwrap();
        assert_eq!(state.stream_bytes, 2 * charge(100));
    }

    /// A stream larger than the budget is handed back and not kept, and
    /// drops nothing.
    #[test]
    fn a_stream_over_the_budget_is_not_kept() {
        let cache = ObjectCache::with_stream_budget(charge(100));
        let _ = cache.insert(1, stream(100));
        let big = cache.insert(2, stream(101));
        assert!(matches!(&*big, Object::Stream(s) if s.content.len() == 101));
        assert!(cache.get(2).is_none());
        assert!(cache.get(1).is_some());
    }

    /// A dropped stream held by a caller stays alive, and is kept again
    /// when parsed again.
    #[test]
    fn a_dropped_stream_outlives_the_cache_entry() {
        let cache = ObjectCache::with_stream_budget(charge(100));
        let held = cache.insert(1, stream(100));
        let _ = cache.insert(2, stream(100));
        assert!(cache.get(1).is_none());
        assert!(matches!(&*held, Object::Stream(s) if s.content.len() == 100));
        let again = cache.insert(1, stream(100));
        assert!(Arc::ptr_eq(&again, &cache.get(1).unwrap()));
        assert!(cache.get(2).is_none());
    }

    /// Streams with empty bodies are bounded in number.
    #[test]
    fn empty_streams_are_charged() {
        let cache = ObjectCache::with_stream_budget(10 * STREAM_OVERHEAD);
        for num in 0..100 {
            let _ = cache.insert(num, stream(0));
        }
        let state = cache.state.lock().unwrap();
        assert_eq!(state.streams.len(), 10);
        assert_eq!(state.objects.len(), 10);
    }

    /// The first object kept for a number is the one every caller gets.
    #[test]
    fn the_first_object_kept_wins() {
        let cache = ObjectCache::default();
        let first = cache.insert(1, Object::Integer(1));
        let second = cache.insert(1, Object::Integer(2));
        assert!(Arc::ptr_eq(&first, &second));
    }
}
