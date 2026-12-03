//! PDF dictionary newtype.
//!
//! Wraps a `HashMap<Vec<u8>, Object>` with byte-slice accessors
//! (`get(&[u8]) -> Option<&Object>`, `set(K, V)`, etc.) so call sites can use
//! byte literals (`dict.get(b"Type")`) without manual `.as_ref()`.

use std::collections::HashMap;
use std::sync::Arc;

use crate::object::Object;

/// PDF dictionary: a mapping from byte-string keys to [`Object`] values.
///
/// Entries are unordered, as in the file format (ISO 32000-2 §7.3.7 gives
/// dictionary entries no order); iteration order is unspecified.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dictionary(HashMap<Vec<u8>, Object>);

impl Dictionary {
    /// Return an empty dictionary.
    #[must_use]
    pub fn new() -> Self {
        Self(HashMap::new())
    }

    /// Look up `key`. Returns `None` if absent.
    #[must_use]
    pub fn get(&self, key: &[u8]) -> Option<&Object> {
        self.0.get(key)
    }

    /// Mutable lookup.
    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut Object> {
        self.0.get_mut(key)
    }

    /// `true` if `key` is present.
    #[must_use]
    pub fn contains_key(&self, key: &[u8]) -> bool {
        self.0.contains_key(key)
    }

    /// Insert. Returns the previous value if any.
    pub fn insert(&mut self, key: Vec<u8>, value: Object) -> Option<Object> {
        self.0.insert(key, value)
    }

    /// Insert with a string-like key, replacing any previous value.
    pub fn set<K: AsRef<[u8]>>(&mut self, key: K, value: Object) {
        let _ = self.0.insert(key.as_ref().to_vec(), value);
    }

    /// Remove and return.
    pub fn remove(&mut self, key: &[u8]) -> Option<Object> {
        self.0.remove(key)
    }

    /// Number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterate over `(&key, &value)`.
    #[must_use]
    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, Vec<u8>, Object> {
        self.0.iter()
    }

    /// Iterate over keys.
    #[must_use]
    pub fn keys(&self) -> std::collections::hash_map::Keys<'_, Vec<u8>, Object> {
        self.0.keys()
    }

    /// Iterate mutably over values.
    pub fn values_mut(&mut self) -> std::collections::hash_map::ValuesMut<'_, Vec<u8>, Object> {
        self.0.values_mut()
    }
}

impl<'a> IntoIterator for &'a Dictionary {
    type Item = (&'a Vec<u8>, &'a Object);
    type IntoIter = std::collections::hash_map::Iter<'a, Vec<u8>, Object>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl FromIterator<(Vec<u8>, Object)> for Dictionary {
    fn from_iter<T: IntoIterator<Item = (Vec<u8>, Object)>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl From<HashMap<Vec<u8>, Object>> for Dictionary {
    fn from(map: HashMap<Vec<u8>, Object>) -> Self {
        Self(map)
    }
}

#[expect(
    clippy::implicit_hasher,
    reason = "the dictionary stores a default-hasher map; this conversion \
              moves that map out without rehashing"
)]
impl From<Dictionary> for HashMap<Vec<u8>, Object> {
    fn from(d: Dictionary) -> Self {
        d.0
    }
}

/// A dictionary read without copying it: one the caller holds, or a
/// dictionary object or stream dictionary shared with the document's object
/// cache.  Dereferences to the [`Dictionary`].
#[derive(Debug, Clone)]
pub struct DictRef<'a>(DictSource<'a>);

#[derive(Debug, Clone)]
enum DictSource<'a> {
    Direct(&'a Dictionary),
    /// An [`Object::Dictionary`] or an [`Object::Stream`]; no other variant
    /// is stored.
    Shared(Arc<Object>),
}

impl<'a> DictRef<'a> {
    /// The dictionary `dict`, borrowed.
    #[must_use]
    pub const fn direct(dict: &'a Dictionary) -> Self {
        Self(DictSource::Direct(dict))
    }

    /// The dictionary of the shared object `obj`: the object itself when it
    /// is a dictionary, its dictionary when it is a stream, else `None`.
    #[must_use]
    pub fn shared(obj: Arc<Object>) -> Option<DictRef<'static>> {
        matches!(*obj, Object::Dictionary(_) | Object::Stream(_))
            .then_some(DictRef(DictSource::Shared(obj)))
    }

    /// The dictionary as an owned value, copied unless this holds the only
    /// reference to a shared object.
    #[must_use]
    pub fn into_owned(self) -> Dictionary {
        match self.0 {
            DictSource::Direct(dict) => dict.clone(),
            DictSource::Shared(obj) => match Arc::unwrap_or_clone(obj) {
                Object::Dictionary(dict) => dict,
                Object::Stream(stream) => stream.dict,
                _ => Dictionary::new(),
            },
        }
    }
}

impl std::ops::Deref for DictRef<'_> {
    type Target = Dictionary;

    fn deref(&self) -> &Dictionary {
        match &self.0 {
            DictSource::Direct(dict) => dict,
            DictSource::Shared(obj) => match &**obj {
                Object::Dictionary(dict) => dict,
                Object::Stream(stream) => &stream.dict,
                _ => unreachable!("a shared `DictRef` holds a dictionary or a stream"),
            },
        }
    }
}

impl AsRef<Dictionary> for DictRef<'_> {
    fn as_ref(&self) -> &Dictionary {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_with_byte_literal() {
        let mut d = Dictionary::new();
        d.set("Type", Object::Name(b"Page".to_vec()));
        // The whole point: byte literal lookup, no .as_ref() needed.
        assert!(d.get(b"Type").is_some());
        assert!(d.get(b"Missing").is_none());
    }
}
