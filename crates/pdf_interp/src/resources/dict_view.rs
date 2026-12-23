//! Typed readers of a dictionary's values that follow indirect references.
//!
//! Any dictionary value, and any element of an array value, may be an
//! indirect reference (ISO 32000-2 §7.3.10).  [`DictView`] pairs a
//! dictionary with the document its references point into; each of its
//! readers resolves the value, and the elements of an array value, before
//! reading them.  A reference to a missing or unreadable object reads as
//! an absent value.

use std::ops::Deref;

use pdf::{Dictionary, Document, Object, Resolved};

use super::obj_to_f64;

/// A dictionary read through the document that holds its referents.
#[derive(Clone, Copy)]
pub(crate) struct DictView<'a> {
    doc: &'a Document,
    dict: &'a Dictionary,
}

impl<'a> DictView<'a> {
    /// `dict`, whose references resolve in `doc`.
    pub(crate) const fn new(doc: &'a Document, dict: &'a Dictionary) -> Self {
        Self { doc, dict }
    }

    /// The document references resolve in.
    pub(crate) const fn doc(self) -> &'a Document {
        self.doc
    }

    /// The dictionary, its values as written.
    pub(crate) const fn dict(self) -> &'a Dictionary {
        self.dict
    }

    /// The value at `key`, at the end of its chain of references; `None`
    /// when the key is absent or a reference in the chain is unreadable.
    pub(crate) fn get(self, key: &[u8]) -> Option<Resolved<'a>> {
        self.doc.resolve(self.dict.get(key)?).ok()
    }

    /// The name at `key`; `None` for a value of another type.
    pub(crate) fn name(self, key: &[u8]) -> Option<Name<'a>> {
        let value = self.get(key)?;
        value.as_name().is_some().then_some(Name(value))
    }

    /// Whether the value at `key` is the name `name`.
    pub(crate) fn name_is(self, key: &[u8], name: &[u8]) -> bool {
        self.name(key).is_some_and(|n| *n == *name)
    }

    /// The integer at `key`, a real truncated toward zero, as
    /// [`Object::as_i64`] reads it.
    pub(crate) fn i64(self, key: &[u8]) -> Option<i64> {
        self.get(key)?.as_i64()
    }

    /// The integral number at `key` in `0..=u32::MAX`, as
    /// [`Object::as_u32`] reads it.
    pub(crate) fn u32(self, key: &[u8]) -> Option<u32> {
        self.get(key)?.as_u32()
    }

    /// The boolean at `key`.
    pub(crate) fn bool(self, key: &[u8]) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    /// The number at `key`, as [`obj_to_f64`] reads it.
    pub(crate) fn f64(self, key: &[u8]) -> Option<f64> {
        obj_to_f64(&*self.get(key)?)
    }

    /// The array at `key`; `None` for a value of another type.
    pub(crate) fn array(self, key: &[u8]) -> Option<Array<'a>> {
        array_of(self.doc, self.dict.get(key)?)
    }

    /// The numbers of the array at `key`, elements that are no number
    /// skipped; empty when the key is absent or holds no array.
    pub(crate) fn numbers(self, key: &[u8]) -> Vec<f64> {
        self.array(key).map_or_default(|a| a.numbers().collect())
    }

    /// The first `n` elements of the array at `key` as numbers; `None`
    /// when the array is absent, shorter, or one of them is no number.
    pub(crate) fn f64_vec(self, key: &[u8], n: usize) -> Option<Vec<f64>> {
        let array = self.array(key)?;
        if array.len() < n {
            return None;
        }
        (0..n).map(|i| array.f64(i)).collect()
    }

    /// The first `N` elements of the array at `key` as numbers; `None`
    /// when the array is absent, shorter, or one of them is no number.
    pub(crate) fn f64_n<const N: usize>(self, key: &[u8]) -> Option<[f64; N]> {
        self.f64_vec(key, N)?.try_into().ok()
    }

    /// The `BBox` rectangle `[llx lly urx ury]`, normalised so that
    /// `llx ≤ urx` and `lly ≤ ury`; `None` when absent or holding fewer
    /// than four numbers.
    pub(crate) fn bbox(self) -> Option<[f64; 4]> {
        let mut r = self.f64_n::<4>(b"BBox")?;
        if r[0] > r[2] {
            r.swap(0, 2);
        }
        if r[1] > r[3] {
            r.swap(1, 3);
        }
        Some(r)
    }

    /// The six numbers of the `Matrix` entry; `None` when absent or
    /// holding fewer than six numbers.
    pub(crate) fn matrix(self) -> Option<[f64; 6]> {
        self.f64_n::<6>(b"Matrix")
    }

    /// The dictionary with every value followed to the end of its chain
    /// of references; a value whose reference is unreadable is dropped.
    pub(crate) fn direct(self) -> Dictionary {
        let mut out = Dictionary::new();
        for (key, value) in self.dict {
            if let Ok(value) = self.doc.resolve(value) {
                out.set(key, Object::clone(&value));
            }
        }
        out
    }
}

/// A name value read by [`DictView::name`]: its bytes.
pub(crate) struct Name<'a>(Resolved<'a>);

impl Deref for Name<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // Constructed only around a name.
        self.0.as_name().unwrap_or_default()
    }
}

/// An array value read by [`DictView::array`], whose elements resolve in
/// the same document.
pub(crate) struct Array<'a> {
    doc: &'a Document,
    value: Resolved<'a>,
}

impl Array<'_> {
    /// The elements as written.
    pub(crate) fn items(&self) -> &[Object] {
        // Constructed only around an array.
        self.value.as_array().unwrap_or_default()
    }

    /// The number of elements.
    pub(crate) fn len(&self) -> usize {
        self.items().len()
    }

    /// Whether the array has no elements.
    pub(crate) fn is_empty(&self) -> bool {
        self.items().is_empty()
    }

    /// Element `i`, at the end of its chain of references.
    pub(crate) fn get(&self, i: usize) -> Option<Resolved<'_>> {
        self.doc.resolve(self.items().get(i)?).ok()
    }

    /// Element `i` as a number.
    pub(crate) fn f64(&self, i: usize) -> Option<f64> {
        number(self.doc, self.items().get(i)?)
    }

    /// The elements, each at the end of its chain of references; an
    /// element whose reference is unreadable is the null object.
    pub(crate) fn resolved(&self) -> Vec<Object> {
        self.items()
            .iter()
            .map(|o| self.doc.resolve(o).map_or(Object::Null, |r| (*r).clone()))
            .collect()
    }

    /// The numbers among the elements, in order; elements that are no
    /// number are skipped.
    pub(crate) fn numbers(&self) -> impl Iterator<Item = f64> + '_ {
        self.items().iter().filter_map(|o| number(self.doc, o))
    }
}

/// The number `obj` holds, directly or at the end of its chain of
/// references, as [`obj_to_f64`] reads it.
pub(crate) fn number(doc: &Document, obj: &Object) -> Option<f64> {
    obj_to_f64(&*doc.resolve(obj).ok()?)
}

/// [`number`], when finite.
pub(crate) fn finite_number(doc: &Document, obj: &Object) -> Option<f64> {
    number(doc, obj).filter(|n| n.is_finite())
}

/// The array `obj` is, directly or at the end of its chain of
/// references.
pub(crate) fn array_of<'a>(doc: &'a Document, obj: &'a Object) -> Option<Array<'a>> {
    let value = doc.resolve(obj).ok()?;
    value.as_array().is_some().then_some(Array { doc, value })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::make_doc_with_objects;

    /// A dictionary whose every value is a reference to objects 4
    /// onwards of a document holding `values`.
    fn indirect(keys: &[&str], values: &[&str]) -> (Document, Dictionary) {
        let objects: Vec<(u32, &str)> = (4..).zip(values.iter().copied()).collect();
        let doc = make_doc_with_objects(&objects);
        let mut dict = Dictionary::new();
        for (key, id) in keys.iter().zip(4..) {
            dict.set(key, Object::Reference((id, 0)));
        }
        (doc, dict)
    }

    #[test]
    fn scalars_resolve() {
        let (doc, dict) = indirect(&["N", "I", "B", "R"], &["/Image", "7", "true", "0.5"]);
        let view = DictView::new(&doc, &dict);
        assert!(view.name_is(b"N", b"Image"));
        assert_eq!(view.i64(b"I"), Some(7));
        assert_eq!(view.u32(b"I"), Some(7));
        assert_eq!(view.bool(b"B"), Some(true));
        assert_eq!(view.f64(b"R"), Some(0.5));
        assert_eq!(view.name(b"I").as_deref(), None);
        assert_eq!(view.i64(b"Missing"), None);
    }

    #[test]
    fn arrays_and_their_elements_resolve() {
        // Object 4 is the array, 5 its indirect element.
        let doc = make_doc_with_objects(&[(4, "[0 5 0 R 10 20]"), (5, "3")]);
        let mut dict = Dictionary::new();
        dict.set("BBox", Object::Reference((4, 0)));
        dict.set(
            "Matrix",
            Object::Array(vec![
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(1),
                Object::Reference((5, 0)),
                Object::Integer(2),
            ]),
        );
        let view = DictView::new(&doc, &dict);
        assert_eq!(view.bbox(), Some([0.0, 3.0, 10.0, 20.0]));
        assert_eq!(view.matrix(), Some([1.0, 0.0, 0.0, 1.0, 3.0, 2.0]));
        assert_eq!(view.numbers(b"BBox"), [0.0, 3.0, 10.0, 20.0]);
        assert_eq!(view.f64_vec(b"BBox", 5), None);
    }

    #[test]
    fn a_broken_reference_reads_as_absent() {
        let doc = make_doc_with_objects(&[(4, "[1 99 0 R]")]);
        let mut dict = Dictionary::new();
        dict.set("A", Object::Reference((4, 0)));
        dict.set("B", Object::Reference((99, 0)));
        let view = DictView::new(&doc, &dict);
        assert_eq!(view.i64(b"B"), None);
        assert_eq!(view.numbers(b"A"), [1.0]);
        assert_eq!(view.f64_n::<2>(b"A"), None);
    }
}
