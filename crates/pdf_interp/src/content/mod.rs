//! PDF content stream parsing: tokenizer → operand stack → typed operators.

use std::borrow::Cow;

pub(crate) mod operands;
pub(crate) mod operator;
pub(crate) mod tokenizer;

pub use operator::{Operator, TextArrayElement};
pub use tokenizer::{InlineComponents, Tokenizer};

/// The most operands kept for an operator: those before the last
/// `MAX_OPERANDS` of a run are stray and dropped.  The longest operand list
/// of the grammar is that of `scn` in a `DeviceN` space, 32 components and
/// a name (PDF §8.6.6.5, Annex C).
const MAX_OPERANDS: usize = 1024;

/// The decoded operators of a content stream, in order, read from the
/// source as they are asked for.
///
/// - Unrecognised operator keywords become [`Operator::Unknown`].
/// - Operand tokens that do not match the expected type for an operator are
///   treated as zero/empty (lenient).
/// - Stray operands with no following operator are silently discarded.
///
/// Names and strings borrow from the source where they need no decoding.
/// The iterator holds the operands of the operator being read and nothing
/// of the operators already returned.
pub struct Operators<'a, 'c> {
    tokens: Tokenizer<'a, 'c>,
    operands: Vec<tokenizer::Token<'a>>,
}

impl<'a> Operators<'a, 'static> {
    /// The operators of `src`.  An inline image whose colour space is named
    /// from the resources has its data length computed only through
    /// [`Self::with_inline_components`].
    #[must_use]
    pub const fn new(src: &'a [u8]) -> Self {
        Self {
            tokens: Tokenizer::new(src),
            operands: Vec::new(),
        }
    }
}

impl<'a> Operators<'a, '_> {
    /// The same operators, resolving an inline image's named colour space
    /// to its component count through `components`, when given (see
    /// [`Tokenizer::with_inline_components`]).
    #[must_use]
    pub fn with_inline_components<'d>(
        self,
        components: Option<InlineComponents<'d>>,
    ) -> Operators<'a, 'd> {
        Operators {
            tokens: self.tokens.with_inline_components(components),
            operands: self.operands,
        }
    }
}

impl<'a> Iterator for Operators<'a, '_> {
    type Item = Operator<'a>;

    fn next(&mut self) -> Option<Operator<'a>> {
        loop {
            match self.tokens.next()? {
                tokenizer::Token::Op(kw) => return Some(operator::decode(kw, &mut self.operands)),
                tokenizer::Token::InlineImage { params, data } => {
                    // The tokenizer consumed BI..ID..EI and emits a single token;
                    // any preceding operands are stray — clear them.
                    self.operands.clear();
                    return Some(Operator::InlineImage {
                        params: Cow::Borrowed(params),
                        data: Cow::Borrowed(data),
                    });
                }
                other => {
                    if self.operands.len() >= 2 * MAX_OPERANDS {
                        let _ = self.operands.drain(..MAX_OPERANDS);
                    }
                    self.operands.push(other);
                }
            }
        }
    }
}

/// Parse a raw content stream byte slice into a `Vec` of its decoded
/// operators (see [`Operators`]).
///
/// An inline image whose colour space is named from the resources has its
/// data length computed only through [`parse_with`].
#[must_use]
pub fn parse(src: &[u8]) -> Vec<Operator<'_>> {
    parse_with(src, None)
}

/// [`parse`], resolving an inline image's named colour space to its
/// component count through `components` (see
/// [`Tokenizer::with_inline_components`]).
#[must_use]
pub fn parse_with<'a>(
    src: &'a [u8],
    components: Option<InlineComponents<'_>>,
) -> Vec<Operator<'a>> {
    Operators::new(src)
        .with_inline_components(components)
        .collect()
}

/// The operators `ops` yields, owned, and the bytes they hold (each its
/// `size_of` and its heap), when those are at most `limit`; `None` once
/// they exceed it.  Nothing past the limit is collected.
pub(crate) fn collect_owned<'o>(
    ops: impl Iterator<Item = Operator<'o>>,
    limit: usize,
) -> Option<(Vec<Operator<'static>>, usize)> {
    let mut bytes = 0_usize;
    let mut owned = Vec::new();
    for op in ops {
        let op = op.into_owned();
        bytes = bytes
            .saturating_add(size_of::<Operator<'static>>())
            .saturating_add(op.heap_bytes());
        if bytes > limit {
            return None;
        }
        owned.push(op);
    }
    Some((owned, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_owned_stops_at_its_limit() {
        let one = size_of::<Operator<'static>>();
        let (ops, bytes) = collect_owned(Operators::new(b"n n n"), 3 * one).expect("fits");
        assert_eq!((ops.len(), bytes), (3, 3 * one));
        assert!(collect_owned(Operators::new(b"n n n"), 3 * one - 1).is_none());
        // An operand buffer counts beyond the operator itself.
        let (_, text) = collect_owned(Operators::new(b"(abc) Tj"), usize::MAX).expect("fits");
        assert!(text > one);
    }

    /// Operands before the last of a run are dropped as the run is read;
    /// the operator takes the last of them.
    #[test]
    fn a_run_of_operands_is_held_to_its_end() {
        let mut src = b"7 ".repeat(100 * MAX_OPERANDS);
        src.extend_from_slice(b"1 2 m 3 4 l");
        let mut ops = Operators::new(&src);
        assert!(matches!(ops.next(), Some(Operator::MoveTo(1.0, 2.0))));
        assert!(ops.operands.capacity() <= 4 * MAX_OPERANDS);
        assert!(matches!(ops.next(), Some(Operator::LineTo(3.0, 4.0))));
        assert!(ops.next().is_none());
    }

    /// The operators are those of [`parse`], one at a time.
    #[test]
    fn operators_are_read_in_order() {
        let src = b"q 1 0 0 1 5 6 cm /Im Do Q BI /W 1 /H 1 /CS /G /BPC 8 ID P EI n";
        let ops: Vec<_> = Operators::new(src).collect();
        assert_eq!(ops.len(), 6);
        assert_eq!(format!("{ops:?}"), format!("{:?}", parse(src)));
    }
}
