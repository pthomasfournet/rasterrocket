//! The fallback glyph of each shown code of one [`super::PageFace`].
//!
//! A simple font shows one-byte codes whose CID is the code itself, so its
//! resolutions sit in a 256-entry table indexed by the code; a composite
//! font's (code, CID) pairs are sparse in a 32-bit space and sit in a hash
//! map.

use std::collections::HashMap;

use super::super::fallback::FallbackGlyph;

/// Resolution of one shown code: `None` when the code has not been seen,
/// `Some(None)` when the face draws it itself.
type Resolution = Option<Option<FallbackGlyph>>;

/// The fallback glyph of each (code, CID) shown with a face.
pub(super) enum FallbackGlyphs {
    /// Simple font: by one-byte code.
    Codes(Box<[Resolution; 256]>),
    /// Composite font: by (code, CID).
    Pairs(HashMap<(u32, u32), Option<FallbackGlyph>>),
}

impl FallbackGlyphs {
    /// An empty store for a simple font (`simple`) or a composite one.
    pub(super) fn new(simple: bool) -> Self {
        if simple {
            Self::Codes(Box::new([None; 256]))
        } else {
            Self::Pairs(HashMap::new())
        }
    }

    /// The resolution of `code` (CID `cid`); `None` when it has not been
    /// seen.  A simple font's code past one byte is never seen.
    pub(super) fn get(&self, code: u32, cid: u32) -> Resolution {
        match self {
            Self::Codes(table) => usize::try_from(code)
                .ok()
                .and_then(|code| table.get(code).copied())
                .flatten(),
            Self::Pairs(map) => map.get(&(code, cid)).copied(),
        }
    }

    /// Record the resolution of `code` (CID `cid`).  A simple font's code
    /// past one byte is not recorded.
    pub(super) fn insert(&mut self, code: u32, cid: u32, glyph: Option<FallbackGlyph>) {
        match self {
            Self::Codes(table) => {
                if let Some(slot) = usize::try_from(code)
                    .ok()
                    .and_then(|code| table.get_mut(code))
                {
                    *slot = Some(glyph);
                }
            }
            Self::Pairs(map) => {
                let _ = map.insert((code, cid), glyph);
            }
        }
    }

    /// The number of codes seen.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Codes(table) => table.iter().filter(|slot| slot.is_some()).count(),
            Self::Pairs(map) => map.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FallbackGlyphs;

    #[test]
    fn simple_codes_resolve_by_byte() {
        let mut glyphs = FallbackGlyphs::new(true);
        assert_eq!(glyphs.get(65, 65), None);
        glyphs.insert(65, 65, Some((1, 7)));
        glyphs.insert(66, 66, None);
        glyphs.insert(300, 300, Some((0, 1)));
        assert_eq!(glyphs.get(65, 65), Some(Some((1, 7))));
        assert_eq!(glyphs.get(66, 66), Some(None));
        assert_eq!(glyphs.get(300, 300), None, "a simple code is one byte");
        assert_eq!(glyphs.len(), 2);
    }

    #[test]
    fn composite_pairs_resolve_by_code_and_cid() {
        let mut glyphs = FallbackGlyphs::new(false);
        glyphs.insert(0x4E00, 1200, Some((0, 9)));
        assert_eq!(glyphs.get(0x4E00, 1200), Some(Some((0, 9))));
        assert_eq!(glyphs.get(0x4E00, 1201), None);
        assert_eq!(glyphs.len(), 1);
    }
}
