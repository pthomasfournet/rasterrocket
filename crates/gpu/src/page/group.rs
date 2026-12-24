//! Transparency groups.
//!
//! The commands pushed between [`PageCommands::begin_group`] and
//! [`PageCommands::end_group`] paint one group: a pixel `(r, g, b, a)` of
//! the page's depth that starts transparent, `(0, 0, 0, 0)`, and that the
//! group's commands composite into in place of the page's.  When the group
//! ends, its pixel composites into the pixel below it: the enclosing
//! group's, or the page's.  Groups nest [`PAGE_GROUP_DEPTH`] deep.  A
//! group's commands hide no item below them, and an image inside a group
//! never composites directly.
//!
//! With `M = 2^bits − 1` and `div_max(v) = v / M` rounded to nearest, a
//! command of colour `c_src`, constant alpha `a_input` and shape `s`
//! composites into a group pixel `(c_dst, a_dst)` as the CPU's
//! antialiasing pipe on a bitmap with an alpha plane:
//!
//! ```text
//! a_src = div_max(a_input · s)
//! a_src = M:               c = c_src, a = M
//! a_src = 0 and a_dst = 0: c = 0,     a = 0
//! otherwise:               a = a_src + a_dst − div_max(a_src · a_dst)
//!                          c = ((a − a_src) · c_dst + a_src · c_src) / a
//! ```
//!
//! the quotient truncated.  A group pixel `(c_g, a_g)` with `a_g ≠ 0`
//! composites into the pixel below as a command of colour `c_g` and shape
//! `a_g` at the group's constant alpha: by the formula above into a group
//! pixel, and into the page's opaque pixel as
//! `div_max((M − a_src) · c_dst + a_src · c_g)`.  A group composited into
//! the page under a soft mask is then blended back, inside the mask's
//! rectangle, toward the page pixel before it by the mask's value, as an
//! object's pixels are ([`PageCommands::begin_object`]).
//!
//! Record, in the modifier words: `[parent, depth, a_input, plane, x0,
//! y0, x1, y1]`: `parent` one more than the word of the enclosing group's
//! record, 0 for none; `depth` the number of groups open with it, from 1;
//! `a_input` the constant alpha of its composite; `plane` one more than
//! the word of its mask's plane, 0 for none; and the mask's inclusive
//! rectangle `(x0, y0)–(x1, y1)`, `x1 < x0` without a mask.

use super::path::TILE_PIXELS;
use super::reference::div_max;
use super::{
    Counts, PAGE_COMMANDS_MAX_BYTES, PageCommands, PageCommandsError, PixelBounds, PlaneId, index,
};

/// The most transparency groups open at once.
pub const PAGE_GROUP_DEPTH: usize = 4;

/// Words of a group's record.
const GROUP_WORDS: usize = 8;

/// The rectangle of no pixel.
const NO_RECT: PixelBounds = PixelBounds {
    x0: 1,
    y0: 0,
    x1: 0,
    y1: 0,
};

/// The soft mask a group composites under: the group's composite is
/// blended back by `plane`'s values within the inclusive rectangle `rect`.
#[derive(Clone, Copy, Debug)]
pub struct GroupMask {
    /// The mask's values.
    pub plane: PlaneId,
    /// The pixels the mask applies to.
    pub rect: PixelBounds,
}

/// A group's record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GroupRecord {
    /// One more than the word of the enclosing group's record, 0 for none.
    pub parent: u32,
    /// The groups open with it, itself included.
    pub depth: u32,
    /// The constant alpha of its composite.
    pub a_input: u32,
    /// One more than the word of its mask's plane, 0 for none.
    pub plane: u32,
    /// The mask's rectangle; `x1 < x0` without a mask.
    pub rect: PixelBounds,
}

impl PageCommands {
    /// Start a transparency group composited at constant alpha `a_input`,
    /// under `mask` if any: the commands pushed until [`Self::end_group`]
    /// paint the group.
    ///
    /// # Errors
    ///
    /// [`PageCommandsError::Unnestable`] inside a soft-masked object, and
    /// for a masked group inside a group;
    /// [`PageCommandsError::GroupDepth`] when [`PAGE_GROUP_DEPTH`] groups
    /// are open; otherwise as [`Self::push_coverage`].  The page is
    /// unchanged then.
    ///
    /// # Panics
    ///
    /// When `a_input` exceeds the page's depth.
    pub fn begin_group(
        &mut self,
        a_input: u16,
        mask: Option<GroupMask>,
    ) -> Result<(), PageCommandsError> {
        assert!(
            a_input <= self.depth.max_sample(),
            "begin_group: alpha {a_input} exceeds {} bits",
            self.depth.bits()
        );
        let open = self.modifiers.group;
        if self.modifiers.object.is_some() || (mask.is_some() && open.is_some()) {
            return Err(PageCommandsError::Unnestable);
        }
        if self.group_depth() >= PAGE_GROUP_DEPTH {
            return Err(PageCommandsError::GroupDepth);
        }
        let more = Counts {
            mod_words: GROUP_WORDS,
            ..Counts::ZERO
        };
        if self.bytes_with(more) > PAGE_COMMANDS_MAX_BYTES {
            return Err(PageCommandsError::TooLarge);
        }
        let word = index(self.mod_words.len())?;
        index(self.mod_words.len() + GROUP_WORDS).map(drop)?;
        self.mod_words.try_reserve(GROUP_WORDS)?;
        let depth = self.modifiers.group_depth + 1;
        let (plane, rect) = mask.map_or((0, NO_RECT), |m| (m.plane.word + 1, m.rect));
        self.mod_words.extend([
            open.map_or(0, |w| w + 1),
            u32::from(depth),
            u32::from(a_input),
            plane,
            rect.x0.cast_unsigned(),
            rect.y0.cast_unsigned(),
            rect.x1.cast_unsigned(),
            rect.y1.cast_unsigned(),
        ]);
        self.modifiers.group = Some(word);
        self.modifiers.group_depth = depth;
        Ok(())
    }

    /// End the innermost group started by [`Self::begin_group`], if any.
    pub fn end_group(&mut self) {
        let Some(word) = self.modifiers.group else {
            return;
        };
        self.modifiers.group = self.group_record(word).parent.checked_sub(1);
        self.modifiers.group_depth -= 1;
    }

    /// Set the rectangle the mask of the innermost open group applies to;
    /// `None` leaves its composite unmasked.  Nothing for a group started
    /// without a mask, and when no group is open.
    pub fn set_group_mask_rect(&mut self, rect: Option<PixelBounds>) {
        let Some(word) = self.modifiers.group else {
            return;
        };
        if self.group_record(word).plane == 0 {
            return;
        }
        let rect = rect.unwrap_or(NO_RECT);
        self.mod_words[word as usize + GROUP_WORDS - 4..][..4].copy_from_slice(&[
            rect.x0.cast_unsigned(),
            rect.y0.cast_unsigned(),
            rect.x1.cast_unsigned(),
            rect.y1.cast_unsigned(),
        ]);
    }

    /// The number of groups open now.
    #[must_use]
    pub const fn group_depth(&self) -> usize {
        self.modifiers.group_depth as usize
    }

    /// The group record at modifier word `word`.
    pub(super) fn group_record(&self, word: u32) -> GroupRecord {
        let [parent, depth, a_input, plane, x0, y0, x1, y1] = *self.mod_words[word as usize..]
            .first_chunk::<GROUP_WORDS>()
            .expect("a group record");
        GroupRecord {
            parent,
            depth,
            a_input,
            plane,
            rect: PixelBounds {
                x0: x0.cast_signed(),
                y0: y0.cast_signed(),
                x1: x1.cast_signed(),
                y1: y1.cast_signed(),
            },
        }
    }
}

impl PageCommands {
    /// The value at pixel `(x, y)` of the mask of `group`, or `None`
    /// without a mask or outside its rectangle.
    pub(super) fn group_mask(&self, group: &GroupRecord, x: i32, y: i32) -> Option<u16> {
        self.plane_value(group.plane.checked_sub(1)?, group.rect, x, y)
    }
}

/// The source alpha of a paint of shape `shape` at constant alpha
/// `a_input`, samples of `bits` bits.
pub(super) const fn group_alpha(a_input: u32, shape: u32, bits: u32) -> u32 {
    div_max(a_input * shape, bits)
}

/// Composite the colour `src` at source alpha `a_src`, samples of `bits`
/// bits, into the group pixel `dst`, `[r, g, b, a]`.
pub(super) fn composite_alpha(dst: &mut [u16; 4], src: [u32; 3], a_src: u32, bits: u32) {
    let max = (1u32 << bits) - 1;
    let sample = |v: u32| u16::try_from(v).expect("a composite is a sample");
    let a_dst = u32::from(dst[3]);
    if a_src == max {
        let [r, g, b] = src.map(sample);
        *dst = [r, g, b, sample(max)];
        return;
    }
    if a_src == 0 && a_dst == 0 {
        *dst = [0; 4];
        return;
    }
    // At least max(a_src, a_dst), which is not 0 here.
    let a = a_src + a_dst - div_max(a_src * a_dst, bits);
    for (d, s) in dst.iter_mut().zip(src) {
        *d = sample(((a - a_src) * u32::from(*d) + a_src * s) / a);
    }
    dst[3] = sample(a);
}

/// The group pixels of one tile, row-major.
pub(super) type Layer = [[u16; 4]; TILE_PIXELS];

/// The groups open at an item of a tile, outermost first, and their
/// pixels.
#[derive(Default)]
pub(super) struct GroupStack {
    /// One more than the word of each open group's record.
    open: Vec<u32>,
    layers: Vec<Layer>,
}

impl GroupStack {
    /// The pixels of the innermost open group, `None` when none is open.
    pub(super) fn top(&mut self) -> Option<&mut Layer> {
        self.layers.last_mut()
    }

    /// Make `group` (one more than its record's word, 0 for none) the
    /// innermost open group of `page`: the open groups that do not enclose
    /// it close, innermost first, each compositing into the group below it
    /// or, the outermost, through `onto_page`; then the groups enclosing it
    /// that are not open open, transparent.
    pub(super) fn switch(
        &mut self,
        page: &PageCommands,
        group: u32,
        bits: u32,
        onto_page: &mut dyn FnMut(&GroupRecord, &Layer),
    ) {
        if self.open.last().copied().unwrap_or(0) == group {
            return;
        }
        let mut chain = Vec::new();
        let mut g = group;
        while let Some(word) = g.checked_sub(1) {
            chain.push(g);
            g = page.group_record(word).parent;
        }
        chain.reverse();
        let kept = self
            .open
            .iter()
            .zip(&chain)
            .take_while(|(a, b)| a == b)
            .count();
        while self.open.len() > kept {
            let (Some(closing), Some(layer)) = (self.open.pop(), self.layers.pop()) else {
                break;
            };
            let record = page.group_record(closing - 1);
            let Some(below) = self.layers.last_mut() else {
                onto_page(&record, &layer);
                continue;
            };
            for (d, s) in below.iter_mut().zip(&layer) {
                let [r, g, b, a] = s.map(u32::from);
                if a != 0 {
                    composite_alpha(d, [r, g, b], group_alpha(record.a_input, a, bits), bits);
                }
            }
        }
        for &g in &chain[kept..] {
            self.open.push(g);
            self.layers.push([[0; 4]; TILE_PIXELS]);
        }
    }
}

#[cfg(test)]
mod tests;
