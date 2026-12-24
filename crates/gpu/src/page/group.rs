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
//! A group started by [`PageCommands::begin_group_under`] composites
//! under a blend mode, and a command pushed inside a group under one
//! blends with the group's pixel, united with the group's backdrop when
//! the group is not isolated (see [`BlendMode`]).  The page group
//! ([`PageCommands::begin_page_group`]) holds every command of a page
//! painted as a group: its pixel composites onto the paper `w` as
//! `(c_g · a_g + w · (M − a_g)) / M`, the quotient truncated.
//!
//! Record, in the modifier words: `[parent, depth, a_input, plane, x0,
//! y0, x1, y1, blend, flags]`: `parent` one more than the word of the
//! enclosing group's record, 0 for none; `depth` the number of groups open
//! with it, from 1; `a_input` the constant alpha of its composite; `plane`
//! one more than the word of its mask's plane, 0 for none; the mask's
//! inclusive rectangle `(x0, y0)–(x1, y1)`, `x1 < x0` without a mask;
//! `blend` the word of the blend mode of its composite; and `flags`: bit 0
//! for a group that is not isolated, bit 1 for the page group.

use super::blend::{NORMAL, backdrop_over, composite_blend};
use super::path::TILE_PIXELS;
use super::reference::{TileOut, div_max};
use super::{
    BlendMode, Counts, PAGE_COMMANDS_MAX_BYTES, PageCommands, PageCommandsError, PixelBounds,
    PlaneId, index,
};

/// The most transparency groups open at once.
pub const PAGE_GROUP_DEPTH: usize = 4;

/// Words of a group's record.
const GROUP_WORDS: usize = 10;

/// The word of a record's mask rectangle within it.
const RECT_WORD: usize = 4;

/// [`GroupRecord::flags`] of a group that is not isolated: a blend mode
/// painted into it reads its backdrop.
pub(super) const GROUP_BACKDROP: u32 = 1;

/// [`GroupRecord::flags`] of the page group.
pub(super) const GROUP_PAGE: u32 = 2;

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
    /// The word of the blend mode of its composite.
    pub blend: u32,
    /// [`GROUP_BACKDROP`], [`GROUP_PAGE`].
    pub flags: u32,
}

impl PageCommands {
    /// Start an isolated transparency group composited at constant alpha
    /// `a_input` under `Normal`, under `mask` if any: the commands pushed
    /// until [`Self::end_group`] paint the group.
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
        self.begin_group_under(a_input, mask, BlendMode::Normal, true)
    }

    /// [`Self::begin_group`] of a group composited under the blend mode
    /// `blend`; a blend mode painted into a group that is not `isolated`
    /// reads the group's backdrop.
    ///
    /// # Errors
    ///
    /// As [`Self::begin_group`].
    ///
    /// # Panics
    ///
    /// As [`Self::begin_group`].
    pub fn begin_group_under(
        &mut self,
        a_input: u16,
        mask: Option<GroupMask>,
        blend: BlendMode,
        isolated: bool,
    ) -> Result<(), PageCommandsError> {
        let flags = if isolated { 0 } else { GROUP_BACKDROP };
        self.open_group(a_input, mask, blend, flags)
    }

    /// Start the page group: the commands pushed until [`Self::end_group`]
    /// paint an isolated group that composites onto the paper.
    ///
    /// # Errors
    ///
    /// [`PageCommandsError::Unnestable`] inside a group or a soft-masked
    /// object; otherwise as [`Self::push_coverage`].  The page is
    /// unchanged then.
    pub fn begin_page_group(&mut self) -> Result<(), PageCommandsError> {
        if self.modifiers.group.is_some() {
            return Err(PageCommandsError::Unnestable);
        }
        self.open_group(self.depth.max_sample(), None, BlendMode::Normal, GROUP_PAGE)
    }

    /// Start a group of record flags `flags`.
    fn open_group(
        &mut self,
        a_input: u16,
        mask: Option<GroupMask>,
        blend: BlendMode,
        flags: u32,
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
            blend.word(),
            flags,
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
        self.mod_words[word as usize + RECT_WORD..][..4].copy_from_slice(&[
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
        let [parent, depth, a_input, plane, x0, y0, x1, y1, blend, flags] = *self.mod_words
            [word as usize..]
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
            blend,
            flags,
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
    /// Each open group's record flags.
    flags: Vec<u32>,
    layers: Vec<Layer>,
}

impl GroupStack {
    /// Whether no group is open.
    pub(super) const fn is_empty(&self) -> bool {
        self.open.is_empty()
    }

    /// The backdrop at pixel `i` of the innermost open group, over the
    /// page pixel `paper`; `None` for an isolated group.
    fn backdrop(&self, i: usize, paper: [u16; 3], bits: u32) -> Option<[u16; 4]> {
        let max = u16::try_from((1u32 << bits) - 1).expect("a sample");
        let mut backdrop = None;
        for (level, flags) in self.flags.iter().enumerate() {
            backdrop = (flags & GROUP_BACKDROP != 0).then(|| {
                level.checked_sub(1).map_or_else(
                    || [paper[0], paper[1], paper[2], max],
                    |below| backdrop_over(self.layers[below][i], backdrop, bits),
                )
            });
        }
        backdrop
    }

    /// Composite the colour `src` at source alpha `a_src` under the blend
    /// mode `mode` into pixel `i` of the innermost open group, which
    /// exists; `paper` is the page's pixel there.
    pub(super) fn paint(
        &mut self,
        i: usize,
        src: [u32; 3],
        a_src: u32,
        mode: u32,
        paper: [u16; 3],
        bits: u32,
    ) {
        let backdrop = (mode != NORMAL)
            .then(|| self.backdrop(i, paper, bits))
            .flatten();
        let Some(layer) = self.layers.last_mut() else {
            return;
        };
        if mode == NORMAL {
            composite_alpha(&mut layer[i], src, a_src, bits);
        } else {
            composite_blend(&mut layer[i], src, a_src, mode, backdrop, bits);
        }
    }

    /// Make `group` (one more than its record's word, 0 for none) the
    /// innermost open group of the page of `tile`: the open groups that
    /// do not enclose it close, innermost first, each compositing into
    /// the group below it or, the outermost, onto the page's pixels in
    /// `tile`; then the groups enclosing it that are not open open,
    /// transparent.
    pub(super) fn switch(&mut self, group: u32, tile: &mut TileOut<'_>) {
        if self.open.last().copied().unwrap_or(0) == group {
            return;
        }
        let (page, bits) = (tile.page, tile.bits);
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
            let (Some(closing), Some(_), Some(layer)) =
                (self.open.pop(), self.flags.pop(), self.layers.pop())
            else {
                break;
            };
            let record = page.group_record(closing - 1);
            if self.is_empty() {
                tile.close_group(&record, &layer);
                continue;
            }
            for (i, s) in layer.iter().enumerate() {
                let [r, g, b, a] = s.map(u32::from);
                if a != 0 {
                    let a_src = group_alpha(record.a_input, a, bits);
                    let paper = tile.pixel(i).unwrap_or_default();
                    self.paint(i, [r, g, b], a_src, record.blend, paper, bits);
                }
            }
        }
        for &g in &chain[kept..] {
            self.open.push(g);
            self.flags.push(page.group_record(g - 1).flags);
            self.layers.push([[0; 4]; TILE_PIXELS]);
        }
    }
}

#[cfg(test)]
mod tests;
