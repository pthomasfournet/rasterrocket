//! Bitmap representation for JBIG2 decoding.
//!
//! "The variable whose value is the result of this decoding procedure is shown
//! in Table 3." (6.2.3)
//!
//! "GBREG - The decoded region bitmap." (Table 3)

use crate::budget::{Budget, try_reserve};
use crate::decode::CombinationOperator;
use crate::error::{OverflowError, Result, bail};
use alloc::vec::Vec;
use core::ops::Range;

// To guard better against malicious files, we limit bitmap dimensions
// to `u16::MAX`, which should be more than enough.
pub(crate) const MAX_DIMENSION: u32 = u16::MAX as u32;

/// Upper bound on the width of a [`Bitmap::new_wide`] bitmap, which keeps
/// its pixel coordinates plus offsets within `i32`.
const MAX_WIDE_WIDTH: u32 = 1 << 22;

/// The underlying word type for packed pixel storage.
/// Change this to `u32` to switch back to 32-bit words.
pub(crate) type Word = u32;

pub(crate) const WORD_BITS: u32 = Word::BITS;
pub(crate) const WORD_SHIFT: u32 = WORD_BITS - 1;

/// A decoded bitmap with position information.
///
/// "Pixels decoded by the MMR decoder having the value 'black' shall be treated
/// as having the value 1. Pixels decoded by the MMR decoder having the value
/// 'white' shall be treated as having the value 0." (6.2.6)
#[derive(Debug, Default)]
pub(crate) struct Bitmap {
    /// Width in pixels.
    pub(crate) width: u32,
    /// Height in pixels.
    pub(crate) height: u32,
    /// Number of words per row.
    pub(crate) stride: u32,
    /// Packed pixel data, one bit per pixel, row-major order.
    /// Each row is padded to a word boundary.
    pub(crate) data: Vec<Word>,
    /// "This four-byte field gives the horizontal offset in pixels of the bitmap
    /// encoded in this segment relative to the page bitmap." (7.4.1.3)
    pub(crate) x_location: i32,
    /// "This four-byte field gives the vertical offset in pixels of the bitmap
    /// encoded in this segment relative to the page bitmap." (7.4.1.4)
    pub(crate) y_location: i32,
}

impl Bitmap {
    /// Create a new bitmap filled with white pixels (false), charged to
    /// `budget`.
    ///
    /// The bitmap is positioned at (0, 0).
    pub(crate) fn new(width: u32, height: u32, budget: &Budget) -> Result<Self> {
        Self::new_with(width, height, 0, 0, false, budget)
    }

    /// Like [`Bitmap::new`], but bounded by area (65 535² pixels) and a
    /// width of 2^22 instead of 65 535 per side.
    pub(crate) fn new_wide(width: u32, height: u32, budget: &Budget) -> Result<Self> {
        if width > MAX_WIDE_WIDTH
            || height > MAX_DIMENSION
            || u64::from(width) * u64::from(height) > u64::from(MAX_DIMENSION).pow(2)
        {
            bail!(OverflowError::BitmapDimension);
        }

        let stride = width.div_ceil(WORD_BITS);

        Ok(Self {
            width,
            height,
            stride,
            data: budget.filled_vec(stride as usize * height as usize, 0)?,
            x_location: 0,
            y_location: 0,
        })
    }

    /// Create a new bitmap with full configuration, charged to `budget`.
    pub(crate) fn new_with(
        width: u32,
        height: u32,
        x_location: i32,
        y_location: i32,
        default_pixel: bool,
        budget: &Budget,
    ) -> Result<Self> {
        if width > MAX_DIMENSION || height > MAX_DIMENSION {
            bail!(OverflowError::BitmapDimension);
        }

        let stride = width.div_ceil(WORD_BITS);
        let default_word: Word = if default_pixel { !0 } else { 0 };
        let data = budget.filled_vec(stride as usize * height as usize, default_word)?;
        let mut bitmap = Self {
            width,
            height,
            stride,
            data,
            x_location,
            y_location,
        };

        if default_pixel {
            bitmap.clear_padding();
        }

        Ok(bitmap)
    }

    pub(crate) fn reinitialize(
        &mut self,
        width: u32,
        height: u32,
        default_pixel: bool,
    ) -> Result<()> {
        if width > MAX_DIMENSION || height > MAX_DIMENSION {
            bail!(OverflowError::BitmapDimension);
        }

        let stride = width.div_ceil(WORD_BITS);
        let default_word: Word = if default_pixel { !0 } else { 0 };
        self.width = width;
        self.height = height;
        self.stride = stride;
        self.x_location = 0;
        self.y_location = 0;
        let len = stride as usize * height as usize;
        self.data.clear();
        try_reserve(&mut self.data, len)?;
        self.data.resize(len, default_word);

        if default_pixel {
            self.clear_padding();
        }

        Ok(())
    }

    fn clear_padding(&mut self) {
        let trailing = self.width % WORD_BITS;
        if trailing == 0 {
            return;
        }

        let mask: Word = !0 << (WORD_BITS - trailing);
        for row in self.data.chunks_exact_mut(self.stride as usize) {
            if let Some(last) = row.last_mut() {
                *last &= mask;
            }
        }
    }

    /// Get a pixel value at (x, y).
    #[inline]
    pub(crate) fn get_pixel(&self, x: u32, y: u32) -> u8 {
        if x >= self.width || y >= self.height {
            return 0;
        }

        let word_idx = (y * self.stride + x / WORD_BITS) as usize;
        let bit_pos = WORD_SHIFT - (x % WORD_BITS);
        ((self.data[word_idx] >> bit_pos) & 1) as u8
    }

    /// Set a pixel value at (x, y).
    #[inline]
    pub(crate) fn set_pixel(&mut self, x: u32, y: u32, value: u8) {
        if x >= self.width || y >= self.height {
            return;
        }

        let word_idx = (y * self.stride + x / WORD_BITS) as usize;
        let bit_pos = WORD_SHIFT - (x % WORD_BITS);
        self.data[word_idx] |= (value as Word) << bit_pos;
    }

    /// Combine another bitmap into this one at a specific location.
    ///
    /// "These operators describe how the segment's bitmap is to be combined with
    /// the page bitmap." (7.4.1.5)
    ///
    /// Pixels outside the destination bitmap are ignored.
    pub(crate) fn combine(&mut self, other: &Self, x: i32, y: i32, operator: CombinationOperator) {
        let dest_x_start = x.max(0);
        let dest_x_end = x.saturating_add(other.width as i32).min(self.width as i32);

        if dest_x_start >= dest_x_end {
            return;
        }

        let (src_y_start, src_y_end) = Self::clipped_span(self.height, other.height, y);

        if src_y_start >= src_y_end {
            return;
        }

        let dest_x = dest_x_start as u32..dest_x_end as u32;
        let src_y = src_y_start..src_y_end;

        match operator {
            CombinationOperator::Or => self.combine_with(other, x, y, dest_x, src_y, |d, s| d | s),
            CombinationOperator::And => self.combine_with(other, x, y, dest_x, src_y, |d, s| d & s),
            CombinationOperator::Xor => self.combine_with(other, x, y, dest_x, src_y, |d, s| d ^ s),
            CombinationOperator::Xnor => {
                self.combine_with(other, x, y, dest_x, src_y, |d, s| !(d ^ s));
            }
            CombinationOperator::Replace => {
                self.combine_with(other, x, y, dest_x, src_y, |_, s| s);
            }
        }
    }

    /// Combine the rows `src_y` of `other`, placed at (`x`, `y`), into the
    /// columns `dest_x` with `op`. Both ranges are non-empty and lie within
    /// both bitmaps.
    #[inline(always)]
    fn combine_with(
        &mut self,
        other: &Self,
        x: i32,
        y: i32,
        dest_x: Range<u32>,
        src_y: Range<u32>,
        op: impl Fn(Word, Word) -> Word,
    ) {
        let first_word = (dest_x.start / WORD_BITS) as usize;
        let last_word = ((dest_x.end - 1) / WORD_BITS) as usize;
        let first_mask = Word::MAX >> (dest_x.start % WORD_BITS);
        let last_mask = !Word::MAX.unbounded_shr(dest_x.end - last_word as u32 * WORD_BITS);
        // Destination word `w` takes its pixels from source words
        // `w - word_offset - 1` and `w - word_offset`, shifted right.
        let word_offset = x.div_euclid(WORD_BITS as i32) as isize;
        let shift = x.rem_euclid(WORD_BITS as i32) as u32;
        let align = |previous: Word, word: Word| {
            (((u64::from(previous) << WORD_BITS) | u64::from(word)) >> shift) as Word
        };
        let apply = |d: &mut Word, s: Word, mask: Word| *d = (*d & !mask) | (op(*d, s) & mask);

        let dest_stride = self.stride as usize;
        let src_stride = other.stride as usize;
        let dest_y = (i64::from(y) + i64::from(src_y.start)) as usize;
        let dest_rows = self.data[dest_y * dest_stride..].chunks_exact_mut(dest_stride);
        let src_rows = other.data
            [src_y.start as usize * src_stride..src_y.end as usize * src_stride]
            .chunks_exact(src_stride);

        for (dest_row, src_row) in dest_rows.zip(src_rows) {
            let aligned = |w: usize| {
                let word = |i: isize| {
                    let i = usize::try_from(i).ok();
                    i.and_then(|i| src_row.get(i)).copied().unwrap_or(0)
                };
                let i = w as isize - word_offset;
                align(word(i - 1), word(i))
            };

            match &mut dest_row[first_word..=last_word] {
                [] => {}
                [d] => apply(d, aligned(first_word), first_mask & last_mask),
                [first, inner @ .., last] => {
                    apply(first, aligned(first_word), first_mask);

                    // Every pixel of the inner words is covered, so their
                    // source words all exist.
                    let start = (first_word as isize - word_offset) as usize;
                    let src_words = &src_row[start..][..inner.len() + 1];

                    for (d, pair) in inner.iter_mut().zip(src_words.windows(2)) {
                        *d = op(*d, align(pair[0], pair[1]));
                    }

                    apply(last, aligned(last_word), last_mask);
                }
            }
        }
    }

    /// Along one axis, the half-open range of source positions, `0..src_len`,
    /// that land inside `0..dest_len` when the source starts at `offset`; an
    /// empty range if none do.
    fn clipped_span(dest_len: u32, src_len: u32, offset: i32) -> (u32, u32) {
        let start = (-i64::from(offset)).clamp(0, i64::from(src_len));
        let end = (i64::from(dest_len) - i64::from(offset)).clamp(start, i64::from(src_len));

        (start as u32, end as u32)
    }

    /// The number of pixels of this bitmap that [`Bitmap::combine`] writes
    /// when `other` is placed at (`x`, `y`).
    pub(crate) fn clipped_area(&self, other: &Self, x: i32, y: i32) -> u64 {
        let (x_start, x_end) = Self::clipped_span(self.width, other.width, x);
        let (y_start, y_end) = Self::clipped_span(self.height, other.height, y);

        u64::from(x_end - x_start) * u64::from(y_end - y_start)
    }

    #[inline]
    pub(crate) fn get_word(&self, row: u32, word_idx: u32) -> Word {
        if row >= self.height || word_idx >= self.stride {
            return 0;
        }

        self.data[(row * self.stride + word_idx) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_bitmaps_are_bounded_by_width_and_area() {
        use crate::error::DecodeError;

        // An empty budget refuses every admitted size with a budget error,
        // so no test case allocates.
        let budget = Budget::with_limits(0, 0);
        let error = |width, height| Bitmap::new_wide(width, height, &budget).err();
        let admitted = Some(DecodeError::Overflow(OverflowError::MemoryBudget));
        let refused = Some(DecodeError::Overflow(OverflowError::BitmapDimension));

        assert_eq!(error(MAX_WIDE_WIDTH, 1), admitted);
        assert_eq!(error(MAX_WIDE_WIDTH, 1023), admitted);
        assert_eq!(error(MAX_WIDE_WIDTH, 1024), refused);
        assert_eq!(error(MAX_WIDE_WIDTH + 1, 1), refused);
        assert_eq!(error(u32::MAX, 0), refused);
        assert_eq!(error(1, MAX_DIMENSION + 1), refused);
    }

    #[test]
    fn combine_far_away() {
        let budget = Budget::for_page(8, 8);
        let mut page = Bitmap::new(8, 8, &budget).unwrap();
        let region = Bitmap::new_with(8, 8, 0, 0, true, &budget).unwrap();
        page.combine(&region, i32::MAX - 1, 0, CombinationOperator::Or);
        page.combine(&region, 0, i32::MAX - 1, CombinationOperator::Or);
        assert!(page.data.iter().all(|&w| w == 0));
        assert_eq!(page.clipped_area(&region, i32::MAX - 1, 0), 0);
        assert_eq!(page.clipped_area(&region, 0, i32::MIN), 0);
    }

    #[test]
    fn clipped_area_counts_the_pixels_inside_the_destination() {
        let budget = Budget::for_page(10, 10);
        let page = Bitmap::new(10, 10, &budget).unwrap();
        let symbol = Bitmap::new(4, 6, &budget).unwrap();

        assert_eq!(page.clipped_area(&symbol, 0, 0), 24);
        assert_eq!(page.clipped_area(&symbol, -1, 7), 9);
        assert_eq!(page.clipped_area(&symbol, 8, -5), 2);
        assert_eq!(page.clipped_area(&symbol, 10, 0), 0);
    }

    #[test]
    fn bitmaps_are_charged_to_the_budget() {
        let budget = Budget::with_limits(64, 0);

        assert!(Bitmap::new(33, 1, &budget).is_ok());
        assert_eq!(
            Bitmap::new(1, 1, &budget).unwrap_err(),
            crate::DecodeError::Overflow(OverflowError::MemoryBudget)
        );
    }

    /// `combine` equals a pixel-by-pixel combination for every operator, at
    /// offsets that clip each side and at every alignment.
    #[test]
    fn combine_matches_a_pixel_loop() {
        let budget = Budget::for_page(1024, 1024);
        let mut seed = 1_u32;
        let mut noise = |width, height| {
            let mut bitmap = Bitmap::new(width, height, &budget).unwrap();
            for word in &mut bitmap.data {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *word = seed ^ seed >> 15;
            }
            bitmap.clear_padding();
            bitmap
        };
        let pixels = |bitmap: &Bitmap| -> Vec<u8> {
            (0..bitmap.height)
                .flat_map(|y| (0..bitmap.width).map(move |x| (x, y)))
                .map(|(x, y)| bitmap.get_pixel(x, y))
                .collect()
        };

        for (width, height) in [(1, 1), (31, 3), (32, 2), (33, 3), (100, 3), (300, 2)] {
            let source = noise(width, height);

            for x in -(width as i32) - 1..=161 {
                let y = x.rem_euclid(5) - 2;

                for operator in [
                    CombinationOperator::Or,
                    CombinationOperator::And,
                    CombinationOperator::Xor,
                    CombinationOperator::Xnor,
                    CombinationOperator::Replace,
                ] {
                    let mut dest = noise(160, 4);
                    let mut expected = pixels(&dest);
                    for (i, d) in expected.iter_mut().enumerate() {
                        let source_x = (i % 160) as i32 - x;
                        let source_y = (i / 160) as i32 - y;
                        if !(0..width as i32).contains(&source_x)
                            || !(0..height as i32).contains(&source_y)
                        {
                            continue;
                        }
                        let s = source.get_pixel(source_x as u32, source_y as u32);
                        *d = match operator {
                            CombinationOperator::Or => *d | s,
                            CombinationOperator::And => *d & s,
                            CombinationOperator::Xor => *d ^ s,
                            CombinationOperator::Xnor => 1 - (*d ^ s),
                            CombinationOperator::Replace => s,
                        };
                    }

                    dest.combine(&source, x, y, operator);
                    assert_eq!(pixels(&dest), expected, "{width} at {x}, {operator:?}");
                }
            }
        }
    }
}
