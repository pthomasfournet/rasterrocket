//! The samples of a separable grid, a device row at a time.
//!
//! [`BlendedRows`] forms [`Taps::blend_px`](super::taps::Taps::blend_px) of
//! every pixel of a device row in two passes: each source row is blended
//! horizontally once, at every bounding-box column, and kept while the
//! device rows that read it are produced; each device row is then the
//! vertical blend of its two source rows.  The arithmetic is that of the
//! per-pixel blend, so the samples are identical.
//!
//! The horizontal pass reads a source row through [`PairTaps`]: every
//! column's taps as two adjacent source columns and two weights, with no
//! case left to tell apart per column.  The pairs are gathered into two
//! rows of samples, which are then blended as flat runs.  A row the pairs
//! do not describe, or do not lie within, is blended tap by tap.

use color::{Sample, Wide};

use super::WEIGHT_BITS;
use super::taps::{
    AxisTaps, SeparableTaps, horizontal_blend, sample_bytes, vertical_blend, vertical_sample,
};

/// The samples of an image `width` pixels wide, `N` to a pixel, row after
/// row.
#[derive(Debug, Clone, Copy)]
pub(in crate::renderer::page) struct SourceRows<'a, const N: usize, S> {
    samples: &'a [S],
    width: usize,
}

impl<'a, const N: usize, S: Sample> SourceRows<'a, N, S> {
    pub(in crate::renderer::page) const fn new(samples: &'a [S], width: usize) -> Self {
        Self { samples, width }
    }

    /// Pixel `(x, y)`, or the largest sample in every channel when the
    /// pixel lies past the end of the samples.
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn px(&self, x: u32, y: u32) -> [S; N] {
        sample_bytes(self.samples, self.width, N, x, y)
    }

    /// The pixels of row `y`, when the samples hold the whole row: pixel
    /// `x` of the row is [`Self::px`] at `(x, y)`.
    fn row(&self, y: u32) -> Option<&'a [[S; N]]> {
        let at = y as usize * self.width * N;
        let row = self.samples.get(at..)?.get(..self.width * N)?;
        Some(row.as_chunks::<N>().0)
    }
}

/// The x taps of a separable grid with every column's taps as one pair of
/// adjacent source columns `[first, first + 1]` and the weights of the
/// two, so that the column's horizontal blend is
/// `pair[0] × weights[0] + pair[1] × weights[1]` whatever its taps:
///
/// - taps `[l, l + 1]` weighted `wx`: the pair at `l`, weights
///   `[one − wx, wx]`;
/// - taps `[l, l]`, whose blend is `l × one` at any weight: the pair at
///   `l − 1` with weights `[0, one]`, or at 0 with weights `[one, 0]` when
///   `l` is 0;
/// - a column off the image, whose blend is 0: the pair at 0 with weights
///   `[0, 0]`.
///
/// `one` is `1 << WEIGHT_BITS`.
struct PairTaps {
    /// Per column: the first source column of its pair.
    first: Vec<u32>,
    /// Per channel of each column, `N` to a column: the weights of the
    /// pair's two samples.
    weights: [Vec<u16>; 2],
    /// One past the last source column a pair reads; 0 without a column.
    reach: usize,
}

impl PairTaps {
    /// The pairs of `cols` at `N` channels; `None` when a column's taps
    /// are neither one source column nor two adjacent ones.
    fn new<const N: usize>(cols: &[Option<AxisTaps>]) -> Option<Self> {
        let one = 1_u16 << WEIGHT_BITS;
        let mut first = Vec::with_capacity(cols.len());
        let mut weights = [(); 2].map(|()| Vec::with_capacity(cols.len() * N));
        for col in cols {
            let (at, pair) = match *col {
                None => (0, [0, 0]),
                Some(([left, right], _)) if right == left => left
                    .checked_sub(1)
                    .map_or((0, [one, 0]), |before| (before, [0, one])),
                Some(([left, right], wx)) if left.checked_add(1) == Some(right) => {
                    let wx = u16::try_from(wx).ok().filter(|&wx| wx <= one)?;
                    (left, [one - wx, wx])
                }
                Some(_) => return None,
            };
            first.push(at);
            for (weights, w) in weights.iter_mut().zip(pair) {
                weights.extend([w; N]);
            }
        }
        let reach = first
            .iter()
            .max()
            .map_or(0, |&last| (last as usize).saturating_add(2));
        Some(Self {
            first,
            weights,
            reach,
        })
    }
}

/// A source row blended horizontally at every bounding-box column.
type HorizontalRow<const N: usize, S> = Vec<[<S as Sample>::Wide; N]>;

/// [`Taps::blend_px`](super::taps::Taps::blend_px) of a whole row of a
/// separable grid, in two passes (see the module).
pub(in crate::renderer::page) struct BlendedRows<'a, const N: usize, S: Sample = u8> {
    cols: &'a SeparableTaps,
    /// The columns' taps as pairs, when they have that form.
    pairs: Option<PairTaps>,
    /// The two samples of each column's pair in the source row last
    /// gathered.
    gathered: [Vec<[S; N]>; 2],
    /// Two horizontally blended source rows, each with its row index;
    /// `None` before the slot is first filled.
    slots: [(Option<u32>, HorizontalRow<N, S>); 2],
    /// The samples of the last device row blended.
    out: Vec<[S; N]>,
}

impl<'a, const N: usize, S: Sample> BlendedRows<'a, N, S> {
    pub(in crate::renderer::page) fn new(cols: &'a SeparableTaps) -> Self {
        let n = cols.cols.len();
        let zero = [<S::Wide as Wide>::ZERO; N];
        Self {
            cols,
            pairs: PairTaps::new::<N>(&cols.cols),
            gathered: [vec![[S::ZERO; N]; n], vec![[S::ZERO; N]; n]],
            slots: [(None, vec![zero; n]), (None, vec![zero; n])],
            out: vec![[S::ZERO; N]; n],
        }
    }

    /// The samples of the device row whose y taps are `row`, one per
    /// bounding-box column, read from `source`.  A column whose source x
    /// lies off the image reads 0.
    pub(in crate::renderer::page) fn blend_row(
        &mut self,
        row: AxisTaps,
        source: SourceRows<'_, N, S>,
    ) -> &[[S; N]] {
        let wy = self.hold_rows(row, source);
        let [(_, top), (_, bottom)] = &self.slots;
        // An unweighted lower row contributes nothing.
        let bottom = if wy != 0 { bottom } else { top };
        raster::vectorised(VerticalRow::<N, S, u8> {
            out: &mut self.out,
            top,
            bottom,
            wy,
            alpha: None,
        });
        &self.out
    }

    /// [`Self::blend_row`] at the columns where `alpha`, one per
    /// bounding-box column, is not 0; the samples at the other columns are
    /// unspecified.
    pub(in crate::renderer::page) fn blend_row_where<A: Sample>(
        &mut self,
        row: AxisTaps,
        source: SourceRows<'_, N, S>,
        alpha: &[A],
    ) -> &[[S; N]] {
        let wy = self.hold_rows(row, source);
        let [(_, top), (_, bottom)] = &self.slots;
        let bottom = if wy != 0 { bottom } else { top };
        raster::vectorised(VerticalRow {
            out: &mut self.out,
            top,
            bottom,
            wy,
            alpha: Some(alpha),
        });
        &self.out
    }

    /// Hold the source rows the device row whose y taps are `row` reads,
    /// blended horizontally, in the slots: the upper row in slot 0 and,
    /// when it is weighted, the lower in slot 1; a slot already holding
    /// either row is kept, so a draw stepping through the source rows in
    /// either direction blends each row once.  Returns the lower row's
    /// weight.
    fn hold_rows(&mut self, row: AxisTaps, source: SourceRows<'_, N, S>) -> u32 {
        let ([upper, lower], wy) = row;
        let lower_needed = wy != 0;
        let holds = |slot: usize, y: u32| self.slots[slot].0 == Some(y);
        if !holds(0, upper) && (holds(1, upper) || (lower_needed && holds(0, lower))) {
            self.slots.swap(0, 1);
        }
        if self.slots[0].0 != Some(upper) {
            self.fill(0, upper, source);
        }
        if lower_needed && self.slots[1].0 != Some(lower) {
            self.fill(1, lower, source);
        }
        wy
    }

    /// Blend source row `y` horizontally into slot `slot`: through the
    /// pairs when the columns have them and the samples hold every source
    /// column they read, tap by tap otherwise.
    fn fill(&mut self, slot: usize, y: u32, source: SourceRows<'_, N, S>) {
        let (held, blended) = &mut self.slots[slot];
        let paired = self
            .pairs
            .as_ref()
            .zip(source.row(y))
            .filter(|(taps, row)| taps.reach <= row.len());
        if let Some((taps, row)) = paired {
            let [left, right] = &mut self.gathered;
            raster::vectorised(PairBlend {
                out: blended,
                taps,
                row,
                left,
                right,
            });
        } else {
            raster::vectorised(TapBlend {
                out: blended,
                cols: &self.cols.cols,
                y,
                fetch: &|x, y| source.px(x, y),
            });
        }
        *held = Some(y);
    }
}

/// The vertical blend of the horizontally blended rows `top` and
/// `bottom`, `bottom` weighted `wy`, into `out`; with `alpha`, only at the
/// columns whose alpha is not 0.  A kernel of the host's vector tier.
///
/// The blend of a channel reads that channel alone, so without `alpha` the
/// three rows are walked as flat runs of samples, with no channel to
/// deinterleave: whole vectors of sums are loaded, blended and narrowed to
/// samples.  A sum before the shift reaches `MAX · 2^(2·WEIGHT_BITS)`, 24
/// bits for an 8-bit sample, so the lanes are those of [`Sample::Wide`].
struct VerticalRow<'a, const N: usize, S: Sample, A> {
    out: &'a mut [[S; N]],
    top: &'a [[S::Wide; N]],
    bottom: &'a [[S::Wide; N]],
    wy: u32,
    alpha: Option<&'a [A]>,
}

impl<const N: usize, S: Sample, A: Sample> raster::Kernel for VerticalRow<'_, N, S, A> {
    type Output = ();
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn run(self) {
        match self.alpha {
            None => {
                let out = self.out.as_flattened_mut();
                let (top, bottom) = (self.top.as_flattened(), self.bottom.as_flattened());
                for ((o, &t), &b) in out.iter_mut().zip(top).zip(bottom) {
                    *o = vertical_sample(t, b, self.wy);
                }
            }
            Some(alpha) => {
                let rows = self.out.iter_mut().zip(self.top).zip(self.bottom);
                for (((o, t), b), &a) in rows.zip(alpha) {
                    if a != A::ZERO {
                        *o = vertical_blend(t, b, self.wy);
                    }
                }
            }
        }
    }
}

/// The horizontal blend of source row `row` at every column of `taps`
/// into `out`, with `left` and `right` as scratch rows of the same length.
/// A kernel of the host's vector tier.
///
/// `row` holds the `taps.reach` source columns the pairs read, so every
/// pair lies within it.  The first loop gathers each column's pair into
/// `left` and `right`; the second blends the two rows channel by channel
/// as flat runs, each sample by the weight at its own index.
struct PairBlend<'a, const N: usize, S: Sample> {
    out: &'a mut [[S::Wide; N]],
    taps: &'a PairTaps,
    row: &'a [[S; N]],
    left: &'a mut [[S; N]],
    right: &'a mut [[S; N]],
}

impl<const N: usize, S: Sample> raster::Kernel for PairBlend<'_, N, S> {
    type Output = ();
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn run(self) {
        debug_assert!(self.taps.reach <= self.row.len(), "a pair past the row");
        let pairs = self.left.iter_mut().zip(self.right.iter_mut());
        for ((l, r), &first) in pairs.zip(&self.taps.first) {
            let pair = self.row.get(first as usize..);
            if let Some(&[a, b]) = pair.and_then(<[[S; N]]>::first_chunk::<2>) {
                *l = a;
                *r = b;
            }
        }
        let w = |weight: u16| <S::Wide as Wide>::of(u32::from(weight));
        let [w0, w1] = &self.taps.weights;
        let samples = self
            .left
            .as_flattened()
            .iter()
            .zip(self.right.as_flattened());
        let weights = w0.iter().zip(w1);
        let out = self.out.as_flattened_mut();
        for ((o, (&l, &r)), (&w0, &w1)) in out.iter_mut().zip(samples).zip(weights) {
            *o = l.wide() * w(w0) + r.wide() * w(w1);
        }
    }
}

/// Source row `y` blended horizontally at every column of `cols` into
/// `out`, each tap read through `fetch`.  A kernel of the host's vector
/// tier.
struct TapBlend<'a, const N: usize, S: Sample, F> {
    out: &'a mut [[S::Wide; N]],
    cols: &'a [Option<AxisTaps>],
    y: u32,
    fetch: &'a F,
}

impl<const N: usize, S: Sample, F: Fn(u32, u32) -> [S; N]> raster::Kernel
    for TapBlend<'_, N, S, F>
{
    type Output = ();
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn run(self) {
        let (fetch, y) = (self.fetch, self.y);
        for (h, col) in self.out.iter_mut().zip(self.cols) {
            *h = match *col {
                Some(([left, right], wx)) => {
                    let l = fetch(left, y);
                    let r = if wx == 0 { l } else { fetch(right, y) };
                    horizontal_blend(l, r, wx)
                }
                None => [<S::Wide as Wide>::ZERO; N],
            };
        }
    }
}

#[cfg(test)]
mod tests;
