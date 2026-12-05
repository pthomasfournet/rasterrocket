//! Performing the inverse discrete wavelet transform, as specified in Annex F.

use alloc::vec;
use alloc::vec::Vec;

use super::build::{Decomposition, SubBand};
use super::codestream::WaveletTransform;
use super::decode::{DecompositionStorage, TileDecodeContext};
use super::rect::IntRect;
use crate::j2c::Header;
use crate::math::{self, Lanes, SIMD_WIDTH, Simd, dispatch, f32x8, f32x16};

/// The output from performing the IDWT operation.
pub(crate) struct IDWTOutput {
    /// The buffer that will hold the final coefficients.
    pub(crate) coefficients: Vec<f32>,
    /// The rect that the coefficients belong to. This will be equivalent
    /// to the rectangle that forms the smallest decomposition level. It does
    /// not have to be equivalent to the original size of the tile, as the
    /// sub-bands that form a tile aren't necessarily aligned to it. Therefore,
    /// the samples need to be trimmed to the tile rectangle afterward.
    pub(crate) rect: IntRect,
}

impl Default for IDWTOutput {
    fn default() -> Self {
        Self {
            coefficients: vec![],
            rect: IntRect::from_ltrb(0, 0, u32::MAX, u32::MAX),
        }
    }
}

struct IDWTTempOutput {
    rect: IntRect,
}

/// Apply the inverse discrete wavelet transform (see Annex F). The output
/// will be transformed samples covering the rectangle of the smallest
/// decomposition level.
pub(crate) fn apply(
    storage: &DecompositionStorage<'_>,
    tile_ctx: &mut TileDecodeContext,
    component_idx: usize,
    header: &Header,
    transform: WaveletTransform,
) {
    let tile_decompositions = &storage.tile_decompositions[component_idx];

    let mut decompositions = &storage.decompositions[tile_decompositions.decompositions.clone()];
    // If we requested a lower resolution level, we can skip some decompositions.
    decompositions = &decompositions[..decompositions
        .len()
        .saturating_sub(header.skipped_resolution_levels as usize)];
    let ll_sub_band = &storage.sub_bands[tile_decompositions.first_ll_sub_band];

    // To explain a bit why we have this scratch buffer and another coefficient
    // buffer: During IDWT, we need to continuously interleave the 4 sub-bands
    // into a new buffer, which is then either returned or used as the input
    // for the next decomposition, etc. It would be very inefficient if we
    // kept allocating new buffers each time. Therefore, we try to reuse them,
    // not only for all decompositions of a single tile, but all decompositions
    // of _all_ tiles.
    // Due to the fact that the output from the previous iteration might be
    // used as the input of the next, we need two separate buffers, which
    // are continuously swapped.
    let (scratch_buf, output) = (&mut tile_ctx.idwt_scratch_buffer, &mut tile_ctx.idwt_output);

    let estimate_buffer_size = |decomposition: &Decomposition| {
        let total_width = decomposition.rect.width() as usize;
        let total_height = decomposition.rect.height() as usize;

        let min = total_width * total_height;
        // Different sub-bands can have shifts by one, so add padding
        // for the maximum case.
        let max = (total_width + 1) * (total_height + 1);

        (min, max)
    };

    if decompositions.is_empty() {
        // Single decomposition, just copy the coefficients from the sub-band.
        output.coefficients.clear();
        output
            .coefficients
            .extend_from_slice(&storage.coefficients[ll_sub_band.coefficients.clone()]);

        output.rect = ll_sub_band.rect;

        return;
    }

    // The coefficient array will always be the one that holds the coefficients
    // from the highest decomposition. Therefore, size it for that one.
    let (s_min, s_max) = estimate_buffer_size(decompositions.last().unwrap());
    if output.coefficients.len() < s_min {
        output.coefficients = vec![0.0; s_max];
    }

    if decompositions.len() > 1 {
        // Due to the above, the intermediate buffer will never need more than
        // the second-highest decomposition.
        let (s_min, s_max) = estimate_buffer_size(&decompositions[decompositions.len() - 2]);

        if scratch_buf.len() < s_min {
            *scratch_buf = vec![0.0; s_max];
        }
    }

    // Determine which buffer we should use first, such that the `coefficients`
    // array will always hold the final values.
    let mut use_scratch = decompositions.len().is_multiple_of(2);

    let mut temp_output = filter_2d(
        IDWTInput::from_sub_band(ll_sub_band, storage),
        if use_scratch {
            scratch_buf
        } else {
            &mut output.coefficients
        },
        &decompositions[0],
        transform,
        storage,
    );

    for decomposition in decompositions.iter().skip(1) {
        use_scratch = !use_scratch;

        temp_output = if use_scratch {
            filter_2d(
                IDWTInput::from_output(&output.coefficients),
                scratch_buf,
                decomposition,
                transform,
                storage,
            )
        } else {
            filter_2d(
                IDWTInput::from_output(scratch_buf),
                &mut output.coefficients,
                decomposition,
                transform,
                storage,
            )
        };
    }

    output.rect = temp_output.rect;
    output
        .coefficients
        .truncate(output.rect.width() as usize * output.rect.height() as usize);
}

struct IDWTInput<'a> {
    coefficients: &'a [f32],
}

impl<'a> IDWTInput<'a> {
    fn from_sub_band(sub_band: &'a SubBand, storage: &'a DecompositionStorage<'_>) -> Self {
        IDWTInput {
            coefficients: &storage.coefficients[sub_band.coefficients.clone()],
        }
    }

    fn from_output(coefficients: &'a [f32]) -> Self {
        IDWTInput { coefficients }
    }
}

/// The `2D_SR` procedure illustrated in Figure F.6.
fn filter_2d(
    // The LL sub band of the given decomposition level.
    input: IDWTInput<'_>,
    coefficients: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
) -> IDWTTempOutput {
    dispatch!(crate::math::level(), simd => {
        filter_2d_inner(simd, input, coefficients, decomposition, transform, storage);
    });

    IDWTTempOutput {
        rect: decomposition.rect,
    }
}

/// The `2D_INTERLEAVE` procedure described in F.3.3, combined with the `HOR_SR` procedure from
/// F.3.4 and the `VER_SR` procedure from F.3.5. Rows are interleaved and filtered horizontally
/// from top to bottom, and the vertical lifting steps follow a few rows behind
/// ([`VerticalFilter`]).
#[inline(always)]
fn filter_2d_inner<S: Simd>(
    simd: S,
    input: IDWTInput<'_>,
    coefficients: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
) {
    let width = decomposition.rect.width() as usize;
    let height = decomposition.rect.height() as usize;

    // The buffer is sized before the IDWT starts. Its stale contents are
    // never read: interleaving overwrites every sample of the level.
    if coefficients.len() < width * height {
        coefficients.resize(width * height, 0.0);
    }
    let coefficients = &mut coefficients[..width * height];

    if width == 0 || height == 0 {
        return;
    }

    let IntRect {
        x0: u0,
        x1: u1,
        y0: v0,
        ..
    } = decomposition.rect;

    let ll = input.coefficients;
    let [hl, lh, hh] = decomposition
        .sub_bands
        .map(|idx| &storage.coefficients[storage.sub_bands[idx].coefficients.clone()]);

    // See Figure F.8.
    let num_low = (u1.div_ceil(2) - u0.div_ceil(2)) as usize;
    let num_high = (u1 / 2 - u0 / 2) as usize;
    let mut horizontal = HorizontalFilter::new(transform, u0.is_multiple_of(2), num_low, num_high);
    let mut vertical = VerticalFilter::new(transform, width, height, v0.is_multiple_of(2));

    for y in 0..height {
        // Row `y` holds row `y / 2` of the vertically low-pass sub bands (LL and HL) or of the
        // vertically high-pass ones (LH and HH).
        let row = &mut coefficients[y * width..][..width];
        if vertical.is_low(y) {
            horizontal.filter_row(simd, ll, hl, y / 2, row);
        } else {
            horizontal.filter_row(simd, lh, hh, y / 2, row);
        }
        vertical.push_row(simd, coefficients);
    }
}

/// Filters rows with the `1D_SR` procedure from F.3.6 while their low-pass and high-pass samples
/// are still separate, and interleaves them afterward.
struct HorizontalFilter {
    transform: WaveletTransform,
    low_first: bool,
    num_low: usize,
    num_high: usize,
    low: Vec<f32>,
    high: Vec<f32>,
}

impl HorizontalFilter {
    fn new(transform: WaveletTransform, low_first: bool, num_low: usize, num_high: usize) -> Self {
        Self {
            transform,
            low_first,
            num_low,
            num_high,
            low: vec![0.0; num_low + 2],
            high: vec![0.0; num_high + 2],
        }
    }

    /// Filters row `v` of the bands `low_band` and `high_band` into `row` with the `1D_SR`
    /// procedure from F.3.6.
    #[inline(always)]
    fn filter_row<S: Simd>(
        &mut self,
        simd: S,
        low_band: &[f32],
        high_band: &[f32],
        v: usize,
        row: &mut [f32],
    ) {
        let low_band = &low_band[v * self.num_low..][..self.num_low];
        let high_band = &high_band[v * self.num_high..][..self.num_high];
        let low = &mut self.low[1..=self.num_low];
        let high = &mut self.high[1..=self.num_high];

        if self.num_low + self.num_high == 1 {
            // F.3.7: a single sample at an odd position is halved.
            low.copy_from_slice(low_band);
            scale_into(simd, high, high_band, 0.5);
        } else {
            match self.transform {
                // The 1D FILTER 5-3R procedure from F.3.8.1.
                WaveletTransform::Reversible53 => {
                    low.copy_from_slice(low_band);
                    high.copy_from_slice(high_band);
                    self.lift_low(simd, Lift53Low);
                    self.lift_high(simd, Lift53High);
                }
                // The 1D Filter 9-7I procedure from F.3.8.2; steps 1 and 2 scale the samples as
                // they are copied.
                WaveletTransform::Irreversible97 => {
                    scale_into(simd, low, low_band, KAPPA);
                    scale_into(simd, high, high_band, INV_KAPPA);
                    // Steps 3 to 6; the even ones lift the low-pass samples.
                    for (step, factor) in LIFT_97.into_iter().enumerate() {
                        if step.is_multiple_of(2) {
                            self.lift_low(simd, Lift97(factor));
                        } else {
                            self.lift_high(simd, Lift97(factor));
                        }
                    }
                }
            }
        }

        let low = &self.low[1..=self.num_low];
        let high = &self.high[1..=self.num_high];

        if self.low_first {
            interleave_row(simd, low, high, row);
        } else {
            interleave_row(simd, high, low, row);
        }
    }

    /// Replaces each low-pass sample `s` with `lift(s, left, right)`, where `left` and `right`
    /// are its neighboring high-pass samples.
    #[inline(always)]
    fn lift_low<S: Simd>(&mut self, simd: S, lift: impl Lift) {
        let offset = usize::from(self.low_first);
        lift_band(simd, &mut self.low, &mut self.high, offset, lift);
    }

    /// Replaces each high-pass sample `s` with `lift(s, left, right)`, where `left` and `right`
    /// are its neighboring low-pass samples.
    #[inline(always)]
    fn lift_high<S: Simd>(&mut self, simd: S, lift: impl Lift) {
        let offset = usize::from(!self.low_first);
        lift_band(simd, &mut self.high, &mut self.low, offset, lift);
    }
}

/// Applies one lifting step to the band `target`, where the neighbors of sample `n` are the
/// samples `n - offset` and `n + 1 - offset` of the band `source`. Both bands have one sample of
/// padding on each side.
#[inline(always)]
fn lift_band<S: Simd>(
    simd: S,
    target: &mut [f32],
    source: &mut [f32],
    offset: usize,
    lift: impl Lift,
) {
    // The periodic symmetric extension (F.3.7) of a row repeats the edge samples of each band.
    let last = source.len() - 1;
    source[0] = source[1];
    source[last] = source[last - 1];

    let len = target.len() - 2;
    let target = &mut target[1..][..len];
    let left = &source[1 - offset..][..len];
    let right = &source[2 - offset..][..len];

    lift_samples(simd, target, left, right, lift);
}

#[inline(always)]
fn interleave_row<S: Simd>(simd: S, first: &[f32], second: &[f32], output: &mut [f32]) {
    let num_pairs = first.len().min(second.len());
    let (first_chunks, first_rest) = first[..num_pairs].as_chunks::<SIMD_WIDTH>();
    let (second_chunks, second_rest) = second[..num_pairs].as_chunks::<SIMD_WIDTH>();
    let (output_chunks, output_rest) =
        output[..num_pairs * 2].as_chunks_mut::<{ 2 * SIMD_WIDTH }>();

    for ((f, s), out) in first_chunks.iter().zip(second_chunks).zip(output_chunks) {
        let f = f32x8::from_slice(simd, f);
        let s = f32x8::from_slice(simd, s);
        let (low, high) = out.split_at_mut(SIMD_WIDTH);
        f.zip_low(s).store(low);
        f.zip_high(s).store(high);
    }

    let (output_pairs, _) = output_rest.as_chunks_mut::<2>();
    for ((f, s), out) in first_rest.iter().zip(second_rest).zip(output_pairs) {
        *out = [*f, *s];
    }

    if first.len() > num_pairs {
        output[num_pairs * 2] = first[num_pairs];
    }
}

/// The `VER_SR` procedure from F.3.5, run on rows as they are filtered horizontally.
///
/// A lifting step changes the rows of one parity and reads the two neighbors of each, which the
/// previous step has finished. Step `s` can therefore lift row `r` once step `s - 1` has finished
/// the rows up to `r + 1`, and each step follows the previous one by at most a row. Every sample
/// sees the same operations in the same order as when each step runs over the whole level, but
/// the rows a step reads were written a few rows earlier.
struct VerticalFilter {
    transform: WaveletTransform,
    width: usize,
    height: usize,
    low_first: bool,
    /// The number of rows filtered horizontally.
    pushed: usize,
    /// For each lifting step, the number of leading rows it has finished.
    finished: [usize; 4],
}

impl VerticalFilter {
    fn new(transform: WaveletTransform, width: usize, height: usize, low_first: bool) -> Self {
        Self {
            transform,
            width,
            height,
            low_first,
            pushed: 0,
            finished: [0; 4],
        }
    }

    /// Whether row `row` holds low-pass samples.
    #[inline(always)]
    fn is_low(&self, row: usize) -> bool {
        row.is_multiple_of(2) == self.low_first
    }

    /// Takes the next row of `coefficients`, filtered horizontally, and runs every lifting step it
    /// enables.
    #[inline(always)]
    fn push_row<S: Simd>(&mut self, simd: S, coefficients: &mut [f32]) {
        let width = self.width;
        let height = self.height;
        let y = self.pushed;
        self.pushed += 1;

        if height == 1 {
            // F.3.7: a single sample at an odd position is halved.
            if !self.is_low(0) {
                scale(simd, coefficients, 0.5);
            }
            return;
        }

        let num_steps = match self.transform {
            WaveletTransform::Reversible53 => 2,
            WaveletTransform::Irreversible97 => {
                // Steps 1 and 2 of F.3.8.2.
                let factor = if self.is_low(y) { KAPPA } else { INV_KAPPA };
                scale(simd, &mut coefficients[y * width..][..width], factor);
                LIFT_97.len()
            }
        };

        let mut ready = self.pushed;
        for step in 0..num_steps {
            // Even steps lift the low-pass rows, odd steps the high-pass rows.
            let lifts_low = step.is_multiple_of(2);
            let mut row = self.finished[step];
            while row < ready {
                if self.is_low(row) == lifts_low {
                    // The periodic symmetric extension (F.3.7) mirrors the columns at their first
                    // and last row; any other row waits for the row below it.
                    if row + 1 == ready && ready < height {
                        break;
                    }
                    let above = if row == 0 { 1 } else { row - 1 };
                    let below = if row + 1 == height {
                        height - 2
                    } else {
                        row + 1
                    };

                    let (rows_before, rest) = coefficients.split_at_mut(row * width);
                    let (current, rows_after) = rest.split_at_mut(width);
                    let neighbor = |r: usize| {
                        if r < row {
                            &rows_before[r * width..][..width]
                        } else {
                            &rows_after[(r - row - 1) * width..][..width]
                        }
                    };

                    lift_step(
                        simd,
                        self.transform,
                        step,
                        current,
                        neighbor(above),
                        neighbor(below),
                    );
                }
                row += 1;
            }
            self.finished[step] = row;
            ready = row;
        }
    }
}

/// Lifting step `step` of `transform` (F.3.8) on the samples `current`, whose neighbors are
/// `above` and `below`.
#[inline(always)]
fn lift_step<S: Simd>(
    simd: S,
    transform: WaveletTransform,
    step: usize,
    current: &mut [f32],
    above: &[f32],
    below: &[f32],
) {
    match transform {
        WaveletTransform::Reversible53 => {
            if step == 0 {
                lift_samples(simd, current, above, below, Lift53Low);
            } else {
                lift_samples(simd, current, above, below, Lift53High);
            }
        }
        WaveletTransform::Irreversible97 => {
            lift_samples(simd, current, above, below, Lift97(LIFT_97[step]));
        }
    }
}

/// A lifting step: `lift(s, left, right)` on a sample `s` and its two neighbors.
trait Lift: Copy {
    fn lanes<S: Simd, V: Lanes<S>>(self, simd: S, s: V, left: V, right: V) -> V;

    fn scalar(self, s: f32, left: f32, right: f32) -> f32;
}

/// Equation (F-5) of the 5-3R filter, on a low-pass sample and its two high-pass neighbors.
#[derive(Clone, Copy)]
struct Lift53Low;

impl Lift for Lift53Low {
    #[inline(always)]
    fn lanes<S: Simd, V: Lanes<S>>(self, _simd: S, s: V, left: V, right: V) -> V {
        s - ((left + right + 2.0) * 0.25).floor()
    }

    #[inline(always)]
    fn scalar(self, s: f32, left: f32, right: f32) -> f32 {
        s - math::floor_f32(math::mul_add(left + right, 0.25, 0.5))
    }
}

/// Equation (F-6) of the 5-3R filter, on a high-pass sample and its two low-pass neighbors.
#[derive(Clone, Copy)]
struct Lift53High;

impl Lift for Lift53High {
    #[inline(always)]
    fn lanes<S: Simd, V: Lanes<S>>(self, _simd: S, s: V, left: V, right: V) -> V {
        s + ((left + right) * 0.5).floor()
    }

    #[inline(always)]
    fn scalar(self, s: f32, left: f32, right: f32) -> f32 {
        s + math::floor_f32((left + right) * 0.5)
    }
}

// Table F.4.
const NEG_ALPHA: f32 = 1.586_134_3;
const NEG_BETA: f32 = 0.052_980_117;
const NEG_GAMMA: f32 = -0.882_911_1;
const NEG_DELTA: f32 = -0.443_506_87;
const KAPPA: f32 = 1.230_174_1;
const INV_KAPPA: f32 = 1.0 / KAPPA;

/// The factors of steps 3 to 6 of the 9-7I filter (F.3.8.2), in order.
const LIFT_97: [f32; 4] = [NEG_DELTA, NEG_GAMMA, NEG_BETA, NEG_ALPHA];

/// A lifting step of the 9-7I filter: `s + factor * (left + right)`.
#[derive(Clone, Copy)]
struct Lift97(f32);

impl Lift for Lift97 {
    #[inline(always)]
    fn lanes<S: Simd, V: Lanes<S>>(self, simd: S, s: V, left: V, right: V) -> V {
        (left + right).mul_add(V::splat(simd, self.0), s)
    }

    #[inline(always)]
    fn scalar(self, s: f32, left: f32, right: f32) -> f32 {
        math::mul_add(left + right, self.0, s)
    }
}

/// Replaces each sample of `target` with `lift(target, left, right)`: sixteen at a time where
/// sixteen lanes fill one register (split over two registers they are slower than eight), then
/// eight, then one by one, so the columns left to the scalar formula are those an eight-lane
/// loop leaves.
#[inline(always)]
fn lift_samples<S: Simd>(
    simd: S,
    target: &mut [f32],
    left: &[f32],
    right: &[f32],
    lift: impl Lift,
) {
    let done = if math::f32_lanes::<S>() >= 16 {
        lift_lanes::<S, f32x16<S>, 16>(simd, target, left, right, lift)
    } else {
        0
    };
    let done = done
        + lift_lanes::<S, f32x8<S>, SIMD_WIDTH>(
            simd,
            &mut target[done..],
            &left[done..],
            &right[done..],
            lift,
        );

    for ((t, l), r) in target[done..]
        .iter_mut()
        .zip(&left[done..])
        .zip(&right[done..])
    {
        *t = lift.scalar(*t, *l, *r);
    }
}

/// [`lift_samples`] on the leading whole chunks of `N` samples, with vectors of `N` lanes.
/// Returns the number of samples lifted.
#[inline(always)]
fn lift_lanes<S: Simd, V: Lanes<S>, const N: usize>(
    simd: S,
    target: &mut [f32],
    left: &[f32],
    right: &[f32],
    lift: impl Lift,
) -> usize {
    debug_assert_eq!(N, V::LANES);
    let (target_chunks, _) = target.as_chunks_mut::<N>();
    let (left_chunks, _) = left.as_chunks::<N>();
    let (right_chunks, _) = right.as_chunks::<N>();

    for ((t, l), r) in target_chunks.iter_mut().zip(left_chunks).zip(right_chunks) {
        let s = V::from_slice(simd, t);
        let l = V::from_slice(simd, l);
        let r = V::from_slice(simd, r);
        lift.lanes(simd, s, l, r).store(t);
    }

    target_chunks.len() * N
}

#[inline(always)]
fn scale<S: Simd>(simd: S, samples: &mut [f32], factor: f32) {
    let factor_simd = f32x8::splat(simd, factor);
    let (chunks, rest) = samples.as_chunks_mut::<SIMD_WIDTH>();

    for chunk in chunks {
        (f32x8::from_slice(simd, chunk) * factor_simd).store(chunk);
    }

    for sample in rest {
        *sample *= factor;
    }
}

/// Stores `source` multiplied by `factor` in `target`.
#[inline(always)]
fn scale_into<S: Simd>(simd: S, target: &mut [f32], source: &[f32], factor: f32) {
    let factor_simd = f32x8::splat(simd, factor);
    let (target_chunks, target_rest) = target.as_chunks_mut::<SIMD_WIDTH>();
    let (source_chunks, source_rest) = source.as_chunks::<SIMD_WIDTH>();

    for (t, s) in target_chunks.iter_mut().zip(source_chunks) {
        (f32x8::from_slice(simd, s) * factor_simd).store(t);
    }

    for (t, s) in target_rest.iter_mut().zip(source_rest) {
        *t = *s * factor;
    }
}
