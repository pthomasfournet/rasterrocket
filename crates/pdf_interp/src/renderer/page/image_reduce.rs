//! Area-averaging resampling of an image drawn smaller than its resolution.
//!
//! The blit samples one source pixel per device pixel (see
//! [`super::image_sampler`]).  When an image is drawn below its resolution,
//! that point sampling skips source pixels, so features narrower than the
//! sampling step — thin strokes of lettering, fine rules — break up or
//! vanish, or, for a bilevel stencil, land as whole dark pixels.  Along
//! every axis on which the draw reduces, the image is first resampled with
//! an exact box filter: each output sample is the mean of the source
//! samples under its footprint, each weighted by the length of its overlap.
//!
//! When the image axes map onto the device axes (any combination of scale,
//! flip and quarter turn), the footprint of an output sample is exactly one
//! device pixel: output sample `i` along a reduced axis covers device pixel
//! `k₀ + i` (or `k₁ − 1 − i` on a flipped axis), where `[k₀, k₁)` are the
//! pixels whose centres the image covers.  The resampled image comes with a
//! matrix that maps it onto those pixels one sample per pixel, so the
//! nearest-sample blit reads each device pixel's exact area average.  On a
//! rotated or skewed draw a device pixel's footprint is a parallelogram in
//! image space; there the image is resampled along its own axes to its drawn
//! extent, and the blit samples the result at about one sample per pixel.
//!
//! Axes the draw does not reduce — including those within
//! [`REDUCTION_MARGIN`] of one sample per device pixel — keep their
//! samples, so full-resolution and upscaled draws are untouched.
//!
//! On an axis-aligned draw a reduced axis produces samples only for the
//! device pixels of a [`DeviceWindow`], the pixels the draw can paint.  A
//! pixel's footprint does not depend on the window, so the samples inside
//! it are those of the unwindowed resampling.
//!
//! The filter is separable: a vertical pass accumulates source rows, each
//! scaled by its weight, into one output row, over the source columns the
//! horizontal pass reads, and that pass then reduces the row.  Weights are 16-bit fixed point summing to
//! exactly 65 536 per output sample, rounded cumulatively so that each
//! partial sum is within half a count of exact; the vertical pass keeps 8
//! fraction bits, so the result is the exact mean to within one count.
//! Every intermediate of 8-bit samples fits `u32`: a vertical sum is at
//! most `255 · 2¹⁶` and a horizontal one at most `(255 · 2⁸) · 2¹⁶`; those
//! of 16-bit samples, 256 times as large, fit `u64` ([`color::Wide`]).

use color::{Sample, Wide};

mod bilevel;

use crate::renderer::gstate::Ctm;
use crate::resources::SoftMask;
use crate::resources::image::{ImageData, ImageDescriptor, ImageFilter};

/// Fraction bits of a filter weight; the weights of one output sum to
/// `1 << WEIGHT_BITS`.
const WEIGHT_BITS: u32 = 16;

/// Fraction bits the vertical pass keeps in its output.
const MID_BITS: u32 = 8;

/// A CTM component at most this large (device pixels per unit square) is
/// treated as zero when classifying a draw as axis-aligned: the image edge
/// it skews then drifts by under half a device pixel over its length.
pub(super) const AXIS_TOLERANCE: f64 = 0.5;

/// An axis reduces when its source samples exceed its device pixels by more
/// than this relative margin; below it, a draw counts as full resolution.
/// Within the margin point sampling skips at most one sample in 33, while
/// the box filter would blend almost every device pixel with a neighbour
/// by the sub-pixel phase of the two grids.
pub(super) const REDUCTION_MARGIN: f64 = 1.0 / 32.0;

/// Device pixels a draw can paint: columns `x.0 .. x.1` and rows
/// `y.0 .. y.1`, pixel indices in the device space of [`Plan::new`] (y
/// counted up from the bottom edge), half-open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DeviceWindow {
    pub(super) x: (f64, f64),
    pub(super) y: (f64, f64),
}

impl DeviceWindow {
    /// No restriction.
    #[cfg(test)]
    pub(super) const UNBOUNDED: Self = Self {
        x: (f64::NEG_INFINITY, f64::INFINITY),
        y: (f64::NEG_INFINITY, f64::INFINITY),
    };

    /// The pixels of a `page_w × page_h` bitmap within the bitmap-space
    /// pixel rectangle `[x0, x1) × [y0, y1)` (rows counted down from the
    /// top edge), each edge clamped to the bitmap.
    pub(super) fn of_bitmap_rect(page_w: u32, page_h: u32, rect: [i64; 4]) -> Self {
        let [x0, y0, x1, y1] = rect;
        let clamp = |v: i64, max: u32| v.clamp(0, i64::from(max));
        #[expect(
            clippy::cast_precision_loss,
            reason = "edges are clamped to the bitmap, far below 2^52"
        )]
        let f = |v: i64| v as f64;
        let h = f(i64::from(page_h));
        Self {
            x: (f(clamp(x0, page_w)), f(clamp(x1, page_w))),
            y: (h - f(clamp(y1, page_h)), h - f(clamp(y0, page_h))),
        }
    }
}

/// Resample `img` through `plan`, the [`Plan`] of its dimensions, draw
/// matrix and window.
///
/// Returns the resampled image and the matrix to draw it through, or `None`
/// — draw `img` as is through the draw matrix — when the samples are not
/// host-resident.  A stencil mask resamples like a grey
/// image: its samples are 0 (paint) and 255 (transparent), so each output
/// sample is 255 minus the paint coverage of its footprint.  The result
/// carries no mask: the caller resamples the original's mask separately
/// with [`reduce_mask_for_draw`], on the mask's own grid.
pub(super) fn reduce_for_draw(
    img: &ImageDescriptor,
    plan: &Plan,
) -> Option<(ImageDescriptor, Ctm)> {
    let bpp = img.color_space.bytes_per_pixel();
    let data = match &img.data {
        ImageData::Cpu16(src) => ImageData::Cpu16(plan.resample(src, bpp)?),
        ImageData::Bilevel(src) if bpp == 1 => ImageData::Cpu(plan.resample_bilevel(src)?),
        data => ImageData::Cpu(plan.resample(data.as_cpu()?, bpp)?),
    };
    Some((
        ImageDescriptor {
            width: plan.out_w,
            height: plan.out_h,
            color_space: img.color_space,
            data,
            smask: None,
            filter: ImageFilter::Raw,
        },
        plan.ctm,
    ))
}

/// Resample `mask` for drawing through `ctm`, as [`reduce_for_draw`] does
/// an image: each output value is the mean alpha of its footprint, so a
/// bilevel mask becomes the fraction of each device pixel it admits.
pub(super) fn reduce_mask_for_draw(
    mask: &SoftMask,
    ctm: &Ctm,
    window: &DeviceWindow,
) -> Option<(SoftMask, Ctm)> {
    let plan = Plan::new(ctm, mask.width(), mask.height(), window)?;
    let reduced = match mask.alpha16() {
        Some(alpha) => SoftMask::new16(plan.out_w, plan.out_h, plan.resample(alpha, 1)?)?,
        None => SoftMask::new(plan.out_w, plan.out_h, plan.resample(mask.alpha(), 1)?)?,
    }
    .interpolated(mask.interpolate());
    Some((reduced, plan.ctm))
}

/// Box-filter taps along one axis: output sample `i` is the weighted sum of
/// source samples `start[i] .. start[i] + width` with weights
/// `weights[i * width ..][.. width]`, which sum to `1 << WEIGHT_BITS`.
///
/// Every output has the same number of taps — the widest footprint's,
/// zero-padded — so the per-output loop runs a constant trip count.
struct AxisFilter {
    width: usize,
    start: Vec<u32>,
    weights: Vec<u32>,
}

impl AxisFilter {
    /// Taps for one output sample per footprint in `footprints`, each a
    /// source interval `[s0, s1)` in sample units over `0 .. n`.
    fn new(n: u32, footprints: impl ExactSizeIterator<Item = (f64, f64)>) -> Self {
        let len = footprints.len();
        let mut first = Vec::with_capacity(len);
        let mut offset = Vec::with_capacity(len + 1);
        let mut ragged = Vec::with_capacity(len * 4);
        offset.push(0);
        for (s0, s1) in footprints {
            first.push(footprint_taps(n, s0, s1, &mut ragged));
            offset.push(ragged.len());
        }
        let width = offset.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);
        let mut filter = Self {
            width,
            start: Vec::with_capacity(len),
            weights: vec![0; len * width],
        };
        // A footprint's taps lie in `0 .. n`, so no window is wider than `n`.
        let last_start = n - u32::try_from(width).expect("filter width is at most n");
        for (i, (&f, span)) in first.iter().zip(offset.windows(2)).enumerate() {
            // Shift the window left where it would run off the end; the
            // footprint's taps then sit `f - start` into it.
            let start = f.min(last_start);
            let at = (f - start) as usize;
            filter.weights[i * width + at..][..span[1] - span[0]]
                .copy_from_slice(&ragged[span[0]..span[1]]);
            filter.start.push(start);
        }
        filter
    }

    /// The source samples `[first, end)` some output sample weights.
    fn span(&self) -> (u32, u32) {
        let first = self.start.iter().copied().min().unwrap_or(0);
        let last = self.start.iter().copied().max().unwrap_or(0);
        let width = u32::try_from(self.width).expect("filter width is at most n");
        (first, last + width)
    }

    /// `(first source sample, weights)` of output sample `i`.
    #[inline]
    fn taps(&self, i: usize) -> (usize, &[u32]) {
        (
            self.start[i] as usize,
            &self.weights[i * self.width..][..self.width],
        )
    }
}

/// Append to `weights` the taps of footprint `[s0, s1)`, clipped to
/// `[0, n)`, and return the first sample they weight.  A footprint that
/// clips to nothing takes the nearest sample.
///
/// Each weight is the difference of consecutive rounded partial sums of the
/// scaled overlaps, so the weights sum to exactly one.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sample indices are clamped to [0, n) before the cast; partial sums are in [0, 2^16]"
)]
fn footprint_taps(n: u32, s0: f64, s1: f64, weights: &mut Vec<u32>) -> u32 {
    let nf = f64::from(n);
    let (s0, s1) = (s0.clamp(0.0, nf), s1.clamp(0.0, nf));
    let first = (s0.floor() as u32).min(n - 1);
    let last = ((s1.ceil() as u32).max(first + 1)).min(n);
    let total = s1 - s0;
    let one = 1u32 << WEIGHT_BITS;
    if total <= 0.0 {
        weights.push(one);
        return first;
    }
    let scale = f64::from(one) / total;
    let mut covered = 0.0;
    let mut prev = 0u32;
    for j in first..last {
        covered += (s1.min(f64::from(j + 1)) - s0.max(f64::from(j))).max(0.0);
        let next = if j + 1 == last {
            one
        } else {
            ((covered * scale).round() as u32).min(one)
        };
        weights.push(next.saturating_sub(prev));
        prev = next.max(prev);
    }
    first
}

/// How one source axis maps onto the device, and its filter if reduced.
struct AxisPlan {
    /// Output samples along the axis.
    n: u32,
    /// Device coordinate of the axis origin and its signed device extent:
    /// source position `s` of `n` lies at `origin + extent * s / n`.
    origin: f64,
    extent: f64,
    filter: Option<AxisFilter>,
}

impl AxisPlan {
    /// A reduced axis of `n` samples spanning device `origin ..
    /// origin + extent` along a device axis whose pixel edges are integers:
    /// one output sample per device pixel whose centre the axis covers and
    /// whose index lies in `window`, none when no such pixel lies in it.
    /// Unreduced when the axis has no more samples than device pixels.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "pixel counts are bounded by n (checked) and pixel indices are finite"
    )]
    fn device_aligned(n: u32, origin: f64, extent: f64, window: (f64, f64)) -> Option<Self> {
        let unreduced = || Self {
            n,
            origin,
            extent,
            filter: None,
        };
        if !reduces(n, extent.abs()) {
            return Some(unreduced());
        }
        let (lo, hi) = (origin.min(origin + extent), origin.max(origin + extent));
        let (k0, k1) = ((lo - 0.5).ceil(), (hi - 0.5).ceil());
        // Whether the axis reduces is decided on the whole draw, so that the
        // window changes which pixels are made, never their values.
        let whole = k1 - k0;
        if !(whole >= 1.0 && whole < f64::from(n)) {
            // No pixel centre covered (the image draws nothing on this
            // axis), or the rounding to whole pixels leaves nothing to
            // reduce.
            return (whole >= 1.0).then(unreduced);
        }
        let (k0, k1) = (k0.max(window.0), k1.min(window.1));
        let count = k1 - k0;
        if count < 1.0 {
            // No pixel centre within the window: the axis reduces to no
            // sample there, as the whole draw would paint none of its
            // pixels.
            return Some(Self {
                n: 0,
                origin: k0,
                extent: 0.0,
                filter: Some(AxisFilter::new(n, std::iter::empty())),
            });
        }
        let count_u = count as u32;
        let to_source = f64::from(n) / extent;
        let flipped = extent < 0.0;
        let footprints = (0..count_u).map(|i| {
            let k = if flipped {
                k1 - 1.0 - f64::from(i)
            } else {
                k0 + f64::from(i)
            };
            let (a, b) = ((k - origin) * to_source, (k + 1.0 - origin) * to_source);
            (a.min(b), a.max(b))
        });
        Some(Self {
            n: count_u,
            origin: if flipped { k1 } else { k0 },
            extent: if flipped { -count } else { count },
            filter: Some(AxisFilter::new(n, footprints)),
        })
    }

    /// An axis of `n` samples resampled along itself to `drawn` samples, the
    /// ceiling of its device length, when that reduces it.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "drawn is finite, at least 1 and below n (checked)"
    )]
    fn uniform(n: u32, length: f64) -> Self {
        let drawn = length.ceil();
        if !(drawn >= 1.0 && reduces(n, drawn)) {
            return Self {
                n,
                origin: 0.0,
                extent: 0.0,
                filter: None,
            };
        }
        let m = drawn as u32;
        let step = f64::from(n) / drawn;
        let footprints = (0..m).map(|i| (f64::from(i) * step, f64::from(i + 1) * step));
        Self {
            n: m,
            origin: 0.0,
            extent: 0.0,
            filter: Some(AxisFilter::new(n, footprints)),
        }
    }
}

/// Whether a `width × height` image drawn over `draw` device pixels
/// (`image_draw_size`: the extents of its columns and of its rows) reduces
/// along either axis.  A draw this holds for is resampled by [`Plan`]
/// whenever its axes map onto the device axes; on a rotated or skewed draw
/// the converse also holds.
#[cfg(feature = "cache")]
pub(crate) fn draw_reduces(width: u32, height: u32, (dw, dh): (u32, u32)) -> bool {
    reduces(width, f64::from(dw)) || reduces(height, f64::from(dh))
}

/// `true` when `n` samples drawn over `pixels` device pixels reduce.
fn reduces(n: u32, pixels: f64) -> bool {
    f64::from(n) > pixels * (1.0 + REDUCTION_MARGIN)
}

/// The resampling of one image for one draw.
pub(super) struct Plan {
    /// Source dimensions.
    src_w: u32,
    src_h: u32,
    /// Output dimensions.
    out_w: u32,
    out_h: u32,
    /// Filters along the source columns (x) and rows (y); `None` keeps the
    /// axis.  At least one is `Some`.
    cols: Option<AxisFilter>,
    rows: Option<AxisFilter>,
    /// The source columns `[first, end)` the output reads: those the column
    /// filter weights, or every column when the columns are kept.
    col_span: (u32, u32),
    /// The matrix the output is drawn through.
    ctm: Ctm,
}

impl Plan {
    /// Plan the resampling of a `width × height` image drawn through `ctm`,
    /// or `None` when no axis reduces.
    #[expect(
        clippy::many_single_char_names,
        reason = "a–f are the PDF matrix components"
    )]
    pub(super) fn new(ctm: &Ctm, width: u32, height: u32, window: &DeviceWindow) -> Option<Self> {
        if width == 0 || height == 0 || ctm.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let [a, b, c, d, e, f] = *ctm;
        // Device space here has integer pixel edges on both axes: x is the
        // bitmap column, y the bitmap row counted up from the bottom edge.
        // The image's u axis (columns, left to right) runs from (e, f)
        // along (a, b); its rows run top-down, from v = 1 to v = 0, so row
        // position t of h lies at v = 1 − t / h.
        let (cols, rows, ctm) = if b.abs() <= AXIS_TOLERANCE && c.abs() <= AXIS_TOLERANCE {
            // Columns along device x, rows along device y.
            let cols = AxisPlan::device_aligned(width, e, a, window.x)?;
            let rows = AxisPlan::device_aligned(height, f + d, -d, window.y)?;
            let ctm = [
                cols.extent,
                0.0,
                0.0,
                -rows.extent,
                cols.origin,
                rows.origin + rows.extent,
            ];
            (cols, rows, ctm)
        } else if a.abs() <= AXIS_TOLERANCE && d.abs() <= AXIS_TOLERANCE {
            // A quarter turn: columns along device y, rows along device x.
            let cols = AxisPlan::device_aligned(width, f, b, window.y)?;
            let rows = AxisPlan::device_aligned(height, e + c, -c, window.x)?;
            let ctm = [
                0.0,
                cols.extent,
                -rows.extent,
                0.0,
                rows.origin + rows.extent,
                cols.origin,
            ];
            (cols, rows, ctm)
        } else {
            (
                AxisPlan::uniform(width, a.hypot(b)),
                AxisPlan::uniform(height, c.hypot(d)),
                *ctm,
            )
        };
        if cols.filter.is_none() && rows.filter.is_none() {
            return None;
        }
        let col_span = cols.filter.as_ref().map_or((0, width), AxisFilter::span);
        Some(Self {
            src_w: width,
            src_h: height,
            out_w: cols.n,
            out_h: rows.n,
            col_span,
            cols: cols.filter,
            rows: rows.filter,
            ctm,
        })
    }

    /// Resample `src`, `src_w × src_h` pixels of `bpp` samples, into
    /// `out_w × out_h`.  `None` when `src` is not exactly that size.
    pub(super) fn resample<S: Sample>(&self, src: &[S], bpp: usize) -> Option<Vec<S>> {
        raster::vectorised(Resample {
            plan: self,
            src,
            bpp,
        })
    }

    /// [`Self::resample`], inlined into the caller's vector tier.
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn resample_rows<S: Sample>(&self, src: &[S], bpp: usize) -> Option<Vec<S>> {
        let (w, h) = (self.src_w as usize, self.src_h as usize);
        let row_len = w.checked_mul(bpp)?;
        if src.len() != row_len.checked_mul(h)? {
            return None;
        }
        let (out_w, out_h) = (self.out_w as usize, self.out_h as usize);
        if out_w == 0 || out_h == 0 {
            return Some(Vec::new());
        }
        let out_row_len = out_w * bpp;
        let w = <S::Wide as Wide>::of;
        let mut out = vec![S::ZERO; out_row_len.checked_mul(out_h)?];
        // `acc` holds the vertical pass's row carrying `frac` fraction bits;
        // only its samples `span` (the columns the output reads) are computed.
        let mut acc = vec![w(0); row_len];
        let span = self.col_span.0 as usize * bpp..self.col_span.1 as usize * bpp;

        for (oy, out_row) in out.chunks_exact_mut(out_row_len).enumerate() {
            let window = &mut acc[span.clone()];
            let frac = if let Some(rows) = &self.rows {
                window.fill(w(0));
                let (first, weights) = rows.taps(oy);
                for (j, &wt) in weights.iter().enumerate() {
                    if wt != 0 {
                        accumulate_row(window, &src[(first + j) * row_len..][span.clone()], wt);
                    }
                }
                WEIGHT_BITS
            } else {
                for (a, &v) in window.iter_mut().zip(&src[oy * row_len..][span.clone()]) {
                    *a = v.wide();
                }
                0
            };
            self.finish_row(&mut acc, span.clone(), frac, bpp, out_row);
        }
        Some(out)
    }

    /// Make output row `out` from `acc`, the vertical pass's row carrying
    /// `frac` fraction bits over the samples `span`: through the column
    /// filter, or rounded where the columns are kept.
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn finish_row<S: Sample>(
        &self,
        acc: &mut [S::Wide],
        span: std::ops::Range<usize>,
        frac: u32,
        bpp: usize,
        out: &mut [S],
    ) {
        let w = <S::Wide as Wide>::of;
        match &self.cols {
            Some(cols) => {
                // At most MID_BITS fraction bits enter the second pass.
                let shift = frac.saturating_sub(MID_BITS);
                if shift > 0 {
                    for a in &mut acc[span] {
                        *a = (*a + w(1 << (shift - 1))) >> shift;
                    }
                }
                reduce_row(acc, cols, bpp, out, frac - shift + WEIGHT_BITS);
            }
            None => {
                for (o, &a) in out.iter_mut().zip(&*acc) {
                    *o = round_shift(a, frac);
                }
            }
        }
    }
}

/// [`Plan::resample`] of `src`, `bpp` samples per pixel, as a kernel of
/// the host's vector tier.
struct Resample<'a, S> {
    plan: &'a Plan,
    src: &'a [S],
    bpp: usize,
}

impl<S: Sample> raster::Kernel for Resample<'_, S> {
    type Output = Option<Vec<S>>;
    #[expect(clippy::inline_always, reason = "inlined into the vector tier")]
    #[inline(always)]
    fn run(self) -> Self::Output {
        self.plan.resample_rows(self.src, self.bpp)
    }
}

/// `acc[x] += weight * row[x]` over a whole row.
#[expect(clippy::inline_always, reason = "inlined into the vector tier")]
#[inline(always)]
fn accumulate_row<S: Sample>(acc: &mut [S::Wide], row: &[S], weight: u32) {
    let weight = <S::Wide as Wide>::of(weight);
    for (a, &v) in acc.iter_mut().zip(row) {
        *a = *a + weight * v.wide();
    }
}

/// `round(v / 2^shift)` as a sample; the filter's sums never exceed
/// `MAX << shift`.
#[expect(clippy::inline_always, reason = "inlined into the vector tier")]
#[inline(always)]
fn round_shift<S: Sample>(v: S::Wide, shift: u32) -> S {
    let w = <S::Wide as Wide>::of;
    S::from_wide(((v + w(1 << (shift - 1))) >> shift).min(S::max_wide()))
}

/// Reduce one row of `bpp`-channel samples carrying `shift − WEIGHT_BITS`
/// fraction bits through `cols` into `out`.
///
/// The common shapes — one channel up to twelve taps, three channels up to
/// eight — run a fully unrolled loop.
#[inline(always)]
fn reduce_row<S: Sample>(
    row: &[S::Wide],
    cols: &AxisFilter,
    bpp: usize,
    out: &mut [S],
    shift: u32,
) {
    macro_rules! fixed {
        ($($n:literal: [$($t:literal),*]),*) => {
            match (bpp, cols.width) {
                $($(($n, $t) => return reduce_row_fixed::<S, $n, $t>(row, cols, out, shift),)*)*
                _ => {}
            }
        };
    }
    fixed!(1: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 3: [1, 2, 3, 4, 5, 6, 7, 8]);
    let width = cols.width;
    let pixels = out.chunks_exact_mut(bpp).zip(&cols.start);
    for ((px, &start), weights) in pixels.zip(cols.weights.chunks_exact(width)) {
        let src = &row[start as usize * bpp..][..width * bpp];
        for (ch, o) in px.iter_mut().enumerate() {
            let sum = weights
                .iter()
                .zip(src.chunks_exact(bpp))
                .fold(<S::Wide as Wide>::ZERO, |acc, (&wt, s)| {
                    acc + <S::Wide as Wide>::of(wt) * s[ch]
                });
            *o = round_shift::<S>(sum, shift);
        }
    }
}

/// [`reduce_row`] for `N` channels and a filter `T` taps wide.
#[expect(clippy::inline_always, reason = "inlined into the vector tier")]
#[inline(always)]
fn reduce_row_fixed<S: Sample, const N: usize, const T: usize>(
    row: &[S::Wide],
    cols: &AxisFilter,
    out: &mut [S],
    shift: u32,
) {
    let pixels = out.as_chunks_mut::<N>().0.iter_mut().zip(&cols.start);
    for ((px, &start), weights) in pixels.zip(cols.weights.as_chunks::<T>().0) {
        let src = &row[start as usize * N..][..T * N];
        let mut sum = [<S::Wide as Wide>::ZERO; N];
        for t in 0..T {
            for ch in 0..N {
                sum[ch] = sum[ch] + <S::Wide as Wide>::of(weights[t]) * src[t * N + ch];
            }
        }
        for (o, s) in px.iter_mut().zip(sum) {
            *o = round_shift::<S>(s, shift);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `img` resampled for drawing through `ctm` onto `window`, or `None`
    /// when the draw reduces neither axis.
    fn reduce(
        img: &ImageDescriptor,
        ctm: &Ctm,
        window: &DeviceWindow,
    ) -> Option<(ImageDescriptor, Ctm)> {
        reduce_for_draw(img, &Plan::new(ctm, img.width, img.height, window)?)
    }
    use crate::resources::image::ImageColorSpace;

    fn gray(width: u32, height: u32, data: Vec<u8>) -> ImageDescriptor {
        ImageDescriptor {
            width,
            height,
            color_space: ImageColorSpace::Gray,
            data: ImageData::Cpu(data),
            smask: None,
            filter: ImageFilter::Raw,
        }
    }

    /// Overlap of footprint `[s0, s1)` with sample `j`.
    fn overlap(s0: f64, s1: f64, j: usize) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "test indices are tiny")]
        let j = j as f64;
        (s1.min(j + 1.0) - s0.max(j)).max(0.0)
    }

    /// Floating-point mean of `values` over footprint `[s0, s1)`.
    fn exact_mean(values: &[u8], s0: f64, s1: f64) -> f64 {
        values
            .iter()
            .enumerate()
            .map(|(j, &v)| overlap(s0, s1, j) * f64::from(v))
            .sum::<f64>()
            / (s1 - s0)
    }

    /// The vertical pass computes only the source columns the column filter
    /// reads: a draw whose first pixel centre lies inside the image leaves
    /// the columns before that pixel's footprint unread, and the output is
    /// still the exact mean of each footprint, with the rows kept or
    /// reduced.
    #[test]
    fn vertical_pass_covers_only_the_columns_read() {
        let w = 100usize;
        for (h, d) in [(1u32, 1.0), (20, 2.0)] {
            let data: Vec<u8> = (0..w * h as usize)
                .map(|i| u8::try_from((i % w) * 2 + (i / w) % 3).unwrap())
                .collect();
            // 100 samples over device x 0.6 .. 10.6: pixel 0's centre is
            // outside, pixel 1 starts at sample 4.
            let ctm = [10.0, 0.0, 0.0, d, 0.6, 0.0];
            let plan = Plan::new(&ctm, 100, h, &DeviceWindow::UNBOUNDED).expect("plan");
            assert_eq!(plan.col_span, (4, 100), "h = {h}");
            assert_eq!(plan.out_w, 10);
            let out = plan.resample(&data, 1).expect("resampled");
            let out_h = plan.out_h as usize;
            let rows_per_out = h as usize / out_h;
            for (oy, out_row) in out.as_chunks::<10>().0.iter().enumerate() {
                for (ox, &got) in out_row.iter().enumerate() {
                    let s0 = 10.0f64.mul_add(f64::from(u8::try_from(ox).unwrap()), 4.0);
                    let rows = &data[oy * rows_per_out * w..][..rows_per_out * w];
                    let want = rows
                        .chunks_exact(w)
                        .map(|row| exact_mean(row, s0, (s0 + 10.0).min(100.0)))
                        .sum::<f64>()
                        / f64::from(u32::try_from(rows_per_out).unwrap());
                    assert!(
                        (f64::from(got) - want).abs() <= 1.0,
                        "h = {h}, ({ox}, {oy}): {got} vs {want}"
                    );
                }
            }
        }
    }

    /// A one-pixel-wide black stroke in every fourth column survives a 4:1
    /// reduction as a uniform quarter-grey, where point sampling at that
    /// step lands on the stroke either always or never.
    #[test]
    fn thin_stroke_contributes_to_every_pixel() {
        let (w, h) = (16u32, 4u32);
        let data = (0..h)
            .flat_map(|_| (0..w).map(|x| if x % 4 == 1 { 0 } else { 255 }))
            .collect();
        // Drawn 4 × 1 device pixels at the origin.
        let ctm = [4.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let (out, out_ctm) =
            reduce(&gray(w, h, data), &ctm, &DeviceWindow::UNBOUNDED).expect("reduced");
        assert_eq!((out.width, out.height), (4, 1));
        assert_eq!(out.data.as_cpu().unwrap(), &[191, 191, 191, 191]);
        assert_eq!(out_ctm, [4.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    /// Ten samples over three device pixels: each pixel averages 3⅓
    /// samples, splitting the boundary samples by their overlap.
    #[test]
    fn fractional_ratio_weights_boundary_samples_by_overlap() {
        let data: Vec<u8> = vec![0, 30, 60, 90, 120, 150, 180, 210, 240, 255];
        let ctm = [3.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let (out, _) =
            reduce(&gray(10, 1, data.clone()), &ctm, &DeviceWindow::UNBOUNDED).expect("reduced");
        let out = out.data.as_cpu().unwrap();
        let third = 10.0 / 3.0;
        for (i, &got) in out.iter().enumerate() {
            let i = f64::from(u8::try_from(i).unwrap());
            let want = exact_mean(&data, i * third, (i + 1.0) * third);
            assert!((f64::from(got) - want).abs() <= 0.6, "{i}: {got} vs {want}");
        }
    }

    /// A flipped, offset, non-integer draw reproduces the floating-point
    /// area average of every device pixel to within one count, and the
    /// returned matrix places output sample i on device pixel k₁ − 1 − i.
    #[test]
    fn flipped_fractional_draw_matches_exact_means() {
        let (w, h) = (37usize, 23usize);
        let data: Vec<u8> = (0..w * h)
            .map(|i| u8::try_from((i * 97 + i / 7) % 256).unwrap())
            .collect();
        // x: 37 samples from device 20.3 back to 9.1 — flipped, ratio ≈ 3.3.
        // y: 23 rows from device 10.6 (top row) down to 3.7 — ratio ≈ 3.3.
        let ctm = [-11.2, 0.0, 0.0, 6.9, 20.3, 3.7];
        let plan = Plan::new(&ctm, 37, 23, &DeviceWindow::UNBOUNDED).expect("plan");
        let out = plan.resample(&data, 1).expect("resampled");
        // Pixel centres covered: x 9.5 ..= 19.5 → 11 px; y 4.5 ..= 10.5 → 7 px.
        assert_eq!((plan.out_w, plan.out_h), (11, 7));
        assert_eq!(plan.ctm, [-11.0, 0.0, 0.0, 7.0, 20.0, 4.0]);
        // Footprint of device pixel k along an axis of n samples running
        // from `origin` with signed `extent`, in sample units.
        let footprint = |k: f64, n: f64, origin: f64, extent: f64| {
            let (a, b) = ((k - origin) * n / extent, (k + 1.0 - origin) * n / extent);
            (a.min(b).clamp(0.0, n), a.max(b).clamp(0.0, n))
        };
        for oy in 0..7u8 {
            // Output row 0 is the source top, on device row 10.
            let (t0, t1) = footprint(10.0 - f64::from(oy), 23.0, 10.6, -6.9);
            for ox in 0..11u8 {
                // Output column 0 is the source left, on device column 19.
                let (s0, s1) = footprint(19.0 - f64::from(ox), 37.0, 20.3, -11.2);
                let mut sum = 0.0;
                for (y, row) in data.chunks_exact(w).enumerate() {
                    let wy = overlap(t0, t1, y);
                    if wy > 0.0 {
                        sum = wy.mul_add(exact_mean(row, s0, s1), sum);
                    }
                }
                let want = sum / (t1 - t0);
                let got = f64::from(out[usize::from(oy) * 11 + usize::from(ox)]);
                assert!((got - want).abs() <= 1.0, "({ox}, {oy}): {got} vs {want}");
            }
        }
    }

    #[test]
    fn rgb_channels_average_independently() {
        // 4×1 RGB drawn 2 px wide.
        let img = ImageDescriptor {
            color_space: ImageColorSpace::Rgb,
            ..gray(4, 1, vec![255, 0, 0, 0, 0, 255, 10, 20, 30, 30, 40, 50])
        };
        let (out, _) = reduce(
            &img,
            &[2.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &DeviceWindow::UNBOUNDED,
        )
        .expect("reduced");
        assert_eq!((out.width, out.height), (2, 1));
        assert_eq!(out.data.as_cpu().unwrap(), &[128, 0, 128, 20, 30, 40]);
    }

    /// A quarter-turn draw reduces the source rows along device x and the
    /// columns along device y.
    #[test]
    fn quarter_turn_reduces_along_the_rotated_axes() {
        // 8 columns × 4 rows; rows 0..2 black, 2..4 white.
        let data: Vec<u8> = (0..4u8)
            .flat_map(|y| [if y < 2 { 0 } else { 255 }; 8])
            .collect();
        // u (columns) along +y over 4 px, v along −x: rows run along +x.
        let ctm = [0.0, 4.0, -2.0, 0.0, 2.0, 0.0];
        let plan = Plan::new(&ctm, 8, 4, &DeviceWindow::UNBOUNDED).expect("plan");
        let out = plan.resample(&data, 1).expect("resampled");
        assert_eq!((plan.out_w, plan.out_h), (4, 2));
        // Row t of 4 lies at device x = (2 − 2) + 2·t/4: the black top rows
        // are at x ∈ [0, 1).  The output keeps source orientation.
        assert_eq!(out, [0, 0, 0, 0, 255, 255, 255, 255]);
        assert_eq!(plan.ctm, [0.0, 4.0, -2.0, 0.0, 2.0, 0.0]);
    }

    /// Only the reduced axis is resampled; the upscaled one keeps its
    /// samples and its mapping.
    #[test]
    fn unreduced_axis_keeps_its_samples() {
        let data: Vec<u8> = (0..2u8).flat_map(|y| [y * 100; 8]).collect();
        let ctm = [2.0, 0.0, 0.0, 50.0, 0.0, 0.0];
        let (out, out_ctm) =
            reduce(&gray(8, 2, data), &ctm, &DeviceWindow::UNBOUNDED).expect("reduced");
        assert_eq!((out.width, out.height), (2, 2));
        assert_eq!(out.data.as_cpu().unwrap(), &[0, 0, 100, 100]);
        assert_eq!(out_ctm, [2.0, 0.0, 0.0, 50.0, 0.0, 0.0]);
    }

    #[test]
    fn full_resolution_and_upscaled_draws_are_not_resampled() {
        let img = gray(10, 10, vec![0; 100]);
        for ctm in [
            [10.0, 0.0, 0.0, 10.0, 0.5, 0.25],
            [9.75, 0.0, 0.0, -9.75, 0.3, 20.0],
            [25.0, 0.0, 0.0, -12.0, 3.0, 40.0],
            [0.0, 10.0, 10.0, 0.0, 0.0, 0.0],
            [9.0, 4.4, -4.4, 9.0, 0.0, 0.0],
        ] {
            assert!(
                reduce(&img, &ctm, &DeviceWindow::UNBOUNDED).is_none(),
                "{ctm:?}"
            );
        }
        let mask = SoftMask::new(10, 10, vec![0; 100]).unwrap();
        assert!(
            reduce_mask_for_draw(
                &mask,
                &[6.0, 0.0, 0.0, 12.0, 0.0, 0.0],
                &DeviceWindow::UNBOUNDED
            )
            .is_some()
        );
        assert!(
            reduce_mask_for_draw(
                &mask,
                &[12.0, 0.0, 0.0, 12.0, 0.0, 0.0],
                &DeviceWindow::UNBOUNDED
            )
            .is_none()
        );
    }

    /// A rotated draw resamples along the image's own axes to its drawn
    /// extent and keeps the matrix.
    #[test]
    fn skewed_draw_resamples_to_its_drawn_extent() {
        let img = gray(40, 40, vec![255; 1600]);
        let ctm = [6.0, 8.0, -8.0, 6.0, 50.0, 50.0];
        let (out, out_ctm) = reduce(&img, &ctm, &DeviceWindow::UNBOUNDED).expect("reduced");
        assert_eq!((out.width, out.height), (10, 10));
        assert!(out.data.as_cpu().unwrap().iter().all(|&v| v == 255));
        assert_eq!(out_ctm, ctm);
    }

    /// A stencil's resampled sample is 255 minus the paint coverage of its
    /// footprint: one painted sample in four leaves 191.
    #[test]
    fn stencil_reduces_to_its_paint_coverage() {
        let stencil = ImageDescriptor {
            color_space: ImageColorSpace::Mask,
            ..gray(4, 2, vec![0, 255, 0, 0, 255, 255, 0, 0])
        };
        let (out, _) = reduce(
            &stencil,
            &[2.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &DeviceWindow::UNBOUNDED,
        )
        .expect("reduced");
        assert_eq!(out.color_space, ImageColorSpace::Mask);
        assert_eq!((out.width, out.height), (2, 1));
        assert_eq!(out.data.as_cpu().unwrap(), &[191, 0]);
    }

    /// A bilevel mask reduces to the fraction of each pixel it admits.
    #[test]
    fn mask_reduces_to_its_mean_alpha() {
        let mask = SoftMask::new(6, 3, [[255, 0, 0, 255, 255, 255]; 3].concat()).unwrap();
        let (out, _) = reduce_mask_for_draw(
            &mask,
            &[2.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &DeviceWindow::UNBOUNDED,
        )
        .expect("reduced");
        assert_eq!((out.width(), out.height()), (2, 1));
        assert_eq!(out.alpha(), &[85, 255]);
    }

    /// A 16-bit mask reduces in its 16-bit alpha, which it keeps, its
    /// 8-bit alpha the nearest bytes of that.
    #[test]
    fn a_16_bit_mask_reduces_keeping_its_16_bit_alpha() {
        let row = [u16::MAX, 0, 0, u16::MAX, u16::MAX, u16::MAX];
        let mask = SoftMask::new16(6, 3, row.repeat(3)).unwrap();
        let (out, _) = reduce_mask_for_draw(
            &mask,
            &[2.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &DeviceWindow::UNBOUNDED,
        )
        .expect("reduced");
        assert_eq!((out.width(), out.height()), (2, 1));
        assert_eq!(out.alpha16(), Some(&[21_845, u16::MAX][..]));
        assert_eq!(out.alpha(), &[85, 255]);
    }

    /// 16-bit samples at full scale reduce without overflow to their exact
    /// means: a 256 × 256 image of full samples to one full sample, and
    /// a row of full and empty samples to their means, to within a count;
    /// widened 8-bit samples reduce to the 8-bit reduction widened, to
    /// within one 8-bit level.
    #[test]
    fn a_16_bit_image_at_full_scale_reduces_to_its_means() {
        let ctm = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let plan = Plan::new(&ctm, 256, 256, &DeviceWindow::UNBOUNDED).expect("reduces");
        let full = plan
            .resample(&vec![u16::MAX; 256 * 256], 1)
            .expect("resampled");
        assert_eq!(full, [u16::MAX]);
        let row = [u16::MAX, u16::MAX, 0, u16::MAX];
        let half = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let plan = Plan::new(&half, 4, 1, &DeviceWindow::UNBOUNDED).expect("reduces");
        let means = plan.resample(&row, 1).expect("resampled");
        assert_eq!(means[0], u16::MAX);
        assert!(means[1].abs_diff(32_768) <= 1, "{means:?}");
        let bytes: Vec<u8> = (0..64u8).map(|v| v.wrapping_mul(37)).collect();
        let plan = Plan::new(
            &[3.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            16,
            4,
            &DeviceWindow::UNBOUNDED,
        )
        .expect("reduces");
        let narrow = plan.resample(&bytes, 1).expect("resampled");
        let wide: Vec<u16> = bytes.iter().map(|&v| u16::from_u8(v)).collect();
        let wide = plan.resample(&wide, 1).expect("resampled");
        for (w, n) in wide.iter().zip(&narrow) {
            assert!(
                w.abs_diff(u16::from_u8(*n)) <= 257,
                "{wide:?} vs {narrow:?}"
            );
        }
    }

    /// The sample of a `w × h` gray image drawn through `ctm` whose area
    /// holds the centre of device pixel `(px, py)`, if any.
    #[expect(
        clippy::many_single_char_names,
        reason = "a–f are the PDF matrix components"
    )]
    fn sample_at(data: &[u8], (w, h): (u32, u32), ctm: &Ctm, px: f64, py: f64) -> Option<u8> {
        let [a, b, c, d, e, f] = *ctm;
        let det = a.mul_add(d, -b * c);
        let (x, y) = (px + 0.5 - e, py + 0.5 - f);
        let (u, v) = (d.mul_add(x, -c * y) / det, a.mul_add(y, -b * x) / det);
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "u and v are in [0, 1)"
        )]
        let (col, row) = (
            (u * f64::from(w)) as usize,
            ((1.0 - v) * f64::from(h)) as usize,
        );
        Some(data[row.min(h as usize - 1) * w as usize + col])
    }

    /// A windowed reduction paints every window pixel the unwindowed one
    /// does, with the same value, and holds no sample outside the window.
    #[test]
    fn windowed_reduction_matches_the_unwindowed_one_inside_the_window() {
        let (w, h) = (97u32, 61u32);
        let data: Vec<u8> = (0..w * h)
            .map(|i| u8::try_from((i * 37 + i / w * 11) % 251).unwrap())
            .collect();
        let img = gray(w, h, data);
        let window = DeviceWindow {
            x: (5.0, 17.0),
            y: (3.0, 11.0),
        };
        for ctm in [
            [30.0, 0.0, 0.0, 20.0, -4.3, -2.6],
            [-30.0, 0.0, 0.0, -20.0, 25.7, 22.2],
            [0.0, 21.0, -33.0, 0.0, 26.4, -3.1],
            [0.0, -21.0, 33.0, 0.0, -6.4, 19.9],
        ] {
            let (full, full_ctm) = reduce(&img, &ctm, &DeviceWindow::UNBOUNDED).expect("reduced");
            let (cut, cut_ctm) = reduce(&img, &ctm, &window).expect("reduced");
            let full_dims = (full.width, full.height);
            let cut_dims = (cut.width, cut.height);
            assert!(cut.width * cut.height < full.width * full.height, "{ctm:?}");
            let (full, cut) = (full.data.as_cpu().unwrap(), cut.data.as_cpu().unwrap());
            let mut painted = 0;
            for py in -2..25 {
                for px in -2..30 {
                    let (x, y) = (f64::from(px), f64::from(py));
                    let inside = (window.x.0..window.x.1).contains(&x)
                        && (window.y.0..window.y.1).contains(&y);
                    let got = sample_at(cut, cut_dims, &cut_ctm, x, y);
                    if inside {
                        let want = sample_at(full, full_dims, &full_ctm, x, y);
                        assert_eq!(got, want, "{ctm:?} pixel ({px}, {py})");
                        painted += usize::from(got.is_some());
                    } else {
                        assert_eq!(got, None, "{ctm:?} pixel ({px}, {py})");
                    }
                }
            }
            assert!(painted > 0, "{ctm:?}");
        }
    }

    /// An axis the whole draw leaves unreduced, its pixels as many as its
    /// samples, stays unreduced under a window that covers fewer.
    #[test]
    fn a_window_does_not_reduce_an_axis_the_whole_draw_leaves_alone() {
        // Ten samples over 9.6 pixels: reducing (n > 1.03125 · extent), yet
        // the pixel centres they cover number ten.
        let window = (0.0, 5.0);
        for (origin, extent) in [(0.2, 9.6), (9.8, -9.6)] {
            let whole =
                AxisPlan::device_aligned(10, origin, extent, (f64::NEG_INFINITY, f64::INFINITY))
                    .expect("drawn");
            let cut = AxisPlan::device_aligned(10, origin, extent, window).expect("drawn");
            assert!(whole.filter.is_none(), "{origin} {extent}");
            assert!(cut.filter.is_none(), "{origin} {extent}");
        }
    }

    /// A window that holds none of the reduced draw's pixels draws none:
    /// the draw reduces to no sample there.  Drawn unreduced instead, a
    /// window holding a pixel whose centre lies on the draw's edge would
    /// paint it, where the whole draw, reduced, does not.
    #[test]
    fn window_missing_the_draw_reduces_to_nothing() {
        let img = gray(40, 40, vec![0; 1600]);
        let ctm = [10.0, 0.0, 0.0, 10.0, 0.0, 0.0];
        for window in [
            DeviceWindow {
                x: (100.0, 120.0),
                y: (0.0, 10.0),
            },
            DeviceWindow {
                x: (0.0, 10.0),
                y: (10.0, 11.0),
            },
        ] {
            let (reduced, _) = reduce(&img, &ctm, &window).expect("the draw reduces");
            assert_eq!(reduced.width * reduced.height, 0, "{window:?}");
        }
    }

    /// Bitmap rows count down from the top edge; window rows count up.
    #[test]
    fn bitmap_rect_converts_to_device_rows_and_clamps() {
        let w = DeviceWindow::of_bitmap_rect(100, 50, [-3, 10, 40, 60]);
        assert_eq!(
            w,
            DeviceWindow {
                x: (0.0, 40.0),
                y: (0.0, 40.0),
            }
        );
    }

    /// Weights of every output sum to exactly one, whatever the ratio.
    #[test]
    fn weights_always_sum_to_one() {
        for (n, m) in [(7u32, 3u32), (1000, 299), (65, 64), (3, 1), (5000, 7)] {
            let step = f64::from(n) / f64::from(m);
            let f = AxisFilter::new(
                n,
                (0..m).map(|i| (f64::from(i) * step, f64::from(i + 1) * step)),
            );
            for i in 0..f.start.len() {
                let (first, w) = f.taps(i);
                assert_eq!(w.iter().sum::<u32>(), 1 << WEIGHT_BITS, "{n}/{m} #{i}");
                assert!(first + w.len() <= n as usize);
            }
        }
    }
}
