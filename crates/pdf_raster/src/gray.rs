//! RGB → grayscale conversion (PDF `DeviceRGB` → `DeviceGray`, 15-bit fixed
//! point).
//!
//! The definition shared by every tier is
//!
//! ```text
//! gray = (9830·r + 19333·g + 3605·b + 16384) >> 15
//! ```
//!
//! — the weights `0.30 r + 0.59 g + 0.11 b` of ISO 32000-1 §10.3.3,
//! quantised to 1/32768 with round-half-up. The coefficient sum is
//! exactly 32768, so `r == g == b` maps to itself at
//! every level. The power-of-two denominator is what lets the SIMD tier
//! be byte-exact with the scalar reference: `_mm_madd_epi16` produces
//! the dot product directly and a single shift replaces the decimal
//! divide (the parity test is exhaustive over all 2²⁴ inputs).
//!
//! Every conversion keeps the alpha plane of its source, unchanged: the
//! gray of a pixel is not premultiplied by its alpha.

use color::{Gray8, Gray16, Pixel, Rgb8, Rgb16};
use pdf_interp::renderer::FinishedCanvas;
use raster::Bitmap;

#[cfg(target_arch = "aarch64")]
mod neon;

/// Convert an RGB bitmap to grayscale with the `DeviceRGB` → `DeviceGray`
/// weights of ISO 32000-1 §10.3.3.  The alpha plane, if any, is copied.
#[must_use]
pub fn rgb_to_gray(src: &Bitmap<Rgb8>) -> Bitmap<Gray8> {
    let mut dst = Bitmap::<Gray8>::new(src.width, src.height, 1, src.has_alpha());
    let stride = dst.stride;
    rgb_rows_to_gray(src, dst.data_mut(), stride);
    copy_alpha(src, &mut dst);
    dst
}

/// Copy the alpha plane of `src` to that of `dst`, both of one size; a
/// bitmap without one leaves `dst` as it is.
fn copy_alpha<S: color::Sample, C: Pixel<Sample = S>, G: Pixel<Sample = S>>(
    src: &Bitmap<C>,
    dst: &mut Bitmap<G>,
) {
    if let (Some(from), Some(to)) = (src.alpha_plane(), dst.alpha_plane_mut()) {
        to.copy_from_slice(from);
    }
}

/// [`rgb_to_gray`] writing gray row `y` to `out[y * stride..y * stride + width]`.
///
/// `out` must hold `(height - 1) * stride + width` bytes and
/// `stride ≥ width`.
pub(crate) fn rgb_rows_to_gray(src: &Bitmap<Rgb8>, out: &mut [u8], stride: usize) {
    let w = src.width as usize;
    for y in 0..src.height {
        let src_row = &src.row_bytes(y)[..w * 3];
        convert_row(src_row, &mut out[y as usize * stride..][..w]);
    }
}

/// The rows of `src` written to `out`, row `y` at
/// `out[y * stride..y * stride + width]`.
///
/// `out` must hold `(height - 1) * stride + width` bytes and
/// `stride ≥ width`.
pub(crate) fn gray_rows_copy(src: &Bitmap<Gray8>, out: &mut [u8], stride: usize) {
    let w = src.width as usize;
    for y in 0..src.height {
        out[y as usize * stride..][..w].copy_from_slice(&src.row_bytes(y)[..w]);
    }
}

/// [`rgb16_to_gray16`] writing gray row `y` to
/// `out[y * stride..y * stride + width]`, in samples.
///
/// `out` must hold `(height - 1) * stride + width` samples and
/// `stride ≥ width`.
pub(crate) fn rgb16_rows_to_gray16(src: &Bitmap<Rgb16>, out: &mut [u16], stride: usize) {
    let w = src.width as usize;
    for y in 0..src.height {
        convert_row16(
            &src.row_samples(y)[..w * 3],
            &mut out[y as usize * stride..][..w],
        );
    }
}

/// [`rgb_to_gray`] in the RGB bitmap's own allocation.
///
/// The packed gray rows are written over the front of the colour buffer,
/// which is truncated to `width * height` bytes and keeps its capacity. The
/// alpha plane, if any, is kept.
#[must_use]
pub fn rgb_into_gray(src: Bitmap<Rgb8>) -> Bitmap<Gray8> {
    into_gray(src, convert_row)
}

/// [`rgb16_to_gray16`] in the RGB bitmap's own allocation, as
/// [`rgb_into_gray`] does at 8 bits.
#[must_use]
pub fn rgb16_into_gray16(src: Bitmap<Rgb16>) -> Bitmap<Gray16> {
    into_gray(src, convert_row16)
}

/// [`rgb_to_gray`] with each gray sample followed by its alpha, opaque
/// for a bitmap without an alpha plane: row `y` at
/// `out[y * stride..y * stride + width * 2]`.
///
/// `out` must hold `(height - 1) * stride + width * 2` bytes and
/// `stride ≥ width * 2`.
pub(crate) fn rgb_rows_to_gray_alpha(src: &Bitmap<Rgb8>, out: &mut [u8], stride: usize) {
    let w = src.width as usize;
    let mut gray = vec![0; w];
    for y in 0..src.height {
        convert_row(&src.row_bytes(y)[..w * 3], &mut gray);
        raster::interleave_alpha::<u8, 1>(
            &gray,
            src.alpha_row(y),
            &mut out[y as usize * stride..][..w * 2],
        );
    }
}

/// The packed gray bitmap of `src`, each row converted by `convert` over
/// the front of the colour buffer, with the alpha plane of `src`.
///
/// Gray row `y` occupies samples `[y·w, y·w + w)` and RGB row `y` starts at
/// `y·stride ≥ 3·y·w`, so for `y ≥ 1` the destination row ends at or before
/// the source row begins and the two are disjoint halves of one
/// `split_at_mut`. Row 0 overlaps itself and is converted from a copy.
fn into_gray<S: color::Sample, C: Pixel<Sample = S>, G: Pixel<Sample = S>>(
    mut src: Bitmap<C>,
    convert: fn(&[S], &mut [S]),
) -> Bitmap<G> {
    let alpha = src.take_alpha_plane();
    let (width, height, stride) = (src.width, src.height, src.stride);
    let w = width as usize;
    let mut data = src.into_data();
    if height > 0 && w > 0 {
        let row0 = data[..w * 3].to_vec();
        convert(&row0, &mut data[..w]);
        for y in 1..height as usize {
            let (dst, src) = data.split_at_mut(y * stride);
            convert(&src[..w * 3], &mut dst[y * w..(y + 1) * w]);
        }
    }
    data.truncate(w * height as usize);
    Bitmap::from_packed(width, height, data).with_alpha_plane(alpha)
}

/// [`rgb_to_gray`] at 16 bits: the same 1.15 weights applied to 16-bit
/// samples, whose weighted sum `32768 · 65535 + 16384` fits `u32`.  The
/// alpha plane, if any, is copied.
#[must_use]
pub fn rgb16_to_gray16(src: &Bitmap<Rgb16>) -> Bitmap<Gray16> {
    let mut dst = Bitmap::<Gray16>::new(src.width, src.height, 1, src.has_alpha());
    let w = src.width as usize;
    for y in 0..src.height {
        convert_row16(
            &src.row_samples(y)[..w * 3],
            &mut dst.row_samples_mut(y)[..w],
        );
    }
    copy_alpha(src, &mut dst);
    dst
}

/// One row of [`rgb16_to_gray16`].
fn convert_row16(src_row: &[u16], dst_row: &mut [u16]) {
    for (dst_px, rgb) in dst_row.iter_mut().zip(src_row.as_chunks::<3>().0) {
        *dst_px = color::convert::gray_at(*rgb);
    }
}

/// Per-row dispatch.  x86-64: the AVX2 kernel where the CPU has AVX2, else
/// the SSE4.1 one where it has SSSE3 and SSE4.1, else the scalar loop.
/// aarch64: the NEON kernel over the whole 16-pixel blocks and the scalar
/// loop over the rest.
///
/// Measured on a 2550-pixel row (`kernel_throughput` below), the AVX2
/// kernel is the fastest tier on both build targets, including builds that
/// enable AVX2 or AVX-512 statically: there LLVM vectorises the scalar loop,
/// but it assembles each pixel's three bytes through general registers.
fn convert_row(src_row: &[u8], dst_row: &mut [u8]) {
    debug_assert_eq!(
        src_row.len(),
        dst_row.len() * 3,
        "convert_row: src must hold exactly 3 bytes per dst pixel",
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the target feature the kernel declares is
            // runtime-confirmed above.
            #[expect(unsafe_code, reason = "SIMD tier behind runtime feature detection")]
            unsafe {
                convert_row_avx2(src_row, dst_row);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: both target features the kernel declares are
            // runtime-confirmed above.
            #[expect(unsafe_code, reason = "SIMD tier behind runtime feature detection")]
            unsafe {
                convert_row_sse41(src_row, dst_row);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    let done = neon::convert_blocks(src_row, dst_row);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    convert_row_scalar(&src_row[3 * done..], &mut dst_row[done..]);
}

/// Scalar reference: one pixel at a time.
fn convert_row_scalar(src_row: &[u8], dst_row: &mut [u8]) {
    for (dst_px, rgb) in dst_row.iter_mut().zip(src_row.as_chunks::<3>().0.iter()) {
        *dst_px = color::convert::gray_at(*rgb);
    }
}

/// SSE4.1 tier: 16 pixels (48 source bytes) per iteration.
///
/// Deinterleaves each channel with three `pshufb` masks per channel,
/// pairs the channels as `[r, g]` / `[b, 1]` 16-bit lanes, and reduces
/// with `_mm_madd_epi16` against `[R, G]` / `[B,
/// LUMA_BIAS]` — the `1` in the data lane turns the bias coefficient
/// into the round-half-up addend. All intermediates fit their lanes:
/// coefficients < 2¹⁵ as i16, per-pair dot products ≤ 32768·255 +
/// 16384 < 2³¹ as i32.
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "x86 intrinsics for the RGB deinterleave + madd luma kernel"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "r/g/b are the domain names for the colour channels"
)]
#[expect(
    clippy::too_many_lines,
    reason = "shuffle-mask tables and the block loop form one coherent kernel"
)]
#[target_feature(enable = "ssse3", enable = "sse4.1")]
fn convert_row_sse41(src_row: &[u8], dst_row: &mut [u8]) {
    use color::convert::{GRAY_BIAS as LUMA_BIAS, GRAY_SHIFT as LUMA_SHIFT, GRAY_WEIGHTS};
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_madd_epi16, _mm_or_si128, _mm_packus_epi16,
        _mm_packus_epi32, _mm_set1_epi8, _mm_set1_epi32, _mm_setzero_si128, _mm_shuffle_epi8,
        _mm_srli_epi32, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };

    /// `pshufb` masks deinterleaving channel `c` from a 48-byte block:
    /// output byte `j` (pixel `j`'s channel) lives at source byte
    /// `3·j + c`, which falls in load `(3·j + c) / 16` at local offset
    /// `(3·j + c) % 16`; every other mask entry is the 0x80 zero
    /// sentinel so the three shuffles OR together.
    const fn channel_masks(c: usize) -> [[u8; 16]; 3] {
        assert!(c < 3, "channel index out of range");
        let mut out = [[0x80u8; 16]; 3];
        let mut j = 0;
        while j < 16 {
            let src = 3 * j + c;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "src % 16 < 16 by construction"
            )]
            {
                out[src / 16][j] = (src % 16) as u8;
            }
            j += 1;
        }
        out
    }

    const R: [[u8; 16]; 3] = channel_masks(0);
    const G: [[u8; 16]; 3] = channel_masks(1);
    const B: [[u8; 16]; 3] = channel_masks(2);

    #[inline]
    fn m128(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: loadu has no alignment requirement; the array is 16 bytes.
        #[expect(unsafe_code, reason = "unaligned 16-byte constant load")]
        unsafe {
            _mm_loadu_si128(bytes.as_ptr().cast())
        }
    }

    let px_count = dst_row.len().min(src_row.len() / 3);
    let blocks = px_count / 16;

    #[expect(
        clippy::cast_possible_wrap,
        reason = "packed coefficient constants are < 2^31"
    )]
    let (rg_coef, b1_coef) = (
        _mm_set1_epi32(((GRAY_WEIGHTS[1] << 16) | GRAY_WEIGHTS[0]) as i32),
        _mm_set1_epi32(((LUMA_BIAS << 16) | GRAY_WEIGHTS[2]) as i32),
    );
    let ones = _mm_set1_epi8(1);
    let zero = _mm_setzero_si128();

    for blk in 0..blocks {
        let s = blk * 48;
        // SAFETY: blk < px_count/16 ⇒ s + 48 ≤ px_count·3 ≤ src_row.len().
        let (v0, v1, v2) = unsafe {
            (
                _mm_loadu_si128(src_row.as_ptr().add(s).cast()),
                _mm_loadu_si128(src_row.as_ptr().add(s + 16).cast()),
                _mm_loadu_si128(src_row.as_ptr().add(s + 32).cast()),
            )
        };

        let r = _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(v0, m128(&R[0])),
                _mm_shuffle_epi8(v1, m128(&R[1])),
            ),
            _mm_shuffle_epi8(v2, m128(&R[2])),
        );
        let g = _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(v0, m128(&G[0])),
                _mm_shuffle_epi8(v1, m128(&G[1])),
            ),
            _mm_shuffle_epi8(v2, m128(&G[2])),
        );
        let b = _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(v0, m128(&B[0])),
                _mm_shuffle_epi8(v1, m128(&B[1])),
            ),
            _mm_shuffle_epi8(v2, m128(&B[2])),
        );

        // Interleave to [r, g] / [b, 1] byte pairs, then zero-extend to
        // the i16 lane layout `_mm_madd_epi16` reduces pairwise.
        let rg_lo = _mm_unpacklo_epi8(r, g);
        let rg_hi = _mm_unpackhi_epi8(r, g);
        let b1_lo = _mm_unpacklo_epi8(b, ones);
        let b1_hi = _mm_unpackhi_epi8(b, ones);

        let q = |rg_bytes: __m128i, b1_bytes: __m128i| -> __m128i {
            let sum = _mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi8(rg_bytes, zero), rg_coef),
                _mm_madd_epi16(_mm_unpacklo_epi8(b1_bytes, zero), b1_coef),
            );
            let sum_hi = _mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi8(rg_bytes, zero), rg_coef),
                _mm_madd_epi16(_mm_unpackhi_epi8(b1_bytes, zero), b1_coef),
            );
            _mm_packus_epi32(
                _mm_srli_epi32(sum, LUMA_SHIFT.cast_signed()),
                _mm_srli_epi32(sum_hi, LUMA_SHIFT.cast_signed()),
            )
        };
        let gray16_lo = q(rg_lo, b1_lo); // pixels 0..8 as u16
        let gray16_hi = q(rg_hi, b1_hi); // pixels 8..16 as u16
        let gray = _mm_packus_epi16(gray16_lo, gray16_hi);

        // SAFETY: blk < px_count/16 ⇒ blk·16 + 16 ≤ px_count ≤ dst_row.len().
        unsafe {
            _mm_storeu_si128(dst_row.as_mut_ptr().add(blk * 16).cast(), gray);
        }
    }

    let done = blocks * 16;
    convert_row_scalar(&src_row[done * 3..], &mut dst_row[done..]);
}

/// AVX2 tier: 32 pixels (96 source bytes) per iteration.
///
/// The two 128-bit lanes of each register hold two 16-pixel blocks: lane 0
/// the source bytes `[0, 48)` of the iteration, lane 1 the bytes
/// `[48, 96)`.  Every step of the SSE4.1 kernel is lane-local (`pshufb`,
/// the byte unpacks, `pmaddwd`, the packs), so the same masks and the same
/// arithmetic run on both blocks at once, and the packed result holds
/// lane 0's 16 grays followed by lane 1's: the 32 pixels in order.  The
/// remainder of fewer than 32 pixels goes to the SSE4.1 kernel.
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "x86 intrinsics for the RGB deinterleave + madd luma kernel"
)]
#[expect(
    clippy::many_single_char_names,
    reason = "r/g/b are the domain names for the colour channels"
)]
#[target_feature(enable = "avx2")]
fn convert_row_avx2(src_row: &[u8], dst_row: &mut [u8]) {
    use color::convert::{GRAY_BIAS as LUMA_BIAS, GRAY_SHIFT as LUMA_SHIFT, GRAY_WEIGHTS};
    use std::arch::x86_64::{
        __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_madd_epi16, _mm256_or_si256,
        _mm256_packus_epi16, _mm256_packus_epi32, _mm256_set_m128i, _mm256_set1_epi8,
        _mm256_set1_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi32,
        _mm256_storeu_si256, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };

    /// The SSE4.1 kernel's `pshufb` masks for channel `c`, in both lanes.
    const fn channel_masks(c: usize) -> [[u8; 32]; 3] {
        let mut out = [[0x80u8; 32]; 3];
        let mut j = 0;
        while j < 16 {
            let src = 3 * j + c;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "src % 16 < 16 by construction"
            )]
            {
                out[src / 16][j] = (src % 16) as u8;
                out[src / 16][j + 16] = (src % 16) as u8;
            }
            j += 1;
        }
        out
    }

    const R: [[u8; 32]; 3] = channel_masks(0);
    const G: [[u8; 32]; 3] = channel_masks(1);
    const B: [[u8; 32]; 3] = channel_masks(2);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn m256(bytes: &[u8; 32]) -> __m256i {
        use std::arch::x86_64::_mm256_loadu_si256;
        // SAFETY: loadu has no alignment requirement; the array is 32 bytes.
        #[expect(unsafe_code, reason = "unaligned 32-byte constant load")]
        unsafe {
            _mm256_loadu_si256(bytes.as_ptr().cast())
        }
    }

    let px_count = dst_row.len().min(src_row.len() / 3);
    let blocks = px_count / 32;

    #[expect(
        clippy::cast_possible_wrap,
        reason = "packed coefficient constants are < 2^31"
    )]
    let (rg_coef, b1_coef) = (
        _mm256_set1_epi32(((GRAY_WEIGHTS[1] << 16) | GRAY_WEIGHTS[0]) as i32),
        _mm256_set1_epi32(((LUMA_BIAS << 16) | GRAY_WEIGHTS[2]) as i32),
    );
    let ones = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let (r_masks, g_masks, b_masks) = (
        R.map(|m| m256(&m)),
        G.map(|m| m256(&m)),
        B.map(|m| m256(&m)),
    );

    for blk in 0..blocks {
        let s = blk * 96;
        // SAFETY: blk < px_count/32 ⇒ s + 96 ≤ px_count·3 ≤ src_row.len().
        let v: [__m256i; 3] = std::array::from_fn(|k| unsafe {
            let p = src_row.as_ptr().add(s + 16 * k);
            _mm256_set_m128i(_mm_loadu_si128(p.add(48).cast()), _mm_loadu_si128(p.cast()))
        });
        let channel = |masks: &[__m256i; 3]| {
            _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_shuffle_epi8(v[0], masks[0]),
                    _mm256_shuffle_epi8(v[1], masks[1]),
                ),
                _mm256_shuffle_epi8(v[2], masks[2]),
            )
        };
        let (r, g, b) = (channel(&r_masks), channel(&g_masks), channel(&b_masks));

        let rg_lo = _mm256_unpacklo_epi8(r, g);
        let rg_hi = _mm256_unpackhi_epi8(r, g);
        let b1_lo = _mm256_unpacklo_epi8(b, ones);
        let b1_hi = _mm256_unpackhi_epi8(b, ones);

        let q = |rg_bytes: __m256i, b1_bytes: __m256i| -> __m256i {
            let sum = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi8(rg_bytes, zero), rg_coef),
                _mm256_madd_epi16(_mm256_unpacklo_epi8(b1_bytes, zero), b1_coef),
            );
            let sum_hi = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi8(rg_bytes, zero), rg_coef),
                _mm256_madd_epi16(_mm256_unpackhi_epi8(b1_bytes, zero), b1_coef),
            );
            _mm256_packus_epi32(
                _mm256_srli_epi32(sum, LUMA_SHIFT.cast_signed()),
                _mm256_srli_epi32(sum_hi, LUMA_SHIFT.cast_signed()),
            )
        };
        let gray = _mm256_packus_epi16(q(rg_lo, b1_lo), q(rg_hi, b1_hi));

        // SAFETY: blk < px_count/32 ⇒ blk·32 + 32 ≤ px_count ≤ dst_row.len().
        unsafe {
            _mm256_storeu_si256(dst_row.as_mut_ptr().add(blk * 32).cast(), gray);
        }
    }

    let done = blocks * 32;
    // AVX2 implies SSSE3 and SSE4.1.
    convert_row_sse41(
        &src_row[done * 3..px_count * 3],
        &mut dst_row[done..px_count],
    );
}

/// Reduce each pixel of a finished RGB page in `space` to its gray, the
/// colour of a page whose transparency group composites in gray (ISO
/// 32000-2 §11.4.7): the `DeviceRGB` → `DeviceGray` weights of its sRGB
/// value, a wide value converted to sRGB first.  A neutral keeps its
/// value in either space; a page of another model is left as it is.
pub(crate) fn reduce_to_gray(page: &mut FinishedCanvas, space: pdf_interp::WorkingSpace) {
    match page {
        FinishedCanvas::Rgb8(b) => {
            for y in 0..b.height {
                for px in b.row_samples_mut(y).as_chunks_mut::<3>().0 {
                    *px = [color::convert::gray_at(*px); 3];
                }
            }
        }
        FinishedCanvas::Rgb16(b) => {
            for y in 0..b.height {
                for px in b.row_samples_mut(y).as_chunks_mut::<3>().0 {
                    let srgb = match space {
                        pdf_interp::WorkingSpace::Srgb => *px,
                        pdf_interp::WorkingSpace::Wide => pdf_interp::working_space::to_srgb16(*px),
                    };
                    *px = [color::convert::gray_at(srgb); 3];
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    /// The 16-bit converter is the 8-bit one on widened samples to within
    /// rounding, and maps neutrals to themselves.
    #[test]
    fn sixteen_bit_gray_matches_the_8_bit_weights() {
        use color::Sample;
        let mut rgb = Bitmap::<Rgb16>::new(4, 1, 1, false);
        let px = [[0u8, 0, 0], [255, 255, 255], [200, 30, 60], [17, 140, 251]];
        for (out, p) in rgb
            .row_samples_mut(0)
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(px)
        {
            out.copy_from_slice(&p.map(u16::from_u8));
        }
        let gray = rgb16_to_gray16(&rgb);
        let mut rgb8 = Bitmap::<Rgb8>::new(4, 1, 1, false);
        rgb8.row_bytes_mut(0).copy_from_slice(px.as_flattened());
        let gray8 = rgb_to_gray(&rgb8);
        for (wide, narrow) in gray.row_samples(0).iter().zip(gray8.row_bytes(0)) {
            assert!(wide.to_u8().abs_diff(*narrow) <= 1, "{wide} {narrow}");
        }
        assert_eq!(gray.row_samples(0)[..2], [0, u16::MAX]);
    }

    use super::*;

    fn bitmap_from_pixels(pixels: &[[u8; 3]], w: u32, h: u32) -> Bitmap<Rgb8> {
        assert_eq!(pixels.len(), (w * h) as usize);
        let mut bmp = Bitmap::<Rgb8>::new(w, h, 3, false);
        for y in 0..h {
            let row = &mut bmp.row_bytes_mut(y)[..(w * 3) as usize];
            for x in 0..w as usize {
                row[x * 3..x * 3 + 3].copy_from_slice(&pixels[y as usize * w as usize + x]);
            }
        }
        bmp
    }

    #[test]
    fn luma_uses_15_bit_fixed_point_rounding() {
        // Pin the exact fixed-point definition
        // `(9830·r + 19333·g + 3605·b + 16384) >> 15` on inputs where it
        // differs (by exactly one level) from the decimal
        // `(30·r + 59·g + 11·b + 50) / 100` — a regression to the decimal
        // divide flips these.
        let cases: [([u8; 3], u8); 3] =
            [([0, 60, 10], 36), ([0, 150, 0], 88), ([255, 255, 255], 255)];
        let pixels: Vec<[u8; 3]> = cases.iter().map(|&(px, _)| px).collect();
        let bmp = bitmap_from_pixels(&pixels, 3, 1);
        let gray = rgb_to_gray(&bmp);
        for (i, &(px, want)) in cases.iter().enumerate() {
            assert_eq!(
                gray.row_bytes(0)[i],
                want,
                "luma({px:?}) must be {want} under 15-bit fixed point"
            );
        }
    }

    #[test]
    fn copying_conversions_keep_the_alpha_plane() {
        let mut rgb = Bitmap::<Rgb8>::new(2, 1, 4, true);
        rgb.row_bytes_mut(0)[..6].copy_from_slice(&[10, 10, 10, 20, 20, 20]);
        rgb.alpha_plane_mut().unwrap().copy_from_slice(&[0, 200]);
        let gray = rgb_to_gray(&rgb);
        assert_eq!(&gray.row_bytes(0)[..2], &[10, 20]);
        assert_eq!(gray.alpha_plane(), Some(&[0, 200][..]));
        assert!(!rgb_to_gray(&bitmap_from_pixels(&[[1, 2, 3]], 1, 1)).has_alpha());
        let mut wide = Bitmap::<Rgb16>::new(1, 1, 1, true);
        wide.row_samples_mut(0).copy_from_slice(&[300, 300, 300]);
        wide.alpha_plane_mut().unwrap()[0] = 9;
        let gray = rgb16_to_gray16(&wide);
        assert_eq!(
            (gray.row_samples(0)[0], gray.alpha_plane()),
            (300, Some(&[9][..]))
        );
    }

    #[test]
    fn gray_input_maps_to_itself() {
        // The coefficient sum is exactly one, so r == g == b must map to
        // itself at every level.
        let pixels: Vec<[u8; 3]> = (0..=255u8).map(|v| [v, v, v]).collect();
        let bmp = bitmap_from_pixels(&pixels, 256, 1);
        let gray = rgb_to_gray(&bmp);
        for (v, &px) in (0..=255u8).zip(&gray.row_bytes(0)[..256]) {
            assert_eq!(px, v, "gray input {v} must map to itself");
        }
    }

    /// Each tier on its own maps every neutral pixel `(v, v, v)` to `v`,
    /// the value a gray canvas holds where an RGB canvas holds that pixel.
    #[test]
    fn every_tier_maps_neutral_pixels_to_their_value() {
        let src: Vec<u8> = (0..=255u8).flat_map(|v| [v; 3]).collect();
        let want: Vec<u8> = (0..=255u8).collect();
        let mut out = vec![0u8; 256];
        convert_row_scalar(&src, &mut out);
        assert_eq!(out, want, "scalar");
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3")
                && std::arch::is_x86_feature_detected!("sse4.1")
            {
                out.fill(0);
                // SAFETY: SSSE3 and SSE4.1 presence checked above.
                #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
                unsafe {
                    convert_row_sse41(&src, &mut out);
                }
                assert_eq!(out, want, "SSE4.1");
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                out.fill(0);
                // SAFETY: AVX2 presence checked above.
                #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
                unsafe {
                    convert_row_avx2(&src, &mut out);
                }
                assert_eq!(out, want, "AVX2");
            }
        }
    }

    /// The SIMD tier must agree with the scalar reference on every one of
    /// the 2²⁴ possible RGB inputs — exhaustive, so any rounding drift in
    /// the kernel is unreachable rather than merely unlikely.
    #[test]
    fn simd_matches_scalar_exhaustively() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("sse4.1") {
                eprintln!("skipping: no SSE4.1");
                return;
            }
            let mut src = vec![0u8; 65536 * 3];
            let mut scalar = vec![0u8; 65536];
            let mut simd = vec![0u8; 65536];
            for r in 0..=255u8 {
                for g in 0..=255u16 {
                    for b in 0..=255u16 {
                        let i = (usize::from(g) * 256 + usize::from(b)) * 3;
                        #[expect(clippy::cast_possible_truncation, reason = "g, b iterate 0..=255")]
                        {
                            src[i] = r;
                            src[i + 1] = g as u8;
                            src[i + 2] = b as u8;
                        }
                    }
                }
                convert_row_scalar(&src, &mut scalar);
                // SAFETY: SSE4.1 presence checked above.
                #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
                unsafe {
                    convert_row_sse41(&src, &mut simd);
                }
                assert_eq!(scalar, simd, "SIMD diverges from scalar at r={r}");
            }
        }
    }

    /// The AVX2 tier agrees with the scalar reference on all 2²⁴ inputs.
    #[test]
    fn avx2_matches_scalar_exhaustively() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                eprintln!("skipping: no AVX2");
                return;
            }
            let mut src = vec![0u8; 65536 * 3];
            let mut scalar = vec![0u8; 65536];
            let mut simd = vec![0u8; 65536];
            for r in 0..=255u8 {
                for (i, px) in src.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let [g, b] = u16::try_from(i).expect("< 65536").to_be_bytes();
                    *px = [r, g, b];
                }
                convert_row_scalar(&src, &mut scalar);
                // SAFETY: AVX2 presence checked above.
                #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
                unsafe {
                    convert_row_avx2(&src, &mut simd);
                }
                assert_eq!(scalar, simd, "AVX2 diverges from scalar at r={r}");
            }
        }
    }

    /// Every tier converts every pixel of a row of any length from any
    /// starting offset, and writes nothing past the row: widths across
    /// both block sizes, offsets across a vector.
    #[test]
    fn tiers_convert_every_length_and_offset() {
        let mut seed = 0x2545_f491_u32;
        let bytes: Vec<u8> = (0..(130 + 64) * 3)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed.to_le_bytes()[0]
            })
            .collect();
        for offset in 0..64 {
            for w in 0..130 {
                let src = &bytes[offset..offset + w * 3];
                let mut want = vec![0u8; w];
                convert_row_scalar(src, &mut want);
                let mut got = vec![0x5a_u8; w + 1];
                convert_row(src, &mut got[..w]);
                assert_eq!(&got[..w], &want[..], "width {w} offset {offset}");
                assert_eq!(
                    got[w], 0x5a,
                    "width {w} offset {offset}: wrote past the row"
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("sse4.1") {
                    let mut sse = vec![0x5a_u8; w + 1];
                    // SAFETY: SSE4.1 presence checked above (SSSE3 with it).
                    #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
                    unsafe {
                        convert_row_sse41(src, &mut sse[..w]);
                    }
                    assert_eq!(sse, got, "SSE4.1 width {w} offset {offset}");
                }
            }
        }
    }

    /// Throughput of each tier on a 300 dpi Letter page, in nanoseconds per
    /// pixel; run with `--release --ignored --nocapture`.  `scalar` is the
    /// reference loop as this build compiles it (vectorised by LLVM where
    /// the build enables AVX2 or wider), `scalar_split` the loop reading
    /// the three samples of a pixel one by one.
    #[test]
    #[ignore = "a benchmark, not a test"]
    fn kernel_throughput() {
        type Kernel = fn(&[u8], &mut [u8]);
        fn split(src: &[u8], dst: &mut [u8]) {
            use color::convert::{GRAY_BIAS, GRAY_SHIFT, GRAY_WEIGHTS};
            for (d, &[r, g, b]) in dst.iter_mut().zip(src.as_chunks::<3>().0) {
                let (r, g, b) = (u32::from(r), u32::from(g), u32::from(b));
                let v =
                    (GRAY_WEIGHTS[0] * r + GRAY_WEIGHTS[1] * g + GRAY_WEIGHTS[2] * b + GRAY_BIAS)
                        >> GRAY_SHIFT;
                *d = u8::try_from(v).unwrap_or(u8::MAX);
            }
        }
        #[cfg(target_arch = "x86_64")]
        fn sse41(src: &[u8], dst: &mut [u8]) {
            // SAFETY: the benchmark runs on a CPU with SSE4.1 (checked below).
            #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
            unsafe {
                convert_row_sse41(src, dst);
            }
        }
        #[cfg(target_arch = "x86_64")]
        fn avx2(src: &[u8], dst: &mut [u8]) {
            // SAFETY: the benchmark runs on a CPU with AVX2 (checked below).
            #[expect(unsafe_code, reason = "runtime-detected SIMD under test")]
            unsafe {
                convert_row_avx2(src, dst);
            }
        }
        let (w, h) = (2550, 3300);
        let src: Vec<u8> = (0..w * h * 3)
            .map(|i| u8::try_from(i * 7 % 251).expect("below 251"))
            .collect();
        let mut dst = vec![0u8; w * h];
        #[cfg_attr(
            not(target_arch = "x86_64"),
            expect(unused_mut, reason = "only x86-64 adds kernels at run time")
        )]
        let mut kernels: Vec<(&str, Kernel)> = vec![
            ("scalar", convert_row_scalar),
            ("scalar_split", split),
            ("dispatched", convert_row),
        ];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                kernels.push(("sse41", sse41));
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                kernels.push(("avx2", avx2));
            }
        }
        for (name, kernel) in kernels {
            let mut best = f64::INFINITY;
            for _ in 0..15 {
                let t = std::time::Instant::now();
                for (s, d) in src.chunks_exact(w * 3).zip(dst.chunks_exact_mut(w)) {
                    kernel(s, d);
                }
                best = best.min(t.elapsed().as_secs_f64());
                let _ = std::hint::black_box(&dst);
            }
            #[expect(clippy::cast_precision_loss, reason = "a page's pixel count")]
            let ns = best * 1e9 / (w * h) as f64;
            println!("{name}\t{ns:.3} ns/px\t{:.2} ms/page", best * 1e3);
        }
    }

    /// Row lengths that are not a multiple of the 16-pixel SIMD block
    /// must be finished by the scalar tail without over- or under-run.
    #[test]
    fn ragged_row_lengths_convert_fully() {
        for w in [1u32, 3, 15, 16, 17, 31, 33, 100] {
            let pixels: Vec<[u8; 3]> = (0..w)
                .map(|i| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "test pattern bytes wrap intentionally"
                    )]
                    {
                        [(i * 7) as u8, (i * 13) as u8, (i * 29) as u8]
                    }
                })
                .collect();
            let bmp = bitmap_from_pixels(&pixels, w, 1);
            let gray = rgb_to_gray(&bmp);
            let mut want = vec![0u8; w as usize];
            let flat: Vec<u8> = pixels.iter().flatten().copied().collect();
            convert_row_scalar(&flat, &mut want);
            assert_eq!(
                &gray.row_bytes(0)[..w as usize],
                &want[..],
                "width {w} must convert fully"
            );
        }
    }

    /// The in-place conversion must match [`rgb_to_gray`] byte for byte
    /// for every row padding, including widths that leave the SIMD tail and
    /// one-row and one-column pages.
    #[test]
    fn in_place_matches_copying_conversion() {
        let mut seed = 0x2545_f491_u32;
        for (w, h) in [(1, 1), (1, 9), (7, 1), (17, 5), (33, 4), (100, 3)] {
            for row_pad in [1, 3, 4, 64] {
                for with_alpha in [false, true] {
                    let mut bmp = Bitmap::<Rgb8>::new(w, h, row_pad, with_alpha);
                    for byte in bmp.data_mut() {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        *byte = seed.to_le_bytes()[0];
                    }
                    let want = rgb_to_gray(&bmp);
                    let got = rgb_into_gray(bmp);
                    assert_eq!((got.width, got.height, got.stride), (w, h, w as usize));
                    assert_eq!(got.alpha_plane().is_some(), with_alpha);
                    assert_eq!(got.alpha_plane(), want.alpha_plane());
                    for y in 0..h {
                        assert_eq!(
                            got.row_bytes(y),
                            &want.row_bytes(y)[..w as usize],
                            "{w}x{h} pad {row_pad} row {y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn in_place_accepts_an_empty_page() {
        let got = rgb_into_gray(Bitmap::<Rgb8>::new(0, 4, 1, false));
        assert_eq!((got.width, got.height, got.data_len()), (0, 4, 0));
        let got = rgb_into_gray(Bitmap::<Rgb8>::new(5, 0, 1, false));
        assert_eq!((got.width, got.height, got.data_len()), (5, 0, 0));
    }

    /// [`rgb16_into_gray16`] matches [`rgb16_to_gray16`] sample for sample.
    #[test]
    fn in_place_matches_copying_conversion_at_16_bits() {
        let mut seed = 0x9e37_79b9_u32;
        for (w, h) in [(1, 1), (1, 9), (7, 1), (17, 5), (33, 4)] {
            for row_pad in [1, 3, 4] {
                let mut bmp = Bitmap::<Rgb16>::new(w, h, row_pad, true);
                for sample in bmp.data_mut() {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *sample = u16::from_le_bytes([seed.to_le_bytes()[0], seed.to_le_bytes()[1]]);
                }
                let want = rgb16_to_gray16(&bmp);
                let got = rgb16_into_gray16(bmp);
                assert_eq!((got.width, got.height, got.stride), (w, h, w as usize));
                assert!(got.alpha_plane().is_some());
                assert_eq!(got.alpha_plane(), want.alpha_plane());
                for y in 0..h {
                    assert_eq!(
                        got.row_samples(y),
                        &want.row_samples(y)[..w as usize],
                        "{w}x{h} pad {row_pad} row {y}"
                    );
                }
            }
        }
    }
}
