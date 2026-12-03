//! AA compositing: Porter-Duff source-over with per-pixel coverage.
//!
//! A solid source over RGB pixels with no alpha plane (opaque destination):
//! [`SolidRgb8Over`] holds the source colour and opacity with the per-colour
//! vectors of the tier this CPU takes, built once for any number of spans;
//! [`composite_aa_rgb8_opaque`] composites one span.  Per channel,
//! `c = div255((255 − a_src) · c_dst + a_src · c_src)` with
//! `a_src = div255(a_input · shape)`.
//!
//! # Tiers (x86-64)
//!
//! 1. **AVX-512 BW+VL**, spans ≥ 2 px: 32 pixels (96 destination bytes) per
//!    iteration.  The destination bytes stay interleaved: each 32-byte third
//!    of the block is widened to 32 u16 lanes, its per-lane `a_src` is drawn
//!    from the block's 32-pixel alpha vector with `vpermw` (lane `k` of third
//!    `g` belongs to pixel `(32g + k) / 3`) and its per-lane source colour,
//!    a constant permutation of the RGB triple, is built with the paint —
//!    no deinterleave or re-interleave.  A remainder of 2–31 pixels is one further block under
//!    byte masks (`vmovdqu8` with a lane mask: unselected bytes are neither
//!    read nor written); a single remaining pixel goes through the scalar
//!    loop.
//! 2. **AVX2** (with the `simd-avx2` feature): 32 pixels (96
//!    destination bytes) per iteration, the destination again kept
//!    interleaved.  The block's 32 `a_src` values are packed to bytes and
//!    each 32-byte third takes its per-byte alpha by an in-lane byte
//!    shuffle (`vpshufb`, byte `b` of third `g` from pixel `(32g + b) / 3`)
//!    of a fixed arrangement of the alpha vector's 128-bit halves; the
//!    per-lane source colour of each third is a byte shuffle of the
//!    broadcast RGB triple, built with the paint.  A remainder of 3–31 pixels
//!    is one more block ending at the span's last pixel, overlapping the
//!    previous block; one or two remaining pixels, and a span below 32 px,
//!    go through the scalar loop compiled for AVX2, which LLVM vectorises.
//! 3. **Scalar** per-pixel loop, also the tier for every other architecture,
//!    and for one-pixel spans under AVX-512.  LLVM auto-vectorises it under
//!    `-C target-cpu=native`.
//!
//! # div255
//!
//! `(t + (t >> 8)) >> 8` with `t = v + 0x80` computes `v / 255` rounded to
//! nearest for the operand range here (`v ≤ 255²`), matching
//! `color::convert::div255` in the general path bit for bit, so output does
//! not depend on which tier a span takes.  It stays pure u16 lane
//! arithmetic (max intermediate 65 407).  Both vector tiers compute it as
//! `mulhi_u16(t, 257)`, one addition and one multiply: for `t < 2¹⁶`,
//! `⌊257t / 2¹⁶⌋ = ⌊(t + t/256) / 256⌋ = ⌊(t + ⌊t/256⌋) / 256⌋`.

/// Exact `v / 255` (rounded to nearest) for `v` in `[0, 255²]`.
///
/// Same formula as `color::convert::div255`; the intermediate
/// `t + (t >> 8)`, `t = v + 0x80`, peaks at 65 407 for `v = 65 025`, so u16
/// cannot overflow and no clamp is needed (the result is ≤ 255 on this
/// range).
#[inline]
const fn div255_u16(v: u16) -> u16 {
    let t = v + 0x80;
    (t + (t >> 8)) >> 8
}

/// Composite a solid RGB source over an opaque destination (no alpha plane).
///
/// The destination is assumed fully opaque (`a_dst = 255`).  The compositing
/// formula simplifies to:
/// ```text
/// c_result = div255((255 - a_src) * c_dst + a_src * c_src)
/// ```
///
/// # Arguments
///
/// - `dst`: packed RGB bytes, length must be `shape.len() * 3`.
/// - `src`: constant source colour applied to every pixel.
/// - `a_input`: source opacity (0 = transparent, 255 = opaque).
/// - `shape`: per-pixel AA coverage, one byte per pixel.
///
/// The tier's colour vectors are built in registers for this span; a caller
/// compositing several spans of one paint builds a [`SolidRgb8Over`] once.
///
/// # Panics (debug only)
///
/// Panics if `dst.len() != shape.len() * 3`.
pub fn composite_aa_rgb8_opaque(dst: &mut [u8], src: [u8; 3], a_input: u8, shape: &[u8]) {
    debug_assert_eq!(
        dst.len(),
        shape.len() * 3,
        "composite_aa_rgb8_opaque: dst length mismatch (got {}, expected {})",
        dst.len(),
        shape.len() * 3,
    );
    // SAFETY: the detected tier's features are present.
    unsafe { composite_once(detect_tier(), dst, src, a_input, shape) };
}

/// [`composite_aa_rgb8_opaque`] on `tier`.
///
/// # Safety
///
/// The CPU must have the features of `tier`.
unsafe fn composite_once(tier: Tier, dst: &mut [u8], src: [u8; 3], a_input: u8, shape: &[u8]) {
    match tier {
        // SAFETY: the caller guarantees the tier's features.
        #[cfg(target_arch = "x86_64")]
        Tier::Avx512 if shape.len() >= MASKED_MIN_PX => unsafe {
            composite_avx512_colour(dst, src, a_input, shape);
        },
        // SAFETY: as above.
        #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
        Tier::Avx2 => unsafe { composite_avx2_colour(dst, src, a_input, shape) },
        _ => composite_scalar(dst, src, a_input, shape),
    }
}

/// A solid RGB colour at a constant opacity, composited over opaque RGB
/// pixels with per-pixel coverage.
///
/// The compositing tier is selected, and its per-lane source colour built,
/// when the paint is made; [`composite`](Self::composite) then does no
/// per-span setup beyond loading those lanes.  Every tier gives the scalar
/// tier's bytes.
#[derive(Clone, Debug)]
pub(crate) struct SolidRgb8Over {
    src: [u8; 3],
    a_input: u8,
    tier: Tier,
    /// The source colour of each u16 lane of the three 32-byte thirds of a
    /// block, in `tier`'s lane order; unused by the scalar tier.
    lanes: Lanes,
}

/// The compositing tier of a [`SolidRgb8Over`].  A vector tier is held
/// only where the CPU has its features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
    Avx2,
}

/// Three vectors of 32 u16 lanes, one per 32-byte third of a block.
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
struct Lanes([[u16; 32]; 3]);

impl SolidRgb8Over {
    /// The paint of `src` at opacity `a_input` (0 transparent, 255
    /// opaque), on the fastest tier this CPU supports.
    #[must_use]
    pub(crate) fn new(src: [u8; 3], a_input: u8) -> Self {
        // SAFETY: the detected tier's features are present.
        unsafe { Self::on_tier(src, a_input, detect_tier()) }
    }

    /// The paint on `tier`.
    ///
    /// # Safety
    ///
    /// The CPU must have the features of `tier`.
    unsafe fn on_tier(src: [u8; 3], a_input: u8, tier: Tier) -> Self {
        let mut lanes = Lanes([[0; 32]; 3]);
        match tier {
            Tier::Scalar => {}
            // SAFETY: the caller guarantees the tier's features.
            #[cfg(target_arch = "x86_64")]
            Tier::Avx512 => unsafe { avx512_lanes(src, &mut lanes) },
            // SAFETY: as above.
            #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
            Tier::Avx2 => unsafe { avx2_lanes(src, &mut lanes) },
        }
        Self {
            src,
            a_input,
            tier,
            lanes,
        }
    }

    /// The source colour.
    pub(crate) const fn colour(&self) -> [u8; 3] {
        self.src
    }

    /// The source opacity, 255 opaque.
    pub(crate) const fn opacity(&self) -> u8 {
        self.a_input
    }

    /// Composite the paint over the packed RGB pixels `dst` with the
    /// per-pixel coverage `shape`.
    ///
    /// # Panics (debug only)
    ///
    /// Panics if `dst.len() != shape.len() * 3`.
    pub(crate) fn composite(&self, dst: &mut [u8], shape: &[u8]) {
        debug_assert_eq!(
            dst.len(),
            shape.len() * 3,
            "SolidRgb8Over::composite: dst length mismatch (got {}, expected {})",
            dst.len(),
            shape.len() * 3,
        );
        match self.tier {
            // SAFETY: the tier is held only where the CPU has avx512bw and
            // avx512vl.
            #[cfg(target_arch = "x86_64")]
            Tier::Avx512 if shape.len() >= MASKED_MIN_PX => unsafe {
                composite_avx512_paint(dst, self, shape);
            },
            // SAFETY: the tier is held only where the CPU has avx2.
            #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
            Tier::Avx2 => unsafe { composite_avx2_paint(dst, self, shape) },
            _ => composite_scalar(dst, self.src, self.a_input, shape),
        }
    }
}

// ── Scalar tier ───────────────────────────────────────────────────────────────

/// Per-pixel loop; the reference every other tier must match byte for byte.
fn composite_scalar(dst: &mut [u8], src: [u8; 3], a_input: u8, shape: &[u8]) {
    let a_in = u16::from(a_input);
    let [sr, sg, sb] = src.map(u16::from);
    for (&cov, px) in shape.iter().zip(dst.as_chunks_mut::<3>().0) {
        let a_src = div255_u16(a_in * u16::from(cov));
        let inv = 255 - a_src;
        #[expect(clippy::cast_possible_truncation, reason = "div255_u16 result ≤ 255")]
        {
            px[0] = div255_u16(inv * u16::from(px[0]) + a_src * sr) as u8;
            px[1] = div255_u16(inv * u16::from(px[1]) + a_src * sg) as u8;
            px[2] = div255_u16(inv * u16::from(px[2]) + a_src * sb) as u8;
        }
    }
}

// ── AVX-512 tier ──────────────────────────────────────────────────────────────

/// Pixels per block of the AVX-512 and AVX2 tiers: 96 destination bytes,
/// three 32-byte thirds.
#[cfg(target_arch = "x86_64")]
const BLOCK_PX: usize = 32;

/// Lane tables for the three 32-byte thirds of a 32-pixel block: byte `b`
/// of the block belongs to pixel `b / 3` and carries channel `b % 3`.
#[cfg(target_arch = "x86_64")]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "every entry is < 96"
)]
const fn lane_table(third: usize, divide: bool) -> [i16; 32] {
    let mut table = [0i16; 32];
    let mut k = 0;
    while k < 32 {
        let b = third * 32 + k;
        table[k] = if divide {
            (b / 3) as i16
        } else {
            (b % 3) as i16
        };
        k += 1;
    }
    table
}

#[cfg(target_arch = "x86_64")]
const LANE_PIXEL: [[i16; 32]; 3] = [
    lane_table(0, true),
    lane_table(1, true),
    lane_table(2, true),
];

#[cfg(target_arch = "x86_64")]
const LANE_CHANNEL: [[i16; 32]; 3] = [
    lane_table(0, false),
    lane_table(1, false),
    lane_table(2, false),
];

/// Shortest remainder the AVX-512 tier hands to the masked block; a shorter
/// one (a single pixel) takes the scalar loop, which is cheaper there.
#[cfg(target_arch = "x86_64")]
const MASKED_MIN_PX: usize = 2;

/// The source colour of each u16 lane of the three thirds of an AVX-512
/// block, lane `k` of third `g` carrying channel `(32g + k) % 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[inline]
fn avx512_colour(src: [u8; 3]) -> [std::arch::x86_64::__m512i; 3] {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_permutexvar_epi16, _mm512_set1_epi64};

    // The RGB triple in u16 lanes 0..=2 of every qword; LANE_CHANNEL selects
    // from those three lanes per byte position.
    let rgb = _mm512_set1_epi64(
        i64::from(src[0]) | (i64::from(src[1]) << 16) | (i64::from(src[2]) << 32),
    );
    // SAFETY: each table is 64 bytes.
    LANE_CHANNEL.each_ref().map(|table| unsafe {
        _mm512_permutexvar_epi16(_mm512_loadu_si512(table.as_ptr().cast()), rgb)
    })
}

/// Store [`avx512_colour`] of `src` into `lanes`.
///
/// # Safety
///
/// Caller must ensure `avx512bw` is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn avx512_lanes(src: [u8; 3], lanes: &mut Lanes) {
    use std::arch::x86_64::_mm512_storeu_si512;

    for (v, out) in avx512_colour(src).into_iter().zip(&mut lanes.0) {
        // SAFETY: each third of the lanes is 64 bytes.
        unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), v) };
    }
}

/// The AVX-512 tier of `paint`, its colour loaded from its lanes.
///
/// # Safety
///
/// Caller must ensure `avx512bw` and `avx512vl` are available and that
/// `paint` holds the lanes of [`avx512_lanes`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn composite_avx512_paint(dst: &mut [u8], paint: &SolidRgb8Over, shape: &[u8]) {
    use std::arch::x86_64::_mm512_loadu_si512;

    // SAFETY: each third of the lanes is 64 bytes.
    let colour = paint
        .lanes
        .0
        .each_ref()
        .map(|third| unsafe { _mm512_loadu_si512(third.as_ptr().cast()) });
    // SAFETY: the caller guarantees the features.
    unsafe { composite_avx512(dst, colour, (paint.src, paint.a_input), shape) };
}

/// The AVX-512 tier of `src` at `a_input`, its colour built in registers.
///
/// # Safety
///
/// Caller must ensure `avx512bw` and `avx512vl` are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn composite_avx512_colour(dst: &mut [u8], src: [u8; 3], a_input: u8, shape: &[u8]) {
    // SAFETY: the caller guarantees the features.
    unsafe { composite_avx512(dst, avx512_colour(src), (src, a_input), shape) };
}

/// AVX-512 tier: whole 32-pixel blocks, then the remainder of 2–31 pixels as
/// one more block under byte masks, so no byte past the span is read or
/// written.  A one-pixel remainder takes the scalar loop.
///
/// `src_of` is [`avx512_colour`] of `paint.0`, the source colour, and
/// `paint.1` the opacity.
///
/// # Safety
///
/// Caller must ensure `avx512bw` and `avx512vl` are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
unsafe fn composite_avx512(
    dst: &mut [u8],
    src_of: [std::arch::x86_64::__m512i; 3],
    paint: ([u8; 3], u8),
    shape: &[u8],
) {
    use std::arch::x86_64::{
        __m256i, __m512i, __mmask32, _mm256_loadu_si256, _mm256_mask_storeu_epi8,
        _mm256_maskz_loadu_epi8, _mm256_storeu_si256, _mm512_add_epi16, _mm512_cvtepi16_epi8,
        _mm512_cvtepu8_epi16, _mm512_loadu_si512, _mm512_mulhi_epu16, _mm512_mullo_epi16,
        _mm512_permutexvar_epi16, _mm512_set1_epi16, _mm512_sub_epi16,
    };

    /// Mask of the low `min(bits, 32)` lanes.
    const fn low_bits(bits: usize) -> __mmask32 {
        if bits >= 32 { !0 } else { (1 << bits) - 1 }
    }

    let (src, a_input) = paint;

    // Only pixels that both slices cover are processed.
    let n = shape.len().min(dst.len() / 3);
    let blocks = n / BLOCK_PX;

    let a_in = _mm512_set1_epi16(i16::from(a_input));
    let v255 = _mm512_set1_epi16(255);
    let v128 = _mm512_set1_epi16(0x80);
    let v257 = _mm512_set1_epi16(257);
    // v / 255 rounded to nearest on u16 lanes (see the module notes).
    let div255 = |v: __m512i| _mm512_mulhi_epu16(_mm512_add_epi16(v, v128), v257);
    // SAFETY: the tables are exactly 64 bytes each.
    let pixel_of = LANE_PIXEL
        .each_ref()
        .map(|t| unsafe { _mm512_loadu_si512(t.as_ptr().cast()) });
    // Per-pixel a_src of a block's 32 coverage bytes.
    let alpha = |cov: __m256i| div255(_mm512_mullo_epi16(_mm512_cvtepu8_epi16(cov), a_in));
    // Composited bytes of one 32-byte third `d` of a block.
    let blend = |d: __m256i, a_src: __m512i, third: usize| {
        let a = _mm512_permutexvar_epi16(pixel_of[third], a_src);
        let inv = _mm512_sub_epi16(v255, a);
        let v = _mm512_add_epi16(
            _mm512_mullo_epi16(inv, _mm512_cvtepu8_epi16(d)),
            _mm512_mullo_epi16(a, src_of[third]),
        );
        _mm512_cvtepi16_epi8(div255(v))
    };

    let sp = shape.as_ptr();
    let dp = dst.as_mut_ptr();
    for block in 0..blocks {
        let px = block * BLOCK_PX;
        // SAFETY: px + 32 ≤ n ≤ shape.len().
        let a_src = alpha(unsafe { _mm256_loadu_si256(sp.add(px).cast()) });
        for third in 0..3 {
            let off = px * 3 + third * 32;
            // SAFETY: off + 32 ≤ 3n ≤ dst.len().
            unsafe {
                let d = _mm256_loadu_si256(dp.add(off).cast());
                _mm256_storeu_si256(dp.add(off).cast(), blend(d, a_src, third));
            }
        }
    }

    let done = blocks * BLOCK_PX;
    let rest = n - done;
    if rest < MASKED_MIN_PX {
        composite_scalar(&mut dst[done * 3..], src, a_input, &shape[done..]);
        return;
    }
    // SAFETY: the masked load reads only coverage bytes done .. n.
    let a_src = alpha(unsafe { _mm256_maskz_loadu_epi8(low_bits(rest), sp.add(done).cast()) });
    let bytes = rest * 3;
    for third in 0..3 {
        let first = third * 32;
        if first >= bytes {
            break;
        }
        let k = low_bits(bytes - first);
        let off = done * 3 + first;
        // SAFETY: the masked load and store touch only destination bytes
        // off .. 3n, all inside dst.
        unsafe {
            let d = _mm256_maskz_loadu_epi8(k, dp.add(off).cast());
            _mm256_mask_storeu_epi8(dp.add(off).cast(), k, blend(d, a_src, third));
        }
    }
}

// ── AVX2 tier ─────────────────────────────────────────────────────────────────

/// Byte-shuffle tables for the three 32-byte thirds of a 32-pixel block:
/// byte `b` of third `g` belongs to pixel `q = (32g + b) / 3`, which sits at
/// byte `q % 16` of 128-bit half `q / 16` of the alpha vector.  Third 0
/// draws on half 0 only, third 2 on half 1 only, third 1 on half 0 in its
/// low lane and half 1 in its high lane, so each third shuffles a fixed
/// arrangement of the alpha halves within its lanes.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
const SHUFFLE_PIXEL: [[u8; 32]; 3] = {
    let mut t = [[0u8; 32]; 3];
    let mut g = 0;
    while g < 3 {
        let mut b = 0;
        while b < 32 {
            #[expect(clippy::cast_possible_truncation, reason = "every entry is < 16")]
            {
                t[g][b] = (((32 * g + b) / 3) % 16) as u8;
            }
            b += 1;
        }
        g += 1;
    }
    t
};

/// Byte position, within a 32-byte third, of u16 lane `j` of the low
/// (`high = false`) or high widening of that third: the in-lane byte
/// unpacks take bytes 0–7 and 16–23 to the low widening, 8–15 and 24–31 to
/// the high one.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
const fn widened_byte(j: usize, high: bool) -> usize {
    (j / 8) * 16 + (j % 8) + if high { 8 } else { 0 }
}

/// Byte-shuffle tables placing the source colour in the u16 lanes of the
/// low (`[g][0]`) and high (`[g][1]`) widening of third `g`: lane `j` takes
/// channel `c = (32g + widened_byte(j, high)) % 3`, i.e. bytes `2c` and
/// `2c + 1` of a 128-bit lane that holds the RGB triple as u16 lanes 0–2.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
const SHUFFLE_COLOUR: [[[u8; 32]; 2]; 3] = {
    let mut t = [[[0u8; 32]; 2]; 3];
    let mut g = 0;
    while g < 3 {
        let mut h = 0;
        while h < 2 {
            let mut j = 0;
            while j < 16 {
                let c = (32 * g + widened_byte(j, h == 1)) % 3;
                let lane = (j % 8) * 2 + (j / 8) * 16;
                #[expect(clippy::cast_possible_truncation, reason = "every entry is < 6")]
                {
                    t[g][h][lane] = (2 * c) as u8;
                    t[g][h][lane + 1] = (2 * c + 1) as u8;
                }
                j += 1;
            }
            h += 1;
        }
        g += 1;
    }
    t
};

/// Shortest remainder the AVX2 tier covers with an overlapping block; a
/// shorter one (one or two pixels) takes the scalar loop, which is cheaper
/// there than a second full block.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
const OVERLAP_MIN_PX: usize = 3;

/// AVX2 tier: 32 pixels (96 destination bytes) per block.  A span of
/// fewer than 32 pixels takes the scalar loop.  A remainder of 3–31 pixels
/// is covered by one more block ending at the span's last pixel, computed
/// from the destination before any block is stored and stored last: each
/// output pixel depends only on its own input, so the pixels it shares
/// with the preceding block receive the same values twice.  A remainder of
/// one or two pixels takes the scalar loop.
///
/// Bytes are widened to u16 with in-lane unpacks against zero and narrowed
/// back with an in-lane unsigned pack, which restores their order, so no
/// lane crossing is needed except to arrange the alpha halves per third.
/// `div255` here is `mulhi_u16(v + 0x80, 257)` (see the module notes).
///
/// `src_of` is [`avx2_colour`] of `paint.0`, the source colour, and
/// `paint.1` the opacity.
///
/// # Safety
///
/// Caller must ensure `avx2` is available.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn composite_avx2(
    dst: &mut [u8],
    src_of: [[std::arch::x86_64::__m256i; 2]; 3],
    paint: ([u8; 3], u8),
    shape: &[u8],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_mulhi_epu16, _mm256_mullo_epi16,
        _mm256_packus_epi16, _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_unpackhi_epi8,
        _mm256_unpacklo_epi8,
    };

    let (src, a_input) = paint;
    // Only pixels that both slices cover are processed.
    let n = shape.len().min(dst.len() / 3);
    if n < BLOCK_PX {
        composite_scalar(dst, src, a_input, shape);
        return;
    }

    let zero = _mm256_setzero_si256();
    let a_in = _mm256_set1_epi16(i16::from(a_input));
    let v255 = _mm256_set1_epi16(255);
    let v128 = _mm256_set1_epi16(0x80);
    let v257 = _mm256_set1_epi16(257);
    let div255 = |v: __m256i| _mm256_mulhi_epu16(_mm256_add_epi16(v, v128), v257);
    // SAFETY: each shuffle table is exactly 32 bytes.
    let pixel_of = SHUFFLE_PIXEL
        .each_ref()
        .map(|t| unsafe { _mm256_loadu_si256(t.as_ptr().cast()) });

    let sp = shape.as_ptr();
    let dp = dst.as_mut_ptr();
    // The composited 96 bytes of the block of pixels `px .. px + 32`.
    let block = |px: usize| -> [__m256i; 3] {
        debug_assert!(px + BLOCK_PX <= n, "block past the span: px={px} n={n}");
        // SAFETY: px + 32 ≤ n ≤ shape.len() and 3(px + 32) ≤ 3n ≤ dst.len().
        unsafe {
            let cov = _mm256_loadu_si256(sp.add(px).cast());
            let lo = div255(_mm256_mullo_epi16(_mm256_unpacklo_epi8(cov, zero), a_in));
            let hi = div255(_mm256_mullo_epi16(_mm256_unpackhi_epi8(cov, zero), a_in));
            let a_src = _mm256_packus_epi16(lo, hi);
            let halves = [
                _mm256_permute2x128_si256::<0x00>(a_src, a_src),
                a_src,
                _mm256_permute2x128_si256::<0x11>(a_src, a_src),
            ];
            let mix = |a: __m256i, d: __m256i, s: __m256i| {
                let inv = _mm256_sub_epi16(v255, a);
                div255(_mm256_add_epi16(
                    _mm256_mullo_epi16(inv, d),
                    _mm256_mullo_epi16(a, s),
                ))
            };
            std::array::from_fn(|g| {
                let a = _mm256_shuffle_epi8(halves[g], pixel_of[g]);
                let d = _mm256_loadu_si256(dp.add(px * 3 + g * 32).cast());
                let lo = mix(
                    _mm256_unpacklo_epi8(a, zero),
                    _mm256_unpacklo_epi8(d, zero),
                    src_of[g][0],
                );
                let hi = mix(
                    _mm256_unpackhi_epi8(a, zero),
                    _mm256_unpackhi_epi8(d, zero),
                    src_of[g][1],
                );
                _mm256_packus_epi16(lo, hi)
            })
        }
    };
    let store = |px: usize, out: [__m256i; 3]| {
        debug_assert!(px + BLOCK_PX <= n, "block past the span: px={px} n={n}");
        for (g, v) in out.into_iter().enumerate() {
            // SAFETY: 3(px + 32) ≤ 3n ≤ dst.len().
            unsafe { _mm256_storeu_si256(dp.add(px * 3 + g * 32).cast(), v) };
        }
    };

    let blocks = n / BLOCK_PX;
    let done = blocks * BLOCK_PX;
    let rest = n - done;
    let last = n - BLOCK_PX;
    let tail = (rest >= OVERLAP_MIN_PX).then(|| block(last));
    for b in 0..blocks {
        let px = b * BLOCK_PX;
        store(px, block(px));
    }
    if let Some(out) = tail {
        store(last, out);
    } else if rest > 0 {
        composite_scalar(&mut dst[done * 3..], src, a_input, &shape[done..]);
    }
}

/// The source colour of the u16 lanes of the three thirds of an AVX2
/// block: `[g][0]` the low widening of third `g`, `[g][1]` its high
/// widening (see [`SHUFFLE_COLOUR`]).
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
fn avx2_colour(src: [u8; 3]) -> [[std::arch::x86_64::__m256i; 2]; 3] {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_set1_epi64x, _mm256_shuffle_epi8};

    // The RGB triple in u16 lanes 0–2 of every qword; SHUFFLE_COLOUR spreads
    // it to the per-lane source colour of each third's low and high widening.
    let rgb = _mm256_set1_epi64x(
        i64::from(src[0]) | (i64::from(src[1]) << 16) | (i64::from(src[2]) << 32),
    );
    // SAFETY: each table is 32 bytes.
    SHUFFLE_COLOUR.each_ref().map(|tables| {
        tables
            .each_ref()
            .map(|t| unsafe { _mm256_shuffle_epi8(rgb, _mm256_loadu_si256(t.as_ptr().cast())) })
    })
}

/// Store [`avx2_colour`] of `src` into `lanes`, `[g][..16]` the low
/// widening of third `g` and `[g][16..]` its high one.
///
/// # Safety
///
/// Caller must ensure `avx2` is available.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_lanes(src: [u8; 3], lanes: &mut Lanes) {
    use std::arch::x86_64::_mm256_storeu_si256;

    for (third, out) in avx2_colour(src).into_iter().zip(&mut lanes.0) {
        for (v, half) in third.into_iter().zip(out.as_chunks_mut::<16>().0) {
            // SAFETY: each half of a third of the lanes is 32 bytes.
            unsafe { _mm256_storeu_si256(half.as_mut_ptr().cast(), v) };
        }
    }
}

/// The AVX2 tier of `paint`, its colour loaded from its lanes.
///
/// # Safety
///
/// Caller must ensure `avx2` is available and that `paint` holds the lanes
/// of [`avx2_lanes`].
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn composite_avx2_paint(dst: &mut [u8], paint: &SolidRgb8Over, shape: &[u8]) {
    use std::arch::x86_64::_mm256_loadu_si256;

    // SAFETY: each half of a third of the lanes is 32 bytes.
    let colour = paint.lanes.0.each_ref().map(|third| unsafe {
        [
            _mm256_loadu_si256(third.as_ptr().cast()),
            _mm256_loadu_si256(third[16..].as_ptr().cast()),
        ]
    });
    // SAFETY: the caller guarantees the feature.
    unsafe { composite_avx2(dst, colour, (paint.src, paint.a_input), shape) };
}

/// The AVX2 tier of `src` at `a_input`, its colour built in registers.
///
/// # Safety
///
/// Caller must ensure `avx2` is available.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn composite_avx2_colour(dst: &mut [u8], src: [u8; 3], a_input: u8, shape: &[u8]) {
    // SAFETY: the caller guarantees the feature.
    unsafe { composite_avx2(dst, avx2_colour(src), (src, a_input), shape) };
}

// ── Tier selection ────────────────────────────────────────────────────────────

/// The fastest tier whose features this CPU has.
#[cfg(target_arch = "x86_64")]
fn detect_tier() -> Tier {
    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
        return Tier::Avx512;
    }
    #[cfg(feature = "simd-avx2")]
    if is_x86_feature_detected!("avx2") {
        return Tier::Avx2;
    }
    Tier::Scalar
}

/// The scalar tier, the only one on this architecture.
#[cfg(not(target_arch = "x86_64"))]
const fn detect_tier() -> Tier {
    Tier::Scalar
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudorandom(n: usize, seed: u32) -> Vec<u8> {
        let mut rng = seed;
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (rng >> 24) as u8
            })
            .collect()
    }

    /// Pixel-by-pixel reference written independently of the tiers.
    fn reference(dst: &mut [u8], src: [u8; 3], a_input: u8, shape: &[u8]) {
        let a_in = u16::from(a_input);
        let [sr, sg, sb] = [u16::from(src[0]), u16::from(src[1]), u16::from(src[2])];
        for (shape_v, px) in shape.iter().zip(dst.as_chunks_mut::<3>().0) {
            let a_src = div255_u16(a_in * u16::from(*shape_v));
            let inv = 255 - a_src;
            #[expect(clippy::cast_possible_truncation, reason = "div255_u16 result ≤ 255")]
            {
                px[0] = div255_u16(inv * u16::from(px[0]) + a_src * sr) as u8;
                px[1] = div255_u16(inv * u16::from(px[1]) + a_src * sg) as u8;
                px[2] = div255_u16(inv * u16::from(px[2]) + a_src * sb) as u8;
            }
        }
    }

    #[test]
    fn opaque_full_coverage_writes_src() {
        let src = [200u8, 100, 50];
        let shape = [255u8; 4];
        let mut dst = vec![10u8; 12]; // 4 pixels

        composite_aa_rgb8_opaque(&mut dst, src, 255, &shape);

        for i in 0..4 {
            assert_eq!(&dst[i * 3..i * 3 + 3], &[200, 100, 50], "pixel {i}");
        }
    }

    #[test]
    fn opaque_zero_coverage_leaves_dst() {
        let src = [200u8, 100, 50];
        let shape = [0u8; 4];
        let original: Vec<u8> = (0..12).map(|i: u8| i * 10).collect();
        let mut dst = original.clone();

        composite_aa_rgb8_opaque(&mut dst, src, 255, &shape);

        assert_eq!(dst, original);
    }

    #[test]
    fn opaque_half_coverage_blends() {
        let src = [255u8, 255, 255];
        let shape = [128u8];
        let mut dst = vec![0u8; 3]; // black dst

        composite_aa_rgb8_opaque(&mut dst, src, 255, &shape);

        // div255_u16(128 * 255) ≈ 128; blend: div255_u16((255-128)*0 + 128*255) ≈ 128.
        let v = dst[0];
        assert!((125..=131).contains(&v), "expected ~128, got {v}");
    }

    /// Dispatcher-driven parity at every remainder of the 32-pixel block, plus
    /// long spans, across a spread of source colours and opacities.
    #[test]
    fn dispatch_matches_reference_at_every_length() {
        let cases = [
            ([100u8, 150, 200], 200u8),
            ([0, 0, 0], 255),
            ([255, 255, 255], 1),
            ([7, 250, 128], 128),
        ];
        for (src, a_input) in cases {
            for n in (0..=130).chain([255, 256, 257, 1000, 2500]) {
                #[expect(clippy::cast_possible_truncation, reason = "n ≤ 2500")]
                let seed = 0x1234_5678 ^ (n as u32);
                let shape = pseudorandom(n, seed);
                let initial = pseudorandom(n * 3, seed.rotate_left(7));

                let mut want = initial.clone();
                reference(&mut want, src, a_input, &shape);

                let mut got = initial;
                composite_aa_rgb8_opaque(&mut got, src, a_input, &shape);

                assert_eq!(got, want, "src={src:?} a_input={a_input} n={n}");
            }
        }
    }

    /// Composite through a paint built on `tier`, and through the one-span
    /// entry on `tier`, for every span length of
    /// `lengths`, 16 trials each from `seed`, against the scalar tier, over
    /// pseudorandom coverage, destination, source colour and opacity.  Both
    /// slices sit between guard bytes: destination guards must come back
    /// unchanged, and full-coverage guards around the coverage slice make
    /// any coverage byte read past the span change the output.
    ///
    /// # Safety
    ///
    /// The CPU must have the features of `tier`.
    unsafe fn assert_tier_matches_scalar(
        lengths: impl IntoIterator<Item = usize>,
        seed: u32,
        tier: Tier,
    ) {
        const GUARD: usize = 64;
        for n in lengths {
            for trial in 0..16u32 {
                let seed = seed ^ (u32::try_from(n).unwrap() << 8) ^ trial;
                let mut shape = vec![0xFFu8; GUARD + n + GUARD];
                shape[GUARD..GUARD + n].copy_from_slice(&pseudorandom(n, seed));
                let shape = &shape[GUARD..GUARD + n];
                let initial = pseudorandom(n * 3, seed.rotate_left(11));
                let params = pseudorandom(4, seed.rotate_left(23));
                let src = [params[0], params[1], params[2]];
                let a_input = params[3];

                let mut want = initial.clone();
                composite_scalar(&mut want, src, a_input, shape);

                let mut buf = vec![0xA5u8; GUARD + n * 3 + GUARD];
                buf[GUARD..GUARD + n * 3].copy_from_slice(&initial);
                let mut once = buf.clone();
                // SAFETY: the caller guarantees the tier's features.
                let paint = unsafe { SolidRgb8Over::on_tier(src, a_input, tier) };
                paint.composite(&mut buf[GUARD..GUARD + n * 3], shape);
                // SAFETY: as above.
                unsafe {
                    composite_once(tier, &mut once[GUARD..GUARD + n * 3], src, a_input, shape);
                }
                assert_eq!(once, buf, "{tier:?} n={n} trial={trial}: one-span entry");

                assert_eq!(
                    &buf[GUARD..GUARD + n * 3],
                    want.as_slice(),
                    "{tier:?} n={n} trial={trial} src={src:?} a_input={a_input}"
                );
                assert!(
                    buf[..GUARD]
                        .iter()
                        .chain(&buf[GUARD + n * 3..])
                        .all(|&b| b == 0xA5),
                    "{tier:?} n={n} trial={trial}: bytes outside the span were written"
                );
            }
        }
    }

    /// One paint composites many spans as a paint built per span does.
    #[test]
    fn a_paint_serves_every_span() {
        let paint = SolidRgb8Over::new([9, 180, 77], 140);
        for n in [1usize, 2, 5, 31, 32, 33, 70] {
            #[expect(clippy::cast_possible_truncation, reason = "n ≤ 70")]
            let seed = 0x51ed_270b ^ (n as u32);
            let shape = pseudorandom(n, seed);
            let initial = pseudorandom(n * 3, seed.rotate_left(5));
            let mut want = initial.clone();
            reference(&mut want, [9, 180, 77], 140, &shape);
            let mut got = initial;
            paint.composite(&mut got, &shape);
            assert_eq!(got, want, "n={n}");
        }
    }

    /// The scalar tier through a paint, at every span length the vector
    /// tiers split differently.
    #[test]
    fn scalar_tier_matches_scalar_at_every_length() {
        // SAFETY: the scalar tier needs no feature.
        unsafe { assert_tier_matches_scalar(0..=70, 0x2c1b_3c6d, Tier::Scalar) };
    }

    /// The AVX-512 tier for every span length 0..=64: whole blocks, masked
    /// remainders of every size and the one-pixel scalar remainder.
    /// Skipped where the CPU lacks AVX-512 BW+VL.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_tier_matches_scalar_at_every_length() {
        if !crate::simd::simd_tier::tier_present(
            "avx512_tier_matches_scalar_at_every_length",
            &[
                ("avx512bw", is_x86_feature_detected!("avx512bw")),
                ("avx512vl", is_x86_feature_detected!("avx512vl")),
            ],
        ) {
            return;
        }
        // SAFETY: avx512bw + avx512vl confirmed present above.
        unsafe { assert_tier_matches_scalar(0..=64, 0x9e37_79b9, Tier::Avx512) };
    }

    /// The AVX2 tier for every span length 0..=100 and a few long ones: the
    /// scalar fallback below one block, whole 32-pixel blocks, every
    /// overlapping remainder and the one- and two-pixel scalar remainders.
    /// Skipped where the CPU lacks AVX2.
    #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
    #[test]
    fn avx2_tier_matches_scalar_at_every_length() {
        if !crate::simd::simd_tier::tier_present(
            "avx2_tier_matches_scalar_at_every_length",
            &[("avx2", is_x86_feature_detected!("avx2"))],
        ) {
            return;
        }
        // SAFETY: avx2 confirmed present above.
        unsafe {
            assert_tier_matches_scalar(
                (0..=100).chain([1000, 1001, 1023, 1025, 1026, 1027]),
                0x7f4a_7c15,
                Tier::Avx2,
            );
        }
    }

    /// Every (coverage, destination) byte pair, in every channel, through
    /// the vector tiers against the scalar tier, over a spread of opacities
    /// and source colours.  A tier the CPU lacks is skipped.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_tiers_match_scalar_on_every_coverage_destination_pair() {
        let mut tiers = Vec::new();
        #[cfg(feature = "simd-avx2")]
        if crate::simd::simd_tier::tier_present(
            "vector_tiers_match_scalar_on_every_coverage_destination_pair",
            &[("avx2", is_x86_feature_detected!("avx2"))],
        ) {
            tiers.push(Tier::Avx2);
        }
        if crate::simd::simd_tier::tier_present(
            "vector_tiers_match_scalar_on_every_coverage_destination_pair",
            &[
                ("avx512bw", is_x86_feature_detected!("avx512bw")),
                ("avx512vl", is_x86_feature_detected!("avx512vl")),
            ],
        ) {
            tiers.push(Tier::Avx512);
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the high byte of i < 65536"
        )]
        let shape: Vec<u8> = (0..65_536u32).map(|i| (i >> 8) as u8).collect();
        #[expect(clippy::cast_possible_truncation, reason = "the low byte is wanted")]
        let initial: Vec<u8> = (0..65_536u32)
            .flat_map(|i| {
                let d = i as u8;
                [d, d.wrapping_mul(7), !d]
            })
            .collect();
        for a_input in (0..=255u8).step_by(5).chain([1, 254]) {
            for s in (0..=255u8).step_by(15) {
                let src = [s, 255 - s, s.wrapping_mul(3)];
                let mut want = initial.clone();
                composite_scalar(&mut want, src, a_input, &shape);
                for &tier in &tiers {
                    let mut got = initial.clone();
                    // SAFETY: the tier's features were confirmed above.
                    let paint = unsafe { SolidRgb8Over::on_tier(src, a_input, tier) };
                    paint.composite(&mut got, &shape);
                    assert!(got == want, "{tier:?} a_input={a_input} src={src:?}");
                }
            }
        }
    }

    /// Timing of the scalar, AVX2 and AVX-512 tiers and of the one-span
    /// entry on spans of 4 to 1 920 pixels.  Each tier composites through a
    /// paint built once and hidden behind `black_box`, as a caller
    /// compositing many spans of one paint does; the one-span entry builds
    /// its paint on every call.  Always passes; run with
    /// `--ignored --nocapture` in a release build to see the times.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "manual perf smoke test; run with `--ignored --nocapture` for timing"]
    fn composite_tier_timing() {
        const TOTAL_PX: usize = 200_000_000;
        let mut tiers: Vec<(&str, Option<Tier>)> = vec![("scalar", Some(Tier::Scalar))];
        #[cfg(feature = "simd-avx2")]
        if is_x86_feature_detected!("avx2") {
            tiers.push(("avx2", Some(Tier::Avx2)));
        }
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
            tiers.push(("avx512", Some(Tier::Avx512)));
        }
        tiers.push(("one-span entry", None));
        let (src, a_input) = ([7, 250, 128], 200);
        for n in [
            4usize, 13, 24, 32, 33, 34, 35, 36, 40, 44, 48, 56, 64, 65, 72, 80, 96, 97, 104, 128,
            129, 160, 200, 256, 512, 1920,
        ] {
            let shape = pseudorandom(n, 1);
            let mut dst = pseudorandom(n * 3, 2);
            let iters = TOTAL_PX / n;
            for &(name, tier) in &tiers {
                // SAFETY: every tier in the list had its features confirmed.
                let paint = tier.map(|tier| unsafe { SolidRgb8Over::on_tier(src, a_input, tier) });
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    match std::hint::black_box(&paint) {
                        Some(paint) => paint.composite(
                            std::hint::black_box(&mut dst),
                            std::hint::black_box(&shape),
                        ),
                        None => composite_aa_rgb8_opaque(
                            std::hint::black_box(&mut dst),
                            std::hint::black_box(src),
                            std::hint::black_box(a_input),
                            std::hint::black_box(&shape),
                        ),
                    }
                }
                #[expect(clippy::cast_precision_loss, reason = "timing display only")]
                let ns_px = t0.elapsed().as_secs_f64() * 1e9 / (iters * n) as f64;
                println!("n={n} {name}: {ns_px:.3} ns/px");
            }
        }
    }

    #[test]
    fn opaque_empty_is_noop() {
        let mut dst: Vec<u8> = vec![];
        composite_aa_rgb8_opaque(&mut dst, [1, 2, 3], 255, &[]);
    }
}
