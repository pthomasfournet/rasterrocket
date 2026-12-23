//! SIMD-accelerated solid-colour fill paths.
//!
//! `blend_solid_rgb8` — fill RGB pixels with a constant colour.
//! `blend_solid_gray8` — fill grayscale pixels with a constant value.
//!
//! # Acceleration tiers (x86-64, most to least preferred for large spans)
//!
//! 1. **`movdir64b`** (> 256 px, while the canvas bytes in flight exceed
//!    twice the last-level cache): non-temporal 64-byte stores that bypass
//!    the caches.  With that many canvas bytes being painted at once a fill
//!    would evict lines another thread reads back; with fewer, the canvases
//!    stay cached and ordinary stores are faster.  Renderers count their
//!    canvases with [`CanvasInFlight`]; the cache size is read from sysfs, and
//!    where it is unknown the tier is not used.
//! 2. **AVX2** (≥ 32 px): 256-bit stores.
//! 3. **Scalar**: `copy_from_slice` / `fill` per pixel.
//!
//! The `movdir64b` path requires a 64-byte-aligned destination address.  A scalar
//! preamble advances the write pointer to the next alignment boundary; a scalar
//! tail handles any remaining bytes.  Because `movdir64b` is not yet exposed in
//! `std::arch::x86_64`, runtime detection uses a `std::sync::OnceLock` that
//! queries CPUID leaf 7 subleaf 0 ECX bit 28 exactly once per process.
//!
//! # Acceleration tiers (aarch64)
//!
//! 1. **NEON `vst3q_u8`** (≥ 16 px): 48-byte interleaved RGB stores via three-channel
//!    scatter, 16 pixels per iteration.
//! 2. **NEON `vst1q_u8`** (≥ 16 px, gray): 16-byte stores, 16 pixels per iteration.
//! 3. **Scalar**: `copy_from_slice` / `fill` per pixel.
//!
//! NEON is mandatory on all ARMv8-A targets; no runtime detection is needed.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Fill `count` RGB pixels in `dst` with `color` using a scalar loop.
#[inline]
pub(super) fn blend_solid_rgb8_scalar(dst: &mut [u8], color: [u8; 3], count: usize) {
    debug_assert!(
        dst.len() >= count * 3,
        "dst too short: {} < {}",
        dst.len(),
        count * 3
    );
    for chunk in dst[..count * 3].as_chunks_mut::<3>().0 {
        chunk.copy_from_slice(&color);
    }
}

/// Fill `count` grayscale pixels in `dst` with `color`.
#[inline]
pub(super) fn blend_solid_gray8_scalar(dst: &mut [u8], color: u8, count: usize) {
    debug_assert!(
        dst.len() >= count,
        "dst too short: {} < {}",
        dst.len(),
        count
    );
    dst[..count].fill(color);
}

// ── AVX2 paths ────────────────────────────────────────────────────────────────

// AVX2 functions use unsafe SIMD intrinsics — required, not lazy.
#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
/// Fill `count` RGB pixels in `dst` with `color` using 96-byte AVX2 chunks.
///
/// # Safety
///
/// Must only be called when AVX2 is available (`is_x86_feature_detected!("avx2")`).
/// `dst.len() >= count * 3` must hold.
#[target_feature(enable = "avx2")]
unsafe fn blend_solid_rgb8_avx2(dst: &mut [u8], color: [u8; 3], count: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256};
    debug_assert!(
        dst.len() >= count * 3,
        "dst too short for AVX2 RGB fill: {} < {}",
        dst.len(),
        count * 3
    );

    let [r, g, b] = color;
    // Build a 96-byte tile (32 pixels × 3 bytes = LCM(3,32)) so that three
    // 32-byte stores cover exactly 32 pixels with no partial pixel at any
    // store boundary.
    let mut tile = [0u8; 96];
    for (i, t) in tile.iter_mut().enumerate() {
        *t = match i % 3 {
            0 => r,
            1 => g,
            _ => b,
        };
    }

    let dst_ptr = dst.as_mut_ptr();
    let tile_ptr = tile.as_ptr();

    // Load the three 32-byte vectors once.
    // SAFETY: tile is 96 bytes on the stack; all three pointers are in-bounds.
    // dst_ptr..dst_ptr + count*3 ≤ dst.len() by the debug_assert above.
    let (v0, v1, v2): (__m256i, __m256i, __m256i) = unsafe {
        (
            _mm256_loadu_si256(tile_ptr.cast()),
            _mm256_loadu_si256(tile_ptr.add(32).cast()),
            _mm256_loadu_si256(tile_ptr.add(64).cast()),
        )
    };

    // Number of complete 96-byte (32-pixel) chunks.
    let chunks = count / 32;
    for i in 0..chunks {
        // SAFETY: i * 96 + 96 ≤ chunks * 96 ≤ count * 3 ≤ dst.len().
        unsafe {
            let p = dst_ptr.add(i * 96);
            _mm256_storeu_si256(p.cast(), v0);
            _mm256_storeu_si256(p.add(32).cast(), v1);
            _mm256_storeu_si256(p.add(64).cast(), v2);
        }
    }

    // Scalar tail for the remaining pixels.
    let done = chunks * 32;
    blend_solid_rgb8_scalar(&mut dst[done * 3..], color, count - done);
}

#[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
/// Fill `count` grayscale pixels in `dst` with `color` using 32-byte AVX2 stores.
///
/// # Safety
///
/// Must only be called when AVX2 is available (`is_x86_feature_detected!("avx2")`).
/// `dst.len() >= count` must hold.
#[target_feature(enable = "avx2")]
unsafe fn blend_solid_gray8_avx2(dst: &mut [u8], color: u8, count: usize) {
    use std::arch::x86_64::{_mm256_set1_epi8, _mm256_storeu_si256};
    debug_assert!(
        dst.len() >= count,
        "dst too short for AVX2 gray fill: {} < {}",
        dst.len(),
        count
    );

    #[expect(
        clippy::cast_possible_wrap,
        reason = "reinterpreting byte as i8 for SIMD; bit pattern preserved"
    )]
    let vec = _mm256_set1_epi8(color as i8);
    let dst_ptr = dst.as_mut_ptr();

    let chunks = count / 32;
    for i in 0..chunks {
        // SAFETY: i * 32 + 32 ≤ chunks * 32 ≤ count ≤ dst.len().
        unsafe { _mm256_storeu_si256(dst_ptr.add(i * 32).cast(), vec) };
    }

    // Scalar tail.
    let done = chunks * 32;
    dst[done..count].fill(color);
}

// ── movdir64b non-temporal fill ───────────────────────────────────────────────
//
// `movdir64b` is not yet exposed in `std::arch::x86_64`; we use inline asm.
// Detection uses CPUID leaf 7, subleaf 0, ECX bit 28, cached in a OnceLock.

#[cfg(target_arch = "x86_64")]
/// Span length in pixels above which a solid fill may take `movdir64b`.
const MOVDIR64B_THRESHOLD_PX: usize = 256;

/// The multiple of the last-level cache size that the canvas bytes in
/// flight exceed before a long solid fill takes the non-temporal stores.
#[cfg(any(test, target_arch = "x86_64"))]
const STREAMING_LLC_MULTIPLE: usize = 2;

/// Bytes of the canvases counted by live [`CanvasInFlight`] values, across
/// threads.
static CANVAS_BYTES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// A canvas's bytes counted as in flight while the value lives.
///
/// A renderer holds one for its canvas while it paints.  Solid fills over
/// [`MOVDIR64B_THRESHOLD_PX`] pixels use non-temporal stores only while the
/// bytes counted exceed [`STREAMING_LLC_MULTIPLE`] times the last-level
/// cache: below that, the canvases being painted stay in the cache between
/// a fill and the passes that read it back, and ordinary stores are faster.
#[derive(Debug)]
#[must_use = "the bytes are counted only while the value lives"]
pub struct CanvasInFlight(usize);

impl CanvasInFlight {
    /// Count `bytes` as in flight until the value drops.
    pub fn new(bytes: usize) -> Self {
        let _previous = CANVAS_BYTES_IN_FLIGHT.fetch_add(bytes, Ordering::Relaxed);
        Self(bytes)
    }
}

impl Drop for CanvasInFlight {
    fn drop(&mut self) {
        let _previous = CANVAS_BYTES_IN_FLIGHT.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Whether `in_flight` canvas bytes exceed [`STREAMING_LLC_MULTIPLE`] times
/// a last-level cache of `llc` bytes; `false` when the size is unknown.
#[cfg(any(test, target_arch = "x86_64"))]
const fn streams_past(in_flight: usize, llc: Option<usize>) -> bool {
    match llc {
        Some(llc) => in_flight > llc.saturating_mul(STREAMING_LLC_MULTIPLE),
        None => false,
    }
}

/// Total last-level cache of the machine in bytes: the sum of its distinct
/// level-3 caches as sysfs lists them, read once per process.  `None` where
/// sysfs lists none.
#[cfg(target_arch = "x86_64")]
fn llc_bytes() -> Option<usize> {
    use std::sync::OnceLock;
    static CACHE: OnceLock<Option<usize>> = OnceLock::new();
    *CACHE.get_or_init(read_llc_bytes)
}

/// [`llc_bytes`] read from `/sys/devices/system/cpu`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn read_llc_bytes() -> Option<usize> {
    let read = |path: &std::path::Path| std::fs::read_to_string(path).ok();
    let mut seen = std::collections::BTreeSet::new();
    let mut total = 0usize;
    for cpu in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let Ok(indices) = std::fs::read_dir(cpu.path().join("cache")) else {
            continue;
        };
        for index in indices.flatten().map(|e| e.path()) {
            if read(&index.join("level")).as_deref().map(str::trim) != Some("3") {
                continue;
            }
            let (Some(shared), Some(size)) = (
                read(&index.join("shared_cpu_list")),
                read(&index.join("size"))
                    .as_deref()
                    .and_then(parse_cache_size),
            ) else {
                continue;
            };
            if seen.insert(shared.trim().to_owned()) {
                total = total.saturating_add(size);
            }
        }
    }
    (total > 0).then_some(total)
}

/// [`llc_bytes`] where no sysfs exists: unknown.
#[cfg(all(target_arch = "x86_64", not(target_os = "linux")))]
const fn read_llc_bytes() -> Option<usize> {
    None
}

/// The bytes of a sysfs cache size: a decimal count with an optional `K`,
/// `M` or `G` suffix (binary multiples).
#[cfg(any(test, all(target_arch = "x86_64", target_os = "linux")))]
fn parse_cache_size(text: &str) -> Option<usize> {
    let text = text.trim();
    let (digits, shift) = match text.as_bytes().last()? {
        b'K' => (&text[..text.len() - 1], 10),
        b'M' => (&text[..text.len() - 1], 20),
        b'G' => (&text[..text.len() - 1], 30),
        _ => (text, 0),
    };
    digits.parse::<usize>().ok()?.checked_mul(1 << shift)
}

/// Whether a solid fill of `count` pixels takes the non-temporal stores:
/// a span over [`MOVDIR64B_THRESHOLD_PX`] on a CPU with `movdir64b`, while
/// the canvas bytes in flight exceed the cache bound of [`streams_past`].
#[cfg(target_arch = "x86_64")]
fn streams(count: usize) -> bool {
    count > MOVDIR64B_THRESHOLD_PX
        && has_movdir64b()
        && streams_past(CANVAS_BYTES_IN_FLIGHT.load(Ordering::Relaxed), llc_bytes())
}

#[cfg(target_arch = "x86_64")]
/// Query CPUID leaf 7, subleaf 0, ECX bit 28 to detect `movdir64b`.
///
/// Uses `std::arch::x86_64::__cpuid_count` (stable since 1.27) which handles
/// the rbx save/restore internally on all supported platforms.
/// Result is cached in a `OnceLock` so CPUID is executed at most once per process.
fn has_movdir64b() -> bool {
    use std::sync::OnceLock;
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        // A leaf above the processor's highest basic leaf returns the data
        // of that highest leaf, not zeros, so leaf 7 is read only where
        // leaf 0 reports it.
        if std::arch::x86_64::__cpuid(0).eax < 7 {
            return false;
        }
        let result = std::arch::x86_64::__cpuid_count(7, 0);
        // ECX bit 28 = MOVDIR64B (Intel SDM vol. 2A, CPUID.07H.00H:ECX[28])
        (result.ecx >> 28) & 1 != 0
    })
}

/// Compute how many leading bytes are needed to bring `ptr` to `align`-byte
/// alignment, capped at `limit`.
///
/// `ptr::align_offset` returns `usize::MAX` for null pointers or when
/// alignment is provably impossible; in both cases we return `limit` so the
/// caller falls back to its scalar path for the entire span.
#[cfg(target_arch = "x86_64")]
#[inline]
fn preamble_len(ptr: *const u8, limit: usize, align: usize) -> usize {
    let off = ptr.align_offset(align);
    if off == usize::MAX {
        limit
    } else {
        off.min(limit)
    }
}

#[cfg(target_arch = "x86_64")]
/// Fill `count` RGB pixels in `dst` using `movdir64b` non-temporal 64-byte stores.
///
/// The stores are weakly ordered; an `sfence` after the last one orders
/// them before every later store, so a thread that acquires the buffer
/// through a later release reads the filled bytes.
///
/// The tile is 192 bytes (`LCM(3, 64) = 192`): three consecutive `movdir64b`
/// stores advance the destination by 192 bytes (64 pixels) while reading from
/// three disjoint 64-byte sections of the tile.  This ensures every store
/// writes exactly one full RGB pixel at every byte boundary within the tile.
///
/// A scalar preamble aligns the destination pointer to 64 bytes; a scalar tail
/// handles any remaining bytes after the last aligned block.
///
/// # Safety
///
/// - `movdir64b` must be available (CPUID.07H.00H:ECX[28] = 1).
/// - `dst.len() >= count * 3` must hold.
unsafe fn blend_solid_rgb8_movdir64b(dst: &mut [u8], color: [u8; 3], count: usize) {
    // 192 = LCM(3, 64): three 64-byte stores cover exactly 64 RGB pixels
    // with no partial pixel at any 64-byte boundary.
    #[repr(align(64))]
    struct Tile([u8; 192]);

    // count * 3 cannot overflow: caller asserts dst.len() >= count * 3,
    // and dst.len() is bounded by isize::MAX.
    let byte_count = count * 3;
    debug_assert!(
        dst.len() >= byte_count,
        "dst too short for movdir64b RGB fill: {} < {}",
        dst.len(),
        byte_count,
    );
    // ── Preamble ──────────────────────────────────────────────────────────────
    // Fill bytes [0, preamble) so that dst + preamble is 64-byte aligned.
    // Each byte is indexed by its absolute position mod 3 so the RGB pattern
    // remains continuous across the preamble / block boundary.
    let preamble = preamble_len(dst.as_ptr(), byte_count, 64);
    for (i, byte) in dst[..preamble].iter_mut().enumerate() {
        *byte = color[i % 3];
    }
    // Taken after the preamble's writes through `dst`, which would
    // otherwise invalidate it.
    let dst_ptr = dst.as_mut_ptr();

    // ── Aligned blocks ────────────────────────────────────────────────────────
    // Build a 192-byte tile phase-shifted by `preamble % 3` so that
    // tile[k] == color[(preamble + k) % 3], i.e. the correct channel for
    // absolute destination byte (preamble + k).
    let phase = preamble % 3;
    let mut tile = Tile([0u8; 192]);
    for (k, t) in tile.0.iter_mut().enumerate() {
        *t = color[(phase + k) % 3];
    }

    let blocks_start = preamble;
    debug_assert!(
        blocks_start <= byte_count,
        "preamble_len exceeded byte_count"
    );
    let remaining = byte_count - blocks_start;
    let blocks = remaining / 192;

    for blk in 0..blocks {
        // SAFETY:
        // - blocks_start + blk*192 + 192 ≤ blocks_start + remaining ≤ byte_count ≤ dst.len().
        // - dst_ptr + blocks_start is 64-byte aligned: preamble_len guarantees this
        //   (or preamble == byte_count making blocks == 0, so the loop never runs).
        // - blocks_start + blk*192 is also 64-byte aligned (192 is a multiple of 64).
        // - tile.0 is 64-byte aligned by #[repr(align(64))]; sub-tiles at +64 and
        //   +128 are therefore also 64-byte aligned.
        // - MOVDIR64B destination operand is a register holding the aligned address;
        //   source operand is a memory reference [reg].
        unsafe {
            let dst_base = dst_ptr.add(blocks_start + blk * 192);
            let src0 = tile.0.as_ptr();
            let src1 = src0.add(64);
            let src2 = src0.add(128);
            std::arch::asm!(
                "movdir64b {d0}, [{s0}]",
                "movdir64b {d1}, [{s1}]",
                "movdir64b {d2}, [{s2}]",
                d0 = in(reg) dst_base,
                d1 = in(reg) dst_base.add(64),
                d2 = in(reg) dst_base.add(128),
                s0 = in(reg) src0,
                s1 = in(reg) src1,
                s2 = in(reg) src2,
                options(nostack, preserves_flags),
            );
        }
    }
    if blocks > 0 {
        // SAFETY: SSE is part of the x86-64 baseline.
        unsafe { std::arch::x86_64::_mm_sfence() };
    }

    // ── Tail ──────────────────────────────────────────────────────────────────
    // Bytes after the last complete 192-byte block.  `off - blocks_start` is
    // the offset from the first block byte, so adding `phase` gives the correct
    // channel index consistent with the tile.
    let tail_start = blocks_start + blocks * 192;
    for off in tail_start..byte_count {
        dst[off] = color[(phase + (off - blocks_start)) % 3];
    }
}

#[cfg(target_arch = "x86_64")]
/// Fill `count` grayscale pixels in `dst` using `movdir64b` non-temporal stores.
///
/// Each `movdir64b` writes 64 bytes = 64 pixels.  A scalar preamble aligns the
/// destination to 64 bytes; a scalar tail handles the remainder.  The stores
/// are fenced as in [`blend_solid_rgb8_movdir64b`].
///
/// # Safety
///
/// - `movdir64b` must be available (CPUID.07H.00H:ECX[28] = 1).
/// - `dst.len() >= count` must hold.
unsafe fn blend_solid_gray8_movdir64b(dst: &mut [u8], color: u8, count: usize) {
    #[repr(align(64))]
    struct Tile([u8; 64]);

    debug_assert!(
        dst.len() >= count,
        "dst too short for movdir64b gray fill: {} < {}",
        dst.len(),
        count,
    );

    let tile = Tile([color; 64]);

    // ── Preamble ──────────────────────────────────────────────────────────────
    let preamble = preamble_len(dst.as_ptr(), count, 64);
    dst[..preamble].fill(color);
    // Taken after the preamble's writes through `dst`, which would
    // otherwise invalidate it.
    let dst_ptr = dst.as_mut_ptr();

    // ── Aligned blocks ────────────────────────────────────────────────────────
    debug_assert!(preamble <= count, "preamble_len exceeded count");
    let blocks = (count - preamble) / 64;
    for blk in 0..blocks {
        // SAFETY:
        // - preamble + blk*64 + 64 ≤ preamble + (count - preamble) = count ≤ dst.len().
        // - dst_ptr + preamble is 64-byte aligned (preamble_len guarantees this,
        //   or preamble == count making blocks == 0).
        // - tile.0 is 64-byte aligned by #[repr(align(64))].
        // - MOVDIR64B destination operand is a register holding the aligned address.
        unsafe {
            let dst_blk = dst_ptr.add(preamble + blk * 64);
            let src = tile.0.as_ptr();
            std::arch::asm!(
                "movdir64b {dst}, [{src}]",
                dst = in(reg) dst_blk,
                src = in(reg) src,
                options(nostack, preserves_flags),
            );
        }
    }
    if blocks > 0 {
        // SAFETY: SSE is part of the x86-64 baseline.
        unsafe { std::arch::x86_64::_mm_sfence() };
    }

    // ── Tail ──────────────────────────────────────────────────────────────────
    let tail_start = preamble + blocks * 64;
    dst[tail_start..count].fill(color);
}

// ── aarch64 NEON solid fill ───────────────────────────────────────────────────

/// Fill `count` RGB pixels in `dst` using NEON `vst3q_u8`, 16 pixels per iter.
///
/// `vst3q_u8` interleaves three `uint8x16_t` channels into 48 bytes of packed
/// RGB output in a single store.  Each channel vector is a constant broadcast
/// of the corresponding colour component.
///
/// # Safety
///
/// NEON is mandatory on all ARMv8-A targets.  `dst.len() >= count * 3` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blend_solid_rgb8_neon(dst: &mut [u8], color: [u8; 3], count: usize) {
    use std::arch::aarch64::{uint8x16x3_t, vdupq_n_u8, vst3q_u8};

    debug_assert!(
        dst.len() >= count * 3,
        "dst too short for NEON RGB fill: {} < {}",
        dst.len(),
        count * 3
    );

    let [r, g, b] = color;
    // Broadcast each colour component to a full 16-byte vector.
    let vr = vdupq_n_u8(r);
    let vg = vdupq_n_u8(g);
    let vb = vdupq_n_u8(b);
    let chunk = uint8x16x3_t(vr, vg, vb);

    let mut px = 0usize;
    while px + 16 <= count {
        // SAFETY: px*3 + 48 ≤ count*3 ≤ dst.len(); vst3q_u8 requires 1-byte alignment.
        unsafe { vst3q_u8(dst.as_mut_ptr().add(px * 3), chunk) };
        px += 16;
    }
    // Scalar tail for remaining pixels (< 16).
    blend_solid_rgb8_scalar(&mut dst[px * 3..], color, count - px);
}

/// Fill `count` grayscale pixels in `dst` using NEON `vst1q_u8`, 16 pixels per iter.
///
/// # Safety
///
/// NEON is mandatory on all ARMv8-A targets.  `dst.len() >= count` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blend_solid_gray8_neon(dst: &mut [u8], color: u8, count: usize) {
    use std::arch::aarch64::{vdupq_n_u8, vst1q_u8};

    debug_assert!(
        dst.len() >= count,
        "dst too short for NEON gray fill: {} < {}",
        dst.len(),
        count
    );

    let vec = vdupq_n_u8(color);

    let mut px = 0usize;
    while px + 16 <= count {
        // SAFETY: px + 16 ≤ count ≤ dst.len(); vst1q_u8 requires 1-byte alignment.
        unsafe { vst1q_u8(dst.as_mut_ptr().add(px), vec) };
        px += 16;
    }
    // Scalar tail for remaining pixels (< 16).
    blend_solid_gray8_scalar(&mut dst[px..], color, count - px);
}

// ── Per-arch dispatch helpers ─────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[inline]
fn dispatch_blend_rgb8(dst: &mut [u8], color: [u8; 3], count: usize) {
    if streams(count) {
        // SAFETY: movdir64b confirmed; dst.len() >= count*3 asserted by caller.
        unsafe { blend_solid_rgb8_movdir64b(dst, color, count) };
        return;
    }
    #[cfg(feature = "simd-avx2")]
    if count >= 32 && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 confirmed; dst.len() >= count*3 asserted by caller.
        unsafe { blend_solid_rgb8_avx2(dst, color, count) };
        return;
    }
    blend_solid_rgb8_scalar(dst, color, count);
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dispatch_blend_rgb8(dst: &mut [u8], color: [u8; 3], count: usize) {
    if count >= 16 {
        // SAFETY: NEON mandatory on aarch64; dst.len() >= count*3 asserted by caller.
        unsafe { blend_solid_rgb8_neon(dst, color, count) };
    } else {
        blend_solid_rgb8_scalar(dst, color, count);
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn dispatch_blend_rgb8(dst: &mut [u8], color: [u8; 3], count: usize) {
    blend_solid_rgb8_scalar(dst, color, count);
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn dispatch_blend_gray8(dst: &mut [u8], color: u8, count: usize) {
    if streams(count) {
        // SAFETY: movdir64b confirmed; dst.len() >= count asserted by caller.
        unsafe { blend_solid_gray8_movdir64b(dst, color, count) };
        return;
    }
    #[cfg(feature = "simd-avx2")]
    if count >= 32 && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 confirmed; dst.len() >= count asserted by caller.
        unsafe { blend_solid_gray8_avx2(dst, color, count) };
        return;
    }
    blend_solid_gray8_scalar(dst, color, count);
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dispatch_blend_gray8(dst: &mut [u8], color: u8, count: usize) {
    if count >= 16 {
        // SAFETY: NEON mandatory on aarch64; dst.len() >= count asserted by caller.
        unsafe { blend_solid_gray8_neon(dst, color, count) };
    } else {
        blend_solid_gray8_scalar(dst, color, count);
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn dispatch_blend_gray8(dst: &mut [u8], color: u8, count: usize) {
    blend_solid_gray8_scalar(dst, color, count);
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Fill `count` RGB pixels in `dst` (starting at byte 0) with `color`.
///
/// # Panics
///
/// Panics if `dst.len() < count * 3`.
///
/// # Dispatch order
///
/// - **x86-64**: `movdir64b` (> 256 px while [`CanvasInFlight`] counts more
///   than twice the last-level cache, non-temporal) → AVX2 (≥ 32 px) → scalar
/// - **aarch64**: NEON `vst3q_u8` (≥ 16 px) → scalar
/// - **other**: scalar
pub fn blend_solid_rgb8(dst: &mut [u8], color: [u8; 3], count: usize) {
    assert!(
        dst.len() >= count * 3,
        "blend_solid_rgb8: dst too short ({} < {})",
        dst.len(),
        count * 3,
    );
    dispatch_blend_rgb8(dst, color, count);
}

/// Fill `count` grayscale pixels in `dst` (starting at byte 0) with `color`.
///
/// # Panics
///
/// Panics if `dst.len() < count`.
///
/// # Dispatch order
///
/// - **x86-64**: `movdir64b` (> 256 px while [`CanvasInFlight`] counts more
///   than twice the last-level cache, non-temporal) → AVX2 (≥ 32 px) → scalar
/// - **aarch64**: NEON `vst1q_u8` (≥ 16 px) → scalar
/// - **other**: scalar
pub fn blend_solid_gray8(dst: &mut [u8], color: u8, count: usize) {
    assert!(
        dst.len() >= count,
        "blend_solid_gray8: dst too short ({} < {})",
        dst.len(),
        count,
    );
    dispatch_blend_gray8(dst, color, count);
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── scalar ────────────────────────────────────────────────────────────────

    #[test]
    fn scalar_rgb8_small() {
        let color = [10u8, 20, 30];
        let mut dst = vec![0u8; 9];
        blend_solid_rgb8_scalar(&mut dst, color, 3);
        assert_eq!(dst, [10, 20, 30, 10, 20, 30, 10, 20, 30]);
    }

    #[test]
    fn scalar_rgb8_zero_count() {
        let color = [1u8, 2, 3];
        let mut dst = vec![0u8; 3];
        blend_solid_rgb8_scalar(&mut dst, color, 0);
        assert_eq!(dst, [0, 0, 0]);
    }

    #[test]
    fn scalar_gray8() {
        let mut dst = vec![0u8; 5];
        blend_solid_gray8_scalar(&mut dst, 42, 5);
        assert!(dst.iter().all(|&b| b == 42));
    }

    // ── dispatch (tests both paths if AVX2 present) ───────────────────────────

    #[test]
    fn dispatch_rgb8_matches_scalar() {
        let color = [100u8, 150, 200];
        // Use count > 32 so AVX2 path is triggered.
        let count = 64usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        blend_solid_rgb8(&mut got, color, count);
        assert_eq!(got, expected, "dispatch_rgb8 mismatch");
    }

    #[test]
    fn dispatch_gray8_matches_scalar() {
        let count = 128usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 77, count);

        let mut got = vec![0u8; count];
        blend_solid_gray8(&mut got, 77, count);
        assert_eq!(got, expected, "dispatch_gray8 mismatch");
    }

    #[test]
    fn dispatch_rgb8_tail_handled() {
        // count = 35: 32-pixel AVX2 chunk + 3-pixel scalar tail.
        let color = [7u8, 8, 9];
        let count = 35usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        blend_solid_rgb8(&mut got, color, count);
        assert_eq!(got, expected, "tail mismatch");
    }

    #[test]
    fn dispatch_rgb8_exact_32_pixels() {
        let color = [255u8, 0, 128];
        let count = 32usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        blend_solid_rgb8(&mut got, color, count);
        assert_eq!(got, expected, "exact 32-pixel mismatch");
    }

    /// Verify AVX2 path directly (skipped when AVX2 is unavailable).
    #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
    #[test]
    fn avx2_rgb8_matches_scalar_direct() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let color = [11u8, 22, 33];
        let count = 96usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        // SAFETY: is_x86_feature_detected! confirmed AVX2 is available.
        unsafe { blend_solid_rgb8_avx2(&mut got, color, count) };
        assert_eq!(got, expected, "AVX2 RGB path mismatch");
    }

    #[cfg(all(target_arch = "x86_64", feature = "simd-avx2"))]
    #[test]
    fn avx2_gray8_matches_scalar_direct() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let count = 128usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 200, count);

        let mut got = vec![0u8; count];
        // SAFETY: is_x86_feature_detected! confirmed AVX2 is available.
        unsafe { blend_solid_gray8_avx2(&mut got, 200, count) };
        assert_eq!(got, expected, "AVX2 gray path mismatch");
    }

    // ── non-temporal gate ─────────────────────────────────────────────────────

    /// The stores stream only past twice the cache, and never when its size
    /// is unknown.
    #[test]
    fn streaming_needs_twice_the_cache_in_flight() {
        let llc = 128 << 20;
        assert!(!streams_past(0, Some(llc)));
        assert!(!streams_past(llc, Some(llc)));
        assert!(!streams_past(2 * llc, Some(llc)));
        assert!(streams_past(2 * llc + 1, Some(llc)));
        assert!(!streams_past(usize::MAX, None));
        assert!(!streams_past(usize::MAX, Some(usize::MAX)));
    }

    /// A [`CanvasInFlight`] counts its bytes while it lives.
    #[test]
    fn canvas_in_flight_counts_while_alive() {
        let bytes = 1 << 40;
        let before = CANVAS_BYTES_IN_FLIGHT.load(Ordering::Relaxed);
        let canvas = CanvasInFlight::new(bytes);
        assert!(CANVAS_BYTES_IN_FLIGHT.load(Ordering::Relaxed) >= bytes);
        drop(canvas);
        assert!(CANVAS_BYTES_IN_FLIGHT.load(Ordering::Relaxed) < bytes + before.max(1));
    }

    /// Sysfs cache sizes carry binary suffixes.
    #[test]
    fn cache_sizes_parse() {
        assert_eq!(parse_cache_size("98304K\n"), Some(98304 << 10));
        assert_eq!(parse_cache_size("32M"), Some(32 << 20));
        assert_eq!(parse_cache_size("1G"), Some(1 << 30));
        assert_eq!(parse_cache_size("512"), Some(512));
        assert_eq!(parse_cache_size("K"), None);
        assert_eq!(parse_cache_size(""), None);
        assert_eq!(parse_cache_size("x"), None);
    }

    /// One canvas the size of a 300 dpi RGB letter page keeps ordinary
    /// stores on this machine's cache; the gate opens only once enough are
    /// counted.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn one_page_canvas_keeps_ordinary_stores() {
        let Some(llc) = llc_bytes() else {
            eprintln!("skipped: one_page_canvas_keeps_ordinary_stores: no cache size in sysfs");
            return;
        };
        let page = 2550 * 3300 * 3;
        assert!(!streams_past(page, Some(llc)) || llc < page / 2);
        assert!(streams_past(page * (2 * llc / page + 1), Some(llc)));
    }

    // ── movdir64b tests ───────────────────────────────────────────────────────

    /// Whether the CPU has `movdir64b`, through
    /// [`tier_present`](crate::simd::simd_tier::tier_present) for `test`.
    #[cfg(target_arch = "x86_64")]
    fn movdir64b_present(test: &str) -> bool {
        crate::simd::simd_tier::tier_present(test, &[("movdir64b", has_movdir64b())])
    }

    /// `dispatch_rgb8_large` exercises count > `MOVDIR64B_THRESHOLD_PX` so the
    /// movdir64b path (or AVX2 on machines without movdir64b) is selected.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dispatch_rgb8_large_matches_scalar() {
        let color = [77u8, 133, 211];
        // 384 pixels: well above the 256-px threshold; exercises multiple 192-byte blocks.
        let count = 384usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        blend_solid_rgb8(&mut got, color, count);
        assert_eq!(got, expected, "large RGB dispatch mismatch");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dispatch_gray8_large_matches_scalar() {
        let count = 512usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 99, count);

        let mut got = vec![0u8; count];
        blend_solid_gray8(&mut got, 99, count);
        assert_eq!(got, expected, "large gray dispatch mismatch");
    }

    /// Pixel counts that cross every tier's threshold and block size.
    const PHASE_COUNTS: [usize; 11] = [1, 15, 16, 31, 32, 33, 255, 256, 257, 300, 640];

    /// Run `fill` at every 64-byte alignment phase of the destination and
    /// every count in [`PHASE_COUNTS`], requiring the scalar fill's bytes
    /// in the span and the guard bytes on either side untouched.
    fn check_every_phase(
        bpp: usize,
        fill: impl Fn(&mut [u8], usize),
        scalar: impl Fn(&mut [u8], usize),
    ) {
        const GUARD: u8 = 0xA5;
        for count in PHASE_COUNTS {
            let len = count * bpp;
            let mut expected = vec![GUARD; len];
            scalar(&mut expected, count);
            for off in 0..64 {
                let mut buf = vec![GUARD; off + len + 64];
                fill(&mut buf[off..off + len], count);
                assert_eq!(
                    &buf[off..off + len],
                    &expected[..],
                    "count {count}, offset {off}"
                );
                assert!(
                    buf[..off]
                        .iter()
                        .chain(&buf[off + len..])
                        .all(|&b| b == GUARD),
                    "count {count}, offset {off}: a guard byte changed"
                );
            }
        }
    }

    #[test]
    fn dispatch_fills_match_scalar_at_every_phase() {
        let color = [11u8, 22, 33];
        check_every_phase(
            3,
            |dst, n| blend_solid_rgb8(dst, color, n),
            |dst, n| blend_solid_rgb8_scalar(dst, color, n),
        );
        check_every_phase(
            1,
            |dst, n| blend_solid_gray8(dst, 77, n),
            |dst, n| blend_solid_gray8_scalar(dst, 77, n),
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn movdir64b_fills_match_scalar_at_every_phase() {
        if !movdir64b_present("movdir64b_fills_match_scalar_at_every_phase") {
            return;
        }
        let color = [3u8, 7, 11];
        check_every_phase(
            3,
            // SAFETY: has_movdir64b() confirmed CPUID.07H.00H:ECX[28] = 1.
            |dst, n| unsafe { blend_solid_rgb8_movdir64b(dst, color, n) },
            |dst, n| blend_solid_rgb8_scalar(dst, color, n),
        );
        check_every_phase(
            1,
            // SAFETY: as above.
            |dst, n| unsafe { blend_solid_gray8_movdir64b(dst, 200, n) },
            |dst, n| blend_solid_gray8_scalar(dst, 200, n),
        );
    }

    /// Exercise the movdir64b RGB path directly on capable machines.
    /// Uses a misaligned allocation (`vec::as_mut_ptr` is only 8-byte aligned by
    /// default) to exercise the preamble path as well.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn movdir64b_rgb8_matches_scalar() {
        if !movdir64b_present("movdir64b_rgb8_matches_scalar") {
            return;
        }
        let color = [11u8, 22, 33];
        // 512 pixels — exercises multiple 192-byte blocks plus preamble and tail.
        let count = 512usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        // SAFETY: has_movdir64b() confirmed CPUID.07H.00H:ECX[28] = 1.
        unsafe { blend_solid_rgb8_movdir64b(&mut got, color, count) };
        assert_eq!(got, expected, "movdir64b RGB mismatch");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn movdir64b_gray8_matches_scalar() {
        if !movdir64b_present("movdir64b_gray8_matches_scalar") {
            return;
        }
        let count = 512usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 200, count);

        let mut got = vec![0u8; count];
        // SAFETY: has_movdir64b() confirmed CPUID.07H.00H:ECX[28] = 1.
        unsafe { blend_solid_gray8_movdir64b(&mut got, 200, count) };
        assert_eq!(got, expected, "movdir64b gray mismatch");
    }

    /// Odd count exercises the tail path that handles non-block-multiple pixel counts.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn movdir64b_rgb8_odd_count() {
        if !movdir64b_present("movdir64b_rgb8_odd_count") {
            return;
        }
        let color = [3u8, 7, 11];
        let count = 257usize; // 257 px: one block of 64px + preamble & tail
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);

        let mut got = vec![0u8; count * 3];
        // SAFETY: has_movdir64b() confirmed CPUID.07H.00H:ECX[28] = 1.
        unsafe { blend_solid_rgb8_movdir64b(&mut got, color, count) };
        assert_eq!(got, expected, "movdir64b RGB odd-count mismatch");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn movdir64b_gray8_odd_count() {
        if !movdir64b_present("movdir64b_gray8_odd_count") {
            return;
        }
        let count = 259usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 17, count);

        let mut got = vec![0u8; count];
        // SAFETY: has_movdir64b() confirmed CPUID.07H.00H:ECX[28] = 1.
        unsafe { blend_solid_gray8_movdir64b(&mut got, 17, count) };
        assert_eq!(got, expected, "movdir64b gray odd-count mismatch");
    }

    // ── NEON tests (aarch64 only) ─────────────────────────────────────────────

    /// NEON RGB: 16 pixels exactly (one full chunk, no tail).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_rgb8_exact_16_pixels() {
        let color = [11u8, 22, 33];
        let count = 16usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);
        let mut got = vec![0u8; count * 3];
        // SAFETY: NEON mandatory on aarch64; got.len() == count * 3.
        unsafe { blend_solid_rgb8_neon(&mut got, color, count) };
        assert_eq!(got, expected, "NEON RGB 16-pixel mismatch");
    }

    /// NEON RGB: 35 pixels (2 full chunks + 3-pixel scalar tail).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_rgb8_with_tail() {
        let color = [100u8, 150, 200];
        let count = 35usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);
        let mut got = vec![0u8; count * 3];
        // SAFETY: NEON mandatory on aarch64; got.len() == count * 3.
        unsafe { blend_solid_rgb8_neon(&mut got, color, count) };
        assert_eq!(got, expected, "NEON RGB tail mismatch");
    }

    /// NEON RGB: count < 16 falls straight to scalar (no NEON store).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_rgb8_small_count() {
        let color = [7u8, 8, 9];
        let count = 5usize;
        let mut expected = vec![0u8; count * 3];
        blend_solid_rgb8_scalar(&mut expected, color, count);
        let mut got = vec![0u8; count * 3];
        // SAFETY: NEON mandatory on aarch64.
        unsafe { blend_solid_rgb8_neon(&mut got, color, count) };
        assert_eq!(got, expected, "NEON RGB small count mismatch");
    }

    /// NEON gray: 32 pixels (2 full chunks, no tail).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_gray8_exact_32_pixels() {
        let count = 32usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 42, count);
        let mut got = vec![0u8; count];
        // SAFETY: NEON mandatory on aarch64; got.len() == count.
        unsafe { blend_solid_gray8_neon(&mut got, 42, count) };
        assert_eq!(got, expected, "NEON gray 32-pixel mismatch");
    }

    /// NEON gray: 19 pixels (1 full chunk + 3-pixel scalar tail).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_gray8_with_tail() {
        let count = 19usize;
        let mut expected = vec![0u8; count];
        blend_solid_gray8_scalar(&mut expected, 77, count);
        let mut got = vec![0u8; count];
        // SAFETY: NEON mandatory on aarch64.
        unsafe { blend_solid_gray8_neon(&mut got, 77, count) };
        assert_eq!(got, expected, "NEON gray tail mismatch");
    }

    // ── public API boundary checks ────────────────────────────────────────────

    #[test]
    fn public_rgb8_zero_count() {
        let mut dst = vec![0xFFu8; 6];
        blend_solid_rgb8(&mut dst, [1, 2, 3], 0);
        assert!(dst.iter().all(|&b| b == 0xFF), "zero-count must not write");
    }

    #[test]
    fn public_gray8_zero_count() {
        let mut dst = vec![0xFFu8; 4];
        blend_solid_gray8(&mut dst, 42, 0);
        assert!(dst.iter().all(|&b| b == 0xFF), "zero-count must not write");
    }

    #[test]
    #[should_panic(expected = "blend_solid_rgb8: dst too short")]
    fn rgb8_panics_on_short_dst() {
        let mut dst = vec![0u8; 5];
        blend_solid_rgb8(&mut dst, [1, 2, 3], 10);
    }

    #[test]
    #[should_panic(expected = "blend_solid_gray8: dst too short")]
    fn gray8_panics_on_short_dst() {
        let mut dst = vec![0u8; 5];
        blend_solid_gray8(&mut dst, 42, 10);
    }
}
