//! Gray to RGB expansion: each gray byte `g` becomes the pixel `(g, g, g)`.
//!
//! # Acceleration
//!
//! - **SSSE3** (x86-64, runtime-detected): sixteen gray bytes become 48
//!   RGB bytes through three byte shuffles.
//! - **NEON** (aarch64): sixteen gray bytes are stored three-way
//!   interleaved (`vst3q_u8`).
//! - **Scalar**: one pixel at a time; also the tail of the vector tiers.

#![warn(clippy::undocumented_unsafe_blocks)]

/// Write each byte `g` of `gray` as the three bytes `g, g, g` of `rgb`.
///
/// # Panics
///
/// Panics if `rgb.len() != 3 * gray.len()`.
pub fn expand_gray8_to_rgb8(gray: &[u8], rgb: &mut [u8]) {
    assert_eq!(
        rgb.len(),
        3 * gray.len(),
        "expand_gray8_to_rgb8: three RGB bytes per gray byte"
    );
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("ssse3") {
        // SAFETY: SSSE3 was detected on this host.
        let done = unsafe { expand_ssse3(gray, rgb) };
        expand_scalar(&gray[done..], &mut rgb[3 * done..]);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let done = expand_neon(gray, rgb);
        expand_scalar(&gray[done..], &mut rgb[3 * done..]);
        return;
    }
    #[cfg_attr(
        target_arch = "aarch64",
        expect(unreachable_code, reason = "NEON returns")
    )]
    expand_scalar(gray, rgb);
}

/// Scalar tier: one pixel at a time.
fn expand_scalar(gray: &[u8], rgb: &mut [u8]) {
    for (px, &g) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(gray) {
        *px = [g; 3];
    }
}

/// Expand the whole blocks of sixteen gray bytes; the number of gray bytes
/// expanded.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
fn expand_ssse3(gray: &[u8], rgb: &mut [u8]) -> usize {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128};

    /// Byte `i` of the `k`-th 16-byte third of a block's RGB bytes is gray
    /// byte `(16k + i) / 3`.
    const fn third(k: usize) -> [u8; 16] {
        let mut t = [0; 16];
        let mut i = 0;
        while i < 16 {
            #[expect(clippy::cast_possible_truncation, reason = "every index is < 16")]
            {
                t[i] = ((16 * k + i) / 3) as u8;
            }
            i += 1;
        }
        t
    }
    const THIRDS: [[u8; 16]; 3] = [third(0), third(1), third(2)];

    // SAFETY: each table is 16 bytes; unaligned loads.
    let masks: [__m128i; 3] = THIRDS.map(|t| unsafe { _mm_loadu_si128(t.as_ptr().cast()) });
    let (src, _) = gray.as_chunks::<16>();
    let (dst, _) = rgb.as_chunks_mut::<48>();
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        // SAFETY: `s` is 16 readable bytes and `d` 48 writable ones; the
        // three stores write bytes 0..16, 16..32 and 32..48 of `d`.
        unsafe {
            let v = _mm_loadu_si128(s.as_ptr().cast());
            let out: *mut __m128i = d.as_mut_ptr().cast();
            _mm_storeu_si128(out, _mm_shuffle_epi8(v, masks[0]));
            _mm_storeu_si128(out.add(1), _mm_shuffle_epi8(v, masks[1]));
            _mm_storeu_si128(out.add(2), _mm_shuffle_epi8(v, masks[2]));
        }
    }
    16 * src.len()
}

/// Expand the whole blocks of sixteen gray bytes; the number of gray bytes
/// expanded.
#[cfg(target_arch = "aarch64")]
fn expand_neon(gray: &[u8], rgb: &mut [u8]) -> usize {
    use std::arch::aarch64::{uint8x16x3_t, vld1q_u8, vst3q_u8};
    let (src, _) = gray.as_chunks::<16>();
    let (dst, _) = rgb.as_chunks_mut::<48>();
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        // SAFETY: NEON is part of the aarch64 baseline; `s` is 16 readable
        // bytes and `d` the 48 writable bytes the interleaved store writes.
        unsafe {
            let v = vld1q_u8(s.as_ptr());
            vst3q_u8(d.as_mut_ptr(), uint8x16x3_t(v, v, v));
        }
    }
    16 * src.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every length across two blocks, every byte value: each gray byte
    /// becomes three equal bytes, on the dispatched tier and the scalar
    /// one.
    #[test]
    fn every_length_expands_to_equal_channels() {
        for n in 0..=40 {
            let gray: Vec<u8> = (0..n).map(|i| u8::try_from(i * 7 % 256).unwrap()).collect();
            let want: Vec<u8> = gray.iter().flat_map(|&g| [g; 3]).collect();
            let mut rgb = vec![1u8; 3 * n];
            expand_gray8_to_rgb8(&gray, &mut rgb);
            assert_eq!(rgb, want, "length {n}");
            let mut scalar = vec![1u8; 3 * n];
            expand_scalar(&gray, &mut scalar);
            assert_eq!(scalar, want, "scalar, length {n}");
        }
        let gray: Vec<u8> = (0..=255).collect();
        let mut rgb = vec![0u8; 3 * 256];
        expand_gray8_to_rgb8(&gray, &mut rgb);
        assert!(
            rgb.as_chunks::<3>()
                .0
                .iter()
                .zip(&gray)
                .all(|(px, &g)| *px == [g; 3])
        );
    }
}
