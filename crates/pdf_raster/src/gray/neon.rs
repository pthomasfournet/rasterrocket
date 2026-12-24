//! NEON tier of the RGB → gray row conversion: 16 pixels (48 source
//! bytes) per iteration, in 16-bit lanes.
//!
//! `vld3q_u8` deinterleaves the three channels of a block.  Each weight is
//! split into its high and low bytes, `w = 256·h + l`, so the weighted sum
//! is `256·A + B` with `A = Σ h·c` and `B = Σ l·c` over the channels `c`.
//! The bias is `16384 = 256·64`, and a floor division by `32768 = 256·128`
//! is one by 256 followed by one by 128, hence
//!
//! ```text
//! (256·A + B + 16384) >> 15 = (A + (B >> 8) + 64) >> 7
//! ```
//!
//! exactly.  `A ≤ 127·255` and `B ≤ 256·255` (asserted on the weights
//! below), so `A`, `B` and `A + (B >> 8) + 64` fit unsigned 16-bit lanes:
//! `umull`/`umlal` form `A` and `B` from bytes, `usra` adds `B >> 8`, and
//! the rounding narrowing shift by 7 adds the 64.

use std::arch::aarch64::{
    uint8x16_t, uint16x8_t, vcombine_u8, vdup_n_u8, vdupq_n_u8, vget_low_u8, vld3q_u8,
    vmlal_high_u8, vmlal_u8, vmull_high_u8, vmull_u8, vrshrn_n_u16, vsraq_n_u16, vst1q_u8,
};

use color::convert::{GRAY_BIAS, GRAY_SHIFT, GRAY_WEIGHTS};

/// Pixels per block.
const BLOCK: usize = 16;

/// The high bytes of the weights.
const HIGH: [u8; 3] = [byte(0, 8), byte(1, 8), byte(2, 8)];
/// The low bytes of the weights.
const LOW: [u8; 3] = [byte(0, 0), byte(1, 0), byte(2, 0)];

const _: () = {
    assert!(GRAY_SHIFT == 15 && GRAY_BIAS == 64 << 8);
    let high = HIGH[0] as u32 + HIGH[1] as u32 + HIGH[2] as u32;
    let low = LOW[0] as u32 + LOW[1] as u32 + LOW[2] as u32;
    assert!(low * 255 <= 0xffff, "B fills a 16-bit lane");
    assert!(
        high * 255 + 255 + 64 <= 0xffff,
        "A + (B >> 8) + 64 fills a 16-bit lane"
    );
};

/// Bits `shift..shift + 8` of weight `i`, which has no bit above them at
/// `shift` 8.
const fn byte(i: usize, shift: u32) -> u8 {
    assert!(GRAY_WEIGHTS[i] <= 0xffff, "a weight is two bytes");
    (GRAY_WEIGHTS[i] >> shift).to_le_bytes()[0]
}

/// `Σ weights[i] · c[i]` over the low halves (`high` unset) or the high
/// halves (`high` set) of the three channel vectors `c`.
#[inline]
#[target_feature(enable = "neon")]
fn weighted(c: &[uint8x16_t; 3], weights: [u8; 3], high: bool) -> uint16x8_t {
    if high {
        let w = weights.map(|w| vdupq_n_u8(w));
        let sum = vmull_high_u8(c[0], w[0]);
        let sum = vmlal_high_u8(sum, c[1], w[1]);
        vmlal_high_u8(sum, c[2], w[2])
    } else {
        let w = weights.map(|w| vdup_n_u8(w));
        let sum = vmull_u8(vget_low_u8(c[0]), w[0]);
        let sum = vmlal_u8(sum, vget_low_u8(c[1]), w[1]);
        vmlal_u8(sum, vget_low_u8(c[2]), w[2])
    }
}

/// The gray of the sixteen pixels whose channels are the lanes of `c`.
#[inline]
#[target_feature(enable = "neon")]
fn gray16(c: &[uint8x16_t; 3]) -> uint8x16_t {
    let half = |high| {
        let sum = vsraq_n_u16::<8>(weighted(c, HIGH, high), weighted(c, LOW, high));
        vrshrn_n_u16::<7>(sum)
    };
    vcombine_u8(half(false), half(true))
}

/// Convert the whole blocks of sixteen pixels of `src_row` (three bytes per
/// pixel) into `dst_row`; the number of pixels converted.
pub(super) fn convert_blocks(src_row: &[u8], dst_row: &mut [u8]) -> usize {
    // SAFETY: NEON is part of the aarch64 baseline.
    #[expect(unsafe_code, reason = "call of a NEON kernel")]
    unsafe {
        convert_blocks_neon(src_row, dst_row)
    }
}

/// [`convert_blocks`] under the NEON target feature.
#[target_feature(enable = "neon")]
fn convert_blocks_neon(src_row: &[u8], dst_row: &mut [u8]) -> usize {
    let (src, _) = src_row.as_chunks::<{ 3 * BLOCK }>();
    let (dst, _) = dst_row.as_chunks_mut::<BLOCK>();
    let blocks = src.len().min(dst.len());
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        // SAFETY: `s` is the 48 readable bytes the deinterleaving load
        // reads.
        #[expect(unsafe_code, reason = "NEON load through a raw pointer")]
        let px = unsafe { vld3q_u8(s.as_ptr()) };
        let gray = gray16(&[px.0, px.1, px.2]);
        // SAFETY: `d` is 16 writable bytes.
        #[expect(unsafe_code, reason = "NEON store through a raw pointer")]
        unsafe {
            vst1q_u8(d.as_mut_ptr(), gray);
        }
    }
    BLOCK * blocks
}

#[cfg(test)]
mod tests {
    use super::super::convert_row_scalar;
    use super::*;

    /// The NEON kernel agrees with the scalar reference on random rows of
    /// every length across four blocks from every starting offset across a
    /// vector, converts whole blocks only, and writes nothing past them.
    #[test]
    fn neon_matches_scalar_at_every_length_and_offset() {
        let mut seed = 0x9e37_79b9_u32;
        let bytes: Vec<u8> = (0..(70 + 17) * 3)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed.to_le_bytes()[1]
            })
            .collect();
        for offset in 0..17 {
            for w in 0..=70 {
                let src = &bytes[offset..offset + w * 3];
                let mut want = vec![0u8; w];
                convert_row_scalar(src, &mut want);
                let mut got = vec![0x5a_u8; w + 1];
                let done = convert_blocks(src, &mut got[..w]);
                assert_eq!(done, w / 16 * 16, "width {w} offset {offset}");
                assert_eq!(got[..done], want[..done], "width {w} offset {offset}");
                assert!(
                    got[done..].iter().all(|&v| v == 0x5a),
                    "width {w} offset {offset}: wrote past the blocks"
                );
            }
        }
    }

    /// The NEON kernel agrees with the scalar reference on all 2²⁴ inputs.
    #[test]
    fn neon_matches_scalar_exhaustively() {
        let mut src = vec![0u8; 65536 * 3];
        let mut scalar = vec![0u8; 65536];
        let mut simd = vec![0u8; 65536];
        for r in 0..=255u8 {
            for (i, px) in src.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let [g, b] = u16::try_from(i).expect("< 65536").to_be_bytes();
                *px = [r, g, b];
            }
            convert_row_scalar(&src, &mut scalar);
            assert_eq!(convert_blocks(&src, &mut simd), 65536);
            assert_eq!(scalar, simd, "NEON diverges from scalar at r={r}");
        }
    }
}
