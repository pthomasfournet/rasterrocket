//! Inverse DCT of a block to fewer samples than its coefficients.
//!
//! A block transformed to `n × n` samples (`n` being 4, 2 or 1) holds, at
//! each sample, the mean of the `8/n × 8/n` square of samples the full
//! 8 × 8 transform of its coefficients gives, before rounding and
//! clamping.  The mean of `m` consecutive samples of the one-dimensional
//! 8-point transform is itself a transform of the coefficients, whose
//! basis is that of the `8/m`-point transform weighted by
//! `cos(uπ/16)` (for `m = 2`) or by the mean of the cosines it spans (for
//! `m = 4`); the coefficients whose weight vanishes (column and row 4 for
//! `n = 4`, every even one but the first for `n = 2`) are not read.  The
//! constants are those weights in 13-bit fixed point, scaled by `2√2`
//! (`n = 4`) or 4 (`n = 2`) relative to the DC term, which a pass shifts
//! out with the same rounding as the full transform.  The first pass keeps
//! two fractional bits, as the full transform does.
//!
//! No kernel writes its coefficients, so a block whose coefficients are
//! zero past the first 4 × 4 stays so (see
//! [`choose_idct_4x4_func`](super::choose_idct_4x4_func)).

use super::CONST_BITS;

/// Fractional bits kept between the passes.
const PASS1_BITS: i32 = 2;

const FIX_0_211164243: i32 = 1730;
const FIX_0_509795579: i32 = 4176;
const FIX_0_601344887: i32 = 4926;
const FIX_0_720959822: i32 = 5906;
const FIX_0_765366865: i32 = 6270;
const FIX_0_850430095: i32 = 6967;
const FIX_0_899976223: i32 = 7373;
const FIX_1_061594337: i32 = 8697;
const FIX_1_272758580: i32 = 10426;
const FIX_1_451774981: i32 = 11893;
const FIX_1_847759065: i32 = 15137;
const FIX_2_172734803: i32 = 17799;
const FIX_2_562915447: i32 = 20995;
const FIX_3_624509785: i32 = 29692;

/// `x` shifted right by `n` bits, rounded half up.
#[inline(always)]
const fn descale(x: i32, n: i32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// A sample of the final pass: level-shifted by 128 and clamped to a byte.
#[inline(always)]
fn sample(x: i32, n: i32) -> i16 {
    // Clamped to [0, 255], so the narrowing is lossless.
    descale(x, n).wrapping_add(128).clamp(0, 255) as i16
}

/// The means of the pairs of samples of the 8-point transform of `x`,
/// scaled by `2^(CONST_BITS + 1)`, `x[4]` not read.
#[inline(always)]
fn half_1d(x: [i32; 8]) -> [i32; 4] {
    let tmp0 = x[0].wrapping_shl((CONST_BITS + 1) as u32);
    let tmp2 = x[2]
        .wrapping_mul(FIX_1_847759065)
        .wrapping_sub(x[6].wrapping_mul(FIX_0_765366865));
    let tmp10 = tmp0.wrapping_add(tmp2);
    let tmp12 = tmp0.wrapping_sub(tmp2);

    let (z1, z2, z3, z4) = (x[7], x[5], x[3], x[1]);
    let odd1 = z4
        .wrapping_mul(FIX_1_061594337)
        .wrapping_add(z2.wrapping_mul(FIX_1_451774981))
        .wrapping_sub(z3.wrapping_mul(FIX_2_172734803))
        .wrapping_sub(z1.wrapping_mul(FIX_0_211164243));
    let odd0 = z4
        .wrapping_mul(FIX_2_562915447)
        .wrapping_add(z3.wrapping_mul(FIX_0_899976223))
        .wrapping_sub(z2.wrapping_mul(FIX_0_601344887))
        .wrapping_sub(z1.wrapping_mul(FIX_0_509795579));
    [
        tmp10.wrapping_add(odd0),
        tmp12.wrapping_add(odd1),
        tmp12.wrapping_sub(odd1),
        tmp10.wrapping_sub(odd0),
    ]
}

/// The means of the quadruples of samples of the 8-point transform of
/// `x`, scaled by `2^(CONST_BITS + 2)`, the even entries but `x[0]` not
/// read.
#[inline(always)]
fn quarter_1d(x: [i32; 8]) -> [i32; 2] {
    let tmp10 = x[0].wrapping_shl((CONST_BITS + 2) as u32);
    let odd = x[1]
        .wrapping_mul(FIX_3_624509785)
        .wrapping_sub(x[3].wrapping_mul(FIX_1_272758580))
        .wrapping_add(x[5].wrapping_mul(FIX_0_850430095))
        .wrapping_sub(x[7].wrapping_mul(FIX_0_720959822));
    [tmp10.wrapping_add(odd), tmp10.wrapping_sub(odd)]
}

/// Column `c` of the coefficients `coeffs` (row-major, natural order).
#[inline(always)]
fn column(coeffs: &[i32; 64], c: usize) -> [i32; 8] {
    core::array::from_fn(|r| coeffs[r * 8 + c])
}

/// The inverse DCT of the dequantised block `coeffs` to 4 × 4 samples,
/// written as four rows of four samples `stride` apart in `out`.
pub fn idct_scaled_4x4(coeffs: &[i32; 64], out: &mut [i16], stride: usize) {
    // Rows of the first pass, columns in coefficient order (column 4 is
    // not read by the second pass).
    let mut ws = [[0_i32; 8]; 4];
    for c in [0, 1, 2, 3, 5, 6, 7] {
        let col = half_1d(column(coeffs, c));
        for (row, value) in ws.iter_mut().zip(col) {
            row[c] = descale(value, CONST_BITS - PASS1_BITS + 1);
        }
    }
    for (y, row) in ws.into_iter().enumerate() {
        let samples = half_1d(row);
        let out = &mut out[y * stride..][..4];
        for (o, value) in out.iter_mut().zip(samples) {
            *o = sample(value, CONST_BITS + PASS1_BITS + 3 + 1);
        }
    }
}

/// The inverse DCT of the dequantised block `coeffs` to 2 × 2 samples,
/// written as two rows of two samples `stride` apart in `out`.
pub fn idct_scaled_2x2(coeffs: &[i32; 64], out: &mut [i16], stride: usize) {
    let mut ws = [[0_i32; 8]; 2];
    for c in [0, 1, 3, 5, 7] {
        let col = quarter_1d(column(coeffs, c));
        for (row, value) in ws.iter_mut().zip(col) {
            row[c] = descale(value, CONST_BITS - PASS1_BITS + 2);
        }
    }
    for (y, row) in ws.into_iter().enumerate() {
        let samples = quarter_1d(row);
        let out = &mut out[y * stride..][..2];
        for (o, value) in out.iter_mut().zip(samples) {
            *o = sample(value, CONST_BITS + PASS1_BITS + 3 + 2);
        }
    }
}

/// The inverse DCT of the dequantised block `coeffs` to one sample, the
/// mean of the block: its DC term.
pub fn idct_scaled_1x1(coeffs: &[i32; 64], out: &mut [i16], _stride: usize) {
    out[0] = sample(coeffs[0], 3);
}

/// The inverse DCT of `coeffs` to `size × size` samples (`size` 4, 2 or
/// 1), written `stride` apart in `out`.
#[inline]
pub(crate) fn idct_scaled(size: usize, coeffs: &[i32; 64], out: &mut [i16], stride: usize) {
    match size {
        4 => idct_scaled_4x4(coeffs, out, stride),
        2 => idct_scaled_2x2(coeffs, out, stride),
        _ => idct_scaled_1x1(coeffs, out, stride),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 8 × 8 inverse DCT of `coeffs` in floating point, level-shifted,
    /// neither rounded nor clamped.
    fn reference(coeffs: &[i32; 64]) -> [[f64; 8]; 8] {
        let c = |u: usize| {
            if u == 0 {
                core::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            }
        };
        let basis =
            |n: usize, u: usize| (((2 * n + 1) * u) as f64 * core::f64::consts::PI / 16.0).cos();
        let mut out = [[0.0; 8]; 8];
        for (y, row) in out.iter_mut().enumerate() {
            for (x, s) in row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for v in 0..8 {
                    for u in 0..8 {
                        sum +=
                            c(u) * c(v) * f64::from(coeffs[v * 8 + u]) * basis(x, u) * basis(y, v);
                    }
                }
                *s = sum / 4.0 + 128.0;
            }
        }
        out
    }

    /// Blocks of coefficients from a fixed linear congruential sequence,
    /// of decreasing magnitude with frequency.
    fn blocks() -> Vec<[i32; 64]> {
        let mut state = 0x2545_F491_u32;
        let mut next = move |range: i32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as i32 % (2 * range + 1) - range
        };
        (0..500)
            .map(|round| {
                let mut block = [0_i32; 64];
                block[0] = next(1016);
                let last = [1, 10, 64][round % 3];
                for (i, coefficient) in block.iter_mut().enumerate().take(last).skip(1) {
                    let (u, v) = (i % 8, i / 8);
                    *coefficient = next(600 / (1 + (u + v) as i32));
                }
                block
            })
            .collect()
    }

    #[test]
    fn a_scaled_block_is_the_mean_of_the_full_block() {
        for block in blocks() {
            let full = reference(&block);
            for (size, kernel) in [
                (4, idct_scaled_4x4 as fn(&[i32; 64], &mut [i16], usize)),
                (2, idct_scaled_2x2),
                (1, idct_scaled_1x1),
            ] {
                let factor = 8 / size;
                let stride = size + 3;
                let mut out = vec![-1_i16; stride * size];
                kernel(&block, &mut out, stride);
                for y in 0..size {
                    for x in 0..size {
                        let mut sum = 0.0;
                        for dy in 0..factor {
                            for dx in 0..factor {
                                sum += full[y * factor + dy][x * factor + dx];
                            }
                        }
                        let mean = (sum / (factor * factor) as f64).clamp(0.0, 255.0);
                        let got = f64::from(out[y * stride + x]);
                        assert!(
                            (got - mean).abs() <= 1.0,
                            "size {size} at {x},{y}: {got} against {mean}"
                        );
                    }
                    // The samples between rows are not written.
                    assert!(out[y * stride + size..(y + 1) * stride]
                        .iter()
                        .all(|&s| s == -1));
                }
            }
        }
    }

    #[test]
    fn a_dc_only_block_is_flat_at_every_size() {
        for dc in [-1024, -100, -1, 0, 5, 800, 1016] {
            let mut block = [0_i32; 64];
            block[0] = dc;
            let flat = ((dc + 4 + 1024) >> 3).clamp(0, 255) as i16;
            for size in [4, 2, 1] {
                let mut out = [0_i16; 16];
                idct_scaled(size, &block, &mut out, size);
                assert!(
                    out[..size * size].iter().all(|&s| s == flat),
                    "size {size}, dc {dc}"
                );
            }
        }
    }
}
