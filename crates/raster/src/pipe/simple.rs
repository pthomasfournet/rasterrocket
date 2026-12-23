//! Simple pipe: opaque `a_input`, `BlendMode::Normal`, no soft mask, no shape.
//!
//! Mono1 is excluded: 1-bit packed bitmaps require bit-level addressing that
//! belongs in the fill/stroke caller, not a generic span function.

use crate::pipe::{PipeSrc, PipeState};
use crate::simd;
use crate::types::BlendMode;
use color::{Pixel, Sample};

/// Write `x1 - x0 + 1` pixels of the source directly into the destination
/// row.  Destination alpha is set to opaque.
///
/// # Preconditions (checked via `debug_assert!` in `render_span`)
///
/// - `pipe.no_transparency(false) && pipe.blend_mode == BlendMode::Normal`
/// - `dst_pixels.len() == count * P::NCOMPS`
/// - `P::NCOMPS > 0` (Mono1 handled by caller)
pub(crate) fn render_span_simple<P: Pixel>(
    pipe: &PipeState<'_, P::Sample>,
    src: &PipeSrc<'_, P::Sample>,
    dst_pixels: &mut [P::Sample],
    dst_alpha: Option<&mut [P::Sample]>,
    x0: i32,
    x1: i32,
    y: i32,
) {
    debug_assert_eq!(pipe.blend_mode, BlendMode::Normal);
    debug_assert_eq!(pipe.a_input, P::Sample::MAX);

    #[expect(
        clippy::cast_sign_loss,
        reason = "x1 >= x0 is a precondition, so x1 - x0 + 1 >= 1 > 0"
    )]
    let count = (x1 - x0 + 1) as usize;
    let ncomps = P::NCOMPS;

    match src {
        PipeSrc::Solid(color) => {
            debug_assert_eq!(color.len(), ncomps, "solid color length must match ncomps");
            match (P::Sample::as_u8_mut(dst_pixels), P::Sample::as_u8(color)) {
                (Some(dst), Some(&[v])) => simd::blend_solid_gray8(dst, v, count),
                (Some(dst), Some(&[r, g, b])) => simd::blend_solid_rgb8(dst, [r, g, b], count),
                _ => {
                    for chunk in dst_pixels.chunks_exact_mut(ncomps) {
                        chunk.copy_from_slice(color);
                    }
                }
            }
        }
        PipeSrc::Pattern(pat) => pat.fill_span(y, x0, x1, dst_pixels),
    }

    // Set destination alpha to fully opaque.
    if let Some(alpha) = dst_alpha {
        debug_assert_eq!(alpha.len(), count);
        alpha.fill(P::Sample::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use color::Rgb8;

    fn opaque_normal_pipe() -> PipeState<'static> {
        PipeState {
            blend_mode: BlendMode::Normal,
            a_input: 255,
            backdrop: None,
            overprint: None,
            gray: None,
        }
    }

    #[test]
    fn solid_fills_all_pixels() {
        let pipe = opaque_normal_pipe();
        let color = [100u8, 150, 200];
        let src = PipeSrc::Solid(&color);
        let count = 5usize;
        let mut dst = vec![0u8; count * 3];
        let mut alpha = vec![0u8; count];

        render_span_simple::<Rgb8>(&pipe, &src, &mut dst, Some(&mut alpha), 0, 4, 0);

        for i in 0..count {
            assert_eq!(&dst[i * 3..i * 3 + 3], &color, "pixel {i}");
            assert_eq!(alpha[i], 255, "alpha {i}");
        }
    }

    #[test]
    fn no_alpha_plane_works() {
        let pipe = opaque_normal_pipe();
        let color = [10u8, 20, 30];
        let src = PipeSrc::Solid(&color);
        let mut dst = vec![0u8; 3];
        render_span_simple::<Rgb8>(&pipe, &src, &mut dst, None, 0, 0, 0);
        assert_eq!(&dst, &[10, 20, 30]);
    }
}
