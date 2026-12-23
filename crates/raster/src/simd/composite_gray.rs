//! A solid gray at a constant opacity composited over opaque gray pixels
//! with per-pixel coverage: [`SolidRgb8Over`](super::SolidRgb8Over) on one
//! sample a pixel.
//!
//! Each pixel becomes `div255((255 − a)·d + a·s)`, `a = div255(α·c)` for
//! opacity `α` and coverage `c`, the formula and rounding of the RGB
//! kernel's channels and of the pipe's general AA path, so a pixel takes
//! the same value whichever composites it.  The loop is compiled for
//! x86-64-v3 where the host has it ([`vectorised`]).

use super::composite::div255_u16;
use super::vectorised::{Kernel, vectorised};

/// A solid gray `src` at opacity `a_input` (0 transparent, 255 opaque),
/// composited over opaque gray pixels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SolidGray8Over {
    src: u8,
    a_input: u8,
}

impl SolidGray8Over {
    /// The paint of `src` at opacity `a_input`.
    pub(crate) const fn new(src: u8, a_input: u8) -> Self {
        Self { src, a_input }
    }

    /// The source gray.
    pub(crate) const fn colour(self) -> u8 {
        self.src
    }

    /// The source opacity, 255 opaque.
    pub(crate) const fn opacity(self) -> u8 {
        self.a_input
    }

    /// Composite the paint over the gray pixels `dst` with the per-pixel
    /// coverage `shape`, one value a pixel.
    ///
    /// # Panics (debug only)
    ///
    /// Panics if `dst.len() != shape.len()`.
    pub(crate) fn composite(self, dst: &mut [u8], shape: &[u8]) {
        debug_assert_eq!(
            dst.len(),
            shape.len(),
            "SolidGray8Over::composite: dst length mismatch"
        );
        vectorised(Over {
            dst,
            shape,
            paint: self,
        });
    }
}

/// One composite of a [`SolidGray8Over`].
struct Over<'a> {
    dst: &'a mut [u8],
    shape: &'a [u8],
    paint: SolidGray8Over,
}

impl Kernel for Over<'_> {
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "the loop is inlined into the vector tier"
    )]
    #[inline(always)]
    fn run(self) {
        let a_in = u16::from(self.paint.a_input);
        let src = u16::from(self.paint.src);
        for (d, &cov) in self.dst.iter_mut().zip(self.shape) {
            let a = div255_u16(a_in * u16::from(cov));
            #[expect(clippy::cast_possible_truncation, reason = "div255_u16 result ≤ 255")]
            {
                *d = div255_u16((255 - a) * u16::from(*d) + a * src) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::SolidRgb8Over;

    /// Every opacity, coverage and destination composites as each channel
    /// of the RGB kernel with an equal-channel source.
    #[test]
    fn gray_composites_as_each_rgb_channel() {
        let dst: Vec<u8> = (0..=255).collect();
        for src in [0u8, 1, 77, 128, 254, 255] {
            for a in [0u8, 1, 3, 128, 200, 254, 255] {
                for cov in 0..=255u8 {
                    let shape = vec![cov; 256];
                    let mut gray = dst.clone();
                    SolidGray8Over::new(src, a).composite(&mut gray, &shape);
                    let mut rgb: Vec<u8> = dst.iter().flat_map(|&v| [v; 3]).collect();
                    SolidRgb8Over::new([src; 3], a).composite(&mut rgb, &shape);
                    for (g, px) in gray.iter().zip(rgb.as_chunks::<3>().0) {
                        assert_eq!([*g; 3], *px, "src {src}, a {a}, cov {cov}");
                    }
                }
            }
        }
    }

    /// Spans of every length up to 49, across the vector loop's tail,
    /// composite as the RGB kernel does, and write nothing past their end.
    #[test]
    fn every_span_length_composites_as_rgb() {
        for n in 0..=49 {
            let dst: Vec<u8> = (0..=n)
                .map(|i| u8::try_from(i * 37 % 256).unwrap())
                .collect();
            let shape: Vec<u8> = (0..n)
                .map(|i| u8::try_from(i * 91 % 256).unwrap())
                .collect();
            let mut gray = dst.clone();
            SolidGray8Over::new(9, 201).composite(&mut gray[..n], &shape);
            let mut rgb: Vec<u8> = dst[..n].iter().flat_map(|&v| [v; 3]).collect();
            SolidRgb8Over::new([9; 3], 201).composite(&mut rgb, &shape);
            for (g, px) in gray.iter().zip(rgb.as_chunks::<3>().0) {
                assert_eq!([*g; 3], *px, "length {n}");
            }
            assert_eq!(gray[n], dst[n], "length {n}: the pixel past the span");
        }
    }
}
