//! The gray page canvas and its promotion to RGB.
//!
//! An opaque 8-bit sRGB page wanted as gray starts on a canvas of one
//! sample a pixel ([`PageCanvas::Gray`]).  It holds, at each pixel, the
//! value of the three samples the RGB canvas holds there, so long as those
//! three are equal everywhere.  A paint keeps them equal when it composites
//! the same value into each channel by the same per-channel formula: a
//! solid colour whose three bytes are equal, under the `Normal` blend mode,
//! writing every channel, with no group backdrop and no gray blending
//! space, at any constant alpha.  The canvas admits these paints alone
//! ([`PageRenderer::admit_solid`]); before any other paint, and before any
//! paint that snapshots the canvas, it becomes the RGB canvas of the same
//! pixels ([`PageRenderer::promote_to_rgb`]), each gray `g` becoming
//! `(g, g, g)`.
//!
//! The `DeviceRGB` → `DeviceGray` weights sum to one, so the gray an RGB page
//! reduces to is, at a neutral pixel, its value: a page that ends gray is
//! the gray of the page an RGB canvas paints.

use color::{Gray8, Rgb8};
use raster::Bitmap;

use super::super::color::RasterColor;
use super::PageRenderer;
use super::canvas::{CanvasKind, PageCanvas};
use super::paint::PaintParams;
use raster::types::BlendMode;

/// Write each gray sample `g` of `gray` as the pixel `(g, g, g)` of `rgb`,
/// a bitmap of the same size.
pub(super) fn expand_gray(gray: &Bitmap<Gray8>, rgb: &mut Bitmap<Rgb8>) {
    debug_assert_eq!(
        (gray.width, gray.height),
        (rgb.width, rgb.height),
        "a gray canvas expands onto an RGB canvas of its size"
    );
    let width = gray.width as usize;
    for y in 0..gray.height {
        raster::expand_gray8_to_rgb8(
            &gray.row_samples(y)[..width],
            &mut rgb.row_samples_mut(y)[..width * 3],
        );
    }
}

/// Whether every pixel of `gray` is white, the paper an opaque canvas
/// starts as.
fn is_blank(gray: &Bitmap<Gray8>) -> bool {
    let width = gray.width as usize;
    (0..gray.height).all(|y| {
        gray.row_samples(y)[..width]
            .iter()
            .fold(u8::MAX, |acc, &v| acc & v)
            == u8::MAX
    })
}

impl PageRenderer<'_> {
    /// Make a gray canvas the RGB canvas of the same pixels, built in the
    /// renderer's RGB buffers, the gray storage reclaimed into its gray
    /// buffers; any other canvas is left as it is.  `false`, with the
    /// render stopped and the canvas left gray, when the allocator refuses
    /// the RGB canvas.
    pub(super) fn promote_to_rgb(&mut self) -> bool {
        let PageCanvas::Gray(gray) = &self.target.canvas else {
            return true;
        };
        debug_assert!(!gray.has_alpha(), "a gray canvas is opaque");
        let (width, height) = (gray.width, gray.height);
        let blank = is_blank(gray);
        let rgb = if blank {
            PageCanvas::try_new_in(CanvasKind::Rgb, width, height, false, &mut self.buffers)
        } else {
            PageCanvas::try_new_unpainted_in(CanvasKind::Rgb, width, height, &mut self.buffers)
        };
        let mut rgb = match rgb {
            Ok(rgb) => rgb,
            Err(e) => {
                self.abort_allocation(e);
                return false;
            }
        };
        if !blank
            && let (PageCanvas::Gray(gray), PageCanvas::Rgb(b)) = (&self.target.canvas, &mut rgb)
        {
            expand_gray(gray, b);
        }
        let gray = std::mem::replace(&mut self.target.canvas, rgb);
        gray.reclaim_into(&mut self.buffers);
        self.count_canvas_in_flight();
        true
    }

    /// Prepare the canvas for a paint of the solid colour `colour` under
    /// `paint`: a gray canvas stays gray when the paint keeps every pixel
    /// neutral (see the module), and becomes RGB otherwise.  `false`, with
    /// the render stopped, when the allocator refuses the RGB canvas.
    pub(super) fn admit_solid(&mut self, colour: &RasterColor, paint: &PaintParams) -> bool {
        let neutral = colour.is_neutral()
            && paint.blend_mode == BlendMode::Normal
            && paint.overprint.is_none()
            && paint.backdrop.is_none()
            && paint.gray.is_none();
        neutral || self.promote_to_rgb()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use color::Pixel;
    use raster::pipe::{PipeSrc, PipeState, render_bitmap_span};

    #[test]
    fn a_gray_canvas_expands_to_equal_channels() {
        let mut gray = Bitmap::<Gray8>::new(3, 2, 1, false);
        for (i, v) in gray.data_mut().iter_mut().enumerate() {
            *v = u8::try_from(i * 40).expect("below 256");
        }
        let mut rgb = Bitmap::<Rgb8>::new(3, 2, 1, false);
        expand_gray(&gray, &mut rgb);
        for y in 0..2 {
            for (px, &g) in rgb.row_samples(y)[..9]
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&gray.row_samples(y)[..3])
            {
                assert_eq!(*px, [g; 3]);
            }
        }
    }

    #[test]
    fn a_canvas_is_blank_until_a_pixel_is_not_white() {
        let mut gray = Bitmap::<Gray8>::new(5, 4, 1, false);
        gray.data_mut().fill(u8::MAX);
        assert!(is_blank(&gray));
        gray.row_samples_mut(3)[4] = 254;
        assert!(!is_blank(&gray));
    }

    /// A pseudorandom byte sequence of `seed`.
    fn bytes(seed: u32, n: usize) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s.to_le_bytes()[1]
            })
            .collect()
    }

    /// Spans of a neutral solid colour at random coverage and constant
    /// alpha composite onto a gray bitmap as the green channel of the same
    /// spans on an RGB bitmap of equal channels: by the antialiased pipe,
    /// its whole-row kernel included, the opaque one and the general one.
    #[test]
    fn neutral_spans_paint_gray_as_each_rgb_channel() {
        const W: u32 = 300;
        for (seed, alpha) in [(1, 255u8), (2, 254), (3, 128), (4, 1), (5, 0), (6, 77)] {
            let backdrop = bytes(seed, W as usize);
            let mut gray = Bitmap::<Gray8>::new(W, 1, 1, false);
            gray.row_samples_mut(0)[..W as usize].copy_from_slice(&backdrop);
            let mut rgb = Bitmap::<Rgb8>::new(W, 1, 1, false);
            expand_gray(&gray, &mut rgb);
            let pipe = PipeState {
                blend_mode: BlendMode::Normal,
                a_input: alpha,
                backdrop: None,
                overprint: None,
                gray: None,
            };
            let colours = bytes(seed + 100, 8);
            let coverage = bytes(seed + 200, W as usize);
            for (i, &v) in colours.iter().enumerate() {
                let (x0, x1) = (
                    i32::try_from(i * 30).unwrap(),
                    290 - i32::try_from(i).unwrap(),
                );
                let span = |n: usize| -> Vec<u8> {
                    let mut c: Vec<u8> = coverage[..n].to_vec();
                    // Runs of full and of zero coverage, as glyph rows have.
                    for (j, s) in c.iter_mut().enumerate() {
                        match (j / 7 + i) % 4 {
                            0 => *s = 255,
                            1 => *s = 0,
                            _ => {}
                        }
                    }
                    c
                };
                let n = usize::try_from(x1 - x0 + 1).unwrap();
                let shape = span(n);
                for shaped in [true, false] {
                    let shape = shaped.then_some(shape.as_slice());
                    render_bitmap_span::<Gray8>(
                        &mut gray,
                        &pipe,
                        &PipeSrc::Solid(&[v]),
                        shape,
                        x0,
                        x1,
                        0,
                    );
                    render_bitmap_span::<Rgb8>(
                        &mut rgb,
                        &pipe,
                        &PipeSrc::Solid(&[v; 3]),
                        shape,
                        x0,
                        x1,
                        0,
                    );
                }
            }
            for (x, (px, &g)) in rgb.row_samples(0)[..W as usize * Rgb8::NCOMPS]
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&gray.row_samples(0)[..W as usize])
                .enumerate()
            {
                assert_eq!(*px, [g; 3], "alpha {alpha}, x {x}");
            }
        }
    }

    /// Assert that every pixel of `rgb` is the gray of `gray` at its three
    /// channels.
    fn assert_neutral_copy(gray: &Bitmap<Gray8>, rgb: &Bitmap<Rgb8>, what: &str) {
        let w = gray.width as usize;
        for y in 0..gray.height {
            for (x, (px, &g)) in rgb.row_samples(y)[..w * 3]
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&gray.row_samples(y)[..w])
                .enumerate()
            {
                assert_eq!(*px, [g; 3], "{what}: ({x}, {y})");
            }
        }
    }

    /// Glyph bitmaps of random coverage, clipped and unclipped, and filled
    /// paths, antialiased and not, of neutral colours at constant alpha
    /// paint a gray bitmap as each channel of an RGB bitmap of equal
    /// channels: the whole-row glyph kernel, the fill's span kernels and
    /// the run-by-run pipe alike.
    #[test]
    fn neutral_glyphs_and_fills_paint_gray_as_each_rgb_channel() {
        use raster::glyph::{GlyphBitmap, fill_glyph};
        use raster::path::PathBuilder;
        use raster::{Clip, FillRule, FillShape, fill};

        const W: u32 = 96;
        const H: u32 = 64;
        for (seed, alpha) in [(11, 255u8), (12, 200), (13, 3)] {
            let mut gray = Bitmap::<Gray8>::new(W, H, 1, false);
            gray.data_mut()
                .copy_from_slice(&bytes(seed, (W * H) as usize));
            let mut rgb = Bitmap::<Rgb8>::new(W, H, 1, false);
            expand_gray(&gray, &mut rgb);
            let pipe = PipeState {
                blend_mode: BlendMode::Normal,
                a_input: alpha,
                backdrop: None,
                overprint: None,
                gray: None,
            };
            let whole = Clip::new(0.0, 0.0, f64::from(W), f64::from(H), true);
            let part = Clip::new(7.3, 5.6, 70.2, 51.9, true);
            let colours = bytes(seed + 1, 12);
            for (i, &v) in colours.iter().enumerate() {
                let clip = if i % 2 == 0 { &whole } else { &part };
                let (gw, gh) = (17 + i32::try_from(i).unwrap(), 23);
                let mut data = bytes(
                    seed + 10 + u32::try_from(i).unwrap(),
                    usize::try_from(gw * gh).unwrap(),
                );
                for (j, c) in data.iter_mut().enumerate() {
                    match (j / 5) % 3 {
                        0 => *c = 255,
                        1 => *c = 0,
                        _ => {}
                    }
                }
                let glyph = GlyphBitmap {
                    data: &data,
                    x: 2,
                    y: 20,
                    w: gw,
                    h: gh,
                    aa: true,
                };
                let pen = (
                    5 * i32::try_from(i).unwrap(),
                    21 + 2 * i32::try_from(i).unwrap(),
                );
                let _ = fill_glyph(
                    &mut gray,
                    clip,
                    &pipe,
                    &PipeSrc::Solid(&[v]),
                    pen.0,
                    pen.1,
                    &glyph,
                );
                let _ = fill_glyph(
                    &mut rgb,
                    clip,
                    &pipe,
                    &PipeSrc::Solid(&[v; 3]),
                    pen.0,
                    pen.1,
                    &glyph,
                );

                let mut path = PathBuilder::new();
                let o = f64::from(u8::try_from(i).unwrap()) * 3.7;
                path.move_to(1.3 + o, 2.9);
                path.line_to(80.6 - o, 10.2 + o).unwrap();
                path.line_to(40.1, 61.7 - o).unwrap();
                path.close(true).unwrap();
                let path = path.build();
                let shape = FillShape {
                    path: &path,
                    matrix: &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    flatness: 0.1,
                    antialias: i % 3 != 2,
                    rule: FillRule::even_odd(i % 2 == 1),
                };
                fill(&mut gray, clip, &shape, &pipe, &PipeSrc::Solid(&[v]));
                fill(&mut rgb, clip, &shape, &pipe, &PipeSrc::Solid(&[v; 3]));
            }
            assert_neutral_copy(&gray, &rgb, &format!("alpha {alpha}"));
        }
    }
}
