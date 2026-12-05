//! Knockout groups (ISO 32000-2 §11.4.6.2): each object of the group
//! composites with the group's initial backdrop, and within its shape
//! replaces what the objects before it painted.
//!
//! A group bitmap starts transparent, so in the group's own terms the initial
//! backdrop is the transparent pixel; a blend mode inside a non-isolated group
//! consults the backdrop under the group through the pipe, which does not
//! change over the group's life.  An object is therefore painted onto its
//! region cleared to transparent, and the result is merged with the group as
//! it was before.  With shape `f` and opacity `α` of the object and `α_g` the
//! group's alpha before it, the group's alpha after it is
//! `(1 − f)·α_g + f·α`, and its colour the same interpolation on
//! alpha-premultiplied colour.  Coverage folds into the painted alpha, which
//! is `f·α`, so the merge is `painted + (1 − f)·prior` on premultiplied values,
//! with `f` recovered as the painted alpha over the object's constant alpha.
//! A soft mask, the unpainted cells of a pattern and the mask of an image
//! thereby shape the object.

use super::PageRenderer;
use super::canvas::{Snapshot, with_canvas};
use super::depth::CanvasSample;
use super::pixel_rect::PixelRect;
use color::{Pixel, Sample, Wide};
use raster::Bitmap;

impl PageRenderer<'_> {
    /// Run `paint`, the painting of one object of constant alpha `alpha`
    /// within `region`, knocking out the group's earlier content within the
    /// object's shape when the group being painted into is a knockout group.
    /// Outside one, or on a bitmap without an alpha plane, `paint` runs as
    /// it is.  A snapshot of the region the allocator refuses stops the
    /// render, `paint` unrun.
    pub(super) fn paint_knocking_out(
        &mut self,
        region: Option<PixelRect>,
        alpha: u8,
        paint: impl FnOnce(&mut Self),
    ) {
        let region = region
            .filter(|_| self.target.group.knockout && alpha > 0 && self.target.canvas.has_alpha())
            .and_then(|r| self.within_clip(r));
        let Some(region) = region else {
            paint(self);
            return;
        };
        if !self.promote_to_rgb() {
            return;
        }
        let Some(prior) = self.take_region(region) else {
            return;
        };
        self.target.canvas.clear(region);
        paint(self);
        with_canvas!(&mut self.target.canvas, |b| prior.merge_under(b, alpha));
    }
}

impl Snapshot {
    /// Merge the snapshot, the group before an object of constant alpha
    /// `alpha`, under the object as painted onto the cleared region: each
    /// pixel becomes `painted + (1 − f)·prior` on premultiplied colour and
    /// alpha, `f` being the painted alpha over `alpha`.
    fn merge_under<P: Pixel>(self, bitmap: &mut Bitmap<P>, alpha: u8)
    where
        P::Sample: CanvasSample,
    {
        debug_assert_eq!(
            self.ncomps,
            P::NCOMPS,
            "a snapshot merges onto its own canvas"
        );
        let Some((colour, Some(prior_a))) = self.samples::<P::Sample>() else {
            return;
        };
        let (span, n) = (self.span(), P::NCOMPS);
        let (cx0, ax0) = (self.x0 as usize * n, self.x0 as usize);
        let w = <<P::Sample as Sample>::Wide as Wide>::of;
        let max = P::Sample::max_wide();
        let alpha = P::Sample::from_u8(alpha).wide();
        for (i, prior) in colour.chunks_exact(span * n).enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "i counts rows of the snapshot, which lie below the bitmap's u32 height"
            )]
            let y = self.y0 + i as u32;
            let (row, Some(alpha_row)) = bitmap.row_and_alpha_mut(y) else {
                return;
            };
            let painted = &mut row[cx0..cx0 + span * n];
            let painted_a = &mut alpha_row[ax0..ax0 + span];
            for (((p, &pa), c), ca) in prior
                .chunks_exact(n)
                .zip(&prior_a[i * span..(i + 1) * span])
                .zip(painted.chunks_exact_mut(n))
                .zip(painted_a.iter_mut())
            {
                if pa == P::Sample::default() {
                    continue;
                }
                let a = ca.wide();
                // The object's shape, from its painted alpha `f·alpha`.
                let shape = ((a * max + alpha / w(2)) / alpha).min(max);
                if shape == max {
                    continue;
                }
                let keep = (max - shape) * pa.wide();
                // Premultiplied numerators, scaled by MAX².
                let out_a = a * max + keep;
                for (&b, x) in p.iter().zip(c.iter_mut()) {
                    let num = x.wide() * a * max + b.wide() * keep;
                    *x = P::Sample::from_wide((num + out_a / w(2)) / out_a);
                }
                // out_a ≤ MAX², so the rounded quotient is at most MAX.
                *ca = P::Sample::from_wide((out_a + max / w(2)) / max);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::page::canvas::clear;
    use color::Rgb8;

    /// A 2 × 1 bitmap with alpha: pixel 0 holds `prior`, then the region is
    /// cleared and `painted` written; the merge is checked against the
    /// knockout formula.
    fn merge(prior: ([u8; 3], u8), painted: ([u8; 3], u8), alpha: u8) -> ([u8; 3], u8) {
        let mut bmp = Bitmap::<Rgb8>::new(1, 1, 1, true);
        bmp.row_bytes_mut(0).copy_from_slice(&prior.0);
        bmp.alpha_plane_mut().unwrap()[0] = prior.1;
        let region = PixelRect::new(0, 0, 1, 1).unwrap();
        let snapshot = Snapshot::try_take(&bmp, region).unwrap();
        clear(&mut bmp, region);
        bmp.row_bytes_mut(0).copy_from_slice(&painted.0);
        bmp.alpha_plane_mut().unwrap()[0] = painted.1;
        snapshot.merge_under(&mut bmp, alpha);
        let c = bmp.row_bytes(0);
        ([c[0], c[1], c[2]], bmp.alpha_plane().unwrap()[0])
    }

    #[test]
    fn a_fully_shaped_object_replaces_the_prior_pixel() {
        assert_eq!(
            merge(([0, 0, 0], 255), ([255, 255, 255], 128), 128),
            ([255, 255, 255], 128),
            "half-alpha white at full shape over opaque black"
        );
    }

    #[test]
    fn an_unpainted_pixel_keeps_the_prior_pixel() {
        assert_eq!(
            merge(([10, 20, 30], 200), ([0, 0, 0], 0), 255),
            ([10, 20, 30], 200)
        );
    }

    #[test]
    fn a_half_shaped_object_interpolates_with_the_prior_pixel() {
        // Opaque white at half coverage over opaque black: mid-grey, opaque.
        assert_eq!(
            merge(([0, 0, 0], 255), ([255, 255, 255], 128), 255),
            ([128, 128, 128], 255)
        );
        // Half-alpha white at half coverage (painted alpha 64) over opaque
        // black: ½ black + ½ (white at α ½) = premultiplied 64, alpha ¾.
        let (c, a) = merge(([0, 0, 0], 255), ([255, 255, 255], 64), 128);
        assert_eq!(a, 191);
        assert!(c.iter().all(|&v| (84..=86).contains(&v)), "{c:?}");
    }
}
