//! Soft-mask alpha under a sampled image.
//!
//! The mask is resolved at device resolution: each device pixel reads the
//! mask around its own centre, through the image's taps when the mask shares
//! the image's grid and filter, and through a grid of its own otherwise.

use std::ops::Range;

use color::{Sample, SampleDepth};

use super::filter::Filter;
use super::grid::{GridView, SampleGrid};
use super::taps::{AxisTaps, BlendedRows, SeparableTaps, Taps, sample_bytes};
use crate::renderer::gstate::Ctm;
use crate::resources::SoftMask;

/// Alpha lookup for a masked image blit.
///
/// A mask on the image's own grid — the same dimensions drawn through the
/// same matrix — is read through the image's own taps.  Any other mask is
/// sampled through a [`SampleGrid`] of its own dimensions and matrix on the
/// same page, with the filter [`Filter::for_draw`] selects for it: each
/// device pixel reads the mask around its centre, so the mask is resolved
/// at device resolution whatever resolution the image was decoded or
/// resampled at.  Where the image admits a pixel centre that rounding
/// places just off the mask, the nearest mask pixel is used.
pub(in crate::renderer::page) struct MaskSampler<'a> {
    pub(in crate::renderer::page) alpha: &'a [u8],
    /// The mask's 16-bit alpha, when it was decoded at 16 bits.
    pub(in crate::renderer::page) alpha16: Option<&'a [u16]>,
    width: usize,
    /// `None` when the mask shares the image's grid.
    pub(in crate::renderer::page) grid: Option<SampleGrid>,
}

impl<'a> MaskSampler<'a> {
    /// Sampler for `mask` drawn through `mask_ctm`, over an image of
    /// `img_w × img_h` pixels drawn through `img_ctm` with `img_filter`
    /// onto `view`.  The mask is interpolated as its
    /// own `/Interpolate` asks; it takes the image's taps when it is placed
    /// as the image and filtered alike.
    ///
    /// Returns `None` only where [`SampleGrid::new`] does for the mask: a
    /// degenerate matrix or a bounding box off the page.
    #[expect(
        clippy::float_cmp,
        reason = "the mask shares the image grid only when both are drawn through the identical matrix"
    )]
    pub(in crate::renderer::page) fn new(
        mask: &'a SoftMask,
        mask_ctm: &Ctm,
        img_ctm: &Ctm,
        img_filter: Filter,
        view: GridView,
        img_w: u32,
        img_h: u32,
    ) -> Option<Self> {
        let (w, h) = (mask.width(), mask.height());
        let filter = Filter::for_draw(mask_ctm, w, h, mask.interpolate());
        let placed_as_image = w == img_w && h == img_h && mask_ctm == img_ctm;
        let grid = if placed_as_image && filter == img_filter {
            None
        } else {
            Some(SampleGrid::new(mask_ctm, view, w, h, filter)?)
        };
        Some(Self {
            alpha: mask.alpha(),
            alpha16: mask.alpha16(),
            width: mask.width() as usize,
            grid,
        })
    }

    /// Alpha of device pixel `(dx, dy)`, whose image taps are `image`, as
    /// a sample of type `S`: from the 16-bit alpha of a mask that has one
    /// for a 16-bit sample, else the 8-bit alpha on the sample's scale.
    ///
    /// `dx`/`dy` must lie inside the bounding box.
    #[inline]
    pub(in crate::renderer::page) fn alpha_at<S: Sample>(
        &self,
        dx: u32,
        dy: u32,
        image: &Taps,
    ) -> S {
        let taps = self
            .grid
            .as_ref()
            .map_or(*image, |g| g.sample_clamped(dx, dy));
        if let Some(alpha16) = self.alpha16.filter(|_| S::DEPTH == SampleDepth::Sixteen) {
            let [alpha] =
                taps.blend_px(|x, y| sample_bytes::<u16, 1>(alpha16, self.width, 1, x, y));
            return S::from_sample(alpha);
        }
        let [alpha] = taps.blend_px(|x, y| sample_bytes::<u8, 1>(self.alpha, self.width, 1, x, y));
        S::from_u8(alpha)
    }

    /// The x taps of the mask's own grid at device columns `columns`, as
    /// [`Self::alpha_at`] reads them, when the mask has a separable grid of
    /// its own; `None` otherwise.
    pub(in crate::renderer::page) fn own_columns(
        &self,
        columns: Range<u32>,
    ) -> Option<SeparableTaps> {
        self.grid.as_ref()?.clamped_columns(columns)
    }

    /// The alpha of a separable image draw a device row at a time (see
    /// [`MaskRows`]): `image_cols` are the image's columns, `own_cols`
    /// [`Self::own_columns`] over the same device columns.  `None` when the
    /// mask has a grid of its own that is not separable.
    pub(in crate::renderer::page) fn rows<A: Sample>(
        &'a self,
        image_cols: &'a SeparableTaps,
        own_cols: Option<&'a SeparableTaps>,
    ) -> Option<MaskRows<'a, A>> {
        let cols = match self.grid {
            None => image_cols,
            Some(_) => own_cols?,
        };
        let blend = self
            .alpha16
            .filter(|_| A::DEPTH == SampleDepth::Sixteen)
            .map_or_else(
                || MaskBlend::Narrow(BlendedRows::new(cols)),
                |alpha16| MaskBlend::Wide(BlendedRows::new(cols), alpha16),
            );
        Some(MaskRows {
            sampler: self,
            blend,
            unit: cols.unit_columns(),
            out: vec![A::ZERO; cols.cols.len()],
        })
    }
}

/// The alpha [`MaskSampler::alpha_at`] gives a separable image draw, a
/// device row at a time: the mask's samples are blended a row at a time
/// through the image's column taps, or through those of the mask's own
/// separable grid, with [`BlendedRows`], whose arithmetic is
/// [`Taps::blend_px`]'s.  Where each column reads one mask column alone,
/// consecutive from the first, and the row one mask row alone, the row's
/// alpha is that run of the mask's samples: the blend of a single sample at
/// full weight is the sample.
pub(in crate::renderer::page) struct MaskRows<'a, A: Sample> {
    sampler: &'a MaskSampler<'a>,
    blend: MaskBlend<'a>,
    /// The mask column bounding-box column 0 reads when column `i` reads
    /// mask column `start + i` alone (see [`SeparableTaps::unit_columns`]).
    unit: Option<u32>,
    /// The alpha of the last device row, one per bounding-box column.
    out: Vec<A>,
}

/// The row blend of a mask's 8-bit alpha, or of its 16-bit alpha for
/// 16-bit samples.
enum MaskBlend<'a> {
    Narrow(BlendedRows<'a, 1, u8>),
    Wide(BlendedRows<'a, 1, u16>, &'a [u16]),
}

impl<A: Sample> MaskRows<'_, A> {
    /// The alpha at each bounding-box column of device row `dy`, whose
    /// image y taps are `image_row`, as [`MaskSampler::alpha_at`] gives it
    /// at each column the image covers; `None` when the row's source y lies
    /// off the image and the mask shares the image's grid.
    pub(in crate::renderer::page) fn row(
        &mut self,
        dy: u32,
        image_row: Option<AxisTaps>,
    ) -> Option<&[A]> {
        let sampler = self.sampler;
        let row = match &sampler.grid {
            None => image_row?,
            Some(grid) => grid.clamped_row_taps(dy),
        };
        let width = sampler.width;
        if let (Some(x), ([y, _], 0)) = (self.unit, row) {
            let at = y as usize * width + x as usize;
            let run = at..at + self.out.len();
            match &self.blend {
                MaskBlend::Narrow(_) => {
                    if let Some(alpha) = sampler.alpha.get(run) {
                        for (o, &a) in self.out.iter_mut().zip(alpha) {
                            *o = A::from_u8(a);
                        }
                        return Some(&self.out);
                    }
                }
                MaskBlend::Wide(_, alpha16) => {
                    if let Some(alpha) = alpha16.get(run) {
                        for (o, &a) in self.out.iter_mut().zip(alpha) {
                            *o = A::from_sample(a);
                        }
                        return Some(&self.out);
                    }
                }
            }
        }
        match &mut self.blend {
            MaskBlend::Narrow(rows) => {
                let alpha = sampler.alpha;
                let blended =
                    rows.blend_row(row, |x, y| sample_bytes::<u8, 1>(alpha, width, 1, x, y));
                for (o, &[a]) in self.out.iter_mut().zip(blended) {
                    *o = A::from_u8(a);
                }
            }
            MaskBlend::Wide(rows, alpha16) => {
                let alpha16 = *alpha16;
                let blended =
                    rows.blend_row(row, |x, y| sample_bytes::<u16, 1>(alpha16, width, 1, x, y));
                for (o, &[a]) in self.out.iter_mut().zip(blended) {
                    *o = A::from_sample(a);
                }
            }
        }
        Some(&self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mask at four times the image's resolution is resolved per device
    /// pixel: under a 1:1 device mapping of the mask, each device pixel reads
    /// its own mask pixel, while the image repeats each sample four times.
    #[test]
    fn mask_sampler_resolves_a_finer_mask_per_device_pixel() {
        let ctm = [8.0, 0.0, 0.0, 8.0, 0.0, 0.0];
        let (img_w, img_h) = (2, 2);
        let alpha: Vec<u8> = (0..64).collect();
        let mask = SoftMask::new(8, 8, alpha).expect("8×8 mask");
        let grid = SampleGrid::new(&ctm, GridView::whole(8, 8), img_w, img_h, Filter::NEAREST)
            .expect("grid");
        let sampler = MaskSampler::new(
            &mask,
            &ctm,
            &ctm,
            Filter::NEAREST,
            GridView::whole(8, 8),
            img_w,
            img_h,
        )
        .expect("sampler");
        for dy in grid.y0..grid.y1 {
            for dx in grid.x0..grid.x1 {
                let px = grid.sample(dx, dy).expect("inside");
                assert_eq!(px, Taps::point(dx / 4, dy / 4));
                let want = u8::try_from(dy * 8 + dx).unwrap();
                assert_eq!(
                    sampler.alpha_at::<u8>(dx, dy, &px),
                    want,
                    "pixel ({dx}, {dy})"
                );
            }
        }
    }

    /// Every device row [`MaskRows`] gives equals [`MaskSampler::alpha_at`]
    /// at each column the image covers, for `mask` under the image drawn
    /// through `img_ctm` and the mask through `mask_ctm`; whether the rows
    /// are runs of the mask.
    fn rows_match_per_pixel<A: Sample + std::fmt::Debug>(
        mask: &SoftMask,
        (img_w, img_h): (u32, u32),
        img_ctm: &Ctm,
        mask_ctm: &Ctm,
        own_grid: bool,
    ) -> bool {
        let view = GridView::whole(120, 90);
        let filter = Filter::for_draw(img_ctm, img_w, img_h, true);
        let grid = SampleGrid::new(img_ctm, view, img_w, img_h, filter).expect("grid");
        let sampler =
            MaskSampler::new(mask, mask_ctm, img_ctm, filter, view, img_w, img_h).expect("sampler");
        assert_eq!(sampler.grid.is_some(), own_grid);
        let cols = grid.separable().expect("separable");
        let own = sampler.own_columns(grid.x0..grid.x1);
        let mut rows = sampler.rows::<A>(&cols, own.as_ref()).expect("rows");
        let mut covered = 0;
        for dy in grid.y0..grid.y1 {
            let row_taps = grid.row_taps(dy);
            let Some(alpha) = rows.row(dy, row_taps) else {
                assert!(row_taps.is_none());
                continue;
            };
            for (col, dx) in (0..).zip(grid.x0..grid.x1) {
                let Some(taps) = row_taps.and_then(|r| cols.taps(col, r)) else {
                    continue;
                };
                assert_eq!(
                    alpha[col],
                    sampler.alpha_at::<A>(dx, dy, &taps),
                    "pixel ({dx}, {dy})"
                );
                covered += 1;
            }
        }
        assert!(covered > 100, "degenerate test geometry");
        rows.unit.is_some()
    }

    fn bilevel(w: u32, h: u32) -> Vec<u8> {
        (0..w * h)
            .map(|i| if (i * 7 + i / w * 3) % 5 < 2 { 0 } else { 0xFF })
            .collect()
    }

    /// The row path equals the per-pixel one for a mask on the image's
    /// grid, a coarser and a finer mask on grids of their own, a mask drawn
    /// flipped and offset, at 8 bits and from a 16-bit alpha.
    #[test]
    fn mask_rows_match_alpha_at() {
        let ctm = [100.0, 0.0, 0.0, 70.0, 7.3, 9.6];
        let shared = SoftMask::new(41, 29, bilevel(41, 29)).expect("mask");
        assert!(!rows_match_per_pixel::<u8>(
            &shared,
            (41, 29),
            &ctm,
            &ctm,
            false
        ));
        assert!(!rows_match_per_pixel::<u16>(
            &shared,
            (41, 29),
            &ctm,
            &ctm,
            false
        ));
        for (w, h) in [(13, 9), (203, 151)] {
            let own = SoftMask::new(w, h, bilevel(w, h)).expect("mask");
            assert!(!rows_match_per_pixel::<u8>(
                &own,
                (41, 29),
                &ctm,
                &ctm,
                true
            ));
            let flipped = [-90.0, 0.0, 0.0, -60.0, 104.1, 75.2];
            assert!(!rows_match_per_pixel::<u8>(
                &own,
                (41, 29),
                &ctm,
                &flipped,
                true
            ));
        }
        let wide: Vec<u16> = (0..41 * 29u32)
            .map(|i| u16::try_from(i * 977 % 65_536).unwrap())
            .collect();
        let deep = SoftMask::new16(41, 29, wide).expect("mask");
        assert!(!rows_match_per_pixel::<u16>(
            &deep,
            (41, 29),
            &ctm,
            &ctm,
            false
        ));
        assert!(!rows_match_per_pixel::<u8>(
            &deep,
            (41, 29),
            &ctm,
            &ctm,
            false
        ));
        assert!(!rows_match_per_pixel::<u16>(
            &deep,
            (20, 30),
            &ctm,
            &ctm,
            true
        ));
        // One mask sample per device pixel: the rows are runs of the mask.
        let unit = [41.0, 0.0, 0.0, 29.0, 10.0, 20.0];
        assert!(rows_match_per_pixel::<u8>(
            &shared,
            (41, 29),
            &unit,
            &unit,
            false
        ));
        assert!(rows_match_per_pixel::<u16>(
            &shared,
            (41, 29),
            &unit,
            &unit,
            false
        ));
        assert!(rows_match_per_pixel::<u16>(
            &deep,
            (41, 29),
            &unit,
            &unit,
            false
        ));
        assert!(rows_match_per_pixel::<u8>(
            &shared,
            (20, 15),
            &unit,
            &unit,
            true
        ));
        assert!(rows_match_per_pixel::<u16>(
            &deep,
            (20, 15),
            &unit,
            &unit,
            true
        ));
    }

    /// A mask on a grid of its own that is not separable has no row path.
    #[test]
    fn rotated_own_mask_has_no_rows() {
        let ctm = [100.0, 0.0, 0.0, 70.0, 7.3, 9.6];
        let rotated = [60.0, 25.0, -25.0, 60.0, 50.0, 10.0];
        let view = GridView::whole(120, 90);
        let filter = Filter::for_draw(&ctm, 41, 29, true);
        let grid = SampleGrid::new(&ctm, view, 41, 29, filter).expect("grid");
        let mask = SoftMask::new(13, 9, bilevel(13, 9)).expect("mask");
        let sampler =
            MaskSampler::new(&mask, &rotated, &ctm, filter, view, 41, 29).expect("sampler");
        let cols = grid.separable().expect("separable");
        assert!(sampler.own_columns(grid.x0..grid.x1).is_none());
        assert!(sampler.rows::<u8>(&cols, None).is_none());
    }

    /// A mask on the image's grid is indexed by the image sample itself.
    #[test]
    fn mask_sampler_on_the_image_grid_reuses_the_image_sample() {
        let ctm = [40.0, 0.0, 0.0, 30.0, 10.0, 20.0];
        let mask = SoftMask::new(
            40,
            30,
            (0..1200u32)
                .map(|i| u8::try_from(i % 251).unwrap())
                .collect(),
        )
        .expect("40×30 mask");
        let filter = Filter::for_draw(&ctm, 40, 30, false);
        let sampler =
            MaskSampler::new(&mask, &ctm, &ctm, filter, GridView::whole(100, 100), 40, 30)
                .expect("sampler");
        assert!(sampler.grid.is_none());
        assert_eq!(
            sampler.alpha_at::<u8>(0, 0, &Taps::point(3, 2)),
            mask.alpha()[2 * 40 + 3]
        );
    }

    /// A 16-bit sample of a mask with a 16-bit alpha is that alpha; of a
    /// mask without one, its 8-bit alpha widened; an 8-bit sample is the
    /// 8-bit alpha either way.
    #[test]
    fn mask_sampler_reads_the_alpha_of_the_sample_depth() {
        let ctm = [40.0, 0.0, 0.0, 30.0, 10.0, 20.0];
        let filter = Filter::for_draw(&ctm, 40, 30, false);
        let wide: Vec<u16> = (0..1200u32)
            .map(|i| u16::try_from(i * 53 % 65_536).unwrap())
            .collect();
        let deep = SoftMask::new16(40, 30, wide.clone()).expect("40×30 mask");
        let narrow = SoftMask::new(40, 30, deep.alpha().to_vec()).expect("40×30 mask");
        let at = Taps::point(3, 2);
        let i = 2 * 40 + 3;
        let sampler = |mask| {
            MaskSampler::new(mask, &ctm, &ctm, filter, GridView::whole(100, 100), 40, 30)
                .expect("sampler")
        };
        assert_eq!(sampler(&deep).alpha_at::<u16>(0, 0, &at), wide[i]);
        assert_eq!(sampler(&deep).alpha_at::<u8>(0, 0, &at), deep.alpha()[i]);
        assert_eq!(
            sampler(&narrow).alpha_at::<u16>(0, 0, &at),
            u16::from_u8(narrow.alpha()[i])
        );
    }
}
