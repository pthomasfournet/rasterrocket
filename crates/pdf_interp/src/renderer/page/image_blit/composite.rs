//! Compositing an image's sRGB samples, or a stencil's fill colour, onto
//! the canvas through the image's sampling grid and the clip.
//!
//! Host-resident samples composite on the CPU a device row at a time;
//! device-resident ones go to the device blit or, failing it, through
//! their host copy.  A sample buffer is checked against the image's
//! dimensions before any pixel is read.

use std::ops::Range;

use color::{Pixel, PixelMode, Sample};
use raster::Bitmap;
use raster::pipe::ChannelMask;

use super::super::PageRenderer;
use super::super::canvas::{CanvasKind, blend, with_canvas};
use super::super::depth::CanvasSample;
use super::super::image_compositor::ImageCompositor;
use super::super::image_sampler::{
    BlendedRows, GridClip, MaskSampler, SampleGrid, SeparableTaps, SourceRows, sample_bytes,
};
use super::super::pixel_rect::PixelRect;
use crate::renderer::color::PROCESS_CHANNELS;
use crate::renderer::gstate::Ctm;
use crate::resources::{ImageColorSpace, SoftMask};
use crate::separation::Separator;

impl PageRenderer<'_> {
    /// Paint the fill pattern through the stencil mask `img` sampled
    /// through `grid` (PDF §8.9.6.2: the stencil's set samples are painted
    /// with the current fill colour, here a pattern).  The pattern fills the
    /// grid's rectangle, scaled at each pixel by the stencil coverage, so a
    /// tiling or shading pattern of any kind — with its `Background`, `BBox`
    /// and `ExtGState` — paints exactly as it does through a path fill.
    ///
    /// Returns `Ok(false)`, painting nothing, when the stencil is not host
    /// resident.
    ///
    /// # Errors
    /// The reason, when the stencil's samples have no bytes or cannot hold
    /// its dimensions.
    pub(super) fn fill_stencil_with_pattern(
        &mut self,
        img: &crate::resources::ImageDescriptor,
        grid: &SampleGrid,
    ) -> Result<bool, String> {
        if !img.data.is_host() {
            return Ok(false);
        }
        let bytes = img.data.cpu_bytes()?;
        verify_sample_len(img, bytes.len())?;
        let Some(rect) = PixelRect::new(grid.x0, grid.y0, grid.x1, grid.y1) else {
            return Ok(true);
        };
        let img_w = img.width as usize;
        let coverage: Vec<u8> = (rect.y0..rect.y1)
            .flat_map(|dy| (rect.x0..rect.x1).map(move |dx| (dx, dy)))
            .map(|(dx, dy)| {
                grid.sample(dx, dy).map_or(0, |taps| {
                    u8::MAX - taps.blend_px(|x, y| sample_bytes::<_, 1>(bytes, img_w, 1, x, y))[0]
                })
            })
            .collect();
        let area = rect.to_path();
        self.paint_through_coverage(rect, &coverage, |r| r.fill_path(&area, false));
        Ok(true)
    }

    /// Composite `img`, sampled through `grid` under `ctm`, onto the bitmap
    /// within `grid_clip`; `mask` is its soft mask with the matrix that
    /// draws it.  An image's samples write the channels `overprint`, every
    /// channel for `None`; a stencil writes those of the fill colour.
    /// Colours not given as ink are separated by `separator` on an ink
    /// canvas.
    /// `Err` carries the reason a decoded image cannot be drawn, for the
    /// caller to record against the image's name.
    pub(super) fn composite_image(
        &mut self,
        img: &crate::resources::ImageDescriptor,
        ctm: &Ctm,
        mask: Option<(&SoftMask, Ctm)>,
        grid: &SampleGrid,
        grid_clip: &mut GridClip<'_>,
        (overprint, separator): (Option<ChannelMask>, &Separator),
    ) -> Result<(), String> {
        // A page recorded for the device raster takes the host copy of
        // device-resident samples.
        #[cfg(all(feature = "cache", device_pages))]
        if self.device_recording() && matches!(img.data, crate::resources::image::ImageData::Gpu(_))
        {
            let Some(host) = self.host_copy(img, "a recorded page") else {
                self.refuse_device("device-resident image");
                return Ok(());
            };
            return self.composite_image(&host, ctm, mask, grid, grid_clip, (overprint, separator));
        }
        // Device-resident samples are drawn by the device blit, or through
        // the CPU path below from their host copy.
        #[cfg(feature = "cache")]
        if let crate::resources::image::ImageData::Gpu(cached) = &img.data {
            let host =
                self.draw_device_image(img, cached, grid, grid_clip, (overprint, separator))?;
            return host.map_or(Ok(()), |host| {
                self.composite_image(&host, ctm, mask, grid, grid_clip, (overprint, separator))
            });
        }

        // CPU path: needs host-resident pixels.
        let (wide, bytes) = match img.data.as_cpu16() {
            Some(wide) => (Some(wide), None),
            None => (None, Some(img.data.cpu_bytes()?)),
        };
        let len = wide.map_or_else(|| bytes.map_or(0, <[u8]>::len), <[u16]>::len);
        verify_sample_len(img, len)?;
        let mask = match mask {
            Some((m, mask_ctm)) => {
                let Some(sampler) = MaskSampler::new(
                    m,
                    &mask_ctm,
                    ctm,
                    grid.filter(),
                    self.grid_view(),
                    img.width,
                    img.height,
                ) else {
                    return Ok(());
                };
                Some(sampler)
            }
            None => None,
        };
        #[cfg(device_pages)]
        if self.device_recording() {
            self.record_device_image(img, (wide, bytes), mask.as_ref(), grid);
            return Ok(());
        }
        // The shape is taken at the canvas's depth, so a 16-bit mask keeps
        // its levels whatever the depth of the image's samples.
        let deep = self.target.canvas.kind().depth() == color::SampleDepth::Sixteen;
        let mask = mask.as_ref();
        match (wide, bytes, deep) {
            (Some(s), _, true) => {
                self.composite_host::<_, u16>(
                    img,
                    s,
                    mask,
                    grid,
                    grid_clip,
                    (overprint, separator),
                );
            }
            (Some(s), _, false) => {
                self.composite_host::<_, u8>(img, s, mask, grid, grid_clip, (overprint, separator));
            }
            (None, Some(s), true) => {
                self.composite_host::<_, u16>(
                    img,
                    s,
                    mask,
                    grid,
                    grid_clip,
                    (overprint, separator),
                );
            }
            (None, Some(s), false) => {
                self.composite_host::<_, u8>(img, s, mask, grid, grid_clip, (overprint, separator));
            }
            (None, None, _) => {}
        }
        Ok(())
    }

    /// Composite the host-resident `samples` of `img`, of type `T`, as
    /// [`Self::composite_image`] does: the sampling and the transfer
    /// function of an 8-bit RGB canvas at the depth of the samples, the
    /// alpha as samples of type `A`, the compositing at the canvas's depth
    /// (see [`ImageCompositor::paint_row`]).
    #[expect(
        clippy::too_many_lines,
        reason = "the compositor set-up, the mask sampler and the per-pixel loop share the grid and the sample buffers"
    )]
    fn composite_host<T: CanvasSample, A: CanvasSample>(
        &mut self,
        img: &crate::resources::ImageDescriptor,
        samples_of: &[T],
        mask: Option<&MaskSampler<'_>>,
        grid: &SampleGrid,
        grid_clip: &mut GridClip<'_>,
        (overprint, separator): (Option<ChannelMask>, &Separator),
    ) {
        if !self.promote_to_rgb() {
            return;
        }
        let bpp = img.color_space.bytes_per_pixel();
        let painted_fill = self.gstate.current().painted_fill_color();
        let fill_color = painted_fill.bytes().map(T::from_u8);
        let img_w = img.width as usize;
        // A stencil paints the fill colour under the fill's overprint; an
        // image's samples write the channels `overprint`.
        let stencil = img.color_space == ImageColorSpace::Mask;
        let (fill_alpha, blend_mode) = {
            let gs = self.gstate.current();
            (gs.fill_alpha, gs.blend_mode)
        };
        let paint = if stencil {
            self.solid_paint(false, &painted_fill, fill_alpha, blend_mode)
        } else {
            self.paint_params(fill_alpha, blend_mode, overprint, PROCESS_CHANNELS)
        };
        // Taps lie on the image, so every sample is inside the buffer by
        // the length check above.
        let gray = |x, y| sample_bytes::<T, 1>(samples_of, img_w, bpp, x, y);
        let rgb = |x, y| sample_bytes::<T, 3>(samples_of, img_w, bpp, x, y);
        // On an RGB canvas the samples map through the transfer function
        // here; on an ink canvas the compositor maps their ink.
        let gs_transfer = self.gstate.current().transfer.clone();
        let kind = self.target.canvas.kind();
        let rgb_transfer = gs_transfer.as_deref().filter(|_| kind == CanvasKind::Rgb);
        let transfer = |px: [T; 3]| {
            rgb_transfer.map_or(px, |t| {
                let tables = T::rgb_tables(t);
                std::array::from_fn(|c| T::lookup(tables[c], px[c]))
            })
        };
        let mut compositor = with_canvas!(&self.target.canvas, |b| ImageCompositor::new(
            b, &paint, separator
        ));
        // On an ink canvas a stencil paints the fill colour as its ink, on
        // a 16-bit canvas as its 16-bit colour; there the samples map
        // through the 16-bit tables once widened.
        match kind {
            CanvasKind::Gray | CanvasKind::Rgb => {}
            CanvasKind::Rgb16 => {
                if stencil {
                    compositor.solid = Some(&painted_fill);
                }
                compositor.wide_transfer = gs_transfer.as_deref();
            }
            CanvasKind::Ink | CanvasKind::Ink16 => {
                if stencil {
                    compositor.solid = Some(&painted_fill);
                }
                compositor.transfer = gs_transfer.as_deref();
            }
        }

        // Each row's samples and their coverage are gathered first and
        // composited as one row (see `ImageCompositor::paint_row`).
        let span = (grid.x1 - grid.x0) as usize;
        let mut colours = vec![T::ZERO; span * 3];
        let mut shape = vec![A::ZERO; span];
        // A separable draw's taps are built once per column and once per
        // row instead of once per pixel, and its samples are blended a row
        // at a time.
        let separable = grid.separable();
        let mut row_blend = separable.as_ref().map(|cols| match img.color_space {
            ImageColorSpace::Rgb => RowBlend::Rgb(BlendedRows::new(cols)),
            ImageColorSpace::Gray | ImageColorSpace::Mask => RowBlend::Gray(BlendedRows::new(cols)),
        });
        // The soft mask of a separable draw is blended a row at a time as
        // well, through the image's columns or, on a separable grid of its
        // own, through the mask's.
        let mask_cols = mask.and_then(|m| m.own_columns(grid.x0..grid.x1));
        let mut mask_rows = mask
            .zip(separable.as_ref())
            .and_then(|(m, cols)| m.rows::<A>(cols, mask_cols.as_ref()));
        // The columns of a draw whose samples reach the canvas unchanged
        // where the clip admits a whole row: blended a row at a time
        // (separable), with no soft mask or one blended a row at a time, an
        // image rather than a stencil, composited by coverage alone (no
        // pipe) and with no transfer function.  On such a row each column on
        // the image has the mask's alpha, the maximum without a mask; the
        // coverage blend of a sample at the maximum alpha is a copy, and at
        // alpha 0 leaves the pixel; a column off the image paints nothing.
        let stored_columns = separable
            .as_ref()
            .filter(|_| {
                !stencil
                    && (mask.is_none() || mask_rows.is_some())
                    && compositor.paint.is_none()
                    && compositor.wide_transfer.is_none()
                    && rgb_transfer.is_none()
            })
            .and_then(SeparableTaps::on_image_columns);
        // The columns of a stencil whose samples reach the canvas by
        // coverage alone, where the clip admits a whole row: a sample of 0
        // paints the fill colour at the maximum coverage, which the
        // coverage blend copies, and one of the maximum paints nothing.
        let stencil_columns = separable
            .as_ref()
            .filter(|_| {
                stencil
                    && compositor.paint.is_none()
                    && compositor.solid.is_none()
                    && compositor.wide_transfer.is_none()
            })
            .and_then(SeparableTaps::on_image_columns);
        // A row-blended draw placed one sample per pixel along x: a row
        // whose source y is one unweighted sample row reads that row's
        // samples `[start, start + span)` as they are, the blend of a single
        // sample at full weight being the sample.
        let unit_start = separable
            .as_ref()
            .filter(|_| row_blend.is_some())
            .and_then(SeparableTaps::unit_columns);
        for dy in grid.y0..grid.y1 {
            let Some(row_clip) = grid_clip.row(dy) else {
                continue;
            };
            // `Some((columns, row taps))` for a separable grid; a row whose
            // source y lies off the image admits no pixel.
            let separable_row = separable.as_ref().map(|cols| (cols, grid.row_taps(dy)));
            let mask_row = mask_rows
                .as_mut()
                .and_then(|rows| rows.row(dy, separable_row.and_then(|(_, row)| row)));
            // Every pixel of a row whose mask alpha is 0 throughout has
            // alpha 0, which leaves the pixel; the samples of a column of
            // alpha 0 are not read.
            if mask_row.is_some_and(|alpha| alpha.iter().all(|&a| a == A::ZERO)) {
                continue;
            }
            let samples = match (row_blend.as_mut(), separable_row, unit_start) {
                (Some(blend), Some((_, Some(([sy, _], 0)))), Some(sx)) => {
                    let at = (sy as usize * img_w + sx as usize) * bpp;
                    let source = &samples_of[at..at + span * bpp];
                    match blend {
                        RowBlend::Rgb(_) => RowSamples::Rgb(source.as_chunks::<3>().0),
                        RowBlend::Gray(_) => RowSamples::Gray(source.as_chunks::<1>().0),
                    }
                }
                (Some(RowBlend::Rgb(rows)), Some((_, Some(row))), _) => {
                    let source = SourceRows::new(samples_of, img_w);
                    RowSamples::Rgb(match mask_row {
                        Some(alpha) => rows.blend_row_where(row, source, alpha),
                        None => rows.blend_row(row, source),
                    })
                }
                (Some(RowBlend::Gray(rows)), Some((_, Some(row))), _) => {
                    let source = SourceRows::new(samples_of, img_w);
                    RowSamples::Gray(match mask_row {
                        Some(alpha) => rows.blend_row_where(row, source, alpha),
                        None => rows.blend_row(row, source),
                    })
                }
                _ => RowSamples::PerPixel,
            };
            if let Some(cols) = stored_columns.clone()
                && row_clip.is_full()
                && (mask.is_none() || mask_row.is_some())
                && with_canvas!(&mut self.target.canvas, |b| store_row(
                    b,
                    (grid.x0, dy),
                    cols,
                    samples,
                    mask_row
                ))
            {
                continue;
            }
            if let Some(cols) = stencil_columns.clone()
                && row_clip.is_full()
                && with_canvas!(&mut self.target.canvas, |b| store_stencil_row(
                    b,
                    (grid.x0, dy),
                    cols,
                    samples,
                    fill_color
                ))
            {
                continue;
            }
            shape.fill(A::ZERO);
            for (((col, dx), out), shape) in (0..)
                .zip(grid.x0..grid.x1)
                .zip(colours.as_chunks_mut::<3>().0)
                .zip(shape.iter_mut())
            {
                let coverage = row_clip.coverage(dx);
                if coverage == 0 {
                    continue;
                }
                let taps = match separable_row {
                    Some((cols, row)) => row.and_then(|row| cols.taps(col, row)),
                    None => grid.sample(dx, dy),
                };
                let Some(taps) = taps else {
                    continue;
                };
                let gray_at = || match samples {
                    RowSamples::Gray(row) => row.get(col).map_or(T::MAX, |p| p[0]),
                    _ => taps.blend_px(gray)[0],
                };
                // Stencil masks paint the fill colour with coverage
                // `MAX − sample` and carry no soft mask (asserted at entry).
                let coverage = A::from_u8(coverage).wide();
                let alpha = match img.color_space {
                    ImageColorSpace::Mask => {
                        A::div_max((A::max_wide() - A::from_sample(gray_at()).wide()) * coverage)
                    }
                    ImageColorSpace::Rgb | ImageColorSpace::Gray => {
                        let mask_alpha = mask_row.map_or_else(
                            || mask.map_or(A::MAX, |m| m.alpha_at(dx, dy, &taps)),
                            |row| row[col],
                        );
                        A::div_max(mask_alpha.wide() * coverage)
                    }
                };
                if alpha == A::ZERO {
                    continue;
                }
                // Image samples map through the transfer function; the
                // stencil colour is already the painted fill colour.
                let src = match img.color_space {
                    ImageColorSpace::Rgb => transfer(match samples {
                        RowSamples::Rgb(row) => row.get(col).copied().unwrap_or([T::MAX; 3]),
                        _ => taps.blend_px(rgb),
                    }),
                    ImageColorSpace::Gray => transfer([gray_at(); 3]),
                    ImageColorSpace::Mask => fill_color,
                };
                *out = src;
                *shape = alpha;
            }
            with_canvas!(&mut self.target.canvas, |b| compositor
                .paint_row(b, grid.x0, dy, &colours, &shape));
        }
    }
}

/// Write the samples `cols` of one device row of a draw into row `y` of
/// `bitmap`, sample `i` at column `x0 + i`, a gray sample as its neutral:
/// the pixels the coverage blend writes for samples of the maximum alpha.
/// Under `mask`, the alpha of each bounding-box column, a sample is
/// written where its alpha is the maximum and not where it is 0.  Columns
/// past the row's end are not written.  Returns `false`, writing nothing,
/// unless the samples are blended a row at a time and of the bitmap's
/// depth and every alpha of `mask` over `cols` is 0 or the maximum.
///
/// The bitmap is RGB without an alpha plane, the bitmap of the coverage
/// blend.
fn store_row<P: Pixel, T: Sample, A: Sample>(
    bitmap: &mut Bitmap<P>,
    (x0, y): (u32, u32),
    cols: Range<usize>,
    samples: RowSamples<'_, T>,
    mask: Option<&[A]>,
) -> bool {
    debug_assert!(
        matches!(P::MODE, PixelMode::Rgb8 | PixelMode::Rgb16) && bitmap.alpha_plane().is_none(),
        "rows are stored only on the bitmap of the coverage blend"
    );
    let mask = mask.map(|m| &m[cols.clone()]);
    if mask.is_some_and(|m| m.iter().any(|&a| a != A::ZERO && a != A::MAX)) {
        return false;
    }
    let (row, _, _) = bitmap.row_planes_mut(y);
    let Some(dst) = row.get_mut((x0 as usize + cols.start) * 3..) else {
        return true;
    };
    let dst = dst.as_chunks_mut::<3>().0;
    match samples {
        RowSamples::Rgb(rgb) => {
            let Some(src) = P::Sample::same_depth(rgb[cols].as_flattened()) else {
                return false;
            };
            let src = src.as_chunks::<3>().0;
            match mask {
                None => {
                    let n = dst.len().min(src.len());
                    dst[..n].copy_from_slice(&src[..n]);
                }
                Some(mask) => {
                    for ((px, s), &a) in dst.iter_mut().zip(src).zip(mask) {
                        if a == A::MAX {
                            *px = *s;
                        }
                    }
                }
            }
        }
        RowSamples::Gray(gray) => {
            let Some(src) = P::Sample::same_depth(gray[cols].as_flattened()) else {
                return false;
            };
            match mask {
                None => {
                    for (px, &g) in dst.iter_mut().zip(src) {
                        *px = [g; 3];
                    }
                }
                Some(mask) => {
                    for ((px, &g), &a) in dst.iter_mut().zip(src).zip(mask) {
                        if a == A::MAX {
                            *px = [g; 3];
                        }
                    }
                }
            }
        }
        RowSamples::PerPixel => return false,
    }
    true
}

/// Write the stencil samples `cols` of one device row of a stencil draw
/// into row `y` of `bitmap`, sample `i` at column `x0 + i`: `fill` where
/// the sample is 0 (coverage the maximum, which the coverage blend copies)
/// and nothing where it is the maximum (coverage 0).  Columns past the
/// row's end are not written.  Returns `false`, writing nothing, unless the
/// samples are blended a row at a time, of the bitmap's depth, and each is
/// 0 or the maximum.
///
/// The bitmap is RGB without an alpha plane, the bitmap of the coverage
/// blend.
fn store_stencil_row<P: Pixel, T: Sample>(
    bitmap: &mut Bitmap<P>,
    (x0, y): (u32, u32),
    cols: Range<usize>,
    samples: RowSamples<'_, T>,
    fill: [T; 3],
) -> bool {
    debug_assert!(
        matches!(P::MODE, PixelMode::Rgb8 | PixelMode::Rgb16) && bitmap.alpha_plane().is_none(),
        "rows are stored only on the bitmap of the coverage blend"
    );
    let RowSamples::Gray(gray) = samples else {
        return false;
    };
    let (Some(src), Some(fill)) = (
        P::Sample::same_depth(gray[cols.clone()].as_flattened()),
        P::Sample::same_depth(&fill[..]),
    ) else {
        return false;
    };
    let (zero, max) = (<P::Sample as Sample>::ZERO, <P::Sample as Sample>::MAX);
    if src.iter().any(|&s| s != zero && s != max) {
        return false;
    }
    let fill = [fill[0], fill[1], fill[2]];
    let (row, _, _) = bitmap.row_planes_mut(y);
    let Some(dst) = row.get_mut((x0 as usize + cols.start) * 3..) else {
        return true;
    };
    for (px, &s) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src) {
        if s == zero {
            *px = fill;
        }
    }
    true
}

/// The per-row sample cache of a separable image draw, by channel count.
enum RowBlend<'a, T: Sample> {
    Rgb(BlendedRows<'a, 3, T>),
    Gray(BlendedRows<'a, 1, T>),
}

/// The samples of one device row: blended a row at a time, or left to each
/// pixel's own taps.
#[derive(Clone, Copy)]
enum RowSamples<'a, T> {
    Rgb(&'a [[T; 3]]),
    Gray(&'a [[T; 1]]),
    PerPixel,
}

/// Checks the decoder contract that `len` samples, of 8 or 16 bits, hold
/// `img`'s pixels, so that a truncated buffer (a stream declaring larger
/// dimensions than its data) fails the image instead of painting a partly
/// blank one.
///
/// # Errors
/// The reason, when the dimensions overflow `usize` or `len` is short.
fn verify_sample_len(img: &crate::resources::ImageDescriptor, len: usize) -> Result<(), String> {
    let bpp = img.color_space.bytes_per_pixel();
    match check_image_bytes_len(img.width, img.height, bpp, len) {
        Ok(_) => Ok(()),
        Err(ImageLenError::DimensionOverflow) => Err(format!(
            "dimensions overflow usize ({}×{}×{bpp} bpp)",
            img.width, img.height,
        )),
        Err(ImageLenError::ShortBuffer { expected }) => Err(format!(
            "decoder produced short buffer ({len} samples, expected {expected})"
        )),
    }
}

/// Paint `src` onto the RGB triple `dst` with coverage `alpha`; an opaque
/// sample copies, anything else blends per channel.
#[inline]
pub(in crate::renderer::page) fn blend_rgb<S: Sample>(dst: &mut [S], src: &[S], alpha: S) {
    if alpha == S::MAX {
        dst.copy_from_slice(&src[..3]);
    } else {
        // Each output channel blends against its own existing value —
        // the destination is RGB and channels may differ.
        dst[0] = blend(src[0], dst[0], alpha);
        dst[1] = blend(src[1], dst[1], alpha);
        dst[2] = blend(src[2], dst[2], alpha);
    }
}

/// Reason `blit_image`'s decoder-contract check rejected an image.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::renderer::page) enum ImageLenError {
    /// `width × height × bpp` overflows `usize`.
    DimensionOverflow,
    /// Buffer is shorter than the declared dimensions require.
    ShortBuffer { expected: usize },
}

/// Validates the decoder contract `actual_len >= width × height × bpp` and
/// returns the expected length on success.  Pulled out of `blit_image` so the
/// two guard branches (overflow, short buffer) are unit-testable without
/// constructing a `PageRenderer`.
pub(in crate::renderer::page) fn check_image_bytes_len(
    width: u32,
    height: u32,
    bpp: usize,
    actual_len: usize,
) -> Result<usize, ImageLenError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(bpp))
        .ok_or(ImageLenError::DimensionOverflow)?;
    if actual_len < expected {
        return Err(ImageLenError::ShortBuffer { expected });
    }
    Ok(expected)
}
