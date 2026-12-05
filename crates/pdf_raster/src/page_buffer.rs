//! Rendering pages into memory the caller owns, through a page canvas
//! reused from one render to the next.

use color::{Rgb16, SampleDepth};
use pdf_interp::renderer::{CanvasBuffers, FinishedCanvas};
use raster::Bitmap;

use crate::CanvasLayout;
use crate::gray::{
    gray_rows_copy, rgb_into_gray, rgb_rows_to_gray, rgb_rows_to_gray_alpha, rgb16_into_gray16,
    rgb16_rows_to_gray16,
};
use crate::page::{rgb_rows_copy, rgb_rows_to_rgba};
use crate::render::{check_scale, page_view, render_page_canvas_with_geom, rgb8};
use crate::{
    PageDiagnostics, PixelFormat, RasterError, RasterOptions, RasterSession, RenderParams,
};

/// Storage reused across page renders, through which pages are rendered
/// into buffers the caller owns.
///
/// Every page is drawn on a canvas the size of the page: RGB, or ink when
/// the session simulates overprint on a page that sets it, with an alpha
/// plane when the page is painted as a page group, at 8 bits, or at 16 for
/// [`render_gray16_into`](Self::render_gray16_into).  A `PageBuffer` keeps
/// the allocations of the canvases of either depth and of the alpha plane
/// between renders, and each `render_*_into` method writes the finished
/// page into the caller's buffer in its pixel format.  Once they have grown to the
/// largest page rendered through them, a render allocates no buffer the
/// size of the page: neither a canvas, the alpha plane nor the output.
/// The allocations the drawing itself makes (decoded images, glyphs,
/// transparency groups, the skew profile of deskew) are unchanged, and so
/// are the two page-sized copies a GPU rotation makes under the
/// `gpu-deskew` feature.
///
/// The output is byte-identical to the owned-buffer entry points:
/// [`render_gray_into`](Self::render_gray_into) and
/// [`render_gray16_into`](Self::render_gray16_into) write the pixels of
/// [`render_page_gray`](crate::render_page_gray) at 8 and 16 bits,
/// [`render_rgba_into`](Self::render_rgba_into) those of
/// [`render_page_rgba`](crate::render_page_rgba),
/// [`render_gray_alpha_into`](Self::render_gray_alpha_into) those of
/// [`render_page_gray_alpha`](crate::render_page_gray_alpha) and
/// [`render_rgb_into`](Self::render_rgb_into) those of
/// [`render_page_rgb`](crate::render_page_rgb) at `opts.dpi / 72`.
///
/// The output buffer holds row `y` at `out[y * stride..]`; `stride` is in
/// bytes, at least the page width times the format's
/// [`bytes_per_pixel`](PixelFormat::bytes_per_pixel), and `out` holds at
/// least `(height - 1) * stride + width * bytes_per_pixel` bytes; for the
/// `u16` buffer of [`render_gray16_into`](Self::render_gray16_into) both
/// count samples instead.  Bytes between rows are left as they are.
/// [`RasterSession::page_size_px`] gives the page's size before the
/// render.  A buffer that is too small is rejected before anything is
/// drawn.
///
/// The methods take `&mut self`: a thread rendering pages in parallel keeps
/// its own `PageBuffer`.  A render that fails keeps the storage for the
/// next render, which paints the canvas anew, when it fails while the page
/// is drawn: cancelled, over its operator budget or deadline, refused a
/// bitmap the drawing needs, or for a strict session's failure.  A render
/// whose page canvas or finished bitmap cannot be allocated releases it,
/// and the next render allocates it again.
#[derive(Debug, Default)]
pub struct PageBuffer {
    /// The page canvas's storage between renders.
    canvas: CanvasBuffers,
}

/// What a `render_*_into` method of [`PageBuffer`] wrote.
#[derive(Debug)]
#[non_exhaustive]
pub struct PageInfo {
    /// Page number (1-based).
    pub page_num: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The layout of the pixels written.
    pub format: PixelFormat,
    /// Resolution in pixels per inch (`opts.dpi`); see
    /// [`RenderedPage::dpi`](crate::RenderedPage::dpi).
    pub dpi: f32,
    /// Metadata collected during the render; see
    /// [`RenderedPage::diagnostics`](crate::RenderedPage::diagnostics).
    pub diagnostics: PageDiagnostics,
    /// The skew deskew measured; see
    /// [`RenderedPage::skew`](crate::RenderedPage::skew).
    pub skew: Option<crate::deskew::Skew>,
}

impl PageBuffer {
    /// A buffer holding no storage yet; the first render allocates it.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Render page `page_num` (1-based) of `session` as 8-bit gray into
    /// `out`, row `y` at `out[y * stride..]`.
    ///
    /// The pixels are those of [`render_page_gray`](crate::render_page_gray)
    /// with the same `opts`, of which only [`dpi`](RasterOptions::dpi),
    /// [`deskew`](RasterOptions::deskew), [`intent`](RasterOptions::intent),
    /// [`black_point_compensation`](RasterOptions::black_point_compensation),
    /// [`preserve_black`](RasterOptions::preserve_black),
    /// [`draft_jpeg`](RasterOptions::draft_jpeg) and
    /// [`cancel`](RasterOptions::cancel) apply.
    ///
    /// # Errors
    ///
    /// As [`render_page_rgb_with`](crate::render_page_rgb_with), plus
    /// [`RasterError::OutputStrideTooSmall`] when `stride < width` and
    /// [`RasterError::OutputBufferTooSmall`] when `out` is shorter than the
    /// page; `out` is then untouched.
    pub fn render_gray_into(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        out: &mut [u8],
        stride: usize,
    ) -> Result<PageInfo, RasterError> {
        let format = PixelFormat::Gray8;
        let (canvas, diagnostics) =
            self.render_canvas(session, page_num, opts, format, out.len(), stride)?;
        let rgb = match canvas {
            FinishedCanvas::Gray8(gray) => {
                let (width, height) = (gray.width, gray.height);
                let skew = if opts.deskew {
                    crate::deskew::apply_into(&gray, out, stride, session.policy)
                } else {
                    gray_rows_copy(&gray, out, stride);
                    Ok(None)
                };
                self.canvas.gray.reclaim(gray);
                return Ok(PageInfo {
                    page_num,
                    width,
                    height,
                    format,
                    dpi: opts.dpi,
                    diagnostics,
                    skew: skew?,
                });
            }
            canvas => rgb8(canvas)?,
        };
        let (width, height) = (rgb.width, rgb.height);
        let skew = if opts.deskew {
            let gray = rgb_into_gray(rgb);
            let deskewed = crate::deskew::apply_into(&gray, out, stride, session.policy);
            self.canvas.rgb.reclaim(gray);
            deskewed?
        } else {
            rgb_rows_to_gray(&rgb, out, stride);
            self.canvas.rgb.reclaim(rgb);
            None
        };
        Ok(PageInfo {
            page_num,
            width,
            height,
            format,
            dpi: opts.dpi,
            diagnostics,
            skew,
        })
    }

    /// Render page `page_num` (1-based) of `session` as 16-bit gray into
    /// `out`, row `y` at `out[y * stride..]`; `stride` and the length of
    /// `out` count samples, two bytes each.
    ///
    /// The pixels are those of [`render_page_gray`](crate::render_page_gray)
    /// with the same `opts`, whose [`depth`](RasterOptions::depth) must be
    /// [`SampleDepth::Sixteen`]; of the other fields only
    /// [`dpi`](RasterOptions::dpi), [`deskew`](RasterOptions::deskew),
    /// [`intent`](RasterOptions::intent),
    /// [`black_point_compensation`](RasterOptions::black_point_compensation),
    /// [`preserve_black`](RasterOptions::preserve_black),
    /// [`draft_jpeg`](RasterOptions::draft_jpeg) and
    /// [`cancel`](RasterOptions::cancel) apply.  With deskew the canvas is
    /// converted to gray in its own allocation and rotated straight into
    /// `out`, as at 8 bits.
    ///
    /// # Errors
    ///
    /// As [`render_gray_into`](Self::render_gray_into), with
    /// [`RasterError::InvalidOptions`] when `opts.depth` is not 16 bits, and
    /// the lengths of the output buffer errors in bytes: `2 * stride` and
    /// `2 * out.len()` against `2 * width` bytes per row.
    pub fn render_gray16_into(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        out: &mut [u16],
        stride: usize,
    ) -> Result<PageInfo, RasterError> {
        let format = PixelFormat::Gray16;
        let bytes = |samples: usize| samples.saturating_mul(2);
        let (canvas, diagnostics) = self.render_canvas(
            session,
            page_num,
            opts,
            format,
            bytes(out.len()),
            bytes(stride),
        )?;
        let rgb = rgb16(canvas)?;
        let (width, height) = (rgb.width, rgb.height);
        let skew = if opts.deskew {
            let gray = rgb16_into_gray16(rgb);
            let deskewed = crate::deskew::apply_into(&gray, out, stride, session.policy);
            self.canvas.rgb16.reclaim(gray);
            deskewed?
        } else {
            rgb16_rows_to_gray16(&rgb, out, stride);
            self.canvas.rgb16.reclaim(rgb);
            None
        };
        Ok(PageInfo {
            page_num,
            width,
            height,
            format,
            dpi: opts.dpi,
            diagnostics,
            skew,
        })
    }

    /// Render page `page_num` (1-based) of `session` as packed RGB, three
    /// bytes per pixel, into `out`, row `y` at `out[y * stride..]`.
    ///
    /// The pixels are those of [`render_page_rgb`](crate::render_page_rgb)
    /// at `opts.dpi / 72`.  Of `opts`, only [`dpi`](RasterOptions::dpi),
    /// [`intent`](RasterOptions::intent),
    /// [`black_point_compensation`](RasterOptions::black_point_compensation),
    /// [`preserve_black`](RasterOptions::preserve_black),
    /// [`draft_jpeg`](RasterOptions::draft_jpeg) and
    /// [`cancel`](RasterOptions::cancel) apply.
    ///
    /// # Errors
    ///
    /// As [`render_page_rgb_with`](crate::render_page_rgb_with), plus
    /// [`RasterError::InvalidOptions`] when [`deskew`](RasterOptions::deskew)
    /// is set, and the output buffer errors of
    /// [`render_gray_into`](Self::render_gray_into) with `width * 3` bytes
    /// per row.
    pub fn render_rgb_into(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        out: &mut [u8],
        stride: usize,
    ) -> Result<PageInfo, RasterError> {
        self.render_colour_into(session, page_num, opts, PixelFormat::Rgb8, out, stride)
    }

    /// Render page `page_num` (1-based) of `session` over a transparent
    /// backdrop as RGBA, four bytes per pixel with alpha not premultiplied,
    /// into `out`, row `y` at `out[y * stride..]`.
    ///
    /// The pixels are those of [`render_page_rgba`](crate::render_page_rgba)
    /// with the same `opts`, of which only [`dpi`](RasterOptions::dpi),
    /// [`intent`](RasterOptions::intent),
    /// [`black_point_compensation`](RasterOptions::black_point_compensation),
    /// [`preserve_black`](RasterOptions::preserve_black),
    /// [`draft_jpeg`](RasterOptions::draft_jpeg) and
    /// [`cancel`](RasterOptions::cancel) apply.
    ///
    /// # Errors
    ///
    /// As [`render_page_rgba`](crate::render_page_rgba), plus the output
    /// buffer errors of [`render_gray_into`](Self::render_gray_into) with
    /// `width * 4` bytes per row.
    pub fn render_rgba_into(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        out: &mut [u8],
        stride: usize,
    ) -> Result<PageInfo, RasterError> {
        self.render_colour_into(session, page_num, opts, PixelFormat::Rgba8, out, stride)
    }

    /// Render page `page_num` (1-based) of `session` over a transparent
    /// backdrop as gray and alpha, two bytes per pixel with the gray not
    /// premultiplied, into `out`, row `y` at `out[y * stride..]`.
    ///
    /// The pixels are those of
    /// [`render_page_gray_alpha`](crate::render_page_gray_alpha) with the
    /// same `opts`, of which only [`dpi`](RasterOptions::dpi),
    /// [`intent`](RasterOptions::intent),
    /// [`black_point_compensation`](RasterOptions::black_point_compensation),
    /// [`preserve_black`](RasterOptions::preserve_black),
    /// [`draft_jpeg`](RasterOptions::draft_jpeg) and
    /// [`cancel`](RasterOptions::cancel) apply.
    ///
    /// # Errors
    ///
    /// As [`render_page_rgba`](crate::render_page_rgba), plus the output
    /// buffer errors of [`render_gray_into`](Self::render_gray_into) with
    /// `width * 2` bytes per row.
    pub fn render_gray_alpha_into(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        out: &mut [u8],
        stride: usize,
    ) -> Result<PageInfo, RasterError> {
        self.render_colour_into(
            session,
            page_num,
            opts,
            PixelFormat::GrayAlpha8,
            out,
            stride,
        )
    }

    /// [`Self::render_rgb_into`], [`Self::render_rgba_into`] or
    /// [`Self::render_gray_alpha_into`], by `format`.
    fn render_colour_into(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        format: PixelFormat,
        out: &mut [u8],
        stride: usize,
    ) -> Result<PageInfo, RasterError> {
        if opts.deskew {
            return Err(RasterError::deskew_needs_gray());
        }
        let (canvas, diagnostics) =
            self.render_canvas(session, page_num, opts, format, out.len(), stride)?;
        let rgb = rgb8(canvas)?;
        match format {
            PixelFormat::Rgba8 => rgb_rows_to_rgba(&rgb, out, stride),
            PixelFormat::GrayAlpha8 => rgb_rows_to_gray_alpha(&rgb, out, stride),
            _ => rgb_rows_copy(&rgb, out, stride),
        }
        let (width, height) = (rgb.width, rgb.height);
        self.canvas.rgb.reclaim(rgb);
        Ok(PageInfo {
            page_num,
            width,
            height,
            format,
            dpi: opts.dpi,
            diagnostics,
            skew: None,
        })
    }

    /// Check an output buffer of `out_len` bytes at `stride` against the
    /// page in `format`, then render the page whole at `opts.dpi` on the
    /// canvas held by `self`, at the depth of `format`, over a transparent
    /// backdrop for a format with alpha.
    fn render_canvas(
        &mut self,
        session: &RasterSession,
        page_num: u32,
        opts: &RasterOptions,
        format: PixelFormat,
        out_len: usize,
        stride: usize,
    ) -> Result<(FinishedCanvas, PageDiagnostics), RasterError> {
        let transparent = matches!(format, PixelFormat::Rgba8 | PixelFormat::GrayAlpha8);
        let depth = format.depth();
        if opts.depth != depth {
            return Err(RasterError::InvalidOptions(
                if depth == SampleDepth::Sixteen {
                    "render_gray16_into writes 16-bit samples: render 8-bit ones with \
                     render_gray_into"
                } else {
                    "this page buffer method writes 8-bit pixels: render 16-bit gray with \
                     render_gray16_into, other 16-bit samples with render_page_canvas"
                }
                .to_owned(),
            ));
        }
        if session.output_profile.is_some() {
            return Err(RasterError::InvalidOptions(
                "a page buffer holds sRGB pixels: render the pages of a session with an \
                 output profile with render_page_canvas or render_page_bands"
                    .to_owned(),
            ));
        }
        let scale = f64::from(opts.dpi) / 72.0;
        check_scale(scale)?;
        let page_id = session.resolve_page(page_num)?;
        let geom = session.geometry_by_id(page_id)?;
        let view = page_view(
            &geom,
            (scale, scale),
            None,
            CanvasLayout::new(crate::CanvasSamples::Rgb, depth, transparent).bytes_per_px(),
            session.max_page_bytes,
        )?;
        check_output(view.width, view.height, format, out_len, stride)?;
        let mut params = RenderParams::new(scale).with_depth(depth);
        if transparent {
            params = params.with_transparent_background();
        }
        params.cancel.clone_from(&opts.cancel);
        params.intent = opts.intent;
        params.black_point_compensation = opts.black_point_compensation;
        params.preserve_black = opts.preserve_black;
        params.jpeg_draft = crate::render::jpeg_draft(opts);
        params.gray = format == PixelFormat::Gray8;
        render_page_canvas_with_geom(session, page_num, page_id, geom, &params, &mut self.canvas)
    }
}

/// The 16-bit RGB bitmap of `canvas`, rendered at 16 bits without an
/// output profile.
fn rgb16(canvas: FinishedCanvas) -> Result<Bitmap<Rgb16>, RasterError> {
    match canvas {
        FinishedCanvas::Rgb16(bitmap) => Ok(bitmap),
        FinishedCanvas::Rgb8(_) => Err(RasterError::InvalidOptions(
            "an 8-bit page where a 16-bit one was rendered".to_owned(),
        )),
        FinishedCanvas::Gray8(_) | FinishedCanvas::Gray16(_) => Err(crate::render::gray_output()),
        FinishedCanvas::Cmyk8(_) | FinishedCanvas::Cmyk16(_) => Err(crate::render::cmyk_output()),
    }
}

/// The output buffer errors of a `width × height` page in `format` written
/// to `len` bytes at `stride`.  `height ≥ 1`.
fn check_output(
    width: u32,
    height: u32,
    format: PixelFormat,
    len: usize,
    stride: usize,
) -> Result<(), RasterError> {
    let row_bytes = width as usize * format.bytes_per_pixel();
    if stride < row_bytes {
        return Err(RasterError::OutputStrideTooSmall { stride, row_bytes });
    }
    let needed = (height as usize - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes))
        .unwrap_or(usize::MAX);
    if len < needed {
        return Err(RasterError::OutputBufferTooSmall { len, needed });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_pdf::{assemble, stream};
    use crate::{BackendPolicy, SessionConfig, open_session_from_bytes};

    /// A 50 × 40 pt page painted as a page group, its graphics state
    /// setting a blend mode, then a page of the same size whose graphics
    /// state sets overprint.
    fn group_and_overprint_pages() -> Vec<u8> {
        assemble(&[
            "<</Type /Catalog /Pages 2 0 R>>",
            "<</Type /Pages /Kids [3 0 R 4 0 R] /Count 2>>",
            "<</Type /Page /Parent 2 0 R /MediaBox [0 0 50 40] /Contents 5 0 R \
             /Resources <</ExtGState <</G <</BM /Multiply>>>>>>>>",
            "<</Type /Page /Parent 2 0 R /MediaBox [0 0 50 40] /Contents 6 0 R \
             /Resources <</ExtGState <</G <</OP true /op true>>>>>>>>",
            &stream("/G gs 0 0 1 rg 5 5 20 20 re f"),
            &stream("/G gs 1 0 0 rg 5 5 20 20 re f"),
        ])
    }

    /// The alpha plane of a page group composited onto paper and the ink
    /// canvas of an overprint page are kept and reused by the next render.
    #[test]
    fn the_alpha_plane_and_the_ink_canvas_are_reused() {
        let config = SessionConfig {
            overprint: true,
            ..SessionConfig::with_policy(BackendPolicy::CpuOnly)
        };
        let session = open_session_from_bytes(group_and_overprint_pages(), &config).unwrap();
        let opts = RasterOptions::new(72.0);
        let mut out = vec![0; 50 * 40];
        let mut buffer = PageBuffer::new();
        let mut render = |buffer: &mut PageBuffer, page| {
            let info = buffer
                .render_gray_into(&session, page, &opts, &mut out, 50)
                .unwrap();
            assert_eq!(info.page_num, page);
        };

        render(&mut buffer, 1);
        assert!(buffer.canvas.rgb.alpha.capacity() >= 50 * 40);
        let alpha = buffer.canvas.rgb.alpha.as_ptr();
        render(&mut buffer, 1);
        assert_eq!(
            buffer.canvas.rgb.alpha.as_ptr(),
            alpha,
            "alpha plane reused"
        );

        render(&mut buffer, 2);
        assert!(buffer.canvas.ink.data.capacity() >= 50 * 40 * 8);
        let ink = buffer.canvas.ink.data.as_ptr();
        render(&mut buffer, 2);
        assert_eq!(buffer.canvas.ink.data.as_ptr(), ink, "ink canvas reused");
        assert_eq!(buffer.canvas.rgb.alpha.as_ptr(), alpha, "alpha plane kept");
    }

    /// A cancelled render keeps the canvas, and the next render paints it
    /// anew: its pixels are those of a render on a fresh buffer.
    #[test]
    fn a_failed_render_keeps_the_canvas() {
        let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
        let session = open_session_from_bytes(group_and_overprint_pages(), &config).unwrap();
        let opts = RasterOptions::new(72.0);
        let render = |buffer: &mut PageBuffer, opts: &RasterOptions, out: &mut [u8]| {
            buffer
                .render_rgba_into(&session, 1, opts, out, 50 * 4)
                .map(|info| (info.width, info.height))
        };
        let mut want = vec![0; 50 * 40 * 4];
        assert_eq!(
            render(&mut PageBuffer::new(), &opts, &mut want).unwrap(),
            (50, 40)
        );

        let mut buffer = PageBuffer::new();
        let mut out = vec![0; 50 * 40 * 4];
        assert_eq!(render(&mut buffer, &opts, &mut out).unwrap(), (50, 40));
        let canvas = buffer.canvas.rgb.data.as_ptr();
        let cancel = crate::CancelToken::new();
        cancel.cancel();
        let cancelled = RasterOptions {
            cancel: Some(cancel),
            ..RasterOptions::new(72.0)
        };
        assert!(matches!(
            render(&mut buffer, &cancelled, &mut out),
            Err(RasterError::Cancelled)
        ));
        assert!(buffer.canvas.rgb.data.capacity() >= 50 * 40 * 3);
        assert_eq!(buffer.canvas.rgb.data.as_ptr(), canvas, "canvas kept");

        out.fill(7);
        assert_eq!(render(&mut buffer, &opts, &mut out).unwrap(), (50, 40));
        assert_eq!(buffer.canvas.rgb.data.as_ptr(), canvas, "canvas reused");
        assert_eq!(out, want);
    }

    /// A gray and alpha page rendered into a padded buffer holds the
    /// samples of the owned-buffer render, row by row.
    #[test]
    fn gray_alpha_into_matches_the_owned_render() {
        let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
        let session = open_session_from_bytes(group_and_overprint_pages(), &config).unwrap();
        let opts = RasterOptions::new(72.0);
        let want = crate::render_page_gray_alpha(&session, 1, &opts).unwrap();
        let crate::Pixels::U8(want) = want.pixels else {
            panic!("an 8-bit page");
        };
        let stride = 50 * 2 + 3;
        let mut out = vec![0; stride * 40];
        let info = PageBuffer::new()
            .render_gray_alpha_into(&session, 1, &opts, &mut out, stride)
            .unwrap();
        assert_eq!(info.format, PixelFormat::GrayAlpha8);
        for (row, want) in out.chunks(stride).zip(want.chunks(50 * 2)) {
            assert_eq!(&row[..50 * 2], want);
        }
    }

    /// A 400 × 300 pt page of lines of bars tilted by 2°, which deskew
    /// corrects.
    fn skewed_page() -> Vec<u8> {
        use std::fmt::Write as _;
        let mut content = String::from("q 0.99939 0.03490 -0.03490 0.99939 0 0 cm 0 g\n");
        for i in 0..20 {
            writeln!(content, "40 {} 320 5 re f", 30 + i * 11).expect("write to a String");
        }
        content.push('Q');
        assemble(&[
            "<</Type /Catalog /Pages 2 0 R>>",
            "<</Type /Pages /Kids [3 0 R] /Count 1>>",
            "<</Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 4 0 R>>",
            &stream(&content),
        ])
    }

    /// A 16-bit gray page, deskewed or not, rendered twice into one buffer
    /// at a padded stride, holds the samples of the owned 16-bit render
    /// both times, reuses the 16-bit canvas and leaves the padding alone.
    #[test]
    fn gray16_into_matches_the_owned_render() {
        const PAD: u16 = 0xA5A5;
        let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
        let session = open_session_from_bytes(skewed_page(), &config).unwrap();
        let mut buffer = PageBuffer::new();
        for deskew in [false, true] {
            let opts = RasterOptions {
                depth: color::SampleDepth::Sixteen,
                deskew,
                ..RasterOptions::new(72.0)
            };
            let want = crate::render_page_gray(&session, 1, &opts).unwrap();
            let crate::Pixels::U16(want_px) = &want.pixels else {
                panic!("a 16-bit page");
            };
            assert_eq!(want.skew.is_some(), deskew, "deskew {deskew}");
            let (w, h) = (want.width as usize, want.height as usize);
            let stride = w + 3;
            let mut canvas = None;
            for pass in 0..2 {
                let mut out = vec![PAD; stride * h];
                let info = buffer
                    .render_gray16_into(&session, 1, &opts, &mut out, stride)
                    .unwrap();
                assert_eq!(info.format, PixelFormat::Gray16);
                assert_eq!((info.width, info.height), (want.width, want.height));
                assert_eq!(info.skew, want.skew, "deskew {deskew}, pass {pass}");
                for (row, want) in out.chunks(stride).zip(want_px.chunks(w)) {
                    assert_eq!(&row[..w], want, "deskew {deskew}, pass {pass}");
                    assert!(row[w..].iter().all(|&s| s == PAD), "padding written");
                }
                let data = buffer.canvas.rgb16.data.as_ptr();
                assert!(buffer.canvas.rgb16.data.capacity() >= w * h * 3);
                if let Some(first) = canvas.replace(data) {
                    assert_eq!(data, first, "deskew {deskew}: 16-bit canvas reused");
                }
            }
        }
    }

    /// Each depth has its own method: an 8-bit method refuses 16-bit
    /// options and the 16-bit method 8-bit ones, before drawing.
    #[test]
    fn a_method_refuses_the_other_depth() {
        let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
        let session = open_session_from_bytes(skewed_page(), &config).unwrap();
        let eight = RasterOptions::new(72.0);
        let sixteen = RasterOptions {
            depth: color::SampleDepth::Sixteen,
            ..RasterOptions::new(72.0)
        };
        let mut buffer = PageBuffer::new();
        let mut wide = vec![7u16; 400 * 300];
        let refused = buffer.render_gray16_into(&session, 1, &eight, &mut wide, 400);
        assert!(
            matches!(&refused, Err(RasterError::InvalidOptions(m)) if m.contains("render_gray_into")),
            "{refused:?}"
        );
        assert!(wide.iter().all(|&s| s == 7), "out untouched");
        let mut out = vec![0u8; 400 * 300 * 4];
        let refused = buffer.render_gray_into(&session, 1, &sixteen, &mut out, 400);
        assert!(
            matches!(&refused, Err(RasterError::InvalidOptions(m)) if m.contains("render_gray16_into")),
            "{refused:?}"
        );
        assert!(matches!(
            buffer.render_rgba_into(&session, 1, &sixteen, &mut out, 1600),
            Err(RasterError::InvalidOptions(_))
        ));
    }

    /// The output buffer errors of the 16-bit method count bytes: a stride
    /// of `width - 1` samples and a buffer one sample short.
    #[test]
    fn gray16_output_errors_count_bytes() {
        let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
        let session = open_session_from_bytes(skewed_page(), &config).unwrap();
        let opts = RasterOptions {
            depth: color::SampleDepth::Sixteen,
            ..RasterOptions::new(72.0)
        };
        let mut buffer = PageBuffer::new();
        let mut out = vec![0u16; 400 * 300];
        assert!(matches!(
            buffer.render_gray16_into(&session, 1, &opts, &mut out, 399),
            Err(RasterError::OutputStrideTooSmall {
                stride: 798,
                row_bytes: 800
            })
        ));
        assert!(matches!(
            buffer.render_gray16_into(&session, 1, &opts, &mut out[1..], 400),
            Err(RasterError::OutputBufferTooSmall {
                len: 239_998,
                needed: 240_000
            })
        ));
    }

    #[test]
    fn output_checks() {
        let gray = PixelFormat::Gray8;
        assert!(check_output(10, 3, gray, 30, 10).is_ok());
        assert!(
            check_output(10, 3, gray, 32, 11).is_ok(),
            "last row unpadded"
        );
        assert!(matches!(
            check_output(10, 3, gray, 31, 11),
            Err(RasterError::OutputBufferTooSmall {
                len: 31,
                needed: 32
            })
        ));
        assert!(matches!(
            check_output(10, 3, PixelFormat::Rgba8, 1000, 39),
            Err(RasterError::OutputStrideTooSmall {
                stride: 39,
                row_bytes: 40
            })
        ));
        assert!(matches!(
            check_output(1, 3, gray, usize::MAX - 1, usize::MAX),
            Err(RasterError::OutputBufferTooSmall {
                needed: usize::MAX,
                ..
            })
        ));
    }
}
