//! Rendering one page of a [`RasterSession`] to an RGB bitmap.

use std::mem::DropGuard;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use color::{Rgb8, SampleDepth};
use pdf_interp::renderer::{CanvasBuffers, DevicePage, FinishedCanvas};
use raster::Bitmap;

use crate::decoders::{lend_decoders, reclaim_decoders};
use crate::gray::{rgb_into_gray, rgb16_into_gray16};
use crate::page::gray_alpha_rendered_page;
use crate::{
    BudgetExceeded, RasterError, RasterOptions, RasterSession, RenderParams, RenderRegion,
    RenderedPage,
};

/// Render one whole page to an RGB bitmap at `scale` device pixels per point.
///
/// Equivalent to [`render_page_rgb_with`] with [`RenderParams::new(scale)`](RenderParams::new).
/// `scale` is `dpi / 72.0`; for different horizontal and vertical
/// resolutions use [`RenderParams::new_xy`].
///
/// # Errors
///
/// As [`render_page_rgb_with`].
pub fn render_page_rgb(
    session: &RasterSession,
    page_num: u32,
    scale: f64,
) -> Result<Bitmap<Rgb8>, RasterError> {
    render_page_rgb_with(session, page_num, &RenderParams::new(scale))
}

/// Render page `page_num` (1-based) to an RGB bitmap as `params` describes:
/// the whole page or a [`RenderRegion`] of it, with an optional backend
/// override and [`CancelToken`](crate::CancelToken).
///
/// GPU image decoders are initialised lazily per calling thread on first use
/// and reused across pages — safe to call from multiple rayon threads
/// concurrently.  The bitmap is the region's size when a region is given and
/// the page's ([`PageGeometry::size_px`](crate::PageGeometry::size_px))
/// otherwise.
///
/// # Errors
///
/// - [`RasterError::InvalidOptions`] if a scale is ≤ 0 or non-finite, or the
///   region is empty or extends past the page.
/// - [`RasterError::Cancelled`] if the cancel token is raised before or
///   during the render.
/// - [`RasterError::BackendUnavailable`] if a forced backend fails to init on
///   this thread.
/// - [`RasterError::InvalidPageGeometry`] / [`RasterError::PageDegenerate`] /
///   [`RasterError::PageTooLarge`] / [`RasterError::PageExceedsCeiling`] /
///   [`RasterError::PageAllocationFailed`] / [`RasterError::PageOutOfRange`] /
///   [`RasterError::Pdf`] as documented on the error variants; the size
///   limits apply to the drawn region.
pub fn render_page_rgb_with(
    session: &RasterSession,
    page_num: u32,
    params: &RenderParams,
) -> Result<Bitmap<Rgb8>, RasterError> {
    render_page_rgb_with_diagnostics(session, page_num, params).map(|(bmp, _)| bmp)
}

/// [`render_page_rgb_with`], also returning the [`PageDiagnostics`] the
/// render collected.
///
/// [`PageDiagnostics`]: crate::PageDiagnostics
///
/// # Errors
///
/// As [`render_page_rgb_with`], and [`RasterError::InvalidOptions`] for
/// [`RenderParams::depth`] 16, which [`render_page_canvas`] renders.
pub fn render_page_rgb_with_diagnostics(
    session: &RasterSession,
    page_num: u32,
    params: &RenderParams,
) -> Result<(Bitmap<Rgb8>, crate::PageDiagnostics), RasterError> {
    if params.depth != SampleDepth::Eight {
        return Err(RasterError::InvalidOptions(
            "render_page_rgb returns 8-bit RGB: render 16-bit samples with render_page_canvas"
                .to_owned(),
        ));
    }
    let (canvas, diag) = render_page_canvas_with_diagnostics(session, page_num, params)?;
    Ok((rgb8(canvas)?, diag))
}

/// Render page `page_num` (1-based) as `params` describes, at the depth of
/// [`RenderParams::depth`]: [`FinishedCanvas::Rgb8`] at 8 bits, the bitmap
/// [`render_page_rgb_with`] returns, and [`FinishedCanvas::Rgb16`] at 16.
///
/// # Errors
///
/// As [`render_page_rgb_with`].
pub fn render_page_canvas(
    session: &RasterSession,
    page_num: u32,
    params: &RenderParams,
) -> Result<FinishedCanvas, RasterError> {
    render_page_canvas_with_diagnostics(session, page_num, params).map(|(canvas, _)| canvas)
}

/// [`render_page_canvas`], also returning the [`PageDiagnostics`] the
/// render collected.
///
/// [`PageDiagnostics`]: crate::PageDiagnostics
///
/// # Errors
///
/// As [`render_page_canvas`].
pub fn render_page_canvas_with_diagnostics(
    session: &RasterSession,
    page_num: u32,
    params: &RenderParams,
) -> Result<(FinishedCanvas, crate::PageDiagnostics), RasterError> {
    let page_id = session.resolve_page(page_num)?;
    let geom = session.geometry_by_id(page_id)?;
    render_page_canvas_with_geom(
        session,
        page_num,
        page_id,
        geom,
        params,
        &mut CanvasBuffers::default(),
    )
}

/// The 8-bit bitmap of `canvas`, rendered at 8 bits.
///
/// # Errors
///
/// [`RasterError::InvalidOptions`] for a 16-bit bitmap: the renderer
/// returns a bitmap of the depth it is asked for, so only a caller that
/// asked for 16 bits receives one; and for a gray bitmap, which a gray
/// output profile converts every page to.
pub(crate) fn rgb8(canvas: FinishedCanvas) -> Result<Bitmap<Rgb8>, RasterError> {
    match canvas {
        FinishedCanvas::Rgb8(bitmap) => Ok(bitmap),
        FinishedCanvas::Rgb16(_) => Err(RasterError::InvalidOptions(
            "a 16-bit page where an 8-bit one was rendered".to_owned(),
        )),
        FinishedCanvas::Gray8(_) | FinishedCanvas::Gray16(_) => Err(gray_output()),
        FinishedCanvas::Cmyk8(_) | FinishedCanvas::Cmyk16(_) => Err(cmyk_output()),
    }
}

/// The refusal of an RGB or gray result for a page rendered as CMYK.
pub(crate) fn cmyk_output() -> RasterError {
    RasterError::InvalidOptions(
        "the page is rendered as CMYK: render it with render_page_canvas or render_page_bands"
            .to_owned(),
    )
}

/// The refusal of an RGB result for a page a gray output profile converts
/// to gray.
pub(crate) fn gray_output() -> RasterError {
    RasterError::InvalidOptions(
        "the session's output profile is gray, so its pages are gray: render them with \
         render_page_canvas, render_page_bands or render_page_gray, or over a transparent \
         backdrop render_page_gray_alpha"
            .to_owned(),
    )
}

/// The refusal of a gray page in a session whose output profile is RGB.
fn reject_rgb_profile(session: &RasterSession) -> Result<(), RasterError> {
    let rgb_profile = session
        .output_profile
        .as_ref()
        .is_some_and(|p| p.space() == pdf_interp::OutputSpace::Rgb);
    if rgb_profile {
        return Err(RasterError::gray_page_of_rgb_profile());
    }
    Ok(())
}

/// Render page `page_num` (1-based) of `session` to the grayscale
/// [`RenderedPage`] that [`raster_pdf`](crate::raster_pdf) yields for it.
///
/// Of `opts`, only the per-page fields apply: [`dpi`](RasterOptions::dpi),
/// [`depth`](RasterOptions::depth), [`deskew`](RasterOptions::deskew),
/// [`intent`](RasterOptions::intent),
/// [`black_point_compensation`](RasterOptions::black_point_compensation),
/// [`preserve_black`](RasterOptions::preserve_black),
/// [`draft_jpeg`](RasterOptions::draft_jpeg) and
/// [`cancel`](RasterOptions::cancel);
/// [`transparent_background`](RasterOptions::transparent_background) is
/// [`render_page_rgba`]'s.
/// The page selection fields are the caller's, and the fields mirrored on
/// [`SessionConfig`](crate::SessionConfig) were fixed when `session` was
/// opened.
///
/// # Errors
///
/// As [`render_page_rgb_with`], plus [`RasterError::Deskew`] when deskew
/// is asked of a page larger than
/// [`DESKEW_MAX_SIDE`](crate::deskew::DESKEW_MAX_SIDE) and
/// [`RasterError::BackendUnavailable`] when the GPU rotation of
/// [`BackendPolicy::ForceCuda`](crate::BackendPolicy::ForceCuda) fails (see
/// [`deskew::apply`](crate::deskew::apply)).
pub fn render_page_gray(
    session: &RasterSession,
    page_num: u32,
    opts: &RasterOptions,
) -> Result<RenderedPage, RasterError> {
    reject_rgb_profile(session)?;
    let dpi = opts.dpi;
    let page_id = session.resolve_page(page_num)?;
    let geom = session.geometry_by_id(page_id)?;
    let mut params = RenderParams::new(f64::from(dpi) / 72.0)
        .with_depth(opts.depth)
        .with_gray();
    params.cancel.clone_from(&opts.cancel);
    params.intent = opts.intent;
    params.black_point_compensation = opts.black_point_compensation;
    params.preserve_black = opts.preserve_black;
    params.jpeg_draft = jpeg_draft(opts);
    let (canvas, diagnostics) = render_page_canvas_with_geom(
        session,
        page_num,
        page_id,
        geom,
        &params,
        &mut CanvasBuffers::default(),
    )?;
    let gray = match canvas {
        FinishedCanvas::Rgb8(rgb) => GrayCanvas::Eight(rgb_into_gray(rgb)),
        FinishedCanvas::Gray8(gray) => GrayCanvas::Eight(gray),
        FinishedCanvas::Rgb16(rgb) => GrayCanvas::Sixteen(rgb16_into_gray16(rgb)),
        FinishedCanvas::Gray16(gray) => GrayCanvas::Sixteen(gray),
        FinishedCanvas::Cmyk8(_) | FinishedCanvas::Cmyk16(_) => return Err(cmyk_output()),
    };
    Ok(match gray {
        GrayCanvas::Eight(mut gray) => {
            let skew = deskewed(&mut gray, opts.deskew, session.policy)?;
            let page = crate::page::gray8_into_rendered_page(gray, page_num, dpi, diagnostics);
            RenderedPage { skew, ..page }
        }
        GrayCanvas::Sixteen(mut gray) => {
            let skew = deskewed(&mut gray, opts.deskew, session.policy)?;
            let page = crate::page::gray16_into_rendered_page(gray, page_num, dpi, diagnostics);
            RenderedPage { skew, ..page }
        }
    })
}

/// The JPEG draft of a page rendered under `opts`
/// ([`RasterOptions::draft_jpeg`]).
pub(crate) const fn jpeg_draft(opts: &RasterOptions) -> crate::JpegDraft {
    if opts.draft_jpeg {
        crate::JpegDraft::Scaled
    } else {
        crate::JpegDraft::Exact
    }
}

/// A gray page at the depth it was rendered at.
enum GrayCanvas {
    Eight(Bitmap<color::Gray8>),
    Sixteen(Bitmap<color::Gray16>),
}

/// Deskew `gray` under `policy` when `deskew`; the skew measured.
fn deskewed<P: crate::deskew::DeskewPixel>(
    gray: &mut Bitmap<P>,
    deskew: bool,
    policy: crate::BackendPolicy,
) -> Result<Option<crate::deskew::Skew>, RasterError> {
    if !deskew {
        return Ok(None);
    }
    Ok(crate::deskew::apply(gray, policy)?)
}

/// Render page `page_num` (1-based) of `session` over a transparent
/// backdrop to an RGBA [`RenderedPage`].
///
/// The page is the one [`raster_pdf`](crate::raster_pdf) yields when
/// [`RasterOptions::transparent_background`] is set:
/// [`PixelFormat::Rgba8`](crate::PixelFormat::Rgba8), alpha not
/// premultiplied, or [`PixelFormat::Rgba16`](crate::PixelFormat::Rgba16)
/// at [`RasterOptions::depth`] 16.
///
/// Of `opts`, only the per-page fields apply: [`dpi`](RasterOptions::dpi),
/// [`depth`](RasterOptions::depth), [`intent`](RasterOptions::intent),
/// [`black_point_compensation`](RasterOptions::black_point_compensation),
/// [`preserve_black`](RasterOptions::preserve_black),
/// [`draft_jpeg`](RasterOptions::draft_jpeg) and
/// [`cancel`](RasterOptions::cancel); [`deskew`](RasterOptions::deskew) is
/// refused.
///
/// # Errors
///
/// As [`render_page_rgb_with`], plus [`RasterError::InvalidOptions`] when
/// [`deskew`](RasterOptions::deskew) is set: deskew operates on gray pages.
pub fn render_page_rgba(
    session: &RasterSession,
    page_num: u32,
    opts: &RasterOptions,
) -> Result<RenderedPage, RasterError> {
    let dpi = opts.dpi;
    let (canvas, diagnostics) = render_transparent(session, page_num, opts)?;
    Ok(match canvas {
        FinishedCanvas::Rgb8(rgb) => {
            crate::page::rgb8_to_rgba_rendered_page(&rgb, page_num, dpi, diagnostics)
        }
        FinishedCanvas::Rgb16(rgb) => {
            crate::page::rgb16_to_rgba16_rendered_page(&rgb, page_num, dpi, diagnostics)
        }
        FinishedCanvas::Gray8(_) | FinishedCanvas::Gray16(_) => return Err(gray_output()),
        FinishedCanvas::Cmyk8(_) | FinishedCanvas::Cmyk16(_) => return Err(cmyk_output()),
    })
}

/// Render page `page_num` (1-based) of `session` over a transparent
/// backdrop to a gray and alpha [`RenderedPage`].
///
/// The page is the one [`raster_pdf`](crate::raster_pdf) yields when
/// [`RasterOptions::transparent_background`] and
/// [`RasterOptions::gray_alpha`] are set:
/// [`PixelFormat::GrayAlpha8`](crate::PixelFormat::GrayAlpha8), or
/// [`PixelFormat::GrayAlpha16`](crate::PixelFormat::GrayAlpha16) at
/// [`RasterOptions::depth`] 16.  Its gray is that of [`rgb_to_gray`]
/// (or [`rgb16_to_gray16`](crate::rgb16_to_gray16)) of the colour of
/// [`render_page_rgba`]'s page, or the device value of the session's gray
/// output profile; its alpha is that page's, the gray not premultiplied
/// by it.  Where the alpha is 255 the gray is [`render_page_gray`]'s.
///
/// Of `opts`, the fields that apply are [`render_page_rgba`]'s.
///
/// [`rgb_to_gray`]: crate::rgb_to_gray
///
/// # Errors
///
/// As [`render_page_rgba`], and [`RasterError::InvalidOptions`] when the
/// session's output profile is RGB.
pub fn render_page_gray_alpha(
    session: &RasterSession,
    page_num: u32,
    opts: &RasterOptions,
) -> Result<RenderedPage, RasterError> {
    reject_rgb_profile(session)?;
    let dpi = opts.dpi;
    let (canvas, diagnostics) = render_transparent(session, page_num, opts)?;
    Ok(match canvas {
        FinishedCanvas::Rgb8(rgb) => {
            gray_alpha_rendered_page(&rgb_into_gray(rgb), page_num, dpi, diagnostics)
        }
        FinishedCanvas::Gray8(gray) => gray_alpha_rendered_page(&gray, page_num, dpi, diagnostics),
        FinishedCanvas::Rgb16(rgb) => {
            gray_alpha_rendered_page(&rgb16_into_gray16(rgb), page_num, dpi, diagnostics)
        }
        FinishedCanvas::Gray16(gray) => gray_alpha_rendered_page(&gray, page_num, dpi, diagnostics),
        FinishedCanvas::Cmyk8(_) | FinishedCanvas::Cmyk16(_) => return Err(cmyk_output()),
    })
}

/// The canvas of page `page_num` of `session` rendered over a transparent
/// backdrop under the per-page fields of `opts`, and its diagnostics.
///
/// # Errors
///
/// As [`render_page_rgb_with`], plus [`RasterError::InvalidOptions`] when
/// [`deskew`](RasterOptions::deskew) is set: deskew operates on opaque
/// gray pages.
fn render_transparent(
    session: &RasterSession,
    page_num: u32,
    opts: &RasterOptions,
) -> Result<(FinishedCanvas, crate::PageDiagnostics), RasterError> {
    if opts.deskew {
        return Err(RasterError::deskew_needs_gray());
    }
    let page_id = session.resolve_page(page_num)?;
    let geom = session.geometry_by_id(page_id)?;
    let mut params = RenderParams::new(f64::from(opts.dpi) / 72.0)
        .with_transparent_background()
        .with_depth(opts.depth);
    params.cancel.clone_from(&opts.cancel);
    params.intent = opts.intent;
    params.black_point_compensation = opts.black_point_compensation;
    params.preserve_black = opts.preserve_black;
    params.jpeg_draft = jpeg_draft(opts);
    render_page_canvas_with_geom(
        session,
        page_num,
        page_id,
        geom,
        &params,
        &mut CanvasBuffers::default(),
    )
}

/// Render page `page_num` (1-based) of `session` to the CMYK
/// [`RenderedPage`] that [`raster_pdf`](crate::raster_pdf) yields for it
/// under [`ColorModel::Cmyk`](crate::ColorModel::Cmyk):
/// [`PixelFormat::Cmyk8`](crate::PixelFormat::Cmyk8), or
/// [`PixelFormat::Cmyk16`](crate::PixelFormat::Cmyk16) at
/// [`RasterOptions::depth`] 16.
///
/// Of `opts`, only [`dpi`](RasterOptions::dpi),
/// [`depth`](RasterOptions::depth), [`intent`](RasterOptions::intent),
/// [`black_point_compensation`](RasterOptions::black_point_compensation),
/// [`preserve_black`](RasterOptions::preserve_black),
/// [`draft_jpeg`](RasterOptions::draft_jpeg) and
/// [`cancel`](RasterOptions::cancel) apply.
///
/// # Errors
///
/// As [`render_page_rgb_with`], plus [`RasterError::InvalidOptions`] when
/// [`deskew`](RasterOptions::deskew) or
/// [`transparent_background`](RasterOptions::transparent_background) is
/// set, and when the session's output profile is not CMYK.
pub fn render_page_cmyk(
    session: &RasterSession,
    page_num: u32,
    opts: &RasterOptions,
) -> Result<RenderedPage, RasterError> {
    if opts.deskew {
        return Err(RasterError::deskew_needs_gray());
    }
    let dpi = opts.dpi;
    let page_id = session.resolve_page(page_num)?;
    let geom = session.geometry_by_id(page_id)?;
    let mut params = RenderParams::new(f64::from(dpi) / 72.0)
        .with_cmyk()
        .with_depth(opts.depth);
    params.transparent_background = opts.transparent_background;
    params.cancel.clone_from(&opts.cancel);
    params.intent = opts.intent;
    params.black_point_compensation = opts.black_point_compensation;
    params.preserve_black = opts.preserve_black;
    params.jpeg_draft = jpeg_draft(opts);
    let (canvas, diagnostics) = render_page_canvas_with_geom(
        session,
        page_num,
        page_id,
        geom,
        &params,
        &mut CanvasBuffers::default(),
    )?;
    match canvas {
        FinishedCanvas::Cmyk8(cmyk) => Ok(crate::page::cmyk8_rendered_page(
            &cmyk,
            page_num,
            dpi,
            diagnostics,
        )),
        FinishedCanvas::Cmyk16(cmyk) => Ok(crate::page::cmyk16_rendered_page(
            &cmyk,
            page_num,
            dpi,
            diagnostics,
        )),
        other => Err(RasterError::InvalidOptions(format!(
            "a CMYK render finished as {other:?}: the renderer finishes a CMYK request as CMYK"
        ))),
    }
}

/// The view a render of `geom` at `scales` (horizontal, vertical) draws: the
/// whole page, or `region` of it.  The page's sides are held to
/// [`MAX_PX_SIDE`](crate::MAX_PX_SIDE), and the bitmap drawn, of
/// `bytes_per_px` bytes per pixel, to `max_bytes`.
pub(crate) fn page_view(
    geom: &pdf_interp::PageGeometry,
    scales: (f64, f64),
    region: Option<RenderRegion>,
    bytes_per_px: u32,
    max_bytes: u64,
) -> Result<pdf_interp::renderer::PageView, RasterError> {
    let whole = pdf_interp::renderer::PageView::whole(geom, scales);
    let (w_px, h_px) = (whole.page_width, whole.page_height);
    if w_px == 0 || h_px == 0 {
        return Err(RasterError::PageDegenerate {
            width: w_px,
            height: h_px,
        });
    }
    // The side ceiling applies to the page whatever is drawn of it: a
    // region's coordinates are page coordinates.  Checked before the
    // bitmap is allocated, never after.
    crate::page::check_sides(w_px, h_px)?;
    let Some(r) = region else {
        crate::page::validate_page_bytes(w_px, h_px, bytes_per_px, max_bytes)?;
        return Ok(whole);
    };
    if r.width == 0 || r.height == 0 {
        return Err(RasterError::InvalidOptions(format!(
            "render region {}×{} is empty",
            r.width, r.height
        )));
    }
    if u64::from(r.x) + u64::from(r.width) > u64::from(w_px)
        || u64::from(r.y) + u64::from(r.height) > u64::from(h_px)
    {
        return Err(RasterError::InvalidOptions(format!(
            "render region {}×{} at ({}, {}) extends past the {w_px}×{h_px} page",
            r.width, r.height, r.x, r.y
        )));
    }
    crate::page::validate_page_bytes(r.width, r.height, bytes_per_px, max_bytes)?;
    Ok(whole.window(r.x, r.y, r.width, r.height))
}

/// [`RasterError::InvalidOptions`] unless `scale` is a positive finite
/// number.
pub(crate) fn check_scale(scale: f64) -> Result<(), RasterError> {
    if scale.is_finite() && scale > 0.0 {
        Ok(())
    } else {
        Err(RasterError::InvalidOptions(format!(
            "scale must be a positive finite number, got {scale}"
        )))
    }
}

/// The group page `page_id` is painted as: always one over a
/// `transparent` backdrop, so that the page's alpha is kept.
fn page_group(
    doc: &pdf::Document,
    page_id: pdf::ObjectId,
    transparent: bool,
) -> Option<pdf_interp::resources::TransparencyGroupParams> {
    if transparent {
        Some(pdf_interp::transparent_page_group(doc, page_id))
    } else {
        pdf_interp::page_group(doc, page_id)
    }
}

/// The error of a page bitmap the allocator refused.
pub(crate) const fn allocation_failed(e: raster::BitmapAllocError) -> RasterError {
    RasterError::PageAllocationFailed {
        width: e.width,
        height: e.height,
    }
}

/// Inner implementation shared by every page render entry point.  The
/// page's canvas is built in `buffers`
/// ([`PageRenderer::try_with_page_group_in`]), and `buffers` is left
/// holding the storage the returned bitmap does not.
///
/// [`PageRenderer::try_with_page_group_in`]: pdf_interp::renderer::PageRenderer::try_with_page_group_in
///
/// `params.policy` overrides `session.policy` for GPU decoder selection only.
/// All other session state (CUDA context, Vulkan backend, VA-API queue) is unaffected.
pub(crate) fn render_page_canvas_with_geom(
    session: &RasterSession,
    page_num: u32,
    page_id: pdf::ObjectId,
    geom: pdf_interp::PageGeometry,
    params: &RenderParams,
    buffers: &mut CanvasBuffers,
) -> Result<(FinishedCanvas, pdf_interp::renderer::PageDiagnostics), RasterError> {
    with_page_job(session, (page_num, page_id), &geom, params, |job, page| {
        render_job(job, page, buffers)
    })
}

/// What [`with_page_job`] found about a page besides its job.
pub(crate) struct PageFindings {
    /// The page's unsupported features, already warned about.
    unsupported_features: Vec<pdf_interp::UnsupportedFeature>,
    /// The page's content streams that failed to decode.
    content_failures: Vec<pdf::ContentFailure>,
}

/// `f` applied to the job of drawing page `page` (number and id) of
/// geometry `geom` as `params` asks, after the checks every render makes.
///
/// # Errors
///
/// As [`begin`], [`page_view`], [`page_content`] and [`PageJob::new`], or
/// `f`'s error.
pub(crate) fn with_page_job<R>(
    session: &RasterSession,
    (page_num, page_id): (u32, pdf::ObjectId),
    geom: &pdf_interp::PageGeometry,
    params: &RenderParams,
    f: impl FnOnce(&PageJob<'_>, PageFindings) -> Result<R, RasterError>,
) -> Result<R, RasterError> {
    let effective_policy = begin(session, params)?;
    let doc = &session.doc;
    let view = page_view(
        geom,
        (params.scale_x, params.scale_y),
        params.region,
        page_layout(session, page_id, params)?.bytes_per_px(),
        session.max_page_bytes,
    )?;
    let unsupported_features = pdf_interp::page_unsupported_features(doc, page_id);
    warn_unsupported(session, page_num, &unsupported_features);
    let content = page_content(session, page_id)?;

    // The view carries the full-precision scales that also sized the page,
    // so the CTM's translation terms are consistent with the bitmap extent.
    let job = PageJob::new(
        session,
        page_num,
        page_id,
        &view,
        &content.bytes,
        params,
        effective_policy,
    )?;
    f(
        &job,
        PageFindings {
            unsupported_features,
            content_failures: content.failures,
        },
    )
}

/// Render `job`, with what [`with_page_job`] found about its page, as
/// [`render_page_canvas_with_geom`] does.
fn render_job(
    job: &PageJob<'_>,
    page: PageFindings,
    buffers: &mut CanvasBuffers,
) -> Result<(FinishedCanvas, pdf_interp::renderer::PageDiagnostics), RasterError> {
    #[cfg(device_pages)]
    let (renderer, device_page) = crate::device_pages::render(job, buffers)?;
    #[cfg(not(device_pages))]
    let (renderer, device_page) = (job.run(buffers)?, DevicePage::NotOffered);
    finish_job(job, page, renderer, device_page, buffers)
}

/// Render `job`, with what [`with_page_job`] found about its page, on one
/// of the session's GPU page devices ([`crate::device_pages::offer`]):
/// the page as [`render_page_canvas_with_geom`] returns it, or, when no
/// device renders it, how the device was used, nothing having been
/// rendered.
///
/// # Errors
///
/// As [`render_page_canvas_with_geom`].
#[cfg(device_pages)]
pub(crate) fn render_job_on_device(
    job: &PageJob<'_>,
    page: PageFindings,
    buffers: &mut CanvasBuffers,
) -> Result<Result<(FinishedCanvas, pdf_interp::renderer::PageDiagnostics), DevicePage>, RasterError>
{
    match crate::device_pages::offer(job, buffers)? {
        crate::device_pages::Offer::Done(renderer, device_page) => {
            finish_job(job, page, renderer, device_page, buffers).map(Ok)
        }
        crate::device_pages::Offer::Declined(cpu, device_page) => {
            *buffers = cpu.into_buffers();
            Ok(Err(device_page))
        }
    }
}

/// The page `renderer` executed for `job`, with what [`with_page_job`]
/// found about it and how the device was used, `device_page`, checked,
/// finished and converted as [`render_page_canvas_with_geom`] returns it.
fn finish_job(
    job: &PageJob<'_>,
    page: PageFindings,
    renderer: pdf_interp::renderer::PageRenderer<'_>,
    device_page: DevicePage,
    buffers: &mut CanvasBuffers,
) -> Result<(FinishedCanvas, pdf_interp::renderer::PageDiagnostics), RasterError> {
    let PageFindings {
        unsupported_features,
        content_failures,
    } = page;
    let (session, params) = (job.session, job.params);
    let (page_num, page_id) = (job.page_num, job.page_id);
    let renderer = checked(renderer, buffers, |renderer| {
        // A budget breach takes precedence over image failures: the page may
        // not have finished rendering at all.
        check_aborted(renderer)?;
        log_failures(page_num, &content_failures);
        renderer.record_content_failures(content_failures);
        check_strict(session, renderer)
    })?;
    log_failures(page_num, renderer.image_failures());
    log_failures(page_num, renderer.shading_failures());

    let (mut bitmap, mut diag, spare) = renderer
        .try_finish_keeping(params.transparent_background)
        .map_err(allocation_failed)?;
    *buffers = spare;
    crate::output::warn_group_spaces(session, page_num, diag.approximated_group_spaces);
    if job.gray {
        crate::gray::reduce_to_gray(&mut bitmap, job.space());
    }
    let (bitmap, output_intent) = crate::output::convert(
        session,
        params,
        (page_num, page_id),
        (bitmap, diag.content_intents, job.space()),
        buffers,
    )?;
    diag.output_intent = output_intent;
    diag.form_type = session.form_type;
    diag.unsupported_features = unsupported_features;
    diag.device_page = device_page;
    Ok((bitmap, diag))
}

/// `renderer` when `check` passes it; otherwise its storage returns to
/// `buffers` for the next render and the error is returned.
pub(crate) fn checked<'a>(
    mut renderer: pdf_interp::renderer::PageRenderer<'a>,
    buffers: &mut CanvasBuffers,
    check: impl FnOnce(&mut pdf_interp::renderer::PageRenderer<'a>) -> Result<(), RasterError>,
) -> Result<pdf_interp::renderer::PageRenderer<'a>, RasterError> {
    match check(&mut renderer) {
        Ok(()) => Ok(renderer),
        Err(e) => {
            *buffers = renderer.into_buffers();
            Err(e)
        }
    }
}

/// The error of a render that `renderer` stopped early: cancelled, out of
/// memory, or over its operator budget or deadline.
pub(crate) fn check_aborted(
    renderer: &pdf_interp::renderer::PageRenderer<'_>,
) -> Result<(), RasterError> {
    match renderer.budget_status() {
        None => Ok(()),
        Some(pdf_interp::renderer::RenderAbort::Cancelled { .. }) => Err(RasterError::Cancelled),
        Some(&pdf_interp::renderer::RenderAbort::AllocationFailed { width, height }) => {
            Err(RasterError::PageAllocationFailed { width, height })
        }
        Some(reason) => Err(RasterError::PageBudgetExceeded(BudgetExceeded::Render(
            reason.clone(),
        ))),
    }
}

/// The error of a strict session for what `renderer` skipped:
/// [`RasterError::ImageDecodeFailed`] when an image of the page failed,
/// [`RasterError::PageBudgetExceeded`] when a form lay too deep to draw,
/// [`RasterError::ShadingFailed`] when a shading's function yielded no
/// colour.
pub(crate) fn check_strict(
    session: &RasterSession,
    renderer: &pdf_interp::renderer::PageRenderer<'_>,
) -> Result<(), RasterError> {
    if !session.strict {
        return Ok(());
    }
    let failures = renderer.image_failures();
    if !failures.is_empty() {
        return Err(RasterError::ImageDecodeFailed(
            failures.iter().map(ToString::to_string).collect(),
        ));
    }
    if let Some(&form) = renderer.forms_too_deep().first() {
        return Err(RasterError::PageBudgetExceeded(
            BudgetExceeded::FormNesting { form },
        ));
    }
    let shadings = renderer.shading_failures();
    if !shadings.is_empty() {
        return Err(RasterError::ShadingFailed(
            shadings.iter().map(ToString::to_string).collect(),
        ));
    }
    Ok(())
}

/// Log each image, content stream or shading of page `page_num` that was
/// skipped or drawn in part.
pub(crate) fn log_failures<F: PartialFailure>(page_num: u32, failures: &[F]) {
    for failure in failures {
        if failure.partial() {
            log::warn!("page {page_num}: {failure}");
        } else {
            log::warn!("page {page_num}: skipped {failure}");
        }
    }
}

/// A failure that may have left part of its object drawn.
pub(crate) trait PartialFailure: std::fmt::Display {
    /// Whether the object was drawn from what decoded.
    fn partial(&self) -> bool;
}

impl PartialFailure for pdf_interp::renderer::ImageFailure {
    fn partial(&self) -> bool {
        self.partial
    }
}

impl PartialFailure for pdf_interp::renderer::ShadingFailure {
    fn partial(&self) -> bool {
        false
    }
}

impl PartialFailure for pdf_interp::renderer::ContentFailure {
    fn partial(&self) -> bool {
        self.partial
    }
}

/// The checks every render makes before it parses the page: the scales,
/// the depth and the cancellation token; returns the backend policy of
/// its image decoders.
pub(crate) fn begin(
    session: &RasterSession,
    params: &RenderParams,
) -> Result<crate::BackendPolicy, RasterError> {
    check_scale(params.scale_x)?;
    check_scale(params.scale_y)?;
    crate::output::check_params(session, params)?;
    if params
        .cancel
        .as_ref()
        .is_some_and(crate::CancelToken::is_cancelled)
    {
        return Err(RasterError::Cancelled);
    }
    Ok(params.policy.unwrap_or(session.policy))
}

/// The decoded content streams of page `page_id`, refused under a strict
/// session when any failed to decode.
pub(crate) fn page_content(
    session: &RasterSession,
    page_id: pdf::ObjectId,
) -> Result<pdf::PageContent, RasterError> {
    let content = session.doc.page_content(page_id)?;
    if session.strict && !content.failures.is_empty() {
        return Err(RasterError::ContentDecodeFailed(
            content.failures.iter().map(ToString::to_string).collect(),
        ));
    }
    Ok(content)
}

/// Whether a page rendered under `params` in `session` on the canvas
/// `canvas` of `depth`, painted as a page group when `grouped`, starts on
/// a gray canvas
/// ([`PageRenderer::try_gray_in`](pdf_interp::renderer::PageRenderer::try_gray_in)):
/// a page wanted as gray, of opaque 8-bit sRGB samples, without a page
/// group, in a session without an output profile, soft proof or GPU pages,
/// unless `PDF_RASTER_RGB_CANVAS` is set.  A page whose samples an output
/// profile converts, or that a GPU device paints, starts on the RGB canvas.
fn gray_canvas(
    session: &RasterSession,
    params: &RenderParams,
    (canvas, depth, grouped): (&pdf_interp::CanvasRequest, SampleDepth, bool),
) -> bool {
    #[cfg(device_pages)]
    let device_pages = session.device_pages.is_some();
    #[cfg(not(device_pages))]
    let device_pages = false;
    params.gray
        && depth == SampleDepth::Eight
        && !params.transparent_background
        && *canvas == pdf_interp::CanvasRequest::Rgb
        && !grouped
        && session.output_profile.is_none()
        && session.proof.is_none()
        && !device_pages
        && !rgb_canvas_forced()
}

/// Whether `PDF_RASTER_RGB_CANVAS` is set: every page then starts on the
/// canvas of its colour model, a page wanted as gray included, so that its
/// output can be compared with that of the gray canvas.
fn rgb_canvas_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| std::env::var_os("PDF_RASTER_RGB_CANVAS").is_some())
}

/// A page to render: its content, the view it is drawn in and how.
pub(crate) struct PageJob<'a> {
    pub(crate) session: &'a RasterSession,
    pub(crate) page_num: u32,
    page_id: pdf::ObjectId,
    view: &'a pdf_interp::renderer::PageView,
    /// The page's decoded content.
    content: &'a [u8],
    /// The page group the page is painted as.
    pub(crate) group: Option<pdf_interp::resources::TransparencyGroupParams>,
    /// The canvas the page is painted on.
    pub(crate) canvas: pdf_interp::CanvasRequest,
    /// The depth of the canvas's samples (see
    /// [`canvas_depth`](crate::output::canvas_depth)).
    pub(crate) depth: SampleDepth,
    /// Whether the page's transparency group composites in gray, on an
    /// RGB canvas, its finished colour reduced to gray.
    pub(crate) gray: bool,
    /// Whether the page starts on a gray canvas (see
    /// [`RenderParams::gray`] and [`gray_canvas`]).
    pub(crate) gray_canvas: bool,
    pub(crate) params: &'a RenderParams,
    /// The backend policy for GPU decoder selection.
    policy: crate::BackendPolicy,
}

impl<'a> PageJob<'a> {
    /// The job of drawing `content`, the content of page `page_id`, in `view`
    /// as `params` asks.  The page is painted on an ink canvas, which
    /// simulates overprint, when the session simulates it and some
    /// graphics state the page draws with sets it (see [`canvas_request`]).
    ///
    /// # Errors
    ///
    /// As [`canvas_request`].
    pub(crate) fn new(
        session: &'a RasterSession,
        page_num: u32,
        page_id: pdf::ObjectId,
        view: &'a pdf_interp::renderer::PageView,
        content: &'a [u8],
        params: &'a RenderParams,
        policy: crate::BackendPolicy,
    ) -> Result<Self, RasterError> {
        let doc = &session.doc;
        let canvas = canvas_request(session, page_id, params)?;
        crate::output::warn_working_space(session, (page_num, page_id), &canvas);
        let depth = crate::output::canvas_depth(&canvas, params);
        let gray = !canvas.is_ink()
            && pdf_interp::page_group_space(doc, page_id)
                == Some(pdf_interp::resources::GroupSpace::Gray);
        let group = page_group(doc, page_id, params.transparent_background);
        let gray_canvas = gray_canvas(session, params, (&canvas, depth, group.is_some()));
        Ok(Self {
            session,
            page_num,
            page_id,
            view,
            content,
            group,
            canvas,
            depth,
            gray,
            gray_canvas,
            params,
            policy,
        })
    }

    /// Call `f` with the page's operators, read as `f` asks for them.
    #[cfg(device_pages)]
    pub(crate) fn with_operators<R>(
        &self,
        f: impl FnOnce(pdf_interp::content::Operators<'_, '_>) -> R,
    ) -> R {
        pdf_interp::with_page_operators(&self.session.doc, self.page_id, self.content, f)
    }

    /// The working space the page is composited in.
    pub(crate) fn space(&self) -> pdf_interp::WorkingSpace {
        self.canvas.space()
    }

    /// A renderer of the page, configured from the session, its bitmap
    /// built in `buffers`.
    pub(crate) fn renderer(
        &self,
        buffers: CanvasBuffers,
    ) -> Result<pdf_interp::renderer::PageRenderer<'a>, RasterError> {
        let renderer = if self.gray_canvas {
            pdf_interp::renderer::PageRenderer::try_gray_in(
                self.view,
                &self.session.doc,
                self.page_id,
                buffers,
            )
        } else {
            pdf_interp::renderer::PageRenderer::try_with_page_group_in(
                self.view,
                &self.session.doc,
                self.page_id,
                self.group,
                &self.canvas,
                self.depth,
                buffers,
            )
        }
        .map_err(allocation_failed)?;
        Ok(self.configure(renderer))
    }

    /// A renderer of the page without its page group, which a device page
    /// records for the device to composite
    /// ([`pdf_interp::renderer::PageRenderer::record_for_device_in`]),
    /// configured from the session, whose canvas samples are unspecified
    /// ([`pdf_interp::renderer::PageRenderer::try_unpainted_in`]), its
    /// bitmap built in `buffers`.
    #[cfg(device_pages)]
    pub(crate) fn unpainted_renderer(
        &self,
        buffers: CanvasBuffers,
    ) -> Result<pdf_interp::renderer::PageRenderer<'a>, RasterError> {
        let renderer = pdf_interp::renderer::PageRenderer::try_unpainted_in(
            self.view,
            &self.session.doc,
            self.page_id,
            &self.canvas,
            self.depth,
            buffers,
        )
        .map_err(allocation_failed)?;
        Ok(self.configure(renderer))
    }

    /// `renderer` configured from the session and the page's parameters.
    fn configure(
        &self,
        mut renderer: pdf_interp::renderer::PageRenderer<'a>,
    ) -> pdf_interp::renderer::PageRenderer<'a> {
        let session = self.session;
        if let Some(cancel) = &self.params.cancel {
            renderer.set_cancel(cancel.flag());
        }
        renderer.set_antialias(session.text_antialias, session.vector_antialias);
        renderer.set_text_layers_only(session.text_layers_only);
        renderer.set_jpeg_draft(self.params.jpeg_draft);
        renderer.set_document_fonts(Arc::clone(&session.fonts));
        renderer.set_document_images(Arc::clone(&session.images));
        renderer.set_optional_content(Arc::clone(&session.optional_content));

        #[cfg(any(feature = "gpu-icc", feature = "cache"))]
        renderer.set_gpu_ctx(session.gpu_ctx.as_ref().map(Arc::clone));

        #[cfg(feature = "vulkan")]
        renderer.set_vk_backend(session.vk_backend.as_ref().map(Arc::clone));

        #[cfg(all(windows, feature = "d3d12"))]
        renderer.set_d3d12_backend(session.d3d12_backend.as_ref().map(Arc::clone));

        #[cfg(feature = "cache")]
        renderer.set_image_cache(session.image_cache.clone(), session.doc_id);
        renderer
    }

    /// Execute the page's content and annotations on `renderer`.
    pub(crate) fn execute(
        &self,
        renderer: &mut pdf_interp::renderer::PageRenderer<'_>,
    ) -> Result<(), RasterError> {
        // The guard is armed before the decoders are lent: lending moves the
        // thread's decoder handles into the renderer one at a time and may fail
        // part-way, so every exit (an error from lending, the end of the body,
        // an unwinding panic) returns the handles lent so far to the thread,
        // exactly once, and the thread's later pages find them.  Returning after
        // a partial lend is sound: each decoder is lent whole or not at all, and
        // one whose preparation failed left its slot unprepared, which
        // `reclaim_decoders` skips.
        let mut renderer = DropGuard::new(renderer, |renderer| reclaim_decoders(renderer));
        lend_decoders(self.session, &mut renderer, self.policy)?;
        renderer.execute_page_content(self.content);
        if self.session.annotations {
            renderer.render_annotations(self.page_id);
        }
        Ok(())
    }

    /// A renderer that has executed the page, built in the storage of
    /// `buffers`, which an execution that fails returns there.
    pub(crate) fn run(
        &self,
        buffers: &mut CanvasBuffers,
    ) -> Result<pdf_interp::renderer::PageRenderer<'a>, RasterError> {
        let renderer = self.renderer(std::mem::take(buffers))?;
        self.executed(renderer, buffers)
    }

    /// `renderer` once it has executed the page (see [`Self::execute`]);
    /// when that fails, its storage is returned to `buffers`.
    pub(crate) fn executed(
        &self,
        renderer: pdf_interp::renderer::PageRenderer<'a>,
        buffers: &mut CanvasBuffers,
    ) -> Result<pdf_interp::renderer::PageRenderer<'a>, RasterError> {
        checked(renderer, buffers, |renderer| self.execute(renderer))
    }
}

/// The canvas page `page_id` of `session` is painted on under `params`:
/// for a CMYK page an ink canvas finished as CMYK, simulating overprint
/// when the session does, whatever space the page's transparency group
/// declares; otherwise, when the session simulates overprint and some
/// graphics state the page draws with sets it, an ink canvas of the
/// process-ink model finished as sRGB, simulating overprint; when the
/// page's group composites in CMYK (ISO 32000-2 §11.4.7), an ink canvas of
/// its ICC profile finished as RGB of the working space, or of the
/// process-ink model finished as sRGB for `DeviceCMYK`; an RGB canvas of
/// the working space otherwise.
///
/// A CMYK page separates the colours that are not CMYK through the
/// session's CMYK output profile, under `params.intent`, else under the
/// intent each object is painted with, and its black-point compensation;
/// without a profile, by the device conversion.  Under a soft proof every page is a CMYK page
/// whose profile is the page's press.
///
/// # Errors
///
/// [`RasterError::OutputProfile`] when the profile's separation cannot be
/// built; [`RasterError::OutputIntent`] when the page has no press.
fn canvas_request(
    session: &RasterSession,
    page_id: pdf::ObjectId,
    params: &RenderParams,
) -> Result<pdf_interp::CanvasRequest, RasterError> {
    let press = match &session.proof {
        Some(proof) => Some(Arc::clone(proof.for_page(&session.doc, page_id)?.press())),
        None if params.color == crate::ColorModel::Cmyk => session.output_profile.clone(),
        None => None,
    };
    if session.proof.is_some() || params.color == crate::ColorModel::Cmyk {
        let space = crate::output::working_space(session, None);
        let separation = match press {
            Some(profile) => pdf_interp::OutputProfile::separation(
                &profile,
                space,
                (params.intent, params.black_point_compensation),
                params.preserve_black,
            )
            .map_err(RasterError::OutputProfile)?,
            None => pdf_interp::Separation::Device,
        };
        return Ok(pdf_interp::CanvasRequest::Cmyk {
            overprint: session.overprint,
            separation,
        });
    }
    let preview = session.overprint
        && pdf_interp::page_uses_overprint(&session.doc, page_id, session.annotations);
    let declared = pdf_interp::page_group_space(&session.doc, page_id);
    let cmyk_group = match declared {
        Some(pdf_interp::resources::GroupSpace::Cmyk { profile }) => Some(profile),
        _ => None,
    };
    Ok(match cmyk_group {
        Some(Some(profile)) if !preview => pdf_interp::CanvasRequest::ProfileRgb {
            profile,
            space: crate::output::working_space(session, declared),
        },
        _ if preview || cmyk_group.is_some() => {
            pdf_interp::CanvasRequest::ProcessRgb { overprint: preview }
        }
        _ => match crate::output::working_space(session, declared) {
            pdf_interp::WorkingSpace::Wide => pdf_interp::CanvasRequest::WideRgb,
            pdf_interp::WorkingSpace::Srgb => pdf_interp::CanvasRequest::Rgb,
        },
    })
}

/// The layout of the canvas page `page_id` of `session` is painted on
/// under `params`, which the byte budget counts: of ink for a page
/// painted on an ink canvas (see [`canvas_request`]), of 16-bit samples
/// for a canvas of the wide working space at either output depth (see
/// [`canvas_depth`](crate::output::canvas_depth)).
///
/// # Errors
///
/// As [`canvas_request`].
pub(crate) fn page_layout(
    session: &RasterSession,
    page_id: pdf::ObjectId,
    params: &RenderParams,
) -> Result<crate::CanvasLayout, RasterError> {
    let canvas = canvas_request(session, page_id, params)?;
    let depth = crate::output::canvas_depth(&canvas, params);
    Ok(crate::CanvasLayout::new(
        canvas.samples(),
        depth,
        params.transparent_background,
    ))
}

/// Warn about the first page found to carry JavaScript and the first
/// carrying a 3D or multimedia annotation, each once per session.
pub(crate) fn warn_unsupported(
    session: &RasterSession,
    page_num: u32,
    features: &[pdf_interp::UnsupportedFeature],
) {
    if features
        .iter()
        .any(pdf_interp::UnsupportedFeature::is_javascript)
        && !session.javascript_warned.swap(true, Ordering::Relaxed)
    {
        log::warn!(
            "page {page_num}: document contains JavaScript (page or annotation actions); \
             JavaScript is ignored — rasterrocket does not execute scripts, \
             rendering static content only"
        );
    }
    if let Some(media) = features
        .iter()
        .find(|f| matches!(f, pdf_interp::UnsupportedFeature::MediaAnnotation { .. }))
        && !session.media_warned.swap(true, Ordering::Relaxed)
    {
        log::warn!(
            "page {page_num}: document contains 3D or multimedia annotations ({media}); \
             their interactive content is not rendered"
        );
    }
}
