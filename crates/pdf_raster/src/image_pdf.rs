//! A document as a PDF of page images: every page rendered and written as
//! one image on a page of the source page's size, with the document's
//! outline.
//!
//! The same build of the library, given the same document, session
//! configuration and options, writes the same bytes: pages are rendered
//! [`ImagePdfOptions::window`] at a time and written in page order, each
//! page's bytes are a function of that page alone, and neither the window
//! nor the number of threads enters the output.

use std::io::Write;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use color::{Gray8, SampleDepth};
use encode::{EncodeError, PdfCompression, PdfInfo, PdfPage, PdfWriter, RowImage};
use raster::Bitmap;
use rayon::prelude::*;

use crate::{
    BackendPolicy, CancelToken, Pixels, RasterError, RasterOptions, RasterSession, RenderParams,
    SessionConfig, open_session, outline_entries, render_page_gray, render_page_rgb_with,
};

/// The colour of the page images of an image PDF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImagePdfColor {
    /// 8-bit gray (`DeviceGray`).
    #[default]
    Gray,
    /// 8-bit RGB (`DeviceRGB`).
    Rgb,
}

/// How [`pdf_to_image_pdf`] renders and writes the pages.
#[derive(Clone, Debug)]
pub struct ImagePdfOptions {
    /// The resolution of the page images, in pixels per inch: finite and
    /// greater than zero.
    pub dpi: f32,
    /// The colour of the page images.  Default [`ImagePdfColor::Gray`].
    pub color: ImagePdfColor,
    /// The compression of the page images.  Default
    /// [`PdfCompression::Flate`].
    pub compression: PdfCompression,
    /// The title and producer written; nothing is read from the source's
    /// own information.  Default: neither, and no information dictionary.
    pub info: PdfInfo,
    /// Copy the source's outline.  Default `true`.
    pub copy_outline: bool,
    /// Checked before anything is written, before each window of pages
    /// and inside each render.
    pub cancel: Option<CancelToken>,
    /// The number of pages rendered before any of them is written, and so
    /// the number of compressed pages held at once.  Default `None`: twice
    /// the threads of the current rayon pool.  The output does not depend
    /// on it.
    pub window: Option<NonZeroUsize>,
}

impl ImagePdfOptions {
    /// Gray Flate pages at `dpi` with the source's outline, no
    /// information, no cancellation and the default window.
    #[must_use]
    pub fn new(dpi: f32) -> Self {
        Self {
            dpi,
            color: ImagePdfColor::Gray,
            compression: PdfCompression::Flate,
            info: PdfInfo::default(),
            copy_outline: true,
            cancel: None,
            window: None,
        }
    }
}

/// What [`pdf_to_image_pdf`] wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePdfReport {
    /// The pages written: every page of the source.
    pub pages: u32,
    /// The outline entries written.
    pub outline_entries: u32,
    /// Source entries left out because neither they nor any descendant
    /// open a page.
    pub outline_dropped: u32,
}

/// Why [`pdf_to_image_pdf`] wrote no complete file.
#[derive(Debug)]
pub enum ImagePdfError {
    /// Page `page` (from 1) did not render or encode.
    Page {
        /// The page's number, from 1.
        page: u32,
        /// The error of its render, or of its encoding as
        /// [`RasterError::InvalidOptions`].
        source: RasterError,
    },
    /// [`ImagePdfOptions::cancel`] was raised.
    Cancelled,
    /// The sink, or the writer over it, failed.
    Write(EncodeError),
    /// The document has no page.
    Empty,
    /// The session renders in a way an untagged 8-bit image PDF cannot
    /// hold.
    Session(&'static str),
    /// An option has a value no file can be written from; the text names
    /// the option.
    Options(&'static str),
    /// [`pdf_file_to_image_pdf`] could not open the input.
    Open(RasterError),
}

impl std::fmt::Display for ImagePdfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Page { page, source } => write!(f, "page {page}: {source}"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Write(e) => write!(f, "cannot write the PDF: {e}"),
            Self::Empty => f.write_str("the document has no page"),
            Self::Session(why) | Self::Options(why) => f.write_str(why),
            Self::Open(e) => write!(f, "cannot open the input: {e}"),
        }
    }
}

impl std::error::Error for ImagePdfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Page { source, .. } | Self::Open(source) => Some(source),
            Self::Write(e) => Some(e),
            Self::Cancelled | Self::Empty | Self::Session(_) | Self::Options(_) => None,
        }
    }
}

/// Write every page of `session`'s document to `out` as a PDF of page
/// images, and return the sink and what was written.
///
/// The output holds, per page, one image drawn across a page of the
/// source page's size ([`RasterSession::page_geometry`], so the session's
/// page box and rotation apply), the outline when
/// [`ImagePdfOptions::copy_outline`] is set, and
/// [`ImagePdfOptions::info`].  Nothing else of the source reaches it: no
/// text, font, annotation, information, metadata or identifier.
///
/// Pages are 8-bit, rendered as [`render_page_gray`] or
/// [`render_page_rgb_with`] render them for `session`, so a page fails on
/// what those fail on: a strict session fails on damaged content that a
/// default one draws around.  An outline entry opens the page its source
/// entry opens; an entry without a page opens the page of the first entry
/// below it that has one, and is left out when none has
/// ([`outline_entries`]).
///
/// At most [`ImagePdfOptions::window`] compressed pages are held at once,
/// beside one canvas per rayon thread.
///
/// # Errors
///
/// - [`ImagePdfError::Options`] when [`ImagePdfOptions::dpi`] is not
///   finite or not greater than zero; nothing is written.
/// - [`ImagePdfError::Session`] when `session` has an output profile;
///   nothing is written.
/// - [`ImagePdfError::Empty`] for a document without pages; nothing is
///   written.
/// - [`ImagePdfError::Page`] for the lowest-numbered page of its window
///   that did not render or encode; the pages above it in the window that
///   had not started are not rendered.
/// - [`ImagePdfError::Cancelled`] when the token is raised; nothing is
///   written when it was raised before the call.
/// - [`ImagePdfError::Write`] when the sink fails.
///
/// After any of the last three the sink may hold part of a file:
/// discard it.
pub fn pdf_to_image_pdf<W: Write>(
    session: &RasterSession,
    out: W,
    options: &ImagePdfOptions,
) -> Result<(W, ImagePdfReport), ImagePdfError> {
    if !(options.dpi.is_finite() && options.dpi > 0.0) {
        return Err(ImagePdfError::Options(
            "dpi must be finite and greater than zero",
        ));
    }
    check_session(session)?;
    let total = session.total_pages();
    if total == 0 {
        return Err(ImagePdfError::Empty);
    }
    let cancelled = || {
        options
            .cancel
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
    };
    if cancelled() {
        return Err(ImagePdfError::Cancelled);
    }
    let window = options.window.map_or_else(
        || 2 * rayon::current_num_threads().max(1),
        NonZeroUsize::get,
    );
    let window = u32::try_from(window).unwrap_or(u32::MAX);

    let mut writer = PdfWriter::new(out, SampleDepth::Eight, None).map_err(ImagePdfError::Write)?;
    writer.set_info(options.info.clone());
    let mut report = ImagePdfReport {
        pages: total,
        outline_entries: 0,
        outline_dropped: 0,
    };
    if options.copy_outline {
        let (entries, dropped) = outline_entries(&session.outline(), |page| {
            (1..=total)
                .contains(&page)
                .then(|| usize::try_from(page - 1).ok())
                .flatten()
        });
        report.outline_entries = u32::try_from(entries.len()).unwrap_or(u32::MAX);
        report.outline_dropped = dropped;
        writer.set_outline(entries);
    }

    let mut first = 1_u32;
    loop {
        if cancelled() {
            return Err(ImagePdfError::Cancelled);
        }
        let last = total.min(first.saturating_add(window - 1));
        let pages = window_pages(first, last, |page| page_image(session, page, options))?;
        for page in &pages {
            writer.write_page(page).map_err(ImagePdfError::Write)?;
        }
        if last == total {
            break;
        }
        first = last + 1;
    }
    let out = writer.finish().map_err(ImagePdfError::Write)?;
    Ok((out, report))
}

/// The pages `first..=last` through `render`, run in parallel on the
/// current rayon pool: every page's value in page order, or the error of
/// the lowest-numbered page whose `render` fails.
///
/// Once a page has failed, `render` is not started for a higher page.
/// Every page below a failed one is still rendered, so the page reported
/// does not depend on the order the renders ran in.
fn window_pages<T, E, F>(first: u32, last: u32, render: F) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(u32) -> Result<T, E> + Sync,
{
    // The lowest page that has failed so far.
    let failed = AtomicU32::new(u32::MAX);
    // An indexed collect keeps page order.  A page is passed over only
    // above a failed one, so the first error of the in-order results is
    // the lowest failing page's, and without an error no page is missing.
    (first..=last)
        .into_par_iter()
        .map(|page| {
            if page > failed.load(Ordering::Relaxed) {
                return None;
            }
            let result = render(page);
            if result.is_err() {
                let _ = failed.fetch_min(page, Ordering::Relaxed);
            }
            Some(result)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// [`pdf_to_image_pdf`] of the file `input`, opened read-only in a CPU
/// session of the default configuration ([`SessionConfig::with_policy`]
/// of [`BackendPolicy::CpuOnly`]): the crop box, no added rotation, not
/// strict.
///
/// # Errors
///
/// [`ImagePdfError::Open`] when the file does not open as a PDF, and as
/// [`pdf_to_image_pdf`].
pub fn pdf_file_to_image_pdf<W: Write>(
    input: &Path,
    out: W,
    options: &ImagePdfOptions,
) -> Result<(W, ImagePdfReport), ImagePdfError> {
    let session = open_session(input, &SessionConfig::with_policy(BackendPolicy::CpuOnly))
        .map_err(ImagePdfError::Open)?;
    pdf_to_image_pdf(&session, out, options)
}

/// Refuse a session whose pages are not sRGB: the page images are written
/// as `DeviceGray` or `DeviceRGB` without a profile.
///
/// A session without an output profile composites in sRGB: the wide
/// working space is refused without a profile when the session opens.
const fn check_session(session: &RasterSession) -> Result<(), ImagePdfError> {
    if session.output_profile().is_some() {
        return Err(ImagePdfError::Session(
            "the session converts its pages to an output profile, and the page images of an \
             image PDF are untagged: open the session without an output profile",
        ));
    }
    Ok(())
}

/// Page `page` of `session` rendered, compressed and given the source
/// page's size in points.
fn page_image(
    session: &RasterSession,
    page: u32,
    options: &ImagePdfOptions,
) -> Result<PdfPage, ImagePdfError> {
    let failed = |source| match source {
        RasterError::Cancelled => ImagePdfError::Cancelled,
        source => ImagePdfError::Page { page, source },
    };
    let encoding = |e: EncodeError| ImagePdfError::Page {
        page,
        source: RasterError::InvalidOptions(e.to_string()),
    };
    let geom = session.page_geometry(page).map_err(failed)?;
    let dpi = (f64::from(options.dpi), f64::from(options.dpi));
    let image = match options.color {
        ImagePdfColor::Gray => {
            let mut opts = RasterOptions::new(options.dpi);
            opts.cancel.clone_from(&options.cancel);
            let rendered = render_page_gray(session, page, &opts).map_err(failed)?;
            let Pixels::U8(pixels) = rendered.pixels else {
                return Err(failed(RasterError::InvalidOptions(
                    "an 8-bit gray render returned 16-bit samples".to_owned(),
                )));
            };
            let gray = Bitmap::<Gray8>::from_packed(rendered.width, rendered.height, pixels);
            PdfPage::encode_with(RowImage::Gray(&gray), dpi, options.compression)
        }
        ImagePdfColor::Rgb => {
            let mut params = RenderParams::new(f64::from(options.dpi) / 72.0);
            params.cancel.clone_from(&options.cancel);
            let rgb = render_page_rgb_with(session, page, &params).map_err(failed)?;
            PdfPage::encode_with(RowImage::Rgb(&rgb), dpi, options.compression)
        }
    };
    image
        .and_then(|image| image.with_size_pts((geom.width_pts, geom.height_pts)))
        .map_err(encoding)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::window_pages;

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
    }

    #[test]
    fn a_window_without_a_failure_gives_its_pages_in_order() {
        let pages = pool(4).install(|| window_pages(3, 40, Ok::<u32, ()>));
        assert_eq!(pages, Ok((3..=40).collect()));
        assert_eq!(window_pages(7, 7, Ok::<u32, ()>), Ok(vec![7]));
    }

    #[test]
    fn a_failed_page_stops_the_higher_pages_of_its_window() {
        // One thread takes the pages of a window in page order.
        let rendered = AtomicU32::new(0);
        let result = pool(1).install(|| {
            window_pages(1, 64, |page| {
                let _ = rendered.fetch_add(1, Ordering::Relaxed);
                if page == 5 { Err(page) } else { Ok(page) }
            })
        });
        assert_eq!(result, Err(5));
        assert_eq!(rendered.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn the_lowest_failed_page_is_reported_whatever_the_order_of_renders() {
        let pool = pool(8);
        for _ in 0..200 {
            let lowest_rendered = AtomicU32::new(0);
            let result = pool.install(|| {
                window_pages(1, 64, |page| {
                    if page < 9 {
                        let _ = lowest_rendered.fetch_add(1, Ordering::Relaxed);
                    }
                    if matches!(page, 9 | 10 | 33 | 64) {
                        Err(page)
                    } else {
                        Ok(page)
                    }
                })
            });
            assert_eq!(result, Err(9));
            // No page below the failed one is passed over.
            assert_eq!(lowest_rendered.load(Ordering::Relaxed), 8);
        }
    }
}
