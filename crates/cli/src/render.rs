//! Per-page rendering: call `rasterrocket` library → apply colour mode → write file.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use encode::{
    EncodeError, TiffStream, write_jpeg, write_pbm, write_pgm, write_png, write_png_bilevel,
    write_ppm, write_tiff,
};
#[cfg(any(feature = "nvjpeg", feature = "nvjpeg2k", feature = "vaapi"))]
use pdf_raster::{BackendPolicy, ImageFilter};
use pdf_raster::{FinishedCanvas, RasterError, RasterSession, RenderParams, render_page_canvas};

use crate::args::{Config, OutputFormat};
use crate::bands::{self, BandOutput};
use crate::cleanup::{self, Page};
use crate::fax::{self, FaxDocument};
use crate::naming::output_path_with_prefix;
use crate::print::{PageSink, Sheet};
use crate::ram::SpillPolicy;
use crate::{ocr_prep, tone};

// ── Error type ────────────────────────────────────────────────────────────────

/// Error returned by [`render_page`].
#[derive(Debug)]
pub(crate) enum RenderError {
    /// An I/O error writing the output file.
    Io(std::io::Error),
    /// The page could not be rasterised.
    Raster(RasterError),
    /// The encoder rejected the bitmap.
    Encode(EncodeError),
    /// The camera-capture cleanup rejected the page.
    Camera(String),
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Raster(e) => write!(f, "render error: {e}"),
            Self::Encode(e) => write!(f, "encode error: {e}"),
            Self::Camera(e) => write!(f, "camera cleanup error: {e}"),
        }
    }
}

impl std::error::Error for RenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Raster(e) => Some(e),
            Self::Encode(e) => Some(e),
            Self::Camera(_) => None,
        }
    }
}

impl From<std::io::Error> for RenderError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<RasterError> for RenderError {
    fn from(e: RasterError) -> Self {
        Self::Raster(e)
    }
}
impl From<EncodeError> for RenderError {
    fn from(e: EncodeError) -> Self {
        Self::Encode(e)
    }
}
impl From<camera::CameraError> for RenderError {
    fn from(e: camera::CameraError) -> Self {
        Self::Camera(e.to_string())
    }
}

// ── Per-page render + write ───────────────────────────────────────────────────

/// The document a page belongs to, when the pages are not files of their
/// own.
#[derive(Clone, Copy)]
pub(crate) enum Document<'a> {
    /// One file per page.
    None,
    /// A page of the fax document.
    Fax(&'a FaxDocument),
    /// A page of the spool: of the print job, on the printer's sheet, or
    /// of the `--pdf` document, on no sheet.
    Spool(&'a PageSink, Sheet),
}

/// Render one page and write it to the appropriate output file.
///
/// `page_num` is 1-based.  Each call prescans the page to determine whether
/// it is text/vector-only, and if so passes `BackendPolicy::CpuOnly` to skip
/// GPU decoder initialisation on this thread.  The prescan runs on the same
/// worker thread as the render, so its cost is hidden inside parallel render
/// time rather than adding a serial phase before the pool starts.
pub(crate) fn render_page(
    session: &RasterSession,
    page_num: u32,
    total_pages: u32,
    config: &Config,
    spill: &SpillPolicy,
    document: Document<'_>,
) -> Result<(), RenderError> {
    // Prescan only when a GPU decoder is compiled in — otherwise it's pure overhead
    // with no benefit (CpuOnly is already the effective policy for every page).
    #[cfg(any(feature = "nvjpeg", feature = "nvjpeg2k", feature = "vaapi"))]
    let effective_policy = match pdf_raster::prescan_session(session, page_num).ok() {
        Some(ref diag) if !diag.has_images => BackendPolicy::CpuOnly,
        Some(ref diag) if matches!(diag.dominant_filter, Some(ImageFilter::Dct)) => {
            session.policy()
        }
        _ => session.policy(),
    };
    #[cfg(not(any(feature = "nvjpeg", feature = "nvjpeg2k", feature = "vaapi")))]
    let effective_policy = session.policy();

    let geom = session.page_geometry(page_num)?;
    let dims = (geom.width_pts, geom.height_pts);
    let fax_layout = match document {
        Document::Fax(_) => Some(fax::layout(dims, config.y_dpi())),
        Document::None | Document::Spool(..) => None,
    };
    // The scales are set once the page's resolution is known, which under
    // `--print` depends on the canvas the other parameters choose.
    let mut params = config.render_params(effective_policy);
    let dpi = match document {
        Document::Spool(_, sheet) if config.print_dpi_per_page() => {
            config.print_page_dpi(dims, sheet, session.canvas_layout(page_num, &params)?)
        }
        _ => config.dpi(),
    };
    let (scale_x, scale_y) =
        fax_layout.map_or_else(|| config.scales(dims, dpi), |l| (l.scale_x, l.scale_y));
    (params.scale_x, params.scale_y) = (scale_x, scale_y);
    if let Some(region) = config
        .flags
        .crop_region(geom.size_px(scale_x, scale_y))
        .map_err(RasterError::InvalidOptions)?
    {
        params = params.with_region(region);
    }
    let size = params
        .region
        .map_or_else(|| geom.size_px(scale_x, scale_y), |r| (r.width, r.height));
    // A page of the `--pdf` document that is a whole page of the source
    // takes its size; any other is measured by its pixels.
    let size_pts = config.flags.pdf_whole_pages().then_some(dims);
    match (BandOutput::of(config), document) {
        (Some(BandOutput::File(format)), Document::None) => {
            return bands::write_page_banded(
                session,
                (page_num, total_pages),
                config,
                (format, spill),
                &params,
                size,
            );
        }
        (Some(BandOutput::Spool), Document::Spool(sink, _)) => {
            return bands::spool_page_banded(
                session,
                page_num,
                config,
                sink,
                &params,
                (size, dpi),
                size_pts,
            );
        }
        _ => {}
    }
    if config.flags.cmyk() {
        return write_cmyk_page(session, (page_num, total_pages), config, spill, &params);
    }
    let page = match render_page_canvas(session, page_num, &params)? {
        FinishedCanvas::Rgb8(rgb) => Page::Rgb(rgb),
        FinishedCanvas::Gray8(gray) => Page::Gray(gray),
        FinishedCanvas::Rgb16(rgb) => Page::Rgb16(rgb),
        FinishedCanvas::Gray16(gray) => Page::Gray16(gray),
        FinishedCanvas::Cmyk8(_) | FinishedCanvas::Cmyk16(_) => {
            return Err(RasterError::InvalidOptions(
                "a CMYK page is written as CMYK TIFF or JPEG; this output takes RGB or gray pages"
                    .to_owned(),
            )
            .into());
        }
    };
    let sink = match (document, fax_layout) {
        (Document::Fax(document), Some(layout)) => Sink::Fax {
            document,
            turn: layout.turn,
        },
        (Document::Spool(pages, _), _) => Sink::Spool {
            pages,
            dpi,
            size_pts,
        },
        _ => Sink::Files {
            spill,
            format: config.output_format(),
        },
    };

    #[expect(
        clippy::cast_possible_wrap,
        reason = "total_pages ≤ i32::MAX; validated in main before calling this function"
    )]
    write_cleaned(page, config, sink, page_num as i32, total_pages as i32)
}

/// Render page `page_num` under `params`, a CMYK page, whole and write it
/// as the page file of the output format, CMYK JPEG: the one CMYK output
/// not written band by band.
fn write_cmyk_page(
    session: &RasterSession,
    (page_num, total_pages): (u32, u32),
    config: &Config,
    spill: &SpillPolicy,
    params: &RenderParams,
) -> Result<(), RenderError> {
    let format = config.output_format();
    let OutputFormat::Jpeg(options) = format else {
        return Err(RasterError::InvalidOptions(
            "a CMYK page is written whole as JPEG only; CMYK TIFF is written band by band"
                .to_owned(),
        )
        .into());
    };
    let FinishedCanvas::Cmyk8(cmyk) = render_page_canvas(session, page_num, params)? else {
        return Err(
            RasterError::InvalidOptions("a CMYK JPEG holds an 8-bit CMYK page".to_owned()).into(),
        );
    };
    #[expect(
        clippy::cast_possible_wrap,
        reason = "page_num and total_pages ≤ i32::MAX; validated in main before calling this function"
    )]
    let (number, total) = (page_num as i32, total_pages as i32);
    let path_of = |prefix: &std::ffi::OsStr| {
        output_path_with_prefix(prefix, config, number, total, format, None)
    };
    spill.write_page(path_of, |mut out| {
        write_jpeg(
            &cmyk,
            options,
            Some(config.dpi()),
            &mut out,
            config.output_icc(),
        )?;
        Ok(out)
    })
}

/// Where a cleaned page goes.
#[derive(Clone, Copy)]
pub(crate) enum Sink<'a> {
    /// One file per page in `format`, under the prefix the spill policy
    /// chooses.
    Files {
        spill: &'a SpillPolicy,
        format: OutputFormat,
    },
    /// A page of the fax document, turned a quarter when `turn`.
    Fax {
        document: &'a FaxDocument,
        turn: bool,
    },
    /// A page of the spool, the print job or the `--pdf` document,
    /// rendered at `dpi`, of `size_pts` when given and of its pixels at
    /// `dpi` otherwise.
    Spool {
        pages: &'a PageSink,
        dpi: (f64, f64),
        size_pts: Option<(f64, f64)>,
    },
}

/// Run the camera stages selected on the command line on `page` (see
/// [`cleanup::clean`]), deskew under `--deskew` (see [`cleanup::deskewed`]),
/// the OCR preparation of `--clean-borders` and `--clean-background` (see
/// [`ocr_prep::prepare`]) and the tone operations (see [`tone::prepare`]),
/// then hand each resulting page, one or the `a`/`b` halves of a split
/// spread, to `sink`: a file each (see [`output_path_with_prefix`]), the
/// fax document or the spool.
///
/// Shared by the PDF render path and the comic-archive path.
pub(crate) fn write_cleaned(
    page: Page,
    config: &Config,
    sink: Sink<'_>,
    page_num: i32,
    total_pages: i32,
) -> Result<(), RenderError> {
    let pages = cleanup::clean(page, config.flags.camera_options(), config.luma_output())?;
    for (page, half) in pages {
        let page = if config.flags.deskew {
            cleanup::deskewed(page, config.flags.policy())?
        } else {
            page
        };
        let page = ocr_prep::prepare(page, config)?;
        let page = tone::prepare(page, config)?;
        let (spill, format) = match sink {
            Sink::Files { spill, format } => (spill, format),
            Sink::Fax { document, turn } => {
                document.add(page_num, page, turn)?;
                continue;
            }
            Sink::Spool {
                pages,
                dpi,
                size_pts,
            } => {
                pages.add((page_num, half), &page, dpi, size_pts)?;
                continue;
            }
        };
        // RAM or disk per file: under RAM output the spill policy writes to
        // the RAM directory while pages fit there and to the user's prefix
        // from then on; otherwise it always writes to the user's prefix.
        let path_of = |prefix: &std::ffi::OsStr| {
            output_path_with_prefix(prefix, config, page_num, total_pages, format, half)
        };
        spill.write_page(path_of, |mut out| {
            if let Some(image) = page.wide_image() {
                return bands::write_whole(out, format, image, config);
            }
            encode_page(&page, format, config, &mut out)?;
            Ok(out)
        })?;
    }
    Ok(())
}

/// `mutex` locked.  A thread that panicked while holding it leaves the
/// data as its last completed update; every guarded update in this crate is
/// a single push, assignment or take, so that state is consistent.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Pages encoded on the workers that rendered them, handed back in key
/// order.
pub(crate) struct PageCollector<K, P> {
    pages: Mutex<Vec<(K, P)>>,
}

impl<K: Ord + Copy, P> PageCollector<K, P> {
    /// An empty collection.
    pub(crate) const fn new() -> Self {
        Self {
            pages: Mutex::new(Vec::new()),
        }
    }

    /// Hold `page` under `key`.
    pub(crate) fn push(&self, key: K, page: P) {
        lock(&self.pages).push((key, page));
    }

    /// The pages held, in key order, leaving the collection empty.
    pub(crate) fn take_sorted(&self) -> Vec<P> {
        Self::in_key_order(std::mem::take(&mut *lock(&self.pages)))
    }

    /// The pages held under keys up to `last` inclusive, each with its
    /// key, in key order, leaving the others held.
    pub(crate) fn take_through(&self, last: K) -> Vec<(K, P)> {
        let mut taken: Vec<(K, P)> = lock(&self.pages)
            .extract_if(.., |(key, _)| *key <= last)
            .collect();
        taken.sort_unstable_by_key(|&(key, _)| key);
        taken
    }

    /// How many pages are held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        lock(&self.pages).len()
    }

    /// The pages of `keyed`, sorted by key.
    fn in_key_order(mut keyed: Vec<(K, P)>) -> Vec<P> {
        keyed.sort_unstable_by_key(|&(key, _)| key);
        keyed.into_iter().map(|(_, page)| page).collect()
    }
}

/// Write-buffer size of an output file: at most
/// [`encode::PACKED_WRITE_BYTES`], so every full packed slice an encoder
/// writes bypasses the buffer.
pub(crate) const OUTPUT_BUFFER_BYTES: usize = encode::PACKED_WRITE_BYTES;

/// The message for the output file `path` that could not be created, for
/// `error`.
pub(crate) fn cannot_create(path: &Path, error: &std::io::Error) -> String {
    format!("cannot create {}: {error}", path.display())
}

/// Check that a file may take the name `path`: no file bears it, or the
/// one that does can be opened for writing.
///
/// # Errors
///
/// The error of opening the existing `path` for writing.
pub(crate) fn check_replaceable(path: &Path) -> std::io::Result<()> {
    match fs::OpenOptions::new().write(true).open(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Write the output file `out_path`: create `<out_path>.part`, fill it
/// through an [`OUTPUT_BUFFER_BYTES`] write buffer with `encode`, which
/// returns the buffer once the file is complete, and rename it to
/// `out_path`.  No incomplete file ever bears `out_path`: one this call
/// failed to complete is removed, and one left by a process that ended
/// while writing keeps the `.part` name.  An existing `out_path` that
/// cannot be opened for writing is left as it was.  The rename replaces a
/// file only where one exists, where creating `out_path` in place would
/// have truncated it, so a file system that writes a replaced file's data
/// out before the replacement does so in the same cases as before.
/// Returns the size of the file in bytes.
///
/// # Errors
/// The creation, encoding, final flush or rename failed.
pub(crate) fn write_output(
    out_path: &Path,
    encode: impl FnOnce(BufWriter<File>) -> Result<BufWriter<File>, RenderError>,
) -> Result<u64, RenderError> {
    let cannot_create =
        |e: std::io::Error| std::io::Error::new(e.kind(), cannot_create(out_path, &e));
    check_replaceable(out_path).map_err(cannot_create)?;
    let mut part = out_path.as_os_str().to_os_string();
    part.push(".part");
    let part = PathBuf::from(part);
    let file = File::create(&part).map_err(cannot_create)?;
    let out = BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, file);
    let written = encode(out)
        .and_then(|mut out| {
            out.flush()?;
            Ok(out.get_ref().metadata()?.len())
        })
        .and_then(|bytes| {
            fs::rename(&part, out_path).map_err(|e| {
                std::io::Error::new(
                    e.kind(),
                    format!(
                        "cannot rename {} to {}: {e}",
                        part.display(),
                        out_path.display()
                    ),
                )
            })?;
            Ok(bytes)
        });
    if written.is_err()
        && let Err(e) = fs::remove_file(&part)
    {
        note!(
            "rrocket: warning: could not remove the incomplete {}: {e}",
            part.display()
        );
    }
    written
}

/// Encode `page`, an 8-bit page, in `format` to `out`: colour, gray or
/// bilevel as the page is, Netpbm choosing PPM, PGM or PBM by it and PNG
/// bit depth 8 or 1, tagged with the output profile by the formats that
/// carry one.  The resolution is recorded by the formats that carry it:
/// PNG, JPEG and TIFF.  A 16-bit page is [`bands::write_whole`]'s.
fn encode_page<W: Write + Seek>(
    page: &Page,
    format: OutputFormat,
    config: &Config,
    out: W,
) -> Result<(), EncodeError> {
    let icc = config.output_icc();
    let dpi = Some(config.dpi());
    match (format, page) {
        (OutputFormat::Ppm, Page::Rgb(rgb)) => write_ppm(rgb, out),
        (OutputFormat::Ppm, Page::Gray(luma)) => write_pgm(luma, out),
        (OutputFormat::Ppm, Page::Mono(luma)) => write_pbm(luma, out),
        (OutputFormat::Png, Page::Rgb(rgb)) => write_png(rgb, dpi, out, icc),
        (OutputFormat::Png, Page::Gray(luma)) => write_png(luma, dpi, out, icc),
        (OutputFormat::Png, Page::Mono(luma)) => write_png_bilevel(luma, dpi, out, icc),
        (OutputFormat::Jpeg(options), Page::Rgb(rgb)) => write_jpeg(rgb, options, dpi, out, icc),
        (OutputFormat::Jpeg(options), Page::Gray(luma) | Page::Mono(luma)) => {
            write_jpeg(luma, options, dpi, out, icc)
        }
        (_, Page::Rgb16(_) | Page::Gray16(_)) => Err(EncodeError::UnsupportedMode(
            "a 16-bit page is written by the row-streamed writers",
        )),
        (OutputFormat::Tiff(compression), page) => {
            let image = page.row_image();
            match icc {
                None => write_tiff(image, config.dpi(), compression, out),
                Some(icc) => {
                    let mut tiff = TiffStream::new(
                        out,
                        image.size(),
                        image.layout(),
                        config.dpi(),
                        compression,
                        Some(icc),
                    )?;
                    tiff.push(image)?;
                    tiff.finish().map(drop)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write as _;
    use std::path::Path;

    use super::{RenderError, write_output};

    /// A name no file bears, or whose file can be written, may be taken;
    /// a file that cannot be written is left as it was, the refusal
    /// naming it.
    #[cfg(unix)]
    #[test]
    fn a_file_that_cannot_be_written_is_not_replaced() {
        use std::os::unix::fs::PermissionsExt as _;

        use super::check_replaceable;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out-1.ppm");
        assert!(check_replaceable(&path).is_ok(), "no such file");
        fs::write(&path, b"earlier run").unwrap();
        assert!(check_replaceable(&path).is_ok(), "a writable file");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
        if fs::OpenOptions::new().write(true).open(&path).is_ok() {
            // This user may write any file.
            return;
        }
        assert!(check_replaceable(&path).is_err());
        let error = write_output(&path, Ok).unwrap_err().to_string();
        let named = format!("cannot create {}: ", path.display());
        assert!(error.contains(&named), "{error}");
        assert_eq!(fs::read(&path).unwrap(), b"earlier run");
        assert!(!fs::exists(dir.path().join("out-1.ppm.part")).unwrap());
    }

    /// A complete file appears under its name, replacing an earlier one,
    /// and an incomplete one under neither its name nor the `.part` name.
    #[test]
    fn only_a_complete_page_bears_its_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out-1.ppm");
        let path = path.to_str().unwrap();
        let part = format!("{path}.part");
        fs::write(path, b"earlier run").unwrap();

        let bytes = write_output(Path::new(path), |mut out| {
            out.write_all(b"page")?;
            assert!(fs::exists(&part).unwrap(), "pages are written to {part}");
            assert_eq!(fs::read(path).unwrap(), b"earlier run");
            Ok(out)
        })
        .unwrap();
        assert_eq!(bytes, 4);
        assert_eq!(fs::read(path).unwrap(), b"page");
        assert!(!fs::exists(&part).unwrap());

        let failed = dir.path().join("out-2.ppm");
        let failed = failed.to_str().unwrap();
        let result = write_output(Path::new(failed), |mut out| {
            out.write_all(b"half a pa")?;
            Err(RenderError::Io(std::io::Error::other("encoder failed")))
        });
        assert!(result.is_err());
        assert!(!fs::exists(failed).unwrap());
        assert!(!fs::exists(format!("{failed}.part")).unwrap());
    }
}
