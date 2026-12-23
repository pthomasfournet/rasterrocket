//! PDF rasterisation library: PDF pages to pixel buffers, in process.
//!
//! Converts PDF pages to 8-bit grayscale pixel buffers ready for Tesseract OCR
//! (or any other consumer) without writing files or spawning processes.
//! [`RasterOptions`] also selects RGBA or gray and alpha pages over a
//! transparent backdrop,
//! CMYK pages ([`ColorModel::Cmyk`]), 16 bits per sample
//! ([`SampleDepth::Sixteen`]) and the conversion to an ICC output profile
//! ([`OutputProfile`]); [`render_page_bands`] renders a page larger than
//! memory as bands of rows.
//!
//! # Quick start
//!
//! ```rust,no_run
//! use std::path::Path;
//! use rasterrocket::{RasterOptions, raster_pdf};
//!
//! let mut opts = RasterOptions::new(300.0);
//! opts.last_page = 5;
//! opts.deskew = true;
//! for (page_num, result) in raster_pdf(Path::new("scan.pdf"), &opts) {
//!     match result {
//!         Ok(page) => {
//!             // page.pixels.as_u8(): 8-bit grayscale, width × height, top-to-bottom
//!             // page.dpi: pass it to the OCR engine as the source resolution
//!         }
//!         Err(e) => eprintln!("page {page_num}: {e}"),
//!     }
//! }
//! ```
//!
//! To render a PDF already held in memory (e.g. extracted from an archive)
//! without writing a temp file, use [`raster_pdf_from_bytes`] — same iterator
//! contract as [`raster_pdf`], taking owned bytes instead of a path.
//!
//! For Google Cloud Vision pipelines, [`encode_for_gcv`] turns a
//! [`RenderedPage`] into a size-fitted [`GcvImage`] (JPEG bytes + fitting
//! metadata) guaranteed to stay within GCV's request limits; call
//! [`GcvImage::to_base64`] for the inline `content` string — no external
//! image crate, no network guesswork.
//!
//! # OCR integration
//!
//! `rasterrocket` is a rasteriser, not an OCR framework.  For Tesseract, ocrs,
//! Google Cloud Vision, `OpenAI` and Mistral integration patterns — including one
//! Tesseract instance per thread, given the raw pixels — see the project wiki:
//!
//! - [OCR Integration](https://github.com/pthomasfournet/rasterrocket/wiki/OCR-Integration)
//!   (Tesseract via `leptess`, ocrs)
//! - [LLM Vision OCR Integration](https://github.com/pthomasfournet/rasterrocket/wiki/LLM-Vision-OCR-Integration)
//!   (Google Cloud Vision, `OpenAI`, Mistral)
//!
//! # Streaming: render and process pages in parallel
//!
//! For large documents, [`render_channel`] renders several pages ahead on a
//! pool of its own and sends them in page order, so downstream work (e.g.
//! OCR) can start immediately rather than waiting for the full render, and
//! a slow consumer finds the next page ready:
//!
//! ```rust,no_run
//! use std::path::Path;
//! use rasterrocket::{RasterOptions, render_channel};
//!
//! // `rayon` is a transitive dependency of `rasterrocket`; add it explicitly
//! // to your Cargo.toml only if you call rayon APIs directly: rayon = "1"
//! //
//! // Pages render on a private pool of the library and never on a pool of
//! // the caller, so the `recv` loop may run anywhere, inside a rayon pool
//! // too.
//! let mut opts = RasterOptions::new(300.0);
//! opts.deskew = true;
//! let rx = render_channel(Path::new("scan.pdf"), &opts, 4); // 4-page buffer
//! while let Ok((page_num, result)) = rx.recv() {
//!     match result {
//!         Ok(page) => rayon::spawn(move || {
//!             // process page — overlaps with the next render
//!             let _ = (page_num, page.pixels);
//!         }),
//!         Err(e) => eprintln!("page {page_num}: {e}"),
//!     }
//! }
//! // Note: rayon::spawn tasks may still be running here. Use a rayon scope
//! // or channel to join them if you need to wait for all work to complete.
//! ```
//!
//! # Sparse page selection
//!
//! To render only specific pages (e.g. a subset identified by a prior scan),
//! use [`PageSet`]:
//!
//! ```rust,no_run
//! use std::path::Path;
//! use rasterrocket::{PageSet, RasterOptions, raster_pdf};
//!
//! let pages = PageSet::new(vec![1, 5, 23, 100]).unwrap();
//! let mut opts = RasterOptions::new(300.0);
//! opts.deskew = true;
//! opts.pages = Some(pages); // first_page / last_page are then ignored
//! for (page_num, result) in raster_pdf(Path::new("scan.pdf"), &opts) {
//!     // Only pages 1, 5, 23, and 100 are rendered — intermediates are skipped.
//!     match result {
//!         Ok(page) => { /* process page.pixels */ let _ = (page_num, page); }
//!         Err(e) => eprintln!("page {page_num}: {e}"),
//!     }
//! }
//! ```

mod bands;
mod batch;
mod config;
#[cfg(feature = "vaapi")]
pub(crate) mod decode_queue;
mod decoders;
pub mod deskew;
#[cfg(device_pages)]
mod device_init;
#[cfg(device_pages)]
mod device_pages;
mod error;
pub(crate) mod gcv;
pub(crate) mod gpu_init;
mod gray;
mod hold;
mod image_pdf;
mod open;
pub mod ordered;
mod outline;
mod outline_entries;
mod output;
pub(crate) mod page;
mod page_buffer;
mod proof;
#[cfg(any(device_pages, feature = "gpu-icc", feature = "cache"))]
mod registry;
mod render;
mod request;
#[cfg(test)]
mod test_pdf;

use std::path::Path;

/// Development tools of the library's own tests and benchmarks; not part
/// of its stable interface, and changed without notice.
#[doc(hidden)]
pub mod dev {
    use crate::{RasterError, RasterSession, RenderParams};

    /// The paint trace of page `page_num` (1-based) rendered as `params`
    /// describes.
    ///
    /// The trace holds one line of text per painting operation of the
    /// page, in the page's device space at the render's scale, and is the
    /// same whatever band height or region `params` gives.
    ///
    /// # Errors
    ///
    /// As [`crate::render_page_bands`].
    pub fn paint_trace(
        session: &RasterSession,
        page_num: u32,
        params: &RenderParams,
    ) -> Result<String, RasterError> {
        crate::bands::paint_trace(session, page_num, params)
    }

    /// The paint commands the GPU page queue records for page `page_num`
    /// (1-based) rendered as `params` describes, or why it would render
    /// the page on the CPU; the page is not rendered.
    ///
    /// # Errors
    ///
    /// As [`crate::render_page_canvas`], for the page's recording.
    #[cfg(device_pages)]
    pub fn device_page_commands(
        session: &RasterSession,
        page_num: u32,
        params: &RenderParams,
    ) -> Result<Result<gpu::page::PageCommands, &'static str>, RasterError> {
        let page_id = session.resolve_page(page_num)?;
        let geom = session.geometry_by_id(page_id)?;
        crate::render::with_page_job(session, (page_num, page_id), &geom, params, |job, _| {
            crate::device_pages::record(job)
        })
    }

    /// Run `f` with this thread's device pages drawn in bounded bands.
    ///
    /// The device pages rendered on this thread are drawn in horizontal
    /// bands of at most `tile_rows` rows of 16-pixel tiles; the result of
    /// `f` is returned with the bands drawn.  A `tile_rows` of 0 sets no
    /// bound, a page then being banded only past the device's limits.
    #[cfg(device_pages)]
    pub fn with_device_page_bands<R>(tile_rows: u32, f: impl FnOnce() -> R) -> (R, u64) {
        gpu::backend::page_device::with_page_bands(tile_rows, f)
    }

    /// The path and file version of the `d3d10warp.dll` loaded in the
    /// process, or `None` when none is loaded.
    #[cfg(all(windows, feature = "d3d12"))]
    #[must_use]
    pub fn loaded_warp() -> Option<(std::path::PathBuf, String)> {
        gpu::backend::d3d12::D3d12Backend::loaded_warp()
    }
}

pub use bands::{Band, BandBitmap, BandError, render_page_bands};
pub use color::SampleDepth;
pub use config::{
    BackendPolicy, DEFAULT_VAAPI_DEVICE, GPU_PAGE_OPEN_WAIT, ParseBackendPolicyError, SessionConfig,
};
#[cfg(device_pages)]
pub use device_pages::DevicePageCounts;
pub use encode::{OutlineEntry, PdfCompression, PdfInfo};
pub use error::{BudgetExceeded, RasterError};
pub use gcv::{GcvBudget, GcvError, GcvImage, encode_for_gcv};
pub use gray::{rgb_into_gray, rgb_to_gray, rgb16_into_gray16, rgb16_to_gray16};
pub use hold::DeviceHold;
pub use image_pdf::{
    ImagePdfColor, ImagePdfError, ImagePdfOptions, ImagePdfReport, pdf_file_to_image_pdf,
    pdf_to_image_pdf,
};
pub use open::{
    RasterSession, open_session, open_session_from_bytes, open_session_from_reader,
    open_session_from_shared, prescan_session,
};
pub use outline::OutlineItem;
pub use outline_entries::outline_entries;
pub use page::{
    CanvasLayout, DEFAULT_BAND_BYTES, DEFAULT_MAX_PAGE_BYTES, MAX_PX_SIDE,
    gray8_into_rendered_page, gray8_to_rendered_page, gray16_into_rendered_page,
    validate_page_bytes,
};
pub use page_buffer::{PageBuffer, PageInfo};
pub use pdf::{EncryptionError, Password};
pub use pdf_interp::renderer::FinishedCanvas;
pub use pdf_interp::renderer::{
    ContentFailure, DOCUMENT_IMAGE_BUDGET_BYTES, DevicePage, GlyphCounts, GroupSpaceApproximations,
    ImageFailure, MAX_FORM_DEPTH, PageDiagnostics, RenderAbort, ShadingFailure,
};
pub use pdf_interp::resources::{ImageFilter, JpegDraft};
pub use pdf_interp::{
    CanvasSamples, FormType, InvalidRotation, MediaKind, PageBox, PageGeometry, RenderPurpose,
    Rotation, ScriptLocation, UnsupportedFeature,
};
pub use pdf_interp::{
    IntentSet, OutputIntentError, OutputProfile, OutputProfileError, OutputSpace, PreserveBlack,
    ProofIntent, RenderingIntent, WorkingSpace,
};
pub use render::{
    render_page_canvas, render_page_canvas_with_diagnostics, render_page_cmyk, render_page_gray,
    render_page_gray_alpha, render_page_rgb, render_page_rgb_with,
    render_page_rgb_with_diagnostics, render_page_rgba,
};
pub use request::{CancelToken, ColorModel, RenderParams, RenderRegion};

/// The stack, in bytes, of a thread that renders pages.
///
/// The workers of [`render_channel`] have it, and a caller of [`raster_pdf`]
/// or a `render_page_*` function, which render on the calling thread,
/// provides it.  Path flattening, Bézier subdivision and nested forms,
/// patterns, Type 3 glyphs and soft masks recurse, and their depth on
/// hostile input exceeds the 2 MiB default of a spawned thread.
pub const RENDER_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Release the GPU state the calling thread holds: its nvJPEG and
/// nvJPEG2000 decoders, and its CUDA streams, page-locked staging buffers
/// and NPP rotator.
///
/// Call it on every thread of a pool, via `pool.broadcast`, **before**
/// dropping the pool or letting the process exit:
///
/// ```rust,no_run
/// # use rasterrocket::release_gpu_thread_state;
/// # let pool: rayon::ThreadPool = todo!();
/// let _ = pool.broadcast(|_| release_gpu_thread_state());
/// drop(pool);
/// ```
///
/// This state is otherwise destroyed when its thread exits.  A dropped
/// pool's threads are not joined, so they can exit while the process runs
/// its exit handlers, calling into a CUDA driver that has begun its own
/// `atexit` shutdown (undefined behaviour, typically a segfault or hang).
/// A thread's streams also hold their CUDA context: the context of the
/// last session to drop is released only once no thread holds a stream
/// on it.  Each object is created again on the thread's next use.
///
/// `raster_pdf` does not call it: it does not own the pool it renders on.
/// `render_channel` renders on a private pool that is never dropped: the
/// GPU state of its threads lives for the process, is kept for later
/// documents, and is not reached by this function; the threads never exit
/// before the process does.
///
/// # No-op builds
///
/// Without a CUDA feature (`nvjpeg`, `nvjpeg2k`, `gpu-icc`, `cache`,
/// `gpu-deskew`) this function does nothing.  It is always safe to call.
///
/// # Panics
///
/// Never panics.
#[cfg_attr(
    not(any(
        feature = "nvjpeg",
        feature = "nvjpeg2k",
        feature = "gpu-icc",
        feature = "cache",
        feature = "gpu-deskew"
    )),
    expect(
        clippy::missing_const_for_fn,
        reason = "body collapses to empty when no CUDA feature is on"
    )
)]
pub fn release_gpu_thread_state() {
    #[cfg(feature = "nvjpeg")]
    gpu_init::release_nvjpeg_this_thread();
    #[cfg(feature = "nvjpeg2k")]
    gpu_init::release_nvjpeg2k_this_thread();
    #[cfg(any(feature = "gpu-icc", feature = "cache", feature = "gpu-deskew"))]
    gpu::release_thread_state();
}

/// True when the PDF at `path` is encrypted (uses the PDF Standard
/// Security Handler — an `/Encrypt` entry in the trailer).
///
/// A cheap structural probe: only the xref table and trailer are parsed,
/// no objects are decoded and no password is needed.  Returns `false`
/// (rather than erroring) when the file cannot be opened or parsed —
/// callers that need a hard parse error get it from [`open_session`]
/// proper; this probe exists solely so the CLI can decide whether to show
/// its decryption liability prompt without paying a full session open.
#[must_use]
pub fn is_encrypted(path: &Path) -> bool {
    pdf::is_encrypted(path).unwrap_or(false)
}

/// [`is_encrypted`] for a document held in memory, such as one read from
/// standard input; `false` when `bytes` do not parse.
#[must_use]
pub fn is_encrypted_bytes(bytes: &[u8]) -> bool {
    pdf::is_encrypted_bytes(bytes).unwrap_or(false)
}

// ── PageSet ───────────────────────────────────────────────────────────────────

/// A validated, sorted, deduplicated set of 1-based page numbers.
///
/// Constructed via [`PageSet::new`].  Clone is O(1) — the underlying storage is
/// reference-counted.  Use as the [`RasterOptions::pages`] field to render a
/// sparse subset of pages without visiting intermediate ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageSet(std::sync::Arc<[u32]>);

impl PageSet {
    /// Construct a `PageSet` from any collection of 1-based page numbers.
    ///
    /// Accepts `Vec<u32>`, arrays, slices (via `.to_vec()`), and any
    /// `IntoIterator<Item = u32>`.  The input is sorted and deduplicated
    /// before storage.
    ///
    /// # Errors
    ///
    /// Returns [`RasterError::InvalidOptions`] if the resulting set is empty
    /// (all-zeros input counts) or any value is 0.
    pub fn new(pages: impl IntoIterator<Item = u32>) -> Result<Self, RasterError> {
        let mut v: Vec<u32> = pages.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        if v.is_empty() {
            return Err(RasterError::InvalidOptions(
                "PageSet must contain at least one page".to_owned(),
            ));
        }
        if v[0] == 0 {
            return Err(RasterError::InvalidOptions(
                "PageSet contains page 0 — pages are 1-based".to_owned(),
            ));
        }
        Ok(Self(v.into_boxed_slice().into()))
    }

    /// Returns `true` if `page` is in this set.  O(log n).
    #[must_use]
    pub fn contains(&self, page: u32) -> bool {
        self.0.binary_search(&page).is_ok()
    }

    /// The smallest page number in the set.
    ///
    /// # Panics
    ///
    /// Never panics on a correctly constructed `PageSet` — non-emptiness is a
    /// structural invariant enforced by [`PageSet::new`].
    #[must_use]
    pub fn first(&self) -> u32 {
        *self.0.first().expect("PageSet is non-empty by invariant")
    }

    /// The largest page number in the set.
    ///
    /// # Panics
    ///
    /// Never panics on a correctly constructed `PageSet` — non-emptiness is a
    /// structural invariant enforced by [`PageSet::new`].
    #[must_use]
    pub fn last(&self) -> u32 {
        *self.0.last().expect("PageSet is non-empty by invariant")
    }

    /// Number of pages in the set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Iterate the pages in ascending order.
    pub fn iter(&self) -> std::iter::Copied<std::slice::Iter<'_, u32>> {
        self.0.iter().copied()
    }

    /// View the pages as a sorted, deduplicated slice.  O(1).
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }

    /// Always returns `false`.  A `PageSet` is guaranteed non-empty by
    /// construction (see [`PageSet::new`]); this method exists to satisfy the
    /// `clippy::len_without_is_empty` lint.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }
}

impl<'a> IntoIterator for &'a PageSet {
    type Item = u32;
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, u32>>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

// ── Render options & output ───────────────────────────────────────────────────

/// Options controlling how pages are rendered.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent caller-facing switch"
)]
#[non_exhaustive]
pub struct RasterOptions {
    /// Must be > 0.  Pass this same value to Tesseract's `set_source_resolution`
    /// — lying about DPI degrades OCR accuracy because Tesseract uses it for
    /// internal scaling.  Recommended: 300 DPI for scanned documents.
    pub dpi: f32,

    /// First page (1-based, inclusive).  Must be ≥ 1.  Ignored when
    /// [`pages`](Self::pages) is `Some` — the render window is then derived
    /// from the `PageSet` bounds.
    pub first_page: u32,

    /// Last page (1-based, inclusive).  Must be ≥ `first_page`.  If it exceeds
    /// the document's page count, rendering stops at the last page in the
    /// document rather than returning an error.  Ignored when
    /// [`pages`](Self::pages) is `Some`.
    pub last_page: u32,

    /// Straighten gray pages: measure the skew of each by an
    /// intensity-weighted projection-profile sweep (no binarisation
    /// threshold) and rotate it bilinearly, on the GPU via CUDA NPP under
    /// [`BackendPolicy::ForceCuda`] in a build with the `gpu-deskew`
    /// feature, on the CPU otherwise.  Measures skew within ±6.75° to about
    /// `2 / W` radians on a page `W` pixels wide (0.045° for A4 at
    /// 300 dpi); a page without a confident angle, such as a photograph or
    /// a blank page, is left as it is.  The measurement is reported in
    /// [`RenderedPage::skew`].  See [`deskew`] for the method and limits.
    pub deskew: bool,

    /// Sparse page selection.  When `Some`, only the pages in the [`PageSet`]
    /// are rendered and yielded; intermediate pages are skipped without
    /// rendering.  When `None`, all pages in `first_page..=last_page` are
    /// rendered.
    pub pages: Option<PageSet>,

    /// Whether an image or a content stream that cannot be decoded, or
    /// decodes only in part, fails its page; see [`SessionConfig::strict`].
    /// Default `false`: it is skipped (or drawn in part) and reported in [`PageDiagnostics::image_failures`] or
    /// [`PageDiagnostics::content_failures`].
    pub strict: bool,

    /// What the pages are rendered for; see [`SessionConfig::purpose`].
    /// Default [`RenderPurpose::View`].
    pub purpose: RenderPurpose,

    /// Whether annotations are drawn; see [`SessionConfig::annotations`].
    /// Default `true`.
    pub annotations: bool,

    /// Whether glyphs are antialiased; see [`SessionConfig::text_antialias`].
    /// Default `true`.
    pub text_antialias: bool,

    /// Whether paths are antialiased; see [`SessionConfig::vector_antialias`].
    /// Default `true`.
    pub vector_antialias: bool,

    /// Whether a layered scan is drawn as its text layers alone, for OCR;
    /// see [`SessionConfig::text_layers_only`].  Default `false`.  Lossy:
    /// the scan's colours and background are not drawn.
    pub text_layers_only: bool,

    /// Whether overprint is simulated; see [`SessionConfig::overprint`].
    /// Default `false`.
    pub overprint: bool,

    /// Whether an encrypted document may be decrypted; see
    /// [`SessionConfig::decrypt_authorized`].  Default `false`: an encrypted
    /// document is an error.
    pub decrypt_authorized: bool,

    /// Password for an encrypted document; see [`SessionConfig::password`].
    /// Default `None`.  No effect unless
    /// [`decrypt_authorized`](Self::decrypt_authorized) is `true`.
    pub password: Option<Password>,

    /// Whether [`raster_pdf`] and [`render_channel`] copy the file into
    /// memory instead of memory-mapping it; see
    /// [`SessionConfig::read_into_memory`].  Default `false`.  `true` keeps
    /// a truncation of the file by another process from raising `SIGBUS`
    /// during the render.
    pub read_into_memory: bool,

    /// Extra directories of installed fonts, searched before those
    /// `RROCKET_FONT_DIR` names and the standard ones; see
    /// [`SessionConfig::font_dirs`].  Default empty.
    pub font_dirs: Vec<std::path::PathBuf>,

    /// Whether the standard font directories are searched; see
    /// [`SessionConfig::system_fonts`].  Default `true`.
    pub system_fonts: bool,

    /// Host bytes of decoded images kept for reuse by later pages; see
    /// [`SessionConfig::image_budget`].  Default
    /// [`DOCUMENT_IMAGE_BUDGET_BYTES`]; 0 keeps nothing.
    pub image_budget: usize,

    /// The most bytes one page bitmap may hold; see
    /// [`SessionConfig::max_page_bytes`].  Default [`DEFAULT_MAX_PAGE_BYTES`].
    pub max_page_bytes: u64,

    /// The page boundary box each page is measured and rendered on; see
    /// [`SessionConfig::page_box`].  Default [`PageBox::Crop`].
    pub page_box: PageBox,

    /// A rotation added to each page's `/Rotate`; see
    /// [`SessionConfig::rotation`].  Default [`Rotation::None`].
    pub rotation: Rotation,

    /// Whether pages are rendered over a transparent backdrop instead of
    /// white paper.  Default `false`: pages are 8-bit gray.  `true` yields
    /// [`PixelFormat::Rgba8`] pages whose alpha is the page's coverage ×
    /// opacity, colour not premultiplied by it; a pixel nothing paints is
    /// `[0, 0, 0, 0]`.  Incompatible with [`deskew`](Self::deskew).
    pub transparent_background: bool,

    /// Whether the pages of
    /// [`transparent_background`](Self::transparent_background) are gray
    /// and alpha instead of RGBA.  Default `false`.  `true` yields
    /// [`PixelFormat::GrayAlpha8`] pages, or [`PixelFormat::GrayAlpha16`]
    /// at [`depth`](Self::depth) 16: the gray of the RGBA page's colour
    /// (see [`render_page_gray_alpha`]) beside its alpha, unchanged and
    /// not premultiplied.  Needs
    /// [`transparent_background`](Self::transparent_background); refused
    /// with an RGB [`output_profile`](Self::output_profile).
    pub gray_alpha: bool,

    /// The depth of the pages' samples (see [`RenderParams::depth`]).
    /// Default [`SampleDepth::Eight`]; [`SampleDepth::Sixteen`] yields
    /// [`PixelFormat::Gray16`] pages, or [`PixelFormat::Rgba16`] (or
    /// [`PixelFormat::GrayAlpha16`]) over a transparent backdrop, of
    /// [`Pixels::U16`].  Incompatible with
    /// [`deskew`](Self::deskew).
    pub depth: SampleDepth,

    /// The ICC profile the pages are converted to; see
    /// [`SessionConfig::output_profile`].  Default `None`.  The gray pages
    /// take a gray profile, the RGBA pages of
    /// [`transparent_background`](Self::transparent_background) an RGB one
    /// (a gray one under [`gray_alpha`](Self::gray_alpha)),
    /// the CMYK pages of [`color`](Self::color) a CMYK one.
    pub output_profile: Option<std::sync::Arc<OutputProfile>>,

    /// The rendering intent of the conversion to
    /// [`output_profile`](Self::output_profile); see
    /// [`RenderParams::intent`].  Default `None`.
    pub intent: Option<RenderingIntent>,

    /// Whether the conversion to [`output_profile`](Self::output_profile)
    /// compensates the black point; see
    /// [`RenderParams::black_point_compensation`].  Default `false`.
    pub black_point_compensation: bool,

    /// The preservation of black in the conversion of another CMYK
    /// profile's ink to [`output_profile`](Self::output_profile)'s; see
    /// [`RenderParams::preserve_black`].  Default `None`.
    pub preserve_black: Option<PreserveBlack>,

    /// Soft-proof every page against its output intent; see
    /// [`SessionConfig::proof`].  Default `None`.  Incompatible with
    /// [`transparent_background`](Self::transparent_background) and CMYK
    /// [`color`](Self::color).
    pub proof: Option<ProofIntent>,

    /// The colour model of the pages (see [`RenderParams::color`]).
    /// Default [`ColorModel::Rgb`]: gray pages, or RGBA over a transparent
    /// backdrop; [`ColorModel::Cmyk`] yields [`PixelFormat::Cmyk8`] pages,
    /// or [`PixelFormat::Cmyk16`] at [`depth`](Self::depth) 16.
    /// Incompatible with [`deskew`](Self::deskew) and
    /// [`transparent_background`](Self::transparent_background).
    pub color: ColorModel,

    /// Cancellation flag polled while each page renders; default `None`.
    ///
    /// Once it is raised, the page in progress stops before its next
    /// content-stream operator and is yielded as [`RasterError::Cancelled`],
    /// and the iteration (or channel) then ends: no later page is yielded,
    /// and the iterator renders none.  [`render_channel`] yields the next
    /// page it sends as cancelled, a page it had rendered ahead included.
    pub cancel: Option<CancelToken>,

    /// How many pages [`render_channel`] may begin past the first page it
    /// has not yet sent; [`raster_pdf`] and [`raster_pdf_from_bytes`]
    /// render one page at a time and ignore it.
    ///
    /// The pages begun render at once on the channel's render pool and are
    /// sent in page order, so a channel holds up to `capacity` plus this
    /// many rendered pages until they are received.  `None` (the default)
    /// is [`ordered::default_window`] of the render pool, two pages a
    /// thread; `Some(1)` renders one page at a time.
    pub lookahead: Option<std::num::NonZeroUsize>,

    /// Decode JPEG images approximately where it saves work; see
    /// [`RenderParams::jpeg_draft`].  Default `false`: every JPEG is
    /// decoded exactly.  `true` decodes a JPEG drawn at 1/2, 1/4 or 1/8
    /// of its size or less at that size ([`JpegDraft::Scaled`]).  Pixels
    /// change; meant for OCR and previews.
    pub draft_jpeg: bool,
}

impl RasterOptions {
    /// Options for rendering every page at `dpi`, every other field at its
    /// [`Default`] value.
    ///
    /// The struct is `#[non_exhaustive]`: start from this or from
    /// [`RasterOptions::default`] and assign the fields to change.
    #[must_use]
    pub fn new(dpi: f32) -> Self {
        Self {
            dpi,
            ..Self::default()
        }
    }
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            dpi: 300.0,
            first_page: 1,
            last_page: u32::MAX,
            deskew: false,
            pages: None,
            strict: false,
            purpose: RenderPurpose::View,
            annotations: true,
            text_antialias: true,
            vector_antialias: true,
            text_layers_only: false,
            overprint: false,
            decrypt_authorized: false,
            password: None,
            read_into_memory: false,
            font_dirs: Vec::new(),
            system_fonts: true,
            image_budget: DOCUMENT_IMAGE_BUDGET_BYTES,
            max_page_bytes: DEFAULT_MAX_PAGE_BYTES,
            page_box: PageBox::Crop,
            rotation: Rotation::None,
            transparent_background: false,
            gray_alpha: false,
            depth: SampleDepth::Eight,
            output_profile: None,
            intent: None,
            black_point_compensation: false,
            preserve_black: None,
            proof: None,
            color: ColorModel::Rgb,
            cancel: None,
            lookahead: None,
            draft_jpeg: false,
        }
    }
}

/// The layout of the pixels of a [`RenderedPage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelFormat {
    /// One byte of gray per pixel, 0 black.
    Gray8,
    /// Four bytes per pixel, `[R, G, B, A]` in sRGB; alpha 0 is
    /// transparent and the colour is not premultiplied by it.
    Rgba8,
    /// Three bytes per pixel, `[R, G, B]` in sRGB.  Written by
    /// [`PageBuffer::render_rgb_into`]; a [`RenderedPage`] is never in it.
    Rgb8,
    /// One 16-bit sample of gray per pixel, 0 black.
    Gray16,
    /// Two bytes per pixel, `[Y, A]`, gray 0 black; alpha 0 is
    /// transparent and the gray is not premultiplied by it.
    GrayAlpha8,
    /// Two 16-bit samples per pixel, `[Y, A]`, alpha not premultiplied.
    GrayAlpha16,
    /// Three 16-bit samples per pixel, `[R, G, B]` in sRGB.
    Rgb16,
    /// Four 16-bit samples per pixel, `[R, G, B, A]` in sRGB, alpha not
    /// premultiplied.
    Rgba16,
    /// Four bytes per pixel, `[C, M, Y, K]`, 0 no ink.
    Cmyk8,
    /// Four 16-bit samples per pixel, `[C, M, Y, K]`, 0 no ink.
    Cmyk16,
}

impl PixelFormat {
    /// Bytes per pixel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        self.samples_per_pixel() * self.depth().bytes() as usize
    }

    /// Samples per pixel.
    #[must_use]
    pub const fn samples_per_pixel(self) -> usize {
        match self {
            Self::Gray8 | Self::Gray16 => 1,
            Self::GrayAlpha8 | Self::GrayAlpha16 => 2,
            Self::Rgb8 | Self::Rgb16 => 3,
            Self::Rgba8 | Self::Rgba16 | Self::Cmyk8 | Self::Cmyk16 => 4,
        }
    }

    /// The depth of the samples.
    #[must_use]
    pub const fn depth(self) -> SampleDepth {
        match self {
            Self::Gray8 | Self::GrayAlpha8 | Self::Rgb8 | Self::Rgba8 | Self::Cmyk8 => {
                SampleDepth::Eight
            }
            Self::Gray16 | Self::GrayAlpha16 | Self::Rgb16 | Self::Rgba16 | Self::Cmyk16 => {
                SampleDepth::Sixteen
            }
        }
    }
}

/// The samples of a [`RenderedPage`], of its format's depth.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Pixels {
    /// 8-bit samples.
    U8(Vec<u8>),
    /// 16-bit samples, native-endian in memory.
    U16(Vec<u16>),
}

impl Pixels {
    /// The 8-bit samples; `None` for 16-bit ones.
    #[must_use]
    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(v) => Some(v),
            Self::U16(_) => None,
        }
    }

    /// The 16-bit samples; `None` for 8-bit ones.
    #[must_use]
    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::U16(v) => Some(v),
            Self::U8(_) => None,
        }
    }

    /// The number of samples.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }

    /// Whether there are no samples.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes the samples occupy.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len() * 2,
        }
    }
}

/// A single rendered page: 8-bit grayscale pixels, RGBA or gray and alpha
/// pixels when rendered over a transparent backdrop, or CMYK pixels under
/// [`ColorModel::Cmyk`].
#[derive(Debug)]
#[non_exhaustive]
pub struct RenderedPage {
    /// Page number (1-based).
    pub page_num: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The samples in [`format`](Self::format), tightly packed
    /// (`width * format.samples_per_pixel()` a row), top-to-bottom,
    /// left-to-right: [`Pixels::U8`] for an 8-bit format, [`Pixels::U16`]
    /// for a 16-bit one.  Holds `width * height * format.samples_per_pixel()`
    /// samples: `width * height` for the default gray pages.
    pub pixels: Pixels,
    /// The layout of [`pixels`](Self::pixels): [`PixelFormat::Gray8`], or
    /// [`PixelFormat::Rgba8`] under [`RasterOptions::transparent_background`]
    /// ([`PixelFormat::GrayAlpha8`] with [`RasterOptions::gray_alpha`]),
    /// or [`PixelFormat::Cmyk8`] under [`ColorModel::Cmyk`];
    /// [`PixelFormat::Gray16`], [`PixelFormat::Rgba16`],
    /// [`PixelFormat::GrayAlpha16`] and [`PixelFormat::Cmyk16`] at
    /// [`RasterOptions::depth`] 16.
    pub format: PixelFormat,
    /// Physical resolution of the bitmap in pixels per inch (`opts.dpi`).
    ///
    /// The page's size includes its `/UserUnit` (ISO 32000-2 §14.11.2), so a
    /// render at `opts.dpi` has `opts.dpi` pixels per physical inch whatever
    /// the unit.  Pass this value to `tesseract::set_source_resolution`:
    /// Tesseract scales its features by it, and without the call it assumes
    /// 70 DPI, which severely degrades recognition.
    pub dpi: f32,
    /// Lightweight metadata collected at zero extra cost during rendering.
    ///
    /// Use this to route pages to different OCR configurations — e.g. skip deskew
    /// on `has_vector_text = true` pages, or send only the pages without
    /// [`PageDiagnostics::has_visible_text`] to OCR.
    pub diagnostics: PageDiagnostics,
    /// The skew [`RasterOptions::deskew`] measured and, when at least
    /// [`deskew::MIN_CORRECT_DEG`], corrected.  `None` when deskew is off or
    /// the page has no confident angle, which leaves the page as rendered.
    pub skew: Option<deskew::Skew>,
}

// ── Top-level render entry points ─────────────────────────────────────────────

/// Render a range of pages from a PDF file.
///
/// Returns an iterator yielding `(page_num, Result<RenderedPage, RasterError>)`
/// for each page in `opts.first_page..=opts.last_page`.  A per-page error does
/// not abort remaining pages — the caller decides whether to skip or propagate.
///
/// GPU resources are initialised lazily on first use and reused across pages.
/// Backend selection follows [`SessionConfig::default`]: the policy
/// `PDF_RASTER_BACKEND` names, else [`BackendPolicy::Auto`], which renders on
/// the CPU unless a GPU kernel is enabled by its threshold.  Use
/// [`open_session`] + [`render_page_rgb`] directly when you need explicit
/// [`SessionConfig`] control.
///
/// # Errors
///
/// - [`RasterError::InvalidOptions`] — `opts` violates documented constraints.
/// - [`RasterError::Pdf`] — document cannot be opened or parsed.
/// - [`RasterError::PageOutOfRange`] — requested page exceeds the document.
/// - [`RasterError::PageDegenerate`] / [`RasterError::PageTooLarge`] /
///   [`RasterError::PageExceedsCeiling`] — malformed geometry, or a page
///   beyond the byte budget or the side ceiling at the requested scale.
/// - [`RasterError::PageAllocationFailed`] — the allocator refused a bitmap
///   the page's render needs, within the limits: its page bitmap, or a
///   transparency group, soft mask, knockout coverage, tiling-pattern or
///   Type 3 glyph bitmap drawn on it, or a snapshot of the canvas.  Under
///   Linux's default overcommit a large allocation is seldom refused; the
///   process can instead be stopped by the out-of-memory killer when the
///   memory is touched.
/// - [`RasterError::Deskew`] — deskew was asked of a page larger than
///   [`deskew::DESKEW_MAX_SIDE`]; a failed GPU rotation under a forced CUDA
///   backend is [`RasterError::BackendUnavailable`].
/// - [`RasterError::BackendUnavailable`] — `PDF_RASTER_BACKEND` requested a
///   forced backend (e.g. `cuda`, `vulkan`) and that backend's runtime
///   is unavailable.  Cannot occur if the env var is unset or `auto`.
///
/// Per-page render errors are yielded as `(page_num, Err(...))` and the
/// iterator advances to the next page.  If the renderer panics on a page,
/// the panic propagates out of `Iterator::next` — this iterator does not
/// catch panics.  Use [`render_channel`] for panic-isolated delivery under
/// `panic = "unwind"` builds.
pub fn raster_pdf(
    path: &Path,
    opts: &RasterOptions,
) -> impl Iterator<Item = (u32, Result<RenderedPage, RasterError>)> + use<> {
    batch::render_pages(path, opts)
}

/// Render a range of pages from an in-memory PDF (no file path).
///
/// Identical to [`raster_pdf`] but takes owned PDF bytes — for callers that
/// already hold the document (e.g. a PDF extracted from an archive) and want to
/// avoid writing a temp file.  Backend selection follows
/// [`SessionConfig::default`].
///
/// # Errors
///
/// Same as [`raster_pdf`]; [`RasterError::Pdf`] if `bytes` is not a parseable
/// PDF.  An encrypted document is decrypted in process under the same
/// options as [`raster_pdf`].
pub fn raster_pdf_from_bytes(
    bytes: Vec<u8>,
    opts: &RasterOptions,
) -> impl Iterator<Item = (u32, Result<RenderedPage, RasterError>)> + use<> {
    batch::render_pages_from_bytes(bytes, opts)
}

/// Render a range of pages concurrently using a bounded sync channel.
///
/// Spawns a background thread (named `rasterrocket-channel`) that renders
/// pages ahead of the consumer and sends each `(page_num,
/// Result<RenderedPage, RasterError>)` to the returned
/// [`Receiver`](std::sync::mpsc::Receiver) in ascending page order.
///
/// `capacity` is the maximum number of rendered pages buffered in the
/// channel before the producer blocks.  Use `2`–`8` for typical OCR
/// pipelines.  `capacity = 0` is silently raised to `1`.  Dropping the
/// receiver stops the producer: pages not yet begun are not rendered, and
/// the pages rendering finish and are discarded.
///
/// # Lookahead
///
/// Up to [`RasterOptions::lookahead`] pages past the first page not yet
/// sent render at once (by default [`ordered::default_window`] of the
/// render pool: two pages a thread); a page rendered before its
/// predecessors waits for them, so delivery stays in page order.  A
/// consumer slower than one page render therefore still finds the next
/// page ready while the pool has threads to spare.  `Some(1)` renders one
/// page at a time.
///
/// # Memory
///
/// Each open channel holds one OS thread, its open document, and up to
/// `capacity + lookahead` rendered pages until they are received, each
/// the size of its canvas (`width × height × bytes per pixel`, e.g.
/// 8.4 MB for a US-letter page at 300 dpi gray, 33.7 MB at 300 dpi RGBA),
/// plus the transient memory of the pages rendering.  Memory therefore
/// grows with the lookahead and with the number of channels open at once:
/// lower `lookahead` on a host with many threads and large pages, and
/// drain or drop the channels you are not reading.
///
/// # Threads
///
/// Each call drives its document from a thread of its own
/// (`rasterrocket-channel`), the only thread that waits on a full channel.
/// Pages render on a private rayon pool built on first use
/// (`rasterrocket-render-N`, as many threads as rayon's global pool has then,
/// following `RAYON_NUM_THREADS` or an embedder's `build_global`, fixed from
/// then on), which every open channel shares and which runs nothing else,
/// the parallel work inside a page (the [`deskew`](RasterOptions::deskew)
/// sweep) included.  The receiver may therefore be drained anywhere, from
/// inside any rayon pool too, with any number of channels open; all of
/// them together use at most the private pool's threads.
///
/// # Errors delivered through the channel
///
/// - Invalid options → `(1, Err(RasterError::InvalidOptions(...)))`, channel closes.
/// - File open failure → `(1, Err(RasterError::Pdf(...)))`, channel closes.
/// - Forced backend unavailable (e.g. `PDF_RASTER_BACKEND=cuda` with no
///   CUDA driver) → `(1, Err(RasterError::BackendUnavailable(...)))`,
///   channel closes.
/// - Render thread or render pool not started →
///   `(1, Err(RasterError::BackendUnavailable(...)))`, channel closes.
/// - Per-page render errors → `(page_num, Err(...))`, rendering of
///   subsequent pages continues.
/// - Cancellation through [`RasterOptions::cancel`] → the pages already in
///   the channel and the one being sent arrive as they are; the next page
///   sent after the token is raised is `(page_num,
///   Err(RasterError::Cancelled))`, whether it had finished rendering or
///   not, and the channel closes.
/// - Per-page panics → delivered as `(page_num, Err(RasterError::RenderPanic
///   { .. }))` and rendering continues, **but only under `panic = "unwind"`
///   builds** (test profiles, and embedders that override the panic strategy).
///   Under the crate's default `panic = "abort"` release profile a panicking
///   page aborts the entire process before any recovery is possible.
///   Panic-freedom on the supported corpus is pursued by hardening the
///   renderer to return errors rather than panicking.
#[must_use]
pub fn render_channel(
    path: &Path,
    opts: &RasterOptions,
    capacity: usize,
) -> std::sync::mpsc::Receiver<(u32, Result<RenderedPage, RasterError>)> {
    batch::render_channel(path, opts, capacity)
}

#[cfg(test)]
mod page_set_tests {
    use super::*;

    #[test]
    fn empty_input_is_rejected() {
        assert!(matches!(
            PageSet::new(vec![]),
            Err(RasterError::InvalidOptions(_))
        ));
    }

    #[test]
    fn zero_page_is_rejected() {
        assert!(matches!(
            PageSet::new(vec![0, 1, 2]),
            Err(RasterError::InvalidOptions(_))
        ));
    }

    #[test]
    fn valid_input_is_accepted() {
        let ps = PageSet::new(vec![3, 1, 2]).unwrap();
        assert_eq!(ps.first(), 1);
        assert_eq!(ps.last(), 3);
        assert_eq!(ps.len(), 3);
        assert!(!ps.is_empty());
    }

    #[test]
    fn duplicates_are_deduplicated() {
        let ps = PageSet::new(vec![2, 1, 2, 3, 1]).unwrap();
        assert_eq!(ps.len(), 3);
    }

    #[test]
    fn contains_works() {
        let ps = PageSet::new(vec![1, 5, 10]).unwrap();
        assert!(ps.contains(1));
        assert!(ps.contains(5));
        assert!(ps.contains(10));
        assert!(!ps.contains(2));
        assert!(!ps.contains(11));
    }

    #[test]
    fn clone_is_cheap() {
        let ps = PageSet::new(vec![1, 2, 3]).unwrap();
        let ps2 = ps.clone();
        // Both point to the same allocation — Arc pointer equality
        assert!(std::ptr::eq(ps.0.as_ptr(), ps2.0.as_ptr()));
    }

    #[test]
    fn sole_zero_is_rejected() {
        assert!(matches!(
            PageSet::new(vec![0u32]),
            Err(RasterError::InvalidOptions(_))
        ));
    }

    #[test]
    fn single_max_page_is_accepted() {
        let ps = PageSet::new(vec![u32::MAX]).unwrap();
        assert_eq!(ps.first(), u32::MAX);
        assert_eq!(ps.last(), u32::MAX);
        assert_eq!(ps.len(), 1);
        assert!(!ps.is_empty());
        assert!(ps.contains(u32::MAX));
        assert!(!ps.contains(u32::MAX - 1));
    }

    #[test]
    fn accepts_iterator_input() {
        // IntoIterator covers slices, arrays, ranges, etc.
        let ps = PageSet::new([3u32, 1, 2]).unwrap();
        assert_eq!(ps.len(), 3);
        assert_eq!(ps.first(), 1);
    }

    #[test]
    fn equality_is_value_based() {
        let a = PageSet::new(vec![1, 2, 3]).unwrap();
        let b = PageSet::new([3u32, 1, 2]).unwrap(); // same content, different origin
        assert_eq!(a, b);
    }

    #[test]
    fn raster_options_with_pages_none_is_valid() {
        let opts = RasterOptions {
            dpi: 150.0,
            last_page: 5,
            ..RasterOptions::default()
        };
        assert!(opts.pages.is_none());
        let default_opts = RasterOptions::default();
        assert_eq!(default_opts.dpi, 300.0);
        assert_eq!(default_opts.first_page, 1);
        assert_eq!(default_opts.last_page, u32::MAX);
        assert!(!default_opts.deskew);
        assert!(default_opts.pages.is_none());
    }

    #[test]
    fn raster_options_with_pages_some_is_valid() {
        let ps = PageSet::new(vec![1, 3, 5]).unwrap();
        let opts = RasterOptions {
            dpi: 150.0,
            last_page: 5,
            pages: Some(ps),
            ..RasterOptions::default()
        };
        assert!(opts.pages.is_some());
    }
}
