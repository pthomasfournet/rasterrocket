//! `pdf_to_image_pdf` turns a document into a PDF of page images: the
//! output holds the pages' pixels, sizes and outline and nothing else of
//! the source, and its bytes depend on the input and options alone.

#[expect(
    dead_code,
    reason = "each test binary compiles all shared helpers and uses a subset"
)]
mod common;

use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::sync::Arc;

use common::{assemble_pdf, stream_object};
use rasterrocket::{
    BackendPolicy, CancelToken, ImagePdfColor, ImagePdfError, ImagePdfOptions, ImagePdfReport,
    OutlineEntry, OutlineItem, OutputProfile, PdfCompression, RasterOptions, RasterSession,
    SessionConfig, open_session_from_bytes, outline_entries, pdf_file_to_image_pdf,
    pdf_to_image_pdf, render_page_gray,
};

/// The page sizes of [`source`], in points.
const SIZES: [(f64, f64); 3] = [(200.0, 100.0), (100.4, 300.7), (612.0, 792.0)];

/// A text line in a standard font over a filled square.
const CONTENT: &[u8] = b"0 g 10 10 30 30 re f BT /F1 18 Tf 10 60 Td (Page text) Tj ET";

/// A three-page document of the sizes [`SIZES`] whose page streams are
/// `contents`, each a stream object body.  It has a font, a link
/// annotation, an information dictionary, an XMP stream, a file
/// identifier, and the outline `Part {Ch1 → page 1, Ch2 → page 2}`,
/// `End → page 3`, `Web`, where `Part` has no destination and `Web` opens
/// a URI.
fn source_with(contents: [Vec<u8>; 3]) -> Vec<u8> {
    let page = |(w, h): (f64, f64), content: u32, extra: &str| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Contents {content} 0 R \
             /Resources << /Font << /F1 9 0 R >> >> {extra} >>"
        )
        .into_bytes()
    };
    let [first, second, third] = contents;
    let mut pdf = assemble_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 13 0 R /Metadata 12 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_vec(),
        page(SIZES[0], 6, "/Annots [10 0 R]"),
        page(SIZES[1], 7, ""),
        page(SIZES[2], 8, ""),
        first,
        second,
        third,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [10 10 40 40] \
          /A << /S /URI /URI (http://example.invalid/SECRET-LINK) >> >>"
            .to_vec(),
        b"<< /Author (SECRET-AUTHOR) /Title (SECRET-TITLE) >>".to_vec(),
        stream_object(
            "/Type /Metadata /Subtype /XML",
            b"<x:xmpmeta>SECRET-XMP</x:xmpmeta>",
        ),
        b"<< /Type /Outlines /First 14 0 R /Last 18 0 R /Count 3 >>".to_vec(),
        b"<< /Title (Part) /Parent 13 0 R /Next 17 0 R /First 15 0 R /Last 16 0 R /Count 2 >>"
            .to_vec(),
        b"<< /Title (Ch1) /Parent 14 0 R /Next 16 0 R /Dest [3 0 R /Fit] >>".to_vec(),
        b"<< /Title (Ch2) /Parent 14 0 R /Prev 15 0 R /Dest [4 0 R /Fit] >>".to_vec(),
        b"<< /Title (End) /Parent 13 0 R /Prev 14 0 R /Next 18 0 R /Dest [5 0 R /Fit] >>".to_vec(),
        b"<< /Title (Web) /Parent 13 0 R /Prev 17 0 R \
          /A << /S /URI /URI (http://example.invalid/SECRET-WEB) >> >>"
            .to_vec(),
    ]);
    // The trailer follows the cross-reference table, so no offset moves.
    let root = b"/Root 1 0 R";
    let at = pdf
        .windows(root.len())
        .rposition(|w| w == root)
        .expect("trailer");
    let extra = b" /Info 11 0 R /ID [<5345435245542D4944> <5345435245542D4944>]";
    drop(pdf.splice(at + root.len()..at + root.len(), extra.iter().copied()));
    pdf
}

/// [`source_with`] every page drawing [`CONTENT`].
fn source() -> Vec<u8> {
    source_with([
        stream_object("", CONTENT),
        stream_object("", CONTENT),
        stream_object("", CONTENT),
    ])
}

fn open(pdf: Vec<u8>) -> RasterSession {
    open_session_from_bytes(pdf, &SessionConfig::with_policy(BackendPolicy::CpuOnly)).expect("open")
}

/// Options at 72 dpi, so a page of the source is a point a pixel.
fn options() -> ImagePdfOptions {
    ImagePdfOptions::new(72.0)
}

fn convert(options: &ImagePdfOptions) -> (Vec<u8>, ImagePdfReport) {
    pdf_to_image_pdf(&open(source()), Vec::new(), options).expect("image PDF")
}

/// The number of places `needle` occurs at in `bytes`.
fn count(bytes: &[u8], needle: &str) -> usize {
    bytes
        .windows(needle.len())
        .filter(|w| *w == needle.as_bytes())
        .count()
}

fn item(title: &str, page: u32, level: u32) -> OutlineItem {
    OutlineItem {
        title: title.to_owned(),
        page: Some(page),
        level,
    }
}

#[test]
fn the_output_holds_images_an_outline_and_nothing_else() {
    let (out, report) = convert(&options());
    assert_eq!(report.pages, 3);
    for absent in [
        "/Font",
        "/Annots",
        "/EmbeddedFiles",
        "/Metadata",
        "/ID",
        "/Info",
        "/URI",
        "SECRET-",
        "5345435245542D4944",
    ] {
        assert_eq!(count(&out, absent), 0, "{absent} in the output");
    }
    assert_eq!(count(&out, "/Subtype/Image"), 3);
    assert_eq!(count(&out, "/XObject<</Im0 "), 3);
    assert_eq!(count(&out, " Do"), 3);
    for (w, h) in ["200 0 0 100", "100.4 0 0 300.7", "612 0 0 792"]
        .iter()
        .zip(SIZES)
    {
        let content = format!("stream\nq {w} 0 0 cm /Im0 Do Q\nendstream");
        assert_eq!(count(&out, &content), 1, "content of the {h:?} page");
    }
    assert_eq!(count(&out, "/Outlines "), 1);
}

#[test]
fn pages_keep_count_order_and_size() {
    for dpi in [72.0, 150.0] {
        let (out, _) = convert(&ImagePdfOptions::new(dpi));
        let reopened = open(out);
        assert_eq!(reopened.total_pages(), 3);
        for (page, (width, height)) in (1..).zip(SIZES) {
            let geom = reopened.page_geometry(page).expect("geometry");
            assert!(
                (geom.width_pts - width).abs() < 1e-4 && (geom.height_pts - height).abs() < 1e-4,
                "page {page} at {dpi} dpi is {} × {}",
                geom.width_pts,
                geom.height_pts
            );
        }
    }
}

#[test]
fn the_outline_is_copied_by_page() {
    let (out, report) = convert(&options());
    assert_eq!(
        open(out).outline(),
        [
            item("Part", 1, 0),
            item("Ch1", 1, 1),
            item("Ch2", 2, 1),
            item("End", 3, 0),
        ]
    );
    assert_eq!(report.outline_entries, 4);
    assert_eq!(report.outline_dropped, 1);
}

#[test]
fn an_outline_is_copied_only_when_asked() {
    let mut options = options();
    options.copy_outline = false;
    let (out, report) = convert(&options);
    assert_eq!(count(&out, "/Outlines"), 0);
    assert_eq!(open(out).outline(), []);
    assert_eq!((report.outline_entries, report.outline_dropped), (0, 0));
}

#[test]
fn information_comes_from_the_options_only() {
    let mut options = options();
    options.info.title = Some("Kept".to_owned());
    let (out, _) = convert(&options);
    assert_eq!(count(&out, "/Title(Kept)"), 1);
    assert_eq!(count(&out, "/Info "), 1);
    assert_eq!(count(&out, "/Producer"), 0);
    assert_eq!(count(&out, "/Author"), 0);
    assert_eq!(count(&out, "SECRET-"), 0);
}

#[test]
fn the_window_and_thread_count_do_not_change_the_bytes() {
    let windowed = |window: usize| {
        let mut options = options();
        options.window = NonZeroUsize::new(window);
        convert(&options).0
    };
    let default = convert(&options()).0;
    assert!(default == windowed(1), "a window of 1");
    assert!(default == windowed(2), "a window of 2");
    assert!(default == windowed(8), "a window of 8");
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(|| convert(&options()).0);
    assert!(default == single, "one thread");
    let several = rayon::ThreadPoolBuilder::new()
        .num_threads(5)
        .build()
        .expect("pool")
        .install(|| windowed(3));
    assert!(default == several, "five threads");
    assert!(default == convert(&options()).0, "a second run");
}

#[test]
fn gray_and_rgb_and_jpeg_pages_render_back() {
    for (color, compression, space, filter) in [
        (
            ImagePdfColor::Gray,
            PdfCompression::Flate,
            "/DeviceGray",
            "/FlateDecode",
        ),
        (
            ImagePdfColor::Rgb,
            PdfCompression::Flate,
            "/DeviceRGB",
            "/FlateDecode",
        ),
        (
            ImagePdfColor::Gray,
            PdfCompression::Jpeg { quality: 80 },
            "/DeviceGray",
            "/DCTDecode",
        ),
        (
            ImagePdfColor::Rgb,
            PdfCompression::Jpeg { quality: 80 },
            "/DeviceRGB",
            "/DCTDecode",
        ),
    ] {
        let mut options = options();
        options.color = color;
        options.compression = compression;
        let (out, _) = convert(&options);
        assert_eq!(count(&out, space), 3, "{color:?} {compression:?}");
        assert_eq!(count(&out, filter), 3, "{color:?} {compression:?}");
        let reopened = open(out);
        for page in 1..=3 {
            let rendered = render_page_gray(&reopened, page, &RasterOptions::new(72.0))
                .unwrap_or_else(|e| panic!("{color:?} {compression:?} page {page}: {e}"));
            let pixels = rendered.pixels.as_u8().expect("8-bit page");
            assert!(
                pixels.iter().any(|&p| p < 64) && pixels.iter().any(|&p| p > 192),
                "{color:?} {compression:?} page {page} is uniform"
            );
        }
    }
}

#[test]
fn a_failing_page_fails_the_call_and_is_named() {
    // A page none of whose content streams decode does not render.
    let undecodable = || stream_object("/Filter /FooDecode", b"hello");
    let pdf = source_with([stream_object("", CONTENT), undecodable(), undecodable()]);
    for window in [1, 8] {
        let mut options = options();
        options.window = NonZeroUsize::new(window);
        match pdf_to_image_pdf(&open(pdf.clone()), Vec::new(), &options) {
            Err(ImagePdfError::Page { page: 2, .. }) => {}
            other => panic!("window {window}: expected page 2 to fail, got {other:?}"),
        }
    }
}

#[test]
fn a_call_cancelled_beforehand_writes_nothing() {
    let token = CancelToken::new();
    token.cancel();
    let mut options = options();
    options.cancel = Some(token);
    let mut out = Vec::new();
    let result = pdf_to_image_pdf(&open(source()), &mut out, &options);
    assert!(
        matches!(result, Err(ImagePdfError::Cancelled)),
        "{:?}",
        result.map(|(_, report)| report)
    );
    assert!(out.is_empty(), "{} bytes written", out.len());
}

/// A sink that raises `token` once it holds more than `after` bytes.
struct Cancelling {
    bytes: usize,
    after: usize,
    token: CancelToken,
}

impl Write for Cancelling {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes += buf.len();
        if self.bytes > self.after {
            self.token.cancel();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_call_cancelled_between_windows_returns_cancelled() {
    // More bytes than precede the first page, and fewer than end it.
    const IN_THE_FIRST_PAGE: usize = 64;
    let whole = convert(&options()).0.len();

    // The token is raised by the bytes of the first window, one page.
    let token = CancelToken::new();
    let mut options = options();
    options.cancel = Some(token.clone());
    options.window = NonZeroUsize::new(1);
    let mut sink = Cancelling {
        bytes: 0,
        after: IN_THE_FIRST_PAGE,
        token,
    };
    let result = pdf_to_image_pdf(&open(source()), &mut sink, &options);
    assert!(
        matches!(result, Err(ImagePdfError::Cancelled)),
        "{:?}",
        result.map(|(_, report)| report)
    );
    assert!(
        sink.bytes > IN_THE_FIRST_PAGE && sink.bytes < whole,
        "{} of {whole} bytes written",
        sink.bytes
    );
}

#[test]
fn an_unusable_resolution_is_an_options_error_and_writes_nothing() {
    for dpi in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -72.0] {
        for color in [ImagePdfColor::Gray, ImagePdfColor::Rgb] {
            let mut options = ImagePdfOptions::new(dpi);
            options.color = color;
            let mut out = Vec::new();
            match pdf_to_image_pdf(&open(source()), &mut out, &options) {
                Err(ImagePdfError::Options(why)) => assert!(why.contains("dpi"), "{why}"),
                other => panic!("{dpi} dpi {color:?}: {:?}", other.map(|(_, report)| report)),
            }
            assert!(out.is_empty(), "{dpi} dpi: {} bytes written", out.len());
        }
    }
}

#[test]
fn a_document_without_pages_is_empty() {
    let pdf = assemble_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [] /Count 0 >>".to_vec(),
    ]);
    let mut out = Vec::new();
    let result = pdf_to_image_pdf(&open(pdf), &mut out, &options());
    assert!(
        matches!(result, Err(ImagePdfError::Empty)),
        "{:?}",
        result.map(|(_, report)| report)
    );
    assert!(out.is_empty(), "{} bytes written", out.len());
}

#[test]
fn the_outline_mapping_gives_the_writer_s_entries() {
    let (entries, dropped): (Vec<OutlineEntry>, u32) =
        outline_entries(&[item("Only", 2, 0)], |page| {
            usize::try_from(page).ok()?.checked_sub(1)
        });
    assert_eq!(dropped, 0);
    assert_eq!(entries.len(), 1);
    assert_eq!(
        (entries[0].title.as_str(), entries[0].page, entries[0].level),
        ("Only", 1, 0)
    );
}

/// A sink that takes `left` bytes and fails every write after them.
struct Failing {
    left: usize,
}

impl Write for Failing {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.left == 0 {
            return Err(io::Error::other("the sink is full"));
        }
        let n = buf.len().min(self.left);
        self.left -= n;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_failing_sink_is_a_write_error() {
    let whole = convert(&options()).0.len();
    assert!(whole > 1_000, "the output is {whole} bytes");
    // A sink that fails in the pages, and one that fails in the trailer.
    for left in [0, 1_000, whole - 10] {
        let result = pdf_to_image_pdf(&open(source()), Failing { left }, &options());
        assert!(
            matches!(result, Err(ImagePdfError::Write(_))),
            "after {left} bytes: {:?}",
            result.map(|(_, report)| report)
        );
    }
}

#[test]
fn a_session_with_an_output_profile_is_refused() {
    let mut config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    config.output_profile = Some(Arc::new(
        OutputProfile::from_bytes(common::icc::rgb_profile(common::icc::GAMMA_1_8))
            .expect("profile"),
    ));
    let session = open_session_from_bytes(source(), &config).expect("open");
    for color in [ImagePdfColor::Gray, ImagePdfColor::Rgb] {
        let mut options = options();
        options.color = color;
        let result = pdf_to_image_pdf(&session, Vec::new(), &options);
        assert!(
            matches!(result, Err(ImagePdfError::Session(_))),
            "{color:?}: {result:?}"
        );
    }
}

#[test]
fn the_source_file_is_not_modified() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("image-pdf-source-{}.pdf", std::process::id()));
    std::fs::write(&path, source()).expect("write the source");
    let modified = |path: &std::path::Path| {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .expect("mtime")
    };
    let before = modified(&path);

    let (out, report) = pdf_file_to_image_pdf(&path, Vec::new(), &options()).expect("image PDF");
    assert_eq!(report.pages, 3);
    assert!(out == convert(&options()).0, "the file and the session");

    assert!(std::fs::read(&path).expect("read the source") == source());
    assert_eq!(modified(&path), before);
    std::fs::remove_file(&path).expect("remove the source");
}

#[test]
fn a_file_that_does_not_open_is_an_open_error() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("image-pdf-no-such-file.pdf");
    let result = pdf_file_to_image_pdf(&path, Vec::new(), &options());
    assert!(matches!(result, Err(ImagePdfError::Open(_))), "{result:?}");
}
