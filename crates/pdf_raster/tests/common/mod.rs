//! Helpers shared by the end-to-end render parity tests: synthetic PDF
//! assembly, session construction per backend policy, and byte-exact page
//! comparison.

#![cfg_attr(
    test,
    expect(
        unreachable_pub,
        reason = "the fuzz crate includes this module as its public `common` module, \
                  where these items are the API its targets import"
    )
)]

pub mod device;
pub mod gradients;
pub mod icc;
pub mod seams;

use std::fmt::Write as _;
use std::path::PathBuf;

use rasterrocket::{
    BackendPolicy, PageDiagnostics, RasterError, RasterOptions, RasterSession, RenderParams,
    RenderPurpose, RenderedPage, SessionConfig, open_session_from_bytes, raster_pdf_from_bytes,
    render_page_rgb, render_page_rgb_with_diagnostics,
};

/// A font directory named `name` under the test target's scratch space
/// (the system temporary directory when the including crate is not an
/// integration-test target, as for the fuzz crate), holding exactly `files`
/// (name, bytes).  Every call gets a directory of its own, keyed by the
/// process id and a per-process call count, and emptied first: a file left
/// by an earlier run, or written by a concurrent test, is never indexed,
/// and no call deletes a directory whose fonts another test holds open
/// (which Windows refuses).
///
/// # Panics
///
/// When the directory cannot be emptied, created or written.
pub fn font_dir(name: &str, files: &[(&str, &[u8])]) -> PathBuf {
    static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let scratch = option_env!("CARGO_TARGET_TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = scratch.join(format!("{name}-{}-{call}", std::process::id()));
    if let Err(e) = std::fs::remove_dir_all(&dir)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        panic!("cannot empty the font directory {}: {e}", dir.display());
    }
    std::fs::create_dir_all(&dir)
        .unwrap_or_else(|e| panic!("cannot create the font directory {}: {e}", dir.display()));
    for (file, bytes) in files {
        std::fs::write(dir.join(file), bytes)
            .unwrap_or_else(|e| panic!("cannot write {file} in {}: {e}", dir.display()));
    }
    dir
}

/// A CPU-only session configuration whose non-embedded fonts are drawn
/// from `font_dirs` and the faces compiled into the library only, so no
/// installed font takes part.
pub fn isolated_fonts(font_dirs: Vec<PathBuf>) -> SessionConfig {
    let mut config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    config.font_dirs = font_dirs;
    config.system_fonts = false;
    config
}

/// 150 DPI: the resolution the parity findings were measured at.
pub const SCALE: f64 = 150.0 / 72.0;

/// Assemble a one-page PDF from `objects` (1-based, in order) with an
/// exact xref table.
pub fn assemble_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.5\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref_at = pdf.len();
    let mut xref = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for off in offsets {
        let _ = writeln!(xref, "{off:010} 00000 n ");
    }
    let _ = write!(
        xref,
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n",
        objects.len() + 1
    );
    pdf.extend_from_slice(xref.as_bytes());
    pdf
}

/// A stream object body with `dict` entries and an exact `/Length`.
pub fn stream_object(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut obj = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    obj.extend_from_slice(data);
    obj.extend_from_slice(b"\nendstream");
    obj
}

/// Set to make an absent corpus fixture fail its test instead of skipping it.
pub const REQUIRE_FIXTURES_VAR: &str = "PDF_RASTER_REQUIRE_FIXTURES";

/// Path of a corpus fixture under `tests/fixtures`, or `None` (with a
/// note on stderr) when it is absent from this checkout.  The corpus is
/// gitignored, so a test that needs it passes vacuously without it.
///
/// # Panics
///
/// When the fixture is absent and [`REQUIRE_FIXTURES_VAR`] is set.
pub fn corpus_fixture(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name);
    if path.exists() {
        return Some(path);
    }
    assert!(
        std::env::var_os(REQUIRE_FIXTURES_VAR).is_none(),
        "corpus fixture absent ({}) and {REQUIRE_FIXTURES_VAR} is set",
        path.display()
    );
    eprintln!(
        "skipping: corpus fixture absent ({}); set {REQUIRE_FIXTURES_VAR} to fail instead",
        path.display()
    );
    None
}

/// A render as [`assert_identical`] compares it: `(width, height, rgb
/// bytes)`.
pub type Page = (u32, u32, Vec<u8>);

/// `(width, height, rgb bytes)` of one rendered page.
pub fn render(session: &RasterSession, page: u32) -> Page {
    let bmp = render_page_rgb(session, page, SCALE).expect("render page");
    (bmp.width, bmp.height, bmp.data().to_vec())
}

/// Page `page` of `session` at [`SCALE`], with the diagnostics of the
/// same render.
pub fn render_diagnosed(session: &RasterSession, page: u32) -> (Page, PageDiagnostics) {
    let (bmp, diag) = render_page_rgb_with_diagnostics(session, page, &RenderParams::new(SCALE))
        .expect("render page");
    ((bmp.width, bmp.height, bmp.data().to_vec()), diag)
}

/// Assert that the renders `want` and `got` are byte-identical; a failure
/// names `what` with the count of differing bytes and their largest
/// difference.
pub fn assert_identical(want: &Page, got: &Page, what: &str) {
    assert_eq!(
        (want.0, want.1),
        (got.0, got.1),
        "{what}: dimensions differ"
    );
    assert_eq!(want.2.len(), got.2.len(), "{what}: byte length differs");
    let differing = want.2.iter().zip(&got.2).filter(|(a, b)| a != b).count();
    let max_delta = want
        .2
        .iter()
        .zip(&got.2)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        differing,
        0,
        "{what}: {differing} of {} bytes differ between the two renders (max delta {max_delta})",
        want.2.len()
    );
}

/// Open `bytes` under `policy`.
pub fn session(bytes: Vec<u8>, policy: BackendPolicy) -> RasterSession {
    open_session_from_bytes(bytes, &SessionConfig::with_policy(policy))
        .unwrap_or_else(|e| panic!("{policy:?} session: {e}"))
}

/// Catalog 1 and a page tree 2 whose one kid is object 3, then `objects`
/// from object 3 on (the first is the page).
pub fn with_page_tree(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut all = Vec::with_capacity(objects.len() + 2);
    all.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    all.push(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec());
    all.extend_from_slice(objects);
    assemble_pdf(&all)
}

/// [`with_page_tree`] with `page` as object 3 and `rest` from object 4 on.
pub fn one_page(page: &str, rest: Vec<Vec<u8>>) -> Vec<u8> {
    let mut objects = vec![page.as_bytes().to_vec()];
    objects.extend(rest);
    with_page_tree(&objects)
}

/// Fraction of page 1's pixels that are not white, at 72 dpi on the CPU.
pub fn ink(pdf: Vec<u8>) -> f64 {
    let s = session(pdf, BackendPolicy::CpuOnly);
    let bmp = render_page_rgb(&s, 1, 1.0).expect("page renders");
    let (px, _) = bmp.data().as_chunks::<3>();
    let total = px.len();
    let dark = px.iter().filter(|p| p.iter().any(|&c| c < 128)).count();
    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel counts of a test page are far below 2^52"
    )]
    let frac = dark as f64 / total as f64;
    frac
}

/// A 200 × 100 pt page whose content fills the 80 × 80 square at (10, 10):
/// 32 % of the page.
pub const SQUARE: &[u8] = b"0 g 10 10 80 80 re f";

/// A one-page PDF whose `width` × `height` pt page runs `content`
/// (object 4) with the font dictionary `font` (object 5) as `/F1`; `extra`
/// are the objects from 6 on that `font` references.
pub fn font_page(
    (width, height): (u32, u32),
    font: &str,
    content: &str,
    extra: &[Vec<u8>],
) -> Vec<u8> {
    let mut rest = vec![
        stream_object("", content.as_bytes()),
        font.as_bytes().to_vec(),
    ];
    rest.extend_from_slice(extra);
    one_page(
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        rest,
    )
}

/// [`font_page`] on a 64 × 32 pt page showing the string operand `text`
/// at 24 pt from (4, 8).
pub fn text_page(font: &str, text: &str) -> Vec<u8> {
    font_page(
        (64, 32),
        font,
        &format!("BT /F1 24 Tf 4 8 Td {text} Tj ET"),
        &[],
    )
}

/// The device position `(x, y)`, origin top-left, of every dark pixel (red
/// below 128) of page 1 of `pdf`, rendered at 72 dpi under `config`.
pub fn dark_pixels_with(pdf: Vec<u8>, config: &SessionConfig) -> Vec<(usize, usize)> {
    let s = open_session_from_bytes(pdf, config).expect("open session");
    let bmp = render_page_rgb(&s, 1, 1.0).expect("render page");
    let mut dark = Vec::new();
    for y in 0..bmp.height {
        let (px, _) = bmp.row_bytes(y)[..bmp.width as usize * 3].as_chunks::<3>();
        let row = px.iter().enumerate().filter(|(_, p)| p[0] < 128);
        dark.extend(row.map(|(x, _)| (x, y as usize)));
    }
    dark
}

/// [`dark_pixels_with`] under the default CPU configuration.
pub fn dark_pixels(pdf: Vec<u8>) -> Vec<(usize, usize)> {
    dark_pixels_with(pdf, &SessionConfig::with_policy(BackendPolicy::CpuOnly))
}

/// `(left, width)` in device pixels of the dark pixels of page 1 of `pdf`
/// (see [`dark_pixels`]); `(0, 0)` when there are none.
pub fn ink_span(pdf: Vec<u8>) -> (usize, usize) {
    ink_span_with(pdf, &SessionConfig::with_policy(BackendPolicy::CpuOnly))
}

/// [`ink_span`] under `config`.
pub fn ink_span_with(pdf: Vec<u8>, config: &SessionConfig) -> (usize, usize) {
    let dark = dark_pixels_with(pdf, config);
    let left = dark.iter().map(|&(x, _)| x).min().unwrap_or(0);
    let right = dark.iter().map(|&(x, _)| x).max().map_or(0, |r| r + 1);
    (left, right - left)
}

/// The single page of `pdf` rendered through the batch API under `opts`.
///
/// # Panics
///
/// When the document does not yield exactly one page.
pub fn render_one(pdf: Vec<u8>, opts: &RasterOptions) -> Result<RenderedPage, RasterError> {
    let mut pages: Vec<_> = raster_pdf_from_bytes(pdf, opts).collect();
    assert_eq!(pages.len(), 1, "one page expected");
    pages.remove(0).1
}

/// [`render_one`] at 72 dpi (one pixel per point) with the default options.
///
/// # Panics
///
/// When the page fails to render.
pub fn render_gray(pdf: Vec<u8>) -> RenderedPage {
    render_one(pdf, &RasterOptions::new(72.0)).expect("page renders")
}

/// Gray value of `page` at pixel `(x, y)`, counted from the bottom-left
/// corner; at 72 dpi that is the user-space point `(x, y)`.
pub fn gray_at(page: &RenderedPage, x: u32, y: u32) -> u8 {
    assert!(
        x < page.width && y < page.height,
        "({x}, {y}) is off the page"
    );
    let row = page.height - 1 - y;
    page.pixels.as_u8().unwrap()[(row * page.width + x) as usize]
}

/// RGB of page 1 of `pdf`, rendered at 72 dpi on the CPU for `purpose`, at
/// each of `points`, counted from the bottom-left corner (user space).
pub fn rgb_at_for(pdf: Vec<u8>, purpose: RenderPurpose, points: &[(u32, u32)]) -> Vec<[u8; 3]> {
    let mut config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    config.purpose = purpose;
    let s = open_session_from_bytes(pdf, &config).expect("open session");
    let bmp = render_page_rgb(&s, 1, 1.0).expect("render page");
    points
        .iter()
        .map(|&(x, y)| {
            assert!(
                x < bmp.width && y < bmp.height,
                "({x}, {y}) is off the page"
            );
            let row = bmp.row_bytes(bmp.height - 1 - y);
            let i = x as usize * 3;
            [row[i], row[i + 1], row[i + 2]]
        })
        .collect()
}

/// [`rgb_at_for`] rendered for viewing.
pub fn rgb_at(pdf: Vec<u8>, points: &[(u32, u32)]) -> Vec<[u8; 3]> {
    rgb_at_for(pdf, RenderPurpose::View, points)
}

/// `data` as an `ASCIIHexDecode` stream body, with its `>` terminator.
pub fn ascii_hex(data: &[u8]) -> Vec<u8> {
    let mut out = String::with_capacity(data.len() * 2 + 1);
    for b in data {
        let _ = write!(out, "{b:02X}");
    }
    out.push('>');
    out.into_bytes()
}

/// Assert that every channel of `got` is within `tol` of `want`.
pub fn assert_rgb_near(got: [u8; 3], want: [u8; 3], tol: u8, what: &str) {
    assert!(
        got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= tol),
        "{what}: got {got:?}, want {want:?} ± {tol}"
    );
}
