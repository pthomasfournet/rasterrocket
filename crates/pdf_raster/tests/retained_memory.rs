//! What a session retains between pages is bounded: compiled ICC
//! conversions are shared by every profile object of equal content, and
//! the document's parsed fonts are held under a byte budget, a font past
//! it parsed again on its next use.
//!
//! The heap is measured by a counting allocator: the bytes live after
//! every page has rendered and its output been dropped, less those live
//! after the session opened.  Both measurements run in one test, so no
//! other test of this binary allocates meanwhile.

#[expect(
    dead_code,
    reason = "each test binary compiles all shared helpers and uses a subset"
)]
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write as _;
use std::sync::atomic::{AtomicIsize, Ordering};

use common::{assemble_pdf, stream_object};
use rasterrocket::{BackendPolicy, SessionConfig, open_session_from_bytes, render_page_rgb};

/// Counts the bytes allocated through it and not yet freed.
struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

#[expect(
    clippy::cast_possible_wrap,
    reason = "an allocation never exceeds isize::MAX bytes"
)]
const fn signed(size: usize) -> isize {
    size as isize
}

// SAFETY: every method forwards to `System` with the caller's arguments.
#[expect(unsafe_code, reason = "a global allocator is an unsafe trait")]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded under the caller's contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = LIVE.fetch_add(signed(layout.size()), Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded under the caller's contract.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            let _ = LIVE.fetch_add(signed(layout.size()), Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = LIVE.fetch_sub(signed(layout.size()), Ordering::Relaxed);
        // SAFETY: forwarded under the caller's contract.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded under the caller's contract.
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            let _ = LIVE.fetch_add(signed(new_size) - signed(layout.size()), Ordering::Relaxed);
        }
        new
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Bytes live now.
fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// One MiB.
const MIB: isize = 1 << 20;

/// `data` compressed for a `/FlateDecode` stream.
fn deflate(data: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(data).expect("deflate to memory");
    enc.finish().expect("deflate to memory")
}

/// A PDF of `count` pages of `k` objects each: object 1 is the catalog, 2
/// the page tree, and page `i` (from 0) is the `k` objects `page` makes
/// given the number of the first, `3 + i · k`, which is its page
/// dictionary.
fn document(count: u32, k: u32, page: impl Fn(u32) -> Vec<Vec<u8>>) -> Vec<u8> {
    let kids: Vec<String> = (0..count).map(|i| format!("{} 0 R", 3 + i * k)).collect();
    let mut objects = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {count} >>",
            kids.join(" ")
        )
        .into_bytes(),
    ];
    for i in 0..count {
        let objs = page(3 + i * k);
        assert_eq!(objs.len(), k as usize, "every page has {k} objects");
        objects.extend(objs);
    }
    assemble_pdf(&objects)
}

/// Bytes the session of `pdf` retains after rendering every one of its
/// `count` pages at 72 dpi, the renders dropped.
fn retained(pdf: Vec<u8>, count: u32) -> isize {
    let session = open_session_from_bytes(pdf, &SessionConfig::with_policy(BackendPolicy::CpuOnly))
        .expect("the document opens");
    let before = live();
    for page in 1..=count {
        drop(render_page_rgb(&session, page, 1.0).expect("the page renders"));
    }
    let after = live();
    drop(session);
    after - before
}

/// Pages drawing a CMYK image through a profile object of their own, all
/// of one content.
const PROFILE_PAGES: u32 = 12;

/// The bytes of resolved fonts a session holds, the interpreter's
/// `DOCUMENT_FONT_BUDGET`.
const FONT_BUDGET: isize = 128 * MIB;

/// Distinct fonts, one page each.
const FONT_PAGES: u32 = 12;

/// Zeros appended to each font program.
const FONT_PADDING: usize = 16 << 20;

/// The stream body of a printer's table-based CMYK profile, compressed.
fn profile_body() -> Vec<u8> {
    deflate(include_bytes!(
        "../../../tests/fixtures/icc/printer-cmyk-v4.icc"
    ))
}

/// A document of `pages` pages, each drawing a 2 × 2 CMYK image through
/// its own copy of [`profile_body`].
fn profile_document(pages: u32) -> Vec<u8> {
    let profile = profile_body();
    document(pages, 4, |at| {
        vec![
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
                 /Resources << /XObject << /Im0 {} 0 R >> >> /Contents {} 0 R >>",
                at + 3,
                at + 1
            )
            .into_bytes(),
            stream_object("", b"q 100 0 0 100 0 0 cm /Im0 Do Q"),
            stream_object("/N 4 /Filter /FlateDecode", &profile),
            stream_object(
                &format!(
                    "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                     /ColorSpace [/ICCBased {} 0 R] /BitsPerComponent 8",
                    at + 2
                ),
                &[0, 64, 128, 0, 32, 0, 200, 10, 0, 0, 0, 255, 90, 90, 0, 0],
            ),
        ]
    })
}

/// A document of [`FONT_PAGES`] pages, each showing text in a TrueType
/// font of its own, every program padded by [`FONT_PADDING`] zeros.
fn font_document() -> Vec<u8> {
    let mut program = include_bytes!("../../font_test_data/test_data/ttf/ahem.ttf").to_vec();
    let length = program.len() + FONT_PADDING;
    program.resize(length, 0);
    let program = deflate(&program);
    document(FONT_PAGES, 5, |at| {
        vec![
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] \
                 /Resources << /Font << /F1 {} 0 R >> >> /Contents {} 0 R >>",
                at + 2,
                at + 1
            )
            .into_bytes(),
            stream_object("", b"BT /F1 40 Tf 10 30 Td (AB) Tj ET"),
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /Fixture /FirstChar 65 \
                 /LastChar 66 /Widths [1000 1000] /FontDescriptor {} 0 R >>",
                at + 3
            )
            .into_bytes(),
            format!(
                "<< /Type /FontDescriptor /FontName /Fixture /Flags 32 \
                 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
                 /CapHeight 700 /StemV 80 /FontFile2 {} 0 R >>",
                at + 4
            )
            .into_bytes(),
            stream_object(&format!("/Length1 {length} /Filter /FlateDecode"), &program),
        ]
    })
}

/// `bytes` in MiB, for display.
#[expect(
    clippy::cast_precision_loss,
    reason = "a byte count displayed to two decimals"
)]
fn mib(bytes: isize) -> f64 {
    bytes as f64 / MIB as f64
}

#[test]
fn a_session_retains_bounded_profiles_and_fonts() {
    // Every copy of the profile shares the conversion the first compiled:
    // a page more retains no more than the parser's copy of its profile
    // stream's body (2.5 MiB more per page when each compiled its own).
    let one = retained(profile_document(1), 1);
    let many = retained(profile_document(PROFILE_PAGES), PROFILE_PAGES);
    let per_page = (many - one) / isize::try_from(PROFILE_PAGES - 1).expect("a page count fits");
    let body = isize::try_from(profile_body().len()).expect("the body fits");
    eprintln!(
        "1 profile object: {:.2} MiB retained; {PROFILE_PAGES} of one content: {:.2} MiB, \
         {:.2} MiB per page more against a stream body of {:.2} MiB",
        mib(one),
        mib(many),
        mib(per_page),
        mib(body)
    );
    assert!(
        per_page < body + MIB / 16,
        "each equal profile object retains {:.2} MiB",
        mib(per_page)
    );

    // Past the budget, the fonts least recently drawn are dropped (all
    // twelve, 193 MiB, were held before).
    let fonts = retained(font_document(), FONT_PAGES);
    eprintln!(
        "{FONT_PAGES} fonts of {} MiB: {:.1} MiB retained",
        FONT_PADDING >> 20,
        mib(fonts)
    );
    let font = isize::try_from(FONT_PADDING).expect("the padding fits");
    assert!(
        fonts < FONT_BUDGET + 2 * font,
        "{FONT_PAGES} fonts retain {:.1} MiB",
        mib(fonts)
    );
}
