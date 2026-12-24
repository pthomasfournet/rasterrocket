//! End-to-end render parity for whole pages rendered on a GPU
//! (`SessionConfig::gpu_pages`): a page the device renders must be
//! byte-identical to the CPU render of the same page, and a page it
//! declines must render on the CPU with the reason reported.
//!
//! Sessions run under the forcing policy `RR_GPU_PAGE_POLICY` names
//! (`vulkan`, the default, `d3d12` or `cuda`), which opens the device at
//! session open, so every page is offered to it;
//! `PDF_RASTER_VULKAN_DEVICE`, `PDF_RASTER_D3D12_DEVICE` or
//! `PDF_RASTER_CUDA_DEVICE` picks the device.  The tests skip when no
//! device opens, unless `PDF_RASTER_REQUIRE_VULKAN=1`,
//! `PDF_RASTER_REQUIRE_D3D12=1` or `PDF_RASTER_REQUIRE_CUDA=1` requires
//! the policy's API.
//!
//! Run with:
//!   `cargo test -p rasterrocket --features vulkan --test gpu_page_render_parity`
//!   `RR_GPU_PAGE_POLICY=d3d12 cargo test -p rasterrocket --features d3d12 --test gpu_page_render_parity`
//!   `RR_GPU_PAGE_POLICY=cuda cargo test -p rasterrocket --features cuda --test gpu_page_render_parity`

#![cfg(device_pages)]

#[path = "gpu_page_render_parity/blends.rs"]
mod blends;
#[expect(
    dead_code,
    reason = "each test binary compiles all shared helpers and uses a subset"
)]
mod common;
#[cfg(all(windows, feature = "d3d12"))]
#[path = "common/warp.rs"]
mod warp;

use common::device::{DeviceApi, gpu_page_policy, gpu_pages_or_skip};
use common::{
    Page, SCALE, assert_identical, corpus_fixture, render, render_diagnosed, session,
    stream_object, with_page_tree,
};
use rasterrocket::{
    BackendPolicy, BandBitmap, DevicePage, FinishedCanvas, PageDiagnostics, RasterError,
    RasterSession, RenderParams, SampleDepth, SessionConfig, dev, open_session,
    open_session_from_bytes, render_page_bands, render_page_canvas_with_diagnostics,
};

/// A config rendering GPU pages under `policy` on the device the
/// environment names for the policy's API, with no device list, so the
/// pages render on the session's device.
fn gpu_config(policy: BackendPolicy) -> SessionConfig {
    let mut config = SessionConfig::with_policy(policy);
    if let Some(api) = DeviceApi::of_policy(policy) {
        api.select_from_env(&mut config);
    }
    config.gpu_pages = true;
    config
}

/// A GPU-page session over `pdf` under [`gpu_page_policy`], or `None`
/// (the test is skipped) when no device opens and the run does not
/// require one.
fn gpu_session(pdf: Vec<u8>) -> Option<RasterSession> {
    let policy = gpu_page_policy();
    let session = gpu_pages_or_skip(policy, open_session_from_bytes(pdf, &gpu_config(policy)));
    #[cfg(all(windows, feature = "d3d12"))]
    if policy == BackendPolicy::ForceD3d12 {
        warp::report_loaded_warp();
    }
    session
}

/// A one-page PDF of `content` on a 400 × 400 pt page whose resources
/// name the graphics state `/T` (alpha) and the fonts `/F1` and `/F2`.
fn page_pdf(content: &[u8]) -> Vec<u8> {
    with_page_tree(&[
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] \
           /Resources << /ExtGState << /T << /ca 0.45 /CA 0.7 >> >> \
           /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> \
           /F2 << /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >> >> >> \
           /Contents 4 0 R >>"
            .to_vec(),
        stream_object("", content),
    ])
}

/// A one-page PDF of `content` on a 400 × 400 pt page whose resources
/// name, besides those of [`page_pdf`], a luminosity soft mask `/SM` of
/// three gray bands and the transparency group forms `/I` (isolated:
/// overlapping fills, one translucent, a stroke and text), `/N`
/// (non-isolated: fills under a path clip), `/D` (drawing both, with
/// fills between), `/K` (a knockout group) and `/CM` (a `DeviceCMYK`
/// group).
fn group_page_pdf(content: &[u8]) -> Vec<u8> {
    let group = |bbox: &str, attrs: &str, content: &str| {
        stream_object(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [{bbox}] \
                 /Group << /S /Transparency {attrs} >>"
            ),
            content.as_bytes(),
        )
    };
    let fills = "0.9 0.2 0.1 rg 10.3 10.6 120 90 re f /T gs 0.1 0.3 0.9 rg 60 40 130 100 re f";
    with_page_tree(&[
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] \
           /Resources << /ExtGState << /T << /ca 0.45 /CA 0.7 >> \
           /SM << /SMask << /S /Luminosity /G 5 0 R >> >> >> \
           /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> \
           /F2 << /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >> >> \
           /XObject << /I 6 0 R /N 7 0 R /D 8 0 R /K 9 0 R /CM 10 0 R >> >> \
           /Contents 4 0 R >>"
            .to_vec(),
        stream_object("", content),
        group(
            "0 0 400 400",
            "/CS /DeviceGray",
            "0.2 g 0 0 130 400 re f 0.6 g 130 0 140 400 re f 1 g 270 0 130 400 re f",
        ),
        group(
            "0 0 200 150",
            "/I true",
            &format!(
                "{fills} 0 0.5 0 RG 6 w 15 140 m 190 12 l S \
                 0 g BT /F1 40 Tf 12 60 Td (Group) Tj ET"
            ),
        ),
        group(
            "0 0 180 180",
            "",
            &format!("q 20 20 m 170 50 l 80 170 l h W n {fills} Q 0.9 0.8 0 rg 100 5 60 60 re f"),
        ),
        group(
            "0 0 400 400",
            "/I true",
            "0.2 0.7 0.3 rg 0 0 150 150 re f /T gs /I Do 0.6 0 0.6 rg 90 90 120 60 re f \
             q 1 0 0 1 120 60 cm /N Do Q 0 0.4 0.8 rg 180 30 120 180 re f",
        ),
        group("0 0 200 150", "/K true", fills),
        group("0 0 200 150", "/CS /DeviceCMYK", fills),
    ])
}

/// Transparency groups the device renders: an isolated group at constant
/// alpha, a non-isolated one under a rectangular clip, a group of groups
/// under a scaling matrix, a group under a soft mask, among fills, with
/// text over them.
const GROUP_CONTENT: &[u8] = b"\
0.9 0.9 0.6 rg 20.4 30.7 300 250 re f\n\
q /T gs 1 0 0 1 30.5 200.25 cm /I Do Q\n\
q 220 40 110 120 re W n 1 0 0 1 200.2 20.6 cm /N Do Q\n\
q 0.55 0 0 0.6 150.3 170.8 cm /T gs /D Do Q\n\
q /SM gs 1.3 0 0 1.2 60 20 cm /I Do Q\n\
0.2 0.2 0.7 rg 5 5 60 30 re f\n\
BT /F2 48 Tf 0.1 0.1 0.1 rg 40.3 120.6 Td (Over groups) Tj ET\n";

/// Fills and strokes the device renders: rectangles with fractional
/// edges, a triangle, a Bézier circle, an even-odd donut, a fill at
/// constant alpha, fills under rectangular clips, wide strokes with caps,
/// joins and dashes, opaque hairlines, fills off the page's edges, and
/// text filled, stroked, translucent and under a rectangular clip.
const DEVICE_CONTENT: &[u8] = b"\
0.47843 0.45882 0.44706 rg 100.31 50.27 4.76 76.8 re f\n\
0 0 1 rg 30.3 300.7 m 190.9 330.2 l 60.1 380.4 l h f\n\
1 0 0 rg 291.27 250.61 m 291.27 273.20 272.96 291.51 250.37 291.51 c \
227.78 291.51 209.47 273.20 209.47 250.61 c \
209.47 228.02 227.78 209.71 250.37 209.71 c \
272.96 209.71 291.27 228.02 291.27 250.61 c h f\n\
0 0.5 0 rg 300.5 40.5 80 80 re 320.7 60.3 40 40 re f*\n\
q /T gs 0.6 0.2 0.8 rg 120.4 120.6 90.3 60.7 re f 0.1 0.7 0.3 RG 7 w 130 130 m 200 170 l S Q\n\
q 20 200 100 50 re W n 0.2 0.2 0.2 rg 0 180 150 100 re f Q\n\
0.9 0.3 0.1 RG 5.5 w 1 J 2 j [12 4] 3 d 40 40 m 160 90 l 90 160 l S [] 0 d\n\
0 0 0.6 RG 0 w 10 390 m 390 10 l S 0.4 w 15 20 m 380 30 l S\n\
0.3 0.6 0.9 rg -20.5 -10.3 60 40 re f\n\
0.9 0.5 0.1 rg 370.2 380.7 60 60 re f\n\
BT /F1 18 Tf 0 0 0 rg 30.4 350.2 Td (Device text, AVAWfi) Tj ET\n\
q /T gs BT /F2 31 Tf 0.8 0 0.2 rg 0.1 0.1 0.6 RG 0.8 w 2 Tr 60 300 Td (Italic) Tj ET Q\n\
q 200 20 70 30 re W n BT /F1 40 Tf 0 0.4 0 rg 190 25 Td 1 Tr (Clip) Tj 0 Tr (ped) Tj ET Q\n";

/// Page `page` of `session` at [`SCALE`] and 16 bits per sample, its
/// samples as little-endian bytes, with the diagnostics of the render.
fn render16_diagnosed(session: &RasterSession, page: u32) -> (Page, PageDiagnostics) {
    let params = RenderParams::new(SCALE).with_depth(SampleDepth::Sixteen);
    let (canvas, diag) =
        render_page_canvas_with_diagnostics(session, page, &params).expect("render page");
    let FinishedCanvas::Rgb16(bitmap) = canvas else {
        panic!("a 16-bit RGB render, not {canvas:?}");
    };
    let bytes = bitmap.data().iter().flat_map(|v| v.to_le_bytes()).collect();
    ((bitmap.width, bitmap.height, bytes), diag)
}

/// [`render16_diagnosed`] without the diagnostics.
fn render16(session: &RasterSession, page: u32) -> Page {
    render16_diagnosed(session, page).0
}

/// A renderer of a page of a session.
type Render = fn(&RasterSession, u32) -> Page;

/// A renderer of a page of a session: the page and its diagnostics.
type Diagnosed = fn(&RasterSession, u32) -> (Page, PageDiagnostics);

/// The renders of pages at 8 and 16 bits per sample: CPU, diagnosed.
const DEPTHS: [(&str, Render, Diagnosed); 2] = [
    ("8-bit", render, render_diagnosed),
    ("16-bit", render16, render16_diagnosed),
];

#[test]
fn device_page_renders_identically() {
    device_page_renders_identically_with(render, render_diagnosed);
}

#[test]
fn device_page_renders_identically_at_16_bits() {
    device_page_renders_identically_with(render16, render16_diagnosed);
}

/// The page of [`DEVICE_CONTENT`] renders on the device, identically to
/// the CPU, as `cpu` and `gpu` render it.
fn device_page_renders_identically_with(cpu: Render, gpu_render: Diagnosed) {
    let pdf = page_pdf(DEVICE_CONTENT);
    let Some(gpu) = gpu_session(pdf.clone()) else {
        return;
    };
    let cpu = cpu(&session(pdf, BackendPolicy::CpuOnly), 1);
    assert!(cpu.2.iter().any(|&b| b != 0xff), "blank on the CPU");
    let (page, diag) = gpu_render(&gpu, 1);
    assert!(
        matches!(diag.device_page, DevicePage::Rendered { commands } if commands >= 12),
        "the device did not render the page: {:?}",
        diag.device_page
    );
    assert_identical(&cpu, &page, "device page");
}

/// A page clipped by a path, or by text in a clipping mode, renders on
/// the device, identically to the CPU, at 8 and 16 bits.
#[test]
fn clipped_pages_render_on_the_device_identically() {
    for content in [
        &b"0 g BT /F1 120 Tf 7 Tr 10 100 Td (Clip) Tj ET 0 0 1 rg 0 0 400 400 re f"[..],
        b"10 10 m 200 10 l 100 200 l h W n 30 20 m 390 90 l 40 370 l h W* n \
          0 0 1 rg 0 0 400 400 re f /T gs 1 0 0 rg BT /F2 60 Tf 20 60 Td (text) Tj ET",
    ] {
        let pdf = page_pdf(content);
        let Some(gpu) = gpu_session(pdf.clone()) else {
            return;
        };
        let cpu_session = session(pdf, BackendPolicy::CpuOnly);
        for (depth, cpu, gpu_render) in DEPTHS {
            let (page, diag) = gpu_render(&gpu, 1);
            assert!(
                matches!(diag.device_page, DevicePage::Rendered { .. }),
                "{depth}: {:?}",
                diag.device_page
            );
            let want = cpu(&cpu_session, 1);
            assert!(want.2.iter().any(|&b| b != 0xff), "blank on the CPU");
            assert_identical(&want, &page, depth);
        }
    }
}

/// The page of [`GROUP_CONTENT`] renders on the device, identically to
/// the CPU, at 8 and 16 bits.
#[test]
fn grouped_pages_render_on_the_device_identically() {
    let pdf = group_page_pdf(GROUP_CONTENT);
    let Some(gpu) = gpu_session(pdf.clone()) else {
        return;
    };
    let cpu_session = session(pdf, BackendPolicy::CpuOnly);
    for (depth, cpu, gpu_render) in DEPTHS {
        let (page, diag) = gpu_render(&gpu, 1);
        assert!(
            matches!(diag.device_page, DevicePage::Rendered { commands } if commands >= 20),
            "{depth}: the device did not render the page: {:?}",
            diag.device_page
        );
        let want = cpu(&cpu_session, 1);
        assert!(want.2.iter().any(|&b| b != 0xff), "blank on the CPU");
        assert_identical(&want, &page, depth);
    }
}

/// The page of [`GROUP_CONTENT`] renders on the device in bands of one
/// and of three tile rows, identically to the CPU, at 8 and 16 bits.
#[test]
fn grouped_pages_render_identically_in_bands() {
    let pdf = group_page_pdf(GROUP_CONTENT);
    let Some(gpu) = gpu_session(pdf.clone()) else {
        return;
    };
    let cpu_session = session(pdf, BackendPolicy::CpuOnly);
    for (depth, cpu, gpu_render) in DEPTHS {
        let want = cpu(&cpu_session, 1);
        for tile_rows in [1, 3] {
            let ((page, diag), bands) =
                dev::with_device_page_bands(tile_rows, || gpu_render(&gpu, 1));
            assert!(
                matches!(diag.device_page, DevicePage::Rendered { .. }),
                "{depth}: {:?}",
                diag.device_page
            );
            assert_eq!(bands, u64::from(page.1.div_ceil(tile_rows * 16)), "{depth}");
            assert_identical(
                &want,
                &page,
                &format!("{depth} in bands of {tile_rows} tile rows"),
            );
        }
    }
}

#[test]
fn declined_pages_render_on_the_cpu_with_the_reason() {
    for (pdf, reason) in [
        (page_pdf(b"1 0 0 rg 10 10 100 100 re f /Sh sh"), "shading"),
        (
            page_pdf(b"/T gs 0 0 1 RG 0 w 10 10 m 300 300 l S"),
            "translucent hairline",
        ),
        (
            group_page_pdf(b"0.5 g 20 20 200 200 re f /T gs /I Do /K Do"),
            "knockout group",
        ),
        (
            group_page_pdf(b"0.5 g 20 20 200 200 re f /T gs /D Do /CM Do"),
            "transparency group colour space",
        ),
    ] {
        let Some(gpu) = gpu_session(pdf.clone()) else {
            return;
        };
        let cpu_session = session(pdf, BackendPolicy::CpuOnly);
        for (depth, cpu, gpu_render) in DEPTHS {
            let (page, diag) = gpu_render(&gpu, 1);
            assert_eq!(diag.device_page, DevicePage::Ineligible(reason), "{depth}");
            assert_identical(&cpu(&cpu_session, 1), &page, &format!("{depth} {reason}"));
        }
    }
}

/// Under `Auto` the Vulkan device opens beside the renders: pages render
/// on the CPU until it is open, then on the device, identically.
#[cfg(feature = "vulkan")]
#[test]
fn auto_opens_the_device_beside_the_renders() {
    use std::time::{Duration, Instant};

    let pdf = page_pdf(DEVICE_CONTENT);
    if gpu_page_policy() != BackendPolicy::ForceVulkan {
        eprintln!("skipping: Auto renders GPU pages on Vulkan only");
        return;
    }
    if gpu_session(pdf.clone()).is_none() {
        return;
    }
    // An Auto session opens whether or not a device does.
    let gpu = open_session_from_bytes(pdf.clone(), &gpu_config(BackendPolicy::Auto))
        .expect("an Auto session opens");
    let cpu = render(&session(pdf, BackendPolicy::CpuOnly), 1);
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let (page, diag) = render_diagnosed(&gpu, 1);
        assert_identical(&cpu, &page, "page under Auto");
        match diag.device_page {
            DevicePage::Rendered { .. } => break,
            DevicePage::NotOffered => {}
            other => panic!("unexpected outcome {other:?}"),
        }
        assert!(Instant::now() < deadline, "the device never opened");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// GPU pages under a backend that renders none are refused, naming the
/// backends that do on the platform: `d3d12` on Windows only.
#[test]
fn gpu_pages_need_a_gpu_page_policy() {
    let mut config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    config.gpu_pages = true;
    match open_session_from_bytes(page_pdf(DEVICE_CONTENT), &config) {
        Err(RasterError::InvalidOptions(msg)) => {
            for named in ["--backend auto", "--backend vulkan"] {
                assert!(msg.contains(named), "{msg}");
            }
            assert_eq!(msg.contains("--backend d3d12"), cfg!(windows), "{msg}");
        }
        Err(other) => panic!("expected InvalidOptions, got {other:?}"),
        Ok(_) => panic!("a CPU-only session accepted GPU pages"),
    }
}

/// Every corpus fixture: the first pages render identically, whatever the
/// device made of them.  The outcomes are printed (`--nocapture`) as the
/// fixtures' GPU coverage.
#[test]
fn corpus_pages_render_identically() {
    corpus_pages_render_identically_with(render, render_diagnosed, 0);
}

/// [`corpus_pages_render_identically`] at 16 bits per sample.
#[test]
fn corpus_pages_render_identically_at_16_bits() {
    corpus_pages_render_identically_with(render16, render16_diagnosed, 0);
}

/// [`corpus_pages_render_identically`] with the device pages drawn in
/// bands of three tile rows, which divide no fixture page's height.
#[test]
fn corpus_pages_render_identically_in_bands() {
    corpus_pages_render_identically_with(render, render_diagnosed, 3);
}

/// [`corpus_pages_render_identically_in_bands`] at 16 bits per sample, in
/// bands of one tile row.
#[test]
fn corpus_pages_render_identically_in_bands_at_16_bits() {
    corpus_pages_render_identically_with(render16, render16_diagnosed, 1);
}

/// The page of [`DEVICE_CONTENT`] renders on the device in bands of one
/// and of three tile rows, identically to the CPU, at 8 and 16 bits.
#[test]
fn device_page_renders_identically_in_bands() {
    let pdf = page_pdf(DEVICE_CONTENT);
    let Some(gpu) = gpu_session(pdf.clone()) else {
        return;
    };
    let cpu_session = session(pdf, BackendPolicy::CpuOnly);
    for (depth, cpu, gpu_render) in DEPTHS {
        let want = cpu(&cpu_session, 1);
        for tile_rows in [1, 3] {
            let ((page, diag), bands) =
                dev::with_device_page_bands(tile_rows, || gpu_render(&gpu, 1));
            assert!(
                matches!(diag.device_page, DevicePage::Rendered { .. }),
                "{depth}: {:?}",
                diag.device_page
            );
            assert_eq!(bands, u64::from(page.1.div_ceil(tile_rows * 16)), "{depth}");
            assert_identical(
                &want,
                &page,
                &format!("{depth} in bands of {tile_rows} tile rows"),
            );
        }
    }
}

/// Every corpus fixture's first pages render identically on the CPU and
/// with GPU pages, as `cpu_render` and `gpu_render` render them, the device
/// pages in bands of at most `tile_rows` tile rows (0: no bound of the
/// test's own).
fn corpus_pages_render_identically_with(cpu_render: Render, gpu_render: Diagnosed, tile_rows: u32) {
    const FIXTURES: &[&str] = &[
        "corpus-01-native-text-small.pdf",
        "corpus-02-native-vector-text.pdf",
        "corpus-03-native-text-dense.pdf",
        "corpus-04-ebook-mixed.pdf",
        "corpus-05-academic-book.pdf",
        "corpus-06-modern-layout-dct.pdf",
        "corpus-07-journal-dct-heavy.pdf",
        "corpus-08-scan-dct-1927.pdf",
        "corpus-09-scan-dct-1836.pdf",
        "corpus-10-scan-jbig2-jpx.pdf",
        "corpus-11-cmyk-swatches.pdf",
    ];
    let (mut found, mut on_device) = (0, 0);
    for fixture in FIXTURES {
        let Some(path) = corpus_fixture(fixture) else {
            continue;
        };
        found += 1;
        let cpu = open_session(&path, &SessionConfig::with_policy(BackendPolicy::CpuOnly))
            .expect("CPU session");
        let policy = gpu_page_policy();
        let Some(gpu) = gpu_pages_or_skip(policy, open_session(&path, &gpu_config(policy))) else {
            return;
        };
        for page in 1..=cpu.total_pages().min(4) {
            let what = format!("{fixture} page {page}, bands of {tile_rows} tile rows");
            let ((got, diag), bands) =
                dev::with_device_page_bands(tile_rows, || gpu_render(&gpu, page));
            assert_ne!(
                diag.device_page,
                DevicePage::Failed,
                "{what}: device failed"
            );
            assert_ne!(
                diag.device_page,
                DevicePage::NotOffered,
                "{what}: not offered"
            );
            eprintln!("{what}: {:?}", diag.device_page);
            if matches!(diag.device_page, DevicePage::Rendered { .. }) {
                on_device += 1;
                let rows = if tile_rows == 0 {
                    got.1
                } else {
                    tile_rows * 16
                };
                assert_eq!(bands, u64::from(got.1.div_ceil(rows)), "{what}: bands");
            } else {
                assert_eq!(bands, 0, "{what}: bands of a page not on the device");
            }
            assert_identical(&cpu_render(&cpu, page), &got, &what);
        }
    }
    // Every first page of the fixtures renders on the device.
    assert!(
        found < FIXTURES.len() || on_device == 41,
        "{on_device} fixture pages rendered on the device"
    );
}

/// Page `page` of `session` drawn by `render_page_bands` at [`SCALE`] and
/// `depth`: its samples as little-endian bytes, the bands handed to the
/// sink, and the diagnostics.
fn render_banded(
    session: &RasterSession,
    page: u32,
    depth: SampleDepth,
) -> (Vec<u8>, usize, PageDiagnostics) {
    let params = RenderParams::new(SCALE).with_depth(depth);
    let (mut bytes, mut bands) = (Vec::new(), 0);
    let diag = render_page_bands(session, page, &params, |band| {
        match band.bitmap {
            BandBitmap::Rgb8(b) => bytes.extend_from_slice(b.data()),
            BandBitmap::Rgb16(b) => bytes.extend(b.data().iter().flat_map(|v| v.to_le_bytes())),
            _ => panic!("an RGB band"),
        }
        bands += 1;
        Ok::<(), std::convert::Infallible>(())
    })
    .expect("banded render");
    (bytes, bands, diag)
}

/// A fixture page larger than one band of 1 MiB (`--band-mib 1`) is
/// offered to the device whole and renders there, counted on the device,
/// with the bytes of the CPU's bands, at 8 and 16 bits.
#[test]
fn a_page_larger_than_one_band_renders_on_the_device() {
    const BAND_BYTES: u64 = 1 << 20;
    let Some(path) = corpus_fixture("corpus-04-ebook-mixed.pdf") else {
        return;
    };
    let mut cpu_config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    cpu_config.band_bytes = BAND_BYTES;
    let cpu = open_session(&path, &cpu_config).expect("CPU session");
    let policy = gpu_page_policy();
    let mut config = gpu_config(policy);
    config.band_bytes = BAND_BYTES;
    let Some(gpu) = gpu_pages_or_skip(policy, open_session(&path, &config)) else {
        return;
    };
    for depth in [SampleDepth::Eight, SampleDepth::Sixteen] {
        let (want, cpu_bands, _) = render_banded(&cpu, 1, depth);
        assert!(cpu_bands > 1, "{depth:?}: {cpu_bands} CPU band");
        let (got, bands, diag) = render_banded(&gpu, 1, depth);
        assert!(
            matches!(diag.device_page, DevicePage::Rendered { .. }),
            "{depth:?}: {:?}",
            diag.device_page
        );
        assert_eq!(bands, 1, "{depth:?}: the device's page is handed whole");
        assert!(
            want == got,
            "{depth:?}: the device's page differs from the CPU's bands"
        );
    }
    let counts = gpu.device_page_counts().expect("a GPU-page session");
    assert_eq!((counts.rendered, counts.cpu()), (2, 0), "{counts}");
}
