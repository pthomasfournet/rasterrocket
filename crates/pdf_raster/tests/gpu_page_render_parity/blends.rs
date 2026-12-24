//! Pages painted under blend modes, as a page group, on the device
//! against the CPU.

use rasterrocket::{BackendPolicy, DevicePage, RasterOptions, dev, render_page_rgba};

use super::common::{assert_identical, session, stream_object, with_page_tree};
use super::{DEPTHS, gpu_session};

/// The blend modes, `/B0` … `/B15` in [`blend_page_pdf`].
const MODES: [&str; 16] = [
    "Normal",
    "Multiply",
    "Screen",
    "Overlay",
    "Darken",
    "Lighten",
    "ColorDodge",
    "ColorBurn",
    "HardLight",
    "SoftLight",
    "Difference",
    "Exclusion",
    "Hue",
    "Saturation",
    "Color",
    "Luminosity",
];

/// A one-page PDF of `content` on a 400 × 400 pt page with the group
/// attributes `page_group` (none when empty), whose resources name the
/// graphics states `/B0` … `/B15` (the blend modes of [`MODES`]), `/T`
/// (alpha) and `/SM` (a luminosity soft mask), the fonts `/F1` and `/F2`,
/// an image `/Im` and the transparency group forms `/I` (isolated, fills
/// under blend modes), `/N` (not isolated: fills, the image and text
/// under blend modes), `/D` (not isolated, drawing both under blend
/// modes) and `/K` (a knockout group).  A blend mode is reachable from
/// the page's resources, so the page is painted as a page group.
fn blend_page_pdf(page_group: &str, content: &[u8]) -> Vec<u8> {
    let group = |bbox: &str, attrs: &str, content: &str| {
        stream_object(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [{bbox}] \
                 /Group << /S /Transparency {attrs} >>"
            ),
            content.as_bytes(),
        )
    };
    let states = MODES
        .iter()
        .enumerate()
        .map(|(i, name)| format!("/B{i} << /BM /{name} >>"))
        .collect::<Vec<_>>()
        .join(" ");
    let page_group = if page_group.is_empty() {
        String::new()
    } else {
        format!("/Group << /S /Transparency {page_group} >>")
    };
    with_page_tree(&[
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] {page_group} \
             /Resources << /ExtGState << {states} /T << /ca 0.45 /CA 0.7 >> \
             /SM << /SMask << /S /Luminosity /G 5 0 R >> >> >> \
             /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> \
             /F2 << /Type /Font /Subtype /Type1 /BaseFont /Times-Italic >> >> \
             /XObject << /Im 6 0 R /I 7 0 R /N 8 0 R /D 9 0 R /K 10 0 R >> >> \
             /Contents 4 0 R >>"
        )
        .into_bytes(),
        stream_object("", content),
        group(
            "0 0 400 400",
            "/CS /DeviceGray",
            "0.2 g 0 0 130 400 re f 0.6 g 130 0 140 400 re f 1 g 270 0 130 400 re f",
        ),
        stream_object(
            "/Type /XObject /Subtype /Image /Width 3 /Height 2 /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Filter /ASCIIHexDecode",
            b"ff000000ff000000ff808080ffff0000ffff>",
        ),
        group(
            "0 0 200 150",
            "/I true",
            "0.9 0.2 0.1 rg 10.3 10.6 120 90 re f /B1 gs /T gs 0.1 0.3 0.9 rg 60 40 130 100 re f \
             /B10 gs 0.7 0.8 0.2 rg 90 20 80 110 re f \
             /B13 gs 0 0.5 0.6 RG 6 w 15 140 m 190 12 l S",
        ),
        group(
            "0 0 180 180",
            "",
            "/B3 gs 0.9 0.6 0.1 rg 10 10 150 120 re f /B12 gs q 110 0 0 80 40 60 cm /Im Do Q \
             /B9 gs /T gs 0.3 0.8 0.4 rg 70 20 100 150 re f \
             /B6 gs 0.5 0.4 0.9 rg BT /F1 60 Tf 12 70 Td (Mix) Tj ET",
        ),
        group(
            "0 0 400 400",
            "",
            "/B2 gs 0.2 0.5 0.7 rg 30 30 200 150 re f /B7 gs /T gs /I Do \
             /B14 gs q 1 0 0 1 120 60 cm /N Do Q /B4 gs 0.6 0.6 0.9 rg 180 30 120 180 re f",
        ),
        group(
            "0 0 200 150",
            "/K true",
            "0.5 g 0 0 100 100 re f /T gs 0 g 50 50 100 100 re f",
        ),
    ])
}

/// A background that leaves part of the page unpainted, then a grid of
/// fills, each under one blend mode, opaque and translucent, then a
/// stroke, text, an image and groups under blend modes.
fn blend_content() -> Vec<u8> {
    let mut steps = vec![String::from(
        "0.9 0.8 0.3 rg 20.4 30.7 300 320 re f 0.2 0.4 0.8 rg 120.3 10.6 250 200 re f \
         /T gs 0.7 0.1 0.5 rg 40 150 340 120 re f /B0 gs\n",
    )];
    for i in 0..16u8 {
        let x = f64::from(i % 4).mul_add(95.0, 8.3);
        let y = f64::from(i / 4).mul_add(95.0, 12.6);
        let alpha = if i % 2 == 0 { "/B0 gs /T gs" } else { "" };
        steps.push(format!(
            "q {alpha} /B{i} gs 0.{} 0.{} 0.{} rg {x} {y} 70 60 re f Q\n",
            1 + i % 9,
            9 - i % 7,
            3 + i % 5
        ));
    }
    steps.push(String::from(
        "q /B10 gs 0.9 0.5 0.1 RG 9 w 30 380 m 370 40 l S Q\n\
         q /B12 gs /T gs 0.4 0.2 0.9 rg BT /F2 70 Tf 30.3 180.6 Td (Blended) Tj ET Q\n\
         q /B8 gs 160 0 0 110 210.5 260.2 cm /Im Do Q\n\
         q /B15 gs /T gs 1 0 0 1 30.5 200.25 cm /I Do Q\n\
         q /B5 gs 1 0 0 1 200.2 20.6 cm /N Do Q\n\
         q /B11 gs 0.55 0 0 0.6 150.3 170.8 cm /T gs /D Do Q\n",
    ));
    steps.concat().into_bytes()
}

/// A page painted under each blend mode, as a page group, renders on the
/// device, identically to the CPU, at 8 and 16 bits; so does the page
/// under a page group that declares itself isolated in `DeviceRGB`.
#[test]
fn blended_pages_render_on_the_device_identically() {
    for page_group in ["", "/I true /CS /DeviceRGB"] {
        let pdf = blend_page_pdf(page_group, &blend_content());
        let Some(gpu) = gpu_session(pdf.clone()) else {
            return;
        };
        let cpu_session = session(pdf, BackendPolicy::CpuOnly);
        for (depth, cpu, gpu_render) in DEPTHS {
            let (page, diag) = gpu_render(&gpu, 1);
            assert!(
                matches!(diag.device_page, DevicePage::Rendered { commands } if commands >= 30),
                "{depth}: the device did not render the page: {:?}",
                diag.device_page
            );
            let want = cpu(&cpu_session, 1);
            assert!(want.2.iter().any(|&b| b != 0xff), "blank on the CPU");
            assert_identical(&want, &page, depth);
        }
    }
}

/// The blended page renders on the device in bands of one and of three
/// tile rows, identically to the CPU, at 8 and 16 bits.
#[test]
fn blended_pages_render_identically_in_bands() {
    let pdf = blend_page_pdf("", &blend_content());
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

/// A blended page the device does not take renders on the CPU, as the
/// page group it is, with the reason.
#[test]
fn declined_blended_pages_render_on_the_cpu_with_the_reason() {
    const FILLS: &[u8] = b"0.5 g 20 20 200 200 re f /B1 gs /T gs 0.9 0.3 0.1 rg 90 90 200 200 re f";
    let with = |tail: &[u8]| [FILLS, tail].concat();
    for (pdf, reason) in [
        (
            blend_page_pdf(
                "",
                b"0.5 g 20 20 200 200 re f /B3 gs 0 0 1 RG 0 w 10 10 m 300 300 l S",
            ),
            "blended hairline",
        ),
        (
            blend_page_pdf("", &with(b" /SM gs 0 0 1 rg 40 40 300 300 re f")),
            "soft mask in transparency group",
        ),
        (blend_page_pdf("", &with(b" /K Do")), "knockout group"),
        (blend_page_pdf("/K true", &with(b"")), "knockout group"),
        (
            blend_page_pdf("/CS /DeviceGray", &with(b"")),
            "gray transparency group",
        ),
        (
            blend_page_pdf("/CS /DeviceCMYK", &with(b"")),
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
            let want = cpu(&cpu_session, 1);
            assert!(want.2.iter().any(|&b| b != 0xff), "blank on the CPU");
            assert_identical(&want, &page, &format!("{depth} {reason}"));
        }
    }
}

/// A page rendered keeping its alpha is rendered on the CPU.
#[test]
fn a_transparent_render_stays_on_the_cpu() {
    let pdf = blend_page_pdf("", &blend_content());
    let Some(gpu) = gpu_session(pdf.clone()) else {
        return;
    };
    let cpu_session = session(pdf, BackendPolicy::CpuOnly);
    let opts = RasterOptions::default();
    let got = render_page_rgba(&gpu, 1, &opts).expect("rgba on the GPU-page session");
    assert_eq!(
        got.diagnostics.device_page,
        DevicePage::Ineligible("transparent background")
    );
    let want = render_page_rgba(&cpu_session, 1, &opts).expect("rgba on the CPU");
    assert!(got.pixels == want.pixels, "the transparent renders differ");
}
