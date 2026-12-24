//! Blend modes and the page group recorded for the device against the
//! CPU render.

use color::SampleDepth;
use gpu::backend::page_device::PageDevice;
use pdf::Document;

use super::super::DeviceRecording;
use super::forms::stream;
use super::{
    DEPTHS, Rng, VulkanBackend, backend, cpu_in, device_in, renderer_in, samples, unpainted,
};
use crate::resources::{GroupSpace, TransparencyGroupParams};

/// The blend modes, `/B0` … `/B15` in [`blend_doc`].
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

/// The groups [`random_blends`] draws, by name.
const GROUPS: [&str; 4] = ["/I", "/N", "/D", "/D2"];

const SIZE: (u32, u32) = (120, 90);

/// A transparency group form of box `0 0 120 90` with the group
/// attributes `attrs`.
fn group(attrs: &str, content: &str) -> String {
    stream(
        &format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 120 90] \
             /Group << /S /Transparency {attrs} >>"
        ),
        content,
    )
}

/// A page whose graphics states are `/B0` … `/B15` (the blend modes of
/// [`MODES`]), `/T` (alpha constants), `/O` (opaque) and `/SM` (a
/// luminosity soft mask), drawing an image `/Im`, a stencil `/St` and the
/// transparency groups `/I` (isolated, fills under blend modes), `/N`
/// (not isolated: fills, an image and text under blend modes), `/D` (not
/// isolated, drawing `/I` and `/N` under blend modes), `/D2` (isolated,
/// drawing `/D` under a blend mode), `/D3` (drawing `/D2`: four groups
/// deep) and `/K` (knockout).
fn blend_doc() -> Document {
    let states = MODES
        .iter()
        .enumerate()
        .map(|(i, name)| format!("/B{i} << /BM /{name} >>"))
        .collect::<Vec<_>>()
        .join(" ");
    let objects: Vec<(u32, String)> = vec![
        (
            4,
            format!(
                "<< /Type /Page /MediaBox [0 0 120 90] /Resources << /ExtGState << {states} \
                 /T << /ca 0.4 /CA 0.6 >> /O << /ca 1 /CA 1 >> \
                 /SM << /SMask << /S /Luminosity /G 5 0 R >> >> >> \
                 /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
                 /XObject << /Im 6 0 R /St 7 0 R /I 8 0 R /N 9 0 R /D 10 0 R /D2 11 0 R \
                 /D3 12 0 R /K 13 0 R >> >> >>"
            ),
        ),
        (
            5,
            group(
                "/CS /DeviceGray",
                "0.2 g 0 0 40 90 re f 0.6 g 40 0 40 90 re f 1 g 80 0 40 90 re f",
            ),
        ),
        (
            6,
            stream(
                "/Type /XObject /Subtype /Image /Width 3 /Height 2 /ColorSpace /DeviceRGB \
                 /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                "ff000000ff000000ff808080ffff0000ffff>",
            ),
        ),
        (
            7,
            stream(
                "/Type /XObject /Subtype /Image /Width 8 /Height 2 /ImageMask true \
                 /BitsPerComponent 1 /Filter /ASCIIHexDecode",
                "a5c3>",
            ),
        ),
        (
            8,
            group(
                "/I true",
                "0.9 0.2 0.1 rg 2 2 40 30 re f /B1 gs /T gs 0.1 0.3 0.9 rg 20 12 40 30 re f \
                 /B10 gs /O gs 0.7 0.8 0.2 rg 30 20 30 30 re f \
                 /B13 gs 0.2 0.9 0.6 RG 4 w 5 45 m 60 5 l S",
            ),
        ),
        (
            9,
            group(
                "",
                "/B3 gs 0.9 0.6 0.1 rg 4 4 50 40 re f /B12 gs q 40 0 0 30 20 20 cm /Im Do Q \
                 /B9 gs /T gs 0.3 0.8 0.4 rg 30 10 40 50 re f \
                 /B6 gs 0.5 0.4 0.9 rg BT /F1 22 Tf 6 30 Td (Mix) Tj ET \
                 /B11 gs 0.9 0.1 0.6 rg q 30 0 0 20 50 40 cm /St Do Q",
            ),
        ),
        (
            10,
            group(
                "",
                "/B2 gs 0.2 0.5 0.7 rg 10 10 60 40 re f /B7 gs /T gs /I Do \
                 /B14 gs /O gs 1 0 0 1 20 15 cm /N Do /B4 gs 0.6 0.6 0.9 rg 0 0 30 30 re f",
            ),
        ),
        (
            11,
            group(
                "/I true",
                "0.8 0.7 0.2 rg 0 0 50 60 re f /B15 gs /T gs /D Do",
            ),
        ),
        (12, group("", "/B8 gs /D2 Do")),
        (13, group("/K true", "0.5 g 0 0 50 50 re f")),
    ];
    crate::test_helpers::make_doc_with_objects(&objects)
}

/// The page groups a page is recorded under: none, the default one and
/// an isolated one.
fn page_groups() -> [Option<TransparencyGroupParams>; 3] {
    let group = TransparencyGroupParams::default();
    [
        None,
        Some(group),
        Some(TransparencyGroupParams {
            isolated: true,
            ..group
        }),
    ]
}

/// A background of fills that leaves part of the page unpainted, one of
/// them translucent.
const BACKGROUND: &str = "0.9 0.8 0.3 rg 0 0 80 90 re f 0.2 0.4 0.8 rg 30 20 70 50 re f \
                          /T gs 0.7 0.1 0.5 rg 10 40 100 30 re f /O gs";

/// Every kind of paint under the blend mode `/B{mode}`, opaque and
/// translucent, over [`BACKGROUND`].
fn paints_under(mode: usize) -> String {
    format!(
        "{BACKGROUND} /B{mode} gs 0.8 0.3 0.6 rg 5.5 5.25 50 40 re f \
         /T gs 0.1 0.7 0.9 rg 40 30 m 110 35 l 70 85 l h f \
         0.9 0.5 0.1 RG 5 w 10 80 m 100 10 l S /O gs 0.3 0.9 0.2 RG 3 w 10 10 m 100 80 l S \
         0.4 0.2 0.9 rg BT /F1 30 Tf 8 50 Td (Blend) Tj ET \
         q 50 0 0 40 60 5 cm /Im Do Q /T gs q 40 0 0 30 4 55 cm /Im Do Q \
         0.9 0.9 0.1 rg q 60 0 0 20 30 60 cm /St Do Q \
         q 0.7 0 0 0.7 30 2 cm /I Do Q /O gs q 0.6 0 0 0.6 2 30 cm /N Do Q"
    )
}

/// A random content stream of paints and groups under random blend
/// modes, alphas and rectangle clips.
fn random_blends(rng: &mut Rng) -> Vec<u8> {
    let (w, h) = SIZE;
    let mut steps = vec![format!("1 0 0 1 0.3 -0.2 cm {BACKGROUND}")];
    for _ in 0..14 {
        steps.push("q".into());
        if rng.below(4) == 0 {
            steps.push(format!("{} {} 70 60 re W n", rng.coord(w), rng.coord(h)));
        }
        steps.push(if rng.below(2) == 0 { "/T gs" } else { "/O gs" }.into());
        if rng.below(5) != 0 {
            steps.push(format!("/B{} gs", rng.below(16)));
        }
        steps.push(format!(
            "{} {} {} rg {} {} {} RG",
            rng.unit(),
            rng.unit(),
            rng.unit(),
            rng.unit(),
            rng.unit(),
            rng.unit()
        ));
        let (x, y) = (rng.coord(w), rng.coord(h));
        steps.push(match rng.below(7) {
            0 => format!("{x} {y} 50 40 re f"),
            1 => format!(
                "{x} {y} m {} {} l {} {} l h f*",
                rng.coord(w),
                rng.coord(h),
                rng.coord(w),
                rng.coord(h)
            ),
            2 => format!(
                "{} w {x} {y} m {} {} l {} {} l S",
                rng.unit().mul_add(8.0, 0.5),
                rng.coord(w),
                rng.coord(h),
                rng.coord(w),
                rng.coord(h)
            ),
            3 => format!("BT /F1 26 Tf {x} {y} Td (Blend) Tj ET"),
            4 => format!("{} 0 0 40 {x} {y} cm /Im Do", rng.unit().mul_add(60.0, 5.0)),
            5 => format!("50 0 0 30 {x} {y} cm /St Do"),
            _ => format!(
                "{} 0 0 {} {} {} cm {} Do",
                rng.unit().mul_add(0.8, 0.4),
                rng.unit().mul_add(0.8, 0.4),
                x / 2.0,
                y / 2.0,
                GROUPS[usize::try_from(rng.below(4)).expect("small")]
            ),
        });
        steps.push("Q\n".into());
    }
    steps.join(" ").into_bytes()
}

/// `content` recorded under `group` and rendered on `backend` (or the
/// host model) is the CPU render, at 8 and 16 bits.
fn assert_matches_the_cpu(
    backend: Option<&VulkanBackend>,
    doc: &Document,
    content: &[u8],
    (paths, group): (bool, Option<TransparencyGroupParams>),
    what: &str,
) {
    let (width, _) = SIZE;
    let text = String::from_utf8_lossy(content);
    for depth in DEPTHS {
        let want = cpu_in(doc, SIZE, depth, content, (true, group));
        let got = device_in(backend, doc, SIZE, depth, content, (paths, true, group));
        if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
            let differing = (0..want.len()).filter(|&i| got[i] != want[i]).count();
            panic!(
                "{} bits, {what}, outlines {paths}, page group {group:?}: {differing} samples \
                 differ; pixel ({}, {}) sample {} is {} recorded, {} on the CPU:\n{text}",
                depth.bits(),
                i / 3 % width as usize,
                i / 3 / width as usize,
                i % 3,
                got[i],
                want[i]
            );
        }
    }
}

fn random_blend_pages_match_the_cpu_render(backend: Option<&VulkanBackend>, paths: bool) {
    let doc = blend_doc();
    let mut rng = Rng(0xB1E2_D0C5);
    for round in 0..9 {
        let content = random_blends(&mut rng);
        let group = page_groups()[round % 3];
        assert_matches_the_cpu(
            backend,
            &doc,
            &content,
            (paths, group),
            &format!("round {round}"),
        );
    }
}

/// Every kind of paint under each blend mode, on the page and in the
/// page group, matches the CPU render in the host model.
#[test]
fn each_blend_mode_matches_the_cpu_render() {
    let doc = blend_doc();
    for (mode, name) in MODES.iter().enumerate() {
        let content = paints_under(mode);
        for group in page_groups() {
            assert_matches_the_cpu(None, &doc, content.as_bytes(), (true, group), name);
        }
    }
}

/// Each group under each blend mode, at both alphas, on the page and in
/// the page group.
#[test]
fn each_group_under_each_blend_mode_matches_the_cpu_render() {
    let doc = blend_doc();
    for (mode, mode_name) in MODES.iter().enumerate() {
        for (name, group) in [("/D", None), ("/D2", None), ("/D3", None), ("/D2", Some(1))] {
            let state = if mode % 2 == 0 { "/T gs" } else { "/O gs" };
            let content = format!("{BACKGROUND} {state} /B{mode} gs 1 0 0 1 9.5 7.25 cm {name} Do");
            let group = group.and_then(|i: usize| page_groups()[i]);
            assert_matches_the_cpu(
                None,
                &doc,
                content.as_bytes(),
                (mode % 3 != 0, group),
                &format!("{name} under {mode_name}"),
            );
        }
    }
}

#[test]
fn host_model_of_blend_pages_matches_the_cpu_render() {
    random_blend_pages_match_the_cpu_render(None, true);
    random_blend_pages_match_the_cpu_render(None, false);
}

#[test]
fn device_blend_pages_match_the_cpu_render() {
    let Some(backend) = backend() else {
        return;
    };
    let doc = blend_doc();
    random_blend_pages_match_the_cpu_render(Some(&backend), backend.page_paths());
    random_blend_pages_match_the_cpu_render(Some(&backend), false);
    for (mode, name) in MODES.iter().enumerate().skip(1) {
        let content = paints_under(mode);
        let group = page_groups()[mode % 3];
        assert_matches_the_cpu(
            Some(&backend),
            &doc,
            content.as_bytes(),
            (backend.page_paths(), group),
            name,
        );
    }
}

/// The recording of `content` on an 8-bit page under `group`, or the
/// reason it is refused, `""` for none.
fn refusal(doc: &Document, content: &[u8], group: Option<TransparencyGroupParams>) -> &'static str {
    let mut r = unpainted(doc, SIZE.0, SIZE.1, SampleDepth::Eight);
    if let Err(reason) = r.record_for_device_in(true, group) {
        return reason;
    }
    r.execute(&crate::content::parse(content));
    match r.take_device_recording().expect("recorded") {
        DeviceRecording::Refused(reason) => reason,
        DeviceRecording::Recorded(_) => "",
    }
}

#[test]
fn blends_the_device_does_not_take_refuse_with_their_reason() {
    let doc = blend_doc();
    let group = TransparencyGroupParams::default();
    for (i, _) in MODES.iter().enumerate() {
        let content = paints_under(i);
        assert_eq!(refusal(&doc, content.as_bytes(), None), "");
        assert_eq!(refusal(&doc, content.as_bytes(), Some(group)), "");
    }
    assert_eq!(refusal(&doc, b"/D3 Do", None), "");
    assert_eq!(
        refusal(&doc, b"/B1 gs 0 w 0 0 m 9 9 l S", None),
        "blended hairline"
    );
    assert_eq!(refusal(&doc, b"/K Do", None), "knockout group");
    assert_eq!(refusal(&doc, b"/K Do", Some(group)), "knockout group");
    // The page group is one of the device's levels.
    assert_eq!(
        refusal(&doc, b"/D3 Do", Some(group)),
        "transparency group depth"
    );
    assert_eq!(refusal(&doc, b"/D2 Do", Some(group)), "");
    // A soft mask on the page applies inside the page group.
    assert_eq!(refusal(&doc, b"/SM gs 0 0 50 50 re f", None), "");
    assert_eq!(
        refusal(&doc, b"/SM gs 0 0 50 50 re f", Some(group)),
        "soft mask in transparency group"
    );
    assert_eq!(
        refusal(&doc, b"/SM gs /I Do", Some(group)),
        "soft mask in transparency group"
    );
    // A page group the device does not composite refuses before the page
    // is interpreted, as does a canvas that keeps its alpha.
    let knockout = TransparencyGroupParams {
        knockout: true,
        ..group
    };
    let gray = TransparencyGroupParams {
        space: Some(GroupSpace::Gray),
        ..group
    };
    assert_eq!(refusal(&doc, b"", Some(knockout)), "knockout group");
    assert_eq!(refusal(&doc, b"", Some(gray)), "gray transparency group");
    let mut transparent = renderer_in(&doc, SIZE, SampleDepth::Eight, Some(group));
    assert_eq!(
        transparent.record_for_device(true),
        Err("transparent background")
    );
    assert_eq!(
        transparent.record_for_device_in(true, Some(group)),
        Err("transparent background")
    );
}

/// A page refused inside its page group renders on the CPU, by the
/// renderer that takes over with the page group, as a page never
/// recorded.
#[test]
fn a_refused_page_group_page_renders_on_the_cpu_unchanged() {
    let doc = blend_doc();
    let group = Some(TransparencyGroupParams::default());
    for content in [
        &b"0.5 g 0 0 60 60 re f /B1 gs /T gs /D3 Do 0 0 1 rg 5 5 20 20 re f"[..],
        b"0.9 0.2 0.2 rg 0 0 60 60 re f /B10 gs /SM gs 0 0 1 rg 5 5 90 70 re f",
        b"/B3 gs /D Do /K Do /I Do",
    ] {
        let ops = crate::content::parse(content);
        for depth in DEPTHS {
            let mut first = unpainted(&doc, SIZE.0, SIZE.1, depth);
            first
                .record_for_device_in(true, group)
                .expect("an RGB page records");
            first.execute(&ops);
            assert!(matches!(
                first.take_device_recording(),
                Some(DeviceRecording::Refused(_))
            ));
            let fallback = first.take_device_fallback();
            let mut second = renderer_in(&doc, SIZE, depth, group);
            second.resume_after_device(fallback);
            second.execute(&ops);
            second
                .target
                .canvas
                .composite_onto_white(&mut second.buffers);
            assert_eq!(
                samples(&second),
                cpu_in(&doc, SIZE, depth, content, (true, group)),
                "{} bits: {}",
                depth.bits(),
                String::from_utf8_lossy(content)
            );
        }
    }
}

/// A page group's paints are recorded inside the device's page group,
/// which the recording closes, each under its blend mode.
#[test]
fn a_page_group_records_its_paints_inside_the_device_group() {
    let doc = blend_doc();
    let record = |group| {
        let mut r = unpainted(&doc, SIZE.0, SIZE.1, SampleDepth::Eight);
        r.record_for_device_in(true, group)
            .expect("an RGB page records");
        r.execute(&crate::content::parse(
            b"0 0 50 50 re f /B5 gs 10 10 50 50 re f /B12 gs /T gs /N Do /B0 gs 0 0 9 9 re f",
        ));
        let DeviceRecording::Recorded(page) = r.take_device_recording().expect("recorded") else {
            panic!("the content was refused");
        };
        page
    };
    let plain = record(None);
    let grouped = record(Some(TransparencyGroupParams::default()));
    assert!(plain.len() > 4, "{} commands", plain.len());
    assert_eq!(plain.len(), grouped.len());
    assert_eq!((plain.group_depth(), grouped.group_depth()), (0, 0));
    // The page group is one record of ten words more.
    assert_eq!(grouped.bytes(), plain.bytes() + 40);
}
