//! Transparency group forms recorded for the device against the CPU
//! render.

use gpu::backend::page_device::PageDevice;
use pdf::Document;

use super::super::DeviceRecording;
use super::forms::stream;
use super::{
    DEPTHS, PageRenderer, Rng, VulkanBackend, backend, cpu, device, record, samples, unpainted,
};

/// The groups [`random_groups`] draws, by name.
const GROUPS: [&str; 10] = [
    "/I", "/N", "/P", "/R", "/D", "/D4", "/E", "/F", "/RGB", "/UC",
];

/// A form object of box `bbox` with the dictionary entries `extra`.
fn form(bbox: &str, extra: &str, content: &str) -> String {
    stream(
        &format!("/Type /XObject /Subtype /Form /BBox [{bbox}] {extra}"),
        content,
    )
}

/// A transparency group form of box `bbox` with the group attributes
/// `attrs`.
fn group(bbox: &str, attrs: &str, content: &str) -> String {
    form(
        bbox,
        &format!("/Group << /S /Transparency {attrs} >>"),
        content,
    )
}

/// Two overlapping fills, the second translucent.
const FILLS: &str = "0.9 0.2 0.1 rg 2 2 40 30 re f /T gs 0.1 0.3 0.9 rg 20 12 40 30 re f";

/// The groups of [`group_doc`] the device takes, and the plain form `/F`.
fn covered_groups() -> Vec<(u32, String)> {
    let fills = FILLS;
    vec![
        (
            7,
            group(
                "0 0 70 50",
                "/I true",
                &format!(
                    "{fills} /O gs 0 0.5 0 RG 3 w 5 45 m 60 5 l S \
                     /T gs 0 g BT /F1 14 Tf 4 30 Td (Group) Tj ET"
                ),
            ),
        ),
        (
            8,
            group(
                "0 0 60 60",
                "",
                "q 40 0 0 30 5 5 cm /Im Do Q q 10 10 m 55 20 l 30 55 l h W n \
                 /T gs 0.9 0.8 0 rg 0 0 60 60 re f Q",
            ),
        ),
        (
            9,
            group(
                "-50 -50 300 300",
                "",
                "/T gs 0.5 0.5 0.9 rg 10 10 50 40 re f",
            ),
        ),
        (
            10,
            form(
                "0 0 50 40",
                "/Matrix [0.8 0.6 -0.6 0.8 30 0] /Group << /S /Transparency >>",
                fills,
            ),
        ),
        (
            11,
            group(
                "0 0 120 90",
                "/I true",
                "0.2 0.7 0.3 rg 0 0 50 50 re f /T gs /I Do /O gs 0.6 0 0.6 rg 30 30 40 20 re f \
                 q 1 0 0 1 40 20 cm /N Do Q /T gs 0 0.4 0.8 rg 60 10 40 60 re f",
            ),
        ),
        (
            12,
            group(
                "0 0 120 90",
                "",
                "/T gs 0.9 0.1 0.5 rg 5 5 60 40 re f /I Do",
            ),
        ),
        (
            13,
            group(
                "0 0 120 90",
                "/I true",
                "0.1 0.8 0.8 rg 20 0 50 60 re f /T gs /D2 Do",
            ),
        ),
        (
            14,
            group(
                "0 0 120 90",
                "",
                "/T gs 0.7 0.7 0 rg 0 20 90 30 re f /D3 Do 0 0 0.5 rg 50 40 30 30 re f",
            ),
        ),
        (15, group("0 0 120 90", "", "/D4 Do")),
        (19, group("0 0 60 60", "/CS /DeviceRGB", fills)),
        (22, group("0 0 10 10", "", "")),
        (
            23,
            form("0 0 100 80", "", "0.4 g 0 0 30 30 re f /T gs /I Do"),
        ),
        (
            24,
            group(
                "0 0 80 70",
                "",
                &format!("0.3 0.9 0.6 rg 0 0 80 70 re f 10 15 45 35 re W n {fills}"),
            ),
        ),
    ]
}

/// The groups of [`group_doc`] that refuse the recording.
fn refused_groups() -> Vec<(u32, String)> {
    let fills = FILLS;
    vec![
        (16, group("0 0 60 60", "/K true", fills)),
        (17, group("0 0 60 60", "/CS /DeviceGray", fills)),
        (18, group("0 0 60 60", "/CS /DeviceCMYK", fills)),
        (20, group("0 0 60 60", "", "/SM gs 0.3 g 0 0 50 50 re f")),
        (21, group("0 0 120 90", "", "/SM gs /I Do")),
    ]
}

/// A page drawing transparency group forms: `/I` (isolated: overlapping
/// fills, one translucent, a stroke and text), `/N` (non-isolated: an
/// image, and a fill under a path clip), `/P` (its box larger than its
/// content and the page), `/R` (under a rotated matrix), `/D` (drawing
/// `/I` and `/N` with fills between), `/D4` → `/D3` → `/D2` → `/I` (four
/// groups deep), `/D5` (a group drawing `/D4`), `/K` (knockout), `/GY`
/// (gray), `/CM` (CMYK), `/RGB` (`DeviceRGB`), `/MI` (a fill under a soft
/// mask inside it), `/DM` (a group under a soft mask inside it), `/E`
/// (empty), `/UC` (its content leaves a clip set), `/F` (a form that is
/// no group, drawing `/I`); with graphics states `/T` (alpha constants),
/// `/O` (opaque), `/M` (`Multiply`) and `/SM` (a luminosity soft mask of
/// three gray bands).
fn group_doc() -> Document {
    let mut objects: Vec<(u32, String)> = vec![
        (
            4,
            "<< /Type /Page /MediaBox [0 0 120 90] /Resources << \
             /ExtGState << /T << /ca 0.4 /CA 0.6 >> /O << /ca 1 /CA 1 >> \
             /M << /BM /Multiply >> /SM << /SMask << /S /Luminosity /G 5 0 R >> >> >> \
             /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
             /XObject << /Im 6 0 R /I 7 0 R /N 8 0 R /P 9 0 R /R 10 0 R /D 11 0 R \
             /D2 12 0 R /D3 13 0 R /D4 14 0 R /D5 15 0 R /K 16 0 R /GY 17 0 R /CM 18 0 R \
             /RGB 19 0 R /MI 20 0 R /DM 21 0 R /E 22 0 R /F 23 0 R /UC 24 0 R >> >> >>"
                .into(),
        ),
        (
            5,
            group(
                "0 0 120 90",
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
    ];
    objects.extend(covered_groups());
    objects.extend(refused_groups());
    objects.sort_by_key(|(id, _)| *id);
    crate::test_helpers::make_doc_with_objects(&objects)
}

/// A random content stream drawing the groups of [`GROUPS`] under random
/// axis-aligned and flipped matrices, at random alphas, under rectangle
/// clips, with fills between; with `masked`, some under the soft mask.
fn random_groups(rng: &mut Rng, masked: bool) -> Vec<u8> {
    let mut s = vec![String::from("1 0 0 1 0.3 -0.2 cm")];
    for _ in 0..10 {
        s.push("q".into());
        if rng.below(4) == 0 {
            let (x, y) = (rng.coord(120), rng.coord(90));
            s.push(format!("{x} {y} 60 50 re W n"));
        }
        s.push(if rng.below(2) == 0 { "/T gs" } else { "/O gs" }.into());
        if rng.below(3) == 0 {
            s.push(format!(
                "{} g {} {} 20 15 re f",
                rng.unit(),
                rng.coord(120),
                rng.coord(90)
            ));
        }
        if masked && rng.below(3) == 0 {
            s.push("/SM gs".into());
        }
        let (sx, sy) = (rng.unit().mul_add(1.2, 0.4), rng.unit().mul_add(1.2, 0.4));
        let flip = if rng.below(4) == 0 { -1.0 } else { 1.0 };
        let (tx, ty) = (rng.coord(60), rng.coord(40));
        s.push(format!("{} 0 0 {sy} {tx} {ty} cm", sx * flip));
        s.push(format!(
            "{} Do",
            GROUPS[usize::try_from(rng.below(10)).expect("small")]
        ));
        s.push("Q".into());
    }
    s.join(" ").into_bytes()
}

/// Random group pages recorded and rendered on `backend` (or the host
/// model) match the CPU render at 8 and 16 bits.
fn recorded_group_pages_match_the_cpu_render(backend: Option<&VulkanBackend>, paths: bool) {
    let doc = group_doc();
    let mut rng = Rng(0x62_09F0);
    for round in 0..8 {
        let content = random_groups(&mut rng, round % 2 == 1);
        let text = String::from_utf8_lossy(&content);
        if let DeviceRecording::Refused(reason) = record(&doc, 120, 90, &content) {
            panic!("round {round} refused: {reason}:\n{text}");
        }
        for depth in DEPTHS {
            let want = cpu(&doc, 120, 90, depth, &content);
            let got = device(backend, &doc, (120, 90), depth, &content, paths);
            if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                panic!(
                    "{} bits, round {round}, outlines {paths}: pixel ({}, {}) sample {} is {} \
                     recorded, {} on the CPU:\n{text}",
                    depth.bits(),
                    i / 3 % 120,
                    i / 3 / 120,
                    i % 3,
                    got[i],
                    want[i]
                );
            }
        }
    }
}

#[test]
fn device_group_pages_match_the_cpu_render() {
    let Some(backend) = backend() else {
        return;
    };
    recorded_group_pages_match_the_cpu_render(Some(&backend), backend.page_paths());
    recorded_group_pages_match_the_cpu_render(Some(&backend), false);
}

#[test]
fn host_model_of_group_pages_matches_the_cpu_render() {
    recorded_group_pages_match_the_cpu_render(None, true);
    recorded_group_pages_match_the_cpu_render(None, false);
}

/// Each group alone, at both alphas, with and without the soft mask,
/// matches the CPU render in the host model.
#[test]
fn each_group_matches_the_cpu_render() {
    let doc = group_doc();
    for name in GROUPS {
        for state in ["/O gs", "/T gs", "/SM gs", "/SM gs /T gs"] {
            let content =
                format!("0.9 0.9 0.5 rg 0 0 120 90 re f {state} 1 0 0 1 9.5 7.25 cm {name} Do");
            assert!(
                matches!(
                    record(&doc, 120, 90, content.as_bytes()),
                    DeviceRecording::Recorded(_)
                ),
                "{content}"
            );
            for depth in DEPTHS {
                assert_eq!(
                    device(None, &doc, (120, 90), depth, content.as_bytes(), true),
                    cpu(&doc, 120, 90, depth, content.as_bytes()),
                    "{} bits: {content}",
                    depth.bits()
                );
            }
        }
    }
}

#[test]
fn groups_the_device_does_not_take_refuse_with_their_reason() {
    let doc = group_doc();
    let refused = |content: &[u8]| match record(&doc, 120, 90, content) {
        DeviceRecording::Refused(reason) => reason,
        DeviceRecording::Recorded(_) => "",
    };
    assert_eq!(refused(b"/K Do"), "knockout group");
    assert_eq!(refused(b"/GY Do"), "gray transparency group");
    assert_eq!(refused(b"/CM Do"), "transparency group colour space");
    assert_eq!(refused(b"/M gs /I Do /M gs /N Do"), "");
    assert_eq!(refused(b"/D5 Do"), "transparency group depth");
    // A masked fill, and a masked group, inside a group.
    assert_eq!(refused(b"/MI Do"), "soft mask in transparency group");
    assert_eq!(refused(b"/DM Do"), "soft mask in transparency group");
    // The mask applies to the group's composite; the groups inside it
    // inherit none.
    assert_eq!(refused(b"/SM gs /D Do"), "");
    assert_eq!(
        refused(b"/I Do /N Do /P Do /R Do /D Do /D4 Do /E Do /F Do /RGB Do /UC Do"),
        ""
    );
}

/// A page refused inside a nested group renders on the CPU, by the
/// renderer that takes over, as a page never recorded.
#[test]
fn a_refused_group_page_renders_on_the_cpu_unchanged() {
    let doc = group_doc();
    for content in [
        &b"0.5 g 0 0 60 60 re f /T gs /D5 Do 0 0 1 rg 5 5 20 20 re f"[..],
        b"0.5 g 0 0 60 60 re f /T gs /MI Do 0 0 1 rg 5 5 20 20 re f",
        b"/D Do /DM Do /I Do",
    ] {
        let ops = crate::content::parse(content);
        for depth in DEPTHS {
            let mut first = unpainted(&doc, 120, 90, depth);
            first.record_for_device(true).expect("an RGB page records");
            first.execute(&ops);
            assert!(matches!(
                first.take_device_recording(),
                Some(DeviceRecording::Refused(_))
            ));
            let fallback = first.take_device_fallback();
            let mut second = super::renderer(&doc, 120, 90, depth);
            second.resume_after_device(fallback);
            second.execute(&ops);
            assert_eq!(
                samples(&second),
                cpu(&doc, 120, 90, depth, content),
                "{} bits: {}",
                depth.bits(),
                String::from_utf8_lossy(content)
            );
        }
    }
}

/// A group's content is recorded as commands; nothing paints the canvas.
#[test]
fn a_group_records_its_content_stamped() {
    let doc = group_doc();
    let content = b"0 0 1 rg 0 0 5 5 re f /I Do";
    let mut r: PageRenderer<'_> = unpainted(&doc, 120, 90, DEPTHS[0]);
    let before = samples(&r);
    r.record_for_device(true).expect("an RGB page records");
    r.execute(&crate::content::parse(content));
    assert_eq!(samples(&r), before, "the canvas is not painted");
    let Some(DeviceRecording::Recorded(page)) = r.take_device_recording() else {
        panic!("the group was refused");
    };
    assert!(page.len() > 4, "{} commands", page.len());
    assert_eq!(page.group_depth(), 0, "the group is closed");
}
