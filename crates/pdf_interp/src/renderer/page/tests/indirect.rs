//! Any value of a resource dictionary, and any element of an array value,
//! may be an indirect reference (ISO 32000-2 §7.3.10): a resource written
//! with its entries indirect renders as the same resource written with
//! them direct.

use std::fmt::Write as _;

use super::*;

/// The page side of the tests in pixels at 72 dpi.
const SIZE: u32 = 10;

/// A resource case: the page's `/Resources` entries naming objects 5
/// onwards, the bodies of those objects, and the content that paints
/// them.  A value written `«v»` in a body is `v` itself in the direct
/// variant and a reference to an object holding `v` in the indirect one.
struct Case {
    name: &'static str,
    resources: &'static str,
    objects: Vec<String>,
    content: &'static str,
}

/// A stream object of dictionary entries `entries` and data `data`.
fn stream(entries: &str, data: &str) -> String {
    format!(
        "<< {entries} /Length {} >>\nstream\n{data}\nendstream",
        data.len()
    )
}

/// The object bodies of `objects` (5 onwards) with each `«v»` replaced by
/// `v`, or, when `indirect`, by a reference to a new object holding `v`;
/// the new objects follow.
fn bodies(objects: &[String], indirect: bool) -> Vec<String> {
    let first_extra = 5 + objects.len();
    let mut extra = Vec::new();
    let mut out: Vec<String> = objects
        .iter()
        .map(|body| {
            let mut text = String::new();
            let mut rest = body.as_str();
            while let Some(open) = rest.find('«') {
                text.push_str(&rest[..open]);
                let after = &rest[open + '«'.len_utf8()..];
                let close = after.find('»').expect("every « is closed");
                let value = &after[..close];
                if indirect {
                    write!(text, "{} 0 R", first_extra + extra.len()).expect("writes to a String");
                    extra.push(value.to_owned());
                } else {
                    text.push_str(value);
                }
                rest = &after[close + '»'.len_utf8()..];
            }
            text.push_str(rest);
            text
        })
        .collect();
    out.extend(extra);
    out
}

/// `case` rendered on an RGB canvas with its marked values direct, or
/// indirect.
fn render_case(case: &Case, indirect: bool) -> Vec<u8> {
    let page = format!("<< /Type /Page /Resources << {} >> >>", case.resources);
    let objects: Vec<(u32, String)> = std::iter::once(page)
        .chain(bodies(&case.objects, indirect))
        .enumerate()
        .map(|(i, body)| (4 + u32::try_from(i).expect("few objects"), body))
        .collect();
    let doc = crate::test_helpers::make_doc_with_objects(&objects);
    render_canvas(&doc, SIZE, case.content.as_bytes(), false)
}

/// The cases of image and form `XObject`s.
fn xobject_cases() -> Vec<Case> {
    vec![
        Case {
            name: "image /Subtype /Width /Height /BitsPerComponent /Decode",
            resources: "/XObject << /Im 5 0 R >>",
            objects: vec![stream(
                "/Type /XObject /Subtype «/Image» /Width «2» /Height «2» \
                 /ColorSpace /DeviceGray /BitsPerComponent «8» /Decode «[1 0]» \
                 /Filter /ASCIIHexDecode",
                "00FF40C0>",
            )],
            content: "q 10 0 0 10 0 0 cm /Im Do Q",
        },
        Case {
            name: "image /Decode element",
            resources: "/XObject << /Im 5 0 R >>",
            objects: vec![stream(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Decode [«1» 0] \
                 /Filter /ASCIIHexDecode",
                "00FF40C0>",
            )],
            content: "q 10 0 0 10 0 0 cm /Im Do Q",
        },
        Case {
            name: "stencil /ImageMask",
            resources: "/XObject << /Im 5 0 R >>",
            objects: vec![stream(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ImageMask «true» \
                 /Filter /ASCIIHexDecode",
                "4080>",
            )],
            content: "1 0 0 rg q 10 0 0 10 0 0 cm /Im Do Q",
        },
        Case {
            name: "form /BBox element /Matrix",
            resources: "/XObject << /Fm 5 0 R >>",
            objects: vec![stream(
                "/Type /XObject /Subtype «/Form» /BBox [0 0 «5» 5] \
                 /Matrix «[1 0 0 1 2 3]»",
                "0 0 1 rg 0 0 10 10 re f",
            )],
            content: "/Fm Do",
        },
        Case {
            name: "form /BBox",
            resources: "/XObject << /Fm 5 0 R >>",
            objects: vec![stream(
                "/Type /XObject /Subtype /Form /BBox «[1 2 6 4]» /Matrix [1 0 0 1 2 «3»]",
                "0 0 1 rg 0 0 10 10 re f",
            )],
            content: "/Fm Do",
        },
    ]
}

/// The cases of graphics states, shadings and patterns.
fn paint_cases() -> Vec<Case> {
    vec![
        Case {
            name: "ExtGState /ca /CA /LW",
            resources: "/ExtGState << /GS 5 0 R >>",
            objects: vec!["<< /Type /ExtGState /ca «0.5» /CA «0.25» /LW «3» >>".to_owned()],
            content: "/GS gs 0 0 1 rg 1 1 4 4 re f 1 0 0 RG 2 8 m 8 8 l S",
        },
        Case {
            name: "axial /Coords /Domain, function /C0 /C1 element",
            resources: "/Shading << /Sh 5 0 R >>",
            objects: vec![
                "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords «[0 0 10 0]» \
                 /Domain «[0 1]» /Function << /FunctionType 2 /Domain [0 1] \
                 /C0 «[1 0 0]» /C1 [0 «1» 0] /N «1» >> >>"
                    .to_owned(),
            ],
            content: "/Sh sh",
        },
        Case {
            name: "axial /Coords element",
            resources: "/Shading << /Sh 5 0 R >>",
            objects: vec![
                "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 «10» 0] \
                 /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>"
                    .to_owned(),
            ],
            content: "/Sh sh",
        },
        Case {
            name: "ExtGState /BM, /BM element",
            resources: "/ExtGState << /GS 5 0 R /GA 6 0 R >>",
            objects: vec![
                "<< /Type /ExtGState /BM «/Difference» >>".to_owned(),
                "<< /Type /ExtGState /BM [«/Multiply» /Normal] >>".to_owned(),
            ],
            content: "1 0 0 rg 0 0 10 10 re f q /GS gs 0 0 1 rg 2 2 3 3 re f Q \
                      /GA gs 0 1 0 rg 5 5 3 3 re f",
        },
        Case {
            name: "tiling /PatternType /PaintType /BBox /XStep /YStep /Matrix",
            resources: "/Pattern << /P 5 0 R >>",
            objects: vec![stream(
                "/Type /Pattern /PatternType «1» /PaintType «1» /TilingType 1 \
                 /BBox [0 0 «5» 5] /XStep «5» /YStep «5» /Matrix «[1 0 0 1 1 0]» \
                 /Resources << >>",
                "1 0 0 rg 0 0 3 3 re f",
            )],
            content: "/Pattern cs /P scn 0 0 10 10 re f",
        },
    ]
}

/// Each resource renders the same with its marked entries indirect as
/// with them direct, and the direct rendering paints.
#[test]
fn indirect_entries_render_as_direct_ones() {
    let mut failures = Vec::new();
    for case in xobject_cases().into_iter().chain(paint_cases()) {
        let direct = render_case(&case, false);
        assert!(
            direct.iter().any(|&v| v != u8::MAX),
            "{}: the direct rendering paints nothing",
            case.name
        );
        let indirect = render_case(&case, true);
        if indirect != direct {
            let differing = direct.iter().zip(&indirect).filter(|(a, b)| a != b).count();
            failures.push(format!("{}: {differing} bytes differ", case.name));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
