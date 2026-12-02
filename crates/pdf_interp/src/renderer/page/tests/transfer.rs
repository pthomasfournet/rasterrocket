//! The transfer function under shadings and patterns on an RGB canvas: it
//! maps the colours the object paints and leaves every pixel the object
//! does not cover as it was.

use pdf::Document;

use super::*;
use crate::renderer::FinishedCanvas;
use crate::separation::CanvasRequest;

/// Side of the square test page, in pixels at 72 dpi.
const SIZE: u32 = 32;

/// Page `(4, 0)` with the inverting transfer `ExtGState` `/Inv`, the axial
/// red-to-blue shading `/Sh`, the shading pattern `/P` over it, the
/// coloured tiling pattern `/T` of 4-unit red and blue stripes, the
/// shading pattern `/B` of a blue shading confined to `x < 16` over a
/// green `Background`, and the font `/F1`.
fn doc() -> Document {
    const PS: &str = "{ 1 exch sub }";
    const CELL: &str = "1 0 0 rg 0 0 4 8 re f 0 0 1 rg 4 0 4 8 re f";
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ExtGState << /Inv << /TR 8 0 R >> >> \
             /Shading << /Sh 5 0 R >> /Pattern << /P 6 0 R /T 7 0 R /B 10 0 R >> \
             /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
             >> >>"
                .to_owned(),
        ),
        (
            5,
            "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 32 0] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> \
             /Extend [true true] >>"
                .to_owned(),
        ),
        (6, "<< /PatternType 2 /Shading 5 0 R >>".to_owned()),
        (
            7,
            format!(
                "<< /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 8 8] \
                 /XStep 8 /YStep 8 /Resources << >> /Length {} >>\nstream\n{CELL}\nendstream",
                CELL.len()
            ),
        ),
        (
            8,
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {} >>\n\
                 stream\n{PS}\nendstream",
                PS.len()
            ),
        ),
        (
            9,
            "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 32 0] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> \
             /Extend [true true] /BBox [0 0 16 32] /Background [0 1 0] >>"
                .to_owned(),
        ),
        (10, "<< /PatternType 2 /Shading 9 0 R >>".to_owned()),
    ])
}

/// `content` rendered on page `(4, 0)` of [`doc`] at `depth` on an sRGB
/// canvas: three samples a pixel, 8-bit samples widened.
fn render(content: &str, depth: color::SampleDepth) -> Vec<u16> {
    let view = PageRenderer::unit_view(SIZE, SIZE);
    let doc = doc();
    let mut renderer = PageRenderer::try_with_page_group_in(
        &view,
        &doc,
        (4, 0),
        None,
        &CanvasRequest::Rgb,
        depth,
        super::super::CanvasBuffers::default(),
    )
    .expect("the canvas is allocated");
    renderer.execute(&crate::content::parse(content.as_bytes()));
    match renderer.try_finish_keeping(false).expect("finishes").0 {
        FinishedCanvas::Rgb8(b) => b.data().iter().map(|&v| u16::from(v) * 257).collect(),
        FinishedCanvas::Rgb16(b) => b.data().to_vec(),
        other => panic!("an sRGB page, not {other:?}"),
    }
}

/// The closed path of a circle of radius 12 about the page centre.
const CIRCLE: &str = "28 16 m 28 22.6 22.6 28 16 28 c 9.4 28 4 22.6 4 16 c \
                      4 9.4 9.4 4 16 4 c 22.6 4 28 9.4 28 16 c h";

/// The paints under test: two shaded rectangles 6 pixels apart in one
/// fill, a shading under a circular clip, shading-filled text, and the
/// tiling pattern in two rectangles 6 pixels apart.
const PAINTS: [&str; 4] = [
    "/Pattern cs /P scn 1.5 1.5 9.7 29 re 17.3 1.5 9.7 29 re f",
    "q {CIRCLE} W n /Sh sh Q",
    "/Pattern cs /P scn BT /F1 24 Tf 1 8 Td (OW) Tj ET",
    "/Pattern cs /T scn 1.5 1.5 9.7 29 re 17.3 1.5 9.7 29 re f",
];

/// Under an inverting transfer function, a shading or pattern leaves the
/// pixels it does not cover paper white, at 8 and at 16 bits, while the
/// pixels it covers change.
#[test]
fn transfer_function_leaves_uncovered_pixels_of_a_shading_or_pattern_alone() {
    let mut altered = Vec::new();
    for depth in [color::SampleDepth::Eight, color::SampleDepth::Sixteen] {
        for paint in PAINTS {
            let paint = paint.replace("{CIRCLE}", CIRCLE);
            let plain = render(&paint, depth);
            let inverted = render(&format!("/Inv gs {paint}"), depth);
            let mut changed = 0;
            let mut uncovered = 0;
            for (p, q) in plain
                .as_chunks::<3>()
                .0
                .iter()
                .zip(inverted.as_chunks::<3>().0)
            {
                if *p == [u16::MAX; 3] {
                    uncovered += usize::from(*q != [u16::MAX; 3]);
                } else if p != q {
                    changed += 1;
                }
            }
            assert!(changed > 0, "{depth:?} {paint}: the transfer applies");
            if uncovered > 0 {
                altered.push(format!("{depth:?} {paint}: {uncovered} uncovered pixels"));
            }
        }
    }
    assert!(altered.is_empty(), "altered: {altered:#?}");
}

/// Under an inverting transfer function, a fully covered pixel of a
/// shading takes the inverse of the shading's colour, and a shading
/// pattern's `Background` takes the inverse of its colour: green paints
/// magenta.
#[test]
fn transfer_function_maps_the_colours_of_a_shading_and_its_background() {
    for depth in [color::SampleDepth::Eight, color::SampleDepth::Sixteen] {
        let plain = render("/Sh sh", depth);
        let inverted = render("/Inv gs /Sh sh", depth);
        for (p, q) in plain.iter().zip(&inverted) {
            assert!(
                (i32::from(*q) - i32::from(u16::MAX - *p)).abs() <= 257,
                "{depth:?}: {q} is not the inverse of {p}"
            );
        }
        let px = render("/Inv gs /Pattern cs /B scn 0 0 32 32 re f", depth);
        let at = |x: usize, y: usize| &px[3 * (y * SIZE as usize + x)..][..3];
        assert_eq!(at(24, 16), [u16::MAX, 0, u16::MAX], "{depth:?}: background");
        assert_eq!(at(8, 16), [u16::MAX, u16::MAX, 0], "{depth:?}: shading");
    }
}

/// The wide working space takes the transfer function on the same terms.
#[test]
fn transfer_function_leaves_uncovered_pixels_alone_in_the_wide_space() {
    let view = PageRenderer::unit_view(SIZE, SIZE);
    let doc = doc();
    let run = |content: &str| {
        let mut renderer = PageRenderer::try_with_page_group_in(
            &view,
            &doc,
            (4, 0),
            None,
            &CanvasRequest::WideRgb,
            color::SampleDepth::Sixteen,
            super::super::CanvasBuffers::default(),
        )
        .expect("the canvas is allocated");
        renderer.execute(&crate::content::parse(content.as_bytes()));
        match renderer.try_finish_keeping(false).expect("finishes").0 {
            FinishedCanvas::Rgb16(b) => b.data().to_vec(),
            other => panic!("a 16-bit RGB page, not {other:?}"),
        }
    };
    let paint = PAINTS[0];
    let plain = run(paint);
    let inverted = run(&format!("/Inv gs {paint}"));
    for (p, q) in plain
        .as_chunks::<3>()
        .0
        .iter()
        .zip(inverted.as_chunks::<3>().0)
    {
        if *p == [u16::MAX; 3] {
            assert_eq!(*q, [u16::MAX; 3], "uncovered pixel altered");
        }
    }
}
