//! Image draws whose fully admitted rows are stored into the canvas as
//! sampled, and each condition under which a row must be composited
//! instead.  Each condition of the stored-row selection (no stencil, the
//! coverage blend, no transfer function at either depth, the columns on
//! the image, the whole row inside the clip) has a test here that fails
//! when the condition is dropped; a sample depth other than the page's
//! leaves no row-blended samples of the page's depth to store.  A row under
//! a soft mask is stored where each alpha on it is 0 or the maximum (a
//! bilevel `/Mask`), and composited otherwise.

use pdf::Document;

use super::*;
use crate::renderer::FinishedCanvas;
use crate::separation::CanvasRequest;

/// `stream` object bytes of `dict` entries and `data`.
fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut s = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    s.extend_from_slice(data);
    s.extend_from_slice(b"\nendstream");
    s
}

/// The 8 × 8 `DeviceGray` image `XObject` of `bpc`-bit samples `data`,
/// with the extra dictionary entries `extra`.
fn gray_image(bpc: u32, data: &[u8], extra: &str) -> Vec<u8> {
    stream(
        &format!(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray \
             /BitsPerComponent {bpc}{extra}"
        ),
        data,
    )
}

/// Sample `(x, y)` of the image `/Im`: `4 · (x + 8y)`, distinct at every
/// pixel and below 255.
fn ramp(x: usize, y: usize) -> u8 {
    u8::try_from(4 * (x + 8 * y)).expect("below 256")
}

/// Page `(4, 0)` whose resources hold the images `/Im` (5, [`ramp`]),
/// `/Black` (6, every sample 0), `/Mid` (7, every sample 128), `/Masked`
/// (8, [`ramp`] under the all-transparent soft mask 9), `/Wide` (10, the
/// [`ramp`] as 16-bit samples), `/Bits` (13, [`ramp`] under the 1-bit
/// image mask 14 of rows [`MASK_ROWS`]) and `/Dim` (15, every sample 0
/// under the soft mask 16 of alpha 128); the isolated transparency group
/// `/Grp` (11) drawing `/Im` over its box; and the graphics states `/Half`
/// (a constant alpha of one half), `/Mul` (`Multiply`) and `/Inv` (a
/// transfer function inverting its input, 12).
fn doc() -> Document {
    const INVERT: &str = "{ 1 exch sub }";
    let ramp_samples: Vec<u8> = (0..8)
        .flat_map(|y| (0..8).map(move |x| ramp(x, y)))
        .collect();
    let wide_samples: Vec<u8> = ramp_samples
        .iter()
        .flat_map(|&v| (u16::from(v) * 257).to_be_bytes())
        .collect();
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            b"<< /Type /Page /Resources << /XObject << /Im 5 0 R /Black 6 0 R /Mid 7 0 R \
              /Masked 8 0 R /Wide 10 0 R /Grp 11 0 R /Bits 13 0 R /Dim 15 0 R >> /ExtGState << /Half << /ca 0.5 >> \
              /Mul << /BM /Multiply >> /Inv << /TR 12 0 R >> >> >> >>"
                .to_vec(),
        ),
        (5, gray_image(8, &ramp_samples, "")),
        (6, gray_image(8, &[0; 64], "")),
        (7, gray_image(8, &[128; 64], "")),
        (8, gray_image(8, &ramp_samples, " /SMask 9 0 R")),
        (9, gray_image(8, &[0; 64], "")),
        (10, gray_image(16, &wide_samples, "")),
        (
            11,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 8 8] \
                 /Group << /S /Transparency /I true >> /Resources << /XObject << /Im 5 0 R >> >>",
                b"q 8 0 0 8 0 0 cm /Im Do Q",
            ),
        ),
        (
            12,
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {} >>\n\
                 stream\n{INVERT}\nendstream",
                INVERT.len()
            )
            .into_bytes(),
        ),
        (13, gray_image(8, &ramp_samples, " /Mask 14 0 R")),
        (
            14,
            stream(
                "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ImageMask true",
                &MASK_ROWS,
            ),
        ),
        (15, gray_image(8, &[0; 64], " /SMask 16 0 R")),
        (16, gray_image(8, &[128; 64], "")),
    ])
}

/// The rows of the 1-bit image mask of `/Bits`, one byte each: a set bit
/// masks the sample out.
const MASK_ROWS: [u8; 8] = [0x00, 0xFF, 0xAA, 0x55, 0x0F, 0xF0, 0x81, 0x7E];

/// Whether pixel `(x, y)` of `/Bits` drawn one sample per pixel is painted.
fn mask_paints(x: usize, y: usize) -> bool {
    MASK_ROWS[y] & (0x80 >> x) == 0
}

/// The red channel of `content` on page `(4, 0)` of [`doc`], 8 pixels
/// square at 8 bits, row-major.
fn render(content: &str) -> Vec<u8> {
    render_gray_on(&doc(), (4, 0), 8, content.as_bytes())
}

/// The red channel of `content` on page `(4, 0)` of [`doc`], 8 pixels
/// square at 16 bits, row-major.
fn render16(content: &str) -> Vec<u16> {
    let doc = doc();
    let view = PageRenderer::unit_view(8, 8);
    let mut renderer = PageRenderer::try_with_page_group_in(
        &view,
        &doc,
        (4, 0),
        None,
        &CanvasRequest::Rgb,
        color::SampleDepth::Sixteen,
        super::super::CanvasBuffers::default(),
    )
    .expect("the canvas is allocated");
    renderer.execute(&crate::content::parse(content.as_bytes()));
    match renderer.try_finish_keeping(false).expect("finishes").0 {
        FinishedCanvas::Rgb16(b) => b.data().iter().step_by(3).copied().collect(),
        other => panic!("a 16-bit RGB page, not {other:?}"),
    }
}

/// Assert that every pixel of `page` satisfies `want(x, y, value)`.
fn assert_each<T: Copy + std::fmt::Debug>(page: &[T], want: impl Fn(usize, usize, T) -> bool) {
    for (i, &v) in page.iter().enumerate() {
        let (x, y) = (i % 8, i / 8);
        assert!(want(x, y, v), "pixel ({x}, {y}) = {v:?}; page {page:?}");
    }
}

/// An opaque image drawn one sample per pixel, unclipped: each row is its
/// samples.
#[test]
fn an_opaque_image_row_is_its_samples() {
    let page = render("q 8 0 0 8 0 0 cm /Im Do Q");
    assert_each(&page, |x, y, v| v == ramp(x, y));
}

/// A stencil paints the fill colour where its samples are 0, not its
/// samples: the painted pixels take the fill's mid gray.
#[test]
fn a_stencil_row_paints_the_fill_colour() {
    let fill = render("0.5 g 0 0 8 8 re f")[0];
    let page = render_gray_on(
        &doc(),
        (4, 0),
        8,
        b"0.5 g q 8 0 0 8 0 0 cm BI /W 8 /H 1 /IM true ID \xaa EI Q",
    );
    assert_each(&page, |x, _, v| v == if x % 2 == 1 { fill } else { 255 });
}

/// An image under a constant alpha of one half composites over the white
/// page: black samples paint a mid gray.
#[test]
fn a_translucent_image_row_composites() {
    let page = render("/Half gs q 8 0 0 8 0 0 cm /Black Do Q");
    assert_each(&page, |_, _, v| (120..=136).contains(&v));
}

/// An image under `Multiply` blends with the page: mid gray over mid gray
/// paints a quarter.
#[test]
fn a_blended_image_row_composites() {
    let page = render("0.5 g 0 0 8 8 re f /Mul gs q 8 0 0 8 0 0 cm /Mid Do Q");
    assert_each(&page, |_, _, v| (60..=68).contains(&v));
}

/// An image inside a transparency group paints the group's alpha with its
/// colour, so the group reaches the page.
#[test]
fn an_image_row_in_a_transparency_group_reaches_the_page() {
    let page = render("/Grp Do");
    assert_each(&page, |x, y, v| v == ramp(x, y));
}

/// An image's samples map through the transfer function.
#[test]
fn an_image_row_maps_through_the_transfer_function() {
    let page = render("/Inv gs q 8 0 0 8 0 0 cm /Im Do Q");
    assert_each(&page, |x, y, v| v.abs_diff(255 - ramp(x, y)) <= 1);
}

/// 16-bit samples on a 16-bit page map through the 16-bit transfer tables.
#[test]
fn a_16_bit_image_row_maps_through_the_transfer_function() {
    let page = render16("/Inv gs q 8 0 0 8 0 0 cm /Wide Do Q");
    assert_each(&page, |x, y, v| {
        v.abs_diff(u16::MAX - u16::from(ramp(x, y)) * 257) <= 257
    });
}

/// 16-bit samples on a 16-bit page without a transfer function are stored
/// as they are, and 8-bit samples there are widened exactly.
#[test]
fn image_rows_on_a_16_bit_page_keep_their_levels() {
    let wide = render16("q 8 0 0 8 0 0 cm /Wide Do Q");
    assert_each(&wide, |x, y, v| v == u16::from(ramp(x, y)) * 257);
    let narrow = render16("q 8 0 0 8 0 0 cm /Im Do Q");
    assert_each(&narrow, |x, y, v| v == u16::from(ramp(x, y)) * 257);
}

/// The bounding box of an image placed between pixel boundaries holds
/// columns whose centres lie off the image; they keep the page.
#[test]
fn columns_off_the_image_keep_the_page() {
    let page = render("q 6.4 0 0 8 0.8 0 cm /Black Do Q");
    assert_each(&page, |x, _, v| v == if x == 0 || x == 7 { 255 } else { 0 });
}

/// A row the clip crosses composites by the clip's coverage: the columns
/// outside keep the page.  A rectangle clip snaps to whole pixels, so the
/// column its edge halves is inside.
#[test]
fn a_row_the_clip_crosses_composites() {
    let page = render("0 0 4.5 8 re W n q 8 0 0 8 0 0 cm /Black Do Q");
    assert_each(&page, |x, _, v| v == if x <= 4 { 0 } else { 255 });
}

/// A draw magnified by 1.04 and placed 0.31 pixels left reads source
/// columns `0, 1, …, 7` at device columns `0, 1, …, 7`, each blended with
/// its right neighbour by a weight that is not zero; the blend is not a
/// sample, so not a multiple of the ramp's step of 4.  The same holds
/// along y for rows.
#[test]
fn consecutive_weighted_taps_blend() {
    let blended = |page: &[u8]| page.iter().any(|v| v % 4 != 0);
    let page = render("q 8.32 0 0 8 -0.31 0 cm /Im Do Q");
    assert!(blended(&page), "columns: {page:?}");
    let page = render("q 8 0 0 8.32 0 -0.312 cm /Im Do Q");
    assert!(blended(&page), "rows: {page:?}");
}

/// A soft-masked image takes its alpha from the mask: an all-transparent
/// mask paints nothing.
#[test]
fn a_soft_masked_image_row_takes_the_mask() {
    let page = render("q 8 0 0 8 0 0 cm /Masked Do Q");
    assert_each(&page, |_, _, v| v == 255);
}

/// An image under a bilevel `/Mask`, drawn one sample per pixel: each row
/// stores the samples the mask admits and keeps the page elsewhere, at
/// either depth.
#[test]
fn a_bilevel_masked_image_row_stores_the_admitted_samples() {
    let page = render("q 8 0 0 8 0 0 cm /Bits Do Q");
    assert_each(&page, |x, y, v| {
        v == if mask_paints(x, y) { ramp(x, y) } else { 255 }
    });
    let page = render16("q 8 0 0 8 0 0 cm /Bits Do Q");
    assert_each(&page, |x, y, v| {
        v == if mask_paints(x, y) {
            u16::from(ramp(x, y)) * 257
        } else {
            u16::MAX
        }
    });
}

/// A bilevel-masked row the clip crosses composites, as the stored rows
/// do inside the clip; the columns outside keep the page.
#[test]
fn a_bilevel_masked_row_the_clip_crosses_composites() {
    let page = render("0 0 4.5 8 re W n q 8 0 0 8 0 0 cm /Bits Do Q");
    assert_each(&page, |x, y, v| {
        v == if x <= 4 && mask_paints(x, y) {
            ramp(x, y)
        } else {
            255
        }
    });
}

/// A row whose mask alpha lies between 0 and the maximum composites: black
/// under an alpha of 128 paints a mid gray, not black.
#[test]
fn a_partly_transparent_masked_row_composites() {
    let page = render("q 8 0 0 8 0 0 cm /Dim Do Q");
    assert_each(&page, |_, _, v| (120..=136).contains(&v));
}
