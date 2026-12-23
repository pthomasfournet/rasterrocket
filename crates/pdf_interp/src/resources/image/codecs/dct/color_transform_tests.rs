//! `/DecodeParms /ColorTransform` of a `DCTDecode` image (PDF 32000-1
//! §7.4.8, Table 13): an Adobe APP14 segment decides the colour transform;
//! without one, `/ColorTransform` decides, by default 1 for three
//! components and 0 for four.  The streams are coded by an independent
//! JPEG encoder and carry neither a JFIF nor an Adobe segment unless a test
//! inserts one.

use jpeg_encoder::{ColorType, Encoder};
use pdf::{Dictionary, Document, Object};

use crate::resources::image::{ImageDecodeCtx, ImageRequest, ImageResolution, resolve_image};
use crate::test_helpers::make_doc_with_objects;

const W: u16 = 16;
const H: u16 = 8;

/// A `W × H` JPEG of `components` (3 or 4) whose stored component samples
/// are a gradient, coded without colour conversion, stripped of its JFIF
/// (APP0) and Adobe (APP14) segments.
fn bare_jpeg(components: usize) -> Vec<u8> {
    let byte = |v: usize| u8::try_from(v % 256).expect("reduced mod 256");
    let pixels: Vec<u8> = (0..usize::from(H))
        .flat_map(|y| {
            (0..usize::from(W)).flat_map(move |x| {
                [
                    byte(40 + 9 * x),
                    byte(200 - 11 * y),
                    byte(90 + 3 * x + 5 * y),
                    30,
                ]
                .into_iter()
                .take(components)
            })
        })
        .collect();
    let colour = if components == 3 {
        ColorType::Ycbcr
    } else {
        ColorType::Cmyk
    };
    let mut out = Vec::new();
    Encoder::new(&mut out, 95)
        .encode(&pixels, W, H, colour)
        .expect("encode");
    strip_app0_and_app14(&out)
}

/// `data` without its APP0 and APP14 segments.
fn strip_app0_and_app14(data: &[u8]) -> Vec<u8> {
    let mut result = data[..2].to_vec();
    let mut offset = 2;
    while data[offset] == 0xFF && data[offset + 1] != 0xDA {
        let end =
            offset + 2 + usize::from(u16::from_be_bytes([data[offset + 2], data[offset + 3]]));
        if !matches!(data[offset + 1], 0xE0 | 0xEE) {
            result.extend_from_slice(&data[offset..end]);
        }
        offset = end;
    }
    result.extend_from_slice(&data[offset..]);
    result
}

/// `data` with an Adobe APP14 segment of colour transform `transform`
/// after its SOI marker.
fn with_adobe(data: &[u8], transform: u8) -> Vec<u8> {
    let mut app14 = vec![0xFF, 0xEE, 0x00, 0x0E];
    app14.extend_from_slice(b"Adobe");
    app14.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, transform]);
    let mut result = data.to_vec();
    drop(result.splice(2..2, app14));
    result
}

/// The 8-bit samples of the image `XObject` of the dictionary entries `dict`
/// (besides its size and filter) and the stream bytes `data`, decoded
/// through its document; `extra` is appended to the document as object 5
/// onward.
fn decode_with(dict: &str, data: &[u8], extra: &[&str]) -> Vec<u8> {
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width {W} /Height {H} /BitsPerComponent 8 \
         /Filter /DCTDecode {dict} /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    image.extend_from_slice(data);
    image.extend_from_slice(b"\nendstream");
    let mut objects = vec![(4, image)];
    objects.extend((5..).zip(extra.iter().map(|body| body.as_bytes().to_vec())));
    let doc: Document = make_doc_with_objects(&objects);

    let mut xobjects = Dictionary::new();
    xobjects.set("Im1", Object::Reference((4, 0)));
    let mut ctx = ImageDecodeCtx::cpu(&doc);
    match resolve_image(&mut ctx, &xobjects, ImageRequest::full(b"Im1")) {
        ImageResolution::Ok(decoded) => decoded.image.data.as_cpu().expect("host samples").to_vec(),
        ImageResolution::DecodeFailed(msg) => panic!("decode failed: {msg}"),
        ImageResolution::Absent => panic!("image absent"),
    }
}

fn decode(dict: &str, data: &[u8]) -> Vec<u8> {
    decode_with(dict, data, &[])
}

const RGB: &str = "/ColorSpace /DeviceRGB";
const CMYK: &str = "/ColorSpace /DeviceCMYK";

/// Three components, no APP14, `/ColorTransform 0`: the samples are RGB and
/// are not converted, as an APP14 transform of 0 would have them.
#[test]
fn three_components_with_color_transform_0_are_rgb() {
    let jpeg = bare_jpeg(3);
    let rgb = decode(RGB, &with_adobe(&jpeg, 0));
    let ycbcr = decode(RGB, &with_adobe(&jpeg, 1));
    assert_ne!(rgb, ycbcr);

    assert_eq!(decode(RGB, &jpeg), ycbcr, "the default transform is 1");
    for parms in [
        "/DecodeParms << /ColorTransform 0 >>",
        "/DecodeParms [<< /ColorTransform 0 >>]",
    ] {
        assert_eq!(decode(&format!("{RGB} {parms}"), &jpeg), rgb, "{parms}");
    }
    assert_eq!(
        decode(
            &format!("{RGB} /DecodeParms << /ColorTransform 1 >>"),
            &jpeg
        ),
        ycbcr
    );
}

/// `/DecodeParms` and `/ColorTransform` may be indirect.
#[test]
fn an_indirect_color_transform_is_read() {
    let jpeg = bare_jpeg(3);
    let rgb = decode(RGB, &with_adobe(&jpeg, 0));
    assert_eq!(
        decode_with(
            &format!("{RGB} /DecodeParms 5 0 R"),
            &jpeg,
            &["<< /ColorTransform 6 0 R >>", "0"],
        ),
        rgb
    );
}

/// Four components, no APP14, `/ColorTransform 1`: the samples are YCCK
/// and are converted to CMYK, as an APP14 transform of 2 would have them.
#[test]
fn four_components_with_color_transform_1_are_ycck() {
    let jpeg = bare_jpeg(4);
    let cmyk = decode(CMYK, &with_adobe(&jpeg, 0));
    let ycck = decode(CMYK, &with_adobe(&jpeg, 2));
    assert_ne!(cmyk, ycck);

    assert_eq!(decode(CMYK, &jpeg), cmyk, "the default transform is 0");
    assert_eq!(
        decode(
            &format!("{CMYK} /DecodeParms << /ColorTransform 0 >>"),
            &jpeg
        ),
        cmyk
    );
    assert_eq!(
        decode(
            &format!("{CMYK} /DecodeParms << /ColorTransform 1 >>"),
            &jpeg
        ),
        ycck
    );
}

/// An Adobe APP14 segment decides; `/ColorTransform` is then ignored.
#[test]
fn an_adobe_segment_overrides_color_transform() {
    let three = bare_jpeg(3);
    for transform in [0, 1] {
        let jpeg = with_adobe(&three, transform);
        let own = decode(RGB, &jpeg);
        for value in [0, 1] {
            let dict = format!("{RGB} /DecodeParms << /ColorTransform {value} >>");
            assert_eq!(
                decode(&dict, &jpeg),
                own,
                "APP14 {transform}, /ColorTransform {value}"
            );
        }
    }
    let four = bare_jpeg(4);
    for transform in [0, 2] {
        let jpeg = with_adobe(&four, transform);
        let own = decode(CMYK, &jpeg);
        for value in [0, 1] {
            let dict = format!("{CMYK} /DecodeParms << /ColorTransform {value} >>");
            assert_eq!(
                decode(&dict, &jpeg),
                own,
                "APP14 {transform}, /ColorTransform {value}"
            );
        }
    }
}
