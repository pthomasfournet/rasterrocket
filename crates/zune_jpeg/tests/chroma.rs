//! Chroma reconstruction of components at most two samples wide.
//!
//! libjpeg reconstructs a component sampled 2:1 horizontally (alone or with
//! 2:1 vertically) by box duplication when it is at most two samples wide,
//! and by the triangle filter otherwise; the vertical-only filter has no
//! such bound.  The width counted is the visible one, not the padded
//! storage width.  The references are the payloads of `djpeg -dct int -pnm`
//! (libjpeg-turbo 2.1.5).

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// A case's name, stream, width, height and RGB reference.
type Case = (&'static str, &'static [u8], usize, usize, &'static [u8]);

const CASES: [Case; 3] = [
    (
        "4:2:2, 4 × 3",
        include_bytes!("images/fancy_narrow_422_4x3.jpg"),
        4,
        3,
        &[
            32, 32, 32, 255, 255, 255, 33, 32, 37, 255, 254, 255, 32, 32, 32, 255, 255, 255, 33,
            32, 37, 255, 254, 255, 32, 32, 32, 255, 255, 255, 33, 32, 37, 255, 254, 255,
        ],
    ),
    (
        "4:2:0, 2 × 3",
        include_bytes!("images/fancy_narrow_420_2x3.jpg"),
        2,
        3,
        &[
            0, 120, 34, 0, 167, 81, 49, 221, 135, 51, 223, 137, 202, 146, 87, 149, 93, 34,
        ],
    ),
    (
        "4:2:0, 4 × 67",
        include_bytes!("images/fancy_narrow_420_4x67.jpg"),
        4,
        67,
        include_bytes!("images/fancy_narrow_420_4x67.rgb"),
    ),
];

/// `rgb` in the sample order of `colorspace`, opaque where it has alpha.
fn packed(rgb: &[u8], colorspace: ColorSpace) -> Vec<u8> {
    let mut output = Vec::new();
    for pixel in rgb.as_chunks::<3>().0 {
        if matches!(colorspace, ColorSpace::BGR | ColorSpace::BGRA) {
            output.extend([pixel[2], pixel[1], pixel[0]]);
        } else {
            output.extend_from_slice(pixel);
        }
        if colorspace.num_components() == 4 {
            output.push(255);
        }
    }
    output
}

#[test]
fn narrow_chroma_matches_libjpeg_box_reconstruction() {
    for (name, jpeg, width, height, rgb) in CASES {
        for use_simd in [false, true] {
            for colorspace in [
                ColorSpace::RGB,
                ColorSpace::RGBA,
                ColorSpace::BGR,
                ColorSpace::BGRA,
            ] {
                let options = DecoderOptions::default()
                    .set_use_unsafe(use_simd)
                    .jpeg_set_out_colorspace(colorspace);
                let expected = packed(rgb, colorspace);
                let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
                assert_eq!(
                    decoder.decode().unwrap(),
                    expected,
                    "{name}, {colorspace:?}, SIMD {use_simd}"
                );
                assert_eq!(decoder.dimensions(), Some((width, height)));

                let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
                let mut output = vec![0xa5; expected.len() + 11];
                decoder.decode_into(&mut output[..expected.len()]).unwrap();
                assert_eq!(
                    &output[..expected.len()],
                    expected,
                    "{name}, {colorspace:?}, SIMD {use_simd}, into"
                );
                assert_eq!(&output[expected.len()..], &[0xa5; 11]);
            }
        }
    }
}
