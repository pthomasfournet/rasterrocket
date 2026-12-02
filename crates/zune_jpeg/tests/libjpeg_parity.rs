//! Sample-exact agreement with libjpeg's accurate integer decode.
//!
//! The inverse DCT uses the 13-bit constants and per-pass rounding of the
//! accurate integer transform, YCbCr → RGB uses 16 fractional bits with
//! halves rounded up, and subsampled chroma is reconstructed by the triangle
//! filter with libjpeg's alternating rounding biases, the last visible
//! sample repeated at the right and bottom edges.  The references are the
//! payloads of `djpeg -dct int -pnm` (libjpeg-turbo 2.1.5) for
//! `images/scans/gray.jpg`, `mix_444.jpg`, `mix_420.jpg`, `mix_422.jpg` and
//! `mix_440.jpg` (43 × 37, so the last MCU of each row and column is
//! partial), `images/progressive_440_65x65.jpg` and
//! `images/non_interleaved_422_65x65.jpg`; every scan layout of the same
//! coefficients must match them, with and without the SIMD kernels.

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

fn assert_matches(name: &str, data: &[u8], out: ColorSpace, reference: &[u8]) {
    for use_simd in [true, false] {
        let options = DecoderOptions::default()
            .jpeg_set_out_colorspace(out)
            .set_strict_mode(true)
            .set_use_unsafe(use_simd);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
        let pixels = decoder
            .decode()
            .unwrap_or_else(|e| panic!("{name}, SIMD {use_simd}: {e:?}"));
        assert_eq!(pixels.len(), reference.len(), "{name}, SIMD {use_simd}");
        if let Some(i) = pixels.iter().zip(reference).position(|(a, b)| a != b) {
            panic!(
                "{name}, SIMD {use_simd}: sample {i} is {}, libjpeg has {}",
                pixels[i], reference[i]
            );
        }
    }
}

macro_rules! scans {
    ($($name:literal),*) => {
        [$(($name, include_bytes!(concat!("images/scans/", $name)).as_slice())),*]
    };
}

#[test]
fn gray_matches_libjpeg_islow() {
    let reference = include_bytes!("images/scans/gray.islow.gray");
    for (name, data) in scans!(
        "gray.jpg",
        "gray_prog.jpg",
        "gray_arith.jpg",
        "gray_arith_prog.jpg"
    ) {
        assert_matches(name, data, ColorSpace::Luma, reference);
    }
}

#[test]
fn ycbcr_444_matches_libjpeg_islow() {
    let reference = include_bytes!("images/scans/mix_444.islow.rgb");
    for (name, data) in scans!(
        "mix_444.jpg",
        "mix_444_ni.jpg",
        "mix_444_ni_rst.jpg",
        "mix_444_prog.jpg",
        "mix_444_arith.jpg",
        "mix_444_arith_prog.jpg"
    ) {
        assert_matches(name, data, ColorSpace::RGB, reference);
    }
}

/// Every scan layout of one subsampling: interleaved, one scan per
/// component, split scans, progressive, arithmetic, with restarts.
macro_rules! subsampled_layouts {
    ($s:literal) => {
        subsampled_layouts!(
            $s;
            ".jpg",
            "_ni.jpg",
            "_ni_rst.jpg",
            "_prog.jpg",
            "_y_cbcr.jpg",
            "_ycb_cr.jpg",
            "_arith.jpg",
            "_arith_ni.jpg",
            "_arith_prog.jpg",
            "_arith_rst.jpg"
        )
    };
    ($s:literal; $($suffix:literal),*) => {
        [$((
            concat!("mix_", $s, $suffix),
            include_bytes!(concat!("images/scans/mix_", $s, $suffix)).as_slice(),
        )),*]
    };
}

#[test]
fn ycbcr_420_matches_libjpeg_islow() {
    let reference = include_bytes!("images/scans/mix_420.islow.rgb");
    for (name, data) in subsampled_layouts!("420") {
        assert_matches(name, data, ColorSpace::RGB, reference);
    }
}

#[test]
fn ycbcr_422_matches_libjpeg_islow() {
    let reference = include_bytes!("images/scans/mix_422.islow.rgb");
    for (name, data) in subsampled_layouts!("422") {
        assert_matches(name, data, ColorSpace::RGB, reference);
    }
}

#[test]
fn ycbcr_440_matches_libjpeg_islow() {
    let reference = include_bytes!("images/scans/mix_440.islow.rgb");
    for (name, data) in subsampled_layouts!("440") {
        assert_matches(name, data, ColorSpace::RGB, reference);
    }
}

/// Frames of 65 × 65, one sample past a whole MCU in each direction.
#[test]
fn odd_sized_subsampled_frames_match_libjpeg_islow() {
    assert_matches(
        "progressive_440_65x65.jpg",
        include_bytes!("images/progressive_440_65x65.jpg"),
        ColorSpace::RGB,
        include_bytes!("images/progressive_440_65x65.islow.rgb"),
    );
    assert_matches(
        "non_interleaved_422_65x65.jpg",
        include_bytes!("images/non_interleaved_422_65x65.jpg"),
        ColorSpace::RGB,
        include_bytes!("images/non_interleaved_422_65x65.islow.rgb"),
    );
}
