//! The decoded samples do not depend on the SIMD level the kernels run at.

use std::path::PathBuf;
use std::vec::Vec;

use crate::math::{FORCED_LEVEL, Level, SIMD_WIDTH, dispatch, f32x8};
use crate::{DecodeSettings, DecoderContext, Image};

/// Streams whose decoding runs floating-point kernels: the irreversible
/// 9-7 wavelet and component transform, and the sYCC and CIELAB
/// conversions.
const STREAMS: [&str; 9] = [
    "quantization_irreversible.j2k",
    "quantization_irreversible_12bit.j2k",
    "quantization_irreversible_16bit.j2k",
    "quantization_irreversible_tiny_tiles.j2k",
    "roi_irreversible.j2k",
    "jp2_colr_sycc_420.jp2",
    "jp2_colr_sycc_444.jp2",
    "integration_colr_cielab.jp2",
    "integration_colr_cielab_16bit.jp2",
];

/// Every level this CPU supports, lowest first.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    expect(
        clippy::vec_init_then_push,
        reason = "the lower levels are x86's; elsewhere only the detected one is pushed"
    )
)]
fn levels() -> Vec<Level> {
    let detected = Level::new();
    let mut levels = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        levels.extend(detected.as_sse2().map(Level::Sse2));
        levels.extend(detected.as_sse4_2().map(Level::Sse4_2));
        levels.extend(detected.as_avx2().map(Level::Avx2));
    }
    levels.push(detected);
    levels
}

fn decode_at(level: Level, data: &[u8]) -> Vec<u8> {
    FORCED_LEVEL.set(Some(level));
    let image = Image::new(data, &DecodeSettings::default()).expect("the stream opens");
    let samples = image
        .decode_u8(&mut DecoderContext::default())
        .expect("the stream decodes");
    FORCED_LEVEL.set(None);
    samples
}

#[test]
fn samples_are_the_same_at_every_simd_level() {
    let levels = levels();
    for name in STREAMS {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/streams")
            .join(name);
        let data = std::fs::read(&path).expect("the stream is read");
        let first = decode_at(levels[0], &data);
        assert!(!first.is_empty(), "{name}");
        for &level in &levels[1..] {
            let samples = decode_at(level, &data);
            let differing = first.iter().zip(&samples).filter(|(a, b)| a != b).count();
            assert!(
                first.len() == samples.len() && differing == 0,
                "{name}: {differing} of {} samples differ between {:?} and {level:?}",
                first.len(),
                levels[0],
            );
        }
    }
}

/// `mul_add` rounds the product before the sum at every level, in the
/// vector kernels and in the scalar remainder: `(1 + 2⁻¹²)² − 1` is
/// `2⁻¹¹ + 2⁻²⁴` exactly, which a fused operation returns, and `2⁻¹¹` once
/// the product is rounded to the 24 bits of an `f32`.
#[test]
fn mul_add_rounds_its_product_at_every_simd_level() {
    let a = 1.0 + 1.0 / 4096.0;
    let rounded = 1.0 / 2048.0;
    assert_eq!(crate::math::mul_add(a, a, -1.0), rounded, "scalar");
    for level in levels() {
        let mut out = [0.0f32; SIMD_WIDTH];
        dispatch!(level, simd => {
            let a = f32x8::splat(simd, a);
            a.mul_add(a, f32x8::splat(simd, -1.0)).store(&mut out);
        });
        assert_eq!(out, [rounded; SIMD_WIDTH], "{level:?}");
    }
}
