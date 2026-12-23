//! `JpegDecoder::set_scale_denominator`: decoding at 1/2, 1/4 and 1/8 of
//! the frame's size.
//!
//! Each test image is decoded in full and at each reduced size; the
//! reduced decode is compared with the full decode averaged over squares
//! of `denominator` samples a side (the reference downscale), on the
//! squares that lie inside the image.  The two differ by design: the
//! reduced decode averages before it rounds and clamps, and decodes
//! subsampled chroma on its own grid instead of up-sampling it first.  The
//! tolerances below are what that costs on these images: a few levels of
//! mean error, larger only where chroma changes over fewer samples than it
//! is subsampled by.

use std::path::{Path, PathBuf};

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// A decode: its pixels, size, and the denominator it used.
struct Decoded {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    denominator: u8,
}

fn decode(data: &[u8], out: ColorSpace, denominator: u8) -> Option<Decoded> {
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(out)
        .set_strict_mode(true);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.set_scale_denominator(denominator);
    let pixels = decoder.decode().ok()?;
    let (width, height) = decoder.scaled_dimensions()?;
    assert_eq!(pixels.len(), width * height * out.num_components());
    Some(Decoded {
        pixels,
        width,
        height,
        denominator: decoder.scale_denominator(),
    })
}

/// Every JPEG under `tests/images/` but the cut and invalid ones.
fn images() -> Vec<PathBuf> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("the test images") {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n != "cut") {
                    walk(&path, found);
                }
            } else if path.extension().is_some_and(|e| e == "jpg" || e == "jpeg") {
                found.push(path);
            }
        }
    }
    let mut found = Vec::new();
    walk(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/images"),
        &mut found,
    );
    found.sort();
    found
}

/// The output colour spaces an image is decoded to: its own count of
/// components, and gray out of a YCbCr frame.
fn outputs(data: &[u8]) -> Vec<ColorSpace> {
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    if decoder.decode_headers().is_err() {
        return Vec::new();
    }
    match decoder.input_colorspace() {
        Some(ColorSpace::Luma) => vec![ColorSpace::Luma],
        Some(ColorSpace::YCbCr) => vec![ColorSpace::RGB, ColorSpace::Luma],
        Some(ColorSpace::RGB) => vec![ColorSpace::RGB],
        Some(ColorSpace::CMYK | ColorSpace::YCCK) => vec![ColorSpace::CMYK],
        _ => Vec::new(),
    }
}

/// The largest and the mean absolute difference between `reduced` and
/// `full` averaged over squares of `d` samples a side, rounded half up,
/// over the squares inside the image.
fn difference(full: &Decoded, reduced: &Decoded, channels: usize) -> (u32, f64) {
    let d = usize::from(reduced.denominator);
    let (mut largest, mut total, mut count) = (0_u32, 0_u64, 0_u64);
    for y in 0..full.height / d {
        for x in 0..full.width / d {
            for c in 0..channels {
                let mut sum = 0_u32;
                for dy in 0..d {
                    for dx in 0..d {
                        let i = ((y * d + dy) * full.width + x * d + dx) * channels + c;
                        sum += u32::from(full.pixels[i]);
                    }
                }
                let area = u32::try_from(d * d).expect("a small square");
                let mean = (sum + area / 2) / area;
                let got = u32::from(reduced.pixels[(y * reduced.width + x) * channels + c]);
                largest = largest.max(mean.abs_diff(got));
                total += u64::from(mean.abs_diff(got));
                count += 1;
            }
        }
    }
    (largest, total as f64 / count.max(1) as f64)
}

#[test]
fn a_reduced_decode_is_the_full_decode_averaged_within_a_tolerance() {
    let mut reduced_layouts = 0;
    for path in images() {
        let data = std::fs::read(&path).expect("a test image");
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        for out in outputs(&data) {
            let Some(full) = decode(&data, out, 1) else {
                continue;
            };
            assert_eq!(full.denominator, 1);
            for asked in [2_u8, 4, 8] {
                let reduced = decode(&data, out, asked)
                    .unwrap_or_else(|| panic!("{name} {out:?} at 1/{asked} fails"));
                if reduced.denominator == 1 {
                    // A layout decoded in full whatever is asked.
                    assert_eq!(reduced.pixels, full.pixels, "{name} {out:?} at 1/{asked}");
                    continue;
                }
                reduced_layouts += 1;
                let d = usize::from(asked);
                assert_eq!(reduced.denominator, asked, "{name} {out:?}");
                assert_eq!(
                    (reduced.width, reduced.height),
                    (full.width.div_ceil(d), full.height.div_ceil(d)),
                    "{name} {out:?} at 1/{asked}"
                );
                let (largest, mean) = difference(&full, &reduced, out.num_components());
                let (largest_limit, mean_limit) = match out {
                    ColorSpace::Luma => (LUMA_LARGEST, LUMA_MEAN),
                    _ => (COLOUR_LARGEST, COLOUR_MEAN),
                };
                assert!(
                    largest <= largest_limit && mean <= mean_limit,
                    "{name} {out:?} at 1/{asked}: largest {largest}, mean {mean:.3}"
                );
            }
        }
    }
    assert!(
        reduced_layouts > 0,
        "no image was decoded at a reduced size"
    );
}

/// Tolerances of gray, a component that is never up-sampled: the
/// difference is the rounding of the mean, and clamping where the full
/// transform rings past black or white (up to 11 levels on these images,
/// a mean of at most 0.5).
const LUMA_LARGEST: u32 = 12;
const LUMA_MEAN: f64 = 0.5;
/// Tolerances of colour: RGB, whose subsampled chroma the reduced decode
/// does not up-sample (a mean of up to 5.8 levels at half size on the
/// 4:2:0 test pattern, whose chroma changes every few samples), and CMYK,
/// which the 32 × 32 Adobe test image clamps at 81 % of its samples (a
/// mean of up to 4.3).
const COLOUR_LARGEST: u32 = 64;
const COLOUR_MEAN: f64 = 6.0;

#[test]
fn a_sampling_layout_it_cannot_reduce_is_decoded_in_full() {
    // 4:2:2 and 4:4:0 chroma is subsampled along one axis only.
    for name in ["mix_422.jpg", "mix_440.jpg"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/images/scans")
            .join(name);
        let data = std::fs::read(path).expect("a test image");
        let full = decode(&data, ColorSpace::RGB, 1).expect("a full decode");
        let reduced = decode(&data, ColorSpace::RGB, 2).expect("a decode");
        assert_eq!(reduced.denominator, 1, "{name}");
        assert_eq!(reduced.pixels, full.pixels, "{name}");
        // Gray out of it decodes the luma component alone, which is not
        // subsampled.
        let gray = decode(&data, ColorSpace::Luma, 2).expect("a gray decode");
        assert_eq!(gray.denominator, 2, "{name}");
    }
}

#[test]
fn a_denominator_other_than_2_4_or_8_decodes_in_full() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/images/scans/gray.jpg");
    let data = std::fs::read(path).expect("a test image");
    let full = decode(&data, ColorSpace::Luma, 1).expect("a full decode");
    for asked in [0, 3, 16, 255] {
        let decoded = decode(&data, ColorSpace::Luma, asked).expect("a decode");
        assert_eq!(decoded.denominator, 1);
        assert_eq!(decoded.pixels, full.pixels);
    }
}

#[test]
fn a_cut_stream_decoded_reduced_counts_its_intact_rows_in_frame_rows() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/images/cut/noise_420.jpg");
    let data = std::fs::read(path).expect("a test image");
    let cut = &data[..data.len() * 2 / 3];
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let intact = |denominator| {
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(cut), options);
        decoder.set_scale_denominator(denominator);
        decoder.decode().expect("the rows before the cut");
        decoder.intact_rows()
    };
    let height = 44;
    assert!(intact(1) > 0 && intact(1) < height);
    assert_eq!(intact(2), intact(1));
    assert_eq!(intact(8), intact(1));
}
