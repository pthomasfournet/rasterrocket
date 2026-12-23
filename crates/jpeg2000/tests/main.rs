//! Each test decodes a JPEG 2000 file from `streams` and compares the decoded
//! samples against an image in `references`.

mod code_blocks;
mod codestream;
mod errors;
mod ht;
mod integration;
mod jp2;
mod limits;
mod malformed;
mod mct;
mod packets;
mod palette;
mod quantization;
mod roi;
mod tile_parts;
mod wavelet;

use hayro_jpeg2000::{ComponentData, DecodeSettings, DecoderContext, Image};
use image::{ImageDecoder, ImageReader};
use moxcms::{ColorProfile, Layout, TransformOptions};
use std::fs::File;
use std::io::{BufReader, Cursor};
use std::path::PathBuf;

fn tests_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests")
}

struct Reference {
    width: u32,
    height: u32,
    channels: usize,
    samples: Vec<u8>,
    tolerance: u8,
}

fn reference(name: &str) -> Reference {
    let path = tests_dir().join("references").join(format!("{name}.png"));
    let file =
        File::open(&path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let mut reader = png::Decoder::new(BufReader::new(file))
        .read_info()
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader
        .next_frame(&mut buf)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    assert_eq!(
        frame.bit_depth,
        png::BitDepth::Eight,
        "{}: references are 8-bit",
        path.display()
    );

    Reference {
        width: frame.width,
        height: frame.height,
        channels: frame.color_type.samples(),
        samples: buf,
        tolerance: 0,
    }
}

impl Reference {
    fn tolerance(mut self, tolerance: u8) -> Self {
        self.tolerance = tolerance;
        self
    }

    fn compare(&self, stream: &str, actual: &Decoded) {
        let Decoded {
            width,
            height,
            channels,
            ref samples,
        } = *actual;
        assert_eq!(
            (width, height),
            (self.width, self.height),
            "{stream}: wrong dimensions"
        );
        assert_eq!(
            channels, self.channels,
            "{stream}: wrong number of components"
        );

        let differences = samples
            .iter()
            .zip(&self.samples)
            .map(|(a, e)| a.abs_diff(*e));
        if let Some(i) = differences.clone().position(|d| d > self.tolerance) {
            let pixel = i / channels;
            panic!(
                "{stream}: first mismatch in component {} at row {}, column {}: expected {}, got {} (largest difference {})",
                i % channels,
                pixel / width as usize,
                pixel % width as usize,
                self.samples[i],
                samples[i],
                differences.max().unwrap()
            );
        }
    }
}

fn stream_path(stream: &str) -> PathBuf {
    ["j2k", "jp2"]
        .iter()
        .map(|ext| tests_dir().join("streams").join(format!("{stream}.{ext}")))
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("no stream named {stream}"))
}

struct Decoded {
    width: u32,
    height: u32,
    channels: usize,
    samples: Vec<u8>,
}

fn read_stream(stream: &str) -> Vec<u8> {
    let path = stream_path(stream);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn decode(stream: &str, settings: &DecodeSettings) -> Result<Decoded, String> {
    let data = read_stream(stream);
    let image = Image::new(&data, settings).map_err(|e| e.to_string())?;
    decode_image(&image)
}

fn decode_image<'a>(image: &'a Image<'a>) -> Result<Decoded, String> {
    let (width, height) = (image.width(), image.height());
    let mut ctx = DecoderContext::default();
    let decoded = image.decode(&mut ctx).map_err(|e| e.to_string())?;

    Ok(Decoded {
        width,
        height,
        channels: decoded.components().len(),
        samples: decoded.data_u8(),
    })
}

fn decode_output(stream: &str) -> Result<Decoded, String> {
    hayro_jpeg2000::integration::register_decoding_hook();
    let mut decoder = ImageReader::new(Cursor::new(read_stream(stream)))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    let (width, height) = decoder.dimensions();
    let channels = usize::from(decoder.color_type().channel_count());
    let icc_profile = decoder.icc_profile().map_err(|e| e.to_string())?;
    let mut samples = vec![0; decoder.total_bytes() as usize];
    decoder
        .read_image(&mut samples)
        .map_err(|e| e.to_string())?;
    if let Some(profile) = icc_profile {
        samples = to_srgb(&profile, channels, &samples);
    }

    Ok(Decoded {
        width,
        height,
        channels,
        samples,
    })
}

fn to_srgb(profile: &[u8], channels: usize, samples: &[u8]) -> Vec<u8> {
    let layout = match channels {
        1 => Layout::Gray,
        2 => Layout::GrayAlpha,
        3 => Layout::Rgb,
        _ => Layout::Rgba,
    };
    let transform = ColorProfile::new_from_slice(profile)
        .unwrap()
        .create_transform_8bit(
            layout,
            &ColorProfile::new_srgb(),
            layout,
            TransformOptions::default(),
        )
        .unwrap();
    let mut out = vec![0; samples.len()];
    transform.transform(samples, &mut out).unwrap();
    out
}

fn check(stream: &str, expected: Reference) {
    check_with(stream, DecodeSettings::default(), expected);
}

fn check_with(stream: &str, settings: DecodeSettings, expected: Reference) {
    let actual =
        decode(stream, &settings).unwrap_or_else(|e| panic!("{stream}: decoding failed: {e}"));
    expected.compare(stream, &actual);
}

fn check_components(stream: &str, expected: Reference) {
    let actual = decode(stream, &DecodeSettings::default())
        .unwrap_or_else(|e| panic!("{stream}: decoding failed: {e}"));
    compare_components(stream, &actual, expected);
}

/// The components of the raw codestream `stream`, of any number, as the JP2
/// file whose component mapping passes each through: [`Image::new`] refuses a
/// raw codestream of more than 255 colour channels.
fn check_mapped_components(stream: &str, count: u16, expected: Reference) {
    let cmap: Vec<u8> = (0..count)
        .flat_map(|c| [c.to_be_bytes(), [0, 0]].concat())
        .collect();
    let mut data = palette::palette_basic_with_box(b"cmap", &cmap);
    let codestream = read_stream(stream);
    let at = data.windows(4).position(|w| w == b"jp2c").unwrap() - 4;
    data.truncate(at);
    data.extend((codestream.len() as u32 + 8).to_be_bytes());
    data.extend(b"jp2c");
    data.extend(codestream);

    let actual = Image::new(&data, &DecodeSettings::default())
        .map_err(|e| e.to_string())
        .and_then(|image| decode_image(&image))
        .unwrap_or_else(|e| panic!("{stream}: decoding failed: {e}"));
    compare_components(stream, &actual, expected);
}

fn compare_components(stream: &str, actual: &Decoded, expected: Reference) {
    let (width, channels) = (actual.width as usize, actual.channels);
    let samples = actual
        .samples
        .chunks_exact(width * channels)
        .flat_map(|row| (0..channels).flat_map(move |c| row.iter().skip(c).step_by(channels)))
        .copied()
        .collect();

    let side_by_side = Decoded {
        width: actual.width * channels as u32,
        height: actual.height,
        channels: 1,
        samples,
    };
    expected.compare(stream, &side_by_side);
}

fn check_output(stream: &str, expected: Reference) {
    let actual = decode_output(stream).unwrap_or_else(|e| panic!("{stream}: decoding failed: {e}"));
    expected.compare(stream, &actual);
}

fn check_in_range(stream: &str, expected: Reference) {
    for (i, component) in decode_components(stream).iter().enumerate() {
        let range = 0.0..=((1_u32 << component.bit_depth()) - 1) as f32;
        assert!(
            component.samples().iter().all(|s| range.contains(s)),
            "{stream}: component {i} has samples outside {range:?}"
        );
    }

    check(stream, expected);
}

fn decode_components(stream: &str) -> Vec<ComponentData> {
    let data = read_stream(stream);
    let image = Image::new(&data, &DecodeSettings::default())
        .unwrap_or_else(|e| panic!("{stream}: decoding failed: {e}"));
    let mut ctx = DecoderContext::default();
    let decoded = image
        .decode(&mut ctx)
        .unwrap_or_else(|e| panic!("{stream}: decoding failed: {e}"));
    decoded.components().to_vec()
}

fn check_error(stream: &str, settings: DecodeSettings, message: &str) {
    match decode(stream, &settings) {
        Ok(_) => panic!("{stream}: decoding succeeded, but should have failed"),
        Err(e) => assert!(
            e.contains(message),
            "{stream}: expected an error containing \"{message}\", got \"{e}\""
        ),
    }
}

/// `Image::decode_u8` must produce exactly the bytes of `Image::decode`
/// followed by `DecodedImage::data_u8`, on every stream in the suite: the
/// fused MCT and single-component paths where they apply, and the plain path
/// everywhere else.
#[test]
fn decode_u8_matches_decode_then_data_u8() {
    let mut checked = 0;
    for entry in std::fs::read_dir(tests_dir().join("streams")).unwrap() {
        let path = entry.unwrap().path();
        let data = std::fs::read(&path).unwrap();
        let settings = DecodeSettings::default();
        let Ok(image) = Image::new(&data, &settings) else {
            continue;
        };
        let mut ctx = DecoderContext::default();
        let Ok(expected) = image.decode(&mut ctx).map(|d| d.data_u8()) else {
            assert!(
                image.decode_u8(&mut DecoderContext::default()).is_err(),
                "{}: decode failed but decode_u8 succeeded",
                path.display()
            );
            continue;
        };
        let fused = image
            .decode_u8(&mut DecoderContext::default())
            .unwrap_or_else(|e| panic!("{}: decode_u8 failed: {e}", path.display()));
        assert!(
            fused == expected,
            "{}: decode_u8 output differs",
            path.display()
        );
        checked += 1;
    }
    assert!(checked > 100, "only {checked} streams decoded");
}
