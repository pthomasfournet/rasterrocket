//! Tests of JPEG-compressed TIFF decoding, on files assembled here from
//! JPEG streams of the encoder and of the JPEG decoder's test suite.

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::decode::{CodecPixels, DecodeError, EIGHT};

const IMAGES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../zune_jpeg/tests/images/");

/// A test image of the JPEG decoder's suite.
fn image(name: &str) -> Vec<u8> {
    std::fs::read(format!("{IMAGES}{name}")).unwrap()
}

/// A `w` × `h` gray JPEG of a gradient offset by `seed`.
fn gray_jpeg(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let mut bmp = raster::Bitmap::<color::Gray8>::new(w, h, 1, false);
    for y in 0..h {
        for (x, v) in bmp.row_bytes_mut(y).iter_mut().enumerate() {
            *v = u8::try_from((u32::try_from(x).unwrap() * 7 + y * 13 + seed * 50) % 256).unwrap();
        }
    }
    encode::jpeg_gray::<color::Gray8>(&bmp, 90).unwrap()
}

/// `stream` decoded on its own to `out` (its own colour space when
/// `None`): width, height and tight samples.
fn reference(stream: &[u8], out: Option<ColorSpace>) -> (usize, usize, Vec<u8>) {
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(stream), DecoderOptions::default());
    dec.decode_headers().unwrap();
    let space = out.unwrap_or_else(|| dec.input_colorspace().unwrap());
    dec.set_options(dec.options().jpeg_set_out_colorspace(space));
    let samples = dec.decode().unwrap();
    let info = dec.info().unwrap();
    (usize::from(info.width), usize::from(info.height), samples)
}

/// The `w` × `h` image of `n` samples per pixel the chunks of a grid of
/// `chunk_w` × `chunk_h` cover, each decoded on its own and cropped.
fn assemble(
    (w, h, n): (usize, usize, usize),
    (chunk_w, chunk_h): (usize, usize),
    chunks: &[(usize, usize, Vec<u8>)],
) -> Vec<u8> {
    let across = w.div_ceil(chunk_w);
    let mut out = vec![0; w * h * n];
    for (k, (fw, _, samples)) in chunks.iter().enumerate() {
        let (x0, y0) = (k % across * chunk_w, k / across * chunk_h);
        for y in y0..(y0 + chunk_h).min(h) {
            for x in x0..(x0 + chunk_w).min(w) {
                let src = ((y - y0) * fw + (x - x0)) * n;
                out[(y * w + x) * n..][..n].copy_from_slice(&samples[src..][..n]);
            }
        }
    }
    out
}

/// How a test TIFF cuts its image.
#[derive(Clone, Copy)]
enum Chunks {
    /// Strips of so many rows.
    Strips(u32),
    /// Tiles of that width and height.
    Tiles(u32, u32),
}

/// A little-endian JPEG-compressed TIFF of a `w` × `h` image of 8-bit
/// `samples` per pixel under `photometric`, one plane per sample when
/// `planar`, cut into `chunks` whose data are `streams`, with a
/// `JPEGTables` tag of `tables` if given.
fn jpeg_tiff(
    (w, h): (u32, u32),
    (photometric, samples, planar): (u16, u16, bool),
    chunks: Chunks,
    streams: &[Vec<u8>],
    tables: Option<&[u8]>,
) -> Vec<u8> {
    let at = |out: &Vec<u8>| u32::try_from(out.len()).unwrap();
    let mut out = b"II*\0\0\0\0\0".to_vec();
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    for stream in streams {
        offsets.push(at(&out));
        counts.push(u32::try_from(stream.len()).unwrap());
        out.extend_from_slice(stream);
    }
    let tables_at = at(&out);
    out.extend_from_slice(tables.unwrap_or_default());
    let bits_at = at(&out);
    for _ in 0..samples {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    let offsets_at = at(&out);
    for v in &offsets {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let counts_at = at(&out);
    for v in &counts {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if out.len() % 2 == 1 {
        out.push(0);
    }
    let ifd = at(&out);
    out[4..8].copy_from_slice(&ifd.to_le_bytes());
    let n = u32::try_from(streams.len()).unwrap();
    let first = |values: &[u32], start: u32| if n == 1 { values[0] } else { start };
    // (tag, type, count, value-or-offset); type 3 SHORT, 4 LONG,
    // 7 UNDEFINED.
    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w),
        (257, 4, 1, h),
        (
            258,
            3,
            u32::from(samples),
            if samples == 1 { 8 } else { bits_at },
        ),
        (259, 3, 1, 7),
        (262, 3, 1, u32::from(photometric)),
        (277, 3, 1, u32::from(samples)),
        (284, 3, 1, if planar { 2 } else { 1 }),
    ];
    match chunks {
        Chunks::Strips(rows) => entries.extend([
            (273, 4, n, first(&offsets, offsets_at)),
            (278, 4, 1, rows),
            (279, 4, n, first(&counts, counts_at)),
        ]),
        Chunks::Tiles(tw, th) => entries.extend([
            (322, 4, 1, tw),
            (323, 4, 1, th),
            (324, 4, n, first(&offsets, offsets_at)),
            (325, 4, n, first(&counts, counts_at)),
        ]),
    }
    if let Some(tables) = tables {
        let value = if tables.len() <= 4 {
            let mut inline = [0; 4];
            inline[..tables.len()].copy_from_slice(tables);
            u32::from_le_bytes(inline)
        } else {
            tables_at
        };
        entries.push((347, 7, u32::try_from(tables.len()).unwrap(), value));
    }
    entries.sort_by_key(|e| e.0);
    out.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for (tag, kind, count, value) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// A one-strip gray TIFF of `w` × `h` over `stream`.
fn gray_tiff(w: u32, h: u32, stream: Vec<u8>, tables: Option<&[u8]>) -> Vec<u8> {
    jpeg_tiff((w, h), (1, 1, false), Chunks::Strips(h), &[stream], tables)
}

/// `stream` split into an abbreviated table stream (its quantisation and
/// Huffman tables) and an abbreviated image stream (the rest).
fn split_tables(stream: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut tables = vec![0xFF, 0xD8];
    let mut image = vec![0xFF, 0xD8];
    let mut i = 2;
    while stream[i + 1] != 0xDA {
        let len = usize::from(u16::from_be_bytes([stream[i + 2], stream[i + 3]]));
        let segment = &stream[i..i + 2 + len];
        if matches!(stream[i + 1], 0xDB | 0xC4) {
            tables.extend_from_slice(segment);
        } else {
            image.extend_from_slice(segment);
        }
        i += 2 + len;
    }
    image.extend_from_slice(&stream[i..]);
    tables.extend_from_slice(&[0xFF, 0xD9]);
    (tables, image)
}

fn gray(pixels: Result<CodecPixels, DecodeError>) -> Vec<u8> {
    match pixels {
        Ok(CodecPixels::Gray(bmp)) => bmp.data().to_vec(),
        Ok(_) => panic!("a gray image decodes to 8-bit gray"),
        Err(e) => panic!("{e}"),
    }
}

fn rgb(pixels: Result<CodecPixels, DecodeError>) -> Vec<u8> {
    match pixels {
        Ok(CodecPixels::Rgb(bmp)) => bmp.data().to_vec(),
        Ok(_) => panic!("a colour image decodes to 8-bit RGB"),
        Err(e) => panic!("{e}"),
    }
}

fn decode(file: &[u8]) -> Result<CodecPixels, DecodeError> {
    super::super::decode(file, 0, EIGHT)
}

#[test]
fn gray_strips_are_placed_row_after_row() {
    // Strips of 8, 8 and 4 rows.
    let streams = [
        gray_jpeg(16, 8, 0),
        gray_jpeg(16, 8, 1),
        gray_jpeg(16, 4, 2),
    ];
    let file = jpeg_tiff((16, 20), (1, 1, false), Chunks::Strips(8), &streams, None);
    let chunks: Vec<_> = streams.iter().map(|s| reference(s, None)).collect();
    assert_eq!(gray(decode(&file)), assemble((16, 20, 1), (16, 8), &chunks));
}

#[test]
fn a_last_strip_coded_at_full_height_is_cropped() {
    let streams = [gray_jpeg(16, 8, 0), gray_jpeg(16, 8, 1)];
    let file = jpeg_tiff((16, 13), (1, 1, false), Chunks::Strips(8), &streams, None);
    let chunks: Vec<_> = streams.iter().map(|s| reference(s, None)).collect();
    assert_eq!(gray(decode(&file)), assemble((16, 13, 1), (16, 8), &chunks));
}

#[test]
fn gray_tiles_are_placed_and_edge_tiles_cropped() {
    let streams: Vec<_> = (0..4).map(|seed| gray_jpeg(16, 16, seed)).collect();
    let file = jpeg_tiff(
        (20, 27),
        (1, 1, false),
        Chunks::Tiles(16, 16),
        &streams,
        None,
    );
    let chunks: Vec<_> = streams.iter().map(|s| reference(s, None)).collect();
    assert_eq!(
        gray(decode(&file)),
        assemble((20, 27, 1), (16, 16), &chunks)
    );
}

#[test]
fn white_is_zero_gray_is_inverted() {
    let stream = gray_jpeg(16, 8, 3);
    let black = gray_tiff(16, 8, stream.clone(), None);
    let white = jpeg_tiff((16, 8), (0, 1, false), Chunks::Strips(8), &[stream], None);
    let inverted: Vec<u8> = gray(decode(&black)).iter().map(|v| !v).collect();
    assert_eq!(gray(decode(&white)), inverted);
}

#[test]
fn shared_tables_decode_as_the_complete_streams() {
    let streams = [gray_jpeg(16, 8, 0), gray_jpeg(16, 8, 1)];
    let whole = jpeg_tiff((16, 16), (1, 1, false), Chunks::Strips(8), &streams, None);
    // Both streams carry the same tables, written by one encoder.
    let (tables, _) = split_tables(&streams[0]);
    assert_eq!(split_tables(&streams[1]).0, tables);
    let abbreviated: Vec<_> = streams.iter().map(|s| split_tables(s).1).collect();
    let file = jpeg_tiff(
        (16, 16),
        (1, 1, false),
        Chunks::Strips(8),
        &abbreviated,
        Some(&tables),
    );
    assert_eq!(gray(decode(&file)), gray(decode(&whole)));
    // Without the tables the abbreviated streams do not decode.
    let bare = jpeg_tiff(
        (16, 16),
        (1, 1, false),
        Chunks::Strips(8),
        &abbreviated,
        None,
    );
    assert!(decode(&bare).is_err());
}

#[test]
fn ycbcr_tiles_convert_to_rgb() {
    let streams: Vec<_> = ["420", "444", "440", "422"]
        .iter()
        .map(|s| image(&format!("non_interleaved_{s}_64x64.jpg")))
        .collect();
    let file = jpeg_tiff(
        (100, 90),
        (6, 3, false),
        Chunks::Tiles(64, 64),
        &streams,
        None,
    );
    let chunks: Vec<_> = streams
        .iter()
        .map(|s| reference(s, Some(ColorSpace::RGB)))
        .collect();
    assert_eq!(
        rgb(decode(&file)),
        assemble((100, 90, 3), (64, 64), &chunks)
    );

    // A tile whose tables are shared.
    let (tables, first) = split_tables(&streams[0]);
    let shared = jpeg_tiff(
        (64, 64),
        (6, 3, false),
        Chunks::Tiles(64, 64),
        &[first],
        Some(&tables),
    );
    assert_eq!(
        rgb(decode(&shared)),
        reference(&streams[0], Some(ColorSpace::RGB)).2
    );
}

#[test]
fn rgb_samples_keep_the_colour_space_they_are_coded_in() {
    // Coded as RGB (an APP14 transform of 0).
    let coded_rgb = image("app14/baseline_rgb.jpg");
    let file = jpeg_tiff(
        (32, 32),
        (2, 3, false),
        Chunks::Strips(32),
        std::slice::from_ref(&coded_rgb),
        None,
    );
    assert_eq!(
        rgb(decode(&file)),
        reference(&coded_rgb, Some(ColorSpace::RGB)).2
    );
    // Coded as YCbCr under an RGB interpretation: the samples as coded.
    let coded_ycbcr = image("non_interleaved_444_64x64.jpg");
    let file = jpeg_tiff(
        (64, 64),
        (2, 3, false),
        Chunks::Strips(64),
        std::slice::from_ref(&coded_ycbcr),
        None,
    );
    assert_eq!(
        rgb(decode(&file)),
        reference(&coded_ycbcr, Some(ColorSpace::YCbCr)).2
    );
}

#[test]
fn planar_rgb_decodes_one_gray_stream_per_plane() {
    let streams: Vec<_> = (0..3).map(|seed| gray_jpeg(8, 4, seed)).collect();
    let file = jpeg_tiff((8, 4), (2, 3, true), Chunks::Strips(4), &streams, None);
    let planes: Vec<_> = streams.iter().map(|s| reference(s, None).2).collect();
    let expected: Vec<u8> = (0..32)
        .flat_map(|i| [planes[0][i], planes[1][i], planes[2][i]])
        .collect();
    assert_eq!(rgb(decode(&file)), expected);
}

/// `file` with the value of its first directory's one-value entry `tag`
/// set to `value`.
fn set_tag(mut file: Vec<u8>, tag: u16, value: u32) -> Vec<u8> {
    let ifd = usize::try_from(u32::from_le_bytes(file[4..8].try_into().unwrap())).unwrap();
    let entries = usize::from(u16::from_le_bytes([file[ifd], file[ifd + 1]]));
    let entry = (0..entries)
        .map(|e| ifd + 2 + 12 * e)
        .find(|&entry| file[entry..entry + 2] == tag.to_le_bytes())
        .unwrap();
    file[entry + 8..entry + 12].copy_from_slice(&value.to_le_bytes());
    file
}

#[test]
fn a_strip_offset_past_the_file_is_an_error() {
    let file = gray_tiff(16, 8, gray_jpeg(16, 8, 0), None);
    assert!(decode(&file).is_ok());
    assert!(decode(&set_tag(file, 273, u32::MAX)).is_err());
}

#[test]
fn a_strip_byte_count_past_the_file_ends_at_the_file_end() {
    let file = gray_tiff(16, 8, gray_jpeg(16, 8, 0), None);
    let long = set_tag(file.clone(), 279, u32::MAX);
    assert_eq!(gray(decode(&long)), gray(decode(&file)));
}

#[test]
fn a_frame_short_of_its_strip_is_an_error() {
    assert!(decode(&gray_tiff(16, 8, gray_jpeg(16, 4, 0), None)).is_err());
    assert!(decode(&gray_tiff(16, 8, gray_jpeg(8, 8, 0), None)).is_err());
}

#[test]
fn a_stream_of_the_wrong_component_count_is_an_error() {
    let colour = image("non_interleaved_444_64x64.jpg");
    assert!(decode(&gray_tiff(64, 64, colour, None)).is_err());
    let gray = jpeg_tiff(
        (16, 8),
        (6, 3, false),
        Chunks::Strips(8),
        &[gray_jpeg(16, 8, 0)],
        None,
    );
    assert!(decode(&gray).is_err());
}

#[test]
fn malformed_chunks_and_tables_are_errors() {
    assert!(decode(&gray_tiff(16, 8, vec![0x5A; 64], None)).is_err());
    assert!(decode(&gray_tiff(16, 8, Vec::new(), None)).is_err());
    let tables = [0xFF, 0xD8, 0xFF, 0xD9];
    assert!(decode(&gray_tiff(16, 8, Vec::new(), Some(&tables))).is_err());
    assert!(decode(&gray_tiff(16, 8, gray_jpeg(16, 8, 0), Some(&[0xFF]))).is_err());
}

#[test]
fn every_cut_of_a_strip_decodes_or_is_refused() {
    let stream = gray_jpeg(16, 8, 0);
    for cut in 0..stream.len() {
        let _ = decode(&gray_tiff(16, 8, stream[..cut].to_vec(), None));
    }
    let (tables, image) = split_tables(&stream);
    for cut in 0..image.len() {
        let _ = decode(&gray_tiff(16, 8, image[..cut].to_vec(), Some(&tables)));
    }
}
