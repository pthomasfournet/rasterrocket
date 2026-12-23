/*
 * Copyright (c) 2026.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

// Fixtures are CC0-1.0 JPEGs copied from robert-ancell/jpegsuite revision
// 8382e7831896cd1adf1cc61a1c9e565c4030aa43.
const RGB_OUTPUT_SIZE: usize = 32 * 32 * 3;

const BASELINE_RGB_FIXTURES: [(&str, &[u8]); 2] = [
    (
        "baseline_rgb",
        include_bytes!("images/app14/baseline_rgb.jpg"),
    ),
    (
        "baseline_rgb_interleaved",
        include_bytes!("images/app14/baseline_rgb_interleaved.jpg"),
    ),
];

const EXTENDED_RGB_FIXTURES: [(&str, &[u8]); 2] = [
    (
        "extended_huffman_rgb",
        include_bytes!("images/app14/extended_huffman_rgb.jpg"),
    ),
    (
        "extended_huffman_rgb_interleaved",
        include_bytes!("images/app14/extended_huffman_rgb_interleaved.jpg"),
    ),
];

const PROGRESSIVE_RGB_FIXTURES: [(&str, &[u8]); 2] = [
    (
        "progressive_huffman_rgb",
        include_bytes!("images/app14/progressive_huffman_rgb.jpg"),
    ),
    (
        "progressive_huffman_rgb_interleaved",
        include_bytes!("images/app14/progressive_huffman_rgb_interleaved.jpg"),
    ),
];

fn assert_rgb_headers(name: &str, data: &[u8]) {
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    decoder
        .decode_headers()
        .unwrap_or_else(|error| panic!("{name}: header decode failed: {error:?}"));

    assert_eq!(decoder.dimensions(), Some((32, 32)), "{name}");
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB), "{name}");
    assert_eq!(
        decoder.output_buffer_size(),
        Some(RGB_OUTPUT_SIZE),
        "{name}"
    );
}

fn assert_rgb_decode(name: &str, data: &[u8]) {
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    decoder
        .decode_headers()
        .unwrap_or_else(|error| panic!("{name}: header decode failed: {error:?}"));
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB), "{name}");

    let mut output = vec![0; decoder.output_buffer_size().unwrap()];
    decoder
        .decode_into(&mut output)
        .unwrap_or_else(|error| panic!("{name}: RGB decode failed: {error:?}"));

    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB), "{name}");
    assert_eq!(output.len(), RGB_OUTPUT_SIZE, "{name}");
}

fn assert_metadata_selected_decode(name: &str, data: &[u8]) {
    let mut metadata_decoder = JpegDecoder::new(ZCursor::new(data));
    metadata_decoder
        .decode_headers()
        .unwrap_or_else(|error| panic!("{name}: metadata header decode failed: {error:?}"));
    let reported = metadata_decoder.input_colorspace().unwrap();
    assert_eq!(reported, ColorSpace::RGB, "{name}");

    let options = DecoderOptions::default().jpeg_set_out_colorspace(reported);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let output = decoder
        .decode()
        .unwrap_or_else(|error| panic!("{name}: metadata-selected decode failed: {error:?}"));

    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB), "{name}");
    assert_eq!(output.len(), RGB_OUTPUT_SIZE, "{name}");
}

fn with_adobe_transform(data: &[u8], transform: u8) -> Vec<u8> {
    let mut result = data.to_vec();
    if let Some(offset) = result.windows(2).position(|bytes| bytes == [0xFF, 0xEE]) {
        let body_start = offset + 4;
        assert_eq!(
            result.get(body_start..body_start + 5),
            Some(b"Adobe".as_slice())
        );
        result[body_start + 11] = transform;
        return result;
    }

    let mut app14 = vec![0xFF, 0xEE, 0x00, 0x0E];
    app14.extend_from_slice(b"Adobe");
    app14.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, transform]);
    result.splice(2..2, app14);
    result
}

fn with_component_ids(data: &[u8], ids: &[u8]) -> Vec<u8> {
    let mut result = data.to_vec();
    let sof = result
        .windows(2)
        .position(|bytes| bytes[0] == 0xFF && (0xC0..=0xC2).contains(&bytes[1]))
        .expect("fixture must contain a supported SOF marker");
    assert_eq!(usize::from(result[sof + 9]), ids.len());
    let old_ids: Vec<_> = (0..ids.len())
        .map(|index| result[sof + 10 + 3 * index])
        .collect();

    for (index, id) in ids.iter().enumerate() {
        result[sof + 10 + 3 * index] = *id;
    }
    for sos in result
        .windows(2)
        .enumerate()
        .filter_map(|(offset, bytes)| (bytes == [0xFF, 0xDA]).then_some(offset))
        .collect::<Vec<_>>()
    {
        for index in 0..usize::from(result[sos + 4]) {
            let selector = &mut result[sos + 5 + 2 * index];
            if let Some(id_index) = old_ids.iter().position(|id| id == selector) {
                *selector = ids[id_index];
            }
        }
    }
    result
}

fn app14_after_sof(data: &[u8]) -> Vec<u8> {
    let mut result = data.to_vec();
    let app14 = result
        .windows(2)
        .position(|bytes| bytes == [0xFF, 0xEE])
        .expect("fixture must contain APP14");
    let app14_len = 2 + usize::from(u16::from_be_bytes([result[app14 + 2], result[app14 + 3]]));
    let segment: Vec<_> = result.drain(app14..app14 + app14_len).collect();

    let sof = result
        .windows(2)
        .position(|bytes| bytes[0] == 0xFF && (0xC0..=0xC2).contains(&bytes[1]))
        .expect("fixture must contain a supported SOF marker");
    let sof_end = sof + 2 + usize::from(u16::from_be_bytes([result[sof + 2], result[sof + 3]]));
    result.splice(sof_end..sof_end, segment);
    result
}

#[test]
fn transform_zero_rgb_is_final_after_headers() {
    for (name, data) in BASELINE_RGB_FIXTURES
        .into_iter()
        .chain(EXTENDED_RGB_FIXTURES)
        .chain(PROGRESSIVE_RGB_FIXTURES)
    {
        assert_rgb_headers(name, data);
    }
}

#[test]
fn baseline_and_extended_transform_zero_rgb_decode() {
    for (name, data) in BASELINE_RGB_FIXTURES
        .into_iter()
        .chain(EXTENDED_RGB_FIXTURES)
    {
        assert_rgb_decode(name, data);
    }
}

#[test]
fn progressive_transform_zero_rgb_decodes_in_non_strict_mode() {
    for (name, data) in PROGRESSIVE_RGB_FIXTURES {
        assert_rgb_decode(name, data);
    }
}

#[test]
fn metadata_selected_rgb_output_decodes() {
    for (name, data) in BASELINE_RGB_FIXTURES
        .into_iter()
        .chain(EXTENDED_RGB_FIXTURES)
    {
        assert_metadata_selected_decode(name, data);
    }
}

#[test]
fn four_component_transform_zero_remains_cmyk() {
    let data = include_bytes!("images/app14/baseline_cmyk.jpg");
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    decoder.decode_headers().unwrap();
    assert_eq!(decoder.dimensions(), Some((32, 32)));
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::CMYK));

    let output = decoder.decode().unwrap();
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::CMYK));
    assert_eq!(output.len(), RGB_OUTPUT_SIZE);
}

/// One component is gray whatever the APP14 transform says and wherever the
/// segment stands.
#[test]
fn single_component_is_luma_with_any_app14_transform() {
    let gray = include_bytes!("images/scans/gray.jpg");
    let luma = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);
    let plain = JpegDecoder::new_with_options(ZCursor::new(gray), luma)
        .decode()
        .unwrap();

    for transform in [0, 1, 2, 255] {
        let before_sof = with_adobe_transform(gray, transform);
        let after_sof = app14_after_sof(&before_sof);
        for (order, data) in [("before SOF", before_sof), ("after SOF", after_sof)] {
            for strict in [false, true] {
                let name = format!("transform {transform} {order}, strict {strict}");
                let options = DecoderOptions::default()
                    .set_strict_mode(strict)
                    .jpeg_set_out_colorspace(ColorSpace::Luma);
                let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
                decoder.decode_headers().unwrap();
                assert_eq!(decoder.input_colorspace(), Some(ColorSpace::Luma), "{name}");
                assert_eq!(decoder.decode().unwrap(), plain, "{name}");
            }
        }
    }
}

#[test]
fn transform_one_is_ycbcr_and_transform_two_is_ycck() {
    let transform_one = with_adobe_transform(include_bytes!("images/app14/baseline_ycbcr.jpg"), 1);
    let transform_two = with_adobe_transform(include_bytes!("images/app14/baseline_cmyk.jpg"), 2);

    for (name, data, expected) in [
        ("transform_one", transform_one, ColorSpace::YCbCr),
        ("transform_two", transform_two, ColorSpace::YCCK),
    ] {
        let mut decoder = JpegDecoder::new(ZCursor::new(&data));
        decoder.decode_headers().unwrap();
        assert_eq!(decoder.input_colorspace(), Some(expected), "{name}");
        let output = decoder.decode().unwrap();
        assert_eq!(decoder.input_colorspace(), Some(expected), "{name}");
        assert_eq!(output.len(), RGB_OUTPUT_SIZE, "{name}");
    }
}

/// A JFIF segment makes three components YCbCr whatever APP14 says, as in
/// libjpeg-turbo's `default_decompress_parms`.
#[test]
fn jfif_overrides_app14_and_app14_overrides_component_ids() {
    let jfif = include_bytes!("images/app14/baseline_ycbcr.jpg");
    let expected = JpegDecoder::new(ZCursor::new(jfif)).decode().unwrap();
    for transform in [0, 1, 2, 255] {
        let data = with_adobe_transform(jfif, transform);
        for strict in [false, true] {
            let options = DecoderOptions::default().set_strict_mode(strict);
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
            decoder.decode_headers().unwrap();
            assert_eq!(
                decoder.input_colorspace(),
                Some(ColorSpace::YCbCr),
                "transform {transform}"
            );
            assert_eq!(decoder.decode().unwrap(), expected, "transform {transform}");
        }
    }

    let rgb_ids_with_ycbcr_transform = with_component_ids(
        &with_adobe_transform(
            include_bytes!("images/app14/baseline_rgb_interleaved.jpg"),
            1,
        ),
        b"RGB",
    );
    let mut decoder = JpegDecoder::new(ZCursor::new(&rgb_ids_with_ycbcr_transform));
    decoder.decode_headers().unwrap();
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::YCbCr));
}

/// A transform that is unknown or does not fit the component count is taken as YCCK for
/// four components and YCbCr for three, as libjpeg-turbo assumes.
#[test]
fn unexpected_transform_is_ycbcr_or_ycck() {
    let three = include_bytes!("images/app14/baseline_rgb.jpg");
    let four = include_bytes!("images/app14/baseline_cmyk.jpg");

    for (data, unexpected, assumed, colorspace) in [
        (four.as_slice(), 1, 2, ColorSpace::YCCK),
        (four.as_slice(), 255, 2, ColorSpace::YCCK),
        (three.as_slice(), 2, 1, ColorSpace::YCbCr),
        (three.as_slice(), 255, 1, ColorSpace::YCbCr),
    ] {
        let expected = JpegDecoder::new(ZCursor::new(&with_adobe_transform(data, assumed)))
            .decode()
            .unwrap();
        let data = with_adobe_transform(data, unexpected);
        for strict in [false, true] {
            let options = DecoderOptions::default().set_strict_mode(strict);
            let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
            decoder.decode_headers().unwrap();
            assert_eq!(decoder.input_colorspace(), Some(colorspace));
            assert_eq!(decoder.decode().unwrap(), expected, "{colorspace:?}");
        }
    }
}

#[test]
fn app14_marker_order_does_not_change_rgb_classification() {
    let before_sof = include_bytes!("images/app14/baseline_rgb.jpg");
    let after_sof = app14_after_sof(before_sof);

    assert_rgb_decode("APP14 before SOF", before_sof);
    assert_rgb_decode("APP14 after SOF", &after_sof);
}

/// `data` without its JFIF (APP0) and Adobe (APP14) segments.
fn without_app0_and_app14(data: &[u8]) -> Vec<u8> {
    let mut result = data[..2].to_vec();
    let mut offset = 2;
    while offset + 4 <= data.len() && data[offset] == 0xFF && data[offset + 1] != 0xDA {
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

#[test]
fn adobe_transform_is_reported_once_the_headers_are_decoded() {
    let rgb = include_bytes!("images/app14/baseline_rgb.jpg");
    for (data, transform) in [
        (rgb.to_vec(), Some(0)),
        (with_adobe_transform(rgb, 1), Some(1)),
        (with_adobe_transform(rgb, 2), Some(2)),
        (without_app0_and_app14(rgb), None),
    ] {
        let mut decoder = JpegDecoder::new(ZCursor::new(&data));
        assert_eq!(decoder.adobe_transform(), None);
        decoder.decode_headers().unwrap();
        assert_eq!(decoder.adobe_transform(), transform);
    }
}

/// Samples taken as RGB are copied to RGB output unconverted: they equal
/// the YCbCr samples the default resolution copies to YCbCr output.
#[test]
fn an_input_colorspace_set_after_the_headers_replaces_the_resolved_one() {
    let data = without_app0_and_app14(include_bytes!("images/app14/baseline_ycbcr.jpg"));

    let raw = JpegDecoder::new_with_options(
        ZCursor::new(&data),
        DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::YCbCr),
    )
    .decode()
    .unwrap();
    let converted = JpegDecoder::new(ZCursor::new(&data)).decode().unwrap();
    assert_ne!(raw, converted);

    let mut decoder = JpegDecoder::new(ZCursor::new(&data));
    decoder.decode_headers().unwrap();
    assert_eq!(decoder.adobe_transform(), None);
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::YCbCr));
    decoder.set_input_colorspace(ColorSpace::RGB).unwrap();
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB));
    assert_eq!(decoder.decode().unwrap(), raw);
}

/// Four components with no APP14 segment are CMYK; taken as YCCK, their
/// YCCK output is the same samples, unconverted.
#[test]
fn four_components_can_be_taken_as_ycck() {
    let data = without_app0_and_app14(include_bytes!("images/app14/baseline_cmyk.jpg"));
    let cmyk = JpegDecoder::new_with_options(
        ZCursor::new(&data),
        DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::CMYK),
    )
    .decode()
    .unwrap();

    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::YCCK);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
    decoder.decode_headers().unwrap();
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::CMYK));
    decoder.set_input_colorspace(ColorSpace::YCCK).unwrap();
    assert_eq!(decoder.decode().unwrap(), cmyk);
}

#[test]
fn an_input_colorspace_needs_the_headers_and_the_frame_component_count() {
    let data = include_bytes!("images/app14/baseline_rgb.jpg");
    let mut decoder = JpegDecoder::new(ZCursor::new(data));
    assert!(decoder.set_input_colorspace(ColorSpace::RGB).is_err());
    decoder.decode_headers().unwrap();
    assert!(decoder.set_input_colorspace(ColorSpace::CMYK).is_err());
    assert!(decoder.set_input_colorspace(ColorSpace::Luma).is_err());
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::RGB));
    decoder.set_input_colorspace(ColorSpace::YCbCr).unwrap();
    assert_eq!(decoder.input_colorspace(), Some(ColorSpace::YCbCr));
}
