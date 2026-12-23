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
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::JpegDecoder;

const FIXTURES: [(&str, &[u8], (usize, usize)); 5] = [
    (
        "baseline 4:4:4",
        include_bytes!("images/tiny_non_interleaved_444.jpg"),
        (16, 16),
    ),
    (
        "baseline 4:2:2",
        include_bytes!("images/non_interleaved_422_64x64.jpg"),
        (64, 64),
    ),
    (
        "baseline 4:2:0",
        include_bytes!("images/non_interleaved_420_64x64.jpg"),
        (64, 64),
    ),
    (
        "baseline odd-width SIMD tail",
        include_bytes!("images/non_interleaved_422_65x65.jpg"),
        (65, 65),
    ),
    (
        "progressive 4:2:0",
        include_bytes!("images/progressive_restart_420.jpg"),
        (256, 256),
    ),
];

fn decode(data: &[u8], colorspace: ColorSpace) -> (Vec<u8>, (usize, usize)) {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(colorspace);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let output = decoder.decode().unwrap();
    (output, decoder.dimensions().unwrap())
}

fn decode_into(data: &[u8], colorspace: ColorSpace) -> (Vec<u8>, (usize, usize)) {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(colorspace);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.decode_headers().unwrap();
    let dimensions = decoder.dimensions().unwrap();
    let mut output = vec![0; decoder.output_buffer_size().unwrap()];
    decoder.decode_into(&mut output).unwrap();
    (output, dimensions)
}

#[test]
fn bgr_matches_rgb_with_red_and_blue_reversed() {
    for (name, data, expected_dimensions) in FIXTURES {
        let (rgb, rgb_dimensions) = decode(data, ColorSpace::RGB);
        let (bgr, bgr_dimensions) = decode_into(data, ColorSpace::BGR);

        assert_eq!(rgb_dimensions, expected_dimensions, "{name}");
        assert_eq!(bgr_dimensions, expected_dimensions, "{name}");
        assert_eq!(bgr.len(), rgb.len(), "{name}");
        for (pixel_index, (rgb, bgr)) in rgb
            .as_chunks::<3>()
            .0
            .iter()
            .zip(bgr.as_chunks::<3>().0)
            .enumerate()
        {
            assert_eq!(
                *bgr,
                [rgb[2], rgb[1], rgb[0]],
                "{name}: pixel {pixel_index}"
            );
        }
    }
}

#[test]
fn bgra_matches_rgba_with_red_and_blue_reversed_and_opaque_alpha() {
    for (name, data, expected_dimensions) in FIXTURES {
        let (rgba, rgba_dimensions) = decode_into(data, ColorSpace::RGBA);
        let (bgra, bgra_dimensions) = decode(data, ColorSpace::BGRA);

        assert_eq!(rgba_dimensions, expected_dimensions, "{name}");
        assert_eq!(bgra_dimensions, expected_dimensions, "{name}");
        assert_eq!(bgra.len(), rgba.len(), "{name}");
        for (pixel_index, (rgba, bgra)) in rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bgra.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(
                *bgra,
                [rgba[2], rgba[1], rgba[0], 255],
                "{name}: pixel {pixel_index}"
            );
        }
    }
}

#[test]
fn luma_matches_y_of_ycbcr_for_vertically_sampled_images() {
    // Grayscale output of a vertically sampled image must be its Y channel, not other rows.
    let fixtures: [(&str, &[u8], (usize, usize)); 3] = [
        (
            "baseline non-interleaved 4:4:0",
            include_bytes!("images/non_interleaved_440_64x64.jpg"),
            (64, 64),
        ),
        (
            "progressive 4:4:0",
            include_bytes!("images/progressive_440_65x65.jpg"),
            (65, 65),
        ),
        (
            "progressive 4:2:0",
            include_bytes!("images/progressive_restart_420.jpg"),
            (256, 256),
        ),
    ];
    for (name, data, expected_dimensions) in fixtures {
        let (luma, luma_dimensions) = decode(data, ColorSpace::Luma);
        let (ycbcr, _) = decode_into(data, ColorSpace::YCbCr);

        assert_eq!(luma_dimensions, expected_dimensions, "{name}");
        assert_eq!(luma.len() * 3, ycbcr.len(), "{name}");
        for (pixel_index, (luma, ycbcr)) in luma.iter().zip(ycbcr.as_chunks::<3>().0).enumerate() {
            assert_eq!(*luma, ycbcr[0], "{name}: pixel {pixel_index}");
        }
    }
}

#[test]
fn unsupported_lumaa_output_is_an_error_for_vertically_subsampled_images() {
    // 4:2:0: vertically subsampled chroma used to panic on carry-over of rows never decoded
    let data = include_bytes!("images/non_interleaved_420_64x64.jpg");
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::LumaA);
    let err = JpegDecoder::new_with_options(ZCursor::new(data.as_slice()), options)
        .decode()
        .expect_err("LumaA output from YCbCr is not implemented");
    match err {
        DecodeErrors::Format(msg) => {
            assert_eq!(msg, "Unimplemented colorspace mapping from YCbCr to LumaA")
        }
        other => panic!("expected DecodeErrors::Format, got {other:?}"),
    }
}

#[test]
fn unsupported_lumaa_output_is_an_error_for_horizontally_sampled_components() {
    // Interleaved, sampling 1x1, 2x1, 1x2: the 2x1 component is up-sampled horizontally while
    // another one is sampled vertically. Its row carry-over used to run although LumaA leaves
    // it undecoded, and panicked on the empty buffer.
    let data = include_bytes!("images/lumaa_h_sampled_unused_component.jpg");
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::LumaA);
    let err = JpegDecoder::new_with_options(ZCursor::new(data.as_slice()), options)
        .decode()
        .expect_err("LumaA output from YCbCr is not implemented");
    match err {
        DecodeErrors::Format(msg) => {
            assert_eq!(msg, "Unimplemented colorspace mapping from YCbCr to LumaA")
        }
        other => panic!("expected DecodeErrors::Format, got {other:?}"),
    }
}

#[test]
fn generic_upsampling_preserves_delayed_boundary_rows() {
    let data = include_bytes!("images/issue_482_mixed_sampling.jpg");
    let reference = include_bytes!("images/issue_482_mixed_sampling.rgb");
    let (actual, dimensions) = decode(data, ColorSpace::RGB);

    assert_eq!(dimensions, (40, 24));
    assert_eq!(actual.len(), reference.len());

    let differences: Vec<u8> = actual
        .iter()
        .zip(reference)
        .map(|(actual, reference)| actual.abs_diff(*reference))
        .collect();
    let max_difference = differences.iter().copied().max().unwrap_or(0);
    let mean_difference = differences
        .iter()
        .map(|difference| f64::from(*difference))
        .sum::<f64>()
        / differences.len() as f64;

    assert!(
        max_difference <= 8,
        "max channel difference {max_difference}"
    );
    assert!(
        mean_difference < 3.0,
        "mean channel difference {mean_difference}"
    );

    let row_bytes = 40 * 3;
    let delayed_rows = &differences[14 * row_bytes..16 * row_bytes];
    let delayed_max = delayed_rows.iter().copied().max().unwrap_or(0);
    assert!(
        delayed_max <= 8,
        "delayed MCU-boundary rows differ by {delayed_max}"
    );
}

/// A four-component frame decoded to RGBA is its RGB decode with an opaque
/// alpha, for the Adobe transform given (0: CMYK, 2: YCCK).
fn four_components_rgba(transform: u8, input: ColorSpace) {
    let mut data = include_bytes!("images/scans/cmyk.jpg").to_vec();
    let adobe = data
        .windows(5)
        .position(|bytes| bytes == b"Adobe")
        .expect("an Adobe APP14 segment");
    data[adobe + 11] = transform;

    let decode = |colorspace| {
        let options = DecoderOptions::default().jpeg_set_out_colorspace(colorspace);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
        let pixels = decoder.decode().unwrap();
        assert_eq!(decoder.input_colorspace(), Some(input));
        pixels
    };
    let rgb = decode(ColorSpace::RGB);
    let rgba = decode(ColorSpace::RGBA);

    assert_eq!(rgba.len(), rgb.len() / 3 * 4);
    for (i, (rgba, rgb)) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgb.as_chunks::<3>().0)
        .enumerate()
    {
        assert!(
            rgba[..3] == rgb[..] && rgba[3] == 255,
            "pixel {i} is {rgba:?} in RGBA, {rgb:?} in RGB"
        );
    }
}

#[test]
fn cmyk_rgba_is_rgb_with_opaque_alpha() {
    four_components_rgba(0, ColorSpace::CMYK);
}

#[test]
fn ycck_rgba_is_rgb_with_opaque_alpha() {
    four_components_rgba(2, ColorSpace::YCCK);
}

/// The 16 × 16 image with one scan per component, without its third
/// component.
fn two_components() -> Vec<u8> {
    let data = include_bytes!("images/tiny_non_interleaved_444.jpg");
    let find = |marker: [u8; 2], from: usize| {
        from + data[from..]
            .windows(2)
            .position(|m| m == marker)
            .expect("the marker")
    };
    let sof = find([0xFF, 0xC0], 0);
    let mut third_sos = 0;
    for _ in 0..3 {
        third_sos = find([0xFF, 0xDA], third_sos + 1);
    }
    let mut out = data[..sof].to_vec();
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0E]);
    out.extend_from_slice(&data[sof + 4..sof + 9]);
    out.push(2);
    out.extend_from_slice(&data[sof + 10..sof + 16]);
    out.extend_from_slice(&data[sof + 19..third_sos]);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Two components decode to an output of two channels and no other.
#[test]
fn two_components_need_a_two_channel_output() {
    let data = two_components();
    let two_bands = ColorSpace::MultiBand(core::num::NonZeroU32::new(2).unwrap());
    for out in [ColorSpace::LumaA, two_bands] {
        let (pixels, _) = decode(&data, out);
        assert_eq!(pixels.len(), 16 * 16 * 2);
        assert!(pixels.iter().any(|&b| b != 0));
    }
    for out in [ColorSpace::RGB, ColorSpace::RGBA, ColorSpace::Luma] {
        let options = DecoderOptions::default().jpeg_set_out_colorspace(out);
        let error = JpegDecoder::new_with_options(ZCursor::new(&data), options)
            .decode()
            .unwrap_err();
        assert!(matches!(error, DecodeErrors::Format(_)), "{error:?}");
    }
}

/// Rows held back until the next row of MCUs, for chroma interpolated
/// between them, are drawn when the scan stops there.
#[test]
fn luma_matches_y_of_ycbcr_for_truncated_vertically_sampled_images() {
    let images: [(&str, &[u8]); 3] = [
        ("4:2:0", include_bytes!("images/cut/noise_420.jpg")),
        (
            "4:2:0 restarts",
            include_bytes!("images/cut/noise_420_rst.jpg"),
        ),
        (
            "narrow 4:2:0",
            include_bytes!("images/fancy_narrow_420_4x67.jpg"),
        ),
    ];
    for (name, data) in images {
        let sos = data.windows(2).position(|m| m == [0xFF, 0xDA]).unwrap();
        let entropy = sos + 14;
        for part in 1..8 {
            let cut = &data[..entropy + (data.len() - entropy) * part / 8];
            let with_eoi = [cut, &[0xFF, 0xD9]].concat();
            for (ending, data) in [("no EOI", cut), ("EOI", with_eoi.as_slice())] {
                let (luma, _) = decode(data, ColorSpace::Luma);
                let (ycbcr, _) = decode(data, ColorSpace::YCbCr);
                let y: Vec<u8> = ycbcr
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|pixel| pixel[0])
                    .collect();
                assert!(luma == y, "{name}, {part}/8, {ending}");
            }
        }
    }
}
