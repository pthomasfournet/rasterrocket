//! Damaged Huffman-coded sequential scans, decoded as libjpeg does: an
//! invalid code is a zero symbol, blocks whose data is missing are mid-gray,
//! and a restart marker resumes the image.

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    byte: u8,
    count: u8,
}

impl Bits {
    fn put(&mut self, value: u32, length: u8) {
        for bit in (0..length).rev() {
            self.byte = (self.byte << 1) | u8::from((value >> bit) & 1 == 1);
            self.count += 1;
            if self.count == 8 {
                self.bytes.push(self.byte);
                if self.byte == 255 {
                    self.bytes.push(0);
                }
                self.byte = 0;
                self.count = 0;
            }
        }
    }

    /// A block four levels brighter than the one before it.
    fn block(&mut self) {
        self.put(0b10, 2); // DC difference of three bits.
        self.put(4, 3);
        self.put(0, 1); // End of block.
    }

    /// A code no table has.
    fn invalid_code(&mut self) {
        self.put((1 << 17) - 1, 17);
    }

    fn finish(mut self) -> Vec<u8> {
        while self.count != 0 {
            self.put(1, 1);
        }
        self.bytes
    }
}

fn blocks(count: usize) -> Vec<u8> {
    let mut bits = Bits::default();
    for _ in 0..count {
        bits.block();
    }
    bits.finish()
}

/// A frame of `width` × `height` blocks with one interleaved scan.
fn image(
    width: u16,
    height: u16,
    components: u8,
    transform: Option<u8>,
    restart: u16,
    scan: &[u8],
) -> Vec<u8> {
    let mut out = vec![255, 216];
    if let Some(transform) = transform {
        out.extend([255, 238, 0, 14]);
        out.extend(b"Adobe");
        out.extend([0, 100, 0, 0, 0, 0, transform]);
    }
    out.extend([255, 219, 0, 67, 0]);
    out.extend([8; 64]);
    for (selector, values) in [(0, [0, 3]), (0x11, [0, 1])] {
        out.extend([255, 196, 0, 21, selector, 1, 1]);
        out.extend([0; 14]);
        out.extend(values);
    }
    out.extend([255, 192, 0, 8 + 3 * components, 8]);
    out.extend((height * 8).to_be_bytes());
    out.extend((width * 8).to_be_bytes());
    out.push(components);
    for component in 1..=components {
        out.extend([component, 0x11, 0]);
    }
    if restart != 0 {
        out.extend([255, 221, 0, 4]);
        out.extend(restart.to_be_bytes());
    }
    out.extend([255, 218, 0, 6 + 2 * components, components]);
    for component in 1..=components {
        out.extend([component, 1]);
    }
    out.extend([0, 63, 0]);
    out.extend(scan);
    out.extend([255, 217]);
    out
}

fn decode(data: &[u8], out: ColorSpace, strict: bool) -> Result<(Vec<u8>, usize), String> {
    let options = DecoderOptions::default()
        .set_strict_mode(strict)
        .set_max_height(65_535)
        .jpeg_set_out_colorspace(out);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let pixels = decoder.decode().map_err(|e| format!("{e:?}"))?;
    Ok((pixels, decoder.intact_rows()))
}

/// Checks that the gray image `width` blocks wide has the flat blocks
/// `expected`.
fn assert_blocks(pixels: &[u8], width: usize, expected: &[u8]) {
    assert_eq!(pixels.len(), expected.len() * 64);
    for (block, &expected) in expected.iter().enumerate() {
        let (x, y) = (block % width * 8, block / width * 8);
        for row in y..y + 8 {
            let samples = &pixels[row * width * 8 + x..][..8];
            assert_eq!(samples, [expected; 8], "block {block}, row {row}");
        }
    }
}

#[test]
fn an_invalid_dc_code_is_a_difference_of_zero() {
    let mut bits = Bits::default();
    bits.block();
    bits.invalid_code();
    bits.put(0, 1);
    bits.block();
    let data = image(3, 1, 1, None, 0, &bits.finish());
    let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, false).unwrap();
    assert_blocks(&pixels, 3, &[132, 132, 136]);
    assert_eq!(intact_rows, 0);
    decode(&data, ColorSpace::Luma, true).unwrap_err();
}

#[test]
fn an_invalid_ac_code_ends_the_block() {
    let mut bits = Bits::default();
    bits.put(0b10100, 5);
    bits.put(0b101, 3); // A coefficient of one before the invalid code.
    bits.invalid_code();
    bits.block();
    let data = image(2, 1, 1, None, 0, &bits.finish());
    let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, false).unwrap();
    for row in pixels.as_chunks::<16>().0 {
        assert_eq!(row[..8], [133, 133, 133, 132, 132, 131, 131, 131]);
        assert_eq!(row[8..], [136; 8]);
    }
    assert_eq!(intact_rows, 0);
    decode(&data, ColorSpace::Luma, true).unwrap_err();
}

/// A component that is not drawn is read by the same rules.
#[test]
fn an_invalid_code_in_a_component_not_drawn_is_recovered_from() {
    for ac in [false, true] {
        let mut bits = Bits::default();
        bits.block();
        if ac {
            bits.put(0b10100, 5);
            bits.put(0b101, 3);
        }
        bits.invalid_code();
        if !ac {
            bits.put(0, 1);
        }
        for _ in 0..4 {
            bits.block();
        }
        let data = image(2, 1, 3, Some(1), 0, &bits.finish());
        let (pixels, _) = decode(&data, ColorSpace::Luma, false).unwrap();
        assert_blocks(&pixels, 2, &[132, 136]);
        decode(&data, ColorSpace::Luma, true).unwrap_err();
    }
}

/// An interval short of its data leaves its last blocks gray (the first
/// block past the data is read from zero bits), and the next is whole.
#[test]
fn a_short_restart_interval_does_not_end_the_image() {
    let scan = [blocks(2), vec![0xFF, 0xD0], blocks(4)].concat();
    let data = image(2, 4, 1, None, 4, &scan);
    let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, false).unwrap();
    assert_blocks(&pixels, 2, &[132, 136, 136, 128, 132, 136, 140, 144]);
    assert_eq!(intact_rows, 8);
    decode(&data, ColorSpace::Luma, true).unwrap_err();
}

#[test]
fn an_empty_restart_interval_does_not_end_the_image() {
    let scan = [vec![0xFF, 0xD0], blocks(2)].concat();
    let data = image(2, 2, 1, None, 2, &scan);
    let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, false).unwrap();
    assert_blocks(&pixels, 2, &[128, 128, 132, 136]);
    assert_eq!(intact_rows, 0);
    decode(&data, ColorSpace::Luma, true).unwrap_err();
}

/// Bits left over at a restart boundary are not the next interval's when
/// the marker there is not a restart marker.
#[test]
fn bits_before_a_marker_at_a_restart_boundary_are_dropped() {
    let comment = [0xFF, 0xFE, 0, 4, b'a', b'b'];
    for extra in [Vec::new(), vec![0x55; 16]] {
        // Four blocks for an interval of two.
        let scan = [blocks(4), extra, comment.to_vec()].concat();
        // The block at an EOI is read from zero bits, with the predictor
        // no restart marker reset; a comment ends the scan's rows.
        for (ending, third) in [(&scan[..], 128), (&blocks(4), 136)] {
            let data = image(2, 3, 1, None, 2, ending);
            let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, false).unwrap();
            assert_blocks(&pixels, 2, &[132, 136, third, 128, 128, 128]);
            assert_eq!(intact_rows, 8);
            decode(&data, ColorSpace::Luma, true).unwrap_err();
        }
    }
}

/// An early EOI: the MCU it cuts keeps what was read, the rest of the image
/// is gray and opaque.
#[test]
fn blocks_after_an_early_eoi_are_gray() {
    let scan = blocks(4); // The second MCU has its luma block alone.
    for height in [3, 7_500] {
        let data = image(4, height, 3, Some(1), 0, &scan);
        for out in [ColorSpace::RGB, ColorSpace::RGBA] {
            let (pixels, intact_rows) = decode(&data, out, false).unwrap();
            assert_eq!(intact_rows, 0);
            let channels = out.num_components();
            for (at, pixel) in pixels.chunks_exact(channels).enumerate() {
                let expected = match (at % 32 / 8, at / 32 / 8) {
                    (0, 0) => [138, 128, 139, 255],
                    (1, 0) => [142, 132, 143, 255],
                    _ => [128, 128, 128, 255],
                };
                assert_eq!(pixel, &expected[..channels], "pixel {at}, {out:?}");
            }
            decode(&data, out, true).unwrap_err();
        }
    }
}

/// Missing rows of a four-component frame are converted like any others.
#[test]
fn missing_rows_of_four_components_are_mid_gray_samples() {
    for transform in [None, Some(2)] {
        let data = image(4, 3, 4, transform, 0, &blocks(5));
        let (pixels, _) = decode(&data, ColorSpace::RGBA, false).unwrap();
        for pixel in pixels[32 * 8 * 4..].as_chunks::<4>().0 {
            assert_eq!(*pixel, [64, 64, 64, 255], "transform {transform:?}");
        }
    }
}

/// The decoder reads past the last block to find the marker; the bits in
/// front of it are the image's.
#[test]
fn a_marker_found_early_drops_no_block() {
    let data = image(4, 1, 1, None, 0, &blocks(4));
    for strict in [false, true] {
        let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, strict).unwrap();
        assert_blocks(&pixels, 4, &[132, 136, 140, 144]);
        assert_eq!(intact_rows, 8);
    }
}

/// An unknown marker inside the data ends the image: the rows before it are
/// drawn, and nothing of an earlier row is repeated after it.
#[test]
fn an_unknown_marker_leaves_the_rest_gray() {
    let whole = blocks(99);
    for (offset, complete_rows) in [(0, 0), (3, 0), (12, 1), (24, 2)] {
        let scan = [&whole[..offset], &[0xFF, 0x4B, 0, 2]].concat();
        let data = image(9, 11, 1, None, 0, &scan);
        let (pixels, intact_rows) = decode(&data, ColorSpace::Luma, false).unwrap();
        let (reference, _) =
            decode(&image(9, 11, 1, None, 0, &whole), ColorSpace::Luma, true).unwrap();
        let rows = complete_rows * 9 * 64;
        assert_eq!(pixels[..rows], reference[..rows]);
        assert_eq!(intact_rows, complete_rows * 8);
        assert!(pixels[rows + 9 * 64..].iter().all(|&sample| sample == 128));
        for (at, &sample) in pixels[rows..rows + 9 * 64].iter().enumerate() {
            assert!(sample == reference[rows + at] || sample == 128, "{at}");
        }
        decode(&data, ColorSpace::Luma, true).unwrap_err();
    }
}

/// A component no scan coded is gray, not zero.
#[test]
fn a_frame_missing_its_chroma_scans_is_drawn_gray() {
    let data = include_bytes!("images/non_interleaved_420_64x64.jpg");
    let sos: Vec<usize> = (0..data.len() - 1)
        .filter(|&at| data[at..at + 2] == [0xFF, 0xDA])
        .collect();
    let (whole, _) = decode(data, ColorSpace::YCbCr, false).unwrap();
    let cut = [&data[..sos[1]], &[0xFF, 0xD9]].concat();
    let (pixels, intact_rows) = decode(&cut, ColorSpace::YCbCr, false).unwrap();
    assert_eq!(intact_rows, 0);
    for (got, expected) in pixels
        .as_chunks::<3>()
        .0
        .iter()
        .zip(whole.as_chunks::<3>().0)
    {
        assert_eq!(*got, [expected[0], 128, 128]);
    }
}
