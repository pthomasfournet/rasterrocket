//! The quantization table a component is reconstructed with: the one its
//! destination holds when the component's first scan begins (ITU T.81
//! B.2.4.1).

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// Frames of three components, their first scan luma's alone (sequential)
/// or the DC of every component (progressive).
const SEQUENTIAL: [&[u8]; 2] = [
    include_bytes!("images/non_interleaved_420_64x64.jpg"),
    include_bytes!("images/tiny_non_interleaved_444.jpg"),
];
const PROGRESSIVE: &[u8] = include_bytes!("images/progressive_restart_420.jpg");

fn decode(data: &[u8], strict: bool) -> Result<(Vec<u8>, usize), String> {
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::YCbCr)
        .set_strict_mode(strict);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    let pixels = decoder.decode().map_err(|e| format!("{e:?}"))?;
    Ok((pixels, decoder.intact_rows()))
}

fn sos_offsets(data: &[u8]) -> Vec<usize> {
    (0..data.len() - 1)
        .filter(|&at| data[at..at + 2] == [0xFF, 0xDA])
        .collect()
}

/// `data` with a table of 99s for `destination` before scan `scan`.
fn with_dqt_before_scan(data: &[u8], scan: usize, destination: u8) -> Vec<u8> {
    let at = sos_offsets(data)[scan];
    let mut dqt = vec![0xFF, 0xDB, 0x00, 0x43, destination];
    dqt.extend_from_slice(&[99; 64]);
    [&data[..at], &dqt, &data[at..]].concat()
}

/// `data` with the 8-bit table of destination 1 taken out, and that DQT
/// segment.  The table has a segment of its own.
fn without_table_one(data: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut data = data.to_vec();
    let at = data
        .windows(5)
        .position(|bytes| bytes == [0xFF, 0xDB, 0x00, 0x43, 0x01])
        .expect("a segment for table 1");
    let segment = data.drain(at..at + 69).collect();
    (data, segment)
}

#[test]
fn a_table_redefined_between_scans_applies_to_components_not_yet_scanned() {
    for data in SEQUENTIAL {
        for strict in [true, false] {
            let plain = decode(data, strict).unwrap();
            let before_first = decode(&with_dqt_before_scan(data, 0, 1), strict).unwrap();
            let before_second = decode(&with_dqt_before_scan(data, 1, 1), strict).unwrap();
            assert!(before_first != plain);
            assert!(before_second == before_first);
        }
    }
}

#[test]
fn a_table_redefined_after_a_component_was_scanned_is_not_its_table() {
    for data in SEQUENTIAL.into_iter().chain([PROGRESSIVE]) {
        let plain = decode(data, true).unwrap();
        let redefined = decode(&with_dqt_before_scan(data, 1, 0), true).unwrap();
        assert!(redefined == plain);
    }
}

#[test]
fn a_table_may_be_defined_after_the_first_scan() {
    for data in SEQUENTIAL {
        let (mut moved, segment) = without_table_one(data);
        let second_scan = sos_offsets(&moved)[1];
        moved.splice(second_scan..second_scan, segment);
        for strict in [true, false] {
            assert!(decode(&moved, strict).unwrap() == decode(data, strict).unwrap());
        }
    }
}

/// A component whose table is missing when its first scan begins: strict, an
/// error; otherwise the scans before are drawn, with no row counted intact.
#[test]
fn a_scan_without_its_table_ends_the_image() {
    for data in SEQUENTIAL {
        let (missing, _) = without_table_one(data);
        assert!(decode(&missing, true).is_err());
        let (pixels, intact_rows) = decode(&missing, false).unwrap();
        assert_eq!(intact_rows, 0);
        let (whole, _) = decode(data, false).unwrap();
        for (got, expected) in pixels
            .as_chunks::<3>()
            .0
            .iter()
            .zip(whole.as_chunks::<3>().0)
        {
            assert_eq!(*got, [expected[0], 128, 128]);
        }
    }
    // The first scan here has all three components.
    let (missing, _) = without_table_one(PROGRESSIVE);
    for strict in [true, false] {
        assert!(decode(&missing, strict).is_err());
    }
}
