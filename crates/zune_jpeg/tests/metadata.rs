use std::io::Cursor;

use zune_jpeg::JpegDecoder;

#[test]
fn iptc_metadata() {
    const EXPECTED_DATA: &[u8] = &[
        56, 66, 73, 77, 4, 4, 0, 0, 0, 0, 0, 99, 28, 2, 90, 0, 8, 66, 117, 100, 97, 112, 101, 115,
        116, 28, 2, 101, 0, 7, 72, 117, 110, 103, 97, 114, 121, 28, 2, 25, 0, 3, 72, 118, 75, 28,
        2, 25, 0, 4, 50, 48, 48, 54, 28, 2, 25, 0, 6, 115, 117, 109, 109, 101, 114, 28, 2, 25, 0,
        4, 74, 117, 108, 121, 28, 2, 25, 0, 7, 104, 111, 108, 105, 100, 97, 121, 28, 2, 25, 0, 7,
        72, 117, 110, 103, 97, 114, 121, 28, 2, 25, 0, 8, 66, 117, 100, 97, 112, 101, 115, 116, 0,
    ];
    let image: &[u8] = include_bytes!("images/iptc.jpeg");

    let mut decoder = JpegDecoder::new(Cursor::new(image));
    decoder.decode_headers().unwrap();
    assert_eq!(decoder.iptc(), Some(&EXPECTED_DATA.to_vec()))
}

#[test]
fn extended_xmp() {
    const EXPECTED_GUID: &[u8] = &[
        50, 67, 69, 57, 54, 51, 49, 68, 57, 48, 69, 52, 57, 67, 52, 50, 67, 70, 48, 54, 49, 52, 52,
        51, 48, 49, 68, 52, 53, 56, 48, 57,
    ];

    let image: &[u8] = include_bytes!("images/2029_extended_xmp.jpg").as_slice();
    let mut decoder = JpegDecoder::new(Cursor::new(image));
    decoder.decode_headers().unwrap();

    assert_eq!(
        decoder.info().unwrap().extended_xmp_guid,
        Some(EXPECTED_GUID.to_vec())
    );
    assert_eq!(decoder.info().unwrap().extended_xmp.unwrap().len(), 75718);
}

#[test]
fn test_sample_ratios() {
    use zune_jpeg::SampleRatios;

    let images = [
        (
            include_bytes!("images/non_interleaved_444_64x64.jpg").as_slice(),
            SampleRatios::None,
        ),
        (
            include_bytes!("images/non_interleaved_420_64x64.jpg").as_slice(),
            SampleRatios::HV,
        ),
        (
            include_bytes!("images/non_interleaved_422_64x64.jpg").as_slice(),
            SampleRatios::H,
        ),
        (
            include_bytes!("images/non_interleaved_440_64x64.jpg").as_slice(),
            SampleRatios::V,
        ),
    ];

    for (data, expected) in images {
        let mut decoder = JpegDecoder::new(Cursor::new(data));
        decoder.decode_headers().unwrap();

        let info = decoder.info().unwrap();
        assert_eq!(
            info.sample_ratio, expected,
            "Expected sample ratio {expected:?} for image"
        );
    }
}

/// `base` with `segments` between its SOI marker and the rest.
fn with_segments(base: &[u8], segments: &[Vec<u8>]) -> Vec<u8> {
    let mut data = base[..2].to_vec();
    data.extend(segments.iter().flatten());
    data.extend_from_slice(&base[2..]);
    data
}

fn segment(marker: u8, body: &[&[u8]]) -> Vec<u8> {
    let body = body.concat();
    let mut segment = vec![0xFF, marker];
    segment.extend_from_slice(&(u16::try_from(body.len()).unwrap() + 2).to_be_bytes());
    segment.extend_from_slice(&body);
    segment
}

fn extended_xmp_segment(total_size: u32, offset: u32, data: &[u8]) -> Vec<u8> {
    segment(
        0xE1,
        &[
            b"http://ns.adobe.com/xmp/extension/\0",
            b"0123456789abcdef0123456789abcdef",
            &total_size.to_be_bytes(),
            &offset.to_be_bytes(),
            data,
        ],
    )
}

const PLAIN: &[u8] = include_bytes!("images/tiny_non_interleaved_444.jpg");

/// The chunk count is one byte: a profile has up to 255 chunks, and chunks
/// past them are not kept.
#[test]
fn an_icc_profile_has_up_to_255_chunks() {
    let chunk = |seq_no: u8| segment(0xE2, &[b"ICC_PROFILE\0", &[seq_no, 255, b'i', seq_no]]);
    let mut segments: Vec<_> = (1..=255).map(chunk).collect();
    let profile: Vec<u8> = (1..=255).flat_map(|seq_no| [b'i', seq_no]).collect();
    for extra in 0..2 {
        let data = with_segments(PLAIN, &segments);
        let mut decoder = JpegDecoder::new(Cursor::new(&data));
        decoder.decode_headers().unwrap();
        assert_eq!(decoder.icc_profile().as_ref(), Some(&profile), "{extra}");
        segments.push(chunk(1));
    }
}

#[test]
fn only_the_first_gain_map_segment_is_kept() {
    let gain_map = |data: &[u8]| segment(0xE2, &[b"urn:iso:std:iso:ts:21496:-1\0", data]);
    let data = with_segments(PLAIN, &[gain_map(b"first map"), gain_map(b"second map")]);
    let mut decoder = JpegDecoder::new(Cursor::new(&data));
    decoder.decode_headers().unwrap();
    let kept = decoder.info().unwrap().gain_map_info;
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].data, b"first map");
}

/// Extended XMP segments that never complete are examined together at most
/// once per declared size, not after every segment, and a set that cannot
/// complete is dropped.
#[test]
fn extended_xmp_is_assembled_once_it_is_all_there() {
    let extended_xmp = |segments: &[Vec<u8>]| {
        let data = with_segments(PLAIN, segments);
        let mut decoder = JpegDecoder::new(Cursor::new(&data));
        decoder.decode_headers().unwrap();
        decoder.info().unwrap().extended_xmp
    };
    let (first, second) = (
        extended_xmp_segment(6, 0, b"abc"),
        extended_xmp_segment(6, 3, b"def"),
    );
    let whole = Some(b"abcdef".to_vec());
    assert_eq!(extended_xmp(&[first.clone(), second.clone()]), whole);
    assert_eq!(extended_xmp(&[second.clone(), first.clone()]), whole);
    assert_eq!(extended_xmp(std::slice::from_ref(&first)), None);
    // A repeated segment makes up the declared size but leaves a gap.
    assert_eq!(extended_xmp(&[first.clone(), first]), None);

    assert_eq!(
        extended_xmp(&vec![extended_xmp_segment(1, 0, &[]); 100_000]),
        None
    );
}

/// An unsupported frame type is reported as such.
#[test]
fn a_lossless_frame_is_an_unsupported_scheme() {
    use zune_jpeg::errors::{DecodeErrors, UnsupportedSchemes};

    let mut data = PLAIN.to_vec();
    let sof = data.windows(2).position(|m| m == [0xFF, 0xC0]).unwrap();
    data[sof + 1] = 0xC3;
    let error = JpegDecoder::new(Cursor::new(&data))
        .decode_headers()
        .unwrap_err();
    assert!(
        matches!(
            error,
            DecodeErrors::Unsupported(UnsupportedSchemes::LosslessHuffman)
        ),
        "{error:?}"
    );
}
