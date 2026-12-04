//! `decode_dct` reduced for a draw: decodes at a fraction of the frame's
//! size.

use super::dct_scale_denominator;
use super::repair_tests::{decode, decode_draft, pixels, rgb_jpeg};
use crate::resources::image::colorspace::Layout;

/// The largest and the mean absolute difference between `reduced` and
/// `full` (`width` pixels a row) averaged over squares of `d` samples a
/// side, three channels.
fn difference_from_averaged(full: &[u8], width: usize, reduced: &[u8], d: usize) -> (u32, f64) {
    let out_width = width / d;
    let rows = reduced.len() / (out_width * 3);
    let (mut largest, mut total, mut count) = (0_u32, 0_u32, 0_u32);
    for y in 0..rows {
        for x in 0..out_width {
            for channel in 0..3 {
                let sum: u32 = (0..d)
                    .flat_map(|dy| (0..d).map(move |dx| (dy, dx)))
                    .map(|(dy, dx)| {
                        u32::from(full[((y * d + dy) * width + x * d + dx) * 3 + channel])
                    })
                    .sum();
                let area = u32::try_from(d * d).expect("a small square");
                let mean = (sum + area / 2) / area;
                let got = u32::from(reduced[(y * out_width + x) * 3 + channel]);
                largest = largest.max(mean.abs_diff(got));
                total += mean.abs_diff(got);
                count += 1;
            }
        }
    }
    (largest, f64::from(total) / f64::from(count))
}

#[test]
fn the_scale_is_the_largest_dividing_denominator_the_draw_allows() {
    assert_eq!(dct_scale_denominator(64, 48, None), 1);
    assert_eq!(dct_scale_denominator(64, 48, Some((64, 48))), 1);
    assert_eq!(dct_scale_denominator(64, 48, Some((33, 24))), 1);
    assert_eq!(dct_scale_denominator(64, 48, Some((32, 24))), 2);
    assert_eq!(dct_scale_denominator(64, 48, Some((16, 12))), 4);
    assert_eq!(dct_scale_denominator(64, 48, Some((8, 6))), 8);
    assert_eq!(dct_scale_denominator(64, 48, Some((1, 1))), 8);
    // 2550 is even but not a multiple of 4: a quarter-size draw is
    // decoded at half size.
    assert_eq!(dct_scale_denominator(2550, 3300, Some((600, 800))), 2);
    assert_eq!(dct_scale_denominator(2551, 3300, Some((600, 800))), 1);
}

#[test]
fn a_draw_at_a_fraction_of_the_frame_decodes_at_that_fraction() {
    for progressive in [false, true] {
        let data = rgb_jpeg(64, 48, progressive);
        let full = decode(&data, 64, 48).expect("full decode");
        assert_eq!((full.width, full.height), (64, 48));
        for (draw, d) in [((32, 24), 2), ((20, 24), 2), ((16, 12), 4), ((8, 6), 8)] {
            let img = decode_draft(&data, 64, 48, Some(draw)).expect("reduced decode");
            assert_eq!((img.width, img.height), (64 / d, 48 / d), "draw {draw:?}");
            assert_eq!(img.layout, Layout::Color(3));
            assert!(img.partial.is_none());
            let (largest, mean) = difference_from_averaged(
                pixels(&full),
                64,
                pixels(&img),
                usize::try_from(d).expect("a small divisor"),
            );
            // The reduced decode does not up-sample the chroma first.
            assert!(
                largest <= 40 && mean < 3.0,
                "draw {draw:?}: largest {largest}, mean {mean}"
            );
        }
    }
}

#[test]
fn a_draw_larger_than_half_the_frame_decodes_in_full() {
    let data = rgb_jpeg(64, 48, false);
    let full = decode(&data, 64, 48).expect("full decode");
    for draw in [(33, 24), (32, 25), (64, 48), (200, 10)] {
        let img = decode_draft(&data, 64, 48, Some(draw)).expect("decode");
        assert_eq!((img.width, img.height), (64, 48), "draw {draw:?}");
        assert_eq!(pixels(&img), pixels(&full), "draw {draw:?}");
    }
}

#[test]
fn a_frame_of_other_dimensions_than_the_dictionary_decodes_in_full() {
    let data = rgb_jpeg(64, 48, false);
    let img = decode_draft(&data, 128, 96, Some((16, 12))).expect("decode");
    assert_eq!((img.width, img.height), (64, 48));
}

#[test]
fn a_cut_stream_decoded_reduced_is_partial() {
    let data = rgb_jpeg(64, 48, false);
    let cut = &data[..data.len() * 2 / 3];
    let img = decode_draft(cut, 64, 48, Some((32, 24))).expect("the rows before the cut");
    assert_eq!((img.width, img.height), (32, 24));
    assert!(img.partial.is_some());
}
