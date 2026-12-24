//! Tests of the row blends against the per-pixel blend and against each
//! other.

use super::super::taps::Taps;
use super::super::{Filter, GridView, SampleGrid};
use super::*;
use crate::renderer::gstate::Ctm;

/// A xorshift generator.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A value below `n`.
    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }

    /// `len` samples over the whole range of `S`.
    fn samples<S: Sample>(&mut self, len: usize) -> Vec<S> {
        (0..len)
            .map(|_| S::from_signed(i64::from(self.next() >> 8) & ((1 << S::BITS) - 1)))
            .collect()
    }
}

impl<'a, const N: usize, S: Sample> BlendedRows<'a, N, S> {
    /// [`BlendedRows::new`] blending every source row tap by tap.
    fn tap_by_tap(cols: &'a SeparableTaps) -> Self {
        Self {
            pairs: None,
            ..Self::new(cols)
        }
    }
}

/// The vertical row kernel equals [`vertical_blend`] of each column, at
/// one and three channels and both depths, over random rows of every
/// length across four vectors and every weight; under an alpha it
/// writes the columns whose alpha is not 0 and no other.
#[test]
fn vertical_rows_equal_per_pixel_blends() {
    fn check<S: Sample, const N: usize>(seed: &mut u32) {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            *seed
        };
        // A horizontal blend is at most the largest sample times
        // `1 << WEIGHT_BITS`.
        let limit = (1u64 << (S::BITS + WEIGHT_BITS)) - (1 << WEIGHT_BITS) + 1;
        for n in 0..=70_usize {
            let mut row = || -> Vec<[S::Wide; N]> {
                (0..n)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            <S::Wide as Wide>::of_u64(u64::from(next()) % limit)
                        })
                    })
                    .collect()
            };
            let (top, bottom) = (row(), row());
            let alpha: Vec<u8> = (0..n).map(|i| u8::from(i % 3 != 1)).collect();
            for wy in (0..1 << WEIGHT_BITS).step_by(if n < 40 { 1 } else { 17 }) {
                let want: Vec<[S; N]> = top
                    .iter()
                    .zip(&bottom)
                    .map(|(t, b)| vertical_blend(t, b, wy))
                    .collect();
                let mut out = vec![[S::ZERO; N]; n];
                raster::vectorised(VerticalRow::<N, S, u8> {
                    out: &mut out,
                    top: &top,
                    bottom: &bottom,
                    wy,
                    alpha: None,
                });
                assert_eq!(out, want, "{n} columns, weight {wy}");
                let mut out = vec![[S::MAX; N]; n];
                raster::vectorised(VerticalRow {
                    out: &mut out,
                    top: &top,
                    bottom: &bottom,
                    wy,
                    alpha: Some(&alpha[..]),
                });
                for ((o, w), &a) in out.iter().zip(&want).zip(&alpha) {
                    assert_eq!(*o, if a == 0 { [S::MAX; N] } else { *w });
                }
            }
        }
    }
    let mut seed = 0x2545_f491_u32;
    check::<u8, 1>(&mut seed);
    check::<u8, 3>(&mut seed);
    check::<u16, 1>(&mut seed);
    check::<u16, 3>(&mut seed);
}

/// Every sample [`BlendedRows`] produces equals [`Taps::blend_px`] of
/// the pixel's own taps: draws that magnify (rows reused), reduce (rows
/// skipped), flip (rows stepped backwards), sample one axis nearest,
/// and cover a single-sample image, each blended at every row and at
/// every third row (as a clip that admits only some rows does).
#[test]
fn blended_rows_equal_per_pixel_blends() {
    let both = Filter { x: true, y: true };
    let cases: [(Ctm, Filter, u32, u32); 6] = [
        ([90.0, 0.0, 0.0, 70.0, 5.3, 8.1], both, 23, 17),
        ([15.0, 0.0, 0.0, 11.0, 20.0, 20.0], Filter::NEAREST, 23, 17),
        ([-80.0, 0.0, 0.0, -60.0, 95.0, 75.0], both, 23, 17),
        ([80.0, 0.0, 0.0, -60.0, 5.0, 75.0], both, 23, 17),
        (
            [70.0, 0.0, 0.0, 90.0, 2.0, 1.0],
            Filter { x: false, y: true },
            23,
            17,
        ),
        ([40.0, 0.0, 0.0, 30.0, 10.0, 10.0], both, 1, 1),
    ];
    for (ctm, filter, img_w, img_h) in &cases {
        let rgb_samples: Vec<u8> = (0..*img_h)
            .flat_map(|y| (0..*img_w).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                [0_u32, 1, 2].map(|ch| u8::try_from((x * 89 + y * 37 + ch * 113) % 256).unwrap())
            })
            .collect();
        let gray_samples: Vec<u8> = rgb_samples
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[1])
            .collect();
        let rgb = SourceRows::<3, u8>::new(&rgb_samples, *img_w as usize);
        let gray = SourceRows::<1, u8>::new(&gray_samples, *img_w as usize);
        let grid =
            SampleGrid::new(ctm, GridView::whole(120, 100), *img_w, *img_h, *filter).unwrap();
        let cols = grid.separable().unwrap();
        for step in [1, 3] {
            let mut rgb_rows = BlendedRows::<3>::new(&cols);
            let mut gray_rows = BlendedRows::<1>::new(&cols);
            for dy in (grid.y0..grid.y1).step_by(step) {
                let Some(row) = grid.row_taps(dy) else {
                    continue;
                };
                let rgb_out = rgb_rows.blend_row(row, rgb).to_vec();
                let gray_out = gray_rows.blend_row(row, gray);
                for (col, dx) in (0..).zip(grid.x0..grid.x1) {
                    if let Some(taps) = grid.sample(dx, dy) {
                        assert_eq!(
                            rgb_out[col],
                            taps.blend_px(|x, y| rgb.px(x, y)),
                            "{ctm:?} ({dx},{dy})"
                        );
                        assert_eq!(
                            gray_out[col],
                            taps.blend_px(|x, y| gray.px(x, y)),
                            "{ctm:?} ({dx},{dy})"
                        );
                    }
                }
            }
        }
    }
}

/// Rows blended through the pairs equal rows blended tap by tap at every
/// column, and [`Taps::blend_px`] at every pixel on the image, over random
/// draws: 1/5 to 6 device pixels a sample, flipped along either axis, at
/// fractional offsets that leave the image overhanging the view, either
/// axis interpolated or nearest, images from one column wide, rows stepped
/// by one to three in either direction, and sample buffers that end before
/// the image does.
#[test]
fn paired_rows_equal_tap_by_tap_rows() {
    /// The draws blended, and those of them whose rows the pairs blend.
    fn check<S: Sample, const N: usize>(rng: &mut Rng, rounds: usize) -> [usize; 2] {
        let mut draws = [0; 2];
        for round in 0..rounds {
            let widest = if rng.below(8) == 0 { 2 } else { 90 };
            let img_w = 1 + rng.below(widest);
            let img_h = 1 + rng.below(40);
            let mut extent = |n: u32| {
                let scale = 0.2 + f64::from(rng.below(5800)) / 1000.0;
                let flip = if rng.below(4) == 0 { -1.0 } else { 1.0 };
                f64::from(n) * scale * flip
            };
            let (a, d) = (extent(img_w), extent(img_h));
            let mut offset = |span: u32| f64::from(rng.below(span * 64)) / 64.0 - 30.0;
            let ctm: Ctm = [a, 0.0, 0.0, d, offset(180), offset(160)];
            let filter = Filter {
                x: rng.below(4) != 0,
                y: rng.below(4) != 0,
            };
            let Some(grid) = SampleGrid::new(&ctm, GridView::whole(120, 100), img_w, img_h, filter)
            else {
                continue;
            };
            let Some(cols) = grid.separable() else {
                continue;
            };
            let width = img_w as usize;
            let full = width * img_h as usize * N;
            let short = if rng.below(4) == 0 {
                rng.below(u32::try_from(full.min(2 * width * N)).unwrap() + 1) as usize
            } else {
                0
            };
            let samples = rng.samples::<S>(full - short);
            let source = SourceRows::<N, S>::new(&samples, width);
            let mut paired = BlendedRows::<N, S>::new(&cols);
            let mut tapped = BlendedRows::<N, S>::tap_by_tap(&cols);
            let pairs = paired.pairs.as_ref().expect("a grid's taps are pairs");
            draws[0] += 1;
            draws[1] += usize::from(pairs.reach <= width && short == 0);
            let mut rows: Vec<u32> = (grid.y0..grid.y1)
                .step_by(1 + rng.below(3) as usize)
                .collect();
            if rng.below(3) == 0 {
                rows.reverse();
            }
            for dy in rows {
                let Some(row) = grid.row_taps(dy) else {
                    continue;
                };
                let got = paired.blend_row(row, source).to_vec();
                let case = format_args!("round {round} {ctm:?} {img_w}x{img_h} row {dy}");
                assert_eq!(got, tapped.blend_row(row, source), "{case}");
                for (col, dx) in (0..).zip(grid.x0..grid.x1) {
                    let want = grid
                        .sample(dx, dy)
                        .map_or([S::ZERO; N], |taps| taps.blend_px(|x, y| source.px(x, y)));
                    assert_eq!(got[col], want, "{case} column {dx}");
                }
            }
        }
        draws
    }
    let mut rng = Rng(0x9e37_79b9);
    let draws = [
        check::<u8, 1>(&mut rng, 1500),
        check::<u8, 3>(&mut rng, 1500),
        check::<u16, 1>(&mut rng, 500),
        check::<u16, 3>(&mut rng, 500),
    ];
    for [blended, paired] in draws {
        assert!(blended >= 200, "{blended} draws");
        assert!(2 * paired > blended, "{paired} of {blended} draws paired");
    }
}

/// Columns given by hand: taps of one source column at any weight, an
/// unweighted and a fully weighted pair, columns off the image between
/// columns on it, and no column at all blend through pairs as they do tap
/// by tap; taps that are not adjacent, or weighted past one, have no pairs;
/// an image one column wide is blended tap by tap.
#[test]
fn pairs_cover_every_column_form() {
    let one = 1 << WEIGHT_BITS;
    let samples: Vec<u8> = (0..60).map(|i| i * 4 + 3).collect();
    let rows_equal = |cols: Vec<Option<AxisTaps>>, width: usize, paired: bool| {
        let cols = SeparableTaps { cols };
        let source = SourceRows::<3, u8>::new(&samples[..width * 3 * 4], width);
        let mut rows = BlendedRows::<3>::new(&cols);
        let mut tapped = BlendedRows::<3>::tap_by_tap(&cols);
        let reads_pairs = rows.pairs.as_ref().is_some_and(|p| p.reach <= width);
        assert_eq!(reads_pairs, paired, "{:?} width {width}", cols.cols);
        for row in [([0, 1], 0), ([1, 2], 77), ([3, 3], 0), ([2, 3], one)] {
            let got = rows.blend_row(row, source).to_vec();
            assert_eq!(got, tapped.blend_row(row, source));
            for (got, col) in got.iter().zip(&cols.cols) {
                let want = col.map_or([0; 3], |x| {
                    Taps::from_axes(x, row).blend_px(|x, y| source.px(x, y))
                });
                assert_eq!(*got, want, "{col:?} of row {row:?}");
            }
        }
    };
    let forms = vec![
        None,
        Some(([0, 0], 0)),
        Some(([0, 1], 0)),
        Some(([4, 4], 9)),
        Some(([3, 4], one)),
        None,
        Some(([1, 2], 1)),
        Some(([2, 2], 0)),
    ];
    rows_equal(forms, 5, true);
    rows_equal(Vec::new(), 5, true);
    rows_equal(vec![Some(([0, 2], 100)), Some(([1, 2], 3))], 5, false);
    rows_equal(vec![Some(([0, 0], 0)), None], 1, false);
    assert!(PairTaps::new::<1>(&[Some(([0, 1], one + 1))]).is_none());
    assert!(PairTaps::new::<1>(&[Some(([3, 2], 5))]).is_none());
}
