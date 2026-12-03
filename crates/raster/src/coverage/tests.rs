use super::*;

/// Coverage of the closed polygons `polys` over `[0, w) × [0, h)` with the
/// raster window `[wx0, wx1] × [wy0, wy1]`, row-major over the full grid.
fn render_window(
    polys: &[&[(f64, f64)]],
    eo: bool,
    w: usize,
    h: usize,
    window: (i32, i32, i32, i32),
) -> Vec<u8> {
    let mut raster = AreaRaster::new(window.0, window.1, window.2, window.3);
    for poly in polys {
        for (i, &(x0, y0)) in poly.iter().enumerate() {
            let (x1, y1) = poly[(i + 1) % poly.len()];
            raster.add_line(x0, y0, x1, y1);
        }
    }
    let mut out = vec![0u8; w * h];
    raster.rows(eo, |y, x, cov| {
        for (px, &c) in (i64::from(x)..).zip(cov) {
            if let (Ok(px), Ok(py)) = (usize::try_from(px), usize::try_from(y))
                && px < w
                && py < h
            {
                out[py * w + px] = c;
            }
        }
    });
    out
}

fn render(polys: &[&[(f64, f64)]], eo: bool, w: usize, h: usize) -> Vec<u8> {
    let (wi, hi) = (i32::try_from(w).unwrap(), i32::try_from(h).unwrap());
    render_window(polys, eo, w, h, (0, 0, wi - 1, hi - 1))
}

fn ink(cov: &[u8]) -> f64 {
    cov.iter().map(|&c| f64::from(c) / 255.0).sum()
}

fn triangle_area(t: &[(f64, f64); 3]) -> f64 {
    0.5 * (t[1].0 - t[0].0)
        .mul_add(t[2].1 - t[0].1, -(t[2].0 - t[0].0) * (t[1].1 - t[0].1))
        .abs()
}

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> [(f64, f64); 4] {
    [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
}

#[test]
fn pixel_aligned_square_is_fully_covered() {
    let cov = render(&[&rect(2.0, 3.0, 5.0, 7.0)], false, 8, 8);
    for y in 0..8 {
        for x in 0..8 {
            let inside = (2..5).contains(&x) && (3..7).contains(&y);
            assert_eq!(cov[y * 8 + x], if inside { 255 } else { 0 }, "({x}, {y})");
        }
    }
}

#[test]
fn half_pixel_offset_square_has_exact_partial_coverage() {
    let cov = render(&[&rect(2.5, 2.5, 6.5, 6.5)], false, 8, 8);
    let at = |x: usize, y: usize| cov[y * 8 + x];
    assert_eq!(at(2, 2), 64, "corner: a quarter");
    assert_eq!(at(6, 6), 64, "corner: a quarter");
    assert_eq!(at(4, 2), 128, "top edge: a half");
    assert_eq!(at(4, 6), 128, "bottom edge: a half");
    assert_eq!(at(2, 4), 128, "left edge: a half");
    assert_eq!(at(6, 4), 128, "right edge: a half");
    assert_eq!(at(4, 4), 255);
    assert_eq!(at(1, 4) | at(7, 4) | at(4, 1) | at(4, 7), 0);
}

#[test]
fn band_on_a_row_boundary_splits_evenly() {
    let cov = render(&[&rect(0.0, 9.5, 16.0, 10.5)], false, 16, 16);
    for x in 0..16 {
        assert_eq!(cov[9 * 16 + x], 128, "row 9, column {x}");
        assert_eq!(cov[10 * 16 + x], 128, "row 10, column {x}");
        assert_eq!(cov[8 * 16 + x] | cov[11 * 16 + x], 0, "column {x}");
    }
}

#[test]
fn winding_direction_does_not_matter() {
    let tri = [(1.3, 0.7), (9.1, 3.4), (4.2, 8.8)];
    let rev = [tri[2], tri[1], tri[0]];
    assert_eq!(
        render(&[&tri], false, 10, 10),
        render(&[&rev], false, 10, 10)
    );
    assert_eq!(render(&[&tri], true, 10, 10), render(&[&rev], true, 10, 10));
}

#[test]
fn ink_equals_area() {
    let tri = [(1.3, 0.7), (29.1, 6.4), (8.2, 27.8)];
    let area = triangle_area(&tri);
    let cov = render(&[&tri], false, 32, 32);
    // Rounding to bytes moves each edge pixel by at most half a level.
    let edge = cov.iter().filter(|&&c| c != 0 && c != 255).count();
    let tolerance = (0.5 / 255.0f64).mul_add(f64::from(u32::try_from(edge).unwrap()), 0.01);
    assert!(
        (ink(&cov) - area).abs() <= tolerance,
        "ink {} vs area {area}",
        ink(&cov)
    );
}

#[test]
fn steep_and_shallow_edges_conserve_area() {
    for tri in [
        [(0.2, 0.1), (31.7, 1.3), (0.4, 2.9)],
        [(0.3, 0.2), (1.1, 31.6), (2.7, 0.4)],
        [(5.25, 5.75), (25.5, 5.75), (15.125, 25.375)],
    ] {
        let area = triangle_area(&tri);
        let cov = render(&[&tri], false, 32, 32);
        let edge = cov.iter().filter(|&&c| c != 0 && c != 255).count();
        let tolerance = (0.5 / 255.0f64).mul_add(f64::from(u32::try_from(edge).unwrap()), 0.02);
        assert!(
            (ink(&cov) - area).abs() <= tolerance,
            "{tri:?}: ink {} vs {area}",
            ink(&cov)
        );
    }
}

#[test]
fn even_odd_overlap_is_a_hole_and_non_zero_is_not() {
    let a = rect(1.0, 1.0, 6.0, 6.0);
    let b = rect(3.0, 3.0, 8.0, 8.0);
    let eo = render(&[&a, &b], true, 10, 10);
    let nz = render(&[&a, &b], false, 10, 10);
    assert_eq!(eo[4 * 10 + 4], 0, "overlap under even-odd");
    assert_eq!(nz[4 * 10 + 4], 255, "overlap under non-zero");
    assert_eq!(eo[2 * 10 + 2], 255);
    assert_eq!(eo[7 * 10 + 7], 255);
}

#[test]
fn even_odd_hole_edge_has_exact_coverage() {
    let outer = rect(0.0, 0.0, 10.0, 10.0);
    let inner = rect(2.5, 2.5, 7.5, 7.5);
    let cov = render(&[&outer, &inner], true, 10, 10);
    assert_eq!(cov[4 * 10 + 2], 128, "half of the pixel lies in the hole");
    assert_eq!(cov[4 * 10 + 4], 0);
    assert_eq!(cov[4 * 10 + 1], 255);
    // A hole wound the same way is a hole under even-odd only.
    let nz = render(&[&outer, &inner], false, 10, 10);
    assert_eq!(nz[4 * 10 + 4], 255);
}

#[test]
fn window_clipping_keeps_coverage_exact() {
    let tri = [(-7.3, 1.2), (19.6, 4.9), (3.1, 14.4)];
    let full = render_window(&[&tri], false, 16, 16, (-20, -20, 40, 40));
    let clipped = render_window(&[&tri], false, 16, 16, (2, 3, 11, 9));
    for y in 0..16 {
        for x in 0..16 {
            let inside = (2..=11).contains(&x) && (3..=9).contains(&y);
            let want = if inside { full[y * 16 + x] } else { 0 };
            assert_eq!(clipped[y * 16 + x], want, "({x}, {y})");
        }
    }
}

#[test]
fn a_shape_past_the_right_edge_fills_to_it() {
    let cov = render_window(&[&rect(2.0, 1.0, 50.0, 3.0)], false, 8, 4, (0, 0, 7, 3));
    assert_eq!(&cov[8..16], &[0, 0, 255, 255, 255, 255, 255, 255]);
}

#[test]
fn whole_pixel_translation_moves_coverage_exactly() {
    let tri = [(1.37, 0.71), (9.13, 3.41), (4.29, 8.83)];
    let moved: Vec<(f64, f64)> = tri.iter().map(|&(x, y)| (x + 5.0, y + 3.0)).collect();
    let a = render(&[&tri], false, 20, 20);
    let b = render(&[&moved], false, 20, 20);
    for y in 0..17 {
        for x in 0..15 {
            assert_eq!(a[y * 20 + x], b[(y + 3) * 20 + x + 5], "({x}, {y})");
        }
    }
}

#[test]
fn non_finite_segments_are_skipped() {
    let mut raster = AreaRaster::new(0, 0, 7, 7);
    raster.add_line(f64::NAN, 0.0, 3.0, 3.0);
    raster.add_line(f64::INFINITY, 0.0, 3.0, f64::NEG_INFINITY);
    let mut rows = 0;
    raster.rows(false, |_, _, _| rows += 1);
    assert!(rows <= 8);
}

#[test]
fn the_pixel_limit_is_the_fixed_point_limit() {
    assert_eq!(fixed(LIMIT_PX), COORD_LIMIT);
    assert_eq!(fixed(-LIMIT_PX), -COORD_LIMIT);
}

/// Vertices far past the fixed-point limits leave every edge's slope as it
/// was: a triangle whose far vertices are beyond `2^44` pixels covers the
/// window as a small triangle with the same edges through it does.
#[test]
fn far_vertices_keep_their_edge_slopes() {
    let big = [(0.0, 0.0), (2e15, 1e15), (0.0, 2e15)];
    let small = [(0.0, 0.0), (200.0, 100.0), (0.0, 200.0)];
    assert_eq!(
        render(&[&big], false, 100, 50),
        render(&[&small], false, 100, 50)
    );
    // Mirrored across both axes, so the far parts lie left of and above
    // the window.
    let flip = |t: [(f64, f64); 3]| t.map(|(x, y)| (99.0 - x, 49.0 - y));
    assert_eq!(
        render(&[&flip(big)], false, 100, 50),
        render(&[&flip(small)], false, 100, 50)
    );
}

/// Edges so long that their cuts at the limits round to one parameter are
/// clamped rather than dropped, so the outline stays closed: a wedge whose
/// vertices are at `±1e307` covers the half of the window above its
/// diagonal, not all of it.
#[test]
fn edges_too_long_to_cut_keep_the_outline_closed() {
    let wedge = [
        (-1e307, -1e307),
        (1e307, 1e307),
        (-1e307, 0.1),
        (-1e307, -0.1),
    ];
    let cov = render(&[&wedge], false, 100, 100);
    let ink = ink(&cov);
    assert!((4900.0..=5100.0).contains(&ink), "ink {ink}");
}

/// A band many times wider than the limits, crossing the window, covers
/// what the same band with its far corners nearer covers, to within the
/// rounding of corners `3.5e14` pixels out (a spacing of 1/16 pixel).
#[test]
fn a_band_wider_than_the_limits_covers_the_window() {
    let band = |r: f64| {
        [
            (10.0 - r, 10.0 + r),
            (10.0 + r, 10.0 - r),
            (20.0 + r, 20.0 - r),
            (20.0 - r, 20.0 + r),
        ]
    };
    let cov = render(&[&band(3.5e14)], false, 64, 64);
    let near = render(&[&band(1e4)], false, 64, 64);
    for (i, (&c, &n)) in cov.iter().zip(&near).enumerate() {
        assert!(c.abs_diff(n) <= 2, "pixel {i}: {c} against {n}");
    }
    assert!(ink(&cov) > 500.0);
}

#[test]
fn table_products_and_queries() {
    let mut raster = AreaRaster::new(0, 0, 15, 15);
    for (i, &(x0, y0)) in rect(2.5, 2.0, 10.0, 8.0).iter().enumerate() {
        let (x1, y1) = rect(2.5, 2.0, 10.0, 8.0)[(i + 1) % 4];
        raster.add_line(x0, y0, x1, y1);
    }
    let table = CoverageTable::from_raster(&mut raster, false);
    assert_eq!(table.coverage(2, 4), 128);
    assert_eq!(table.coverage(5, 4), 255);
    assert_eq!(table.coverage(10, 4), 0);
    assert_eq!(table.coverage(5, 8), 0);
    assert!(table.is_full(3, 9, 4));
    assert!(!table.is_full(2, 9, 4));
    let mut row = [200u8; 12];
    table.mul_row(4, 0, &mut row);
    assert_eq!(row, [0, 0, 100, 200, 200, 200, 200, 200, 200, 200, 0, 0]);

    let squared = CoverageTable::product([&table, &table]);
    assert_eq!(squared.coverage(2, 4), 64);
    assert_eq!(squared.coverage(5, 4), 255);
    assert!(squared.is_full(3, 9, 4));

    let moved = table.translated(3, -1);
    assert_eq!(moved.coverage(5, 3), 128);
    assert_eq!(moved.coverage(12, 3), 255);
}

#[test]
fn table_rows_split_into_canonical_spans() {
    // Runs of each kind both shorter and longer than a search block.
    let mut row = vec![0u8; 3];
    row.extend([255; 40]);
    row.extend([7, 9, 200]);
    row.extend([0; 17]);
    row.extend([255; 5]);
    row.extend([1; 33]);
    row.push(255);
    row.extend([0; 2]);
    let mut table = CoverageTable::empty();
    table.push_row(4, 10, &row);
    table.push_row(6, 10, &row[3..]);
    let x = |i: usize| 10 + i32::try_from(i).expect("short row");
    for (i, &c) in row.iter().enumerate() {
        assert_eq!(table.coverage(x(i), 4), c, "pixel {i} of row 4");
        assert_eq!(table.coverage(x(i), 5), 0, "pixel {i} of row 5");
    }
    for (i, &c) in row[3..].iter().enumerate() {
        assert_eq!(table.coverage(x(i), 6), c, "pixel {i} of row 6");
    }
    let row4 = [
        [13, 52, -1],
        [53, 55, 0],
        [73, 77, -1],
        [78, 110, 3],
        [111, 111, -1],
    ];
    assert_eq!(&table.span_triples()[..5], &row4);
    assert_eq!(table.row_starts(), &[0, 5, 5, 10]);
    assert_eq!(table.bytes().len(), 2 * (3 + 33));
}

/// The cell walk written pixel by pixel: every row and every cell tests
/// whether the segment's end lies in it, and every cell goes through
/// [`AreaRaster::deposit`].
mod cell_by_cell {
    use super::{AreaRaster, Dda, ONE, SUBPIXEL_BITS};

    pub(super) fn walk(r: &mut AreaRaster, x1: i64, y1: i64, x2: i64, y2: i64) {
        if y1 == y2 {
            return;
        }
        let (sign, (xa, ya), (xb, yb)) = if y1 < y2 {
            (1, (x1, y1), (x2, y2))
        } else {
            (-1, (x2, y2), (x1, y1))
        };
        let h = i64::from(r.height);
        if yb <= 0 || ya >= h * ONE {
            return;
        }
        let first_row = (ya >> SUBPIXEL_BITS).max(0);
        let last_row = ((yb - 1) >> SUBPIXEL_BITS).min(h - 1);
        let (dx, dy) = (xb - xa, yb - ya);
        let mut boundary = Dda::new(xa, (first_row * ONE - ya, dx), dy, ONE * dx);
        for row in first_row..=last_row {
            let row_top = row * ONE;
            let top = if ya >= row_top {
                (xa, ya - row_top)
            } else {
                (boundary.value(), 0)
            };
            boundary.advance();
            let bottom = if yb <= row_top + ONE {
                (xb, yb - row_top)
            } else {
                (boundary.value(), ONE)
            };
            if top.0 <= bottom.0 {
                hline(r, row, top, bottom, sign);
            } else {
                hline(r, row, bottom, top, -sign);
            }
        }
    }

    fn hline(r: &mut AreaRaster, ey: i64, (xl, yl): (i64, i64), (xr, yr): (i64, i64), sign: i64) {
        if yl == yr {
            return;
        }
        if xl == xr {
            let ex = xl >> SUBPIXEL_BITS;
            let cover = sign * (yr - yl);
            if ex < 0 {
                r.deposit(0, ey, cover, 0);
            } else {
                r.deposit(ex, ey, cover, cover * 2 * (xl - ex * ONE));
            }
            return;
        }
        let first_cell = xl >> SUBPIXEL_BITS;
        let last_cell = ((xr - 1) >> SUBPIXEL_BITS).min(i64::from(r.width) - 1);
        let (dx, dy) = (xr - xl, yr - yl);
        let start = first_cell.max(0);
        let mut boundary = Dda::new(yl, (start * ONE - xl, dy), dx, ONE * dy);
        if first_cell < 0 {
            let y0 = if xr <= 0 { yr } else { boundary.value() };
            r.deposit(0, ey, sign * (y0 - yl), 0);
        }
        for cell in start..=last_cell {
            let cell_left = cell * ONE;
            let (x_in, y_in) = if xl >= cell_left {
                (xl, yl)
            } else {
                (cell_left, boundary.value())
            };
            boundary.advance();
            let (x_out, y_out) = if xr <= cell_left + ONE {
                (xr, yr)
            } else {
                (cell_left + ONE, boundary.value())
            };
            let cover = sign * (y_out - y_in);
            r.deposit(cell, ey, cover, cover * (x_in + x_out - 2 * cell_left));
        }
    }
}

/// The deposits of the walk equal, cell for cell and in order, those of the
/// pixel-by-pixel walk, over random closed polygons in windows that cut
/// them on every side, with endpoints both on and off the pixel grid.
#[test]
fn the_cell_walk_deposits_as_the_pixel_by_pixel_walk() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = |range: i64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        i64::try_from(state % u64::try_from(range).unwrap()).unwrap()
    };
    let cells = |r: &AreaRaster| -> Vec<[i32; 4]> {
        r.cells
            .iter()
            .map(|c| [c.x, c.y, c.cover, c.area])
            .collect()
    };
    for trial in 0..20_000 {
        // Coordinates in fixed point over a 40-pixel square, snapped to the
        // pixel grid on some trials so that ends fall on cell sides.
        let snap = trial % 3 == 0;
        let n = 3 + usize::try_from(next(6)).unwrap();
        let poly: Vec<[i64; 2]> = (0..n)
            .map(|_| {
                let v = [next(40 * ONE) - 4 * ONE, next(40 * ONE) - 4 * ONE];
                if snap { v.map(|c| c & !(ONE - 1)) } else { v }
            })
            .collect();
        let window =
            [next(12), next(12), 12 + next(24), 12 + next(24)].map(|v| i32::try_from(v).unwrap());
        let mut fast = AreaRaster::new(window[0], window[1], window[2], window[3]);
        let mut reference = AreaRaster::new(window[0], window[1], window[2], window[3]);
        let origin = [i64::from(window[0]) * ONE, i64::from(window[1]) * ONE];
        for (i, a) in poly.iter().enumerate() {
            let b = poly[(i + 1) % n];
            fast.add_fixed(a[0], a[1], b[0], b[1]);
            cell_by_cell::walk(
                &mut reference,
                a[0] - origin[0],
                a[1] - origin[1],
                b[0] - origin[0],
                b[1] - origin[1],
            );
        }
        assert_eq!(
            cells(&fast),
            cells(&reference),
            "trial {trial}: {poly:?} in {window:?}"
        );
    }
}

/// A rasteriser made after another was dropped on the thread, reusing its
/// vectors, gives the coverage a fresh one gives, whatever the first held.
#[test]
fn a_rasteriser_reusing_vectors_matches_a_fresh_one() {
    let shape = [(1.3, 0.7), (9.6, 2.2), (4.1, 8.9)];
    let want = render(&[&shape], false, 12, 10);
    let mut first = AreaRaster::new(0, 0, 40, 40);
    for (i, &(x0, y0)) in rect(0.5, 0.5, 39.5, 39.5).iter().enumerate() {
        let (x1, y1) = rect(0.5, 0.5, 39.5, 39.5)[(i + 1) % 4];
        first.add_line(x0, y0, x1, y1);
    }
    // Dropped with deposits not consumed and with sorted rows.
    drop(first);
    assert_eq!(render(&[&shape], false, 12, 10), want);
    let mut second = AreaRaster::new(0, 0, 40, 40);
    second.add_line(0.0, 0.0, 30.0, 40.0);
    second.add_line(30.0, 40.0, 0.0, 0.0);
    second.rows(false, |_, _, _| {});
    drop(second);
    assert_eq!(
        render(&[&shape], true, 12, 10),
        render(&[&shape], false, 12, 10)
    );
    assert_eq!(render(&[&shape], false, 12, 10), want);
}
