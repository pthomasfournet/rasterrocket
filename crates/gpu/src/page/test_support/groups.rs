//! Pages of transparency groups for the page raster's tests: random ones,
//! scenes the CPU paints too, and crafted ones.

use color::SampleDepth;

use super::{Rng, polygon, push_fill, push_page_square, random_bounds, random_step, step_inputs};
use crate::page::{
    AreaPath, CoverageRows, GroupMask, PAGE_TILE, PageCommands, PageCommandsError, PixelBounds,
};

/// Push `n` random steps onto `page`: those of [`push_random_modified`],
/// and transparency groups begun, nested and ended at random alphas, one
/// in three of those begun on the page under a mask; no object begins
/// inside a group and no group inside an object.
pub(crate) fn push_random_grouped(rng: &mut Rng, page: &mut PageCommands, n: usize, tables: bool) {
    let (width, height) = (page.width(), page.height());
    let max = page.depth().max_sample();
    let inputs = step_inputs(rng, page);
    for _ in 0..n {
        let alpha =
            [max, max, max / 2 + 1, 1, rng.sample(max)][usize::try_from(rng.below(5)).unwrap()];
        let rgb = [0; 3].map(|_| rng.sample(max));
        match rng.below(14) {
            1 if page.group_depth() > 0 => {}
            10 | 11 => {
                page.end_object();
                let a_input = [0, 1, max / 2 + 1, max, rng.sample(max)]
                    [usize::try_from(rng.below(5)).unwrap()];
                let mask = (page.group_depth() == 0 && rng.below(3) == 0).then(|| GroupMask {
                    plane: inputs.planes[usize::try_from(rng.below(2)).unwrap()],
                    rect: random_bounds(rng, width, height),
                });
                match page.begin_group(a_input, mask) {
                    Ok(()) | Err(PageCommandsError::GroupDepth) => {}
                    Err(e) => panic!("begin group: {e}"),
                }
            }
            12 | 13 => page.end_group(),
            choice => random_step(rng, page, &inputs, (rgb, alpha), choice, tables),
        }
    }
    page.end_object();
    while page.group_depth() > 0 {
        page.end_group();
    }
}

/// A step of a scene the CPU paints on bitmaps and a page holds as
/// commands.
pub(crate) enum Scene {
    /// The antialiased fill of a path, even-odd or non-zero, in a colour
    /// at an alpha.
    Fill(raster::Path, bool, [u16; 3], u16),
    /// Opaque runs over the columns `cols` of the rows `rows`, inclusive.
    Runs {
        rows: (i32, i32),
        cols: (i32, i32),
        rgb: [u16; 3],
    },
    /// An opaque outline covering every pixel of the page.
    Square([u16; 3]),
    /// A transparency group composited at an alpha.
    Group(u16, Vec<Self>),
}

/// Push `scene` onto `page`, its fills as outlines, or as tables when
/// `tables`.
pub(crate) fn push_scene(page: &mut PageCommands, scene: &[Scene], tables: bool) {
    let rect = raster::Clip::new(
        0.0,
        0.0,
        f64::from(page.width()),
        f64::from(page.height()),
        true,
    );
    for step in scene {
        match step {
            Scene::Fill(path, even_odd, rgb, alpha) => {
                push_fill(page, (path, *even_odd), &rect, (*rgb, *alpha), tables);
            }
            Scene::Runs { rows, cols, rgb } => {
                let mut runs: Vec<_> = (rows.0..=rows.1).map(|y| (y, cols.0, cols.1)).collect();
                page.push_opaque_runs(&mut runs, *rgb).expect("runs");
            }
            Scene::Square(rgb) => push_page_square(page, *rgb),
            Scene::Group(alpha, inner) => {
                page.begin_group(*alpha, None).expect("begin group");
                push_scene(page, inner, tables);
                page.end_group();
            }
        }
    }
}

/// The paper and the scene of [`groups_over_tiles`].
pub(crate) fn groups_over_tiles_scene(depth: SampleDepth) -> ([u16; 3], Vec<Scene>) {
    let max = depth.max_sample();
    let scale = |v: u16| v * (max / 255);
    let tile = PAGE_TILE.cast_signed();
    let rows = (0, 2 * tile - 1);
    let runs = |rows: (i32, i32), cols: (i32, i32), rgb: [u16; 3]| Scene::Runs {
        rows,
        cols,
        rgb: rgb.map(scale),
    };
    let scene = vec![
        runs(rows, (4, 3 * tile - 5), [10, 20, 30]),
        Scene::Group(
            max / 2 + 1,
            vec![
                runs(rows, (0, tile - 1), [255, 0, 0]),
                Scene::Group(
                    max / 3,
                    vec![
                        runs((2, tile + 3), (tile, 2 * tile - 1), [0, 255, 0]),
                        Scene::Square([0, 0, 255].map(scale)),
                    ],
                ),
                runs((5, 20), (2 * tile, 3 * tile - 1), [90, 80, 70]),
            ],
        ),
        Scene::Group(
            max,
            vec![runs(
                (tile - 2, tile + 1),
                (tile + 3, 3 * tile - 2),
                [7, 99, 201],
            )],
        ),
        runs((3, 3), (tile, 2 * tile - 1), [1, 2, 3]),
    ];
    ([200, 100, 50].map(scale), scene)
}

/// A page of three by two tiles, its samples of `depth`: an opaque stripe
/// over every tile; a group at half alpha of runs in the left tiles only,
/// a nested group at a third alpha (runs in the middle tiles only, where
/// its parent has no item, then an opaque square covering every tile) and
/// runs in the right tiles only; a sibling group directly after it; then
/// runs in the middle tiles only, after both.
pub(crate) fn groups_over_tiles(depth: SampleDepth) -> PageCommands {
    let (paper, scene) = groups_over_tiles_scene(depth);
    let mut page = PageCommands::new(3 * PAGE_TILE, 2 * PAGE_TILE, depth, paper);
    push_scene(&mut page, &scene, false);
    page
}

/// A 64 × 64 page of `depth` sweeping the group composite's division:
/// inside one group at full alpha, pixel `(x, y)` takes a colour of
/// `v(x)` at alpha `v(y)`, then a colour of `v(y)` at alpha `v(x)`, each
/// channel through its own permutation of the columns or rows, `v`
/// stepping through 0, 1, 2, M/2, M/2 + 1, M − 1, M and 57 evenly spaced
/// samples.  With `outline`, a page-covering outline at alpha 1 comes
/// first, so the page takes the outline kernel.
pub(crate) fn alpha_division_sweep(depth: SampleDepth, outline: bool) -> PageCommands {
    const SIDE: i32 = 64;
    let max = depth.max_sample();
    let values: Vec<u16> = [0, 1, 2, max / 2, max / 2 + 1, max - 1, max]
        .into_iter()
        .chain((1..=57).map(|k| u16::try_from(u32::from(max) * k / 58).unwrap()))
        .collect();
    let v = |i: i32| values[usize::try_from(i.rem_euclid(SIDE)).unwrap()];
    let mut page = PageCommands::new(
        SIDE.cast_unsigned(),
        SIDE.cast_unsigned(),
        depth,
        [max / 3, 0, max],
    );
    if outline {
        page.push_area_path(
            &AreaPath {
                segs: &polygon(&[(0, 0), (64 * 256, 0), (64 * 256, 64 * 256), (0, 64 * 256)]),
                window: PixelBounds {
                    x0: 0,
                    y0: 0,
                    x1: SIDE - 1,
                    y1: SIDE - 1,
                },
                even_odd: false,
                weight: 255,
            },
            [max, max / 2, 0],
            1,
        )
        .expect("outline");
    }
    let pixel = |page: &mut PageCommands, (x, y): (i32, i32), rgb: [u16; 3], alpha: u16| {
        let rows = CoverageRows {
            y_min: y,
            row_starts: &[0, 1],
            spans: &[[x, x, -1]],
            bytes: &[],
        };
        let bounds = PixelBounds {
            x0: x,
            y0: y,
            x1: x,
            y1: y,
        };
        page.push_coverage(rows, bounds, rgb, alpha)
            .expect("push pixel");
    };
    page.begin_group(max, None).expect("begin group");
    for y in 0..SIDE {
        for x in 0..SIDE {
            pixel(&mut page, (x, y), [v(x), v(63 - x), v(7 * x + 3)], v(y));
        }
    }
    for y in 0..SIDE {
        for x in 0..SIDE {
            pixel(&mut page, (x, y), [v(y), v(5 * y + 1), v(63 - y)], v(x));
        }
    }
    page.end_group();
    page
}
