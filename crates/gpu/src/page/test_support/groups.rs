//! Pages of transparency groups for the page raster's tests: random ones,
//! scenes the CPU paints too, and crafted ones.

use color::SampleDepth;

use super::{Rng, polygon, push_fill, push_page_square, random_bounds, random_step, step_inputs};
use crate::page::{
    AreaPath, BlendMode, CoverageRows, GroupMask, PAGE_TILE, PageCommands, PageCommandsError,
    PixelBounds,
};

/// Push `n` random steps onto `page`: those of [`push_random_modified`],
/// and transparency groups begun, nested and ended at random alphas, one
/// in three of those begun on the page under a mask; no object begins
/// inside a group and no group inside an object.
pub(crate) fn push_random_grouped(rng: &mut Rng, page: &mut PageCommands, n: usize, tables: bool) {
    push_random_steps(rng, page, n, tables, false);
}

/// [`push_random_grouped`] with the blend mode of the commands and of
/// each group's composite set at random, groups isolated or not at
/// random, and, when `page_group`, every step inside the page group.
pub(crate) fn push_random_blended(
    rng: &mut Rng,
    page: &mut PageCommands,
    n: usize,
    tables: bool,
    page_group: bool,
) {
    if page_group {
        page.begin_page_group().expect("page group");
    }
    push_random_steps(rng, page, n, tables, true);
}

/// A random blend mode, `Normal` one time in four.
fn random_mode(rng: &mut Rng) -> BlendMode {
    if rng.below(4) == 0 {
        BlendMode::Normal
    } else {
        BlendMode::ALL[usize::try_from(rng.below(16)).unwrap()]
    }
}

/// The steps of [`push_random_grouped`], under random blend modes when
/// `blends`.
fn push_random_steps(rng: &mut Rng, page: &mut PageCommands, n: usize, tables: bool, blends: bool) {
    let (width, height) = (page.width(), page.height());
    let max = page.depth().max_sample();
    let inputs = step_inputs(rng, page);
    for _ in 0..n {
        let alpha =
            [max, max, max / 2 + 1, 1, rng.sample(max)][usize::try_from(rng.below(5)).unwrap()];
        let rgb = [0; 3].map(|_| rng.sample(max));
        if blends && rng.below(3) == 0 {
            page.set_blend(random_mode(rng));
        }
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
                let (mode, isolated) = if blends {
                    (random_mode(rng), rng.below(2) == 0)
                } else {
                    (BlendMode::Normal, true)
                };
                match page.begin_group_under(a_input, mask, mode, isolated) {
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
    page.set_blend(BlendMode::Normal);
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
    /// The blend mode of the steps after it in its list.
    Mode(BlendMode),
    /// A transparency group composited at an alpha under a blend mode,
    /// isolated or not.
    GroupUnder(u16, BlendMode, bool, Vec<Self>),
    /// The page group.
    PageGroup(Vec<Self>),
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
    let mut mode = BlendMode::Normal;
    // A group's steps start under `Normal`.
    let push_group = |page: &mut PageCommands, inner: &[Scene], mode: BlendMode| {
        page.set_blend(BlendMode::Normal);
        push_scene(page, inner, tables);
        page.end_group();
        page.set_blend(mode);
    };
    page.set_blend(mode);
    for step in scene {
        match step {
            Scene::Mode(m) => {
                mode = *m;
                page.set_blend(mode);
            }
            Scene::GroupUnder(alpha, blend, isolated, inner) => {
                page.begin_group_under(*alpha, None, *blend, *isolated)
                    .expect("begin group");
                push_group(page, inner, mode);
            }
            Scene::PageGroup(inner) => {
                page.begin_page_group().expect("begin page group");
                push_group(page, inner, mode);
            }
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
                push_group(page, inner, mode);
            }
        }
    }
    page.set_blend(BlendMode::Normal);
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

/// A 64 × 64 page of `depth` sweeping the blend mode `mode` over a grid
/// of source and backdrop samples, `v` stepping through the values of
/// [`alpha_division_sweep`]: over the page, column `x` is painted a
/// colour of `v(x)` and row `y` then blends a colour of `v(y)` under
/// `mode`; then a group that is not isolated, composited under `mode` at
/// half alpha, holds the same columns and rows at alphas of `v`, and in
/// it an isolated group composited under `mode` holds them again.  With
/// `outline`, a page-covering outline at alpha 1 comes first, so the
/// page takes the outline kernel; with `page_group`, every command is
/// inside the page group.
pub(crate) fn blend_sweep(
    depth: SampleDepth,
    mode: BlendMode,
    outline: bool,
    page_group: bool,
) -> PageCommands {
    const SIDE: i32 = 64;
    let max = depth.max_sample();
    let values: Vec<u16> = [0, 1, 2, max / 2, max / 2 + 1, max - 1, max]
        .into_iter()
        .chain((1..=57).map(|k| u16::try_from(u32::from(max) * k / 58).unwrap()))
        .collect();
    let v = |i: i32| values[usize::try_from(i.rem_euclid(SIDE)).unwrap()];
    let side = SIDE.cast_unsigned();
    let mut page = PageCommands::new(side, side, depth, [max; 3]);
    if page_group {
        page.begin_page_group().expect("page group");
    }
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
    let row_starts: Vec<u32> = (0..=side).collect();
    // Column `x` in `rgb` at `alpha`.
    let column = |page: &mut PageCommands, x: i32, rgb: [u16; 3], alpha: u16| {
        let spans = vec![[x, x, -1]; row_starts.len() - 1];
        let rows = CoverageRows {
            y_min: 0,
            row_starts: &row_starts,
            spans: &spans,
            bytes: &[],
        };
        let bounds = PixelBounds {
            x0: x,
            y0: 0,
            x1: x,
            y1: SIDE - 1,
        };
        page.push_coverage(rows, bounds, rgb, alpha)
            .expect("push column");
    };
    // Row `y` in `rgb` at `alpha`.
    let row = |page: &mut PageCommands, y: i32, rgb: [u16; 3], alpha: u16| {
        let rows = CoverageRows {
            y_min: y,
            row_starts: &[0, 1],
            spans: &[[0, SIDE - 1, -1]],
            bytes: &[],
        };
        let bounds = PixelBounds {
            x0: 0,
            y0: y,
            x1: SIDE - 1,
            y1: y,
        };
        page.push_coverage(rows, bounds, rgb, alpha)
            .expect("push row");
    };
    // The grid: columns under `Normal` at the alphas `v(x + shift)`, or
    // opaque without a shift, then rows under `mode` likewise.
    let grid = |page: &mut PageCommands, shift: Option<i32>| {
        let alpha = |i: i32| shift.map_or(max, |s| v(3 * i + s));
        page.set_blend(BlendMode::Normal);
        for x in 0..SIDE {
            column(page, x, [v(x), v(63 - x), v(7 * x + 3)], alpha(x));
        }
        page.set_blend(mode);
        for y in 0..SIDE {
            row(page, y, [v(y), v(5 * y + 1), v(63 - y)], alpha(y + 9));
        }
        page.set_blend(BlendMode::Normal);
    };
    grid(&mut page, None);
    page.begin_group_under(max / 2 + 1, None, mode, false)
        .expect("group");
    grid(&mut page, Some(17));
    page.begin_group_under(max - 1, None, mode, true)
        .expect("nested group");
    grid(&mut page, Some(5));
    grid(&mut page, None);
    page.end_group();
    page.end_group();
    page.end_group();
    page
}
