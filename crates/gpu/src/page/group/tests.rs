//! Transparency groups: their records, and the host model against the
//! CPU's groups.

use color::{Pixel, Rgb8, Rgb16, Sample, SampleDepth};
use raster::transparency::{Backdrop, GroupParams, begin_group, paint_group};
use raster::{Bitmap, Clip, FillRule, FillShape, PipeSrc, PipeState};

use super::GroupMask;
use crate::page::blend::tests::cpu_mode;
use crate::page::image::DIRECT;
use crate::page::reference::render_page;
use crate::page::test_support::{
    IDENTITY, Rng, Scene, affine_tables, binned_bytes, groups_over_tiles, groups_over_tiles_scene,
    page_plane, paper_bitmap, push_page_square, push_random_grouped, push_scene, random_path,
    random_plane, widened,
};
use crate::page::{
    BlendMode, ImageDraw, ImageLayout, ImageMask, PAGE_GROUP_DEPTH, PAGE_TILE, PageCmd,
    PageCommands, PageCommandsError, PixelBounds, SampleMap, Samples,
};

/// One opaque pixel run at the page's origin.
fn push_run(page: &mut PageCommands) {
    page.push_opaque_runs(&mut [(0, 0, 3)], [1, 2, 3])
        .expect("runs");
}

#[test]
fn groups_stamp_the_commands_pushed_inside_them() {
    let mut page = PageCommands::new(40, 40, SampleDepth::Eight, [255; 3]);
    let mut depths = vec![page.group_depth()];
    push_run(&mut page);
    page.begin_group(128, None).expect("group");
    depths.push(page.group_depth());
    push_run(&mut page);
    page.begin_group(255, None).expect("nested group");
    depths.push(page.group_depth());
    push_run(&mut page);
    page.end_group();
    depths.push(page.group_depth());
    push_run(&mut page);
    page.end_group();
    depths.push(page.group_depth());
    push_run(&mut page);
    page.end_group();
    assert_eq!(depths, [0, 1, 2, 1, 0]);
    assert_eq!(page.group_depth(), 0, "ending no group does nothing");
    let stamps: Vec<u32> = page.cmds().iter().map(|c| c.group).collect();
    let (g1, g2) = (stamps[1], stamps[2]);
    assert_eq!(stamps, [0, g1, g2, g1, 0]);
    assert!(g1 != 0 && g2 != 0 && g1 != g2);
    let outer = page.group_record(g1 - 1);
    assert_eq!(
        (outer.parent, outer.depth, outer.a_input, outer.plane),
        (0, 1, 128, 0)
    );
    let inner = page.group_record(g2 - 1);
    assert_eq!(
        (inner.parent, inner.depth, inner.a_input, inner.plane),
        (g1, 2, 255, 0)
    );
    assert!(inner.rect.x1 < inner.rect.x0, "no mask: an empty rectangle");
    assert_eq!(page.bytes(), binned_bytes(&page));
}

#[test]
fn a_fifth_level_and_a_mask_inside_a_group_are_errors() {
    let unchanged = |page: &PageCommands, f: &dyn Fn(&mut PageCommands) -> PageCommandsError| {
        let mut p = page.clone();
        let e = f(&mut p);
        assert_eq!(
            (p.bytes(), p.len(), p.group_depth(), p.cmds().len()),
            (
                page.bytes(),
                page.len(),
                page.group_depth(),
                page.cmds().len()
            ),
            "{e}"
        );
        push_run(&mut p);
        let mut q = page.clone();
        push_run(&mut q);
        assert_eq!(p.cmds(), q.cmds(), "{e}: the stamps are unchanged");
        e
    };
    let rect = PixelBounds {
        x0: 0,
        y0: 0,
        x1: 9,
        y1: 9,
    };
    let mut page = PageCommands::new(10, 10, SampleDepth::Eight, [255; 3]);
    let plane = page_plane(&mut page, &[7; 100]);
    let mask = GroupMask { plane, rect };

    let mut deep = page.clone();
    for _ in 0..PAGE_GROUP_DEPTH {
        deep.begin_group(255, None).expect("group");
    }
    let e = unchanged(&deep, &|p| p.begin_group(255, None).expect_err("fifth"));
    assert_eq!(e, PageCommandsError::GroupDepth);
    assert!(std::error::Error::source(&e).is_none());

    let mut grouped = page.clone();
    grouped.begin_group(255, None).expect("group");
    let e = unchanged(&grouped, &|p| {
        p.begin_group(255, Some(mask))
            .expect_err("masked in a group")
    });
    assert_eq!(e, PageCommandsError::Unnestable);
    assert!(std::error::Error::source(&e).is_none());
    let e = unchanged(&grouped, &|p| {
        p.begin_object(plane, rect).expect_err("object in a group")
    });
    assert_eq!(e, PageCommandsError::Unnestable);

    let mut object = page.clone();
    object.begin_object(plane, rect).expect("object");
    let e = unchanged(&object, &|p| {
        p.begin_group(255, None).expect_err("group in an object")
    });
    assert_eq!(e, PageCommandsError::Unnestable);

    page.begin_group(255, Some(mask))
        .expect("a masked group on the page");
    let open = page.modifiers.group.expect("open");
    let record = page.group_record(open);
    assert_eq!((record.plane, record.rect), (plane.word + 1, rect));
    let narrow = PixelBounds { x0: 2, ..rect };
    let bytes = page.bytes();
    page.set_group_mask_rect(Some(narrow));
    assert_eq!(page.group_record(open).rect, narrow);
    page.set_group_mask_rect(None);
    let record = page.group_record(open);
    assert!(record.rect.x1 < record.rect.x0 && record.plane == plane.word + 1);
    assert_eq!(page.bytes(), bytes);
    page.end_group();
    page.set_group_mask_rect(Some(rect));
    assert_eq!(page.group_record(open), record, "no group is open");
    page.begin_group(255, None).expect("an unmasked group");
    let unmasked = page.group_record(page.modifiers.group.expect("open"));
    page.set_group_mask_rect(Some(rect));
    assert_eq!(
        page.group_record(page.modifiers.group.expect("open")),
        unmasked,
        "a group without a mask takes no rectangle"
    );
}

#[test]
fn an_opaque_outline_in_a_group_hides_no_item() {
    let depth = SampleDepth::Eight;
    let tile = PAGE_TILE.cast_signed();
    let mut page = PageCommands::new(3 * PAGE_TILE, 2 * PAGE_TILE, depth, [255; 3]);
    let mut runs: Vec<(i32, i32, i32)> = (0..2 * tile).map(|y| (y, 0, 3 * tile - 1)).collect();
    page.push_opaque_runs(&mut runs, [10, 20, 30])
        .expect("runs");
    page.begin_group(depth.max_sample(), None).expect("group");
    push_page_square(&mut page, [0, 0, 255]);
    page.end_group();
    let bins = page.bin().expect("bin");
    for t in 0..6 {
        assert_eq!(bins.offsets[t + 1] - bins.offsets[t], 2, "tile {t}");
    }
    assert_eq!(page.bytes(), binned_bytes(&page));
}

#[test]
fn an_image_in_a_group_is_not_direct() {
    let mut page = PageCommands::new(4, 4, SampleDepth::Eight, [255; 3]);
    let (cols, rows) = affine_tables((0, 0, 4, 4), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let samples = page
        .add_samples(Samples::Eight(&[9; 16]), 4, 4, 1)
        .expect("samples");
    let draw = ImageDraw {
        samples,
        layout: ImageLayout::Gray,
        map: SampleMap {
            x0: 0,
            y0: 0,
            x1: 4,
            y1: 4,
            cols: &cols,
            rows: &rows,
            filter_x: false,
            filter_y: false,
        },
        mask: ImageMask::None,
        bounds: PixelBounds {
            x0: 0,
            y0: 0,
            x1: 3,
            y1: 3,
        },
        colour: [0; 3],
        a_input: 255,
        direct: true,
    };
    page.push_image(&draw).expect("image");
    page.begin_group(255, None).expect("group");
    page.push_image(&draw).expect("image in a group");
    page.end_group();
    let direct: Vec<bool> = page.cmds().iter().map(|c| c.flags & DIRECT != 0).collect();
    assert_eq!(direct, [true, false]);
}

#[test]
fn a_command_is_sixty_four_bytes() {
    assert_eq!(size_of::<PageCmd>(), 64);
}

/// Paint `scene` on `target` as the CPU does: fills and runs through the
/// pipe, each group on a transparent bitmap of the target's size that
/// composites into the target when it ends.  `backdrop` is the backdrop
/// of the group `target` holds, for a group that is not isolated; a paint
/// under a blend mode other than `Normal` reads it.
fn cpu_scene<P: Pixel>(
    target: &mut Bitmap<P>,
    clip: &Clip,
    scene: &[Scene],
    backdrop: Option<&Backdrop<P::Sample>>,
) {
    use raster::types::BlendMode as Cpu;
    let (width, height) = (target.width, target.height);
    let last = |v: u32| i32::try_from(v).unwrap() - 1;
    let colour = |rgb: &[u16; 3]| rgb.map(|v| P::Sample::from_signed(i64::from(v)));
    let max = u16::try_from(P::Sample::MAX.signed()).unwrap();
    let pipe = |alpha: u16, mode: Cpu| PipeState {
        blend_mode: mode,
        a_input: P::Sample::from_signed(i64::from(alpha)),
        backdrop: backdrop
            .filter(|_| mode != Cpu::Normal)
            .map(Backdrop::as_pipe_backdrop),
        overprint: None,
        gray: None,
    };
    let mut mode = Cpu::Normal;
    for step in scene {
        let (alpha, blend, isolated, inner) = match step {
            Scene::Mode(m) => {
                mode = cpu_mode(*m);
                continue;
            }
            Scene::Fill(path, even_odd, rgb, alpha) => {
                let rule = if *even_odd {
                    FillRule::EvenOdd
                } else {
                    FillRule::NonZero
                };
                raster::fill(
                    target,
                    clip,
                    &FillShape {
                        path,
                        matrix: &IDENTITY,
                        flatness: 0.1,
                        antialias: true,
                        rule,
                    },
                    &pipe(*alpha, mode),
                    &PipeSrc::Solid(&colour(rgb)),
                );
                continue;
            }
            Scene::Runs { rows, cols, rgb } => {
                let src = colour(rgb);
                for y in rows.0..=rows.1 {
                    raster::pipe::render_bitmap_span::<P>(
                        target,
                        &pipe(max, mode),
                        &PipeSrc::Solid(&src),
                        None,
                        cols.0,
                        cols.1,
                        y,
                    );
                }
                continue;
            }
            Scene::Square(rgb) => {
                let src = colour(rgb);
                for y in 0..=last(height) {
                    raster::pipe::render_bitmap_span::<P>(
                        target,
                        &pipe(max, mode),
                        &PipeSrc::Solid(&src),
                        None,
                        0,
                        last(width),
                        y,
                    );
                }
                continue;
            }
            Scene::PageGroup(inner) => {
                let mut group = Bitmap::<P>::new(width, height, 1, true);
                cpu_scene(&mut group, clip, inner, None);
                onto_paper(target, &group);
                continue;
            }
            Scene::Group(alpha, inner) => (*alpha, BlendMode::Normal, true, inner),
            Scene::GroupUnder(alpha, blend, isolated, inner) => (*alpha, *blend, *isolated, inner),
        };
        let params = GroupParams {
            x_min: 0,
            y_min: 0,
            x_max: last(width),
            y_max: last(height),
            isolated,
        };
        let own = (!isolated).then(|| Backdrop::copy(target, backdrop, (0, 0, width, height)));
        let mut group = begin_group::<P>(target, clip, params, Bitmap::new(width, height, 1, true));
        cpu_scene(&mut group.bitmap, clip, inner, own.as_ref());
        let _ = paint_group::<P>(target, group, &pipe(alpha, cpu_mode(blend)));
    }
}

/// Composite `group`, a page group's bitmap, onto `paper`, a bitmap of
/// the paper: `(c · a + w · (M − a)) / M` at each painted pixel, the
/// quotient truncated.
fn onto_paper<P: Pixel>(paper: &mut Bitmap<P>, group: &Bitmap<P>) {
    let max = P::Sample::MAX.signed();
    let alpha = group.alpha_plane().expect("a group bitmap").to_vec();
    let width = group.width as usize;
    for y in 0..group.height {
        let row = group.row_samples(y).to_vec();
        let out = paper.row_samples_mut(y);
        for x in 0..width {
            let a = alpha[y as usize * width + x].signed();
            if a == 0 {
                continue;
            }
            for k in 0..3 {
                let (c, w) = (row[x * 3 + k].signed(), out[x * 3 + k].signed());
                out[x * 3 + k] = P::Sample::from_signed((c * a + w * (max - a)) / max);
            }
        }
    }
}

/// `scene` over `paper` as the CPU renders it at `depth`, samples widened
/// to 16 bits.
fn cpu_render(
    depth: SampleDepth,
    (width, height): (u32, u32),
    paper: [u16; 3],
    scene: &[Scene],
) -> Vec<u16> {
    let clip = Clip::new(0.0, 0.0, f64::from(width), f64::from(height), true);
    match depth {
        SampleDepth::Eight => {
            let mut bitmap = paper_bitmap::<Rgb8>(width, height, paper);
            cpu_scene(&mut bitmap, &clip, scene, None);
            widened(&bitmap)
        }
        SampleDepth::Sixteen => {
            let mut bitmap = paper_bitmap::<Rgb16>(width, height, paper);
            cpu_scene(&mut bitmap, &clip, scene, None);
            widened(&bitmap)
        }
    }
}

/// The host model of `scene` over `paper`, as outlines and as tables,
/// against the CPU's render of it.
fn assert_scene_is_the_cpus(
    depth: SampleDepth,
    size: (u32, u32),
    paper: [u16; 3],
    scene: &[Scene],
    what: &str,
) {
    let want = cpu_render(depth, size, paper, scene);
    for tables in [true, false] {
        let mut page = PageCommands::new(size.0, size.1, depth, paper);
        push_scene(&mut page, scene, tables);
        assert_eq!(page.bytes(), binned_bytes(&page));
        let got = render_page(&page).expect("host model");
        if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
            panic!(
                "{what}, {}-bit, tables {tables}: pixel ({}, {}) sample {} is {} in the model, \
                 {} on the CPU",
                depth.bits(),
                i / 3 % size.0 as usize,
                i / 3 / size.0 as usize,
                i % 3,
                got[i],
                want[i]
            );
        }
    }
}

/// A random alpha: the ends, the middle, or any.
fn random_alpha(rng: &mut Rng, max: u16) -> u16 {
    [max, max, max / 2 + 1, 1, 0, max - 1, rng.sample(max)][usize::try_from(rng.below(7)).unwrap()]
}

/// `n` random fills of a `width × height` page.
fn random_fills(rng: &mut Rng, (width, height): (u32, u32), max: u16, n: usize) -> Vec<Scene> {
    (0..n)
        .map(|_| {
            Scene::Fill(
                random_path(rng, width, height),
                rng.below(2) == 0,
                [0; 3].map(|_| rng.sample(max)),
                random_alpha(rng, max),
            )
        })
        .collect()
}

/// Fills, then a group of fills around `levels - 1` more groups nested in
/// it, then fills.
fn nested_scene(rng: &mut Rng, size: (u32, u32), max: u16, levels: usize) -> Vec<Scene> {
    let mut scene = random_fills(rng, size, max, 2);
    if levels > 0 {
        let mut inner = random_fills(rng, size, max, 2);
        inner.extend(nested_scene(rng, size, max, levels - 1));
        scene.push(Scene::Group(random_alpha(rng, max), inner));
        scene.extend(random_fills(rng, size, max, 2));
    }
    scene
}

const DEPTHS: [SampleDepth; 2] = [SampleDepth::Eight, SampleDepth::Sixteen];

#[test]
fn a_group_composites_as_the_cpu_group_at_8_and_16_bits() {
    let mut rng = Rng(0x6209_AB1E);
    let size = (53, 37);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for round in 0..12 {
            let paper = [0; 3].map(|_| rng.sample(max));
            let mut scene = random_fills(&mut rng, size, max, 1);
            scene.push(Scene::Group(
                random_alpha(&mut rng, max),
                random_fills(&mut rng, size, max, 3),
            ));
            scene.extend(random_fills(&mut rng, size, max, 1));
            assert_scene_is_the_cpus(depth, size, paper, &scene, &format!("round {round}"));
        }
    }
}

#[test]
fn nested_groups_composite_as_the_cpu_groups() {
    let mut rng = Rng(0x4E57_ED00);
    let size = (53, 37);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for levels in [2, PAGE_GROUP_DEPTH] {
            for round in 0..6 {
                let paper = [0; 3].map(|_| rng.sample(max));
                let scene = nested_scene(&mut rng, size, max, levels);
                let what = format!("{levels} levels, round {round}");
                assert_scene_is_the_cpus(depth, size, paper, &scene, &what);
            }
        }
    }
}

#[test]
fn group_alphas_at_the_ends_are_exact() {
    let mut rng = Rng(0xE2D5_0A1F);
    let size = (40, 30);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for alpha in [0, 1, max - 1, max] {
            let paper = [0; 3].map(|_| rng.sample(max));
            let fill = Scene::Fill(
                random_path(&mut rng, size.0, size.1),
                false,
                [0; 3].map(|_| rng.sample(max)),
                max,
            );
            let scene = [Scene::Group(alpha, vec![fill])];
            assert_scene_is_the_cpus(depth, size, paper, &scene, &format!("alpha {alpha}"));
        }
    }
}

/// `x / M` rounded to nearest, for an independent statement of the blend.
fn rounded(x: u64, max: u64) -> u64 {
    (2 * x + max) / (2 * max)
}

#[test]
fn a_masked_group_blends_back_by_its_mask() {
    let mut rng = Rng(0x3A5C_ED62);
    let size = (53u32, 37u32);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for round in 0..8 {
            let paper = [0; 3].map(|_| rng.sample(max));
            let values = random_plane(&mut rng, size.0, size.1, depth);
            let rect = PixelBounds {
                x0: rng.below(20) - 3,
                y0: rng.below(15) - 3,
                x1: 20 + rng.below(40),
                y1: 15 + rng.below(30),
            };
            let before = random_fills(&mut rng, size, max, 2);
            let inside = random_fills(&mut rng, size, max, 3);
            let alpha = random_alpha(&mut rng, max);
            // The page with the group under the mask, under none, and
            // without the group's content.
            let build = |masked: bool, content: bool| {
                let mut page = PageCommands::new(size.0, size.1, depth, paper);
                let plane = page_plane(&mut page, &values);
                push_scene(&mut page, &before, false);
                let mask = masked.then_some(GroupMask { plane, rect });
                page.begin_group(alpha, mask).expect("group");
                if content {
                    push_scene(&mut page, &inside, false);
                }
                page.end_group();
                assert_eq!(page.bytes(), binned_bytes(&page));
                render_page(&page).expect("host model")
            };
            let (got, composited, prior) =
                (build(true, true), build(false, true), build(false, false));
            for (i, &g) in got.iter().enumerate() {
                let (x, y) = (
                    i32::try_from(i / 3 % size.0 as usize).unwrap(),
                    i32::try_from(i / 3 / size.0 as usize).unwrap(),
                );
                let (painted, before) = (u64::from(composited[i]), u64::from(prior[i]));
                let m = u64::from(values[i / 3]);
                let masked = (rect.x0..=rect.x1).contains(&x) && (rect.y0..=rect.y1).contains(&y);
                let want = if masked {
                    rounded(painted * m + before * (u64::from(max) - m), u64::from(max))
                } else {
                    painted
                };
                assert_eq!(
                    u64::from(g),
                    want,
                    "{}-bit round {round}: ({x}, {y}) m {m}",
                    depth.bits()
                );
            }
        }
    }
}

#[test]
fn groups_over_tiles_match_the_cpu() {
    for depth in DEPTHS {
        let (paper, scene) = groups_over_tiles_scene(depth);
        let page = groups_over_tiles(depth);
        let size = (page.width(), page.height());
        assert_eq!(
            render_page(&page).expect("host model"),
            cpu_render(depth, size, paper, &scene),
            "{}-bit",
            depth.bits()
        );
        assert_eq!(page.bytes(), binned_bytes(&page));
    }
}

#[test]
fn the_model_counts_group_bytes() {
    let mut rng = Rng(0xB17E_C0DE);
    for round in 0..20 {
        let depth = DEPTHS[round % 2];
        let paper = [0; 3].map(|_| rng.sample(depth.max_sample()));
        let mut page = PageCommands::new(70, 45, depth, paper);
        push_random_grouped(&mut rng, &mut page, 40, round % 4 < 2);
        assert_eq!(page.group_depth(), 0);
        assert_eq!(page.bytes(), binned_bytes(&page), "round {round}");
        let _ = render_page(&page).expect("host model");
    }
}

mod blends;
