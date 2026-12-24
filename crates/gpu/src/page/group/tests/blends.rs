//! Blend modes, backdrops and the page group in the host model against
//! the CPU's.

use color::SampleDepth;

use super::{DEPTHS, assert_scene_is_the_cpus, random_alpha, random_fills};
use crate::page::reference::render_page;
use crate::page::test_support::{
    Rng, Scene, binned_bytes, blend_sweep, push_random_blended, push_scene,
};
use crate::page::{BlendMode, PAGE_GROUP_DEPTH, PageCommands, PageCommandsError};

/// The blend modes other than `Normal`.
fn modes() -> impl Iterator<Item = BlendMode> {
    BlendMode::ALL.into_iter().skip(1)
}

/// A random mode, `Normal` one time in five.
fn random_mode(rng: &mut Rng) -> BlendMode {
    if rng.below(5) == 0 {
        BlendMode::Normal
    } else {
        BlendMode::ALL[usize::try_from(rng.below(16)).unwrap()]
    }
}

/// `n` random fills, each under a random mode.
fn blended_fills(rng: &mut Rng, size: (u32, u32), max: u16, n: usize) -> Vec<Scene> {
    random_fills(rng, size, max, n)
        .into_iter()
        .flat_map(|fill| [Scene::Mode(random_mode(rng)), fill])
        .collect()
}

/// Blended fills, then a group, isolated or not at random, composited
/// under a random mode, of blended fills around `levels - 1` more groups
/// nested in it, then blended fills.
fn blended_scene(rng: &mut Rng, size: (u32, u32), max: u16, levels: usize) -> Vec<Scene> {
    let mut scene = blended_fills(rng, size, max, 2);
    if levels > 0 {
        let mut inner = blended_fills(rng, size, max, 2);
        inner.extend(blended_scene(rng, size, max, levels - 1));
        scene.push(Scene::GroupUnder(
            random_alpha(rng, max),
            random_mode(rng),
            rng.below(3) == 0,
            inner,
        ));
        scene.extend(blended_fills(rng, size, max, 2));
    }
    scene
}

#[test]
fn a_fill_under_each_mode_blends_as_the_cpus() {
    let mut rng = Rng(0xB1E2_D100);
    let size = (53, 37);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for mode in modes() {
            let paper = [0; 3].map(|_| rng.sample(max));
            let mut scene = random_fills(&mut rng, size, max, 2);
            scene.push(Scene::Mode(mode));
            scene.extend(random_fills(&mut rng, size, max, 3));
            scene.push(Scene::Square([0; 3].map(|_| rng.sample(max))));
            assert_scene_is_the_cpus(depth, size, paper, &scene, &format!("{mode:?}"));
        }
    }
}

#[test]
fn a_group_under_each_mode_blends_as_the_cpus() {
    let mut rng = Rng(0xB1E2_D101);
    let size = (53, 37);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for mode in modes() {
            for isolated in [true, false] {
                let paper = [0; 3].map(|_| rng.sample(max));
                // Fills under the mode inside the group, which composites
                // under it, and inside a group nested in it.
                let mut nested = vec![Scene::Mode(mode)];
                nested.extend(random_fills(&mut rng, size, max, 2));
                let mut inner = random_fills(&mut rng, size, max, 1);
                inner.push(Scene::Mode(mode));
                inner.extend(random_fills(&mut rng, size, max, 2));
                inner.push(Scene::GroupUnder(
                    random_alpha(&mut rng, max),
                    mode,
                    isolated,
                    nested,
                ));
                let mut scene = random_fills(&mut rng, size, max, 2);
                scene.push(Scene::GroupUnder(
                    random_alpha(&mut rng, max),
                    mode,
                    isolated,
                    inner,
                ));
                let what = format!("{mode:?}, isolated {isolated}");
                assert_scene_is_the_cpus(depth, size, paper, &scene, &what);
            }
        }
    }
}

#[test]
fn nested_groups_under_random_modes_blend_as_the_cpus() {
    let mut rng = Rng(0xB1E2_D102);
    let size = (53, 37);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for levels in [1, 2, PAGE_GROUP_DEPTH] {
            for round in 0..10 {
                let paper = [0; 3].map(|_| rng.sample(max));
                let scene = blended_scene(&mut rng, size, max, levels);
                let what = format!("{levels} levels, round {round}");
                assert_scene_is_the_cpus(depth, size, paper, &scene, &what);
            }
        }
    }
}

#[test]
fn a_page_group_composites_onto_the_paper_as_the_cpus() {
    let mut rng = Rng(0xB1E2_D103);
    let size = (53, 37);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for levels in [0, 1, PAGE_GROUP_DEPTH - 1] {
            for round in 0..10 {
                let paper = if round % 2 == 0 {
                    [max; 3]
                } else {
                    [0; 3].map(|_| rng.sample(max))
                };
                let scene = [Scene::PageGroup(blended_scene(&mut rng, size, max, levels))];
                let what = format!("page group, {levels} levels, round {round}");
                assert_scene_is_the_cpus(depth, size, paper, &scene, &what);
            }
        }
    }
}

#[test]
fn blends_stamp_the_commands_and_the_group_records() {
    let mut page = PageCommands::new(40, 40, SampleDepth::Eight, [255; 3]);
    let run = |page: &mut PageCommands| {
        page.push_opaque_runs(&mut [(0, 0, 3)], [1, 2, 3])
            .expect("runs");
    };
    page.begin_page_group().expect("page group");
    run(&mut page);
    page.set_blend(BlendMode::Multiply);
    run(&mut page);
    page.begin_group_under(77, None, BlendMode::Hue, false)
        .expect("group");
    run(&mut page);
    page.set_blend(BlendMode::Normal);
    page.end_group();
    run(&mut page);
    page.end_group();
    assert_eq!(page.group_depth(), 0);
    let blends: Vec<u32> = page.cmds().iter().map(|c| c.blend).collect();
    assert_eq!(blends, [0, 1, 1, 0]);
    let groups: Vec<u32> = page.cmds().iter().map(|c| c.group).collect();
    let (outer, inner) = (groups[0], groups[2]);
    assert_eq!(groups, [outer, outer, inner, outer]);
    let record = page.group_record(outer - 1);
    assert_eq!(
        (record.parent, record.depth, record.a_input, record.blend),
        (0, 1, 255, 0)
    );
    assert_eq!(record.flags, super::super::GROUP_PAGE);
    let record = page.group_record(inner - 1);
    assert_eq!(
        (record.parent, record.depth, record.a_input, record.blend),
        (outer, 2, 77, BlendMode::Hue as u32)
    );
    assert_eq!(record.flags, super::super::GROUP_BACKDROP);
    assert_eq!(page.bytes(), binned_bytes(&page));

    // The page group starts on the page alone.
    let mut grouped = PageCommands::new(8, 8, SampleDepth::Eight, [255; 3]);
    grouped.begin_group(255, None).expect("group");
    let bytes = grouped.bytes();
    assert_eq!(
        grouped.begin_page_group(),
        Err(PageCommandsError::Unnestable)
    );
    assert_eq!((grouped.bytes(), grouped.group_depth()), (bytes, 1));
}

#[test]
fn a_blended_opaque_outline_hides_no_item_and_a_blended_image_is_not_direct() {
    use crate::page::test_support::push_page_square;
    let mut page = PageCommands::new(48, 32, SampleDepth::Eight, [255; 3]);
    push_page_square(&mut page, [9, 9, 9]);
    page.set_blend(BlendMode::Multiply);
    push_page_square(&mut page, [200, 100, 50]);
    let bins = page.bin().expect("bin");
    assert!(
        bins.offsets.windows(2).all(|w| w[1] - w[0] == 2),
        "both squares are listed in every tile"
    );
    assert_eq!(page.bytes(), binned_bytes(&page));
    page.set_blend(BlendMode::Normal);
    push_page_square(&mut page, [1, 2, 3]);
    let bins = page.bin().expect("bin");
    assert!(
        bins.offsets.windows(2).all(|w| w[1] - w[0] == 1),
        "a Normal opaque square hides the items below it"
    );
}

#[test]
fn the_model_counts_the_bytes_of_blended_pages() {
    let mut rng = Rng(0xB1E2_D104);
    for round in 0..20 {
        let depth = DEPTHS[round % 2];
        let max = depth.max_sample();
        let mut page = PageCommands::new(70, 45, depth, [max; 3]);
        push_random_blended(&mut rng, &mut page, 40, round % 4 < 2, round % 3 == 0);
        assert_eq!(page.group_depth(), 0);
        assert_eq!(page.bytes(), binned_bytes(&page), "round {round}");
        let _ = render_page(&page).expect("host model");
    }
    // The sweeps the devices render stay within 32 bits in the model.
    for depth in DEPTHS {
        for mode in modes() {
            for page_group in [false, true] {
                let page = blend_sweep(depth, mode, false, page_group);
                let _ = render_page(&page).expect("host model");
            }
        }
    }
    let mut page = PageCommands::new(8, 8, SampleDepth::Eight, [255; 3]);
    push_scene(&mut page, &[Scene::Mode(BlendMode::Screen)], true);
    assert!(page.is_empty());
}
