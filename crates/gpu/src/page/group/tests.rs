//! Transparency groups: their records, and the host model against the
//! CPU's groups.

use color::SampleDepth;

use super::GroupMask;
use crate::page::image::DIRECT;
use crate::page::test_support::{affine_tables, binned_bytes, page_plane, polygon};
use crate::page::{
    AreaPath, ImageDraw, ImageLayout, ImageMask, PAGE_GROUP_DEPTH, PAGE_TILE, PageCmd,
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
    let record = page.group_record(page.modifiers.group.expect("open"));
    assert_eq!((record.plane, record.rect), (plane.word + 1, rect));
}

#[test]
fn an_opaque_outline_in_a_group_hides_no_item() {
    let depth = SampleDepth::Eight;
    let tile = PAGE_TILE.cast_signed();
    let (width, height) = (3 * PAGE_TILE, 2 * PAGE_TILE);
    let mut page = PageCommands::new(width, height, depth, [255; 3]);
    let mut runs: Vec<(i32, i32, i32)> = (0..2 * tile).map(|y| (y, 0, 3 * tile - 1)).collect();
    page.push_opaque_runs(&mut runs, [10, 20, 30])
        .expect("runs");
    page.begin_group(depth.max_sample(), None).expect("group");
    let square = polygon(&[
        (0, 0),
        (i64::from(width) * 256, 0),
        (i64::from(width) * 256, i64::from(height) * 256),
        (0, i64::from(height) * 256),
    ]);
    page.push_area_path(
        &AreaPath {
            segs: &square,
            window: PixelBounds {
                x0: 0,
                y0: 0,
                x1: 3 * tile - 1,
                y1: 2 * tile - 1,
            },
            even_odd: false,
            weight: 255,
        },
        [0, 0, 255],
        depth.max_sample(),
    )
    .expect("square");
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
fn a_command_is_sixty_bytes() {
    assert_eq!(size_of::<PageCmd>(), 60);
}
