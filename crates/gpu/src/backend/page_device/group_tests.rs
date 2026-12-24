//! The device's transparency groups against its host model, on both
//! raster kernels and at both depths.

use color::SampleDepth;

use super::band_tests::assert_bands_match;
use super::path_tests::assert_device_matches_model;
use crate::backend::page_device::PageDevice;
use crate::page::PageCommands;
use crate::page::test_support::{
    Rng, alpha_division_sweep, groups_over_tiles, push_random_grouped,
};

const DEPTHS: [SampleDepth; 2] = [SampleDepth::Eight, SampleDepth::Sixteen];

/// A random page of groups among clips, objects, fills, masks, images and
/// runs.
fn random_grouped_page(
    rng: &mut Rng,
    (width, height, n): (u32, u32, usize),
    depth: SampleDepth,
    tables: bool,
) -> PageCommands {
    let max = depth.max_sample();
    let mut page = PageCommands::new(width, height, depth, [max, max - 9, max / 2]);
    push_random_grouped(rng, &mut page, n, tables);
    assert!(tables != page.has_paths() || page.is_empty() || width == 1);
    page
}

fn random_grouped_pages<B: PageDevice>(backend: &B, seed: u64, tables: bool) {
    if !tables && !backend.page_paths() {
        eprintln!("skipping: the device has no 64-bit integers");
        return;
    }
    let mut rng = Rng(seed);
    for depth in DEPTHS {
        for size in [(1, 1, 10), (37, 21, 60), (130, 70, 200), (301, 190, 400)] {
            let page = random_grouped_page(&mut rng, size, depth, tables);
            assert_device_matches_model(
                backend,
                &page,
                &format!(
                    "{}-bit {}×{}, tables {tables}",
                    depth.bits(),
                    size.0,
                    size.1
                ),
            );
        }
    }
}

fn grouped_tables_match_the_host_model_on<B: PageDevice>(backend: &B) {
    random_grouped_pages(backend, 0x6209_7AB1, true);
}

fn grouped_outlines_match_the_host_model_on<B: PageDevice>(backend: &B) {
    random_grouped_pages(backend, 0x6209_0A71, false);
}

/// Groups whose items are absent from some tiles, a nested group without
/// an item of its parent, sibling groups and an opaque tile-covering
/// outline inside a group: device = model.
fn groups_over_tiles_match_the_host_model_on<B: PageDevice>(backend: &B) {
    if !backend.page_paths() {
        eprintln!("skipping: the device has no 64-bit integers");
        return;
    }
    for depth in DEPTHS {
        let page = groups_over_tiles(depth);
        assert_device_matches_model(backend, &page, &format!("{}-bit", depth.bits()));
    }
}

/// Grouped pages render identically whole and in bands of one to three
/// tile rows.
fn grouped_pages_match_in_bands_on<B: PageDevice>(backend: &B) {
    let mut rng = Rng(0x6209_BA4D);
    for depth in DEPTHS {
        for size in [(130, 70, 200), (301, 190, 300)] {
            for tables in [true, false] {
                if !tables && !backend.page_paths() {
                    continue;
                }
                let page = random_grouped_page(&mut rng, size, depth, tables);
                assert_bands_match(
                    backend,
                    &page,
                    &format!(
                        "{}-bit {}×{}, tables {tables}",
                        depth.bits(),
                        size.0,
                        size.1
                    ),
                );
            }
        }
    }
}

/// The division of the group composite, by every alpha of a grid, is the
/// host's on both kernels.
fn the_alpha_division_is_exact_on<B: PageDevice>(backend: &B) {
    for depth in DEPTHS {
        for outline in [false, true] {
            if outline && !backend.page_paths() {
                continue;
            }
            let page = alpha_division_sweep(depth, outline);
            assert_eq!(page.has_paths(), outline);
            assert_device_matches_model(
                backend,
                &page,
                &format!("{}-bit, outline kernel {outline}", depth.bits()),
            );
        }
    }
}

on_each_backend! {
    grouped_tables_match_the_host_model => grouped_tables_match_the_host_model_on;
    grouped_outlines_match_the_host_model => grouped_outlines_match_the_host_model_on;
    groups_over_tiles_match_the_host_model => groups_over_tiles_match_the_host_model_on;
    grouped_pages_match_in_bands => grouped_pages_match_in_bands_on;
    the_alpha_division_is_exact => the_alpha_division_is_exact_on;
}
