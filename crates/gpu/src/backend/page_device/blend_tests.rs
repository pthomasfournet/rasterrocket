//! The device's blend modes and page group against its host model, on
//! both raster kernels and at both depths.

use color::SampleDepth;

use super::band_tests::assert_bands_match;
use super::path_tests::assert_device_matches_model;
use crate::backend::page_device::PageDevice;
use crate::page::test_support::{Rng, blend_sweep, push_random_blended};
use crate::page::{BlendMode, PageCommands};

const DEPTHS: [SampleDepth; 2] = [SampleDepth::Eight, SampleDepth::Sixteen];

/// A random page of commands and groups under random blend modes, inside
/// the page group when `page_group`.
fn random_blended_page(
    rng: &mut Rng,
    (width, height, n): (u32, u32, usize),
    depth: SampleDepth,
    (tables, page_group): (bool, bool),
) -> PageCommands {
    let max = depth.max_sample();
    let paper = if page_group {
        [max; 3]
    } else {
        [max, max - 9, max / 2]
    };
    let mut page = PageCommands::new(width, height, depth, paper);
    push_random_blended(rng, &mut page, n, tables, page_group);
    page
}

/// Each mode's function over a grid of source and backdrop samples, on
/// the page, in a group with a backdrop and in an isolated group nested
/// in it, with and without the page group: device = model.
fn each_blend_mode_is_exact_on<B: PageDevice>(backend: &B) {
    for depth in DEPTHS {
        for mode in BlendMode::ALL {
            for (outline, page_group) in [(false, false), (false, true), (true, false)] {
                if outline && !backend.page_paths() {
                    continue;
                }
                let page = blend_sweep(depth, mode, outline, page_group);
                assert_eq!(page.has_paths(), outline);
                assert_device_matches_model(
                    backend,
                    &page,
                    &format!(
                        "{mode:?}, {}-bit, outline kernel {outline}, page group {page_group}",
                        depth.bits()
                    ),
                );
            }
        }
    }
}

fn random_blended_pages<B: PageDevice>(backend: &B, seed: u64, tables: bool) {
    if !tables && !backend.page_paths() {
        eprintln!("skipping: the device has no 64-bit integers");
        return;
    }
    let mut rng = Rng(seed);
    for depth in DEPTHS {
        for size in [(1, 1, 10), (37, 21, 80), (130, 70, 300), (301, 190, 500)] {
            for page_group in [false, true] {
                let page = random_blended_page(&mut rng, size, depth, (tables, page_group));
                assert_device_matches_model(
                    backend,
                    &page,
                    &format!(
                        "{}-bit {}×{}, tables {tables}, page group {page_group}",
                        depth.bits(),
                        size.0,
                        size.1
                    ),
                );
            }
        }
    }
}

fn blended_tables_match_the_host_model_on<B: PageDevice>(backend: &B) {
    random_blended_pages(backend, 0xB1E2_7AB1, true);
}

fn blended_outlines_match_the_host_model_on<B: PageDevice>(backend: &B) {
    random_blended_pages(backend, 0xB1E2_0A71, false);
}

/// Blended pages render identically whole and in bands of one to three
/// tile rows.
fn blended_pages_match_in_bands_on<B: PageDevice>(backend: &B) {
    let mut rng = Rng(0xB1E2_BA4D);
    for depth in DEPTHS {
        for size in [(130, 70, 200), (301, 190, 300)] {
            for tables in [true, false] {
                if !tables && !backend.page_paths() {
                    continue;
                }
                let page_group = tables == (depth == SampleDepth::Eight);
                let page = random_blended_page(&mut rng, size, depth, (tables, page_group));
                assert_bands_match(
                    backend,
                    &page,
                    &format!(
                        "{}-bit {}×{}, tables {tables}, page group {page_group}",
                        depth.bits(),
                        size.0,
                        size.1
                    ),
                );
            }
        }
    }
}

on_each_backend! {
    each_blend_mode_is_exact => each_blend_mode_is_exact_on;
    blended_tables_match_the_host_model => blended_tables_match_the_host_model_on;
    blended_outlines_match_the_host_model => blended_outlines_match_the_host_model_on;
    blended_pages_match_in_bands => blended_pages_match_in_bands_on;
}
