//! Pages rendered in bands against the same pages rendered whole and the
//! host model, on both raster kernels and at both depths.

use color::SampleDepth;

use super::path_tests::random_page;
use crate::backend::page_device::{PageDevice, with_page_bands};
use crate::page::reference::render_page;
use crate::page::test_support::{Rng, push_random_images, push_random_modified};
use crate::page::{PAGE_TILE, PageCommands};

/// The samples after each row of a render at a stride wider than the row.
const GAP: usize = 4;

/// `page` rendered on `backend` in bands of at most `tile_rows` tile rows
/// (0: no bound of the test's own) into rows `GAP` samples apart, widened
/// to 16 bits, and the bands dispatched.  Every sample between rows is
/// checked to be left unchanged.
fn render_in_bands<B: PageDevice>(
    backend: &B,
    page: &PageCommands,
    tile_rows: u32,
) -> (Vec<u16>, u64) {
    let (width, height) = (page.width() as usize, page.height() as usize);
    let row = width * 3;
    let stride = row + GAP;
    let (samples, bands) = match page.depth() {
        SampleDepth::Eight => {
            let mut out = vec![0xA5u8; stride * height];
            let ((), bands) = with_page_bands(tile_rows, || {
                backend
                    .render_page(page, &mut out, stride)
                    .expect("render_page");
            });
            (out.into_iter().map(u16::from).collect::<Vec<u16>>(), bands)
        }
        SampleDepth::Sixteen => {
            let mut out = vec![0xA5A5u16; stride * height];
            let ((), bands) = with_page_bands(tile_rows, || {
                backend
                    .render_page(page, &mut out, stride)
                    .expect("render_page");
            });
            (out, bands)
        }
    };
    let sentinel = match page.depth() {
        SampleDepth::Eight => 0xA5,
        SampleDepth::Sixteen => 0xA5A5,
    };
    let mut packed = Vec::with_capacity(row * height);
    for (y, line) in samples.chunks_exact(stride).enumerate() {
        assert!(
            line[row..].iter().all(|&s| s == sentinel),
            "samples after row {y} written"
        );
        packed.extend_from_slice(&line[..row]);
    }
    (packed, bands)
}

/// `page` renders identically whole and in bands of one, two and three
/// tile rows, each band count the page's rows over the band's, and equal
/// to the host model.
pub(super) fn assert_bands_match<B: PageDevice>(backend: &B, page: &PageCommands, what: &str) {
    let want = render_page(page).expect("host model");
    let (whole, bands) = render_in_bands(backend, page, 0);
    assert_eq!(
        bands, 1,
        "{what}: a page within the device's limits is one band"
    );
    assert!(
        whole == want,
        "{what}: the whole page differs from the host model"
    );
    for tile_rows in [1, 2, 3] {
        let (banded, bands) = render_in_bands(backend, page, tile_rows);
        let expected = u64::from(page.height().div_ceil(tile_rows * PAGE_TILE));
        assert_eq!(bands, expected, "{what}: bands of {tile_rows} tile rows");
        if let Some(i) = (0..want.len()).find(|&i| banded[i] != whole[i]) {
            let px = i / 3;
            let w = page.width() as usize;
            panic!(
                "{what}: in bands of {tile_rows} tile rows, pixel ({}, {}) sample {} is {}, \
                 {} rendered whole",
                px % w,
                px / w,
                i % 3,
                banded[i],
                whole[i]
            );
        }
    }
}

/// The page sizes: one tile row and less, rows that no band height
/// divides, and a page several bands of three tile rows tall.
const SIZES: [(u32, u32, usize); 4] = [(1, 1, 5), (37, 21, 40), (130, 70, 200), (301, 190, 300)];

/// Outlines, images, clips and soft-masked objects, on the outline kernel.
fn outline_pages_render_identically_in_bands_on<B: PageDevice>(backend: &B) {
    if !backend.page_paths() {
        eprintln!("skipping: the device has no 64-bit integers");
        return;
    }
    let mut rng = Rng(0xBA4D_5EED);
    for depth in [SampleDepth::Eight, SampleDepth::Sixteen] {
        for (width, height, n) in SIZES {
            let mut page = random_page(&mut rng, width, height, n, depth);
            push_random_images(&mut rng, &mut page, n / 4);
            push_random_modified(&mut rng, &mut page, n / 2, false);
            assert_bands_match(
                backend,
                &page,
                &format!("{}-bit {width}×{height} outlines", depth.bits()),
            );
        }
    }
}

/// Tables, clips and soft-masked objects without outlines, on the kernel
/// without them.
fn table_pages_render_identically_in_bands_on<B: PageDevice>(backend: &B) {
    let mut rng = Rng(0xBA4D_7AB1);
    for depth in [SampleDepth::Eight, SampleDepth::Sixteen] {
        let max = depth.max_sample();
        for (width, height, n) in SIZES {
            let mut page = PageCommands::new(width, height, depth, [max, max - 9, max / 2]);
            push_random_modified(&mut rng, &mut page, n, true);
            push_random_images(&mut rng, &mut page, n / 4);
            assert!(!page.has_paths() || width == 1);
            assert_bands_match(
                backend,
                &page,
                &format!("{}-bit {width}×{height} tables", depth.bits()),
            );
        }
    }
}

on_each_backend! {
    outline_pages_render_identically_in_bands => outline_pages_render_identically_in_bands_on;
    table_pages_render_identically_in_bands => table_pages_render_identically_in_bands_on;
}
