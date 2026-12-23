//! Unit tests of the page renderer, most rendering small content streams.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use color::Rgb8;
use color::convert::div255;
use pdf::{Document, ObjectId};
use raster::Bitmap;
use raster::pipe::{ChannelMask, PipeSrc, PipeState};
use raster::types::BlendMode;

use super::super::color::RasterColor;
use super::super::gstate::{Ctm, ctm_transform};
use super::ShadingFailure;
use super::canvas::PageCanvas;
use super::canvas::blend;
use super::image_blit::{ImageLenError, blend_rgb, check_image_bytes_len};
use super::image_compositor::ImageCompositor;
use super::paint::PaintParams;
use super::pixel_rect::PixelRect;
use super::view::{build_initial_ctm, window_ctm};
use super::xobject::image_draw_size;
use super::{
    DEADLINE_CHECK_INTERVAL, MAX_WARNED_UNKNOWN_OPS, PageDiagnostics, PageGeometry, PageRenderer,
    PageView, RenderAbort,
};
use crate::separation::Separator;

#[test]
fn image_draw_size_measures_the_transformed_unit_square() {
    assert_eq!(
        image_draw_size(&[200.0, 0.0, 0.0, 100.0, 5.0, 7.0]),
        Some((200, 100))
    );
    // Rotated 90°: the image's width lies along device y.
    assert_eq!(
        image_draw_size(&[0.0, 200.0, -100.0, 0.0, 0.0, 0.0]),
        Some((200, 100))
    );
    // A fractional extent rounds up.
    assert_eq!(
        image_draw_size(&[30.0, 40.0, 0.0, 10.4, 0.0, 0.0]),
        Some((50, 11))
    );
    // Flipped (negative scale) measures the same.
    assert_eq!(
        image_draw_size(&[-200.0, 0.0, 0.0, -100.0, 0.0, 0.0]),
        Some((200, 100))
    );
}

#[test]
fn image_draw_size_rejects_degenerate_matrices() {
    assert_eq!(image_draw_size(&[0.0, 0.0, 0.0, 100.0, 0.0, 0.0]), None);
    assert_eq!(image_draw_size(&[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0]), None);
    assert_eq!(image_draw_size(&[1e300, 0.0, 0.0, 1.0, 0.0, 0.0]), None);
}

fn diag_with_ppi(ppi: f32) -> PageDiagnostics {
    PageDiagnostics {
        has_images: true,
        source_ppi_hint: Some(ppi),
        ..PageDiagnostics::default()
    }
}

#[test]
fn suggested_dpi_rounds_up_to_nearest_step() {
    // 67 PPI → next step is 72.
    assert_eq!(diag_with_ppi(67.0).suggested_dpi(72.0, 600.0), Some(72.0));
    // 73 PPI → next step is 96.
    assert_eq!(diag_with_ppi(73.0).suggested_dpi(72.0, 600.0), Some(96.0));
    // 150 PPI exactly → stays at 150.
    assert_eq!(diag_with_ppi(150.0).suggested_dpi(72.0, 600.0), Some(150.0));
    // 280 PPI → next step is 300.
    assert_eq!(diag_with_ppi(280.0).suggested_dpi(72.0, 600.0), Some(300.0));
}

#[test]
fn suggested_dpi_respects_min_clamp() {
    // 67 PPI → step is 72, but min=150 clamps it up.
    assert_eq!(diag_with_ppi(67.0).suggested_dpi(150.0, 300.0), Some(150.0));
}

#[test]
fn suggested_dpi_respects_max_clamp() {
    // 700 PPI → above all steps; last step is 600, then clamped to max=300.
    assert_eq!(diag_with_ppi(700.0).suggested_dpi(72.0, 300.0), Some(300.0));
}

#[test]
fn suggested_dpi_none_when_no_images() {
    let diag = PageDiagnostics::default(); // source_ppi_hint is None
    assert_eq!(diag.suggested_dpi(150.0, 300.0), None);
}

// ── build_initial_ctm: per-/Rotate-branch + page-box origin ────────────
//
// Each expected matrix below is hand-computed from ISO 32000-2 §8.3.4 by
// composing the box-at-origin scale+rotate with an innermost pre-translation
// T(-llx, -lly).  The locked render-regression baseline only exercises
// (0,0)-origin pages, so it cannot catch an origin-sign error; these tests
// pin the sign for every rotation against an independent derivation.

fn assert_ctm_eq(got: Ctm, want: Ctm) {
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < 1e-9,
            "ctm[{i}]: got {g}, want {w} (full got {got:?}, want {want:?})"
        );
    }
}

#[test]
fn initial_ctm_zero_origin_is_pixel_neutral_for_every_rotation() {
    // With llx = lly = 0 each branch must equal the pre-origin-fix matrix,
    // proving origin-at-zero PDFs (the overwhelming majority) are unchanged.
    let (wpx, hpx, s) = (600u32, 800u32, 2.0);
    let w = f64::from(wpx) / s;
    let h = f64::from(hpx) / s;
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 0, 0.0, 0.0),
        [s, 0.0, 0.0, s, 0.0, 0.0],
    );
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 90, 0.0, 0.0),
        [0.0, -s, s, 0.0, 0.0, h * s],
    );
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 180, 0.0, 0.0),
        [-s, 0.0, 0.0, -s, w * s, h * s],
    );
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 270, 0.0, 0.0),
        [0.0, s, -s, 0.0, w * s, 0.0],
    );
}

#[test]
fn initial_ctm_nonzero_origin_pretranslates_per_rotation() {
    // CropBox like the lecouteux repro: non-zero lower-left origin.
    let (wpx, hpx, s) = (794u32, 1286u32, 2.0);
    let (llx, lly) = (462.0_f64, 23.0_f64);
    let w = f64::from(wpx) / s;
    let h = f64::from(hpx) / s;

    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 0, llx, lly),
        [s, 0.0, 0.0, s, -llx * s, -lly * s],
    );
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 90, llx, lly),
        [0.0, -s, s, 0.0, -lly * s, (h + llx) * s],
    );
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 180, llx, lly),
        [-s, 0.0, 0.0, -s, (w + llx) * s, (h + lly) * s],
    );
    assert_ctm_eq(
        build_initial_ctm(hpx, (f64::from(wpx), f64::from(hpx)), (s, s), 270, llx, lly),
        [0.0, s, -s, 0.0, (w + lly) * s, -llx * s],
    );
}

#[test]
fn initial_ctm_anchors_the_box_top_left_when_the_extent_is_fractional() {
    // A box 272.67 px tall in a 273-row bitmap (and 190.4 px wide in 190
    // columns) spans [0, 190.4] × [0, 272.67] from the top-left corner,
    // whatever the rotation, the fraction of a row lying below it.
    let (sx, sy) = (40.0 / 72.0, 40.0 / 72.0);
    let extent = (190.4, 272.67);
    let (llx, lly) = (12.5, -3.25);
    let height = 273;
    for rotate in [0, 90, 180, 270] {
        let ctm = build_initial_ctm(height, extent, (sx, sy), rotate, llx, lly);
        let (bw, bh) = if rotate % 180 == 0 {
            (extent.0 / sx, extent.1 / sy)
        } else {
            (extent.1 / sy, extent.0 / sx)
        };
        let corners = [
            (llx, lly),
            (llx + bw, lly),
            (llx, lly + bh),
            (llx + bw, lly + bh),
        ]
        .map(|(x, y)| {
            let (dx, dy) = ctm_transform(&ctm, x, y);
            (dx, f64::from(height) - dy)
        });
        let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
        let max_x = corners
            .iter()
            .map(|c| c.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
        let max_y = corners
            .iter()
            .map(|c| c.1)
            .fold(f64::NEG_INFINITY, f64::max);
        for (got, want, edge) in [
            (min_x, 0.0, "left"),
            (max_x, extent.0, "right"),
            (min_y, 0.0, "top"),
            (max_y, extent.1, "bottom"),
        ] {
            assert!(
                (got - want).abs() < 1e-9,
                "rotate {rotate} {edge}: got {got}, want {want}"
            );
        }
    }
}

/// Page geometry input for `assert_box_corners_map_to`.
///
/// `wpx`/`hpx` are the output bitmap pixel dimensions, already swapped for
/// 90°/270° exactly as the renderer's caller swaps them before `PageView::whole`.
struct CornerCase {
    wpx: u32,
    hpx: u32,
    /// Device pixels per point along device x and device y.
    scale: (f64, f64),
    rotate: u16,
    llx: f64,
    lly: f64,
}

/// Expected device-pixel landing of each selected-box corner (origin
/// top-left): lower-left, lower-right, upper-left, upper-right in PDF user
/// space.  Named fields make a transposed corner a compile-readable error
/// rather than a silent geometry mismatch.
struct ExpectedCorners {
    ll: (f64, f64),
    lr: (f64, f64),
    ul: (f64, f64),
    ur: (f64, f64),
}

/// Map the four selected-box corners through `build_initial_ctm` + the
/// `to_device` Y-flip and assert each lands at its expected device pixel.
///
/// Expected positions are an independent cross-check: they match both
/// `pdftoppm` and `mutool` (verified on identical fixtures), neither of
/// which shares code with this renderer.
fn assert_box_corners_map_to(case: &CornerCase, want: &ExpectedCorners) {
    let CornerCase {
        wpx,
        hpx,
        scale: (sx, sy),
        rotate,
        llx,
        lly,
    } = *case;
    let ctm = build_initial_ctm(
        hpx,
        (f64::from(wpx), f64::from(hpx)),
        (sx, sy),
        rotate,
        llx,
        lly,
    );
    // For 0°/180° the box is wpx×hpx; for 90°/270° the caller swapped the
    // bitmap dims, so the box in points is hpx×wpx.  Resolve box pts from
    // the unrotated orientation.
    let (bw, bh) = if rotate % 180 == 0 {
        (f64::from(wpx) / sx, f64::from(hpx) / sy)
    } else {
        (f64::from(hpx) / sy, f64::from(wpx) / sx)
    };
    let page_h = f64::from(hpx);
    let to_dev = |x: f64, y: f64| {
        let (dx, dy) = ctm_transform(&ctm, x, y);
        (dx, page_h - dy)
    };
    let corners = [
        ("LL", (llx, lly), want.ll),
        ("LR", (llx + bw, lly), want.lr),
        ("UL", (llx, lly + bh), want.ul),
        ("UR", (llx + bw, lly + bh), want.ur),
    ];
    for (name, (x, y), (wx, wy)) in corners {
        let (px, py) = to_dev(x, y);
        assert!(
            (px - wx).abs() < 1e-9 && (py - wy).abs() < 1e-9,
            "rotate {rotate} {name}: got ({px}, {py}), want ({wx}, {wy})"
        );
    }
}

#[test]
fn initial_ctm_rotate0_maps_box_corners_to_device_pixels() {
    // Unrotated, non-(0,0)-origin box: lower-left → device bottom-left,
    // upper-right → device top-right.  The sign check the locked
    // (0,0)-origin baseline structurally cannot perform.
    assert_box_corners_map_to(
        &CornerCase {
            wpx: 400,
            hpx: 600,
            scale: (2.0, 2.0),
            rotate: 0,
            llx: 50.0,
            lly: 30.0,
        },
        &ExpectedCorners {
            ll: (0.0, 600.0),   // → bottom-left
            lr: (400.0, 600.0), // → bottom-right
            ul: (0.0, 0.0),     // → top-left
            ur: (400.0, 0.0),   // → top-right
        },
    );
}

#[test]
fn initial_ctm_rotate90_maps_box_corners_to_device_pixels() {
    // Caller swaps pixel dims for 90°: bitmap is 600×400.
    assert_box_corners_map_to(
        &CornerCase {
            wpx: 600,
            hpx: 400,
            scale: (2.0, 2.0),
            rotate: 90,
            llx: 50.0,
            lly: 30.0,
        },
        &ExpectedCorners {
            ll: (0.0, 0.0),     // → top-left
            lr: (0.0, 400.0),   // → bottom-left
            ul: (600.0, 0.0),   // → top-right
            ur: (600.0, 400.0), // → bottom-right
        },
    );
}

#[test]
fn initial_ctm_rotate180_maps_box_corners_to_device_pixels() {
    assert_box_corners_map_to(
        &CornerCase {
            wpx: 400,
            hpx: 600,
            scale: (2.0, 2.0),
            rotate: 180,
            llx: 50.0,
            lly: 30.0,
        },
        &ExpectedCorners {
            ll: (400.0, 0.0),   // → top-right
            lr: (0.0, 0.0),     // → top-left
            ul: (400.0, 600.0), // → bottom-right
            ur: (0.0, 600.0),   // → bottom-left
        },
    );
}

#[test]
fn initial_ctm_rotate270_maps_box_corners_to_device_pixels() {
    // Caller swaps pixel dims for 270°: bitmap is 600×400.
    assert_box_corners_map_to(
        &CornerCase {
            wpx: 600,
            hpx: 400,
            scale: (2.0, 2.0),
            rotate: 270,
            llx: 50.0,
            lly: 30.0,
        },
        &ExpectedCorners {
            ll: (600.0, 400.0), // → bottom-right
            lr: (600.0, 0.0),   // → top-right
            ul: (0.0, 400.0),   // → bottom-left
            ur: (0.0, 0.0),     // → top-left
        },
    );
}

/// With different device scales per axis, every rotation still maps the
/// box corners onto the bitmap corners: the scales apply along the device
/// axes, after rotation.
#[test]
fn initial_ctm_anisotropic_maps_box_corners_to_bitmap_corners() {
    let (w, h) = (300.0, 100.0);
    for rotate in [0, 90, 180, 270] {
        let want = match rotate {
            0 => ExpectedCorners {
                ll: (0.0, h),
                lr: (w, h),
                ul: (0.0, 0.0),
                ur: (w, 0.0),
            },
            90 => ExpectedCorners {
                ll: (0.0, 0.0),
                lr: (0.0, h),
                ul: (w, 0.0),
                ur: (w, h),
            },
            180 => ExpectedCorners {
                ll: (w, 0.0),
                lr: (0.0, 0.0),
                ul: (w, h),
                ur: (0.0, h),
            },
            _ => ExpectedCorners {
                ll: (w, h),
                lr: (w, 0.0),
                ul: (0.0, h),
                ur: (0.0, 0.0),
            },
        };
        assert_box_corners_map_to(
            &CornerCase {
                wpx: 300,
                hpx: 100,
                scale: (3.0, 0.5),
                rotate,
                llx: 50.0,
                lly: 30.0,
            },
            &want,
        );
    }
}

/// `/UserUnit` scales the page's pixel extent and the CTM alike: a
/// 200 × 100 pt page with `/UserUnit 2` at one pixel per point is
/// 400 × 200 px, and its content point (200, 100) lands on the far
/// corner.  A window of that page keeps the same scale.
#[test]
fn page_view_user_unit_scales_the_ctm_with_the_extent() {
    let geom = PageGeometry {
        width_pts: 400.0,
        height_pts: 200.0,
        rotate_cw: 0,
        user_unit: 2.0,
        origin_x: 0.0,
        origin_y: 0.0,
        media_box: Some([0.0, 0.0, 200.0, 100.0]),
        crop_box: None,
    };
    let whole = PageView::whole(&geom, (1.0, 1.0));
    assert_eq!((whole.page_width, whole.page_height), (400, 200));
    assert_ctm_eq(whole.page_ctm(), [2.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
    let window = whole.window(100, 50, 200, 100);
    assert_ctm_eq(window.page_ctm(), whole.page_ctm());
    assert_ctm_eq(
        window_ctm(&window.page_ctm(), (100, 50), 100, 200),
        [2.0, 0.0, 0.0, 2.0, -100.0, -50.0],
    );
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "rotate_cw must be normalised")]
fn initial_ctm_non_spec_rotation_trips_debug_assert() {
    // Callers must normalise /Rotate to {0,90,180,270}; a non-spec value is a
    // contract violation and must fail loudly in debug rather than silently
    // selecting a rotation arm and rendering a wrong-but-plausible page.
    let _ = build_initial_ctm(100, (100.0, 100.0), (1.0, 1.0), 45, 0.0, 0.0);
}

#[test]
fn initial_ctm_non_spec_rotation_release_falls_back_to_unrotated() {
    // Release builds (debug_assertions off) must not panic on a stray value:
    // the fallback is the unrotated matrix, so the page renders upright.
    // Only meaningful without debug assertions; debug builds panic (above).
    if cfg!(debug_assertions) {
        return;
    }
    assert_ctm_eq(
        build_initial_ctm(100, (100.0, 100.0), (1.0, 1.0), 45, 0.0, 0.0),
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    );
}

// ── check_image_bytes_len ──────────────────────────────────────────────

#[test]
fn check_image_bytes_len_accepts_exact() {
    // 2 × 2 × Rgb (bpp=3) → expected 12 bytes.
    assert_eq!(check_image_bytes_len(2, 2, 3, 12), Ok(12));
}

#[test]
fn check_image_bytes_len_accepts_over_long_buffer() {
    // Over-long buffers are fine — only short buffers are rejected.
    assert_eq!(check_image_bytes_len(2, 2, 3, 15), Ok(12));
}

#[test]
fn check_image_bytes_len_rejects_short_buffer() {
    assert_eq!(
        check_image_bytes_len(2, 2, 3, 6),
        Err(ImageLenError::ShortBuffer { expected: 12 }),
    );
}

#[test]
fn check_image_bytes_len_rejects_dimension_overflow() {
    // u32::MAX × u32::MAX × 3 overflows usize on 64-bit targets.
    assert_eq!(
        check_image_bytes_len(u32::MAX, u32::MAX, 3, 0),
        Err(ImageLenError::DimensionOverflow),
    );
}

#[test]
fn check_image_bytes_len_one_by_one_gray() {
    // 1 × 1 × Gray (bpp=1) → expected 1 byte.
    assert_eq!(check_image_bytes_len(1, 1, 1, 1), Ok(1));
}

// ── ImageCompositor ───────────────────────────────────────────────────

/// Composite one row of samples pixel by pixel: each painted sample
/// alone, with source alpha `div255(coverage × a_input)`.
fn paint_row_per_pixel(
    bitmap: &mut Bitmap<Rgb8>,
    pipe: &PipeState<'_>,
    y: u32,
    colours: &[u8],
    shape: &[u8],
) {
    for (x, (src, &coverage)) in colours.as_chunks::<3>().0.iter().zip(shape).enumerate() {
        let a_input = div255(u32::from(coverage) * u32::from(pipe.a_input));
        if a_input == 0 {
            continue;
        }
        let pixel_pipe = PipeState { a_input, ..*pipe };
        let x = i32::try_from(x).expect("small");
        let y = i32::try_from(y).expect("small");
        raster::pipe::render_bitmap_span::<Rgb8>(
            bitmap,
            &pixel_pipe,
            &PipeSrc::Solid(src),
            None,
            x,
            x,
            y,
        );
    }
}

/// Compositing a row of image samples in runs gives the bytes of
/// compositing each sample alone, with and without an alpha plane,
/// for constant alpha and a separable and a non-separable blend mode.
#[test]
fn image_rows_composite_like_single_samples() {
    let width = 13u32;
    let mut seed = 7u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed.to_be_bytes()[0]
    };
    let colours: Vec<u8> = (0..width * 3).map(|_| next()).collect();
    // Runs of unpainted samples, and coverages small enough that the
    // scaled alpha rounds to zero.
    let shape: Vec<u8> = (0..width)
        .map(|i| match i % 5 {
            0 => 0,
            1 => 1,
            _ => next(),
        })
        .collect();
    let backdrop: Vec<u8> = (0..width * 3).map(|_| next()).collect();
    let backdrop_alpha: Vec<u8> = (0..width).map(|_| next()).collect();
    for has_alpha in [false, true] {
        for (fill_alpha, mode) in [
            (255, BlendMode::Normal),
            (128, BlendMode::Normal),
            (200, BlendMode::Multiply),
            (255, BlendMode::Luminosity),
        ] {
            let make_base = || {
                let mut base = Bitmap::<Rgb8>::new(width, 1, 1, has_alpha);
                base.row_bytes_mut(0).copy_from_slice(&backdrop);
                if let Some(a) = base.alpha_plane_mut() {
                    a.copy_from_slice(&backdrop_alpha);
                }
                base
            };
            let base = make_base();
            let paint = PaintParams {
                alpha: fill_alpha,
                blend_mode: mode,
                overprint: None,
                backdrop: None,
                gray: None,
            };
            let compositor = ImageCompositor::new(&base, &paint, &Separator::Model);
            let mut runs = make_base();
            compositor.paint_row(&mut runs, 0, 0, &colours, &shape);
            let mut single = make_base();
            if let Some(paint) = compositor.paint {
                paint_row_per_pixel(&mut single, &paint.pipe(), 0, &colours, &shape);
            } else {
                let row = single.row_bytes_mut(0);
                for (x, &c) in shape.iter().enumerate() {
                    if c != 0 {
                        let src = [colours[x * 3], colours[x * 3 + 1], colours[x * 3 + 2]];
                        blend_rgb(&mut row[x * 3..x * 3 + 3], &src, c);
                    }
                }
            }
            assert_eq!(
                runs.data(),
                single.data(),
                "{mode:?} at {fill_alpha}, alpha {has_alpha}"
            );
            assert_eq!(
                runs.alpha_plane(),
                single.alpha_plane(),
                "{mode:?} at {fill_alpha}, alpha {has_alpha}"
            );
        }
    }
}

// ── blend ──────────────────────────────────────────────────────────────

#[test]
fn blend_u8_opaque_returns_src() {
    assert_eq!(blend::<u8>(200, 50, 255), 200);
    assert_eq!(blend::<u8>(0, 255, 255), 0);
    assert_eq!(blend::<u8>(255, 0, 255), 255);
}

#[test]
fn blend_u8_transparent_returns_dst() {
    // alpha=0 is short-circuited by the caller (continue), but the function
    // itself must still be well-defined (returns dst).
    assert_eq!(blend::<u8>(200, 50, 0), 50);
}

#[test]
fn blend_u8_50pct_midpoints_correctly() {
    // src=255, dst=0, alpha=128 → (255*128 + 0*127)/255 = 128.
    assert_eq!(blend::<u8>(255, 0, 128), 128);
    // src=0, dst=255, alpha=128 → (0*128 + 255*127)/255 = 127.
    assert_eq!(blend::<u8>(0, 255, 128), 127);
}

#[test]
fn blend_u8_no_overflow_at_max_values() {
    // Worst-case intermediate: 255*254 + 255*1 = 65025, fits u16.
    assert_eq!(blend::<u8>(255, 255, 254), 255);
    assert_eq!(blend::<u8>(255, 255, 1), 255);
}

// ── per-page work watchdog ────────────────────────────────────────────────

/// Verify the operator-count cap fires: a tiny `op_budget` is tripped,
/// fewer than all ops run, and `budget_status()` reports the breach.
#[test]
fn watchdog_op_budget_fires() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    // Construct a minimal renderer; (1,1) = 1-pixel white page at 72 dpi.
    // empty_doc has no pages, so we use object id (1,0) (the catalog) as
    // the page_id — no real page resources are needed because EndPath is a
    // pure graphics-state no-op that touches no resources.
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));

    // Override op_budget to a small value so the test terminates instantly.
    renderer.set_op_budget_for_test(10);
    renderer.set_deadline_for_test(None); // disable wall-clock cap; only op count fires

    // Build a vector of 50 no-op EndPath operators — well over the budget.
    let ops: Vec<Operator> = std::iter::repeat_n(Operator::EndPath, 50).collect();
    renderer.execute(&ops);

    assert!(
        renderer.budget_status().is_some(),
        "budget_status() must be Some after exceeding op_budget"
    );
    assert!(
        renderer.ops_executed_for_test() <= 11, // budget=10 → fires at op 11
        "no more than budget+1 ops should have run, got {}",
        renderer.ops_executed_for_test()
    );
}

/// The diagnostics a stopped render finishes with carry the reason it
/// stopped; those of a render that ran to the end carry none.
#[test]
fn finish_reports_why_the_render_stopped() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let ops: Vec<Operator> = std::iter::repeat_n(Operator::EndPath, 50).collect();
    let mut stopped = PageRenderer::new(1, 1, &doc, (1, 0));
    stopped.set_op_budget_for_test(10);
    stopped.set_deadline_for_test(None);
    stopped.execute(&ops);
    let status = stopped.budget_status().cloned();
    assert!(status.is_some());
    assert_eq!(stopped.finish().1.aborted, status);

    let mut whole = PageRenderer::new(1, 1, &doc, (1, 0));
    whole.execute(&ops);
    assert_eq!(whole.finish().1.aborted, None);
}

/// A setter that configures how the page is drawn panics once an operator
/// of the page has executed.
#[test]
#[should_panic(expected = "set_antialias must precede execute")]
fn a_setter_after_execute_panics() {
    let doc = crate::test_helpers::empty_doc();
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));
    renderer.execute(&[crate::content::Operator::EndPath]);
    renderer.set_antialias(false, false);
}

/// A raised cancel flag stops the render before its next operator and
/// reaches a pattern-cell renderer through the shared budget.
#[test]
fn cancel_flag_stops_execute_and_is_inherited() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let flag = Arc::new(AtomicBool::new(false));
    let mut parent = PageRenderer::new(1, 1, &doc, (1, 0));
    parent.set_cancel(Arc::clone(&flag));
    let ops: Vec<Operator> = std::iter::repeat_n(Operator::EndPath, 8).collect();
    parent.execute(&ops);
    assert!(parent.budget_status().is_none(), "a lowered flag is inert");

    flag.store(true, Ordering::Relaxed);
    let mut child = PageRenderer::new(1, 1, &doc, (1, 0));
    child.adopt_parent_budget(&parent);
    child.execute(&ops);
    assert_eq!(
        child.budget_status(),
        Some(&RenderAbort::Cancelled { ops: 0 }),
        "the child observes the parent's flag before its first operator"
    );
    parent.execute(&ops);
    assert_eq!(
        parent.budget_status(),
        Some(&RenderAbort::Cancelled { ops: 8 })
    );
}

/// Verify the wall-clock deadline fires when set to an already-elapsed instant.
#[test]
fn watchdog_deadline_fires() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));

    // Set an already-elapsed deadline and a very large op budget so the
    // deadline is the only thing that can fire.
    renderer.set_op_budget_for_test(u64::MAX);
    renderer.set_deadline_for_test(Some(
        std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(1))
            .unwrap(),
    ));

    // Build exactly DEADLINE_CHECK_INTERVAL no-op ops so the periodic check
    // is guaranteed to run at least once.
    let ops: Vec<Operator> = std::iter::repeat_n(
        Operator::EndPath,
        usize::try_from(DEADLINE_CHECK_INTERVAL).unwrap(),
    )
    .collect();
    renderer.execute(&ops);

    assert!(
        renderer.budget_status().is_some(),
        "budget_status() must be Some after deadline is exceeded"
    );
}

/// The page work-budget MUST be shared with — not reset for — a child
/// renderer (tiling-pattern tile).  A fresh `PageRenderer` would otherwise
/// get its own full budget and a fresh deadline, letting a pathological
/// pattern content stream escape the per-page watchdog entirely.  This
/// pins both halves of the contract: `adopt_parent_budget` carries the
/// parent's *remaining* allowance + exact deadline (and inherits an
/// already-tripped breach), and `fold_child_into` rolls the child's
/// consumption and any breach back into the parent.
/// An image skipped or a font missing inside a child renderer (a
/// tiling-pattern cell) is reported on the page that owns the cell, once
/// however many times the cell is rasterised.
#[test]
fn child_diagnostics_fold_into_parent_once() {
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut parent = PageRenderer::new(1, 1, &doc, (1, 0));
    parent.record_image_failure(Some(b"Im0"), "parent".to_owned());
    let mut child = PageRenderer::new(1, 1, &doc, (1, 0));
    child.record_image_failure(None, "child".to_owned());
    child.record_missing_font(b"F9");
    child.page.diag.has_images = true;

    child.fold_child_into(&mut parent);
    child.fold_child_into(&mut parent);

    let diag = parent.finish().1;
    let reasons: Vec<_> = diag
        .image_failures
        .into_iter()
        .map(|f| (f.name, f.reason))
        .collect();
    assert_eq!(
        reasons,
        [
            (Some("Im0".to_owned()), "parent".to_owned()),
            (None, "child".to_owned())
        ]
    );
    assert_eq!(diag.missing_fonts, ["F9"]);
    assert!(diag.has_images);
}

#[test]
fn watchdog_budget_shared_with_child_renderer() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();

    // Parent with a 100-op budget that has already spent 90 ops.
    let mut parent = PageRenderer::new(1, 1, &doc, (1, 0));
    parent.set_op_budget_for_test(100);
    parent.set_deadline_for_test(None);
    let ops90: Vec<Operator> = std::iter::repeat_n(Operator::EndPath, 90).collect();
    parent.execute(&ops90);
    assert!(parent.budget_status().is_none(), "90 < 100 must not trip");
    assert_eq!(parent.ops_executed_for_test(), 90);

    // Child adopts the *remaining* 10-op allowance, not a fresh 100.
    let mut child = PageRenderer::new(1, 1, &doc, (1, 0));
    child.adopt_parent_budget(&parent);
    assert_eq!(
        child.page.watchdog.op_budget, 10,
        "child must inherit remaining allowance"
    );
    assert_eq!(child.ops_executed_for_test(), 0);
    assert!(
        child.page.watchdog.deadline.is_none(),
        "child must inherit exact deadline"
    );

    // Child runs 50 ops — well over its 10-op share — and trips.
    let ops50: Vec<Operator> = std::iter::repeat_n(Operator::EndPath, 50).collect();
    child.execute(&ops50);
    assert!(
        child.budget_status().is_some(),
        "child must trip on the shared remaining budget"
    );

    // Folding back: parent's counter advances by the child's work and the
    // breach propagates so the parent's execute() bails loudly next.
    child.fold_child_into(&mut parent);
    assert!(
        parent.ops_executed_for_test() >= 90 + 11,
        "parent must account the child's work, got {}",
        parent.ops_executed_for_test()
    );
    assert!(
        parent.budget_status().is_some(),
        "a child breach must propagate to the parent"
    );

    // An already-tripped parent must hand the child a zero allowance so it
    // does no work at all.
    let mut child2 = PageRenderer::new(1, 1, &doc, (1, 0));
    child2.adopt_parent_budget(&parent);
    assert!(
        child2.budget_status().is_some(),
        "child must inherit an already-tripped parent breach"
    );
    let one: Vec<Operator> = vec![Operator::EndPath];
    child2.execute(&one);
    assert_eq!(
        child2.ops_executed_for_test(),
        0,
        "a child of a tripped parent must execute zero ops"
    );
}

// ── unsupported-operator warn-once dedup ──────────────────────────────────

/// A hostile content stream with far more distinct junk operators than the
/// cap must not grow `warned_unknown_ops` without bound: the set is capped
/// at `MAX_WARNED_UNKNOWN_OPS` and the cap-reached flag is set (so the
/// summary warning fires exactly once).  Exact repeats of a tracked keyword
/// must not inflate the set.
#[test]
fn unknown_op_dedup_set_is_bounded_under_adversarial_input() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));
    renderer.set_op_budget_for_test(u64::MAX);
    renderer.set_deadline_for_test(None);

    // Ten times the cap of *distinct* junk keywords, each repeated twice to
    // also exercise the dedup-hit (no-allocation) path.
    let distinct = MAX_WARNED_UNKNOWN_OPS * 10;
    let mut ops: Vec<Operator> = Vec::with_capacity(distinct * 2);
    for i in 0..distinct {
        let kw = format!("junk{i}").into_bytes();
        ops.push(Operator::Unknown(kw.clone().into()));
        ops.push(Operator::Unknown(kw.into()));
    }
    renderer.execute(&ops);

    let (tracked, capped) = renderer.warned_unknown_ops_state_for_test();
    assert_eq!(
        tracked, MAX_WARNED_UNKNOWN_OPS,
        "warned set must be hard-capped, got {tracked}"
    );
    assert!(
        capped,
        "cap-reached flag must be set so the summary warning fires"
    );
}

/// The first occurrence of every distinct unsupported operator (below the
/// cap) is tracked — proving the first-occurrence WARN still surfaces and
/// the dedup never swallows the signal that content may be incomplete.
#[test]
fn unknown_op_first_occurrence_is_tracked_per_keyword() {
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));

    // Three distinct keywords, the first repeated three times.
    renderer.execute(&[
        Operator::Unknown(b"foo"[..].into()),
        Operator::Unknown(b"foo"[..].into()),
        Operator::Unknown(b"foo"[..].into()),
        Operator::Unknown(b"bar"[..].into()),
        Operator::Unknown(b"baz"[..].into()),
    ]);

    let (tracked, capped) = renderer.warned_unknown_ops_state_for_test();
    assert_eq!(tracked, 3, "one tracked entry per distinct keyword");
    assert!(!capped, "cap must not trip below MAX_WARNED_UNKNOWN_OPS");
}

/// Each page gets a fresh `PageRenderer`, so the dedup set is inherently
/// per-page.  Verify a freshly constructed renderer starts with an empty
/// set (no cross-page leakage of suppression state).
#[test]
fn unknown_op_dedup_state_is_per_renderer() {
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let renderer = PageRenderer::new(1, 1, &doc, (1, 0));
    assert_eq!(
        renderer.warned_unknown_ops_state_for_test(),
        (0, false),
        "a new per-page renderer must start with an empty, uncapped dedup set"
    );
}

// ── Image clipping ────────────────────────────────────────────────────────

/// Run `content` on a `size × size` white page at 72 dpi and return the
/// red channel of every pixel, row-major.  The page has no resources, so
/// the content must paint through inline images only.
fn render_gray(size: u32, content: &[u8]) -> Vec<u8> {
    render_gray_on(&crate::test_helpers::empty_doc(), (1, 0), size, content)
}

/// [`render_gray`] on page `page_id` of `doc`, whose resources the
/// content may name.
fn render_gray_on(doc: &Document, page_id: ObjectId, size: u32, content: &[u8]) -> Vec<u8> {
    let mut renderer = PageRenderer::new(size, size, doc, page_id);
    renderer.execute(&crate::content::parse(content));
    let stride = renderer.rgb_canvas().stride;
    let data = renderer.rgb_canvas().data();
    (0..size)
        .flat_map(|y| (0..size).map(move |x| (x, y)))
        .map(|(x, y)| data[y as usize * stride + x as usize * 3])
        .collect()
}

// ── Consecutive moveto ────────────────────────────────────────────────────

/// Assert that `px` (16 × 16) is black on the right half and white on the
/// left half: the fill of the rectangle `8 0 8 16` in user space.
fn assert_right_half_filled(px: &[u8]) {
    for y in 0..16 {
        for x in 0..16 {
            let want = if x >= 8 { 0 } else { 255 };
            assert_eq!(px[y * 16 + x], want, "pixel ({x}, {y})");
        }
    }
}

/// An `m` directly after another `m` replaces the lone start point
/// (ISO 32000-1 §8.5.2.1): the subpath starts at `(8, 0)`, not `(0, 0)`.
#[test]
fn consecutive_moveto_replaces_start_point() {
    let px = render_gray(16, b"0 g 0 0 m 8 0 m 16 0 l 16 16 l 8 16 l h f");
    assert_right_half_filled(&px);
}

/// `re` after a lone `m` begins its own subpath at the rectangle's corner;
/// the earlier point is discarded.
#[test]
fn rectangle_after_lone_moveto_discards_the_point() {
    let px = render_gray(16, b"0 g 0 0 m 8 0 8 16 re f");
    assert_right_half_filled(&px);
}

/// `x y m h` closes a one-point subpath; the next `m` starts a subpath
/// after it instead of replacing it, so each round-capped dot of one `S`
/// is painted (ISO 32000-1 §8.5.3.2), and so is a dot before a line.
#[test]
fn closed_dots_before_moveto_are_all_stroked() {
    let px = render_gray(100, b"1 J 10 w 0 g 20 50 m h 50 50 m h 80 50 m h S");
    for x in [20, 50, 80] {
        assert_eq!(px[50 * 100 + x], 0, "dot at x = {x}");
    }
    for x in [35, 65] {
        assert_eq!(px[50 * 100 + x], 255, "gap at x = {x}");
    }

    let px = render_gray(100, b"1 J 10 w 0 g 20 50 m h 50 50 m 90 50 l S");
    assert_eq!(px[50 * 100 + 20], 0, "dot before the line");
    assert_eq!(px[50 * 100 + 35], 255, "gap between dot and line");
    assert_eq!(px[50 * 100 + 70], 0, "line");
}

/// A segment operator after `h` starts a new subpath at the closed
/// subpath's first point (ISO 32000-1 §8.5.2.1) instead of being dropped,
/// after a polygon and after a dot.
#[test]
fn segment_after_closepath_starts_at_the_subpath_start() {
    let px = render_gray(100, b"0 J 4 w 0 g 10 50 m 30 50 l 30 70 l h 90 50 l S");
    for x in [40, 60, 85] {
        assert_eq!(px[50 * 100 + x], 0, "line at x = {x}");
    }

    let px = render_gray(100, b"1 J 10 w 0 g 20 50 m h 80 50 l S");
    for x in [20, 50, 80] {
        assert_eq!(px[50 * 100 + x], 0, "dot and line at x = {x}");
    }

    let px = render_gray(
        100,
        b"0 J 4 w 0 g 10 50 m 30 50 l 30 70 l h 50 50 70 50 90 50 c S",
    );
    assert_eq!(px[50 * 100 + 60], 0, "curve after closepath");
}

/// A 2×2 all-black `DeviceGray` inline image stretched over the whole
/// 8 pt page.  Without a clip it would blacken every pixel.
const BLACK_IMAGE_OVER_PAGE: &[u8] =
    b"q 8 0 0 8 0 0 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\x00\x00\x00 EI Q";

#[test]
fn image_blit_honours_rectangular_clip() {
    let content = [
        b"q 0 0 4 8 re W n ".as_slice(),
        BLACK_IMAGE_OVER_PAGE,
        b" Q",
    ]
    .concat();
    let px = render_gray(8, &content);
    for y in 0..8 {
        for x in 0..8 {
            let want = if x < 4 { 0 } else { 255 };
            assert_eq!(px[y * 8 + x], want, "pixel ({x}, {y})");
        }
    }
}

/// An L-shaped path clip over a black image: the image shows through the
/// L only.  The clip's edges lie on pixel boundaries, so its exact-area
/// coverage leaves no partial pixel.
#[test]
fn image_blit_honours_path_clip() {
    let content = [
        b"q 0 0 m 8 0 l 8 4 l 4 4 l 4 8 l 0 8 l h W n ".as_slice(),
        BLACK_IMAGE_OVER_PAGE,
        b" Q",
    ]
    .concat();
    let px = render_gray(8, &content);
    for y in 0..8 {
        for x in 0..8 {
            let want = if y < 4 && x >= 4 { 255 } else { 0 };
            assert_eq!(px[y * 8 + x], want, "pixel ({x}, {y})");
        }
    }
}

/// The line width is a user-space distance: under a 4× CTM a 1-unit
/// horizontal stroke covers 4 device rows, centred on the path.
#[test]
fn stroke_width_scales_with_ctm() {
    let px = render_gray(16, b"4 0 0 4 0 0 cm 0 G 1 w 0 2 m 4 2 l S");
    let dark: Vec<usize> = (0..16).filter(|&y| px[y * 16 + 8] < 128).collect();
    assert_eq!(dark, [6, 7, 8, 9], "stroke rows at x = 8");
}

// ── Colorant /None ────────────────────────────────────────────────────────

/// Page `(4, 0)` naming `/N` = `[/Separation /None …]`, `/A` =
/// `[/Separation /All …]`, `/NN` = `[/DeviceN [/None /None] …]` and
/// `/NC` = `[/DeviceN [/None /Cyan] …]`, all over `DeviceGray`, where
/// a tint of 1 in the first colorant is black, and `/I`, an `Indexed`
/// space whose index 0 is black and 1 white.
fn none_colorant_doc() -> Document {
    const PS: &str = "{ pop 1 exch sub }";
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ColorSpace << \
             /N [/Separation /None /DeviceGray 5 0 R] \
             /A [/Separation /All /DeviceGray 5 0 R] \
             /NN [/DeviceN [/None /None] /DeviceGray 6 0 R] \
             /NC [/DeviceN [/None /Cyan] /DeviceGray 6 0 R] \
             /I [/Indexed /DeviceGray 1 <00ff>] >> >> >>"
                .to_owned(),
        ),
        (
            5,
            "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>".to_owned(),
        ),
        (
            6,
            format!(
                "<< /FunctionType 4 /Domain [0 1 0 1] /Range [0 1] /Length {} >>\n\
                 stream\n{PS}\nendstream",
                PS.len()
            ),
        ),
    ])
}

fn render_none(content: &[u8]) -> Vec<u8> {
    render_gray_on(&none_colorant_doc(), (4, 0), 8, content)
}

#[test]
fn separation_none_paints_nothing() {
    let fill = render_none(b"/N cs 1 scn 0 0 8 8 re f");
    assert!(fill.iter().all(|&v| v == 255), "fill painted: {fill:?}");
    let stroke = render_none(b"/N CS 1 SCN 4 w 0 4 m 8 4 l S");
    assert!(
        stroke.iter().all(|&v| v == 255),
        "stroke painted: {stroke:?}"
    );
    let stencil =
        render_none(b"/N cs 1 scn q 8 0 0 8 0 0 cm BI /W 1 /H 1 /IM true /BPC 1 ID \x00 EI Q");
    assert!(
        stencil.iter().all(|&v| v == 255),
        "stencil painted: {stencil:?}"
    );
}

#[test]
fn separation_all_paints_its_tint() {
    let px = render_none(b"/A cs 1 scn 0 0 8 8 re f");
    assert!(px.iter().all(|&v| v == 0), "got {px:?}");
}

#[test]
fn device_n_paints_nothing_only_when_every_colorant_is_none() {
    let none = render_none(b"/NN cs 1 0 scn 0 0 8 8 re f");
    assert!(none.iter().all(|&v| v == 255), "got {none:?}");
    let cyan = render_none(b"/NC cs 1 0 scn 0 0 8 8 re f");
    assert!(cyan.iter().all(|&v| v == 0), "got {cyan:?}");
}

/// `cs` and `CS` set the current colour to the new space's initial
/// colour (PDF §8.6.8): black for a device space, a tint of 1 for a
/// `Separation`, index 0 for an `Indexed` space, and no pattern — which
/// paints nothing — for a `Pattern` space.
#[test]
fn selecting_a_colour_space_sets_its_initial_colour() {
    for content in [
        b"1 g /DeviceRGB cs 0 0 8 8 re f".as_slice(),
        b"1 g /A cs 0 0 8 8 re f",
        b"1 g /I cs 0 0 8 8 re f",
        b"1 G /DeviceRGB CS 8 w 0 4 m 8 4 l S",
        b"1 G /A CS 8 w 0 4 m 8 4 l S",
    ] {
        let px = render_none(content);
        assert!(
            px.iter().all(|&v| v == 0),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
    // 0 0 0 1 in the process-ink model of DeviceCMYK.
    let k = render_none(b"0 0 0 1 k 0 0 8 8 re f");
    assert_eq!(render_none(b"1 g /DeviceCMYK cs 0 0 8 8 re f"), k);
    for content in [
        b"0 g /Pattern cs 0 0 8 8 re f".as_slice(),
        b"0 G /Pattern CS 8 w 0 4 m 8 4 l S",
        b"0 g /Pattern cs 0.5 sc 0 0 8 8 re f",
    ] {
        let px = render_none(content);
        assert!(
            px.iter().all(|&v| v == 255),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
}

/// `g` and `G` select `DeviceGray` (PDF §8.6.8), leaving the `/None` space.
#[test]
fn device_colour_operators_leave_a_none_space() {
    let fill = render_none(b"/N cs 1 scn 0 g 0 0 8 8 re f");
    assert!(fill.iter().all(|&v| v == 0), "got {fill:?}");
    let stroke = render_none(b"/N CS 1 SCN 0 G 8 w 0 4 m 8 4 l S");
    assert!(stroke.iter().all(|&v| v == 0), "got {stroke:?}");
}

// ── Default colour spaces ─────────────────────────────────────────────────

/// Page `(4, 0)` whose `/ColorSpace` resources hold `/DefaultGray` =
/// `default_gray`.
fn default_gray_doc(default_gray: &str) -> Document {
    crate::test_helpers::make_doc_with_objects(&[(
        4,
        format!("<< /Type /Page /Resources << /ColorSpace << /DefaultGray {default_gray} >> >> >>"),
    )])
}

/// A linear (`/Gamma 1`) D65 `CalGray` space: a value of 0.5 is half
/// luminance, 188 after sRGB encoding, where `DeviceGray` 0.5 is 128.
const LINEAR_CAL_GRAY: &str = "[/CalGray << /WhitePoint [0.9505 1 1.089] /Gamma 1 >>]";

/// `DefaultGray` replaces `DeviceGray` whether it is selected by `cs`,
/// `CS`, `g` or `G` (PDF §8.6.5.6).
#[test]
fn default_gray_replaces_every_selection_of_device_gray() {
    let doc = default_gray_doc(LINEAR_CAL_GRAY);
    for content in [
        b"0.5 g 0 0 8 8 re f".as_slice(),
        b"/DeviceGray cs 0.5 sc 0 0 8 8 re f",
        b"0.5 G 8 w 0 4 m 8 4 l S",
        b"/DeviceGray CS 0.5 SC 8 w 0 4 m 8 4 l S",
    ] {
        let px = render_gray_on(&doc, (4, 0), 8, content);
        assert!(
            px.iter().all(|v| (186..=189).contains(v)),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
}

/// The underlying space of an uncoloured pattern takes the default
/// space too (PDF §8.6.5.6): a tint of 0.5 paints 188 in the linear
/// `/DefaultGray`.
#[test]
fn an_uncoloured_pattern_tint_takes_the_default_space() {
    const CELL: &str = "0 0 8 8 re f";
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            format!(
                "<< /Type /Page /Resources << /ColorSpace << /DefaultGray {LINEAR_CAL_GRAY} \
                 /PG [/Pattern /DeviceGray] >> /Pattern << /U 5 0 R >> >> >>"
            ),
        ),
        (
            5,
            format!(
                "<< /PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 8 8] \
                 /XStep 8 /YStep 8 /Length {} >>\nstream\n{CELL}\nendstream",
                CELL.len()
            ),
        ),
    ]);
    let px = render_gray_on(&doc, (4, 0), 8, b"/PG cs 0.5 /U scn 0 0 8 8 re f");
    assert!(px.iter().all(|v| (186..=189).contains(v)), "got {px:?}");
}

/// Page `(4, 0)`, whose resources map `/DefaultGray` to `default_gray`,
/// with the 1×1 `DeviceGray` image `/Im` of sample 0x80 (object 5) and
/// the form `/F` (object 6), whose own resources name the same image and
/// no default space.  The form draws `/Im` over the right half of an
/// 8 pt page.
fn image_in_two_contexts_doc(default_gray: &str) -> Document {
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            format!(
                "<< /Type /Page /Resources << /ColorSpace << /DefaultGray {default_gray} >> \
                 /XObject << /Im 5 0 R /F 6 0 R >> >> >>"
            ),
        ),
        (
            5,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 1 /Height 1 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                "80>",
            ),
        ),
        (
            6,
            stream_object(
                "/Type /XObject /Subtype /Form /BBox [0 0 8 8] \
                 /Resources << /XObject << /Im 5 0 R >> >>",
                "q 4 0 0 8 4 0 cm /Im Do Q",
            ),
        ),
    ])
}

/// An image decoded under the page's `/DefaultGray` is not drawn from
/// that decode in a form whose resources have no default space: each
/// half of the page shows the image in its own context's colour space.
#[test]
fn image_decode_is_kept_per_default_space_context() {
    let doc = image_in_two_contexts_doc(LINEAR_CAL_GRAY);
    for content in [
        b"q 4 0 0 8 0 0 cm /Im Do Q /F Do".as_slice(),
        b"/F Do q 4 0 0 8 0 0 cm /Im Do Q",
    ] {
        let px = render_gray_on(&doc, (4, 0), 8, content);
        let (left, right): (Vec<_>, Vec<_>) =
            px.chunks(4).enumerate().partition(|(i, _)| i % 2 == 0);
        let content = String::from_utf8_lossy(content);
        assert!(
            left.iter()
                .flat_map(|(_, c)| c.iter())
                .all(|v| (186..=189).contains(v)),
            "{content}: the page's draw takes DefaultGray: {px:?}"
        );
        assert!(
            right.iter().flat_map(|(_, c)| c.iter()).all(|&v| v == 128),
            "{content}: the form's draw is DeviceGray: {px:?}"
        );
    }
}

/// Pages `(4, 0)` and `(5, 0)`, each naming the 2×2 `DeviceGray` image
/// `/Im` (object 6), whose stream holds two of its four samples, and the
/// image `/Bad` (object 7), whose stream does not decode.
fn images_on_two_pages_doc() -> Document {
    let page = "<< /Type /Page /Resources << /XObject << /Im 6 0 R /Bad 7 0 R >> >> >>";
    crate::test_helpers::make_doc_with_objects(&[
        (4, page.to_owned()),
        (5, page.to_owned()),
        (
            6,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                "40C0>",
            ),
        ),
        (
            7,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
                "not a zlib stream",
            ),
        ),
    ])
}

const DRAW_TWO_IMAGES: &[u8] = b"q 8 0 0 8 0 0 cm /Im Do /Bad Do Q";

/// Pages drawing an image from the document's shared decodes render and
/// report it as pages decoding it themselves do: the same pixels, and the
/// partial-decode and failure diagnostics on every page, whether the
/// first page still holds its decode when the next asks or not.
#[test]
fn shared_image_decodes_render_and_report_as_page_decodes() {
    let doc = images_on_two_pages_doc();
    let page = |id: ObjectId, images: Option<&Arc<super::super::DocumentImages>>| {
        let mut renderer = PageRenderer::new(8, 8, &doc, id);
        if let Some(images) = images {
            renderer.set_document_images(Arc::clone(images));
        }
        renderer.execute(&crate::content::parse(DRAW_TWO_IMAGES));
        renderer
    };
    let output = |renderer: PageRenderer<'_>| {
        let (bitmap, diag) = renderer.finish();
        (bitmap.data().to_vec(), diag.image_failures)
    };
    let alone = output(page((4, 0), None));
    assert_eq!(alone.1.len(), 2, "{:?}", alone.1);
    assert!(alone.1.iter().any(|f| f.partial), "{:?}", alone.1);
    assert!(alone.1.iter().any(|f| !f.partial), "{:?}", alone.1);

    // The first page's decode is gone when the second page asks.
    let images: Arc<super::super::DocumentImages> = Arc::default();
    assert_eq!(output(page((4, 0), Some(&images))), alone);
    assert_eq!(images.kept_bytes(), 0, "one page's images are not kept");
    for id in [(5, 0), (4, 0), (5, 0)] {
        assert_eq!(output(page(id, Some(&images))), alone, "page {id:?}");
    }
    assert_eq!(images.kept_bytes(), 4, "the 2×2 image is kept once");

    // The first page still holds its decode when the second page asks.
    let images: Arc<super::super::DocumentImages> = Arc::default();
    let first = page((4, 0), Some(&images));
    let second = page((5, 0), Some(&images));
    assert_eq!(images.kept_bytes(), 4);
    assert_eq!(output(second), alone);
    assert_eq!(output(first), alone);
    assert_eq!(output(page((5, 0), Some(&images))), alone);
    assert_eq!(images.kept_bytes(), 4);
}

/// A decode whose colours its page's remaining tint-transform work
/// curtailed is not shared: a later page converts the image exactly, as it
/// does alone.  The 1×1 `Separation` image's tint 104/255 steps to 1 at
/// 0.4, between the lattice nodes 90 and 105.
#[test]
fn a_decode_the_page_budget_curtailed_is_not_shared() {
    let page = "<< /Type /Page /Resources << /XObject << /Im 6 0 R >> >> >>";
    let program = "{0.4 ge {1} {0} ifelse}";
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (4, page.to_owned()),
        (5, page.to_owned()),
        (
            6,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 1 /Height 1 \
                 /ColorSpace [/Separation /Step /DeviceGray 7 0 R] \
                 /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                "68>",
            ),
        ),
        (
            7,
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {} >>\n\
                 stream\n{program}\nendstream",
                program.len()
            ),
        ),
    ]);
    let cost = crate::resources::colorspace::resolve(
        &doc,
        &pdf::Object::Array(vec![
            pdf::Object::Name(b"Separation".to_vec()),
            pdf::Object::Name(b"Step".to_vec()),
            pdf::Object::Name(b"DeviceGray".to_vec()),
            pdf::Object::Reference((7, 0)),
        ]),
    )
    .conversion_cost();
    let draw = crate::content::parse(b"q 8 0 0 8 0 0 cm /Im Do Q");
    let render = |id: ObjectId, images: &Arc<super::super::DocumentImages>, work: Option<u64>| {
        let mut renderer = PageRenderer::new(8, 8, &doc, id);
        renderer.set_document_images(Arc::clone(images));
        if let Some(work) = work {
            renderer.page.memos.tint = std::rc::Rc::new(
                crate::resources::image::colorspace::TintBudget::with_work(work),
            );
        }
        renderer.execute(&draw);
        renderer
    };
    let pixels = |renderer: PageRenderer<'_>| renderer.finish().0.data().to_vec();

    let alone = pixels(render((5, 0), &Arc::default(), None));
    let images: Arc<super::super::DocumentImages> = Arc::default();
    let curtailed = render((4, 0), &images, Some(18 * cost));
    assert_eq!(curtailed.page.memos.tint.curtailments(), 1);
    let second = render((5, 0), &images, None);
    let curtailed = pixels(curtailed);
    assert_ne!(curtailed, alone, "the lattice interpolates across the step");
    assert_eq!(pixels(second), alone, "the curtailed decode is not shared");
    assert_eq!(
        images.kept_bytes(),
        1,
        "the second page's exact decode is kept"
    );
}

/// Pages `(4, 0)` and `(5, 0)` drawing the 2×2 `DeviceGray` image `/Im`
/// (object 6) of hex samples `samples`.
fn image_doc(samples: &str) -> Document {
    let page = "<< /Type /Page /Resources << /XObject << /Im 6 0 R >> >> >>";
    crate::test_helpers::make_doc_with_objects(&[
        (4, page.to_owned()),
        (5, page.to_owned()),
        (
            6,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                &format!("{samples}>"),
            ),
        ),
    ])
}

/// A document image store given to the renderer of a second document,
/// whose image has the object number of one the store keeps, is ignored:
/// the second document draws its own image, not the first's.
#[test]
fn an_image_store_serves_one_document() {
    let first = image_doc("00000000");
    let second = image_doc("FFFFFFFF");
    let render = |doc: &Document, id: ObjectId, images: &Arc<super::super::DocumentImages>| {
        let mut renderer = PageRenderer::new(8, 8, doc, id);
        renderer.set_document_images(Arc::clone(images));
        renderer.execute(&crate::content::parse(b"q 8 0 0 8 0 0 cm /Im Do Q"));
        renderer.finish().0.data().to_vec()
    };
    let images: Arc<super::super::DocumentImages> = Arc::default();
    for id in [(4, 0), (5, 0)] {
        assert!(render(&first, id, &images).iter().all(|&b| b == 0));
    }
    assert_eq!(images.kept_bytes(), 4, "the first document's image is kept");
    for id in [(4, 0), (5, 0)] {
        let page = render(&second, id, &images);
        assert!(page.iter().all(|&b| b == 255), "page {id:?}: {page:?}");
    }
    assert_eq!(images.kept_bytes(), 4);
}

/// Pages whose resources share one `/ColorSpace` dictionary defining a
/// default space share the decodes of an image drawn under it.
#[test]
fn pages_sharing_default_spaces_share_image_decodes() {
    let page = "<< /Type /Page /Resources << /XObject << /Im 6 0 R >> /ColorSpace 7 0 R >> >>";
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (4, page.to_owned()),
        (5, page.to_owned()),
        (
            6,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                "40C0>",
            ),
        ),
        (
            7,
            "<< /DefaultGray [/CalGray << /WhitePoint [0.9505 1 1.089] >>] >>".to_owned(),
        ),
    ]);
    let images: Arc<super::super::DocumentImages> = Arc::default();
    for id in [(4, 0), (5, 0)] {
        let mut renderer = PageRenderer::new(8, 8, &doc, id);
        renderer.set_document_images(Arc::clone(&images));
        renderer.execute(&crate::content::parse(b"q 8 0 0 8 0 0 cm /Im Do Q"));
        let _ = renderer.finish();
    }
    assert_eq!(images.kept_bytes(), 4, "the 2×2 image is kept once");
}

/// The source-resolution hint of a full-page image is its width in samples
/// over the page width in inches, whatever the render resolution: 300
/// samples across a 100 pt page are 216 PPI, at 2 px/pt as at 1.
#[test]
fn source_ppi_hint_is_the_image_width_over_the_page_width() {
    let samples = "80".repeat(300) + ">";
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /XObject << /Im 5 0 R >> >> >>".to_owned(),
        ),
        (
            5,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 300 /Height 1 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                &samples,
            ),
        ),
    ]);
    let geom = PageGeometry {
        width_pts: 100.0,
        height_pts: 50.0,
        rotate_cw: 0,
        user_unit: 1.0,
        origin_x: 0.0,
        origin_y: 0.0,
        media_box: None,
        crop_box: None,
    };
    for scale in [1.0, 2.0] {
        let view = PageView::whole(&geom, (scale, scale));
        let mut renderer = PageRenderer::with_view(&view, &doc, (4, 0));
        renderer.execute(&crate::content::parse(b"q 100 0 0 50 0 0 cm /Im Do Q"));
        let ppi = renderer
            .finish()
            .1
            .source_ppi_hint
            .expect("an image was drawn");
        assert!((ppi - 216.0).abs() < 1e-3, "scale {scale}: got {ppi}");
    }
}

/// The hint of an image drawn through a stencil `/Mask` wider than its
/// samples is the mask's: 100 samples under a 400-sample mask across a
/// 100 pt page are 288 PPI.
#[test]
fn source_ppi_hint_takes_a_wider_mask() {
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /XObject << /Im 5 0 R >> >> >>".to_owned(),
        ),
        (
            5,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 100 /Height 1 /Mask 6 0 R \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /ASCIIHexDecode",
                &("80".repeat(100) + ">"),
            ),
        ),
        (
            6,
            stream_object(
                "/Type /XObject /Subtype /Image /Width 400 /Height 1 /ImageMask true \
                 /Filter /ASCIIHexDecode",
                &("00".repeat(50) + ">"),
            ),
        ),
    ]);
    let geom = PageGeometry {
        width_pts: 100.0,
        height_pts: 50.0,
        rotate_cw: 0,
        user_unit: 1.0,
        origin_x: 0.0,
        origin_y: 0.0,
        media_box: None,
        crop_box: None,
    };
    let view = PageView::whole(&geom, (1.0, 1.0));
    let mut renderer = PageRenderer::with_view(&view, &doc, (4, 0));
    renderer.execute(&crate::content::parse(b"q 100 0 0 50 0 0 cm /Im Do Q"));
    let ppi = renderer
        .finish()
        .1
        .source_ppi_hint
        .expect("an image was drawn");
    assert!((ppi - 288.0).abs() < 1e-3, "got {ppi}");
}

/// A font store bound to one document is refused by the renderer of
/// another, whose fonts stay its own.
#[test]
fn a_document_font_store_serves_one_document() {
    let a = crate::test_helpers::empty_doc();
    let b = crate::test_helpers::empty_doc();
    let fonts: Arc<super::super::DocumentFonts> = Arc::default();
    let mut on_a = PageRenderer::new(8, 8, &a, (1, 0));
    on_a.set_document_fonts(Arc::clone(&fonts));
    assert!(Arc::ptr_eq(on_a.font_cache.document_fonts(), &fonts));
    let mut on_b = PageRenderer::new(8, 8, &b, (1, 0));
    on_b.set_document_fonts(Arc::clone(&fonts));
    assert!(!Arc::ptr_eq(on_b.font_cache.document_fonts(), &fonts));
}

/// A default space of the wrong component count leaves the device space
/// in effect.
#[test]
fn default_space_of_another_component_count_is_ignored() {
    let doc = default_gray_doc("[/CalRGB << /WhitePoint [0.9505 1 1.089] >>]");
    let px = render_gray_on(&doc, (4, 0), 8, b"0.5 g 0 0 8 8 re f");
    assert!(px.iter().all(|&v| v == 128), "got {px:?}");
}

// ── Transfer functions ────────────────────────────────────────────────────

/// Page `(4, 0)` with `ExtGState` `/Inv` = `<< /TR 5 0 R >>` and `/Id` =
/// `<< /TR /Identity >>`, where object 5 inverts its input.
fn transfer_doc() -> Document {
    const PS: &str = "{ 1 exch sub }";
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ExtGState << \
             /Inv << /TR 5 0 R >> /Id << /TR /Identity >> >> >> >>"
                .to_owned(),
        ),
        (
            5,
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {} >>\n\
                 stream\n{PS}\nendstream",
                PS.len()
            ),
        ),
    ])
}

fn render_transfer(content: &[u8]) -> Vec<u8> {
    render_gray_on(&transfer_doc(), (4, 0), 8, content)
}

/// Fills, strokes and image samples map through the transfer function
/// (PDF §10.5): 0.2 gray (51) paints 204.
#[test]
fn transfer_function_maps_painted_colours() {
    for content in [
        b"/Inv gs 0.2 g 0 0 8 8 re f".as_slice(),
        b"/Inv gs 0.2 G 8 w 0 4 m 8 4 l S",
        b"/Inv gs q 8 0 0 8 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x33 EI Q",
    ] {
        let px = render_transfer(content);
        assert!(
            px.iter().all(|&v| v == 204),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
}

/// The transfer function is graphics state: `Q` and `/TR /Identity`
/// both end it.
#[test]
fn transfer_function_is_restored_and_reset() {
    let restored = render_transfer(b"q /Inv gs Q 0.2 g 0 0 8 8 re f");
    assert!(restored.iter().all(|&v| v == 51), "got {restored:?}");
    let reset = render_transfer(b"/Inv gs /Id gs 0.2 g 0 0 8 8 re f");
    assert!(reset.iter().all(|&v| v == 51), "got {reset:?}");
}

/// The transfer function maps the object's colour, not the composited
/// result: black under an inverting transfer paints white everywhere,
/// including the partially covered edge pixels of a fill.
#[test]
fn transfer_function_leaves_the_backdrop_alone() {
    let px = render_transfer(b"/Inv gs 0 g 0.5 0.5 6.3 6.3 re f");
    assert!(px.iter().all(|&v| v == 255), "got {px:?}");
}

/// The stroke of a translucent fill-and-stroke covers the pixels its
/// shape covers whatever its paint: a shading-pattern stroke, and a white
/// stroke inverted to black by the transfer function, both paint black at
/// half opacity over the white page.
#[test]
fn translucent_fill_and_stroke_coverage_ignores_the_stroke_paint() {
    const PS: &str = "{ 1 exch sub }";
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ExtGState << /H << /CA 0.5 >> \
             /HInv << /CA 0.5 /TR 5 0 R >> >> \
             /Pattern << /P << /PatternType 2 /Shading << /ShadingType 2 \
             /ColorSpace /DeviceGray /Coords [0 0 8 0] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >> \
             /Extend [true true] >> >> >> >> >>"
                .to_owned(),
        ),
        (
            5,
            stream_object("/FunctionType 4 /Domain [0 1] /Range [0 1]", PS),
        ),
    ]);
    for content in [
        b"/H gs /Pattern CS /P SCN 8 w 0 4 m 8 4 l B".as_slice(),
        b"/HInv gs 1 G 8 w 0 4 m 8 4 l B",
    ] {
        let px = render_gray_on(&doc, (4, 0), 8, content);
        assert!(
            px.iter().all(|v| (126..=129).contains(v)),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
}

/// A stroke thinner than a device pixel is widened to one pixel: a
/// 0.1-unit rule centred in a pixel row paints that row solid.
#[test]
fn thin_stroke_widens_to_one_device_pixel() {
    let px = render_gray(16, b"0 G 0.1 w 0 4.5 m 16 4.5 l S");
    let column: Vec<u8> = (0..16).map(|y| px[y * 16 + 8]).collect();
    assert_eq!(column[11], 0, "rule row solid, column {column:?}");
    assert!(
        column
            .iter()
            .enumerate()
            .all(|(y, &g)| (10..=12).contains(&y) || g == 255),
        "no paint beyond the rule's neighbour rows, column {column:?}"
    );
}

/// A negative line width strokes as its magnitude, widened to one
/// device pixel like any thin stroke.
#[test]
fn negative_thin_stroke_widens_to_one_device_pixel() {
    let px = render_gray(16, b"0 G -0.1 w 0 4.5 m 16 4.5 l S");
    assert_eq!(px[11 * 16 + 8], 0, "rule row solid");
}

/// An image whose bounding box misses the clip entirely paints nothing.
#[test]
fn image_blit_outside_clip_paints_nothing() {
    let content = [
        b"q 0 0 1 1 re W n q 4 0 0 4 4 4 cm ".as_slice(),
        b"BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\x00\x00\x00 EI Q Q",
    ]
    .concat();
    let px = render_gray(8, &content);
    assert!(px.iter().all(|&g| g == 255), "no pixel may be painted");
}

// ── Shadings and patterns: /None, default spaces, transfer ───────────────

/// Page `(4, 0)` whose `/ColorSpace` resources are `color_spaces`, with
/// the axial shading `/Sh` (and the shading pattern `/P` over it) of the
/// constant `value` in the colour space `shading_space`, the coloured
/// tiling pattern `/T` painting 0.2 gray, and the inverting transfer
/// `ExtGState` `/Inv`.
fn shading_doc(color_spaces: &str, shading_space: &str, value: f64) -> Document {
    const PS: &str = "{ 1 exch sub }";
    const CELL: &str = "0.2 g 0 0 8 8 re f";
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            format!(
                "<< /Type /Page /Resources << /ColorSpace << {color_spaces} >> \
                 /Shading << /Sh 5 0 R >> /Pattern << /P 6 0 R /T 7 0 R >> \
                 /ExtGState << /Inv << /TR 8 0 R >> >> >> >>"
            ),
        ),
        (
            5,
            format!(
                "<< /ShadingType 2 /ColorSpace {shading_space} /Coords [0 0 8 0] \
                 /Function 9 0 R /Extend [true true] >>"
            ),
        ),
        (6, "<< /PatternType 2 /Shading 5 0 R >>".to_owned()),
        (
            7,
            format!(
                "<< /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 8 8] \
                 /XStep 8 /YStep 8 /Length {} >>\nstream\n{CELL}\nendstream",
                CELL.len()
            ),
        ),
        (
            8,
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {} >>\n\
                 stream\n{PS}\nendstream",
                PS.len()
            ),
        ),
        (
            9,
            format!("<< /FunctionType 2 /Domain [0 1] /C0 [{value}] /C1 [{value}] /N 1 >>"),
        ),
    ])
}

/// A shading in a space whose colorants are all `/None` paints nothing,
/// through `sh` and through a shading pattern alike.
#[test]
fn shading_in_a_none_space_paints_nothing() {
    let doc = shading_doc("", "[/Separation /None /DeviceGray 9 0 R]", 0.2);
    for content in [b"/Sh sh".as_slice(), b"/Pattern cs /P scn 0 0 8 8 re f"] {
        let px = render_gray_on(&doc, (4, 0), 8, content);
        assert!(
            px.iter().all(|&v| v == 255),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
}

/// A shading in `DeviceGray` takes the `/DefaultGray` of the resources
/// in effect (PDF §8.6.5.6): 0.5 in the linear space is 188, not 128.
#[test]
fn shading_takes_the_default_colour_space() {
    let doc = shading_doc(
        &format!("/DefaultGray {LINEAR_CAL_GRAY}"),
        "/DeviceGray",
        0.5,
    );
    for content in [b"/Sh sh".as_slice(), b"/Pattern cs /P scn 0 0 8 8 re f"] {
        let px = render_gray_on(&doc, (4, 0), 8, content);
        assert!(
            px.iter().all(|v| (186..=189).contains(v)),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
}

/// A shading and a tiling pattern paint through the transfer function
/// in effect (PDF §10.5): 0.2 gray (51) paints 204 under the inverting
/// transfer, whether painted by `sh`, a shading pattern or a tiling
/// pattern.
#[test]
fn shadings_and_patterns_map_through_the_transfer_function() {
    let doc = shading_doc("", "/DeviceGray", 0.2);
    for content in [
        b"/Inv gs /Sh sh".as_slice(),
        b"/Inv gs /Pattern cs /P scn 0 0 8 8 re f",
        b"/Inv gs /Pattern cs /T scn 0 0 8 8 re f",
        b"/Inv gs /Pattern CS /T SCN 8 w 0 4 m 8 4 l S",
    ] {
        let px = render_gray_on(&doc, (4, 0), 8, content);
        assert!(
            px.iter().all(|&v| v == 204),
            "{}: {px:?}",
            String::from_utf8_lossy(content)
        );
    }
    let px = render_gray_on(&doc, (4, 0), 8, b"/Pattern cs /T scn 0 0 8 8 re f");
    assert!(px.iter().all(|&v| v == 51), "without the transfer: {px:?}");
}

// ── Nested content streams ───────────────────────────────────────────────

/// A stream object `<< dict >>` holding `content`.
fn stream_object(dict: &str, content: &str) -> String {
    format!(
        "<< {dict} /Length {} >>\nstream\n{content}\nendstream",
        content.len()
    )
}

/// Page `(4, 0)` drawing the form `/F` of content `form`, and the Type 3
/// font `/T` whose glyph `a` has the description `glyph`.
fn nested_stream_doc(form: &str, glyph: &str) -> Document {
    crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /XObject << /F 5 0 R >> \
             /Font << /T 6 0 R >> >> >>"
                .to_owned(),
        ),
        (
            5,
            stream_object("/Type /XObject /Subtype /Form /BBox [0 0 8 8]", form),
        ),
        (
            6,
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
             /FontMatrix [1 0 0 1 0 0] /CharProcs << /a 7 0 R >> \
             /Encoding << /Type /Encoding /Differences [97 /a] >> \
             /FirstChar 97 /LastChar 97 /Widths [1] >>"
                .to_owned(),
        ),
        (7, stream_object("", glyph)),
    ])
}

/// The state a form leaves saved by an unbalanced `q` is discarded with
/// the form: the fill colour it set does not reach the page.
#[test]
fn a_form_s_unbalanced_save_does_not_outlive_it() {
    let doc = nested_stream_doc("1 0 0 rg q", "1 0 d0");
    let px = render_gray_on(&doc, (4, 0), 8, b"/F Do 0 0 8 8 re f");
    assert!(
        px.iter().all(|&v| v == 0),
        "page fill must stay black: {px:?}"
    );
}

/// The `Q`s of a Type 3 glyph description cannot pop the states the
/// page saved: the red fill set before the text is still in effect.
#[test]
fn a_glyph_description_s_restores_cannot_pop_the_page_s_states() {
    let doc = nested_stream_doc("", "1 0 d0 Q Q");
    let px = render_gray_on(
        &doc,
        (4, 0),
        8,
        b"q 1 0 0 rg BT /T 1 Tf (a) Tj ET 0 0 8 8 re f Q",
    );
    assert!(
        px.iter().all(|&v| v == 255),
        "page fill must stay red: {px:?}"
    );
}

/// A document whose page `(4, 0)` names `/C` as `DeviceGray` and draws
/// the resource-less form `/F` (object 5), which paints a 1×1 inline image
/// in `/C` over the page, and the form `/G` (object 6), whose own
/// resources name `/C` as `DeviceRGB` and which draws `/F`.
fn form_memo_doc() -> Document {
    crate::test_helpers::make_doc_with_objects(&form_memo_objects())
}

/// The objects of [`form_memo_doc`], numbered 4 to 6.
fn form_memo_objects() -> Vec<(u32, Vec<u8>)> {
    let stream = |dict: &str, content: &[u8]| {
        let mut body = format!("<< {dict} /Length {} >>\nstream\n", content.len()).into_bytes();
        body.extend_from_slice(content);
        body.extend_from_slice(b"\nendstream");
        body
    };
    vec![
        (
            4,
            b"<< /Type /Page /Resources << /ColorSpace << /C /DeviceGray >> \
              /XObject << /F 5 0 R /G 6 0 R >> >> >>"
                .to_vec(),
        ),
        (
            5,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 8 8]",
                b"q 8 0 0 8 0 0 cm BI /W 1 /H 1 /CS /C /BPC 8 ID \x00\xff\x00 EI Q",
            ),
        ),
        (
            6,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 8 8] /Resources \
                 << /ColorSpace << /C /DeviceRGB >> /XObject << /F 5 0 R >> >>",
                b"/F Do",
            ),
        ),
    ]
}

/// Run `content` on page `(4, 0)` of `doc`, 8 × 8 pixels, and return the
/// renderer.
fn render_forms<'a>(doc: &'a Document, content: &[u8]) -> PageRenderer<'a> {
    let mut renderer = PageRenderer::new(8, 8, doc, (4, 0));
    renderer.execute(&crate::content::parse(content));
    renderer
}

/// The bytes of `renderer`'s RGB canvas.
fn rgb_bytes(renderer: &PageRenderer<'_>) -> Vec<u8> {
    match &renderer.target.canvas {
        super::canvas::PageCanvas::Rgb(bitmap) => bitmap.data().to_vec(),
        super::canvas::PageCanvas::Gray(_)
        | super::canvas::PageCanvas::Rgb16(_)
        | super::canvas::PageCanvas::Ink(_)
        | super::canvas::PageCanvas::Ink16(_) => panic!("an RGB canvas was expected"),
    }
}

/// A form drawn once is not kept; drawn again it is, once per resource
/// context it inherits, and every draw renders as a fresh parse does.
#[test]
fn repeated_forms_are_parsed_once_per_resource_context() {
    let doc = form_memo_doc();
    assert!(
        render_forms(&doc, b"/F Do")
            .page
            .memos
            .form
            .borrow()
            .kept
            .is_empty()
    );

    let fresh = render_forms(&doc, b"/G Do");
    assert_eq!(rgb_bytes(&fresh)[..3], [0, 255, 0], "RGB within /G");

    let repeated = render_forms(&doc, b"/F Do /F Do /G Do /G Do");
    // /F under the page's resources, /G, and /F under /G's resources.
    assert_eq!(repeated.page.memos.form.borrow().kept.len(), 3);
    assert_eq!(rgb_bytes(&repeated), rgb_bytes(&fresh));

    let page_gray = render_forms(&doc, b"/G Do /G Do /F Do /F Do");
    assert_eq!(page_gray.page.memos.form.borrow().kept.len(), 3);
    assert!(
        rgb_bytes(&page_gray).iter().all(|&v| v == 0),
        "the last draw is the gray image of the page's /C"
    );
}

/// A resource-less form, and its inline image's decode, are kept once per
/// `/ColorSpace` dictionary they are drawn under: resource sets sharing a
/// context id but naming different dictionaries keep one each, and
/// contexts naming one dictionary share one.
#[test]
fn a_form_is_kept_per_colour_space_dictionary() {
    let mut objects = form_memo_objects();
    objects.push((7, b"<< /C /DeviceRGB >>".to_vec()));
    objects.push((8, b"<< /C /DeviceGray >>".to_vec()));
    let doc = crate::test_helpers::make_doc_with_objects(&objects);
    let set = |spaces: &[u8]| {
        let mut dict = b"<< /XObject << /F 5 0 R >> /ColorSpace ".to_vec();
        dict.extend_from_slice(spaces);
        dict.extend_from_slice(b" >>");
        pdf::parse_object(&dict, &mut 0).unwrap()
    };
    let (rgb, gray) = (set(b"7 0 R"), set(b"8 0 R"));
    let mut renderer = PageRenderer::new(8, 8, &doc, (4, 0));
    renderer.stream.resources = renderer
        .stream
        .resources
        .with_resources((0, 0), rgb.as_dict().unwrap());
    renderer.execute(&crate::content::parse(b"/F Do /F Do"));
    assert_eq!(
        rgb_bytes(&renderer)[..3],
        [0, 255, 0],
        "RGB under the first set"
    );
    renderer.stream.resources = renderer
        .stream
        .resources
        .with_resources((0, 0), gray.as_dict().unwrap());
    renderer.execute(&crate::content::parse(b"/F Do /F Do"));
    assert!(
        rgb_bytes(&renderer).iter().all(|&v| v == 0),
        "the gray image of the second set"
    );
    assert_eq!(
        renderer.page.memos.form.borrow().kept.len(),
        2,
        "one per dictionary"
    );

    // Two contexts naming one dictionary share the parse.
    renderer.stream.resources = renderer
        .stream
        .resources
        .with_resources((1, 0), gray.as_dict().unwrap());
    renderer.execute(&crate::content::parse(b"/F Do"));
    assert_eq!(
        renderer.page.memos.form.borrow().kept.len(),
        2,
        "the parse is shared"
    );
}

/// Annotations are drawn in the initial graphics state of the vector
/// antialiasing mode selected for the page, not the default mode.
#[test]
fn annotations_clip_in_the_page_s_antialiasing_mode() {
    let doc = crate::test_helpers::empty_doc();
    let mut renderer = PageRenderer::new(8, 8, &doc, (1, 0));
    renderer.set_antialias(true, false);
    renderer.render_annotations((1, 0));
    assert!(!renderer.gstate.current().clip.antialias);
}

/// The clipping outlines of a text object the page left unterminated
/// do not reach the `ET` of an annotation appearance.
#[test]
fn annotations_start_without_the_page_s_pending_text_clip() {
    let doc = crate::test_helpers::empty_doc();
    let mut renderer = PageRenderer::new(8, 8, &doc, (1, 0));
    renderer.text_clip = Some(PixelRect::new(0, 0, 1, 1).expect("non-empty").to_path());
    renderer.render_annotations((1, 0));
    assert!(renderer.text_clip.is_none());
}

/// A stencil drawn through a pattern whose samples cannot hold its
/// dimensions fails as an image, as it does through the colour path,
/// rather than painting the missing samples as uncovered.
#[test]
fn short_stencil_through_a_pattern_is_an_image_failure() {
    use crate::resources::DecodedImage;
    use crate::resources::image::{ImageColorSpace, ImageData, ImageDescriptor, ImageFilter};
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut renderer = PageRenderer::new(4, 4, &doc, (1, 0));
    renderer.gstate.current_mut().ctm = [4.0, 0.0, 0.0, 4.0, 0.0, 0.0];
    renderer.gstate.current_mut().fill_pattern = Some(Arc::from(&b"P0"[..]));
    let stencil = DecodedImage {
        image: ImageDescriptor {
            width: 4,
            height: 4,
            color_space: ImageColorSpace::Mask,
            data: ImageData::Cpu(vec![0; 5]),
            smask: None,
            filter: ImageFilter::Raw,
        },
        source_width: 4,
        source_height: 4,
        interpolate: false,
        own_soft_mask: false,
        partial: None,
        tints: None,
        kept_tints: crate::resources::image::KeptTints::None,
        intent: crate::RenderingIntent::RelativeColorimetric,
    };
    renderer.blit_image(&stencil, Some(b"Im0"));
    let failures = renderer.finish().1.image_failures;
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].reason.contains("short buffer"), "{failures:?}");
}

/// An image that fails the same way at every draw is recorded once.
#[test]
fn repeated_image_failure_is_recorded_once() {
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));
    for _ in 0..3 {
        renderer.record_image_failure(Some(b"Im0"), "broken".to_owned());
    }
    renderer.record_image_failure(Some(b"Im1"), "broken".to_owned());
    let failures = renderer.finish().1.image_failures;
    assert_eq!(failures.len(), 2, "{failures:?}");
}

// ── Ink canvas ────────────────────────────────────────────────────────────

/// Render `content` on page `(4, 0)` of `doc`, `size` pixels square, onto an
/// RGB canvas or, when `ink`, onto an ink canvas; the finished RGB bytes.
fn render_canvas(doc: &Document, size: u32, content: &[u8], ink: bool) -> Vec<u8> {
    let mut renderer = if ink {
        PageRenderer::new_ink(size, size, doc, (4, 0))
    } else {
        PageRenderer::new(size, size, doc, (4, 0))
    };
    renderer.execute(&crate::content::parse(content));
    renderer.finish().0.data().to_vec()
}

/// Assert that `content` renders on the ink canvas within `tolerance` per
/// channel of the RGB canvas, and that it paints something.
fn assert_ink_matches_rgb(doc: &Document, content: &[u8], tolerance: u8) {
    let rgb = render_canvas(doc, 10, content, false);
    let ink = render_canvas(doc, 10, content, true);
    assert_eq!(rgb.len(), ink.len());
    assert!(
        rgb.iter().any(|&v| v != u8::MAX),
        "{} paints",
        String::from_utf8_lossy(content)
    );
    for (i, (&a, &b)) in rgb.iter().zip(&ink).enumerate() {
        assert!(
            a.abs_diff(b) <= tolerance,
            "{}: byte {i}: RGB canvas {a}, ink canvas {b}",
            String::from_utf8_lossy(content)
        );
    }
}

#[test]
fn ink_canvas_blank_page_is_white() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(4, "<< /Type /Page >>")]);
    let page = render_canvas(&doc, 6, b"", true);
    assert_eq!(page.len(), 6 * 6 * 3);
    assert!(page.iter().all(|&v| v == u8::MAX), "{page:?}");
}

#[test]
fn ink_canvas_cmyk_fill_matches_rgb_canvas() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(4, "<< /Type /Page >>")]);
    let content = b"0.2 0.5 0.1 0.3 k 0 0 10 10 re f";
    let rgb = render_canvas(&doc, 10, content, false);
    let ink = render_canvas(&doc, 10, content, true);
    assert!(rgb.iter().any(|&v| v != u8::MAX), "the fill paints");
    assert_eq!(rgb, ink);
}

#[test]
fn ink_canvas_soft_mask_renders() {
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ExtGState << /M << /SMask << \
             /S /Luminosity /G 5 0 R >> >> >> >> >>"
                .to_owned(),
        ),
        (
            5,
            stream_object(
                "/Type /XObject /Subtype /Form /BBox [0 0 10 10] \
                 /Group << /S /Transparency /CS /DeviceGray >>",
                "1 g 0 0 10 4 re f 0.5 g 0 4 10 3 re f",
            ),
        ),
    ]);
    assert_ink_matches_rgb(&doc, b"/M gs 0 0 0 0.8 k 0 0 10 10 re f", 2);
}

#[test]
fn ink_canvas_transparency_group() {
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ExtGState << /H << /ca 0.5 >> >> \
             /XObject << /F 5 0 R >> >> >>"
                .to_owned(),
        ),
        (
            5,
            stream_object(
                "/Type /XObject /Subtype /Form /BBox [0 0 10 10] \
                 /Group << /S /Transparency >>",
                "0 0 0 1 k 0 0 10 6 re f 1 0 0 0 k 2 2 6 6 re f",
            ),
        ),
    ]);
    // Each pixel composites one ink over paper, where ink and RGB
    // interpolation agree; inks composited over other inks mix in ink.
    assert_ink_matches_rgb(&doc, b"/H gs /F Do", 2);
}

/// A renderer of page `(4, 0)` of `doc`, 10 pixels square, on an ink
/// canvas.
fn ink_renderer(doc: &Document) -> PageRenderer<'_> {
    PageRenderer::new_ink(10, 10, doc, (4, 0))
}

/// Render `content` on page `(4, 0)` of `doc`, 10 pixels square, onto an
/// ink canvas; the canvas's ink bytes, eight per pixel.
fn render_ink(doc: &Document, content: &[u8]) -> Vec<u8> {
    ink_fill(doc, content).1
}

/// Assert that `a` and `b` paint the same ink, within `tolerance` per
/// channel, and that they paint some.
fn assert_same_ink(doc: &Document, a: &[u8], b: &[u8], tolerance: u8) {
    let (ink_a, ink_b) = (render_ink(doc, a), render_ink(doc, b));
    let name = || {
        format!(
            "{} / {}",
            String::from_utf8_lossy(a),
            String::from_utf8_lossy(b)
        )
    };
    assert!(ink_a.iter().any(|&v| v != 0), "{} paints", name());
    for (i, (&x, &y)) in ink_a.iter().zip(&ink_b).enumerate() {
        assert!(
            x.abs_diff(y) <= tolerance,
            "{}: byte {i}: {x} vs {y}",
            name()
        );
    }
}

/// Every pixel of `ink` is unpainted or the ink `want`.
fn assert_ink_pixels(ink: &[u8], want: [u8; 8]) {
    let painted: Vec<_> = ink
        .as_chunks::<8>()
        .0
        .iter()
        .filter(|px| px.iter().any(|&v| v != 0))
        .collect();
    assert!(!painted.is_empty(), "the content paints");
    for px in painted {
        assert_eq!(*px, want);
    }
}

/// Greys, as `DeviceGray` or as equal RGB components, print in black ink
/// alone down to the grey solid black prints; black itself is solid black
/// with C, M and Y on top.
#[test]
fn ink_canvas_greys_are_black_ink_down_to_the_floor() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(4, "<< /Type /Page >>")]);
    let [c, m, y, k] = color::cmyk::rgb_to_ink([0; 3]);
    assert!(k == 255 && c > 0 && m > 0 && y > 0);
    for content in [b"0 g 0 0 10 10 re f".as_slice(), b"0 0 0 rg 0 0 10 10 re f"] {
        assert_ink_pixels(&render_ink(&doc, content), [c, m, y, 255, 0, 0, 0, 0]);
    }
    let [.., k] = color::cmyk::rgb_to_ink([51; 3]);
    assert_ink_pixels(
        &render_ink(&doc, b"0.2 g 0 0 10 10 re f"),
        [0, 0, 0, k, 0, 0, 0, 0],
    );
    // The samples of a grey image print the same way.
    let ink = render_ink(
        &doc,
        b"q 8 0 0 8 1 1 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\x40\x80\xc0 EI Q",
    );
    let pixels = ink.as_chunks::<8>().0;
    assert!(pixels.iter().any(|px| px[3] == 255 && px[..3] != [0, 0, 0]));
    assert!(
        pixels
            .iter()
            .filter(|px| px[3] < 255)
            .all(|px| px[..3] == [0, 0, 0])
    );
}

/// Greys and RGB colours render on the ink canvas as on the RGB canvas:
/// black within two counts of black, a mid grey a mid grey; a `DeviceCMYK`
/// black keeps its own ink and prints the solid-black grey.
#[test]
fn ink_canvas_greys_render_as_on_rgb() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(4, "<< /Type /Page >>")]);
    for content in [b"0 g 0 0 10 10 re f".as_slice(), b"0 0 0 rg 0 0 10 10 re f"] {
        let rgb = render_canvas(&doc, 10, content, true);
        assert!(rgb.iter().all(|&v| v <= 2), "{content:?}: {rgb:?}");
    }
    let rgb = render_canvas(&doc, 10, b"0.5 g 0 0 10 10 re f", true);
    assert!(rgb.iter().all(|&v| v.abs_diff(128) <= 2), "{rgb:?}");
    let rgb = render_canvas(&doc, 10, b"0 0 0 1 k 0 0 10 10 re f", true);
    assert!(
        rgb.iter().all(|&v| v == color::cmyk::BLACK_FLOOR),
        "{rgb:?}"
    );
}

/// Shadings and tiling patterns reach the ink canvas as the ink of their
/// colours, mapped through the transfer function in effect: the 0.2 grey
/// of `shading_doc` paints as a 0.2 grey fill does, with or without the
/// inverting transfer.
#[test]
fn ink_canvas_shadings_and_patterns_paint_their_colours_transferred() {
    let doc = shading_doc("", "/DeviceGray", 0.2);
    for transfer in ["", "/Inv gs "] {
        let solid = format!("{transfer}0.2");
        for (content, fill) in [
            ("/Sh sh", format!("{solid} g 0 0 10 10 re f")),
            (
                "/Pattern cs /P scn 0 0 8 8 re f",
                format!("{solid} g 0 0 8 8 re f"),
            ),
            (
                "/Pattern cs /T scn 0 0 8 8 re f",
                format!("{solid} g 0 0 8 8 re f"),
            ),
            (
                "/Pattern CS /T SCN 8 w 0 4 m 10 4 l S",
                format!("{solid} G 8 w 0 4 m 10 4 l S"),
            ),
        ] {
            let content = format!("{transfer}{content}");
            assert_same_ink(&doc, content.as_bytes(), fill.as_bytes(), 0);
        }
    }
}

/// Mesh triangles, images and glyphs reach the ink canvas as ink.  Every
/// pixel is one opaque colour, or one ink over paper, so the canvases agree
/// within the inversion's rounding; a mixture of inks at partial coverage
/// interpolates in ink and may not.  The colours are not neutral, and the
/// RGB ones lie inside the gamut the four-ink model reaches.
#[test]
fn ink_canvas_paints_meshes_images_and_text() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(4, "<< /Type /Page >>")]);
    for content in [
        b"q 8 0 0 8 1 1 cm BI /W 2 /H 1 /CS /RGB /BPC 8 ID \xc8\x96\x64\xb4\x78\x5a EI Q"
            .as_slice(),
        b"0 0 0 1 k q 8 0 0 8 1 1 cm BI /W 2 /H 2 /IM true ID \x50\xa0 EI Q",
    ] {
        assert_ink_matches_rgb(&doc, content, 2);
    }

    let vertex = |x: u8, y: u8| [0, x, y, 200, 150, 100];
    let mesh: Vec<u8> = [vertex(0, 0), vertex(255, 0), vertex(0, 255)].concat();
    let mut shading = format!(
        "<< /ShadingType 4 /ColorSpace /DeviceRGB /BitsPerCoordinate 8 \
         /BitsPerComponent 8 /BitsPerFlag 8 /Decode [0 10 0 10 0 1 0 1 0 1] \
         /Length {} >>\nstream\n",
        mesh.len()
    )
    .into_bytes();
    shading.extend_from_slice(&mesh);
    shading.extend_from_slice(b"\nendstream");
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            b"<< /Type /Page /Resources << /Shading << /M 5 0 R >> >> >>".to_vec(),
        ),
        (5, shading),
    ]);
    assert_ink_matches_rgb(&doc, b"/M sh", 2);

    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /Font << /F1 5 0 R >> >> >>",
        ),
        (5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]);
    assert_ink_matches_rgb(&doc, b"0 0 0 1 k BT /F1 9 Tf 1 2 Td (Hi) Tj ET", 2);
}

/// Ink composites over ink in ink: solid cyan in a group painted at
/// `/ca 0.5` over 30 % black.  The page has no alpha, so each ink is
/// `(a·src + (255 − a)·dst) / 255` with `a = 128` (0.5 rounded to a byte):
/// cyan `128·255 / 255 = 128`, black `127·77 / 255 = 38.35 → 38`.
#[test]
fn ink_canvas_ink_over_ink_at_partial_alpha() {
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ExtGState << /H << /ca 0.5 >> >> \
             /XObject << /F 5 0 R >> >> >>"
                .to_owned(),
        ),
        (
            5,
            stream_object(
                "/Type /XObject /Subtype /Form /BBox [0 0 10 10] \
                 /Group << /S /Transparency >>",
                "1 0 0 0 k 0 0 10 10 re f",
            ),
        ),
    ]);
    let ink = render_ink(&doc, b"0 0 0 0.3 k 0 0 10 10 re f /H gs /F Do");
    assert_ink_pixels(&ink, [128, 0, 0, 38, 0, 0, 0, 0]);
}

/// `Multiply` on ink multiplies the complements, the additive values
/// (PDF §11.3.5): opaque 100 % cyan and 50 % black over 30 % black give
/// cyan `1 − (1 − 1)·(1 − 0) = 1 → 255` and black
/// `1 − (1 − 128/255)·(1 − 77/255) = 0.6506 → 166`.
#[test]
fn ink_canvas_multiply_multiplies_the_complements() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(
        4,
        "<< /Type /Page /Resources << /ExtGState << /B << /BM /Multiply >> >> >> >>",
    )]);
    let ink = render_ink(
        &doc,
        b"0 0 0 0.3 k 0 0 10 10 re f /B gs 1 0 0 0.5 k 0 0 10 10 re f",
    );
    assert_ink_pixels(&ink, [255, 0, 0, 166, 0, 0, 0, 0]);
}

// ── Colorants and spot slots ──────────────────────────────────────────────

/// Page `(4, 0)` whose `/ColorSpace` resources are the entries `spaces`.
fn colorant_doc(spaces: &str) -> Document {
    crate::test_helpers::make_doc_with_objects(&[(
        4,
        format!("<< /Type /Page /Resources << /ColorSpace << {spaces} >> >> >>"),
    )])
}

/// A one-input tint transform to `DeviceCMYK`, linear from no ink at tint 0
/// to the inks `c1` at tint 1.
fn tint_to_cmyk(c1: &str) -> String {
    format!("<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [{c1}] /N 1 >>")
}

/// Render `content` on page `(4, 0)` of `doc`, 10 pixels square, onto an
/// ink canvas; the fill colour left in the graphics state and the canvas's
/// ink bytes, eight per pixel.
fn ink_fill(doc: &Document, content: &[u8]) -> (RasterColor, Vec<u8>) {
    let mut renderer = ink_renderer(doc);
    renderer.execute(&crate::content::parse(content));
    let fill = renderer.gstate.current().fill_color.clone();
    let PageCanvas::Ink(ink) = &renderer.target.canvas else {
        panic!("an ink canvas");
    };
    (fill, ink.data().to_vec())
}

#[test]
fn separation_cyan_paints_process_bit() {
    let doc = colorant_doc(&format!(
        "/Cy [/Separation /Cyan /DeviceCMYK {}]",
        tint_to_cmyk("1 0 0 0")
    ));
    let (fill, ink) = ink_fill(&doc, b"/Cy cs 0.6 scn 0 0 10 10 re f");
    assert_eq!(fill.paints(), ChannelMask::new(0b0001));
    assert!(!fill.opm_eligible());
    assert_ink_pixels(&ink, [153, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn separation_spot_takes_slot() {
    let doc = colorant_doc(&format!(
        "/Sp [/Separation /PANTONE#20185#20C /DeviceCMYK {}]",
        tint_to_cmyk("0 0.91 0.76 0")
    ));
    let (fill, ink) = ink_fill(&doc, b"/Sp cs 0.6 scn 0 0 10 10 re f");
    assert_eq!(fill.paints(), ChannelMask::new(0b1_0000));
    assert_ink_pixels(&ink, [0, 0, 0, 0, 153, 0, 0, 0]);
}

#[test]
fn separation_all_paints_every_channel() {
    let doc = colorant_doc(&format!(
        "/Reg [/Separation /All /DeviceCMYK {}]",
        tint_to_cmyk("1 1 1 1")
    ));
    let (fill, ink) = ink_fill(&doc, b"/Reg cs 0.6 scn 0 0 10 10 re f");
    assert_eq!(fill.paints(), ChannelMask::ALL);
    assert_ink_pixels(&ink, [153; 8]);
}

#[test]
fn devicen_mixed_names() {
    // The tint transform drops the `/None` tint and keeps the other two as
    // C and M of the alternate space.
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /ColorSpace << \
             /Dn [/DeviceN [/Cyan /Spot1 /None] /DeviceCMYK 5 0 R] >> >> >>"
                .to_owned(),
        ),
        (
            5,
            stream_object(
                "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1 0 1]",
                "{ pop 0 0 }",
            ),
        ),
    ]);
    let (fill, ink) = ink_fill(&doc, b"/Dn cs 0.5 0.8 1 scn 0 0 10 10 re f");
    assert_eq!(fill.paints(), ChannelMask::new(0b1_0001));
    assert_ink_pixels(&ink, [128, 0, 0, 0, 204, 0, 0, 0]);
}

#[test]
fn fifth_spot_falls_back_to_process() {
    let inks = ["1 0 0 0", "0 1 0 0", "0 0 0 1", "1 1 0 0", "0 0 1 0"];
    let spaces: Vec<String> = inks
        .iter()
        .enumerate()
        .map(|(i, c1)| {
            format!(
                "/S{i} [/Separation /Spot{i} /DeviceCMYK {}]",
                tint_to_cmyk(c1)
            )
        })
        .collect();
    let doc = colorant_doc(&spaces.join(" "));
    // Five two-pixel strips, one spot each, left to right.
    let content: Vec<String> = (0..5)
        .map(|i| format!("/S{i} cs 1 scn {} 0 2 10 re f", i * 2))
        .collect();
    let content = content.join(" ");
    let rgb = render_canvas(&doc, 10, content.as_bytes(), true);
    let pixel = |x: usize| &rgb[(5 * 10 + x) * 3..(5 * 10 + x) * 3 + 3];
    for (i, c1) in inks.iter().enumerate() {
        let comps: Vec<f64> = c1.split(' ').map(|v| v.parse().unwrap()).collect();
        let want = color::cmyk::cmyk_f64_to_rgb(comps[0], comps[1], comps[2], comps[3]);
        let got = pixel(i * 2 + 1);
        assert!(got.iter().any(|&v| v != u8::MAX), "strip {i} is not white");
        for (ch, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.abs_diff(w) <= 2,
                "strip {i} channel {ch}: got {g}, alternate colour {w}"
            );
        }
    }
    // The fifth spot has no slot: it paints its alternate in process ink.
    let (fill, _) = ink_fill(&doc, format!("{content} /S4 cs 0.5 scn").as_bytes());
    assert_eq!(fill.paints(), ChannelMask::new(0b1111));
    assert_eq!(fill.ink(&Separator::Model), &[0, 0, 128, 0, 0, 0, 0, 0]);
    // The page's diagnostics name it, once.
    let mut renderer = ink_renderer(&doc);
    renderer.execute(&crate::content::parse(
        format!("{content} /S4 cs 0.5 scn 0 0 1 1 re f").as_bytes(),
    ));
    assert_eq!(renderer.finish().1.unslotted_spots, ["Spot4"]);
}

#[test]
fn cmyk_colour_paints_process_inks_and_is_opm_eligible() {
    let doc = crate::test_helpers::make_doc_with_objects(&[(4, "<< /Type /Page >>")]);
    let (fill, _) = ink_fill(&doc, b"0.2 0 0.6 0 k");
    assert_eq!(fill.paints(), ChannelMask::new(0b1111));
    assert!(fill.opm_eligible());
}

mod allocation;
mod clip;
mod cmyk;
mod group_overprint;
mod group_space;
mod image_rows;
mod indirect;
mod intent;
mod overprint;
mod trace;
mod transfer;
mod wide;

/// Page `(4, 0)` invoking `/F`, the first of `MAX_FORM_DEPTH + 1` nested
/// forms (objects 5 onwards), each invoking the next.  The form invoked
/// `MAX_FORM_DEPTH - 1` forms deep fills the top-left quarter of the 8 pt
/// page after its `Do`, the one below it the top-right quarter.
fn nested_forms_doc() -> Document {
    let forms = super::MAX_FORM_DEPTH + 1;
    let page = "<< /Type /Page /Resources << /XObject << /F 5 0 R >> >> >>".to_owned();
    let objects = std::iter::once((4, page))
        .chain((0..forms).map(|k| {
            let id = 5 + k;
            let (resources, content) = if k + 1 == forms {
                (String::new(), "4 4 4 4 re f")
            } else if k + 2 == forms {
                (
                    format!(" /Resources << /XObject << /F {} 0 R >> >>", id + 1),
                    "/F Do 0 4 4 4 re f",
                )
            } else {
                (
                    format!(" /Resources << /XObject << /F {} 0 R >> >>", id + 1),
                    "/F Do",
                )
            };
            (
                id,
                stream_object(
                    &format!("/Type /XObject /Subtype /Form /BBox [0 0 8 8]{resources}"),
                    content,
                ),
            )
        }))
        .collect::<Vec<_>>();
    crate::test_helpers::make_doc_with_objects(&objects)
}

/// A form invoked `MAX_FORM_DEPTH` forms deep is not drawn and is
/// recorded; the forms above it and the rest of the page are drawn.
#[test]
fn a_form_too_deep_is_skipped_and_the_page_continues() {
    let doc = nested_forms_doc();
    let size = 8u32;
    let mut renderer = PageRenderer::new(size, size, &doc, (4, 0));
    renderer.execute(&crate::content::parse(b"/F Do 0 0 8 4 re f"));
    assert!(
        renderer.budget_status().is_none(),
        "the page is not aborted"
    );
    let deepest = 5 + super::MAX_FORM_DEPTH;
    assert_eq!(renderer.forms_too_deep(), [(deepest, 0)]);
    let stride = renderer.rgb_canvas().stride;
    let data = renderer.rgb_canvas().data();
    let px = |x: usize, y: usize| data[y * stride + x * 3];
    for y in 0..8 {
        for x in 0..8 {
            let want = if y >= 4 || x < 4 { 0 } else { 255 };
            assert_eq!(px(x, y), want, "pixel ({x}, {y})");
        }
    }
}

/// A shading whose function yields no colour — painted by `sh` or as a
/// shading pattern — is skipped and recorded once; a shading skipped for
/// another cause (here a missing resource) and one that draws are not.
#[test]
fn a_shading_whose_function_fails_is_recorded() {
    let axial = |function: &str| {
        format!(
            "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 8 0] /Function {function} >>"
        )
    };
    let doc = crate::test_helpers::make_doc_with_objects(&[
        (
            4,
            "<< /Type /Page /Resources << /Shading << /Bad 5 0 R /Good 6 0 R >> \
             /Pattern << /P << /PatternType 2 /Shading 5 0 R >> >> >> >>"
                .to_owned(),
        ),
        (5, axial("7 0 R")),
        (
            6,
            axial("<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>"),
        ),
        (
            7,
            stream_object(
                "/FunctionType 4 /Domain [0 1] /Range [0 1]",
                "{ frobnicate }",
            ),
        ),
    ]);
    let mut renderer = PageRenderer::new(8, 8, &doc, (4, 0));
    renderer.execute(&crate::content::parse(
        b"/Bad sh /Good sh /Missing sh /Pattern cs /P scn 0 0 8 8 re f /Bad sh",
    ));
    let failure = |name: &str, pattern| ShadingFailure {
        name: name.to_owned(),
        pattern,
    };
    assert_eq!(
        renderer.shading_failures(),
        [failure("Bad", false), failure("P", true)]
    );
    assert!(renderer.finish().1.has_omissions());
}

// ── Flatness ──────────────────────────────────────────────────────────────

/// A filled circle of radius 40 centred on a 100 × 100 page, drawn under
/// the flatness operand `flatness`.
fn circle_under_flatness(flatness: &str) -> Vec<u8> {
    let k = 40.0 * 0.552_284_75;
    let (hi, lo) = (50.0 + k, 50.0 - k);
    let content = format!(
        "{flatness} i 0 g 90 50 m 90 {hi} {hi} 90 50 90 c {lo} 90 10 {hi} 10 50 c \
         10 {lo} {lo} 10 50 10 c {hi} 10 90 {lo} 90 50 c f"
    );
    render_gray(100, content.as_bytes())
}

/// A flatness above one device pixel flattens curves as one pixel does,
/// so no operand, in the legal range or past it, reduces a circle to its
/// chords.
#[test]
fn flatness_is_capped_at_one_device_pixel() {
    let one = circle_under_flatness("1");
    for big in ["50", "100", "1e300"] {
        assert!(circle_under_flatness(big) == one, "flatness {big}");
    }
    let dark = one.iter().filter(|&&v| v < 128).count();
    // π · 40² ≈ 5027 pixels.
    assert!((4900..=5100).contains(&dark), "dark pixels {dark}");
}

/// A child renderer (a pattern cell or a Type 3 glyph) continues its
/// parent's nesting: the form depth, the forms being executed and the
/// pattern depth carry over, so the per-page bounds hold across children.
#[test]
fn child_renderer_inherits_nesting() {
    use super::MAX_FORM_DEPTH;
    use super::canvas::CanvasKind;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut parent = PageRenderer::new(1, 1, &doc, (1, 0));
    parent.stream.form_depth = MAX_FORM_DEPTH - 1;
    parent.stream.active_forms = vec![(7, 0), (9, 0)];
    parent.stream.pattern_depth = 3;

    let child = parent
        .try_child(CanvasKind::Rgb, 4, 4, (1, 0))
        .expect("a 4×4 child canvas");
    assert_eq!(child.stream.form_depth, MAX_FORM_DEPTH - 1);
    assert_eq!(child.stream.active_forms, [(7, 0), (9, 0)]);
    assert_eq!(child.stream.pattern_depth, 3);
}

/// A content stream executed as it is read paints what the same operators
/// paint from a slice, over several refills of the lookahead window.
#[test]
fn execute_stream_matches_execute() {
    use super::LOOKAHEAD_OPS;
    use crate::content::{Operators, parse};
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut content = Vec::new();
    for i in 0..3 * LOOKAHEAD_OPS {
        let (x, y) = (i % 61, (i / 61) % 53);
        content.extend_from_slice(format!("0.{} g {x} {y} 3 2 re f\n", i % 10).as_bytes());
    }
    let ops = parse(&content);
    assert!(ops.len() > 4 * LOOKAHEAD_OPS);

    let mut from_slice = PageRenderer::new(64, 64, &doc, (1, 0));
    from_slice.execute(&ops);
    let mut streamed = PageRenderer::new(64, 64, &doc, (1, 0));
    streamed.execute_stream(Operators::new(&content));
    assert_eq!(
        streamed.ops_executed_for_test(),
        from_slice.ops_executed_for_test()
    );
    assert_eq!(streamed.finish().0.data(), from_slice.finish().0.data());
}

/// A stream is read no further than the lookahead window past the operator
/// that exhausts the budget: nothing of its length is held or decoded.
#[test]
fn execute_stream_reads_no_further_than_its_window() {
    use super::LOOKAHEAD_OPS;
    use crate::content::Operator;
    use crate::test_helpers::empty_doc;

    let doc = empty_doc();
    let mut renderer = PageRenderer::new(1, 1, &doc, (1, 0));
    renderer.set_op_budget_for_test(10);
    renderer.set_deadline_for_test(None);

    let mut read = 0_usize;
    renderer.execute_stream(
        std::iter::repeat_n(Operator::EndPath, 100 * LOOKAHEAD_OPS).inspect(|_| read += 1),
    );
    assert!(renderer.budget_status().is_some());
    assert_eq!(read, 2 * LOOKAHEAD_OPS);
}
