//! The irreversible multi-component transformation, as specified in
//! Annex G.2 and G.3.

use alloc::vec;
use alloc::vec::Vec;

use super::ComponentData;
use super::codestream::{Header, WaveletTransform};
use super::rect::IntRect;
use crate::error::{ColorError, Result, bail, err};
use crate::math::{self, Simd, dispatch, f32x8};

/// An inverse MCT that has been validated but not yet applied, together with
/// the DC level shift of each of the first three components.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingMct {
    pub(crate) transform: WaveletTransform,
    pub(crate) offsets: [f32; 3],
}

/// Validate that the inverse multi-component transform (G.2, G.3) can be
/// applied to `components`, and return the transform to use.
///
/// `None` means the transform is skipped (fewer than three components in
/// non-strict mode).
pub(crate) fn inverse_transform(
    components: &[ComponentData],
    component_infos: &[super::codestream::ComponentInfo],
    header: &Header,
) -> Result<Option<WaveletTransform>> {
    if components.len() < 3 {
        return if header.strict {
            err!(ColorError::Mct)
        } else {
            Ok(None)
        };
    }

    let transform = component_infos[0].wavelet_transform();

    if transform != component_infos[1].wavelet_transform()
        || component_infos[1].wavelet_transform() != component_infos[2].wavelet_transform()
    {
        bail!(ColorError::Mct);
    }

    let len = components[0].container.len();
    if components[1].container.len() != len || components[2].container.len() != len {
        bail!(ColorError::Mct);
    }

    Ok(Some(transform))
}

/// Apply `pending` in place to the first three components: each sample
/// becomes its inverse-MCT value plus the component's DC level shift,
/// clamped to 0 and the component's largest sample in `maxima` (G.1.2).
pub(crate) fn apply_inverse(
    components: &mut [ComponentData],
    pending: PendingMct,
    maxima: [f32; 3],
) {
    let (s, _) = components.split_at_mut(3);
    let [s0, s1, s2] = s else { unreachable!() };
    dispatch!(crate::math::level(), simd => apply_inner_impl(
        simd,
        pending,
        maxima.map(|max| (0.0, max)),
        &mut s0.container,
        &mut s1.container,
        &mut s2.container,
    ));
}

/// Apply the inverse of `transform`, without a DC level shift, to the first
/// three components over the rows of `area`, the components being images of
/// `image_width` samples a row.
pub(crate) fn apply_inverse_in(
    components: &mut [ComponentData],
    transform: WaveletTransform,
    area: IntRect,
    image_width: usize,
) {
    let (s, _) = components.split_at_mut(3);
    let [s0, s1, s2] = s else { unreachable!() };
    let pending = PendingMct {
        transform,
        offsets: [0.0; 3],
    };
    for y in area.y0 as usize..area.y1 as usize {
        let row = y * image_width + area.x0 as usize..y * image_width + area.x1 as usize;
        dispatch!(crate::math::level(), simd => apply_row_impl(
            simd,
            pending,
            [
                &mut s0.container[row.clone()],
                &mut s1.container[row.clone()],
                &mut s2.container[row.clone()],
            ],
        ));
    }
}

/// No bound on the samples of a component: the level shift and its clamp
/// are still to come.
const UNBOUNDED: (f32, f32) = (f32::NEG_INFINITY, f32::INFINITY);

/// Apply `pending`, unclamped, to rows of any length: the samples past the last whole
/// chunk go through a padded one.
#[inline(always)]
fn apply_row_impl<S: Simd>(simd: S, pending: PendingMct, [s0, s1, s2]: [&mut [f32]; 3]) {
    let whole = s0.len() / 8 * 8;
    let (s0, rest0) = s0.split_at_mut(whole);
    let (s1, rest1) = s1.split_at_mut(whole);
    let (s2, rest2) = s2.split_at_mut(whole);
    apply_inner_impl(simd, pending, [UNBOUNDED; 3], s0, s1, s2);

    let mut padded = [[0.0_f32; 8]; 3];
    let mut rests = [rest0, rest1, rest2];
    for (padded, rest) in padded.iter_mut().zip(&rests) {
        padded[..rest.len()].copy_from_slice(rest);
    }
    let [p0, p1, p2] = &mut padded;
    apply_inner_impl(simd, pending, [UNBOUNDED; 3], p0, p1, p2);
    for (rest, padded) in rests.iter_mut().zip(&padded) {
        rest.copy_from_slice(&padded[..rest.len()]);
    }
}

/// Apply `pending` to the first three components and write the result as
/// interleaved 8-bit RGB, rounding each sample as `DecodedImage::data_u8`
/// does.  The components are left unchanged.
///
/// Every sample goes through the same operations as [`apply_inverse`]
/// followed by `data_u8`, so the output is identical; the transformed
/// samples are only never written back to the component buffers.  The clamp of
/// [`apply_inverse`] is that of the rounding to bytes.
pub(crate) fn inverse_into_rgb8(components: &[ComponentData], pending: PendingMct) -> Vec<u8> {
    let pixels = components[0].container.truncated().len();
    let mut out = vec![0_u8; pixels * 3];
    dispatch!(crate::math::level(), simd => into_rgb8_impl(
        simd,
        pending,
        &components[0].container,
        &components[1].container,
        &components[2].container,
        &mut out,
    ));
    out
}

#[inline(always)]
fn apply_inner_impl<S: Simd>(
    simd: S,
    pending: PendingMct,
    ranges: [(f32, f32); 3],
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
) {
    let [(min0, max0), (min1, max1), (min2, max2)] = ranges;
    let (min0, max0) = (f32x8::splat(simd, min0), f32x8::splat(simd, max0));
    let (min1, max1) = (f32x8::splat(simd, min1), f32x8::splat(simd, max1));
    let (min2, max2) = (f32x8::splat(simd, min2), f32x8::splat(simd, max2));

    for ((y0, y1), y2) in s0
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(s1.as_chunks_mut::<8>().0)
        .zip(s2.as_chunks_mut::<8>().0)
    {
        let [i0, i1, i2] = inverse_chunk(
            simd,
            pending,
            f32x8::from_slice(simd, y0),
            f32x8::from_slice(simd, y1),
            f32x8::from_slice(simd, y2),
        );
        i0.max(min0).min(max0).store(y0);
        i1.max(min1).min(max1).store(y1);
        i2.max(min2).min(max2).store(y2);
    }
}

#[inline(always)]
fn into_rgb8_impl<S: Simd>(
    simd: S,
    pending: PendingMct,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    out: &mut [u8],
) {
    // Blocks of 16 pixels: two chunks of eight through the inverse, then
    // `round_and_interleave`, whose bytes equal `round_to_u8`'s (scale 1
    // leaves every sample unchanged).
    let blocks = out.len() / 3 / 16;
    let (head, tail) = out.split_at_mut(blocks * 16 * 3);
    for (((y0, y1), y2), rgb) in s0
        .as_chunks::<16>()
        .0
        .iter()
        .zip(s1.as_chunks::<16>().0)
        .zip(s2.as_chunks::<16>().0)
        .zip(head.as_chunks_mut::<{ 16 * 3 }>().0)
    {
        let [r0, g0, b0] = inverse_half(simd, pending, [y0, y1, y2], 0);
        let [r1, g1, b1] = inverse_half(simd, pending, [y0, y1, y2], 8);
        let r = math::join16([r0, r1]);
        let g = math::join16([g0, g1]);
        let b = math::join16([b0, b1]);
        let [r, g, b] = [&r, &g, &b];
        math::round_and_interleave(simd, [r, g, b], 1.0, rgb);
    }

    let done = blocks * 16;
    let (s0, s1, s2) = (&s0[done..], &s1[done..], &s2[done..]);
    for (((y0, y1), y2), rgb) in s0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(s1.as_chunks::<8>().0)
        .zip(s2.as_chunks::<8>().0)
        .zip(tail.chunks_mut(8 * 3))
    {
        let [i0, i1, i2] = inverse_chunk(
            simd,
            pending,
            f32x8::from_slice(simd, y0),
            f32x8::from_slice(simd, y1),
            f32x8::from_slice(simd, y2),
        );
        let (mut r, mut g, mut b) = ([0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8]);
        i0.store(&mut r);
        i1.store(&mut g);
        i2.store(&mut b);
        for (k, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *px = [
                math::round_to_u8(r[k]),
                math::round_to_u8(g[k]),
                math::round_to_u8(b[k]),
            ];
        }
    }
}

/// [`inverse_chunk`] of the eight samples from `at` of each of the three
/// sixteen-sample blocks.
///
/// A function rather than a closure: a closure is compiled without the
/// target features of the function it is inlined into, so the vector
/// operations it calls would stay out of line.
#[inline(always)]
fn inverse_half<S: Simd>(
    simd: S,
    pending: PendingMct,
    [y0, y1, y2]: [&[f32; 16]; 3],
    at: usize,
) -> [f32x8<S>; 3] {
    inverse_chunk(
        simd,
        pending,
        f32x8::from_slice(simd, &y0[at..at + 8]),
        f32x8::from_slice(simd, &y1[at..at + 8]),
        f32x8::from_slice(simd, &y2[at..at + 8]),
    )
}

/// The inverse MCT of one chunk of eight samples per component, plus the DC
/// level shifts.
#[inline(always)]
fn inverse_chunk<S: Simd>(
    simd: S,
    pending: PendingMct,
    y_0: f32x8<S>,
    y_1: f32x8<S>,
    y_2: f32x8<S>,
) -> [f32x8<S>; 3] {
    let o0 = f32x8::splat(simd, pending.offsets[0]);
    let o1 = f32x8::splat(simd, pending.offsets[1]);
    let o2 = f32x8::splat(simd, pending.offsets[2]);
    let (i0, i1, i2) = match pending.transform {
        // Irreversible MCT, specified in G.3.
        WaveletTransform::Irreversible97 => (
            y_2.mul_add(f32x8::splat(simd, 1.402), y_0),
            y_2.mul_add(
                f32x8::splat(simd, -0.71414),
                y_1.mul_add(f32x8::splat(simd, -0.34413), y_0),
            ),
            y_1.mul_add(f32x8::splat(simd, 1.772), y_0),
        ),
        // Reversible MCT, specified in G.2.
        WaveletTransform::Reversible53 => {
            let i1 = y_0 - ((y_2 + y_1) * 0.25).floor();
            (y_2 + i1, i1, y_1 + i1)
        }
    };
    [i0 + o0, i1 + o1, i2 + o2]
}
