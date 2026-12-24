//! The blend functions against the CPU pipe's.

use color::{Pixel, Rgb8, Rgb16, Sample, SampleDepth};
use raster::{Bitmap, PipeSrc, PipeState};

use super::{BlendMode, blend};
use crate::page::test_support::Rng;

/// The CPU's mode of `mode`.
pub(crate) const fn cpu_mode(mode: BlendMode) -> raster::types::BlendMode {
    use raster::types::BlendMode as Cpu;
    match mode {
        BlendMode::Normal => Cpu::Normal,
        BlendMode::Multiply => Cpu::Multiply,
        BlendMode::Screen => Cpu::Screen,
        BlendMode::Overlay => Cpu::Overlay,
        BlendMode::Darken => Cpu::Darken,
        BlendMode::Lighten => Cpu::Lighten,
        BlendMode::ColorDodge => Cpu::ColorDodge,
        BlendMode::ColorBurn => Cpu::ColorBurn,
        BlendMode::HardLight => Cpu::HardLight,
        BlendMode::SoftLight => Cpu::SoftLight,
        BlendMode::Difference => Cpu::Difference,
        BlendMode::Exclusion => Cpu::Exclusion,
        BlendMode::Hue => Cpu::Hue,
        BlendMode::Saturation => Cpu::Saturation,
        BlendMode::Color => Cpu::Color,
        BlendMode::Luminosity => Cpu::Luminosity,
    }
}

/// The blend function of `mode` for each source of `sources` over each
/// backdrop of `backdrops`, as the CPU's pipe computes it: an opaque
/// paint at full alpha over an opaque pixel leaves the function's value.
/// Row `y` holds the results of source `y`.
fn cpu_blends<P: Pixel>(
    mode: BlendMode,
    sources: &[[u16; 3]],
    backdrops: &[[u16; 3]],
) -> Vec<[u16; 3]> {
    let sample = |v: u16| P::Sample::from_signed(i64::from(v));
    let (width, height) = (
        u32::try_from(backdrops.len()).unwrap(),
        u32::try_from(sources.len()).unwrap(),
    );
    let data = (0..height)
        .flat_map(|_| backdrops.iter().flat_map(|d| d.map(sample)))
        .collect();
    let mut bitmap = Bitmap::<P>::from_packed(width, height, data);
    let pipe = PipeState {
        blend_mode: cpu_mode(mode),
        a_input: P::Sample::MAX,
        backdrop: None,
        overprint: None,
        gray: None,
    };
    for (y, src) in sources.iter().enumerate() {
        raster::pipe::render_bitmap_span::<P>(
            &mut bitmap,
            &pipe,
            &PipeSrc::Solid(&src.map(sample)),
            None,
            0,
            i32::try_from(width).unwrap() - 1,
            i32::try_from(y).unwrap(),
        );
    }
    bitmap
        .data()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|px| px.map(|v| u16::try_from(v.signed()).unwrap()))
        .collect()
}

/// Assert the host's `mode` equals the CPU's for every source of
/// `sources` over every backdrop of `backdrops`.
fn assert_mode(depth: SampleDepth, mode: BlendMode, sources: &[[u16; 3]], backdrops: &[[u16; 3]]) {
    let want = match depth {
        SampleDepth::Eight => cpu_blends::<Rgb8>(mode, sources, backdrops),
        SampleDepth::Sixteen => cpu_blends::<Rgb16>(mode, sources, backdrops),
    };
    let bits = u32::from(depth.bits());
    for (y, src) in sources.iter().enumerate() {
        for (x, dst) in backdrops.iter().enumerate() {
            let got = blend(mode.word(), src.map(u32::from), dst.map(u32::from), bits);
            assert_eq!(
                got,
                want[y * backdrops.len() + x].map(u32::from),
                "{mode:?} at {bits} bits: source {src:?} over {dst:?}"
            );
        }
    }
}

/// 256 samples of `depth`: every one at 8 bits; at 16, those around 0,
/// a quarter, a half and full intensity, and random ones.
fn samples(rng: &mut Rng, depth: SampleDepth) -> Vec<u16> {
    let max = depth.max_sample();
    if depth == SampleDepth::Eight {
        return (0..=max).collect();
    }
    let (quarter, half) = (max / 4 + 1, max / 2 + 1);
    let mut values: Vec<u16> = [0, quarter, half, max]
        .into_iter()
        .flat_map(|v| (v.saturating_sub(3)..=v.saturating_add(3).min(max)).collect::<Vec<_>>())
        .collect();
    values.extend((values.len()..256).map(|_| rng.sample(max)));
    values
}

const DEPTHS: [SampleDepth; 2] = [SampleDepth::Eight, SampleDepth::Sixteen];

/// Every mode's function is the CPU's for each pair of 256 samples in
/// the first channel: every pair of samples at 8 bits.
#[test]
fn every_mode_is_the_cpus_function_of_each_sample_pair() {
    let mut rng = Rng(0xB1E2_D000);
    for depth in DEPTHS {
        let v = samples(&mut rng, depth);
        let n = v.len();
        let sources: Vec<[u16; 3]> = (0..n)
            .map(|y| [v[y], v[(5 * y + 1) % n], v[n - 1 - y]])
            .collect();
        let backdrops: Vec<[u16; 3]> = (0..n)
            .map(|x| [v[x], v[n - 1 - x], v[(7 * x + 3) % n]])
            .collect();
        for mode in BlendMode::ALL {
            assert_mode(depth, mode, &sources, &backdrops);
        }
    }
}

/// Every mode's function is the CPU's for random colours and for the
/// colours of equal, zero and full channels.
#[test]
fn every_mode_is_the_cpus_function_of_random_colours() {
    let mut rng = Rng(0xB1E2_D001);
    for depth in DEPTHS {
        let max = depth.max_sample();
        for round in 0..6 {
            let colours = |rng: &mut Rng| -> Vec<[u16; 3]> {
                let ends = [0, 1, max / 2, max / 2 + 1, max - 1, max];
                let end = |rng: &mut Rng| ends[usize::try_from(rng.below(6)).unwrap()];
                (0..200)
                    .map(|i| match (i + round) % 4 {
                        0 => [rng.sample(max); 3],
                        1 => [end(rng), end(rng), end(rng)],
                        2 => [end(rng), rng.sample(max), rng.sample(max)],
                        _ => [0; 3].map(|_| rng.sample(max)),
                    })
                    .collect()
            };
            let (sources, backdrops) = (colours(&mut rng), colours(&mut rng));
            for mode in BlendMode::ALL {
                assert_mode(depth, mode, &sources, &backdrops);
            }
        }
    }
}
