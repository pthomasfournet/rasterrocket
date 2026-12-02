//! Type 0 (Sampled) functions, PDF §7.10.2.
//!
//! Each input is clipped to its `Domain` interval and mapped through
//! `Encode` onto the grid axis of `Size[i]` samples; the output is the
//! multilinear interpolation of the `2^m` surrounding samples, mapped
//! through `Decode` (default `Range`).  The first input varies fastest in
//! the sample stream.  `Order 3` (cubic) is evaluated as `Order 1`, which
//! the specification permits when cubic interpolation is unavailable.

use super::domain_pairs;
use crate::resources::DictView;
use crate::resources::lattice::{Axis, for_each_corner};

/// Upper bound on the input dimension.  The interpolation visits `2^m`
/// grid corners; real tint transforms take a handful of colorants.
const MAX_INPUTS: usize = 16;

/// A compiled Type 0 function: its dictionary entries and decoded samples.
#[derive(Debug)]
pub(super) struct Sampled {
    /// `Size`; `None` when absent or holding a non-integer entry.
    size: Option<Vec<usize>>,
    bits_per_sample: Option<u32>,
    /// Flat `[lo hi …]` numbers of `Domain`.
    domain: Vec<f64>,
    /// `Encode` intervals, one per input.
    encode: Vec<(f64, f64)>,
    /// Output intervals, one per output: `Decode`, then `Range` for the
    /// outputs `Decode` does not cover.
    decode: Vec<(f64, f64)>,
    /// The output count `n` of the sample grid, which holds `n` samples per
    /// node: the pairs of `Range`, or of `Decode` when `Range` is absent.
    outputs: usize,
    /// The decoded sample stream; `None` for a dictionary without one.
    samples: Option<Vec<u8>>,
}

impl Sampled {
    /// Bytes the function holds on the heap: its sample stream and entries.
    pub(super) fn heap_bytes(&self) -> usize {
        self.samples.as_ref().map_or(0, Vec::len)
            + self.size.as_ref().map_or(0, |s| size_of_val(s.as_slice()))
            + size_of_val(self.domain.as_slice())
            + size_of_val(self.encode.as_slice())
            + size_of_val(self.decode.as_slice())
    }

    /// Read the entries of `dict`; `samples` is its decoded stream.
    pub(super) fn compile(dict: DictView<'_>, samples: Option<Vec<u8>>) -> Self {
        let decode = pairs(&dict.numbers(b"Decode"));
        let range = pairs(&dict.numbers(b"Range"));
        Self {
            size: dict.array(b"Size").and_then(|a| {
                (0..a.len())
                    .map(|i| a.get(i)?.as_u32().map(|v| v as usize))
                    .collect()
            }),
            bits_per_sample: dict.u32(b"BitsPerSample"),
            domain: dict.numbers(b"Domain"),
            encode: pairs(&dict.numbers(b"Encode")),
            decode: (0..decode.len().max(range.len()))
                .filter_map(|ch| decode.get(ch).or_else(|| range.get(ch)).copied())
                .collect(),
            outputs: if range.is_empty() {
                decode.len()
            } else {
                range.len()
            },
            samples,
        }
    }

    /// A bound on the work of one evaluation, in sample bits read: at each
    /// of the `2^m` grid corners, the `BitsPerSample` bits of each of the
    /// grid's outputs.
    pub(super) fn cost(&self) -> u64 {
        let corners = 1u64 << self.size.as_ref().map_or(0, Vec::len).min(MAX_INPUTS);
        let bits = u64::from(self.bits_per_sample.unwrap_or(1).clamp(1, 32));
        corners
            .saturating_mul(self.outputs.max(1) as u64)
            .saturating_mul(bits)
    }

    /// Evaluate at `inputs`, returning the first `n_out` of the grid's
    /// outputs.  `None` when the dictionary is malformed, `Size` does not
    /// have one entry per input, the grid has fewer than `n_out` outputs, or
    /// the stream is shorter than the grid it declares.
    pub(super) fn eval_nd(&self, inputs: &[f64], n_out: usize) -> Option<Vec<f64>> {
        let samples = self.samples.as_deref()?;
        let dims = inputs.len();
        if dims == 0 || dims > MAX_INPUTS || n_out == 0 {
            return None;
        }
        let outputs = self.outputs;
        if outputs < n_out {
            log::debug!("function: Type 0 function has {outputs} outputs, {n_out} needed");
            return None;
        }
        let size = self.size.as_deref()?;
        if size.len() != dims || size.contains(&0) {
            return None;
        }
        let bps = self.bits_per_sample?;
        if !matches!(bps, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
            return None;
        }
        let total_bits = size
            .iter()
            .try_fold(outputs, |acc, &axis| acc.checked_mul(axis))?
            .checked_mul(bps as usize)?;
        if samples.len().checked_mul(8)? < total_bits {
            log::warn!(
                "function: Type 0 sample stream truncated ({} bytes, grid needs {total_bits} bits)",
                samples.len()
            );
            return None;
        }

        let mut axes = Vec::with_capacity(dims);
        let mut stride = 1usize;
        for (axis, (&input, (d0, d1))) in inputs
            .iter()
            .zip(domain_pairs(&self.domain, dims))
            .enumerate()
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "a grid axis that fits the sample stream is far below 2^52"
            )]
            let last = (size[axis] - 1) as f64;
            let (e0, e1) = self.encode.get(axis).copied().unwrap_or((0.0, last));
            let unit = if d1 > d0 {
                (input.clamp(d0, d1) - d0) / (d1 - d0)
            } else {
                0.0
            };
            axes.push(Axis::at(unit.mul_add(e1 - e0, e0), size[axis], stride));
            stride = stride.checked_mul(size[axis])?;
        }

        let max_sample = f64::from(u32::MAX >> (32 - bps));
        let mut out = vec![0.0; n_out];
        for_each_corner(&axes, |index, weight| {
            for (ch, acc) in out.iter_mut().enumerate() {
                let raw = read_sample(samples, (index * outputs + ch) * bps as usize, bps);
                *acc = weight.mul_add(f64::from(raw), *acc);
            }
        });

        Some(
            out.into_iter()
                .enumerate()
                .map(|(ch, v)| {
                    let (lo, hi) = self.decode.get(ch).copied().unwrap_or((0.0, 1.0));
                    (v / max_sample).mul_add(hi - lo, lo)
                })
                .collect(),
        )
    }
}

/// Flat numbers as consecutive `(lo, hi)` pairs.
fn pairs(vals: &[f64]) -> Vec<(f64, f64)> {
    vals.as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| pair.into())
        .collect()
}

/// Read the `bps`-bit big-endian sample starting at bit `bit_off`.  The
/// caller has checked that the stream holds every sample of the grid.
fn read_sample(samples: &[u8], bit_off: usize, bps: u32) -> u32 {
    let mut v = 0u32;
    for k in 0..bps as usize {
        let bit = bit_off + k;
        let byte = samples.get(bit / 8).copied().unwrap_or(0);
        v = (v << 1) | u32::from(byte >> (7 - bit % 8) & 1);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use pdf::{Dictionary, Object};

    /// `[0 1 0 1 …]` with `pairs` unit intervals.
    fn unit_intervals(pairs: usize) -> Object {
        Object::Array(
            (0..pairs)
                .flat_map(|_| [Object::Integer(0), Object::Integer(1)])
                .collect(),
        )
    }

    fn eval(d: &Dictionary, samples: &[u8], inputs: &[f64], n_out: usize) -> Option<Vec<f64>> {
        let doc = crate::test_helpers::empty_doc();
        Sampled::compile(DictView::new(&doc, d), Some(samples.to_vec())).eval_nd(inputs, n_out)
    }

    fn dict(size: &[i64], bps: i64, range_len: usize) -> Dictionary {
        let mut d = Dictionary::new();
        d.set("FunctionType", Object::Integer(0));
        d.set("Domain", unit_intervals(size.len()));
        d.set("Range", unit_intervals(range_len));
        d.set(
            "Size",
            Object::Array(size.iter().map(|&s| Object::Integer(s)).collect()),
        );
        d.set("BitsPerSample", Object::Integer(bps));
        d
    }

    /// 2×2 grid, one output, first input fastest: samples at
    /// (0,0)=0, (1,0)=255, (0,1)=0, (1,1)=255 → output equals input 0.
    #[test]
    fn bilinear_grid_interpolates_along_the_fast_axis() {
        let d = dict(&[2, 2], 8, 1);
        let samples = [0u8, 255, 0, 255];
        for (x, y) in [(0.0, 0.0), (0.25, 0.9), (1.0, 0.5)] {
            let out = eval(&d, &samples, &[x, y], 1).unwrap();
            assert!((out[0] - x).abs() < 1e-9, "({x},{y}) -> {out:?}");
        }
    }

    /// Two inputs, two outputs: output `k` copies input `k`.
    #[test]
    fn multi_output_grid_maps_each_axis() {
        let d = dict(&[2, 2], 8, 2);
        // (x,y) corners in stream order (0,0) (1,0) (0,1) (1,1).
        let samples = [0u8, 0, 255, 0, 0, 255, 255, 255];
        let out = eval(&d, &samples, &[0.2, 0.7], 2).unwrap();
        assert!((out[0] - 0.2).abs() < 1e-9 && (out[1] - 0.7).abs() < 1e-9);
    }

    #[test]
    fn sub_byte_samples_are_read_msb_first() {
        let d = dict(&[2, 2], 4, 1);
        // Nibbles 0, F, 0, F.
        let samples = [0x0F, 0x0F];
        let out = eval(&d, &samples, &[1.0, 0.0], 1).unwrap();
        assert!((out[0] - 1.0).abs() < 1e-9);
    }

    /// The grid holds `Range`'s output count per node whatever count the
    /// caller asks for; a request for more outputs than the grid holds
    /// fails.
    #[test]
    fn the_grid_layout_follows_range() {
        let d = dict(&[2], 8, 2);
        // Nodes (out0, out1): (0, 0) and (255, 0).
        let samples = [0u8, 0, 255, 0];
        let out = eval(&d, &samples, &[0.25], 1).unwrap();
        assert!((out[0] - 0.25).abs() < 1e-9, "{out:?}");
        assert!(eval(&d, &samples, &[0.25], 3).is_none());
    }

    /// Each evaluation reads every output's bits at every corner.
    #[test]
    fn cost_counts_the_bits_read() {
        let doc = crate::test_helpers::empty_doc();
        let s = Sampled::compile(DictView::new(&doc, &dict(&[2, 2, 2], 16, 4)), None);
        assert_eq!(s.cost(), 8 * 4 * 16);
    }

    #[test]
    fn truncated_stream_and_size_mismatch_fail() {
        let d = dict(&[2, 2], 8, 1);
        assert!(eval(&d, &[0, 255, 0], &[0.5, 0.5], 1).is_none());
        assert!(eval(&d, &[0, 255, 0, 255], &[0.5, 0.5, 0.5], 1).is_none());
    }
}
