//! Bit-depth expansion helpers for PDF image decoding.
//!
//! PDF images can store samples at 1, 2, 4, 8, or 16 bits per component (bpc).
//! The functions here normalise sub-byte and 16-bit data to 8 bpc so the rest of
//! the pipeline only ever sees one byte per sample.
//!
//! All functions are row-aware: each image row is padded to a whole-byte boundary
//! as required by PDF spec §7.4.1.

// ── Packed-bit unpacking ──────────────────────────────────────────────────────

/// Unpack MSB-first packed sub-byte data (PDF spec §7.4.1) to one byte per sample.
///
/// `bits` ∈ {1, 2, 4}; each row is padded to a whole-byte boundary.
/// `samples_per_row` is the number of samples to extract per row.
/// Each raw value in [0, 2^bits − 1] is transformed by `map`, a pure
/// function, before being pushed.  Bytes past the end of `data` read as 0.
///
/// Returns `None` if `bits` is not in {1, 2, 4}, if
/// `samples_per_row × height` overflows `usize`, or if the output cannot
/// be allocated.
pub(super) fn unpack_packed_bits(
    data: &[u8],
    bits: u32,
    samples_per_row: usize,
    height: u32,
    map: impl Fn(u8) -> u8, // raw_value → output byte
) -> Option<Vec<u8>> {
    // Hard precondition — not a debug_assert so adversarial PDF data cannot
    // trigger a divide-by-zero in release builds.
    let height = usize::try_from(height).ok()?;
    match bits {
        1 => unpack_bytewise::<1, 8>(data, samples_per_row, height, map),
        2 => unpack_bytewise::<2, 4>(data, samples_per_row, height, map),
        4 => unpack_bytewise::<4, 2>(data, samples_per_row, height, map),
        _ => None,
    }
}

/// Samples below which [`unpack_bytewise`] unpacks one sample at a time:
/// its byte table costs `256 × PER_BYTE` stores to build.
const BYTE_TABLE_MIN_SAMPLES: usize = 4096;

/// [`unpack_packed_bits`] at `BITS` bits per sample, `PER_BYTE` samples
/// per byte, over `height` rows: each whole source byte of a row becomes
/// its `PER_BYTE` mapped samples, read from a table indexed by the byte
/// value, and the row's final partial byte the leading samples of its
/// entry.  The padding bits of a row are never read.
fn unpack_bytewise<const BITS: u32, const PER_BYTE: usize>(
    data: &[u8],
    samples_per_row: usize,
    height: usize,
    map: impl Fn(u8) -> u8,
) -> Option<Vec<u8>> {
    const {
        assert!(
            BITS as usize * PER_BYTE == 8,
            "PER_BYTE samples fill a byte"
        );
    };
    let total = samples_per_row.checked_mul(height)?;
    if total < BYTE_TABLE_MIN_SAMPLES {
        return unpack_per_sample(data, BITS, samples_per_row, height, map);
    }
    let row_bytes = samples_per_row.div_ceil(PER_BYTE);
    let whole = samples_per_row / PER_BYTE;
    let tail = samples_per_row % PER_BYTE;
    // The mapped value of each sample value, then the mapped samples of
    // each byte value, most significant sample first.
    let mask = (1u8 << BITS) - 1;
    let levels: [u8; 16] = std::array::from_fn(|v| {
        #[expect(clippy::cast_possible_truncation, reason = "v < 16")]
        map(v as u8 & mask)
    });
    let table: [[u8; PER_BYTE]; 256] = std::array::from_fn(|byte| {
        std::array::from_fn(|s| {
            #[expect(clippy::cast_possible_truncation, reason = "byte < 256")]
            let shifted = (byte as u8) >> (BITS as usize * (PER_BYTE - 1 - s));
            levels[usize::from(shifted & mask)]
        })
    });
    let mut out = super::try_with_capacity(total)?;
    out.resize(total, 0);
    // `total` is non-zero, so `samples_per_row` is.
    for (row, dst) in out.chunks_exact_mut(samples_per_row).enumerate() {
        let start = row.checked_mul(row_bytes)?;
        let src = data.get(start..).unwrap_or_default();
        let src = &src[..src.len().min(row_bytes)];
        let (body, last) = dst.split_at_mut(whole * PER_BYTE);
        let body = body.as_chunks_mut::<PER_BYTE>().0;
        let present = src.len().min(whole);
        for (d, &byte) in body.iter_mut().zip(&src[..present]) {
            *d = table[usize::from(byte)];
        }
        // Whole bytes past the end of the data read as 0.
        body[present..].fill(table[0]);
        if tail != 0 {
            let byte = src.get(whole).copied().unwrap_or(0);
            last.copy_from_slice(&table[usize::from(byte)][..tail]);
        }
    }
    Some(out)
}

/// [`unpack_packed_bits`] one sample at a time over `height` rows, for an
/// image too small to repay [`unpack_bytewise`]'s table.
fn unpack_per_sample(
    data: &[u8],
    bits: u32,
    samples_per_row: usize,
    height: usize,
    map: impl Fn(u8) -> u8,
) -> Option<Vec<u8>> {
    let samples_per_byte = (8 / bits) as usize;
    let row_bytes = samples_per_row.div_ceil(samples_per_byte);
    let mut out = super::try_with_capacity(samples_per_row.checked_mul(height)?)?;
    let mask: u8 = (1u8 << bits) - 1; // bits ≤ 4 ⟹ 1u8<<bits ≤ 16 — no overflow

    for row in 0..height {
        let row_start = row.checked_mul(row_bytes)?;
        let row_data = if row_start < data.len() {
            &data[row_start..data.len().min(row_start + row_bytes)]
        } else {
            &[]
        };
        // Sample 0 occupies the most-significant `bits` bits of byte 0.
        // e.g. bits=4, byte=[ab cd]: s=0 → shift=4, s=1 → shift=0.
        for s in 0..samples_per_row {
            let byte_idx = s / samples_per_byte;
            let shift = bits as usize * (samples_per_byte - 1 - (s % samples_per_byte));
            let byte = row_data.get(byte_idx).copied().unwrap_or(0);
            let val = (byte >> shift) & mask;
            out.push(map(val));
        }
    }
    Some(out)
}

// ── N-bpp expansion ───────────────────────────────────────────────────────────

/// Expand N-bits-per-sample packed data (MSB first) to 1 byte per sample, scaled to 0–255.
///
/// `BITS` must be 2 or 4 (enforced at compile time).  Samples are scaled to the
/// full 0–255 range:
/// - bpc 2: 4 levels  → 0x00, 0x55, 0xAA, 0xFF  (value × 85)
/// - bpc 4: 16 levels → 0x00, 0x11, 0x22, …, 0xFF  (value × 17)
///
/// `components` is the number of samples per pixel (1 for Gray, 3 for RGB).
/// Each row is padded to a whole number of source bytes (PDF spec §7.4.1).
///
/// Returns `None` if `width × height × components` overflows `usize`.
pub(super) fn expand_nbpp<const BITS: u32>(
    data: &[u8],
    width: u32,
    height: u32,
    components: usize,
) -> Option<Vec<u8>> {
    const { assert!(BITS == 2 || BITS == 4, "expand_nbpp: BITS must be 2 or 4") };
    // BITS ∈ {2, 4} ⟹ 1u8<<BITS ≤ 16 and (1u8<<BITS)-1 ≤ 15 — no overflow.
    let max_val = (1u8 << BITS) - 1;
    // Scale factor: maps max sample value to 255.
    // bpc 2: max=3,  scale=85  (3×85=255)
    // bpc 4: max=15, scale=17  (15×17=255)
    let scale = 255u16 / u16::from(max_val);
    let width_usize = usize::try_from(width).ok()?;
    let samples_per_row = width_usize.checked_mul(components)?;
    unpack_packed_bits(data, BITS, samples_per_row, height, |val| {
        // val ≤ max_val ≤ 15; val*scale ≤ 255 — fits u8.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "val ≤ 15; val*scale ≤ 255 — fits u8"
        )]
        {
            (u16::from(val) * scale) as u8
        }
    })
}

/// Expand N-bits-per-index packed Indexed-image stream (MSB first) to 1 byte per index.
///
/// Unlike [`expand_nbpp`], values are NOT scaled — they are raw palette indices in
/// [0, 2^bits − 1].  `bits` ∈ {1, 2, 4}.  Rows are padded to a byte boundary.
///
/// Returns `None` if `width × height` overflows `usize`.
pub(super) fn expand_nbpp_indexed(
    data: &[u8],
    width: u32,
    height: u32,
    bits: u32,
) -> Option<Vec<u8>> {
    let width_usize = usize::try_from(width).ok()?;
    unpack_packed_bits(data, bits, width_usize, height, |val| val)
}

// ── 16-bpp downsampling ───────────────────────────────────────────────────────

/// Downsample 16-bit-per-sample big-endian data to 8 bits per sample.
///
/// Takes the high byte of each 16-bit sample (`sample >> 8`), discarding the low
/// byte.  A value of 0xFFFF maps to 0xFF; 0x0100 maps to 0x01; 0x00FF maps to 0x00.
/// `components` is the number of samples per pixel.
///
/// Samples past the end of short `data` are 0.  Returns `None` if
/// `width × height × components` overflows `usize` or the output cannot be
/// allocated.
pub(super) fn downsample_16bpp(
    data: &[u8],
    width: u32,
    height: u32,
    components: usize,
) -> Option<Vec<u8>> {
    let width_usize = usize::try_from(width).ok()?;
    let height_usize = usize::try_from(height).ok()?;
    let npixels = width_usize.checked_mul(height_usize)?;
    let n_samples = npixels.checked_mul(components)?;
    // Each 16-bit sample is big-endian; take the high byte (bytes 0, 2, 4, …).
    let mut out = super::try_with_capacity(n_samples)?;
    out.extend(
        data.as_chunks::<2>()
            .0
            .iter()
            .take(n_samples)
            .map(|pair| pair[0]),
    );
    out.resize(n_samples, 0);
    Some(out)
}

/// The 16-bit big-endian samples of `data` as native `u16`, for a
/// `width × height` image of `components` samples per pixel; samples past
/// the end of short data are 0.  `None` when the count overflows or the
/// buffer cannot be allocated.
pub(super) fn expand_16bpp(
    data: &[u8],
    width: u32,
    height: u32,
    components: usize,
) -> Option<Vec<u16>> {
    let n_samples = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(components)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n_samples).ok()?;
    out.extend(
        data.as_chunks::<2>()
            .0
            .iter()
            .take(n_samples)
            .map(|&pair| u16::from_be_bytes(pair)),
    );
    out.resize(n_samples, 0);
    Some(out)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── expand_nbpp (bpc 2 and 4) ─────────────────────────────────────────────

    #[test]
    fn expand_2bpp_all_levels() {
        // One byte = 4 samples × 2 bits, MSB first.
        // 0b11_10_01_00 = 0xE4 → values [3, 2, 1, 0] → scaled [255, 170, 85, 0]
        let data = [0b1110_0100u8];
        let out = expand_nbpp::<2>(&data, 4, 1, 1).unwrap();
        assert_eq!(out, [255, 170, 85, 0]);
    }

    #[test]
    fn expand_2bpp_single_pixel() {
        // Value 0b01 at bits 7-6 of byte → value 1 → 85.
        let data = [0b0100_0000u8];
        let out = expand_nbpp::<2>(&data, 1, 1, 1).unwrap();
        assert_eq!(out, [85]);
    }

    #[test]
    fn expand_4bpp_all_levels_two_pixels() {
        // Byte 0xFA → upper nibble 0xF=15 → 255; lower nibble 0xA=10 → 170.
        let data = [0xFAu8];
        let out = expand_nbpp::<4>(&data, 2, 1, 1).unwrap();
        assert_eq!(out, [255, 170]);
    }

    #[test]
    fn expand_4bpp_row_boundary_padding() {
        // 3 pixels at bpc=4 → 1.5 bytes → padded to 2 bytes per row.
        // Byte 0: pixels 0=0xA(170), 1=0x5(85). Byte 1: pixel 2=0x0(0), padding nibble ignored.
        let data = [0xA5u8, 0x00u8];
        let out = expand_nbpp::<4>(&data, 3, 1, 1).unwrap();
        assert_eq!(out, [170, 85, 0]);
    }

    #[test]
    fn expand_2bpp_multi_row_padding() {
        // 3 pixels × 2 bpc = 6 bits → padded to 1 byte per row.
        // Row 0: byte 0b11_10_01_xx → values [3, 2, 1] → [255, 170, 85], 2 pad bits ignored.
        // Row 1: byte 0b00_01_10_xx → values [0, 1, 2] → [0, 85, 170].
        let data = [0b1110_0100u8, 0b0001_1000u8];
        let out = expand_nbpp::<2>(&data, 3, 2, 1).unwrap();
        assert_eq!(out, [255, 170, 85, 0, 85, 170]);
    }

    // ── expand_nbpp_indexed ───────────────────────────────────────────────────

    #[test]
    fn expand_nbpp_indexed_4bpp() {
        // Byte 0xAF → upper nibble = index 10, lower nibble = index 15.
        let out = expand_nbpp_indexed(&[0xAFu8], 2, 1, 4).unwrap();
        assert_eq!(out, [10, 15]);
    }

    #[test]
    fn expand_nbpp_indexed_2bpp() {
        // Byte 0b11_10_01_00 = 0xE4 → indices [3, 2, 1, 0].
        let out = expand_nbpp_indexed(&[0xE4u8], 4, 1, 2).unwrap();
        assert_eq!(out, [3, 2, 1, 0]);
    }

    #[test]
    fn expand_nbpp_indexed_1bpp() {
        // Byte 0b1010_0000 → indices [1, 0, 1, 0, 0, 0, 0, 0] (8 pixels).
        let out = expand_nbpp_indexed(&[0b1010_0000u8], 8, 1, 1).unwrap();
        assert_eq!(out, [1, 0, 1, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn expand_nbpp_indexed_short_input_zero_pads() {
        // Empty data → all zeros (palette index 0 = first entry).
        let out = expand_nbpp_indexed(&[], 4, 1, 2).unwrap();
        assert_eq!(out, [0, 0, 0, 0]);
    }

    // ── Byte-table unpacking ──────────────────────────────────────────────────

    /// Deterministic pseudo-random bytes.
    fn noise(len: usize, mut seed: u32) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed.to_be_bytes()[0]
            })
            .collect()
    }

    /// The byte table gives the per-sample unpacking at every depth, for
    /// row widths that end mid-byte (whose padding bits are set here) and
    /// for data that ends early, mid-row or before the last row.
    #[test]
    fn bytewise_matches_per_sample() {
        let maps: [fn(u8) -> u8; 3] = [|v| v, |v| v.wrapping_mul(85) ^ 0xFF, |v| !v];
        for bits in [1u32, 2, 4] {
            let per_byte = (8 / bits) as usize;
            for samples_per_row in [1u32, 7, 8, 9, 63, 64, 65, 1001, 4099] {
                let height = BYTE_TABLE_MIN_SAMPLES.div_ceil(samples_per_row as usize) + 1;
                let full = (samples_per_row as usize).div_ceil(per_byte) * height;
                let data = noise(full, bits * 7919 + samples_per_row);
                let (samples_per_row, height_u32) =
                    (samples_per_row as usize, u32::try_from(height).unwrap());
                for len in [full, full - 1, full / 2 + 3, 0] {
                    for map in maps {
                        let fast = unpack_packed_bits(
                            &data[..len],
                            bits,
                            samples_per_row,
                            height_u32,
                            map,
                        )
                        .expect("unpacks");
                        let slow =
                            unpack_per_sample(&data[..len], bits, samples_per_row, height, map)
                                .expect("unpacks");
                        assert!(fast.len() >= BYTE_TABLE_MIN_SAMPLES);
                        assert_eq!(
                            fast, slow,
                            "{bits} bits, {samples_per_row} wide, {len} bytes"
                        );
                    }
                }
            }
        }
    }

    /// A 1-bit row unpacks MSB first, stops at its width and ignores its
    /// padding bits, on either side of the table threshold.
    #[test]
    fn one_bit_rows_ignore_padding() {
        for height in [1u32, 1000] {
            // 10 samples: one whole byte and two bits of the next, whose
            // six padding bits are set.
            let row = [0b1000_0001u8, 0b0111_1111];
            let data: Vec<u8> = row
                .iter()
                .copied()
                .cycle()
                .take(2 * height as usize)
                .collect();
            let out = unpack_packed_bits(&data, 1, 10, height, |v| v * 0xFF).expect("unpacks");
            let want = [0xFF, 0, 0, 0, 0, 0, 0, 0xFF, 0, 0xFF];
            assert_eq!(out.len(), 10 * height as usize);
            for got in out.as_chunks::<10>().0 {
                assert_eq!(*got, want);
            }
        }
    }

    // ── downsample_16bpp ──────────────────────────────────────────────────────

    #[test]
    fn downsample_16bpp_takes_high_byte() {
        // Two 16-bit big-endian samples: 0xABCD → 0xAB, 0x1234 → 0x12.
        let data = [0xABu8, 0xCD, 0x12, 0x34];
        let out = downsample_16bpp(&data, 2, 1, 1).unwrap();
        assert_eq!(out, [0xAB, 0x12]);
    }

    #[test]
    fn downsample_16bpp_max_is_255() {
        // 0xFFFF → high byte 0xFF; 0x0000 → 0x00.
        let data = [0xFFu8, 0xFF, 0x00, 0x00];
        let out = downsample_16bpp(&data, 2, 1, 1).unwrap();
        assert_eq!(out, [0xFF, 0x00]);
    }

    #[test]
    fn expand_16bpp_keeps_every_bit_and_zero_extends() {
        let out = expand_16bpp(&[0xAB, 0xCD, 0x12, 0x34, 0x56], 1, 1, 3).unwrap();
        assert_eq!(out, [0xABCD, 0x1234, 0x0000]);
        let high = downsample_16bpp(&[0xAB, 0xCD], 1, 1, 1).unwrap();
        assert_eq!(high[0], (0xABCD_u16 >> 8) as u8);
    }

    #[test]
    fn downsample_16bpp_short_input_is_zero_extended() {
        // 1 pixel RGB 16bpp needs 6 bytes; the missing third sample is 0.
        let out = downsample_16bpp(&[0xAB, 0xCD, 0x12, 0x34, 0x56], 1, 1, 3).unwrap();
        assert_eq!(out, [0xAB, 0x12, 0x00]);
    }
}
