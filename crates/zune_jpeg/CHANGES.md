# Changes from upstream

This crate is a local fork of `zune-jpeg`, vendored from upstream commit
`9706202c268cd69276a4a1144261a988a0d77440` (2026-05-01, crate version 0.5.15
plus unreleased changes). It is not published and changes are not sent
upstream.

Every change keeps decoded output byte-identical to the vendored baseline
unless the entry says otherwise.

## Vendoring

- `UPSTREAM.toml` records the base (repository, path, commit, date,
  version). `scripts/check_vendored.py`, run weekly by the
  `Vendored upstream` workflow, reports upstream commits to the crate,
  newer crates.io releases and RustSec advisories after that base. Bring
  wanted upstream changes over by hand and update `UPSTREAM.toml`.

- The fork was first vendored at the 0.5.15 release (upstream commit
  `31d81fed`, 2026-03-26), then moved to the base above. The base is ahead
  of the release by: arithmetic entropy decoding (SOF9 and SOF10, the
  `arith` feature); a bounds check missing from the AVX2 and NEON
  YCbCr → RGB conversions; a corrected component stride for unusual
  sampling factors and the up-sampling scratch space sized for them; no
  panic on an unusual component count, nor on an oversized DC prediction;
  wrapping multiplication when a coefficient is dequantised. It predates upstream's resumable (incremental) decoding, which this
  project does not use. Upstream history after the base is reviewed up to
  commit `d07c56c6` (2026-12-23, 0.5.19): the "Upstream review" sections
  below list what was brought over and what was left out.

- Kept: `src/`, `tests/`, `README.md`, `Changelog.md`, `Benches.md` and the
  three licence files (upstream's symlinks to its repository root replaced
  by the files themselves). Left out: `fuzz/` (upstream's fuzz targets) and
  `.gitignore`.

- `Cargo.toml`: `rust-version` is 1.89: upstream's 1.77.1, raised by this
  fork's AVX-512 tier, whose intrinsics are stable since 1.89, and its
  `as_chunks` and `is_multiple_of` calls, so clippy's MSRV-gated lints judge
  upstream's code by about the toolchain it was written for (the
  repository's own crates declare 1.100); `publish = false`; `zune-core` is
  the crates.io release instead of upstream's sibling directory (the crate
  builds against 0.5.3 unchanged); the unused `zune-ppm` dev-dependency is
  dropped; the lint table is empty, so the crate is linted with clippy's
  defaults.

- `tests/`: the images the suites read from upstream's repository-level
  `test-images/jpeg/` directory are copied into `tests/images/` and the
  `include_bytes!` paths point there.

- `src/lib.rs`: the crate-level `#![warn(clippy::pedantic, ...)]` block and
  the stray `#![macro_use]` are removed, and the `idct` module is private
  under every configuration (upstream made it public under `cfg(fuzzing)`
  for the fuzz target left out above).

- Clippy's default findings are fixed in place, none changing behaviour:
  `as_chunks` / `as_chunks_mut` for `chunks_exact` with a constant size
  (and the array conversions that made redundant), a redundant reference
  in a `write!` argument, and doc-comment layout.

- The sources are formatted with the workspace's rustfmt settings
  (upstream uses nightly-only options).

## Changes in this fork

- **Sequential frames coded in several scans decode correctly (output
  changes).** A baseline or extended-sequential frame whose components are
  spread over several scans is buffered whole and decoded scan by scan.
  Three defects, all in `mcu.rs`:

  - The entropy decoder finds the marker that follows a scan before the
    decoder reaches it (the bit reader up to eight bytes early), and the
    row loop acted on it at the end of the row in progress: a scan whose
    last rows fit in those bytes lost them (a flat 16×16 image with one
    scan per component decoded its second block row as zero
    coefficients). A marker that ends the scan is now acted on after the
    scan's last row, or when the scan's data is used up. The same held
    for a single-scan frame followed by a marker other than EOI.
  - A scan of one component of a subsampled frame was read with the MCU
    row count and each row placed `vertical_sample` block rows apart; the
    scan has the component's own number of block rows, one after the
    other. A scan of several components (`Y` then `Cb Cr`, say) was read
    one block per component in raster order; it is coded in MCUs.
  - A scan whose last block leaves no marker in the lookahead ended the
    decode; the marker after it is now read. Each scan starts its own
    restart interval.

  Upstream fixed the first two later (commits `90b6bbca`, `0346b875`); the
  code here is ours. `tests/scan_layouts.rs` decodes one set of
  coefficients in every scan layout and requires identical pixels.

- **Arithmetic decoding is on by default** (`arith` is an optional
  feature upstream). `tests/arithmetic.rs` decodes arithmetic-coded
  lossless transcodes of Huffman-coded files (sequential, restart
  intervals, a scan per component, progressive; four subsamplings, gray,
  four components) and requires the Huffman decode within one level, and
  damages every byte of six such streams without a panic.
  `tests/arithmetic_progressive.rs` and its images are upstream's (commit
  `8cccb0b0`), its strict decodes of the two jpegsuite streams changed (see
  below).

- **Arithmetic decoding, three fixes brought over from upstream.**
  `BitStream::marker_ends_data` (upstream `52300d39`): a row of an
  arithmetic-coded scan is not cut short at a marker, the decoder being
  fed zero bytes until the scan is complete. The decoder is fed zeros
  after an acknowledged EOI as after any marker (`99a07c79`). A
  progressive AC scan in which the decoder finds no end of band keeps the
  coefficients decoded so far and skips the scan's remaining blocks
  instead of failing the image (`8cccb0b0`); here (ours) the rows from the
  abandoned block row on do not count as intact for `intact_rows`, and a
  strict decode fails, as libjpeg reports the band a bad arithmetic code.
  Upstream's `tests/arithmetic_progressive.rs` decoded its two jpegsuite
  streams with such bands strictly; it now requires the strict decode to
  fail and the other to match libjpeg's pixels with fewer rows than the
  height intact (the streams' arithmetic decode differs from their Huffman
  transcodes by up to 54 levels: the band's later blocks are lost). Test:
  `arithmetic::an_ac_band_without_an_end_of_band_is_not_intact`.

- **`JpegDecoder::intact_rows` (new API): how much of an image was decoded
  from data that was present.** The number of leading image rows the last
  decode produced from entropy-coded data that was all there and well
  formed: the height for a complete stream, with or without its EOI; fewer
  when a scan's data stops (at the end of the input or at a marker)
  before the scan's last block, when the entropy decoder met an error a
  decode that is not strict carries on from, or when the scans decoded
  leave a component uncoded or a coefficient of a progressive frame short
  of its full precision. The Huffman bit reader counts the bits it makes
  up (`fill_bits`, a `u64`: zeros past a marker, an EOI or the end of the
  input), which are the lowest of its buffer, so one has been consumed exactly
  when fewer bits are left; the row loops ask after every row. Within
  eight bytes of the end of the input the buffer is filled by a separate
  cold routine that counts the bytes it reads past the end, so the hot
  refill is unchanged. An arithmetic-coded scan that stops at a marker
  short of its blocks is not detected (the arithmetic decoder reads zeros
  past a marker as a matter of course). `tests/intact_rows.rs` cuts noise
  images at every byte of their scan data. The row index passed to
  `decode_mcu_width` and `inner_decode_mcu_width` is named `row` (upstream:
  `mcu_height`).

- **Streams that stop short: a decode that is not strict draws more of
  them (output changes for such streams only).** Past the end of the input
  the bit reader supplies zeros, as it does past a marker, instead of
  failing once its buffer is empty: the row in progress is completed and
  the row loop stops at the next. `overread_by` counts bytes read past the
  end only (it counted the last byte of the input too, which stopped a
  complete single-scan stream without EOI one row early when its last
  rows were a few bytes long). A marker segment between scans that cannot
  be read, and a row that fails in a frame of several scans, end the image
  with the scans decoded so far drawn, where they failed the decode or
  left the image blank. So does a progressive frame of more scans than
  `max_scans` (100 by default), with no row counted intact; a strict decode
  still fails (`invalid_images::a_progressive_frame_past_the_scan_limit_is_drawn_partial`).
  The marker after the first scan of a progressive
  frame is read from the stream when the entropy decoder has not run into
  it (it was an error).

- **A DNL segment after the first scan is read and skipped** (it was an
  error, and ended a decode that is not strict with the scan's rows after
  the one the bit reader found it in reported damaged). The frame keeps
  the height of its header; a header height of zero is still refused.
  Within a scan's data the segment waits for the scan's last row, as the
  markers between scans do. Test:
  `intact_rows::a_dnl_segment_after_the_first_scan_is_skipped`.

- **A refinement correction bit past a marker is a counted fill bit.**
  Every correction bit of a successive-approximation refinement (DC, AC,
  and AC inside an end-of-band run) is read by
  `BitStreamHuffman::refine_bit`: a refill that stops at a marker with no
  bit left is followed by one that supplies counted fill bits, as past the
  end of the data elsewhere, so the block's rows are not counted intact.
  Upstream failed the scan there for the DC and AC reads (ending a decode
  that is not strict with the scans before it drawn), and inside an
  end-of-band run read the bit as an uncounted zero, which left a block
  short of its last correction reported intact. Test:
  `bitstream::refine_tests::a_correction_bit_past_a_marker_is_a_fill_bit`.

- **`JpegDecoder::set_max_coefficient_bytes` (new API): a limit on the
  coefficients a frame holds whole.** A progressive frame, and a
  sequential frame whose components are coded in several scans, keep two
  bytes per sample of every component until the last scan, besides the
  output; a few dozen bytes of headers can declare a frame of gigabytes.
  Over the limit the decode fails before the coefficients are allocated,
  strict or not. The default is no limit, so decodes are unchanged
  otherwise. Both allocation sites share `JpegDecoder::coefficient_planes`.
  Test: `invalid_images::coefficients_over_the_limit_are_not_allocated`.

- **An AVX-512 tier for the IDCT, YCbCr to RGB and the up-sampling
  filters** (new files `idct/avx512.rs`, `color_convert/avx512.rs`,
  `upsampler/avx512.rs`; output unchanged). Chosen at run time, with the
  `std` feature, where AVX2 is allowed (`DecoderOptions::use_avx2`) and
  the CPU has AVX-512 F and BW (and VBMI for the colour conversion);
  otherwise the AVX2 tier as before. The three dispatchers share one gate,
  `misc::avx512_allowed`, which the environment variable
  `ZUNE_JPEG_NO_AVX512` (any value, read once per process) closes, so that
  the AVX2 tier runs end to end on a CPU that has both; the whole test
  suite passes either way on an AVX-512 machine. Every AVX-512 kernel is an
  `unsafe fn` the dispatcher wraps in a closure. Each computes the AVX2 tier's
  operations per sample on 512-bit vectors: the 8×8 IDCT holds two rows
  to a register, its passes regrouped (wrapping sums do not depend on
  their order) and its transposes eight `vpermt2d` each; YCbCr to RGB
  converts 32 pixels at a time (`ColorConvert32Ptr`,
  `JpegDecoder::color_convert_32`, used by `color_convert_ycbcr` for the
  whole chunks of 32, the rest through the 16-pixel converter as before)
  and interleaves the channels with two `vpermt2b`; the filters step 32
  samples. The 4×4 and DC-only IDCTs are unchanged. Tests, each calling
  the new code directly against the scalar and AVX2 code:
  `idct::avx512::tests` (200 000 blocks, dense to DC-only, magnitudes to
  2^20, three strides; the two transposes), `color_convert::avx512::tests`
  (every Cb/Cr pair at three luma rows), `upsampler::avx512::tests` (every
  width from 3 to 300, horizontal, vertical and both). Over 40 baseline
  4:2:0 frames of corpus-07 (223 Mpx), one core: 475 → 448 ms (−5.8 %);
  over 40 progressive 4:4:4 frames of corpus-08: 522 → 490 ms (−6.1 %);
  checksums identical. Rendered at 150 dpi, one thread: corpus-07
  20.4 → 19.8 G user cycles (−2.7 %), corpus-08 and -09 (pages 1–60)
  −0.5 %; page hashes identical.

- The AVX-512 tests' feature check (`supported` in each `tests` module)
  goes through the repository's `tests/support/simd_tier.rs`, included as
  the test-only module `simd_tier` (`lib.rs`): a CPU without the features
  prints a skip line naming the test, and under `RR_REQUIRE_SIMD=1` a skip
  for a feature `/proc/cpuinfo` lists fails the test.

- **`JpegDecoder::adobe_transform` and `JpegDecoder::set_input_colorspace`
  (new API): the APP14 transform, and an input colour space chosen by the
  caller.** `adobe_transform` returns the colour transform of the stream's
  Adobe APP14 segment once the headers are decoded (`None` without one, or
  before). `set_input_colorspace`, after the headers, replaces the colour
  space resolved from them for the decode that follows; it fails before
  the headers and for a colour space whose component count is not the
  frame's. A container that carries the transform outside the stream (the
  PDF `DCTDecode` filter's `/ColorTransform`) decides with the first and
  applies with the second. Decodes that call neither are unchanged. Tests
  in `tests/app14.rs`: `adobe_transform_is_reported_once_the_headers_are_decoded`,
  `an_input_colorspace_set_after_the_headers_replaces_the_resolved_one`
  (three components without APP0/APP14 taken as RGB give the YCbCr
  samples unconverted), `four_components_can_be_taken_as_ycck`,
  `an_input_colorspace_needs_the_headers_and_the_frame_component_count`.

- **`JpegDecoder::set_scale_denominator` (new API): decoding at 1/2, 1/4
  or 1/8 of the frame's size.** Output changes only for a decoder that
  calls it. Each block is transformed straight to 4 × 4, 2 × 2 or 1 × 1
  samples (`src/idct/scaled.rs`): each sample is the mean of the square
  of samples the full 8 × 8 transform gives, computed from the
  coefficients in 13-bit fixed point with two fractional bits between the
  passes (the full transform's), then rounded and clamped once; the
  kernels read the coefficients only, so the 4×4-IDCT contract that they
  stay zero past the first 4 × 4 holds. A component sampled at `1/r` of
  the highest rate is transformed to blocks `r` times larger (at most
  8 × 8), so every component lands on one grid and nothing is
  up-sampled; a frame whose components are subsampled by different
  ratios along the two axes (4:2:2, 4:4:0) or past what the scale
  leaves room for decodes in full, and `scale_denominator()` reports the
  denominator in effect (1 then), `scaled_dimensions()` the output size,
  `ceil(W / d) × ceil(H / d)`. Luma output from a YCbCr frame decodes and
  checks only the first component, so a 4:2:2 frame reduces for gray.
  Baseline, progressive, restart-interval and arithmetic-coded frames
  all reduce; `intact_rows` stays in frame rows. The blocks and the
  per-component strides carry their block size (`Components::block`,
  `JpegDecoder::block`); at denominator 1 every path is the one before,
  byte for byte. Tests: `idct::scaled::tests` (500 blocks from DC-only to
  dense, each sample within one level of the clamped mean of the
  floating-point 8 × 8 transform; the padding between rows untouched;
  flat DC blocks), `tests/scaled.rs` (every test image of `tests/images/`
  but the cut ones, in each output colour space, at 1/2, 1/4 and 1/8,
  against the full decode box-averaged: gray within 12 levels, mean 0.5;
  colour, whose subsampled chroma is not up-sampled first and whose
  32 × 32 Adobe CMYK image clamps at 81 % of its samples, within 64,
  mean 6; 4:2:2 and 4:4:0 decoded in full for RGB and reduced for gray;
  an unsupported denominator decoding in full; a cut stream's intact rows
  in frame rows at every scale).

- **Eleven-bit Huffman lookahead (output unchanged).** `HUFF_LOOKAHEAD`
  (`huffman.rs`) is 11 instead of 9, so the lookup tables resolve more
  codes, and the combined AC table more code-plus-magnitude pairs, in one
  read. The packed AC entry still fits: code length plus magnitude bits is
  at most 11 in its four-bit field. Decoded samples are identical
  (checksums of corpus-07's 162 baseline and corpus-08's 388 progressive
  JPEGs unchanged; the suite passes). One core, best of the runs: baseline
  −7.1 % (Ryzen 9 9900X3D), −5.8 % (i7-8700K); progressive +0.7 %
  and −1.7 %. 12 bits was slower than 11 on the baseline set.

## Upstream review (9706202c..7fd6c70b)

The 139 upstream commits to the crate after the base were read; the fixes
that apply to this fork's code are brought over by hand, each with a test
that failed before. Complete, well-formed streams decode to the same bytes
as before unless an entry says otherwise.

### Brought over

- **AC run past the end of a block** (`8800effb`, `168a3b7b`). A run that
  takes the zig-zag position past 63 was written at `position & 63` on the
  Huffman slow paths (baseline and progressive), over the DC or a low
  frequency, and at 63 on the fast paths, so one damaged stream decoded
  two ways. On every path, skipped blocks included, a strict decode now
  fails and any other puts the coefficient on position 63; the row counts
  as damaged for `intact_rows` (ours). Output changes for such streams
  only. Test: `invalid_images::ac_run_past_end_of_block` (upstream's,
  with the `intact_rows` checks added).

- **Huffman tables are checked scan by scan** (`88f5b1d2`). The tables of
  every component were required before the first scan, which refused a
  frame whose later scan uses tables defined between the scans. A later
  scan whose tables are missing ends a decode that is not strict with the
  earlier scans drawn and no row reported whole (ours). Tests:
  `non_interleaved::decode_non_interleaved_with_luma_last` (upstream's
  image), `non_interleaved::scan_with_undefined_tables`.

- **A scan of a component already coded is not decoded** (after `0041cb1f`,
  `590214e4`, `e62542ac`; the code is ours). A sequential frame codes each
  component once; decoding a further scan of it replaced the component
  (with gray when the scan had no data), and walked every row of blocks
  however little data the scan had: 1,000 empty scans appended to a frame
  cost 1,000 passes over it. A strict decode fails; any other ends the
  image there, complete. That bounds the scans of a frame by its
  components, so upstream's limit of `max_scans` scans is not needed.
  Output changes for such streams only. Tests:
  `non_interleaved::scan_after_the_last_component_is_not_part_of_the_image`,
  `invalid_images::scans_after_the_last_component_are_not_walked`.

- **Gray output of a vertically subsampled frame coded in several scans**
  (`393425a6`). The rows of MCUs were cut from the component buffer by its
  length, which is double for such a decode: a sequential frame panicked,
  a progressive one drew the wrong rows. Test:
  `color_output::luma_matches_y_of_ycbcr_for_vertically_sampled_images`.

- **Components the output colour space does not use** (`94661f44`,
  `24a891ae`): their empty buffers are neither carried over nor
  up-sampled (a panic for a subsampled frame decoded to `LumaA`, now the
  error other layouts give). Tests:
  `color_output::unsupported_lumaa_output_*`.

- **Sampling factors that are not 1 or 2 beside a vertically sampled
  component** (`d94b25ad`): the rows held back until the next row of MCUs
  are the component's up-sampled ones, not its coefficients. Output
  changes for such frames. Test:
  `color_output::generic_upsampling_preserves_delayed_boundary_rows`.

- **CMYK and YCCK to RGBA** (`fe9d4da7`): rows and pixels are four bytes
  wide and alpha is 255. Tests: `color_output::cmyk_rgba_*`,
  `color_output::ycck_rgba_*`.

- **The input colour space is decided when the headers are read**
  (`9a8663b0`, `2fa0e417`; the rules are ours). It was settled during the
  decode, so `input_colorspace()` after `decode_headers()` said CMYK for
  an RGB frame with an Adobe transform of 0, and an APP14 segment after
  the frame header overrode the component count (a gray frame became a
  one-band image). The component count comes first (one component is
  gray, four are YCCK with transform 2 and CMYK otherwise), then the
  Adobe transform, then component identifiers `R`, `G`, `B` without an
  APP14 segment. Output changes for two layouts: an APP14 segment after
  the frame header of a gray or four-component frame, and three
  components named `R`, `G`, `B` with a transform of 1 or 2 (now YCbCr, as
  the segment says; they were taken for RGB). Tests: `app14` (upstream's
  suite and images, with `single_component_is_luma_with_any_app14_transform`).

- **A sequential Huffman-coded stream without its tables** (`aa4b64f7`)
  uses the tables of section K.3, as only a Motion JPEG frame with an
  `AVI1` segment did. Tests: `abbreviated`.

- **A data byte of 0xFF at the very end of the input** (after `d0e4fa32`,
  `95c0fa06`; the code is ours): the zero read past the end is not a
  stuffed byte, so the 0xFF counts as made-up bits for `intact_rows`.
  Test: `intact_rows::a_cut_after_a_data_byte_of_ff_is_not_whole`.

- **The inverse DCT and YCbCr → RGB conversion round as libjpeg's accurate
  integer decode (output changes)** (`8385ce39`, `80193182`, `3820eb5f`,
  `c0b6a3fd`). The transform uses 13-bit constants and two fractional bits
  between passes, and no longer adds the first pass's rounding bias to the
  second; the full, 4×4 and DC-only transforms agree. The conversion uses
  16 fractional bits and rounds halves up; each coefficient is split into
  a whole part, applied as additions, and a fraction that fits a signed
  16-bit multiplier, which the AVX2 path takes from upstream and the NEON
  path does in the same form (upstream's NEON corrects its old 14-bit
  products instead). Upstream's BGR SIMD paths are left out.
  Over 346 streams (this crate's 91 test images, 255 images of 22 PDFs)
  0.29 % of the samples change, by at most 3 levels. Against
  `djpeg -dct int` (libjpeg-turbo 2.1.5; CMYK through PIL's
  libjpeg-turbo; 288 of the streams, YCCK left out), gray, CMYK and 4:4:4
  frames now match exactly (they differed in 0.4 %, 1.1 % and 1.7 % of
  their samples, by up to 1, 1 and 3 levels); subsampled frames still
  differed by their chroma up-sampling, whose rounding was unchanged (now
  exact too, see the up-sampling entry under the review through
  `d8a24082`), and their mean error dropped by 8 to 15 %. Against `djpeg -dct float` the
  mean error is unchanged within 0.005 levels per image. Scalar, AVX2 and
  NEON decode all 346 streams to identical bytes. Tests: `idct::tests`
  (upstream's), `color_convert::tests` (upstream's exhaustive check,
  rewritten for the converters here), `libjpeg_parity`, and
  `scan_layouts::progressive_matches_sequential`, which now requires
  equal samples.

- **AC refinement refills the bit buffer only for a correction bit**
  (`2be3e47d`, brought over 2026-11-18). Inside an end-of-band run the
  successive-approximation refinement of a block read the bit buffer's
  refill check after every coefficient; it is now made before each
  correction bit, which only nonzero coefficients read. The bits read are
  the same. Over 40 progressive 4:4:4 frames of corpus-08 (59 Mpx), one
  core: 24.38 → 22.58 G instructions (−7.4 %), user cycles within the
  run-to-run spread (8.07–8.53 G before, 8.12–8.44 G after); output
  checksums identical. Reading the correction bits of a block's nonzero
  coefficients up to 32 at a time, with and without a branch per bit,
  was tried on top: 23.49 G instructions, cycles no lower; not taken.

### Already here, in this fork's own code

- Sequential frames in several scans (`0346b875`, `90b6bbca`, `dc4211c6`)
  and the restart interval starting again at every scan (`ab211bb1`): see
  "Changes in this fork". Upstream's tests for them
  (`read_ahead_marker_does_not_drop_final_scan_row`,
  `restart_interval_resets_at_each_non_interleaved_scan`, the DC table
  selectors of `50974519`) pass on the fork.
- Arithmetic decoding (`52300d39`, `99a07c79`, `8cccb0b0`).
- Streams that stop short (`5fb24de4`, `c7b40903`, `5a5f9822`, `bcb686e6`,
  and their tests `73d77c56`, `c727560d`): `intact_rows` and the bit
  reader's count of made-up bits.
- `d133c8e4` restores a guard the base still has; `961f9324` and
  `2e540da3` change one table index and change it back.

### Left out

- **Resumable (incremental) decoding, cancellation, raw-plane, iMCU-row
  and scanline output**, with their fixes, tests, documentation and fuzz
  targets: APIs this project does not use, and most of the changes to the
  scan loops. `cd0e42f1` `6f862f29` `26b51679` `9944127e` `18cebfa3`
  `fb0f27bb` `4b609830` `26797e76` `babf5c25` `8016f59d` `8620bb88`
  `ebaefe98` `7e0999fe` `d221107a` `d77ed371` `441101c4` `a15916bf`
  `ea004bee` `43624422` `cd53f20f` `6dc33271` `96b4dbfd` `07f19feb`
  `2a7551a2` `b4aa76c3` `be589016` `9d2ba803` `9260d033` `dc61956e`
  `36f8e8d2` `077efb86` `a61dae59` `a1751bc5` `bd1f8193` `f0358ad0`
  `e096f7b8` `367588ef` `6f82b89e` `8e55ebdc` `969e2ac1` `6faddab4`
  `67f5b9f4` `ca04b109` `3c70c145` `7d7b1bbc` `20f759e2` `0f018e2e`
  `9f731656` `70b4ef1e` `2f393b08` `8ada51ac` `b09ebae8` `d320cc22`
  `d4edde40` `ed488353` `ef427a5e` `ec30f3c0` `c2bac6ab` `3f553ce2`
  `bfb334d8` `9e97be00` `21405d9f` `1fffc827` `249738f4` `50273ca5`
  `9b8ef2e9` `f4011ced` `9e623cc6` `2f9086b0` `dc9d4510` `083c0d33`
  `fb9fc04f` `c3b9adbe` `c65df8ee` `c5ddc597` `58d2d171` `49855297`
  `ba9fc244`. (`8620bb88` also reads every marker segment whole before
  parsing it; the checks are the same.) Also `7fd6c70b`
  (`RawDecodeSession::quantization_tables`, per-component DQT tables on
  the raw-plane output; the fork has no raw-plane output).
- **Features**: frames whose height comes from a DNL marker (`506a2af3`,
  `8f1d3832`; the PDF interpreter writes the image dictionary's height into
  the frame header, and the DNL segment is then read and skipped, see
  "Changes in this fork"), header parsing of lossless and 12-bit frames, which still
  do not decode (`23de4803`, `e668c57a`, `8cbb0712`), YCCK to CMYK output
  (`b39e0123`; the interpreter converts YCCK itself), `into_inner`
  (`cf820760`), SIMD for BGR and BGRA output (`f51cff38`, `ea8efb73`).
- **No effect here**: `2d27aa26`
  (refuses an ICC chunk numbered out of range, which decodes today),
  `43aa7a29` (a segment cut short fails either way; matters to a retry),
  `b36e7eb1` (an overflow check on an offset the fork does not compute;
  the block position is bounds-checked), `e63a8d95` (restructuring),
  `7f54114c`, `b7689b86`, `5ea4f97a`, `bcb3a944`, `44d44e34`, `ca69cf57`
  (tidying, tests), the releases `a0793d5b`, `eff6a857`, `4a9c0c50`,
  `c1c7f497`, and the merges `35667b2f`, `c302881e`.

## Upstream review (7fd6c70b..d8a24082)

The 21 upstream commits to the crate after `7fd6c70b` were read on
2026-12-02.

### Brought over

- **The 4×4 IDCT uses the NEON transform on aarch64** (`4eab3889f`).
  `choose_idct_4x4_func` had only an AVX2 variant, so aarch64 ran the scalar
  `idct4x4`. The full NEON IDCT never writes its input, so a block with only
  its top-left 4×4 filled keeps the 4×4 contract, and it decodes the same
  samples. Tests: `idct::tests::idct_4x4` and the rounding tests, which
  check whatever the dispatcher picks; the arm64 Linux CI leg now runs
  `cargo test -p zune-jpeg --lib`.

- **AC refinement folds all 64 coefficients to test a block for zeros**
  (`d8a240822`, supersedes `36402d3b1`). Inside an end-of-band run the
  test was `&block[1..] != &[0; 63]`, a memcmp call per block; the DC term
  is now zeroed, the 64 coefficients OR-ed together, and the DC restored.
  Over 40 progressive frames of corpus-08, one core, identical output:
  `target-cpu=generic` 9.19 → 8.69 G instructions (−5.5 %), 3.56 → 3.39 G
  cycles (−4.8 %); `target-cpu=native` (Zen 5) 8.26 → 8.12 G
  instructions, cycles unchanged. Upstream's x86 slowdown (16–22 %) was
  the 63-element fold of `36402d3b1`, which is not taken.

- **The colour space is decided as libjpeg-turbo decides it**
  (`405ae0a40`, adapted to this fork's rule). For three components a JFIF
  APP0 segment (with at least the 14 bytes of a JFIF header) makes the
  image YCbCr whatever APP14 says, and a transform other than 0 is YCbCr;
  for four components any transform other than 0 is YCCK. Output changes
  for three layouts: JFIF with APP14 transform 0 (was RGB), four
  components with transform 1 (was CMYK; the renderer now converts them
  as YCCK), and three components with transform 2 (was YCCK, which strict
  mode refused and lenient mode decoded as YCbCr). The YCCK-on-three
  fallback is gone with the last. Tests:
  `app14::jfif_overrides_app14_and_app14_overrides_component_ids` (was
  `app14_overrides_jfif_and_component_id_heuristics`, which expected RGB),
  `app14::unexpected_transform_is_ycbcr_or_ycck` (upstream's).

- **Chroma up-sampling as libjpeg's fancy up-sampling (output changes)**
  (`f53ed46b9`, `b077e9bad`, `a89861edd`). The triangle filters rounded
  every output with a bias of 2 and the 2-D filter rounded its vertical
  pass, and the sample past a component's right and bottom edge was the
  padding the IDCT wrote there. Now, as libjpeg's `h2v1`, `h1v2` and
  `h2v2` fancy up-samplers: horizontal and vertical outputs alternate the
  biases 1 and 2 (`>> 2`), the 2-D filter keeps the vertical sums `3c + n`
  whole and rounds once with 8 and 7 (`>> 4`), and before a row of MCUs is
  up-sampled each H, V or HV component's last visible sample is repeated
  over its padding and its last visible row over the rows below
  (`worker::extend_visible_edges`, called from `post_process`, which all
  three decode paths reach: single-scan interleaved, multi-scan and
  progressive). A component sampled 2:1 horizontally with at most two
  visible samples across is box-duplicated (`SampleRatios::Generic`), as
  libjpeg decides; vertical-only stays filtered. Scalar, AVX2, AVX-512
  (ours), NEON and `portable_simd` change together; the AVX2 casts take
  upstream's `.cast()` form. Upstream's DNL-height branch is not taken
  (the fork keeps the header height), nor its incremental-decoding tests.
  Against `djpeg -dct int` (libjpeg-turbo 2.1.5), the 231 subsampled
  three-component streams among this crate's test images and the images
  of the fixture PDFs (202 at 4:2:0, 15 at 4:2:2, 12 at 4:4:0, two of mixed
  factors; 2.46 G samples) went from 3.12 % of samples differing (6
  streams exact, up to 63 levels) to all exact. `intact_rows` is
  unchanged (rows are counted before up-sampling). Over the 40 baseline
  4:2:0 frames of corpus-07 (223 Mpx), one core: 8.70 → 8.70 G
  instructions, 5.18 → 5.15 G cycles (within noise). corpus-07 rendered at
  150 dpi: all 162 pages change, in 3.3 % of their samples, by at most 3
  levels (96 % of them by 1). Tests: `upsampler::tests::
  libjpeg_fancy_upsampling_rounding`, `partial_mcu_rgb_matches_libjpeg`,
  `libjpeg_fancy_upsampling_dispatch_and_boundaries`,
  `narrow_chroma_policy_uses_visible_width` (upstream's, the last two with
  every path the dispatcher picks), `chroma` (upstream's images
  `fancy_narrow_*`, references from `djpeg`), and `libjpeg_parity`, which
  now requires 4:2:0, 4:2:2 and 4:4:0 frames of 43 × 37 in all ten scan
  layouts, and two of 65 × 65, to match `djpeg -dct int` exactly, with
  and without SIMD.

### Already here, in this fork's own code

- `36402d3b1` (an aarch64-only fold for the same all-zero test):
  superseded by `d8a240822`, above.
- `ab25942cf` (NEON YCbCr conversion as a whole part plus a 16-bit
  fraction): the fork's NEON converter already has that form (the
  accurate integer decode entry, `8385ce39`).
- `3a04529cb` (bounds-checked slice loads in the NEON conversion): the
  fork's loads already take `&[i16; 16]` slices.
- `9fa5ad724` reverts `2d27aa26`, which the fork never took: every ICC
  chunk is kept.

### Left out

- **Reduced-size (scaled IDCT) output**: `2cab1cf77`, `bdbef9073`,
  `4950ae18e`, `8e1139199`, `8ce33f43f`, `1194b07dd`. Built on the
  incremental decoding and raw-plane output left out above, and
  `1194b07dd` needs an unreleased zune-core. Reduced-size decoding is
  this fork's own (see "Changes in this fork"): its 4×4, 2×2 and 1×1
  kernels are written here, from the box-average derivation in
  `src/idct/scaled.rs`, not lifted; the 3/8–7/8 bases are not taken.
- **Strict mode only**: `391427486` (scan layouts outside T.81 B.2.3),
  `7fb841600` (scans out of progression). Lenient decoding, which the
  renderer and the comic reader use, is unchanged by both.
- `6bde18d29` (`core::simd` instead of `std::simd` in the nightly-only
  `portable_simd` up-sampler): the fork builds that file only with `std`.
- `f5896b09f` (`#[inline(always)]` on the scalar colour conversion, for
  aarch64 and wasm32): the scalar path runs on aarch64 only for BGR/BGRA
  output or with NEON off, neither of which the renderer asks for.
- `c5023602a`: upstream CI.

## Upstream review (d8a24082..d07c56c6)

Upstream's 65 commits to the crate from 2026-11-30 to 2026-12-23 (0.5.16 to
0.5.19), each read and compared with this fork.

### Brought over

- **Damaged Huffman-coded sequential scans are decoded as libjpeg does
  (output changes)** (`eb2ffebd`, `ef03a250`, `5430a170`, written for this
  fork's bit reader). In a decode that is not strict: an invalid code drops
  17 bits and is a zero symbol, where it ended the image; blocks without
  data are mid-gray up to the next restart marker, which resumes the image,
  where an interval short of its data ended it; bits left at a restart
  boundary without a restart marker are dropped; a row the decoder fails in
  is gray from that block on, where it kept samples of the row before; the
  lines a vertically sampled frame holds back are drawn when the scan ends
  early; the rows a scan lacks are mid-gray samples, converted like any
  other and with alpha 255, where the output bytes were set to 128 (or, when
  another scan or a marker segment followed, left at 0); and a component no
  scan codes is mid-gray, not 0 (a frame missing its chroma scans was
  green). Only damaged or incomplete streams change; `intact_rows` still
  counts the rows before the first damage. Strict mode refuses a scan that
  stops at a marker too early, also between blocks of a row. Progressive
  and arithmetic-coded scans end at damage as before. Against
  `djpeg -dct int` (libjpeg-turbo 2.1.5), 900 damaged copies of a 200 × 160
  image (five samplings, three restart intervals; bits flipped, bytes
  removed, cut, cut with an EOI, an EOI in the middle): 411 exact before,
  872 after. Most of the other 28 have a damaged, missing or misplaced
  marker, after which this fork does not resynchronise; two decode as
  before, with samples far out of range. Tests:
  `huffman_recovery`, `color_output::
  luma_matches_y_of_ycbcr_for_truncated_vertically_sampled_images`.
- **A component takes its quantization table when its first scan begins
  (output changes)** (`8fa2e50c`). The tables were read once, before the
  first scan, so one redefined or first defined between the scans of a
  sequential frame was ignored or an error. Only frames with a DQT segment
  between scans change. A later scan whose table is missing ends the image
  with the scans before it drawn (an error in strict mode). Tests:
  `quantization_tables`.
- **An ICC profile in 255 chunks is kept** (`bfcea93c`); it was dropped.
  Chunks past 255 are not stored, and extended XMP is kept up to 16 MiB,
  segment records included (`39938c3b`, as constants: the option is in an
  unreleased zune-core). Extended XMP was sorted and checked after every
  marker segment, quadratic in the number of segments; it is assembled once
  its declared size has arrived, with an unstable sort (`d8c74611`). Tests:
  `metadata::an_icc_profile_has_up_to_255_chunks`,
  `metadata::extended_xmp_is_assembled_once_it_is_all_there`.
- **Any APP14 transform value is accepted** (`9c159d77`): above 2 it was an
  error, and is now what `resolve_input_colorspace` makes of a value other
  than 0. Tests: `app14`.
- **Failed allocations are errors** (`c4a3803f`, `83e2a338`) for the two
  buffers sized by the frame as a whole: `decode`'s output and the
  coefficient or sample planes of a multi-scan frame. `vec!` aborted the
  process. No test: a failure cannot be provoked portably.
- Two-component frames with an output that has not two channels are an
  error (`4293797a`); the first gain map segment is kept, not all
  (`1cb58636`); an unsupported SOF marker is reported by its scheme
  (`02151be3`). Tests: `color_output::two_components_need_a_two_channel_output`,
  `metadata::only_the_first_gain_map_segment_is_kept`,
  `metadata::a_lossless_frame_is_an_unsupported_scheme`.

The 78 frames of corpus-07 and corpus-08 (41 sequential, 37 progressive)
decode to identical pixels.

### Already here, in this fork's own code

- `685e1c72`, `2f942ced`, `7d19ad53`, `3e0777d1`, `d4ffeb1c`, `3195f532`
  (recovery of multi-scan sequential frames): the fork ignores a repeated
  scan of a component and bounds the number of scans.
- `a5837ed5`, `487450cb` (one Huffman and one quantization table per slot):
  a segment's table goes straight into its slot here.
- `35cc00bc` (partial output at an unknown marker): the image already ended
  there without an error.
- `71dddc72` (made-up bits at restart boundaries): counted by `fill_bits`.
- `c5cf7a2c` (no end-of-input poll per byte): the fork polls only in
  `refill_tail`.

### Left out

- **Performance, to be measured on their own**: `b7d7638c` (a mask of
  non-zero coefficients for progressive refinement scans), `861b7e54`,
  `e43fb054` (Huffman fast path), `37c771f6`, `ee46b126`, `d6a20172`,
  `7da8d276`, `0556d87a` (AVX2 kernels and their tests), `f48d2f96`,
  `3eeb11e4`, `1ae1d904`, `bf366369`, `f810fe59` (NEON), `140c3ebf`
  (scalar).
- **Fixes to code the fork does not have**: `32c79a1e`, `b5e61cb4`,
  `8a53a761` (the Huffman fast path), `01175563`, `f497155d`, `033173f2`
  (the kernels above), `0619dc08` (resumable decoding), `dbfccfe6` (a
  marker check on every progressive read), `d5f15fdd` (a query for
  callers of the buffered decode), `e12c4539` (other crates' channel mask).
- `8e90e5c5` (8-bit lossless JPEG, SOF3): a feature of its own; such a frame
  is reported as unsupported.
- `6c1911c9`, `e7dc0827` (a frame height given by a DNL segment): the fork
  needs the height in the header, where the renderer writes it.
- `6cce4be9` (DC table selectors above 3): strict mode only.
- `7e72af2e`, `dc6a4928` (smoothing of incomplete progressive frames): the
  fork has no smoothing.
- `5f000811`, `1a8c3fa8` (reduced-size output): as in the review before.
- `da523c07`, `5ad26d09`, `80006b3e`, `8d0dbf29`, `99228f40`, `edc26831`
  (tidying, build and lint changes) and the releases `9ce957ea`,
  `582542ec`, `d07c56c6`.
