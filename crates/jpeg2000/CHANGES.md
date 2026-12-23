# Changes from upstream

This crate is a local fork of `hayro-jpeg2000`, vendored from upstream commit
`79926198e557e06fea8a8edcb0bc577eb0130ec5` (2026-10-23). It is not published
and changes are not sent upstream.

Every change keeps decoded output byte-identical to the vendored baseline
unless the entry says otherwise.

## Vendoring

- `UPSTREAM.toml` records the base (repository, path, commit, date,
  version). `scripts/check_vendored.py`, run weekly by the
  `Vendored upstream` workflow, reports upstream commits to the crate,
  newer crates.io releases and RustSec advisories after that base. Bring
  wanted upstream changes over by hand and update `UPSTREAM.toml`.

- `Cargo.toml`: `rust-version` is upstream's, 1.92, so clippy's MSRV-gated
  lints judge upstream's code by the toolchain it was written for (the
  repository's own crates declare 1.100); the other workspace-inherited
  fields are resolved to values; `publish = false`; the `image` integration
  is no longer a default feature (the test suite enables it with `--features
  image`).

- `LICENSE-APACHE`, `LICENSE-MIT`: upstream's symlinks to its repository
  root replaced by the files themselves.

## HTJ2K (ISO/IEC 15444-15)

Upstream has no HT block decoder.  Decoding of Annex D code-blocks is
unchanged.

- `j2c/ht.rs`, `j2c/ht_tables.rs`: the HT block decoder (cleanup,
  SigProp and MagRef passes, vertically causal contexts), ported from the
  HTJ2K decoder of OpenJPEG; its BSD 2-clause notice heads both files and
  is in `LICENSE-BSD-2-HT`.  The bitstream readers take one byte at a time
  with bounds checks instead of unaligned 32-bit loads past the segment.
  Output is the sign, magnitude and decoded bitplane the Annex D decoder
  produces, so reconstruction, ROI and dequantisation are shared.
- `j2c/segment.rs`: HT codeword segments (B.3 of 15444-15): placeholder
  passes until a cleanup segment carries data, then a cleanup segment and
  a refinement segment per HT set, with their length signalling.
  The reader follows the packet-header parsing of OpenHTJ2K; its BSD
  3-clause notice precedes `read_ht_segments` and is in
  `LICENSE-BSD-3-HT-SEGMENTS`.
- `j2c/decode.rs`: an HT code-block decodes the last HT set whose cleanup
  segment carries data, a later set superseding the earlier ones.
- `j2c/codestream.rs`: the CAP and CPF markers are skipped; code-block
  style bit 6 selects the HT coder.  The mixed mode (bits 6 and 7, HT and
  Annex D code-blocks in one tile-component) fails with
  `MarkerError::UnsupportedMixedHt` when the COD or COC marker is read.
- A malformed HT block decodes as zero unless decoding is strict, as an
  Annex D block does; a block over the size limits, or with more than 30
  bitplanes (`DecodingError::TooManyBitplanes`), is an error.
- Codeword segment lengths wider than 32 bits are refused, in the Annex D
  path as well (`read_segment_length`), and a zero-bitplane count past 255
  saturates instead of wrapping.
- Verified against OpenJPH and OpenHTJ2K on the OpenJPH test codestreams,
  and against the classic originals of the HTJ2K conformance streams of
  ITU-T T.803 | ISO/IEC 15444-4, which decode identically where the
  transcode is lossless.  `tests/ht.rs` covers it.

## HT block decoder speed

Each change keeps decoded output bit-identical (every `f32` sample) on 177
codestreams (the HTJ2K conformance streams and their classic originals, the
OpenJPH test codestreams and the suite's own), each decoded in full, in
strict mode, at half resolution, truncated at five lengths and with twelve
corruptions in each mode.

- `ht.rs`, `decode.rs`: `HtDecodeContext` keeps only the doubled-domain
  samples. `Reconstruction::store_ht` converts each sample to its
  coefficient and decoded bit position (`ht::coefficient`) as it stores it,
  instead of a second pass filling `Coefficient` and `CoefficientState`
  vectors that the reconstruction then read.
- `ht.rs`: the forward (MagSgn, SigProp) and backward (VLC, MagRef) readers
  append four bytes at once, through one bounds-checked slice, when no byte
  among them is unstuffed (forward: none of the first three, nor the byte
  before them, is `0xFF`; backward: none ends in seven ones), and fall back
  to the byte-at-a-time path otherwise. Every read consumes at most the 32
  bits a fetch guarantees, so the bits read are those of the byte-at-a-time
  reader. Test: `ht::tests::readers_match_byte_at_a_time_reading`.
- `ht.rs`: the cleanup pass decodes a quad pair through
  `decode_quad_pair`, which takes the pair's two sample rows as slices once
  and decodes each sample of a quad with any significant sample without
  branching on its significance: an insignificant sample consumes no MagSgn
  bits and stores 0 over the zero the block starts with. Validity (the
  exponent, the 30-bit limit, a sample inside the block) is gathered over
  the pair, and an invalid pair fails the block as the first invalid sample
  did, so the block decodes as zero in both. A quad without a significant
  sample only clears its line-state entry. Branch mispredictions on the
  significance pattern fell by a third on the lossless test image.

## Memory traffic under parallel decoding

Measured on 24 concurrent decodes of a 2 641 × 4 278 RGB 9/7 image (the
layered-scan background typical of scanned books) and of a 2 600 × 4 000 lossy
photo, against OpenJPEG under the same load. Each change keeps output
byte-identical on the benchmark images and passes the full test suite.

- `idwt::filter_vertical`: process the image in strips of 32 columns, copied
  into a contiguous buffer that stays in cache for all lifting steps, instead
  of running each lifting step over the whole image. Columns filter
  independently, so every sample sees the same operations in the same order.
  Scan layer 2.13× → 1.81× OpenJPEG's time. (Superseded by the line-based
  IDWT below, which needs no strips.)
- `mct::apply_inverse`: add the DC level shift of the first three components
  to the inverse-MCT results as they are stored; `apply_sign_shift` then runs
  only on the remaining components. 1.81× → 1.51×.
- `decode_tile`: stop re-zeroing the coefficient buffer before each
  component. Every code block of a decoded sub-band writes all of its
  coefficients and code blocks partition the sub-band, so stale values are
  never read. `TileDecompositions::coefficient_count` lost its only reader and
  is removed. 1.51× → 1.42× (photo 1.50×).
- `decode::store`: when the IDWT output covers exactly the component's whole
  image (one tile, no sub-sampling, no offset), swap it into the channel
  instead of copying it row by row; the IDWT reuses the channel's previous
  allocation. 1.42× → 1.25× (photo 1.27×).
- `Image::decode_u8` (new): the bytes of `decode` + `data_u8`. For three
  8-bit components without alpha, palette, channel definitions or a converted
  colour space, the inverse MCT and DC level shift are computed per 8-sample
  chunk and rounded straight into interleaved RGB, instead of being written
  back to the component buffers and read again. `mct` now has one
  `inverse_chunk` kernel shared by both paths; `j2c::decode` takes
  `defer_mct` and returns the pending transform. A new test checks
  `decode_u8` against `decode` + `data_u8` on every stream in the suite.
  1.25× → 1.08× (photo 1.21×).
- `Image::decode_u8`: the fused path also takes one 8-bit component under
  the same conditions. `j2c::decode` leaves that component's DC level shift
  unapplied and returns it (`Deferred::Shift`, beside `Deferred::Mct`, which
  replaces the returned `Option<PendingMct>`), and `ComponentData::shifted_u8`
  adds it as each sample is rounded to a byte, so the shifted samples are
  never written back. Output is byte-identical (the `decode_u8` equivalence
  test covers the single-component streams of the suite). On a 66-page
  grayscale layered scan (JPX background and foreground, JBIG2 mask), 300
  dpi, 24 threads: 0.70 s → 0.66 s and 0.76 s → 0.74 s in two interleaved
  10-run sets; one thread 3.74 s → 3.61 s. No change at 150 dpi, where the
  images are decoded reduced.
- `mct::into_rgb8_impl` and `ComponentData::shifted_u8` (the fused paths of
  `decode_u8`): round blocks of 16 pixels through upstream's
  `math::round_and_interleave` (scale 1, three-way interleave for RGB, one
  channel for gray) instead of `round_to_u8` per sample; the last
  `pixels % 16` take the scalar rounding as before. `to_u8` clamps to
  [0, 255] (NaN to 0) and truncates, as the saturating cast of `round_to_u8`
  does, and scale 1 leaves every sample unchanged, so the bytes are the
  same. Checked on 246 codestreams extracted from two fixtures and two
  scanned books (FNV-1a hash of each output at full size and at a third of
  each side: identical) and by the `decode_u8` equivalence test. `decode_u8`
  on one core: 48 RGB 9-7 codestreams of a scanned book 2 271 → 2 060 ms
  (reduced: 541 → 475 ms), 63 gray codestreams of a layered scan 232 →
  202 ms (83 → 75 ms), 40 RGB photographs 558 → 528 ms (312 → 305 ms).
  Both stage their two 8-lane vectors per 16-sample block through
  `math::join16`.

## Tier-1 decoder speed

Each change keeps decoded output bit-identical: every `f32` sample of
`decode` and every byte of `decode_u8`, in full, at a third of each side and
in strict mode, on 1 695 codestreams extracted from the four JPX fixtures and
431 PDFs of a scanned-book archive (up to four from each). Timings are
`decode_u8` at full resolution on one core, baseline `-C target-cpu=x86-64`
builds, on the 24 largest of those codestreams (17 MB, where the
bitplane passes are about half the instructions).

- `arithmetic_decoder.rs`: the probability table is padded from the 47
  states of Table C.2 to 128 entries, the range of the context's seven-bit
  index, and `bitplane.rs` holds 32 contexts instead of 19, indexed by the
  label masked to that range, so neither lookup has a bounds check. The
  padding is never reached. 45.38 G → 44.95 G user instructions (−0.9 %),
  60.88 G → 60.35 G cycles (fewest of three runs each).

- `bitplane.rs` (`Coefficient::reconstructed_scaled`), `decode.rs`
  (`Reconstruction::store`, `store_ht`): a code-block without a region of
  interest is reconstructed and dequantised without branches, so the rows
  vectorise. The midpoint offset `2^(p - 1)` is built from its exponent
  bits, the magnitude plus offset is scaled first and the sign applied last,
  and only to a non-zero magnitude; negation commutes with the rounded sum
  and product, so every value is the branching path's in every bit (test:
  `bitplane::tests::scaled_reconstruction_matches_reconstruction`). A
  code-block with a region of interest keeps the branching path. On a
  cross-section of 72 of the codestreams (3 MB): 26.96 G → 22.81 G user
  instructions (−15.4 %), 31.39 G → 27.76 G cycles for three passes,
  2 356 → 2 132 ms; on the 24 largest: 44.95 G → 40.21 G (−10.5 %),
  4 350 → 4 096 ms.

## Vector operations kept inline

- `j2c/mct.rs` (`into_rgb8_impl`), `j2c/mod.rs` (`shifted_u8_impl`): the
  two eight-sample halves of each sixteen-pixel block are built by direct
  calls rather than through `array::map` / `array::from_fn`. Those
  closures run inside `core` functions compiled without the dispatched
  level's target features, so `fearless_simd`'s vector operations were
  emitted out of line, one call per addition or multiply. The operations
  and their order are unchanged, so every byte is the same. On an
  i7-8700K (AVX2), one core, `decode_u8` of 1 152 codestreams:
  1.729 T → 1.645 T user cycles (−4.9 %), 2.579 T → 2.518 T
  instructions (−2.4 %), fewest of three runs; output checksum unchanged.

- `math.rs` (`to_u8`), `j2c/mct.rs` (`into_rgb8_impl`): the closures that
  converted eight samples to bytes and inverted eight samples of each
  component are `#[inline(always)]` functions (`to_u16`, `inverse_half`).
  A closure is compiled without the target features of the function it is
  inlined into, so the vector operations it called stayed out of line; the
  previous entry's direct calls still went through one. Same operations in
  the same order, output unchanged. Same machine and core, `decode_u8` of
  the 1 152 codestreams once: 612.2 G → 489.3 G user cycles (−20.1 %),
  956.9 G → 771.9 G instructions (−19.3 %), fewest of three runs.

## Wavelet buffers sized once

- `j2c/idwt.rs` (`apply`, `filter_2d_inner`): the two buffers the inverse
  wavelet transform alternates between are allocated zeroed at their
  largest decomposition's size (`vec![0.0; n]`, pages the allocator hands
  out already zero) when they are too small, instead of reserved and then
  grown level by level with `Vec::resize`, which wrote every new sample
  with zero first. Each level works on a slice of its own size; the output
  is truncated to the last level's size. Every sample a level reads is one
  it wrote, so the output is unchanged. Same machine and core, `decode_u8`
  of the 1 152 codestreams once: 489.2 G → 444.3 G user cycles (−9.2 %),
  mean of three alternating runs; checksum unchanged.

## Line-based IDWT

- `j2c/idwt.rs` (`filter_2d_inner`, `VerticalFilter`): each level's rows are
  interleaved and filtered horizontally from top to bottom, and the vertical
  lifting steps run behind them as a pipeline: step `s` lifts row `r` once
  step `s - 1` has finished the rows up to `r + 1`, so every step trails the
  previous one by at most a row and works on rows still in cache. The level
  was written whole by the horizontal pass, then read back and rewritten in
  strips of 32 columns copied through a separate buffer; both the second
  pass over memory and the strip copies (13 % of the decode's cycles) are
  gone. Each sample sees the same operations in the same order, and the SIMD
  and scalar columns are the same, so the output is unchanged. The 5-3R and
  9-7I step formulas are shared by the horizontal and vertical filters
  (`lift_53_low`, `lift_53_high`, `lift_97`). Same machine and core,
  `decode_u8` of the 1 152 codestreams once: 444.0 G → 314.0 G user cycles
  (−29.3 %), 770 G → 567 G instructions; checksum unchanged.

## 9-7 scaling fused into the row copy

- `j2c/idwt.rs` (`HorizontalFilter::filter_row`): the 9-7I filter's steps 1
  and 2 (scaling by K and 1/K) are applied as each band row is copied into
  the filter's padded buffers, instead of copying it and then scaling it in
  place. The multiplications are the same, so the output is unchanged. With
  the vertical filter now its own pipeline, the horizontal filter was the
  `Lifting` trait's only implementation; the trait and `filter_1d` are folded
  into `filter_row`. Same bench: 313.8 G → 304.4 G user cycles (−3.0 %),
  checksum unchanged.

## Dequantization at the CPU's SIMD width

- `j2c/decode.rs` (`Reconstruction::store`, `store_ht`): the loop that
  dequantizes a code block's coefficients into its sub-band (without a
  region of interest) runs inside the SIMD level dispatch, so it is compiled
  for the CPU's level and vectorizes 8 or 16 lanes wide instead of the
  baseline's 4. The arithmetic is unchanged, so the output is too. Same
  bench: 304.5 G → 281.9 G user cycles (−7.4 %), 561 G → 475 G
  instructions; checksum unchanged.

## Sixteen-lane lifting at the AVX-512 level

- `math.rs` (`Lanes`, `f32x16`, `f32_lanes`), `j2c/idwt.rs` (`Lift`,
  `lift_samples`): the wavelet lifting steps are written once over a `Lanes`
  trait that `f32x8` and a new `f32x16` implement (the scalar fallback has
  its own `f32x16`). Where sixteen `f32` lanes fill one register (the
  AVX-512 level), each row is lifted sixteen samples at a time, then eight,
  then one by one; elsewhere eight, then one. The columns that take the
  scalar formula are those an eight-lane loop leaves, and the products are
  rounded before the sum at every width, so the output is unchanged. Split
  over two AVX2 registers, sixteen lanes were 1.1 % slower, hence the gate.
  Same bench, Ryzen 9 9900X3D, one core: 180.9 G → 177.1 G user cycles
  (−2.1 %); i7-8700K (AVX2) unchanged; checksum unchanged.

## Truncation report

- `j2c/tile.rs`, `j2c/decode.rs`: `DecoderContext::completeness` reports,
  for the last decode, how many tiles the codestream holds no data for
  (no packet header or data bytes in any tile-part) and how many lost data
  to its end (a tile-part whose header or data ends before its declared
  length, or fewer tile-parts than a `TNsot` declares), as `Completeness`.
  Outside strict mode such a codestream still decodes from the data
  present, the tiles without data at the zero-coefficient level; the
  caller decides whether to draw it. Decoded output is unchanged.
  `TNsot`, read and ignored before, is kept for the count.

## Header survey

- `lib.rs`: `Image::survey` parses the tile-part headers as a decode
  does, reading no packet, and returns a `Survey`: the `Completeness` the
  decode would report and the union of the code-block style bytes in
  force for every component of every tile (main-header and tile-part COD
  and COC markers).  `Image::plain_u8` reports, as a `NotPlain`, the
  first property that keeps the samples of `decode_u8` from being the
  components as reconstructed: a colour conversion, an alpha channel, a
  palette, a channel definition, a component count other than one or
  three, a precision other than 8 bits, a signed or a sub-sampled
  component.  The private `fused_u8_path` shares its box checks.
  `Image::plain_wide` is the same test for components of 9 to 16 bits,
  the samples `decode` returns; the two share a private `plain`, and
  `NotPlain::Precision` names a precision outside the range asked for.
  `Survey::irreversible` reports whether the 9-7 wavelet is in force for
  some component of some tile.
- `Survey` also reports, from the main header and the tile-part headers:
  SOP markers allowed (`Scod` bit 1), PPM or PPT markers, RGN, CRG and
  reserved (0xFF30–0xFF3F) markers, components of one tile with differing
  decomposition levels, the component transformation selected on fewer
  than three components, a COD/COC/QCD/QCC marker in a tile-part other
  than the first of its tile, a tile-part whose length ends before its SOD
  marker, no EOC marker after a last tile-part of declared length, and an
  image area offset from the grid origin.  `j2c/codestream.rs` and
  `j2c/tile.rs` record the markers in a `HeaderMarkers` of the main header
  and of each tile; parsing and decoding are unchanged.
  `Image::codestream` returns the codestream from its SOC marker (the
  contiguous codestream box of a JP2 file), kept in a new field `stream`;
  the field holding the codestream after its main header is renamed
  `tile_data`.
- `j2c/codestream.rs`: the signedness bit of `Ssiz`, read and dropped
  before, and the raw code-block style byte are kept.  The decoder still
  reconstructs signed components as unsigned.  Decoded output is
  unchanged.

## Samples independent of the CPU and the build

- `math.rs`: `mul_add`, of the vector type and of the scalar remainder, is
  a product rounded to `f32` followed by a sum. Upstream fuses it where the
  instruction exists: in the vector kernels at the run-time SIMD level
  (AVX2 and up, NEON), in the scalar remainder when the build has FMA. The
  9-7 wavelet, the irreversible component transform and the sYCC and
  CIELAB conversions go through it, so a lossy image decoded to samples
  that depended on the CPU and on the build's target features, by one
  level in a few samples. **Changes output** on hosts and builds that
  fused: by one level, in lossy images only; a build without FMA on a CPU
  without AVX2 is unchanged. `math::level()` is the level every kernel
  dispatches on. Tests (`src/simd_level_tests.rs`):
  `mul_add_rounds_its_product_at_every_simd_level`,
  `samples_are_the_same_at_every_simd_level`.

## Release tooling

- `Cargo.toml`: `[package.metadata.release] release = false`, so
  `cargo release` leaves this crate's version (the upstream base's) alone and
  creates no tag for it.

## Lints

- `Cargo.toml` allows `clippy::too_many_arguments` for upstream code we have
  not changed (`bitplane.rs`).
- Without the default features (`std`, `simd`) the crate and its tests
  build and lint clean: the scalar `f32x8` scales its lanes by iterator
  (`needless_range_loop`), and the test modules of `j2c/ht.rs` and
  `j2c/decode.rs` import `vec!` and `Vec` from `alloc`.

## Upstream changes brought over

Upstream commits to `hayro-jpeg2000/` after the base, applied as upstream
wrote them. The base in `UPSTREAM.toml` is unchanged; `reviewed` records
how far upstream history was examined.

- `cabf8edf4` (#1618), `c5956d7f1` (#1624), `7acf4212e` (#1627),
  `955629bb2` (#1628): `interleave_and_convert`, the conversion behind
  `DecodedImage::data_u8` (and `decode_u8` outside its fused path), rounds
  and interleaves 16 samples at a time with explicit SIMD for one to four
  components of one bit depth, scaling by `255 / (2^depth - 1)`. Output
  is byte-identical on every stream of the test suite; `data_u8` over the
  suite went from 387 ms to 117 ms for 1 GB of output.
- `a553afcb4` (#1648): the `logging` feature, its optional `log`
  dependency and the warnings behind it are removed. The fork never
  enabled the feature, so no build changes behaviour.
- `8a6dbf19b` (#1821), adapted: `Image::from_codestream` opens a raw
  codestream with a colour channel count known from outside it (a PDF
  image dictionary's colour space): gray, RGB or CMYK for one, three or
  four channels, an unknown space otherwise, alpha for one more
  component, and no colour transform inferred from the components (the
  YCbCr reading of subsampled chroma). Unlike upstream, a codestream
  whose component count is neither the channel count nor one more, or a
  count of zero, is refused with `ValidationError::InvalidComponentMetadata`
  instead of describing samples the decode does not produce. Test:
  `codestream::from_codestream_takes_the_given_channels`.
- `113b8f105` (#1894): `integration::register_decoding_hook` registers once
  under a `std::sync::Once` and reports `false` when `image` already holds
  a `jp2` hook.
- `54590bc` (#1973): `BitPlaneDecodeContext::reset` keeps the strict flag
  it is given. It was dropped, so strict mode never refused a wrong
  segmentation symbol or bypass data that ran out. Test:
  `code_blocks::bypass_data_exhausted_strict`.
- `56c88f5` (#1903): the packet iterators count components in `u16`. A
  codestream of 256 components had no packets at all, and one of more, or a
  progression order change starting past component 255, read them for the
  wrong components. **Changes output** of codestreams of 256 components or
  more. The tests reach them through a JP2 component mapping box, because
  `Image::new` refuses a raw codestream of more than 255 colour channels.
  Tests: `packets::components_256`, `packets::poc_start_256`.
- `6570c3c` (#1978), adapted: precinct positions and code-block ranges are
  computed directly instead of stepped, in 64 bits, so precincts wider than
  the reference grid (precinct exponent plus decomposition level of 32 or
  more) no longer fail the tile, and positions near the end of the grid do not
  overflow. The capacity checks of `build.rs` stay. `IntRect::from_xywh`
  saturates (ours). Tests: `tile::tests::precincts_wider_than_the_grid`,
  `tile::tests::precincts_at_the_end_of_the_grid`.
- `8057cff` (#1969), in part: the indices of a signed palette component are
  its values without the DC level shift, which used to offset each by half
  the range. **Changes output** of palette images with a signed index
  component. Not brought over: returning the samples of signed components
  signed, with `ComponentData::is_signed`; this fork's callers read every
  component as unsigned, and the 8-bit output is the same either way. Tests:
  `palette::signed_indices`, `jp2::colr_sycc_signed_chroma`,
  `jp2::colr_ycck_signed_chroma`, `integration::colr_cielab_signed`.
- `cfa260e` (#2000): the sYCC and YCCK conversions centre and scale each
  chroma component by its own precision. **Changes output** of such images
  whose chroma precision differs from the luma's. Test:
  `jp2::colr_sycc_mixed_precision`.
- `6010815` (#1992): the CIELab conversion computes `2^31 - 1` unsigned; the
  signed shift overflowed (a panic with overflow checks). Test:
  `integration::colr_cielab_31bit`.
- `9e1b1ec` (#2144), adapted: the inverse component transform follows each
  tile's own coding style, as do the tile's wavelet and its SOP and EPH
  flags; the first tile's transform, the main header's wavelet and the
  main header's flags beside the tile's were used before. When every tile has
  the same transform, it is still applied to the whole image at once with the
  DC level shift fused in. `store` writes sub-sampled components row by row
  over the area `output_rect` computes. **Changes output** of codestreams
  whose tile-part COD markers differ from the main header in one of these.
  Tests: `mct::tile_cod_on`, `mct::tile_cod_subsampled`,
  `mct::tile_cod_wavelet`, `packets::tile_cod_without_eph`.
- `6fb3498` (#1976), adapted: `decode` clamps samples to the range of their
  precision (T.800 G.1.2), in the pass that adds the DC level shift.
  **Changes output**: samples of lossy images that overshoot, in `decode`,
  and through it the colours of overshooting pixels converted from sYCC, YCCK
  or CIELab. 8-bit output without such a conversion was clamped already.
  Tests: `codestream::out_of_range`, `codestream::out_of_range_signed`.
- `715b154` (#2188): tests only, `malformed` and two in `integration`.

## Upstream review (2026-10-30)

Upstream history through `a543cdba5` (2026-10-29, crates.io 0.4.1) was
reviewed by commit; the five commits above are every change to
`hayro-jpeg2000/` after the base, and all are brought over (outside
the crate, #1618 and #1648 also touch upstream crates this fork does not
carry).

On 2026-11-03 it was reviewed through `3f3825c3e` (2026-11-02, crates.io
0.5.0). Nothing is brought over: #1732 is a version bump and a changelog
of changes already reviewed above.

On 2026-11-14 it was reviewed through `3449e54b9` (2026-11-14, crates.io
0.5.0). Brought over: #1821, above. Not applicable: #1762 and #1800
(cancellation; no caller decodes under a cancellation signal) and #1851
(comments and docs trimmed).

On 2026-12-23 it was reviewed through `b2a41ae0e` (2026-12-23, crates.io
0.6.0; the last commit to the crate is `715b154b4`). Brought over: the nine
commits from #1973 to #2188 above, and from #2042 the order of the sub-bands
in a comment. The rest:

- Already here: #1894 (synchronised `image` hook registration), #1679 (empty
  component mapping and palette columns deeper than 31 bits; ours fails an
  empty mapping when decoding, not when parsing), #2143 (the IDWT output
  moved into the component buffer).
- Not brought over, the wavelet and dequantisation code here being this
  fork's own: #1959
  (one row buffer for the horizontal wavelet filter), #2041 (closures
  inlined), #2141 (vectorised coefficient reconstruction; its skip of empty
  code-blocks relies on a zeroed coefficient buffer, which this fork does not
  have).
- Not applicable: #1951 (version bump), #1995 (a second SIMD backend, off by
  default), #2010 and #2167 (test references and tolerances for moxcms 0.9,
  which go with that dependency's update).
- Rejected: #2020 (items reordered), #2023, #2049 and #2050 (unused items
  removed), #2030 (`store_u8_into` asserts the buffer size; every caller
  passes the exact size).

On 2026-12-02 it was reviewed through `113b8f105` (2026-11-27, crates.io
0.5.0). Brought over: #1894, above.

## Colour-management dependency (2026-12-23)

`moxcms` 0.8.1 → 0.9.3 (the `image` feature's ICC and CIELab conversions).
The six colour-managed references are upstream's own, regenerated for
moxcms 0.9 in `257b49a31` (#2167); against the previous ones they move by at
most 3 levels.  Every colour-managed test passes on them at its existing
tolerance.  The renderer builds the crate without `image`, so its output is
unaffected.

## Hardening

Limits and checks against codestreams whose header fields make the decoder
abort the process (by an allocation failure or a panic) instead of
returning an error. Found by fuzzing `Image::new` with `decode` and
`decode_u8`, seeded with the test-suite streams. Decoded output of every
image within the limits is unchanged.

- `j2c/codestream.rs`: an image is refused with `ImageTooLarge` when it
  has more than 65 535 tiles (tile indices, `Isot`, range over 0..=65534),
  more than 2^18 (tile, component) pairs (each tile copies the coding
  parameters of every component), or more than 2^30 decoded samples summed
  over its components at the decoded resolution (each is held as an
  `f32`). A few header bytes could otherwise size the tile list or the
  component buffers at hundreds of gigabytes. The limits are documented on
  `Image::new`. Tests:
  `limits::more_tiles_than_tile_indices`, `limits::more_samples_than_limit`.
- `j2c/build.rs`: one tile holds at most 2^22 precincts, 2^22 code-blocks
  and 2^25 (code-block, layer) entries over all its components and
  resolutions; a tile beyond them fails with `ImageTooLarge`, having used
  under 1 GB. These structures are built for every resolution, skipped
  ones included, so small code-blocks or precincts could ask for billions
  of entries within the sample limit. 64 × 64 code-blocks reach the
  code-block limit only past 2^30 samples, 16 × 16 ones past about 800
  million.
  Tests: `limits::more_code_blocks_than_limit`,
  `limits::more_code_block_layers_than_limit`,
  `limits::more_precincts_than_limit`.
- `j2c/decode.rs`: the packet order of a tile is computed after `build`
  instead of before it. A position-first progression lists and sorts every
  precinct of the tile, so it was unbounded where `build` is not (3 GB
  before the precinct limit failed the tile in
  `limits::more_precincts_than_limit`, and four times that on an image
  twice as wide and tall); it now covers only precincts `build` admitted.
- `lib.rs` (`resolve_palette_indices`): a component mapping box without
  entries, beside a palette, fails with `PaletteResolutionFailed`. The
  palette mapped no component, and `decode` then indexed the first
  component of an empty list (a panic). Test: `palette::empty_cmap`.
- `jp2/pclr.rs`: a palette column deeper than 31 bits makes the palette
  box unreadable (in non-strict mode it is ignored, and the indices decode
  as grayscale). The 8-bit conversion computed `1 << depth` in `u32`,
  which overflows from 32 bits on (a panic with overflow checks, an
  infinite scale and saturated samples without). The codestream's own components are limited
  to 31 bits in the same way. Test: `palette::palette_deeper_than_supported`.
