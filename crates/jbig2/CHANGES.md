# Changes from upstream

This crate is a local fork of `hayro-jbig2`, vendored from upstream commit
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
  fields are resolved to values; `publish = false`; `hayro-ccitt` resolved
  to the local fork in `crates/ccitt`; upstream's workspace lint set is not
  inherited, so the crate is linted with clippy's defaults plus upstream's
  `too_many_arguments` allowance. The pattern-shift table in
  `decode/pattern.rs` iterates a pattern's rows by slice rather than by
  index (clippy's `needless_range_loop` from Rust 1.100); behaviour is
  unchanged.

- `examples/` dropped; `LICENSE-APACHE`, `LICENSE-MIT`: upstream's
  symlinks to its repository root replaced by the files themselves.

The base is ahead of the 0.3.1 release on crates.io by its later fixes
(among them a panic on a symbol dictionary that reuses the contexts of one
with another template, integer overflows on extreme values, and recovery
of the regions before a truncated or failing segment), a byte-at-a-time
fast path for uniform runs in generic regions, a strict mode, and a changed
API: embedded global segments are parsed once into `Globals` and an image
is opened with `Page::new_embedded`.

## Changes in this fork

- An MMR-coded generic region whose decoder fails to allocate memory
  (`hayro_ccitt::DecodeError::OutOfMemory`) fails with the new
  `DecodeError::OutOfMemory` in strict and lenient mode alike, and the
  page loop does not recover an immediate region that failed this way;
  the error reaches `Page::decode`'s caller. Other MMR failures keep
  upstream's behaviour: an error in strict mode, the rows decoded so far
  in lenient mode. Output changes only when an allocation fails. Tests:
  `decode::generic::tests`.
- Decode budget (`src/budget.rs`). Every bitmap, symbol copy, pattern
  list, halftone gray-scale image and skip mask is charged, before it
  is allocated, to a cumulative memory budget, and the allocation itself
  is fallible (`DecodeError::OutOfMemory`). A page may allocate 16 times
  its area plus 2^26 bits besides the page bitmap, at most 2^33 bits (1
  GiB); the global segments of a file or a `JBIG2Globals` stream may
  allocate 2^31 bits. Decoding a symbol instance of a text region or of
  a refinement/aggregate symbol charges 64 pixels, whether or not it
  writes any, plus the pixels it writes; a halftone region charges grid
  cells × pattern area; all to a compositing budget of 64 page areas
  plus 2^28 pixels, at most 2^36 (2^32 for the globals). An exhausted
  budget fails the segment with `OverflowError::MemoryBudget` or
  `OverflowError::WorkBudget`, and like `DecodeError::OutOfMemory` the
  error fails `Page::decode` in lenient mode too, where other errors of
  an immediate region drop the region and keep the page: once spent, a
  budget would fail every later region of the page as well. Over the 579
  JBIG2 documents of the archive corpus (first 40 pages each, 21 275
  images) the largest page used 21 % of its memory budget and 1.6 % of
  its compositing budget, and the largest globals 2 % of theirs; no
  output changes. Tests: `tests/budget.rs`, `budget::tests`,
  `bitmap::tests`, `decode::text::tests` (instance and pixel work),
  `decode::symbol::tests` (every allocation of a dictionary, including
  its collective bitmap and exported copies); the exhausted-decoder test
  of `tests/malformed.rs` declares a region that the budget admits. The
  budget's counters are `Cell`s, which leaves the auto traits of the
  public types as upstream has them with the `std` feature:
  `DecoderContext` is `Send` but not `Sync` (its lazily built standard
  Huffman tables already were not), and `Globals` is `Send + Sync`. A
  compile-time assertion in `lib.rs` pins both. Every fallible
  reservation, of a charged vector or of the reused page bitmap, goes
  through `budget::try_reserve`. Every budget is constructed explicitly:
  `Globals` decode under the globals budget, and a `DecoderContext`
  starts with an empty budget that each page replaces with its own, so a
  decode path that skipped that step would fail with a budget error
  rather than run under the globals limits.
- `Bitmap::combine` iterates only the source rows that fall inside the
  destination (`Bitmap::clipped_span`, which also clips the columns
  counted by `Bitmap::clipped_area`), so a symbol placed far outside its
  region costs nothing per row. A refinement/aggregate symbol (6.5.8.2)
  looks its referenced symbols up in the input and new symbol lists
  (`SymbolSet`) instead of copying both into a new list per symbol,
  which was quadratic in the dictionary size. `Bitmap` is no longer
  `Clone`; symbols are shared, not copied (#1781 below). Output is
  unchanged. Upstream later made both changes as #1775 and #1777, which
  this covers.
- The first adaptive template pixel of a pattern dictionary's collective
  bitmap is placed at x = -HDPW (6.7.5) for every pattern width: the AT
  pixel x offset is an `i16`. Upstream negated `HDPW as i8`, which
  overflowed at HDPW = 128 (a panic with overflow checks) and put the
  pixel at 256 - HDPW for HDPW > 128, decoding those dictionaries with the
  wrong context. Output changes only for patterns 128 or more pixels
  wide. Tests: `decode::pattern::tests`,
  `halftone::patterns_at_least_128_pixels_wide`.
- `Globals::heap_bytes` (new public method) reports the bytes the decoded
  global segments hold in their symbol and pattern bitmaps, so a caller
  keeping decoded globals can hold them under a byte budget. Decoding is
  unchanged.

## Upstream fixes brought over

Upstream commits to `hayro-jbig2/` after the base, applied as upstream
wrote them with their tests. The base in `UPSTREAM.toml` is unchanged;
`reviewed` records how far upstream history was examined.

- `96789708f` (#1629) A symbol dictionary may define and export up to
  2^20 symbols each (was 65 535 in total). Streams with more symbols,
  which used to fail, now decode; the `many_symbols` tests of
  `tests/symbol.rs` and `tests/huffman.rs` are no longer ignored.
- `86c0da15f` (#1630) A text region or symbol dictionary refers to at most
  2^20 symbols across the dictionaries it names.
- `44d78c7ec` (#1631) A height-class collective bitmap is bounded by area
  (65 535² pixels) rather than by its width, which legitimately exceeds
  65 535 when many symbols share one height class.
- `49fd125c0` (#1640) The uniform-byte fast path of generic regions is
  restated (`skip_mps` renamed `decode_mps_run`); decoding is unchanged.
- `5a4ddbb86` (#1671) A page wider or taller than 65 535 pixels is
  rejected when its page information segment is parsed, before any
  region is decoded. Test (this fork):
  `page::page_larger_than_bitmap_limit_is_rejected`.
- `90e1a3a96` (#1773) A symbol dictionary's export table has at most
  2 × symbols + 2 runs, and `ec28315a6` (#1774) at most as many empty
  height classes as new symbols; a stream of zero-length runs or of
  empty height classes, which looped without end, fails with
  `SymbolError::Invalid`. Tests: the two `symbol_dictionary_empty_*`
  streams of `tests/malformed.rs`.
- `9214724ae` (#1776) An uncompressed height-class collective bitmap is
  read from the segment before it is allocated.
- `14fe0d9c6` (#1778), adapted: the exported-symbol list reserves (and
  charges to the budget) no more than the dictionary's symbol count, and
  an export table that exports more symbols than declared fails at the
  run that overshoots instead of after the copies, so the charged
  reservation is never outgrown. The new-symbol lists keep their
  reservation by the declared count, charged to the budget, which
  bounds it; reserving less would let them grow uncharged.
- `c04e1e46b` (#1797), adapted: a height-class collective bitmap, the
  one bitmap bounded by area rather than by its sides, is also at most
  2^22 pixels wide (and 65 535 high), which keeps its coordinates plus
  offsets within `i32`. Every other bitmap keeps the 65 535-pixel side
  limit, tighter than upstream's 2^22. Test: `bitmap::tests`.
- `eff76aacb` (#1780) A pattern at most one word wide is shifted into
  place while it is drawn, instead of from a table of its 32 shifted
  copies built with the dictionary; patterns taller than 32 rows take the
  same row blit. The dictionary's memory drops by the table, 64 words
  per pattern row. Output is unchanged. The globals test of
  `tests/budget.rs`, which the table alone used to exhaust, now spends
  the budget over four dictionaries.
- `a6197dbd5` (#1785) A halftone region's gray-scale image is kept as
  its HBPP bit planes and read one grid row at a time, instead of as a
  32-bit value per grid cell: HBPP bits per cell instead of 32 plus two
  planes. Output is unchanged. The halftone-grid test of
  `tests/budget.rs` uses a 16 384² grid, whose single plane still exceeds
  the budget of a 1 × 1 page.
- `1cbf1aeef` (#1781) A decoded symbol is held behind a shared pointer
  (`Budget::shared`, which charges the allocation), and a dictionary
  exports its symbols, new or inherited, by sharing them instead of
  copying each bitmap; `Bitmap::try_clone` is gone. Output is unchanged.
  Test: `decode::symbol::tests::dictionary_charges_every_allocation`.
- `343e72083` (#1372), adapted: the limit of 32 symbol instances per byte
  of segment data is gone, from text regions and from the aggregate
  symbols of a symbol dictionary (where this fork had applied it to the
  dictionary as a whole); it refused valid streams, such as upstream's
  `text_many_instances`. Instead a text region, or an aggregate, stops
  decoding instances once its arithmetic decoder is exhausted, keeping
  the instances placed so far, as generic and refinement regions already
  stop decoding rows; upstream fails the region with an error there.
  Every instance stays charged to the compositing budget. Upstream's
  exhaustion rule (65 536 end markers) is not taken: this fork's decoder
  counts as exhausted after 64 bytes past its data. Tests:
  `text::many_instances`, `malformed::symbol_dictionary_garbage_data`,
  `decode::text::tests::exhausted_data_ends_the_region`.
- `fdbe2a38c` (#1783) `Page::decode` decodes into the page bitmap of a
  `DecoderContext` and returns it as a `PageBitmap` (rows of `u32` words,
  first pixel in the most significant bit, 1 = black), with `data_u8` and
  `store_u8_into` for 8-bit samples; the `Decoder` trait, which received
  the page pixel by pixel and in 8-pixel chunks, and `Page::decode_with`
  are gone. Decoding is unchanged. The renderer consumes
  `PageBitmap::rows` directly, packing each row's words into its own
  one-bit-per-sample image without expanding them to bytes. When the
  renderer first took the rows (expanding them to bytes by table, since
  replaced): on the 224 JBIG2 pages of a 200 dpi book, single-threaded,
  7.6 → 7.1 G user cycles (−7 %), with identical page hashes. The tests
  decode through `PageBitmap::rows`.
- `ffe54d842` (#1859) A halftone region whose pattern dictionary holds one
  pattern decodes no gray-scale bitplanes (HBPP = ⌈log₂ 1⌉ = 0, 6.6.5);
  every grid cell takes pattern 0. It decoded one, reading a plane the
  data does not hold. Tests: `halftone::single_pattern`,
  `halftone::single_pattern_mmr`.
- `113b8f105` (#1894) `integration::register_decoding_hook` registers once
  under a `std::sync::Once` and reports `false` when `image` already holds
  a `jbig2` hook.
- `a49faaed4` (#2037) The symbol IDs of an aggregate in a Huffman-coded
  symbol dictionary (6.5.8.2.3) are read as fixed-length bit strings. They
  were decoded with a Huffman table over every input and declared new
  symbol, a tree of up to 2^22 nodes that a few header bytes could request
  outside the memory budget. Valid streams decode the same. An ID beyond the
  declared symbols, which failed the dictionary, is now treated as any other
  undefined symbol: skipped in lenient mode, `SymbolError::OutOfRange` in
  strict mode. Test:
  `decode::symbol::tests::aggregate_symbol_ids_are_fixed_length_codes`.
- `6e41e23ca` (#2153), the part this fork lacked: a region location is
  saturated to `i32::MAX`, outside every page, when it is parsed. This fork
  already kept a region beyond `i32::MAX` off the page, but a refinement
  region there failed with `OverflowError::ReferenceOffset`: an
  intermediate one failed the page, an immediate one was dropped or, in
  strict mode, failed the page. Tests: `composite::regions_outside_page`,
  `composite::refinement_region_outside_page`.
- `b74fa666f` (#2146) with `7d5a38f2f` (#2152), adapted: a context holds
  its Qe and both next states in one `u32`, the C register reads up to 32
  bits ahead, and A is kept as its distance to the next renormalization,
  so a more probable symbol costs one subtraction and one comparison.
  Decoding is unchanged, for damaged data too: a stuffed byte that borrows
  from Chigh is read only when a shift needs it (#2152), and
  `is_exhausted` leaves out the bytes still in the lookahead, so rows stop
  at the same place as before. Upstream's exhaustion rule (65 536 markers)
  is not taken. The contexts a symbol dictionary retains, now 288 KiB with
  template 0, are charged to the memory budget; they were not. The decoder
  is no longer the same as that of the JPEG 2000 fork. Tests:
  `arithmetic_decoder::tests::decisions_match_the_flow_charts` (against
  the flow charts of Annex G on noise full of markers and stuffed bytes),
  `decode::symbol::tests::retained_contexts_are_charged`. User cycles of
  the decoder over 2 339 images from 238 PDFs, one thread, Ryzen 9
  9900X3D: about −12 %.
- `097ef0e7a` (#2147), adapted: generic regions with the default AT
  pixels take their contexts from 64-bit windows over the rows above, and
  skip runs of 32 or 8 uniform pixels at once. Gray-scale images without a
  skip mask take the same path. This covers `9576a7b6f` (#1921), which
  added the 32-pixel runs to the loop it replaces. Upstream decodes two
  pixels per step (`read_bit_pair`); here each is decoded by itself, which
  took about 2 % fewer cycles on the images above. Output is unchanged.
- `f2c87d86a` (#2148), adapted as #2147: refinement regions with the
  default AT pixels, and those of refined symbols, use the same kind of
  windows over four rows, skip blank words, and copy words whose pixels
  are all typical. Template 0 with other AT pixels keeps the
  pixel-by-pixel loop. Output is unchanged.
- `57d9bf467` (#2149) `Bitmap::combine` masks only the first and last
  word of a row and runs one loop per operator over the words between.
  Output is unchanged. Test:
  `bitmap::tests::combine_matches_a_pixel_loop`. #2146 to #2149 together:
  78.0 → 57.0 G user cycles (−27 %) on the images above, with identical
  page hashes, also with the same images truncated and corrupted.

## Upstream review (2026-10-30)

Upstream history through `a543cdba5` (2026-10-29, crates.io 0.3.1) was
reviewed by commit; the five commits above are every change to
`hayro-jbig2/` after the base, and all are brought over.

On 2026-11-03 it was reviewed through `3f3825c3e` (2026-11-02, crates.io
0.4.0). Nothing is brought over: #1731 adapts the MMR region decoder to
an upstream `hayro-ccitt` API change that the ccitt fork leaves out, and
#1732 is a version bump and changelog.

On 2026-11-14 it was reviewed through `064a610b9` (2026-11-14, crates.io
0.4.0). Brought over: #1773, #1774, #1776, #1778, #1780, #1781, #1785,
#1797 and #1372, as listed above. Covered by this fork: #1775 and #1777
(the clipped combine and the shared symbol lookup of "Changes in this
fork"), #1789 and #1825 (upstream's memory limit on what a page and the
globals may hold; this fork's decode budget bounds every allocation of
a page and of the globals, cumulatively, and the work besides). Upstream's
relaxed side limit of #1789 (sides up to 2^22 for every bitmap, bounded
by area) is left out: sides above 65 535 stay refused. Not applicable:
#1761 and #1798 (cancellation; no caller decodes under a cancellation
signal), #1786 and #1787 (the public decoder contexts made
private: API changes with no decoding change), #1850 (comments and docs
trimmed). #1783, first left out as an API change, was brought over on
2026-11-18 (above): the pixel-by-pixel hand-over it removes cost as much
as the generic-region decode on the renderer's JBIG2 pages.

On 2026-12-02 it was reviewed through `113b8f105` (2026-11-27, crates.io
0.4.0). Brought over: #1859 and #1894, above. Covered by this fork: #1858
(the adaptive-template x offset of a pattern dictionary held in `i16`, for
patterns wider than 128 pixels; test
`halftone::patterns_at_least_128_pixels_wide`).

On 2026-12-23 it was reviewed through `715b154b4` (2026-12-23, crates.io
0.5.0). Brought over: #2037, #2146, #2147, #2148, #2149, #2152 and #2153, as
listed above; from #1858 its three streams of wide patterns, and from #2188
the Huffman tables with too many or very long codes
(`huffman_table::tests`), all of which this fork already handled. Covered:
#1921 (by #2147). Left out:

- #1944 (reserved flag bits rejected in strict mode): the renderer decodes
  in lenient mode, where nothing changes.
- #2150 (faster 8-bit and packed output of `PageBitmap`): the renderer
  reads `PageBitmap::rows`.
- #1830 (`Page::decode_with`, a page size given by the caller), #2005
  (`PageBitmap::store_packed_into`) and #2006 (`DecodeSettings` builder):
  API additions without a caller.
- #2066 (standard Huffman tables as statics), #2067, #2068, #2069 and #2070
  (region segments, refinement parameters, integer decoding and symbol
  placement each stated once), #2007 (borrowed decode state), #2019 (items
  reordered) and #2051 (unused fields removed): refactorings with no
  decoding change.
- #2060 and #2061 (API changes of upstream's `hayro-ccitt` that the ccitt
  fork leaves out) and #1951 (version bump and changelog): not applicable.
