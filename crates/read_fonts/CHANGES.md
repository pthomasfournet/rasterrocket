# Changes from upstream

This crate is a local fork of `read-fonts`, vendored from fontations commit
`1d1672367c7909013b4e366085d68d5ad612ee67` (2026-11-02, after the 0.46.0
release). It is not published and changes are not sent upstream.

## Vendoring

- `UPSTREAM.toml` records the base (repository, path, commit, date,
  version). `scripts/check_vendored.py`, run weekly by the
  `Vendored upstream` workflow, reports upstream commits to the crate,
  newer crates.io releases and RustSec advisories after that base. Bring
  wanted upstream changes over by hand and update `UPSTREAM.toml`.

- `Cargo.toml`: `rust-version` is 1.88: upstream's 1.85, raised by this
  fork's `slice::as_chunks` reads (below), so clippy's MSRV-gated lints
  judge upstream's code by about the toolchain it was written for (the
  repository's own crates declare 1.100); the other workspace-inherited
  fields and dependencies are resolved to values; `publish = false`;
  `font-test-data` is the registry release `=0.10.1` (the test data of the
  upstream base). The benchmarks and their `criterion` / `rand`
  dev-dependencies are removed. `[package.metadata.release] release = false`
  keeps the crate out of `cargo release`, so its version stays that of the
  upstream base. A `[lints.clippy]` table allows `collapsible_match`,
  `derivable_impls` and `while_let_loop`, whose findings are in upstream
  code this fork does not change. A `[lints.cargo]` table allows
  `unused_dependencies` (Cargo 1.100), which flags `once_cell`: the crate
  uses it only without the `std` feature, which every build of the workspace
  enables.

- Fixed-width byte groups are read with `slice::as_chunks` (stable since
  Rust 1.88) instead of `chunks_exact` with a constant size, as clippy
  requires once the minimum toolchain allows it: the checksum in
  `tables.rs`, inline instruction operands, and the `I16` / `I32` delta
  runs in `tables/variations.rs`. The `post` name iterator's checkpoint
  test uses `is_multiple_of`, and `ps::type1::mul_div_wide` divides with
  `checked_div`. `ps::transform`'s matrix-degeneracy test returns its
  comparison directly (clippy's `needless_bool` from Rust 1.100).
  Behaviour is unchanged.

- The licence files replace upstream's symlinks to the repository root.

## Type 1 fonts embedded in PDF

- `ps::type1`: an `/Encoding` value the parser does not recognize (a
  named encoding other than Standard / Expert / ISOLatin1, or a malformed
  array) no longer rejects the whole font; the font loads with no built-in
  encoding. A PDF simple font supplies its own encoding, so the outlines
  are still reachable by glyph name. Test: `unrecognized_encoding_keeps_font`.
- `ps::type1::verify_header`: any `%!` header comment is accepted, not only
  `%!PS-AdobeFont` and `%!FontType` (for example `%!PS-Adobe-3.0
  Resource-Font`, which some producers write into `FontFile` streams). The
  dictionary parse that follows still rejects non-fonts. Test:
  `resource_font_header_accepted`.
- Two parser tests upstream does not have: a procedure whose last token
  ends at the closing brace, as in the `/OtherSubrs` entry `dup 3 {3}
  executeonly put` of TeX-derived fonts
  (`parse_procs_with_tokens_ending_at_the_brace`), and a font of 1 000 000
  nested braces, which a recursive procedure scan overflowed the stack on
  (`parse_deeply_nested_procs_without_recursion`).

## CID-keyed Type 1 fonts

- New `ps::type1::cid::CidType1Font`: a reader for CID-keyed Type 1 fonts
  (CIDFontType 0, Adobe Technical Note #5014), which a PDF embeds as
  `FontFile` of a `CIDFontType0` descendant font. It parses the cleartext
  header (`CIDMapOffset`, `FDBytes`, `GDBytes`, `CIDCount`, `FDArray`),
  locates the binary or `(Hex)` data section after `StartData`, reads
  each font dictionary's `FontMatrix`, `lenIV` and subroutines
  (`SubrMapOffset`, `SDBytes`, `SubrCount`), and decrypts every charstring
  with its dictionary's `lenIV`; charstrings run through the existing
  Type 1 interpreter with their dictionary's subroutines, and `seac` codes
  are CIDs. Font dictionaries are delimited by `%ADOBeginFontDict`
  comments as in FreeType's `cid` driver. Differences from FreeType, all
  more lenient: any `%!` header is accepted (FreeType requires
  `%!PS-Adobe-3.0 Resource-CIDFont`, which `CidType1Font::is_cid_keyed`
  tests for), and a dictionary key outside a declared dictionary or an
  unreadable `FontMatrix` is ignored instead of failing the font. Errors
  are reported with the `model::Error` kinds the Type 1 reader uses. Tests:
  `ps::type1::cid::tests::*` (in `src/tests/test_cid_type1.rs`).
- `CidType1Font`: the subroutines of a font's dictionaries together
  number at most the bytes of the data section and at most 2^20, and
  glyph entries are held for at most 65 536 CIDs. An empty subroutine cost nothing, so font dictionaries
  that each declared a different count over one map of zero offsets kept
  an index entry (24 bytes) for every declared subroutine: 64
  dictionaries over a 1 MiB section took 1.6 GB from a 2.9 KB PDF. A
  declared `CIDCount` of millions kept 32 bytes for each. Tests:
  `empty_subrs_are_bounded_by_the_data_section`,
  `glyphs_are_held_for_sixteen_bit_cids_only`.
- `CidType1Font`: decoded subroutines and charstrings are bounded by the
  length of the data section. The CIDMap and the subroutine maps are
  offsets into that section, and the ranges of different CIDs (or the
  subroutine maps of different font dictionaries) may overlap, so
  decoding each one separately cost memory quadratic in the input (4 096
  CIDs over a 16 KiB section asked for 30 MiB; a few MiB of input, for
  terabytes). Font dictionaries with the same subroutine map and `lenIV`
  share one decoded set, CIDs with the same charstring range share one
  decoded charstring, and once the distinct ranges exceed the section's
  length a further charstring leaves its CID without a glyph and further
  subroutines reject the font. Well-formed fonts decode each byte once
  and are unaffected. Tests:
  `overlapping_charstrings_are_bounded_by_the_data_section`,
  `identical_charstring_ranges_share_one_copy`,
  `font_dicts_naming_one_subr_map_share_their_subrs`.

## CFF charsets

- `ps/cff/charset.rs`: the range iterator of format 1 and 2 charsets ended
  the whole iteration at the first glyph whose string identifier exceeds
  `u16` (a range starting near 65535), while `Charset::glyph_id` skips such
  a range and keeps counting glyphs. The iterator now skips those glyphs,
  so the two agree and the glyphs of later ranges are reached. Test:
  `iteration_skips_identifiers_past_u16_and_agrees_with_lookup`.
- `ps/cff/encoding.rs`: a test that a predefined encoding, and a
  supplement, naming a glyph past the font's glyph count map to nothing
  (`predefined_codes_stop_at_the_glyph_count`); upstream's charset bound
  provides the behaviour.

## Hint-reliant ("tricky") TrueType detection

- `tables::glyf::hint_reliant`: the `cvt ` / `fpgm` / `prep`
  identification compares the three table lengths with the list first and
  computes the checksums only when they match an entry, so ordinary fonts
  pay no scan of their hinting programs. The result is unchanged. The
  lengths compared are those `TableId` records, computed by its
  `data_len` / `cvt_len` helpers for both the comparison and the full
  identity.

## Upstream changes brought over

- `78e1734da` (#2402): a Type 1 number with a doubled sign (`--100`,
  `+-5`) reads as zero instead of as a signed value. Changes output only
  for fonts with such numbers. Tests: `parse_fixed_double_sign`,
  `font_bbox_double_sign`.
- `0093cd84b` (#2430): `MVAR` value records are strided by the table's
  `valueRecordSize`, which may exceed the eight bytes a record defines;
  a smaller size is malformed. `Mvar::value_records` returns a
  `ComputedArray`. Before, every record after the first of a table with
  larger records was read at the wrong offset. Changes only varied
  metrics of such fonts.
- `1dacd72c`: `BitPage::insert_range` counts only the
  newly set bits, and `U32Set::insert_range` tries the page of the
  previous lookup before a binary search. The set's contents are
  unchanged.

- `6f44ed87` (#2484): a CFF `FontMatrix` is read from the operands pushed
  since the previous operator. After an operator the parser skips, or an
  earlier `FontMatrix`, it was read from that operator's operands, or
  dropped. Changes the scale of CFF fonts whose Top or Font DICT has such an
  operator before the matrix. Test: `font_matrix_after_skipped_operands`.
- `d75eacc1`: looking a string identifier up in a format 1 or 2 CFF charset
  stops at the glyph count; a missing identifier walked the rest of the CFF
  table as ranges. Output is unchanged. Test:
  `glyph_id_from_ranges_stops_at_num_glyphs`.
- `335b059b`: a `GSUB` or `GPOS` Extension lookup whose subtables name
  different lookup types is malformed; every subtable was read as the first
  one's type. Changes vertical forms and shaping only for fonts with such a
  lookup, which is now ignored. The glyph-closure and subsetter halves are
  not carried. Tests: `mixed_extension_lookup_types_are_rejected` (one per
  table).
- `8bd5aa14` (#2539): `Charmap::codes` stops at U+10FFFF, so a format 13
  group cannot make one step scan 2^32 codes. The renderer iterates `cmap`
  subtables under limits of its own; output is unchanged. Test:
  `codes_limits_format13_to_unicode_max`.
- `6a780665` (#2479): an `avar` table of a major version other than 1 or 2
  is ignored. The renderer draws variable fonts at their default location;
  output is unchanged. Test:
  `user_to_normalized_ignores_unknown_avar_version`.
- `d23c143c`: the sizes and offsets of item variation data and delta-set
  index maps saturate. They could wrap only where `usize` is 32 bits wide.
  Tests: `delta_set_index_map_size_and_offset_do_not_wrap`,
  `item_variation_data_size_and_offset_do_not_wrap`.

Upstream history through `73fab6938` (2026-11-10, read-fonts 0.47.0) was
reviewed on 2026-11-14. Left out:

- #2455 (AAT legacy state tables resolve a `newState` before the state
  array to a negative state index; `StateEntry::new_state` and
  `StateTable::entry` take `i32`): brought over together with the
  harfrust fork's port of harfrust #602, which adapts the shaper to the
  signed state (see that fork's `CHANGES.md`).
- #2457 (Type 1 support behind a `type1` feature, off by default): not
  applicable; the renderer always reads Type 1 programs, so the support
  stays unconditional.
- #2458 (CID-keyed Type 1 in `Type1Font`, with per-glyph subfonts):
  covered; this fork's `ps::type1::cid::CidType1Font` reads the same
  fonts and is the reader the renderer uses. The commit's other change,
  advances no longer clamped at zero, is left out with it.
- #2456 (colour API renames and docs): not applicable; the renderer
  reads no colour glyphs.
- `af24df98a`, `32238ac89`, `567b2b395`, `018b3fb82` (glyph closure and
  `intersects` speed-ups): not applicable; the closure code serves
  subsetting, which no crate of the workspace calls.
- #2459 (release version bumps): not applicable.

Upstream history through `f9e95c6a3` (2026-11-19, read-fonts 0.47.0) was
reviewed on 2026-12-02. Left out:

- #2471, #2473, `ee7559d53`, `f9e95c6a3` (GSUB glyph closure: stage
  allowance, pending outputs of repeated lookup records, budget charges)
  and the read-fonts halves of `12cf8178b` and `e638bf45d` (closure and
  layout feature walks bounded through shared offsets): not applicable;
  the closure code serves subsetting, which no crate of the workspace
  calls. Their other halves change upstream's skera subsetter, which this
  fork does not carry.
- `2bdcb5189` (`ClipList::clip`, the COLRv1 clip lookup split out of
  `Colr::v1_clip_box` for skera): not applicable; the renderer reads no
  colour glyphs, and the lookup is unchanged.

Upstream history through `cf0a9e077` (2026-12-22, on read-fonts 0.47.0) was
reviewed on 2026-12-23. The changes brought over are listed above. Left out:

- `cdce8248`, `646458c0`, `58f5234a`, `f8916e63`, `5b029b82`, `c07d318f`,
  `e4129b3a` (`Coverage` and `ClassDef` set intersections by page, ending at
  overlapping or reversed ranges), `265c79ce`, `d6425d8a` (COLR closures),
  `8e11f00e`, `52868e6f`, `8a8b8af7`, `35f9ac9f`, `fe09bbea`, `88b15734`,
  `da018614`, `4abdd7b2`, `1a81d6e9`, `6c64c28a`, `bb8c32d3`, `6edb38d8`,
  `a0f0f474` (GSUB, GPOS and lookup closure bounds) and `16a8e8b1` (cmap
  variation-sequence closure): not applicable; closure and the set
  intersections serve subsetting, which no crate of the workspace calls.
- `10705c4f` (`U32Set::remove_range` drops emptied pages) and `ef872d8d`
  (#2509, cursor range queries and symmetric difference on `IntSet`): not
  applicable; nothing here removes ranges from a set or uses the new
  queries. The harfrust release after 0.16.2 needs #2509.
- `40e09df0`, `98862c74`, `d75d5c10` (#2521, #2523, #2524, branchless
  `BitPage` predicates): not brought over. Only `intersects_set` is reached,
  once per AAT subtable of a shaped run, for under a nanosecond a page.
- `23b374d5` (#2438, unquantized region scalars for COLRv1 clip boxes): not
  applicable; the renderer reads no colour glyphs.
- `baa35e0e` (#2437, the `JSTF` table): not applicable; nothing reads it.
- `bb60a812` (#2436): documentation comments only on this side.
- `9f6d85be`, `5e6797c1`, `735f666b`: merges of commits listed here.

## Rebase history

- 2026-11-04: rebased from fontations `cd4aaef57` (read-fonts 0.41.0) onto
  `1d1672367` (after 0.46.0). Upstream had by then restructured the crate
  (the `model` module with `Font` and the hinting error types and
  outline-to-path conversion from skrifa; the `ps` module's `cs`, `error`
  and `Charmap` became `charstring`, `model::Error` and `UnicodeCharmap`)
  and taken over hint-reliant detection from skrifa, deriving the family
  name as FreeType does, which this fork had done in skrifa. Every upstream
  fix this fork had brought over by hand (glyf point reading and flag
  repeats, bitmap locations, charstring work bounds, CFF charset, FDSelect,
  encoding and BCD real fixes, `VarLenArray::get`, the Type 1 procedure
  scan, `kerx` format 2 classes) is upstream's own code now. Rendering
  changes this brings that were deliberately left out before: cmap format
  4 `idRangeOffset` handling (#2376), CFF charset lookups bounded by the
  glyph count (#2379, #2397), Type 1 parsing fixes (#2257), bitmap table
  overflows (#2053), and the Adobe Glyph List extended with the ITC Zapf
  Dingbats names (`a1` maps to U+2701), as FreeType's synthesized Unicode
  cmap does (#2378).
