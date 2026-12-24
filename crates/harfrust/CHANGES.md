# Changes from upstream

This crate is a local fork of `harfrust`, vendored from harfrust commit
`bdd55a548fb3baaaed0e0633402909858858170a` (2026-11-02, after the 0.15.0
release). It is not published and changes are not sent upstream.

It is built against the read-fonts fork in `crates/read_fonts` (upstream
read-fonts 0.46), and the two are rebased together.

## Vendoring

- `UPSTREAM.toml` records the base (repository, path, commit, date,
  version). `scripts/check_vendored.py`, run weekly by the
  `Vendored upstream` workflow, reports upstream commits to the crate,
  newer crates.io releases and RustSec advisories after that base. Bring
  wanted upstream changes over by hand and update `UPSTREAM.toml`.

- `Cargo.toml`: `rust-version` is 1.88: upstream's 1.85, raised to the floor
  of the read-fonts fork it builds on, so clippy's MSRV-gated lints judge
  upstream's code by about the toolchain it was written for (the
  repository's own crates declare 1.101); the other workspace-inherited
  fields are resolved to values; `publish = false`; `read-fonts` is the fork
  in `crates/read_fonts`. The benchmarks and the dev-dependencies of
  upstream's test suite and comparison tools are dropped. `[lints] workspace
  = true` is emptied to `[lints]`, so the repository's own lint levels do
  not apply to upstream's code; `exclude` is removed, nothing outside the
  crate being vendored; `readme` points at the crate's own `README.md`,
  upstream's repository README with a provenance note and without its logo
  and badges. `[package.metadata.release] release = false` keeps the crate
  out of `cargo release`, so its version stays that of the upstream base.

- Upstream's test suite (`harfrust/tests`, about 6 000 shaping cases with
  their fonts) is not vendored. The unit tests are, and some embed fonts
  from outside `src` (16 files, about 1 MB): the thirteen they read from
  upstream's `tests/fonts` are copied to the same paths, and
  `Roboto-Regular.ttf` and `NotoSansDevanagari-Regular.ttf` (upstream
  `benches/fonts`) and one fuzzer case (upstream `fuzz/corpus/fuzz_shape`)
  to `tests/fonts/benches` and `tests/fonts/fuzz`, with the
  `include_bytes!` paths changed to match.

## Lints required since the 1.99 minimum toolchain

Behaviour is unchanged by each of these.

- `unicode/mod.rs`: `compose_hangul` and `decompose_hangul` test their
  index arithmetic with `is_multiple_of`.
- `ot/lookup/gpos.rs`: value-record fields are read with `as_chunks`.
- `aat/morx.rs` (test of the morx and mort glyph-set caches): lookup
  segments are rewritten with `as_chunks_mut`.

The crate's unit tests run in CI with the read-fonts and skrifa fork tests.

## Tests

Two unit tests this fork added before the rebase, for upstream fixes it
had brought over, are kept: `buffer::tests::move_to_charges_the_operation_limit`
(upstream `c3270f1`) and
`unicode::tests::mongolian_free_variation_selectors_are_default_ignorable`
(upstream `bf81a6b`).

## Rebase history

- 2026-11-04: rebased from harfrust `60b28ea22` (0.12.0) onto `bdd55a548`
  (after 0.15.0). Every upstream fix this fork had brought over by hand
  (syllable and operation bounds, `kern` / `kerx` / `morx` scan bounds and
  index fixes, cursive and mark attachment fixes, the Indic, Thai, Telugu,
  USE and Mongolian fixes, mark offsets and multiple-substitution
  ligature components) is upstream's own code now. Upstream's later
  changes come with it: the module reorganisation (`src/hb/*` to `src/*`),
  the `Buffer` / `ShaperFont` / `shape` API in place of `UnicodeBuffer` /
  `ShaperData`, lookups cached with the font tables, saturating position
  arithmetic, Hangul, AAT `kerx` format 1 and `mort`, Arabic fallback
  synthesis, Unicode 18 data and HarfBuzz's OpenType rounding.

## Upstream review (2026-11-14)

Upstream history through `26f5a7682` (2026-11-14, after the 0.16.0
release) was reviewed by pull request and brought over by hand, each
pull request one commit, in upstream's order; the base in
`UPSTREAM.toml` is unchanged.  Only `src` is brought over: upstream's
`harfrust/tests` suite, its fonts and its C API crate are not vendored.
Test fonts the unit tests read are the ones already copied (see
Vendoring); the one new `include_bytes!` of `benches/fonts` is
redirected to `tests/fonts/benches`.

Ported:

- #583 (47c4405, 20ca114, 51b1107, 5bf032d, d5536c6): lookup variations
  bounded, duplicate stage lookups merged, feature indices resolved in
  one pass, GSUB extensions of the wrong type skipped.
- #584 (617e7ff, b22c6ca, db1b1e9, 58dd665, 61defdf): cluster-merge
  walks charged, live items only looped over, glyph set built in
  ascending order.
- #587 (f322786, f223e41, 58b97e9, 826b840, 4425de7, baab979, b60aa1a,
  f7026ef): syllable look-ahead bounded and shaper edge cases.
- #582 (a676781, 7a7f9a3, 24ab0af, 30082b0, f80aa9e, 0932d23, c9a72d8):
  iterative cursive chains, charged GPOS walks, mark offsets.
- #588 (9e3553c, 4eb450a, b901148, 9fd171d, b84f0a2, e0ab4ce, ed622a1,
  bc96fd4, b26b469, d06db47, c1c66a7): AAT budgets and bounds.
- #589 (d9e1a95, de00e11, f06f33b, 8620539, 07cfb3c, 8aa1353, 3ee2d01):
  matching walks charged (mostly replaced by #601).
- #585 (06da5f9): `Buffer::clear` restores what an unwound shape leaves.
- #595: wide glyph ids are out of bounds of legacy kern class tables.
- #596: AAT action handlers outlined; no output change.
- #598 (30ac5cc): equal-flag AAT feature ranges merged, map compilation
  budgeted.
- #599: AAT tables with more than 1024 subtables ignored.
- #601: the shaping budget is charged per lookup pass.
- #603: syllables cut only when one reaches the length limit.
- #606: zero-context matching for new-spec Indic scripts.
- #604 (b575a26, eac44a0, e7d2ee7): skip, skipped-record and ligature
  walks charged again, matching stops once the budget is spent.
- #610 (13acef1, aec3d28, 18e692e, c6721e6): per-syllable matching
  stops before skipped glyphs, kerx cross-direction mark offsets,
  duplicate trak entries averaged, Arabic PUA mappings refreshed.  The
  exact float comparison in `aat/trak.rs` carries no lint allowance,
  `clippy::float_cmp` not being enabled here.
- #611: morx language matching on raw ltag bytes, integral F48Dot16
  values beyond i32 scaled through the float path, cursive anchor
  rounding, a vertical-advance fallback to the line metrics when `vmtx`
  is empty, a kerx and an Arabic fix.
- #602 (b6ec0f891): signed AAT states, together with the read-fonts
  fork's port of read-fonts #2455 in the same commit, whose API it
  adapts to.  The workspace's read-fonts version bump in #602 has no
  counterpart: the fork is a path dependency.

Covered: the merge commits 0460dbc, 06585ea, 4654c82, 687453e, c1660b6,
8f87c79, e55117d, 4472417, 859d44f (`d09ed51`), 26f5a76 and the
`Merge … into …` commits (848bbfa, bc71392, 95a2ac9, 0800fc3, d4294c5,
2f8df34, 65651e1) by their constituent commits above.

Not applicable:

- #450 (8e006a0, `icu_properties` 2.3): the `icu` feature is not
  enabled by any crate of the workspace.
- d29d54c (shaping-suite refresh): the suite is not vendored.
- #611's CI workflow change: not vendored.

Rejected: none.

## Upstream review (2026-11-18)

Upstream history after `26f5a7682` through `f33cff93f` (2026-11-16, on
0.16.0) was reviewed; the base in `UPSTREAM.toml` is unchanged.

Ported:

- #612 (f33cff93f): `morx` / `mort` chain subtables and `kerx` format 1
  and 4 subtables whose state machine can act only on a glyph of a
  completer class are skipped when the buffer holds none; a machine whose
  end-of-text or out-of-bounds transition acts, a legacy one, or one with
  fewer than 4 or more than 512 classes is not gated.  Applied as
  upstream wrote it, with its unit tests, which read the already copied
  `TestMORXOne.ttf`, except that the comment on the class-count bound in
  `collect_second_glyphs` states the bound without naming another shaper.

## Upstream review (2026-12-02)

Upstream history after `f33cff93f` through `8343c3229` (2026-11-29, after
the 0.16.2 release; 92 commits to `harfrust/` and the WASM shaper merge
431ff1f) was reviewed; the base in `UPSTREAM.toml` is unchanged.  Each
change was cherry-picked onto `f33cff93f` in upstream's order and its
`src` diff applied here, one commit of ours per upstream commit or tight
group, each message naming the upstream commits.  Upstream's test suite
stays unvendored; the unit tests come with the changes, and the fonts
they read are copied to the same paths: `in-house/kern-format1.ttf`,
`in-house/e671efb00d233d04699b796e0495015fa4e73335.ttf` and
`rb_custom/kerx-stream-20.ttf`.

Ported:

- Budget and hardening: 88353a0 (stch repeat count capped at
  STCH_MAX_GLYPHS, with 786eaef and a32e072, the stretch alignment it
  completes), a4869b9 and e1ce865 (AAT state machines charge only
  non-advancing transitions; non-advancing contextual and ligature
  actions charged), e796db9 (appended positions zeroed, a failed `sync`
  retires its separate output), 8343c32 (AAT chain and subtable counts
  honoured; failed kerx pair searches resume after the skipped glyphs),
  ce4ac2f (an empty buffer is not shaped), and last 8353c0e (skipped
  glyphs charged 1/32 of a unit; allowance 65 536 units per character,
  floor 524 288, length allowance 512 glyphs per character).  Until
  8353c0e, 8343c32's unit test runs with a budget of one unit per
  skipped glyph; 8353c0e restores upstream's.  Measured before and after
  8353c0e (its commit message has the figures): runs of 100 000
  combining marks on Noto Devanagari and Arabic faces and ordinary prose
  shape within 3 % of the previous time, none failing; upstream's
  reduced Duployan font, which failed before, shapes; a crafted font
  that spends the budget does about 5.7 times the work before failing.
  Only substitute faces are shaped here, never a font from a PDF.
- Correctness: fb6d84b, 49e31a9, 80f90b8, e95208d, 44e854e, cebda62,
  cf4364f, 3a0bb8e, eaf6f8f, bee3b44, e36f0c3, 4b42b18, 5f836ad,
  34db6d6, d0eb2d2, e0cb96d, e0106ee, b45582c, 2c22846, 369701d,
  de59900, ee082a4, 02f8662, 7b42d29, 8c60cb3, 250d96f, 7704b06,
  3ad4765, f86cdc9, f37f2cb, b773904.  7704b06's unit test sits after
  the fork's own `set_masks` test.
- Performance: ff63c58, 61f4e16, 1da9342, 363916c, dc8202f, 05f3212,
  5d9c7ee, 222ae5d, 0e49332.
- e1cb502: the Unicode License v3 is shipped as `LICENSE-UNICODE` (a
  copy of upstream's root file, which upstream links from the crate)
  and named in `README.md` and the `Cargo.toml` header.

Covered: e8ac5da and eb66dff (kerx contour-point attachment added and
removed again) net to nothing.

Not applicable:

- The WASM shaper (149e8b4, 30fea9a, 7eb626a, dda60c6, 19e2f80,
  c9a8c59, ebbf13e, 2220ac8, 2ac47ed, 79f82be, 9ebc646, 3c23fdf,
  f873229, 0c894df, 7a8f04f, 1cdc7cf, 6b4a665, 57d5c14, 1fd7981,
  173d9ec, f7aabe4, 6c8cbe9, 02bfc4f, 4e4a12e, f60e027, 9d83ae3,
  5e5ae49, 843e9f1 and the merge 431ff1f): adds `wasmi` and a shaper
  choice to `ShapeOptions`; no font with a `Wasm` table is shaped here.
  ce4ac2f of that series is ported above.
- C API: 0d95be9, 84c039b (`harfrust_capi` is not vendored).
- 9849d82: speeds up the `tracing` feature's message callbacks, a
  feature no crate of the workspace enables.
- ac7eac5, 3df56a8, 38c97a4, 1bbbf5b: plan caching keyed by resolved
  language systems; shaping here sets no language and keeps its own
  plan cache.
- 38340b5: a configurable not-found glyph; nothing here sets one.
- 5c6e575, 97357d9, 63daabc: shaping-suite regeneration (suite not
  vendored).
- bc38b4e: upstream's 0.16.2 release.

Through `83ce2966e` (2026-12-01), reviewed 2026-12-02: 83ce296 is
brought over in `src/language.rs` (a language tag matched against AAT
selectors reads up to 255 bytes, not 63, as HarfBuzz does; the shaper
here is given no language, so output is unchanged); its C API and
shaping-suite changes are not carried. 88a044e (WASM guest debug
messages) is left out with the WASM shaper.

Rejected: none.

## Upstream review (2026-12-23)

Upstream history after `83ce2966e` through `d7d15267d` (2026-12-19, on
0.16.2) was reviewed; the base in `UPSTREAM.toml` is unchanged. The crate is
to be replaced by the registry one, so only defects that this renderer's
shaping can reach are ported: installed or bundled faces, runs of the
scripts that need shaping in their native direction, default features, no
language, no variations, positions but no glyph flags read.

Ported:

- 99f5db0 (#701): the links followed along a cursive attachment chain are
  charged to the operation budget. Each mark walks the chain of its letter,
  so a long run in a Nastaliq face took time quadratic in its length; such a
  run now fails with the budget and is drawn glyph by glyph. A failed kerx
  format 4 attachment leaves the glyph's offsets alone.
  Measured in Noto Nastaliq Urdu, release build: 128 000 letters with four
  marks each took 88 s and now fail after 2.5 s; 32 000 letters with one
  mark each still shape, in the same 2.3 s.
- 8845341 (#737): the shapers are statics, so that the test for the default
  shaper, which decides whether a `morx` face keeps mark advances, does not
  depend on how the compiler lays out constants. `OtShaper` keeps this
  fork's field names.
- e406595 (#724): a `GPOS` `kern` feature the language system requires, and
  does not list as optional, replaces the legacy `kern` table; both were
  applied. The unit test reads
  `in-house/b42e40c6bc3566a90edd9d05a9bf8ed2b23040fb.ttf`, copied to the
  same path.
- e26093b (#717): U+10EF4, U+10EF6 and U+10EF9 are Arabic modifier
  combining marks, ordered before the vowel marks. The unit test is this
  fork's.

Not reachable, left to the registry crate:

- User features, ranges and vertical text: 578ebad (#716), 394c1f5 (#721),
  2ff4877 (#722), 8bba6b6 (#723), 6f1d0f4 (#726), 2f20bf8 (#730), de0dc5d
  (#728), dd4efda (#738).
- Glyph flags: 710d1c4 (#733), 7f42f0a (#735), d7d1526 (#739). bbc68ee
  (#725) also limits automatic fractions, whose slash ends a run here.
- 4c586fc (#734): context and joiners of runs shaped against their
  script's direction; runs here are shaped in it.
- 60d3add (#702): vowel constraints on a reused or already failed buffer;
  every run here has a new buffer, and nothing before that step can spend
  its budget.
- da32fa7 (#700): the cost of the Indic substitution probes is linear in
  the text for a given face, and the faces are not a document's.
- 10a0dbf (#698): ligature component counts past 255 need a face made for
  it.
- ea89de1 (#727): an alternate substitution shared by several features
  picks a wrong alternate. A face could do this with its joining features;
  none is known.
- 8d21d1f (#704): the variation-sequence subtable kept across
  `ShaperFont`s, a performance change.

Not applicable: c3c22fa (#715, a compile-time assertion), 5dbc6ea (#719,
setting parsers shared with the command-line tools), and the WASM shaper
(e45afe5, d153aef, 0a13d61, e4b5b47, 3fa2b8c, d6b4880, 12deb8a, 4ac617e,
b629bb5, 4c27062). The commits outside `harfrust/` change the C API and the
tools.
