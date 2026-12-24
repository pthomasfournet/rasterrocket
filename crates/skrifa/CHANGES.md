# Changes from upstream

This crate is a local fork of `skrifa`, vendored from fontations commit
`1d1672367c7909013b4e366085d68d5ad612ee67` (2026-11-02, after the 0.49.0
release). It is not published and changes are not sent upstream.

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
  fields and dependencies are resolved to values; `publish = false`;
  `read-fonts` is the fork in `crates/read_fonts` and `font-test-data` the
  registry release `=0.10.1`. `[package.metadata.release] release = false`
  keeps the crate out of `cargo release`, so its version stays that of the
  upstream base. A `[lints.clippy]` table allows
  `needless_return_with_question_mark` and `unnecessary_unwrap`, whose
  findings are in upstream code this fork does not change.

- Upstream's integration tests (`skrifa/tests`: `glyf_parity.rs` and
  `glyf_path_parity.rs`, which compare read-fonts' `glyf` loader with
  skrifa's scalers) are not vendored. The unit tests are.

- The licence files replace upstream's symlinks to the repository root.

- `outline::glyf::hint::math::mul_div_no_round` divides with
  `checked_div(..).unwrap_or(..)` where upstream tests the divisor first
  (same result; the workspace's `clippy -D warnings` gate rejects the
  manual form).

## Font programs embedded in PDF

- `outline::metrics::GlyphHMetrics`: a font without a readable `hmtx` or
  `hhea` table keeps its `glyf`, `CFF` and `VARC` outlines; advances read
  as zero. Before, the whole outline collection was empty for such fonts.
  The `glyf` loader takes the side bearing to be the glyph's `xMin` when
  there are no metrics, so outlines are not shifted. Test:
  `outline::tests::outlines_without_horizontal_metrics`.

- `outline::varc`: the scalar cache of a `VARC` glyph draw holds one
  entry per region of the `MultiItemVariationStore`'s region list, and
  the list's declared count is accepted only when its region offsets lie
  within the table; a larger count is `DrawError::Malformed`. Upstream
  sized the cache by the declared 32-bit count, so a font of a few KB
  could allocate 16 GiB. Test:
  `outline::varc::tests::draw_varc_with_overstated_region_count_is_malformed`.

## Glyph name iteration

- `GlyphNames::iter` over a version 2.0 `post` table splits the string
  data once and indexes it, in time linear in the glyph count whatever
  order the name indices come in. Upstream's iterator
  (`read_fonts::tables::post::GlyphNames`) rescans from one of 16
  checkpoints for a name index below the previous one, and skips a glyph
  whose name cannot be read, which shifts every later name onto the wrong
  glyph in `GlyphNames::iter`. Here such a glyph gets a synthesized name,
  as `GlyphNames::get` gives it. Test:
  `glyph_name::tests::post_iter_matches_table_lookup`.

## Upstream changes brought over

- `6be151af9` (#2452): MIRP into the twilight zone places the point's
  original position at the CVT distance along the freedom vector with the
  2.14 multiply (`math::mul14`), as MIAP does; the 16.16 multiply put it at
  a quarter of the distance. Changes output only for hinted glyphs of
  hint-reliant fonts whose programs use MIRP with `zp1` in the twilight
  zone. Test: `mirp_twilight`.

- The TrueType interpreter fixes below change output only for the fonts
  whose programs are run, the hint-reliant ones, and only where a program
  does what is described:
  - `501cdf10` (#2542): `CINDEX` and `MINDEX` depths are checked against
    the stack below them. A depth of zero or past the stack pushes zero
    (`CINDEX`) or leaves the stack as it is (`MINDEX`); it acted on the
    depth operand itself, or failed the program. Tests:
    `invalid_stack_indices`, `stack_index_endpoints`.
  - `ad4322f5` (#2543): super-rounding is computed in 64 bits and saturated
    at the end; a distance near the limits of 26.6 wrapped to the phase.
    Tests: `super45_bias_can_exceed_i32_before_rounding`,
    `super_round_clamps_only_after_rounding`.
  - `d68c4a71` (#2546): `MSIRP` on a twilight point sets the point's
    original position from the reference's; it set the current one, so the
    original kept a stale value. Test: `msirp_twilight_uses_reference_original`.
  - `a1fc5644` (#2547): `DELTAP` and `DELTAC` consume the complete pairs on
    the stack when the count is negative or too large, and skip a pair
    with an invalid reference; an invalid CVT index failed the program.
    Tests: `invalid_delta_counts`, `invalid_delta_indices`,
    `pop_delta_pairs`.
  - `d44858df` (#2549): `SHZ` on the glyph zone shifts every point but the
    four phantom points, whatever the contour ends say. Tests:
    `shz_ignores_contour_ends_and_preserves_phantoms`,
    `shz_shifts_the_entire_twilight_zone`.
  - `d047b2b6` (#2545): the obsolete `AA` instruction pops its operand.
    Test: `adjust_angle_consumes_one_operand`.

Upstream history through `73fab6938` (2026-11-10, skrifa 0.50.0) was
reviewed on 2026-11-14. Left out:

- #2457 (Type 1 support behind a `type1` feature, off by default): not
  applicable; this workspace always reads Type 1 programs, and the
  read-fonts fork keeps the support unconditional.
- #2458 (CID-keyed Type 1 in read-fonts; skrifa gains only scaler tests
  for it): covered; the read-fonts fork has its own CID-keyed Type 1
  reader, which the renderer uses.
- #2459 (release version bumps): not applicable.

Upstream history through `cf0a9e077` (2026-12-22, on skrifa 0.50.0) was
reviewed on 2026-12-23. The changes brought over are listed above. Left out:

- `23b374d5` (#2438, COLRv1 clip boxes rounded outward): not applicable; the
  renderer reads no colour glyphs.
- `e1325e8a`, `ba47df92`, `b4364ebd`, `ee716afa`, `512ed247`: merges of
  commits listed here.

## Rebase history

- 2026-11-04: rebased from fontations `b373cdbc6` (skrifa 0.44.0) onto
  `1d1672367` (after 0.49.0). Hint-reliant detection moved to read-fonts
  upstream, which now derives the family name as FreeType does, as this
  fork did (the length-first table check is kept, see the read-fonts
  fork's `CHANGES.md`). Every upstream fix this fork had brought over by
  hand (TrueType interpreter bounds and arithmetic, the composite
  component limit, VARC bounds) is upstream's own code now. Rendering
  changes this brings that were deliberately left out before: #2040 (the
  TrueType interpreter's parity checks ignore fractional bits), which
  affects only the hint-reliant fonts this workspace hints; the autohinter
  and colour-glyph changes are not reached by this workspace's renderer.
