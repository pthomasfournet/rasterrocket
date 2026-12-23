# Changes from upstream

This crate is a local fork of `hayro-ccitt`, vendored from upstream commit
`79926198e557e06fea8a8edcb0bc577eb0130ec5` (2026-10-23). It is not published
and changes are not sent upstream.

Every change keeps decoded output byte-identical to the vendored baseline
unless the entry says otherwise.

## Encoder

- `encode.rs` (new): `Encoder` codes rows given as colour-change positions,
  the form `Decoder::push_row` receives, as Group 3 one-dimensional (MH),
  Group 3 two-dimensional (MR, period `k: NonZeroU32`) with an EOL before
  every row (optionally byte-aligned), or Group 4 (MMR) ended by EOFB.  No
  RTC is written.  The width is a `NonZeroU32`, so construction cannot
  fail.  `changes_of_row` derives the changes from packed pixels, skipping
  whole bytes of one colour, and `Encoder::encode_packed_row` codes a
  packed row through a reused change buffer.  Two-dimensional coding finds
  b1 with a cursor that only advances, linear in the row's changes.  Run
  codes are indexed by run in the shared tables, whose layout a constant
  assertion checks.  The run-length tables in `tables.rs` are shared with
  the decoder and became `pub(crate)`; the decoder is unchanged.  Tests
  compare the output with bit strings written from the T.4 and T.6 code
  tables, independent of `tables.rs`.

- `encode.rs`: `changes_of_row` and `Encoder::encode_packed_row` find the
  changes of a packed row 64 pixels at a time: each big-endian word is
  XORed with itself shifted one pixel right (the previous word's last
  pixel shifted in), and the set bits of the result, reversed, are taken
  by trailing-zero counts; the bits past the width are masked off.  The
  coded output is unchanged; a test checks the changes against a
  pixel-by-pixel scan over widths around the byte and word boundaries.

## Upstream changes brought over

- `4f7d16fab` (#1733): the decoder's per-row colour-change list grows
  with `try_reserve`, and a failed allocation is the new
  `DecodeError::OutOfMemory` instead of an abort.

Upstream history through `4f7d16fab` (2026-11-02) was reviewed on
2026-11-03. Left out: #1731 (`DecodeSettings` made explicit, its types
exhaustive: an API change with no decoding change) and #1732 (version
bumps and changelogs).

- `99bdcb77c` (#1770): outside strict mode, a Group 4 row that ends in an
  error keeps its decoded prefix, padded white, and an unexpected end of
  data inside a row ends decoding without an error.  Changes output: a
  truncated stream yields one more row.

- `7f915cc63` (#2062): with 2^32 - 1 columns, the search for b1 after a
  full row no longer overflows (a panic with overflow checks). Output is
  unchanged. Test: `dimensions::max_columns_g4`.

Upstream history through `67349f02e` (2026-11-14) was reviewed on
2026-11-14. Left out:

- #1761, #1800 (cancellation, `CancelCheck`/`CancelHandle` in
  `DecodeSettings`): not applicable, no consumer; no caller decodes under
  a cancellation signal.
- #1772 (reverts #1733's fallible push): rejected; the `OutOfMemory`
  error stays, an allocation failure being reported instead of aborting.
- #1786 (the public `DecoderContext` removed, the context made
  internal): not applicable, an API change with no decoding change, and
  the renderer and the encoder tests construct the context.
- #1849 (comments and docs trimmed): not applicable, no code change.

Upstream history through `715b154b4` (2026-12-23) was reviewed on
2026-12-23. #2062 is brought over, as listed above, and from #2188 the
truncated Group 3 stream (`g3_2d::truncated`), which this fork already
decoded without a panic. Left out, none of them changing a decoded row:

- #2057 (both Group 3 modes behind one loop) and #2058 (`a0()` removed,
  `DecodeError::Overflow` folded into `InvalidCode`): refactorings.
- #2059, #2060, #2061 (helpers renamed, `rows` an `Option`, `Decoder`
  renamed `RowSink`): API changes and renames.
- #2022 (tables moved before their first use) and #1951 (version bump and
  changelog): not applicable.

## Vendoring

- `UPSTREAM.toml` records the base (repository, path, commit, date,
  version). `scripts/check_vendored.py`, run weekly by the
  `Vendored upstream` workflow, reports upstream commits to the crate,
  newer crates.io releases and RustSec advisories after that base. Bring
  wanted upstream changes over by hand and update `UPSTREAM.toml`.

- `Cargo.toml`: `rust-version` is upstream's, 1.92, so clippy's MSRV-gated
  lints judge upstream's code by the toolchain it was written for (the
  repository's own crates declare 1.100); the other workspace-inherited
  fields are resolved to values; `publish = false`; upstream's workspace
  lint set is not inherited (an empty `[lints]` table states it), so the
  crate is linted with clippy's defaults.

- `LICENSE-APACHE`, `LICENSE-MIT`: upstream's symlinks to its repository
  root replaced by the files themselves.

The base is ahead of the 0.4.0 release on crates.io by its later fixes
(Group 4 EOFB handling, a shift overflow on data ending within a row, a
strict mode) and by a changed sink API: `Decoder::push_row` receives each
row as its colour-change positions instead of runs of pixels.
