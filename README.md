# rasterrocket

![rasterrocket: PDF to pixels, high-speed](docs/assets/banner.jpg)

Fast PDF to image conversion, as a Rust library and CLI (`rrocket`): it rasterizes PDF pages and comic archives to pixel buffers for OCR, or to PNG, JPEG, TIFF, PPM, PGM and PBM files (PDF to PNG, PDF to JPEG and the rest), one PDF of page images with the document's outline, a printer or a fax. It runs on the CPU (AVX-512, AVX2, NEON) and, optionally, the GPU (CUDA, Vulkan, and Direct3D 12 on Windows), and handles hostile input as a bounded error.

To render PDF pages for OCR, the library returns 8-bit grayscale pixel buffers for direct consumption by Tesseract or any other downstream consumer, with no intermediate files. Pages can also be rendered as RGB, RGBA or CMYK, at 8 or 16 bits per sample, and converted to an ICC output profile.

One call (`pdf_to_image_pdf`) turns a PDF into a PDF of page images: every page as one gray or RGB image, Flate or JPEG, at the source page's size, with the document's outline and nothing else of the source (no text, fonts, annotations or metadata). The same build writes the same bytes for the same input and options, at any thread count; see the [API reference](docs/api-reference.md#image-pdf-pdf_to_image_pdf).

```toml
# Cargo.toml — library (git dependency on a release tag; see notes below)
rasterrocket = { git = "https://github.com/pthomasfournet/rasterrocket", tag = "v2.6.1" }
```

```bash
# CLI — `rrocket`, with flags for resolution, page range, scaling and output format
git clone https://github.com/pthomasfournet/rasterrocket
cd rasterrocket && cargo build --release -p rasterrocket-cli
```

**Platform guides:** [Linux](docs/platforms/linux.md) · [macOS](docs/platforms/macos.md) · [BSD and Windows](docs/platforms/other.md)

Besides image files (PPM, PGM, PBM, PNG, JPEG, TIFF; 16-bit with `--depth 16`,
from PDFs and comic archives alike,
CMYK TIFF and JPEG with `--cmyk`), `rrocket` writes the pages as one PDF of
page images with the document's outline (`--pdf`, Flate or JPEG pages,
byte-identical from run to run; see the
[CLI reference](docs/cli-reference.md#pdf-output)), prints
through the system's print service (`--print`: CUPS on Linux and macOS; on
Windows PDF pass-through to IPP printers that accept it, GDI otherwise) and
writes or sends fax
documents (`--fax`, `--fax-to`); see the [CLI reference](docs/cli-reference.md#printing).
Pages larger than memory, such as large-format posters and roll banners,
render in horizontal bands written as they complete (`--band-mib`,
`render_page_bands`), byte-identical to a whole-page render; the page budget
is `--max-page-mib` / `SessionConfig::max_page_bytes`; see the
[CLI reference](docs/cli-reference.md#size-limits).

> **This project is distributed via GitHub, not crates.io.** Two crates were
> published there once (`rasterrocket` and `rasterrocket-cli`, both at 1.0.1)
> before the registry was abandoned; those versions are frozen, unmaintained,
> and several releases behind. Do not `cargo install` them. Build from source
> — that is the only supported path, and the only one that gets you
> comic-archive input, `raster_pdf_from_bytes`, `encode_for_gcv`, and every
> fix since 1.0.1.

**Versioning.** Releases follow semantic versioning in form, but there is no
written API stability promise yet: a minor release (2.x.0) may change or
remove public API, and its release notes in [ROADMAP.md](ROADMAP.md#release-history)
list every such change. Pin the dependency to a release tag, as above, and
read the notes before moving to the next one; an unpinned git dependency
follows `master` and can break on any commit. Patch releases (2.x.y) fix
bugs without API changes.

## What's new in v2.6.1

- **GPU pages: transparency groups and blend modes.** Under `--gpu-pages` a
  page that draws transparency-group forms (isolated or not, at any constant
  alpha, nested up to four deep) or paints under any of the sixteen blend
  modes, the page group included, now renders on the device, byte-identical
  to the CPU at 8 and 16 bits. Tested on Vulkan and CUDA (RTX 5070), llvmpipe,
  and Direct3D 12 (RTX 2080 SUPER, WARP). Knockout groups, groups of another
  colour space than the page's, soft masks inside a group or on a page-group
  page, patterns and shadings still render on the CPU.
- **Printing a PDF through on Windows.** `rrocket --print` hands an IPP queue
  (the Microsoft IPP Class Driver) a PDF of the page images, with copies and
  two-sided printing in the print ticket, where the queue accepts one and the
  session is interactive; otherwise it prints through GDI as before, and says
  why at `info`. `RR_PRINT_ROUTE=gdi|pdf` forces a route. Tested on an
  emulated IPP printer only; no real printer has been handed a PDF.
- **Scanned pages.** Gray output of scanned pages at 300 dpi takes 21 to 32 %
  less CPU time (image sampler rows, a NEON gray reducer), byte-identical.
- **Hardening.** The parsed operators of a Type 3 glyph and of a
  tiling-pattern cell are bounded, so a small stream can no longer expand
  into gigabytes; Direct3D 12 submissions on WARP run one at a time, which
  avoids a crash inside the system WARP.
- **Outlines.** An outline entry names the page the session renders on a
  page tree whose counts mislead.
- **Toolchain.** Rust 1.101 is the minimum; the kernels are compiled with
  slangc 2026.24.2.

Details and measurements are in [ROADMAP.md](ROADMAP.md) under "Current status" ("Released in v2.6.1").

## What's new in v2.6.0

- **Image PDF with outline.** `rrocket --pdf INPUT OUTPUT` and
  `pdf_to_image_pdf` (`pdf_file_to_image_pdf` for a path) write a document's
  pages as one PDF holding each page as a single image, gray or RGB, Flate or
  JPEG (`--pdf-jpeg[=QUALITY]`), on pages of the source pages' size, with the
  source's outline; the CLI also writes 16-bit pages and tags them with an RGB
  or gray `--output-profile`. Nothing of the source reaches the output but the
  page images and the outline. One build writes the same bytes for the same
  input at any thread count, and memory is a window of pages whatever the page
  count (180 MB peak for 1 083 pages at 300 dpi gray, Ryzen 9 9900X3D).
- **Reading outlines.** `RasterSession::outline` returns a document's outline
  as titles, page numbers and levels, resolving explicit and named
  destinations; a damaged outline is a shorter one, never an error, and every
  walk is bounded.
- **Gray output on a gray canvas.** A page wanted as gray starts on a canvas
  of one sample a pixel that neutral fills, strokes and glyphs paint, and
  becomes the RGB canvas at the first other paint. Output is byte-identical.
- **OCR paths.** `--text-layers-only` draws a layered scan as its 1-bit text
  layers alone (lossy, for OCR); `--draft-jpeg` decodes a JPEG drawn at a
  half, a quarter or an eighth of its size at that size (opt-in, not exact);
  `render_channel` renders ahead of its consumer;
  `PageBuffer::render_gray16_into` writes 16-bit gray, deskewed or not, into a
  caller's buffer.
- **GPU pages on CUDA.** `--backend cuda --gpu-pages` (the new `cuda` feature)
  renders qualifying pages whole on a CUDA device, byte-identical to the CPU
  at 8 and 16 bits; `PDF_RASTER_CUDA_DEVICE` (`SessionConfig::cuda_device`)
  chooses the device. Tested on an RTX 5070 and an RTX 2080 SUPER under Linux;
  A100, H100, several CUDA devices at once and CUDA under Windows are
  untested. On every GPU API, a page past the device's binding limit or memory
  renders on the device in bands, and a page larger than one `--band-mib` band
  is offered to the device whole.
- **Decoders.** Subsampled JPEGs decode exactly as the reference decoder's
  accurate integer decode; a lossy JPEG 2000 image decodes to the same samples
  on every CPU and in every build; a `DCTDecode` image honours `/DecodeParms
  /ColorTransform`; damaged sequential JPEGs resume at the next restart
  marker.
- **Colour.** Every ICC conversion (ICCBased sources, RGB and gray output
  profiles, soft proofs, table-based group spaces) runs in the project's own
  evaluators, so colour-managed output is the same bytes from every build and
  CPU: of 262 colour-managed renders, 125 differed between a baseline and a
  `target-cpu=native` build, and none now do.
- **CLI.** `--threads 0` (the default) starts one render thread per physical
  core; path arguments need not be UTF-8; PNG files are 26.0 to 45.4 % smaller
  at 300 dpi (deflate level 2); `--deskew` takes a gray output profile as gray
  output.
- **Builds.** A default build targets the architecture's baseline and picks
  its AVX2, AVX-512 and NEON kernels at run time; `RUSTFLAGS="-C
  target-cpu=native"` opts in to a host-tied build. Release archives carry
  `LICENSE` and `THIRD-PARTY-NOTICES`.

Some pixels change (subsampled JPEGs, lossy JPEG 2000 on some hosts, output under an output profile, round caps and joins). The full list, with measurements and API changes, is in [ROADMAP.md](ROADMAP.md) under "Current status" ("Released in v2.6.0").

## What's new in v2.4.0

v2.4.1 fixes a hairline that, on rare slopes, painted one pixel past its
end, so a clip masked it differently from the unclipped stroke; it is
otherwise v2.4.0.

**Input conversions under the rendering intent, a wide working space, soft
proofing, transparency groups in their own colour space, OCR preparation of
scans, and a Vulkan page raster that renders every fixture page; the API
changes in several places.** `release_gpu_decoders` is renamed
`release_gpu_thread_state`, `deskew::apply` takes a backend policy and
returns the skew, and the `gpu-jpeg-huffman` feature is removed; the full
list is in [ROADMAP.md](ROADMAP.md). Defaults stay on the CPU: every GPU
path is opt-in.

- **Colour.** Input ICC conversions run under each object's rendering
  intent, with black-point compensation as the document asks (always
  under the perceptual and saturation intents), and agree
  with an independent colour engine to its precision. Under `--output-profile`, pages
  composite in a wide (ROMM-primaries) working space at 16 bits
  (`--working-space`); `--proof` shows a page as the press its
  `/OutputIntents` names prints it. CMYK output applies `BG`/`UCR`,
  converts ICC CMYK of another press and paints Indexed images' ink.
- **Transparency groups** composite in the colour space they declare;
  overprint under blend modes follows ISO 32000-1 §11.7.4.3.
- **Scans.** `--deskew` declines pages without a confident angle;
  `--clean-borders`, `--clean-background` and `--threshold fixed|sauvola`
  prepare scans for OCR; comic input, camera stages and deskew work at
  `--depth 16`; PNG and JPEG record the resolution, and `--mono --png`
  writes 1-bit PNG.
- **GPU (opt-in).** `--gpu-pages` computes exact-area coverage on the device
  and draws text, images, forms, path clips and soft masks, byte-identical to
  `--backend cpu`. GPU devices close with their last session. A CUDA context
  that cannot start names the cause; GPUs below the CUDA toolkit's oldest
  architecture are refused; `CUDA_ARCH` defaults to `sm_75`.
- **Fixes.** Clips take effect after the paint that ends their path; folded
  patches, sub-pixel images, words split across strings, installed fonts by
  name, Link borders, `/MaxLen`, deep forms, JPEG 2000 matte and truncation;
  the parser reads more damaged files. Glyphs too large for a bitmap fill
  as outlines; two fuzz findings in fonts are fixed, and six new fuzz
  targets cover the JPEG and JPEG 2000 decoders, comic input, ICC profiles
  and the camera stages.

## What's new in v2.3.0

**Exact-area antialiasing, large-format pages, 16 bits per sample, output
ICC profiles and CMYK output; the API breaks.** `RenderedPage::pixels` is a
`Pixels` enum (read 8-bit pages with `page.pixels.as_u8()`), the pixel caps
are replaced by a byte budget, and the image writers of `rasterrocket-encode`
take rows; the full list is in [ROADMAP.md](ROADMAP.md).

- **Antialiasing.** Fills, clips, strokes and glyphs take exact-area
  coverage from one integer rasteriser (`raster::coverage`, 1/256 px), in
  place of 4 × 4 supersampling; the device AA fill and the `gpu-aa` feature
  are removed, and `--gpu-pages` composites the CPU's coverage. (Since
  v2.4.0, GPU pages compute the same exact-area coverage on the device.)
- **Large pages.** A page byte budget (`--max-page-mib`,
  `max_page_bytes`, default 1.8 GB) replaces the pixel caps; larger pages
  render in bands (`render_page_bands`, `--band-mib`) and are written as
  they render, TIFF as BigTIFF past 4 GiB; `--print` picks each page's
  resolution from its size.
- **16 bits per sample.** `--depth 16` / `RasterOptions::depth` renders and
  writes 16-bit PNG, PPM/PGM, TIFF and CUPS print spools, overprint
  included (GDI prints 8-bit bitmaps, so Windows `--print` refuses it).
- **Output profiles.** `--output-profile`, `--intent` and `--bpc` /
  `SessionConfig::output_profile` convert each page to an RGB, gray or CMYK
  ICC profile, embedded in PNG, TIFF, JPEG and the CUPS print spool
  (Windows `--print` sends sRGB bitmaps and refuses it);
  `--preserve-black` keeps K-only black K-only between two CMYK presses.
- **CMYK output.** `--cmyk` and `--jpegcmyk` / `ColorModel::Cmyk` write
  CMYK TIFF (8 or 16 bits) and Adobe CMYK JPEG; process colours keep their
  values, others separate through a CMYK profile or the ISO 32000-2 device
  conversion.
- **Text census.** `PageDiagnostics::glyphs` (`GlyphCounts`) counts the
  glyphs shown by rendering mode, and `has_visible_text()` tells native
  text from a scan with an invisible OCR layer.
- **Fixes.** JPEG decodes with an accurate IDCT and YCbCr rounding;
  the vendored shaper, font, JBIG2, CCITT and JPEG 2000 forks take upstream
  fixes; shading and Gouraud mesh edge fixes.

## What's new in v2.2.0

**Page boxes, rotation, transparent output, more comic formats, whole pages
on a Vulkan GPU; additive API.** The one signature change is
`RasterSession::image_cache` (`cache` feature), which returns the
backend-neutral cache. The full list is in
[ROADMAP.md](ROADMAP.md#release-history).

- **Page geometry.** `--box media|crop|bleed|trim|art` /
  `page_box` selects the boundary box rendered (default `crop`), and
  `--rotate DEG` / `rotation` turns every page by a multiple of 90° on top
  of its `/Rotate`.
- **Transparent output.** `--transparent` (`--transp`) /
  `transparent_background` renders over a transparent backdrop: RGBA PNG or
  TIFF, straight alpha.
- **Comic archives.** `.cbr` (RAR 1.3 to 7) archives, JPEG XL and AVIF page
  images, and every page of a multi-page TIFF entry. The entries'
  decompressed total is bounded (`ComicOptions::max_archive_bytes`,
  `--max-archive-mib`, default 4 GiB) beside the per-entry cap.
- **JPEG.** Arithmetic-coded (SOF9, SOF10) and multi-scan sequential JPEGs
  decode, through a local fork of `zune-jpeg`; common producer faults are
  repaired, and scan data that ends early is drawn from what decodes and
  reported `partial`.
- **Overprint** now covers Separation and DeviceN images and shadings,
  tiling-pattern cells, `ICCBased` CMYK colours and transfer functions; only
  a transparency group as a whole is not simulated.
- **GPU.** `--gpu-pages` / `SessionConfig::gpu_pages` renders pages made of
  solid fills and strokes whole on a Vulkan GPU beside the CPU workers,
  byte-identical to the CPU (`vulkan` build). (Since v2.4.0, GPU pages also
  take text, images, forms, annotation appearances, path clips and soft
  masks.) The image cache and the ICC
  CMYK conversion run on Vulkan as well as CUDA, the latter byte-identical
  to the CPU; the device ICC threshold is 128 000 px
  (`PDF_RASTER_ICC_CLUT_THRESHOLD`). `auto` renders
  on the CPU unless a GPU kernel is enabled by its threshold.
- **Library.** `PageBuffer` renders into buffers the caller owns and reuses;
  `open_session_from_shared` and `open_session_from_reader` open a document
  from shared bytes or any `Read`; `read_into_memory` copies a file instead
  of mapping it; `RasterSession::unsupported_features` and
  `PageDiagnostics::unsupported_features` list the features the renderer
  ignores (JavaScript, XFA, portable collections, 3D and multimedia
  annotations).
- **Fax.** A page longer than B4 is sent as A4-length pieces.
- **Windows** builds and is tested in CI, on GitHub's Windows runner only.

## What's new in v2.1.0

**Output to printers and fax machines, overprint, shaped text for
substituted fonts; no API break.** The full list is in
[ROADMAP.md](ROADMAP.md#release-history).

- **JPEG and TIFF output.** `--jpeg` / `--jpegopt`, and
  `--tiff` with `--tiffcompression none|packbits|lzw|deflate|g3|g3-2d|g4`.
- **Printing and fax.** `--print` (with `--printer`, `--copies`, `--duplex`;
  `--list-printers` lists the queues) hands the pages to CUPS; `--fax`
  writes a TIFF Class F document and `--fax-to` sends it.
- **Overprint simulation.** `--overprint` / `RasterOptions::overprint`
  paints overprinting graphics on process and spot inks (default off).
- **Text shaping.** Arabic, Devanagari and other complex scripts drawn with
  a substitute face are shaped; the bundled fallbacks cover more scripts.
- **HTJ2K** images decode, and **Vulkan runs on macOS** through MoltenVK
  (tested on an A18 Pro; untested on M-series Macs).
- **Faster and bounded.** An image shared by several pages decodes once per
  session; deep clips, synthetic-bold text and curve flattening are faster;
  tint transforms, Type 4 functions and JBIG2 decoding have work budgets,
  and a refused page-sized allocation fails the page instead of the
  process.
- **CLI:** INPUT `-` reads the PDF from standard input.

## What's new in v2.0.0

**More of the PDF is drawn, and drawn as specified; the public API breaks
once.** The full list, with migration notes, is in
[ROADMAP.md](ROADMAP.md#release-history).

- **Encrypted PDFs decrypt in process.** Standard security handler, RC4 and
  AES-128/256, revisions 2–6, behind a default-deny gate:
  `RasterOptions::decrypt_authorized` / `SessionConfig::decrypt_authorized`,
  and on the CLI an interactive confirmation or `--decrypt-owned`.
  `--password` (`--upw`, `--opw`) supplies a password.
- **Layers, annotations and forms.** Optional content (layers) follows the
  document's configuration for a render purpose (`RenderPurpose::View` or
  `Print`, `--purpose`); annotations honour their flags, and markup
  annotations and form fields without appearance streams are drawn from their
  dictionaries; `--hide-annotations` / `annotations = false` leave them out.
  A dynamic XFA form is reported as `FormType::XfaFull`.
- **Fonts.** Non-embedded fonts are drawn with substitutes of their class
  (bundled base-14 faces, installed CJK, Arabic and Thai faces, predefined
  CJK CMaps, vertical writing), and a character the substitute lacks with
  any installed face that covers it, else with the Noto fallback faces of the
  default `bundled-fonts` feature. `RROCKET_FONT_DIR`,
  `SessionConfig::font_dirs` / `RasterOptions::font_dirs` add font
  directories and `--no-system-fonts` / `system_fonts = false` leave the
  system ones out; TrueType programs that need hinting are grid-fitted;
  CID-keyed Type 1 fonts render.
- **Colour and transparency.** DeviceCMYK through a process-ink model,
  ICCBased, CalGray/CalRGB, Lab, Default colour spaces, transfer functions,
  soft masks, shading and tiling patterns, non-isolated and knockout groups,
  and a page that blends painted as an isolated page group.
- **Page geometry, regions, per-axis resolution, cancellation.**
  `RasterSession::page_geometry`, `RenderParams` with a `RenderRegion` and a
  `CancelToken`, `RenderParams::new_xy` for separate horizontal and vertical
  scales, `RasterOptions::cancel` for the batch entry points, and
  `render_page_gray` for one grayscale page of a session; `/UserUnit`
  scales the content as well as the bitmap. On the CLI `--rx`/`--ry`,
  `-x`/`-y`/`-W`/`-H`, `--scale-to*`, `--aa`, `--aaVector` and
  `--hide-annotations` take effect.
- **Damaged and hostile input.** Broken cross-reference tables and object
  streams are recovered; a content stream or image whose data ends early is
  drawn from what decoded and reported (`partial` in `PageDiagnostics`); an
  image whose decoded samples would exceed 1 GiB is refused before
  allocation; graphics-state nesting, mesh shadings, dash patterns, `CMap`
  streams, Type 3 glyph procedures and JPEG 2000 headers are bounded (see
  [Size limits](docs/cli-reference.md#size-limits)).
- **API breaks.** Public structs and enums are `#[non_exhaustive]`: build
  options with `RasterOptions::new(dpi)` / `::default()` and assign fields,
  and match errors with a catch-all arm. `rasterrocket::session` is removed
  (its functions stay at the crate root), and the internal crates expose
  only what other crates use. `BackendPolicy`'s `FromStr` error is
  `ParseBackendPolicyError`; `pdf::OpenOptions` is built with
  `OpenOptions::new(decrypt_authorized, password)`; `InterpError` lost
  `MissingResource` and `PageBudget`; `open_comic` returns the lazy
  `ComicPages` iterator, so memory no longer grows with the page count;
  `rasterrocket-color` renames `splash_floor` / `splash_ceil` /
  `splash_round` to `floor_i32` / `ceil_i32` / `round_half_up_i32` and drops
  `Rgba8`.
  `RenderedPage::effective_dpi` is removed: `RenderedPage::dpi` is pixels
  per physical inch, `/UserUnit` included, and is the value to give an OCR
  engine.
- **CLI.** `--singlefile` writes `<prefix>.<ext>` with no page number;
  `--jpeg`, `--jpegcmyk` and `--tiff` are refused at startup, before the
  document is opened; an existing `--ram-path` is refused rather than deleted on
  exit, and the RAM directory is removed after a failed run too; errors print
  their cause chain. The flags `--overprint`, `--thinlinemode` and
  `--jpegopt`, which did nothing, are removed. (Since v2.1.0,
  `--jpeg` with `--jpegopt`, `--tiff`, the fax output,
  printing through CUPS (`--print`) and `--overprint` are implemented; see the
  [CLI reference](docs/cli-reference.md) and
  [ROADMAP.md](ROADMAP.md#v210-november-2026).)

## What's new in v1.5.0

**Pages that rendered wrong now render right, and fonts are rasterised in-crate.** One
behaviour change for library users (first item); otherwise no API change.

- **A broken image no longer costs its page.** An image that cannot be
  decoded or drawn used to fail its whole page. Now the image is skipped, the
  rest of the page renders, a warning names the page and image, and the
  failure is listed in the new `PageDiagnostics::image_failures`.
  - **Library callers that only check for `Err`** now receive these pages as
    `Ok` with the image missing. Set `RasterOptions::strict` (or
    `SessionConfig::strict`) to keep the old behaviour, or read
    `image_failures`.
  - **CLI:** `rrocket` writes such pages and exits 0, with the warning on
    stderr; `--strict` fails the page and exits 1, as before.
- **Layered scans render correctly.** Scanned books that store a colour
  picture plus a black-and-white text layer came out washed grey, inverted,
  black or blank: a JBIG2 or CCITT layer's `/Decode [1 0]` was ignored, Group 4
  CCITT streams declaring `EncodedByteAlign` stopped after their first row,
  and a high-resolution text mask was resampled down to the colour layer's
  resolution, breaking glyphs. All three are fixed; masks are now sampled at
  their own resolution, which also makes masked JPEG 2000 pages decode about
  3× faster at 150 dpi.
- **Missing content restored.**
  - Images compressed with LZW, RunLength, ASCII85 or ASCIIHex (as image tools
    and older scanners write them) were dropped as "unsupported filter".
  - Transparency groups placed away from the page origin, and isolated
    groups, were shifted or not drawn.
  - CMYK gradients and gradients whose `/Function` is an array were wrong or
    missing.
  - "œ", "’", bullets and the rest of WinAnsi 0x80–0x9F drew as boxes in
    TrueType text.
  - An inline image whose `/CS` names a page `ColorSpace` resource decoded as
    gray.
- **Line widths follow the resolution.** Strokes were the same pixel width at
  every dpi; they now scale with the page, dashes included.
- **Cleaner edges.** Images clipped by a path are antialiased along the clip
  edge, a shape's top edge no longer loses a quarter of its coverage, and
  axis-aligned rectangles fill whole pixels.
- **In-crate font rasteriser.** Fonts (TrueType, OpenType, CFF, CID-keyed CFF,
  Type 1) are parsed by local forks of `read-fonts` / `skrifa` and rasterised
  in-crate, unhinted, so text renders the same on every platform; the
  `bundled` feature is gone. Text is slightly lighter;
  a glyph-by-glyph check of 16 238 embedded font programs found nothing
  lost.
- **Hostile-PDF hardening.** The parser now inherits the workspace lints;
  doing so found four inputs that could crash or abort the process (deep
  nesting, malformed xref widths, truncated xref tables, overflowing xref
  fields) and non-finite numbers, all fixed with regression tests. Comic JPEG
  pages are size-checked before decoding.
- **Camera-captured pages** — opt-in cleanup in the new
  `rasterrocket-camera` crate: crop, perspective rectify, spread split and an
  experimental dewarp, on any 8-bit grayscale buffer. Every stage is off by
  default and leaves a page unchanged when it is not confident. The crate
  depends on `std` alone, is single-threaded and never panics on input.
  `rrocket` exposes it as `--crop`, `--rectify`, `--split-spreads` and
  `--dewarp`; the `rasterrocket` API is unchanged.
- **GPU and device selection.**
  - `--vulkan-device <index|name>` (or `PDF_RASTER_VULKAN_DEVICE`) picks the
    Vulkan device; equally ranked devices are chosen by memory, then PCI
    address, not enumeration order.
  - `PDF_RASTER_CUDA_DEVICE=<ordinal|name>` picks the CUDA device of
    `--backend cuda` (ICC transforms, the image cache and its blit) in the
    same syntax; the nvJPEG/nvJPEG2000 decoders and NPP deskew stay on
    device 0.
  - VA-API probes `/dev/dri/renderD*` for a JPEG-capable node instead of
    assuming `renderD128`, and lists every node when none works.
  - CUDA work runs on per-thread streams, and page and coverage downloads go
    through pinned staging (device-to-host copy time 266 → 46 ms on a 60-page
    scan).
- **CPU paths.** Short AA spans composite as one masked AVX-512 block (1.3–2.8×
  for 2–31 px); the NEON CMYK and rotate tiers deinterleave in registers.

## What's new in v1.4.1

**Lost pages and negative images.** No API change.

- **Pages that were dropped now render.** CMYK JPEGs stored as YCCK, and
  images whose `/Filter` is an indirect reference, failed to decode and took
  their whole page with them. Both decode now.
- **CMYK JPEGs are no longer negatives.** They were always inverted. Now the
  samples are read as ink and the PDF's `/Decode` array is applied, as the
  spec requires.
- **JPEG 2000 decodes in pure Rust.** JPEG 2000 is decoded by a local fork of
  `hayro-jpeg2000`, which removes the last C parser of untrusted image data from
  the default build. Images are decoded at the size they are drawn.
- **CCITT fax images** honour `/Columns` and `/EncodedByteAlign`.
- **Dependencies** brought current, with fewer of them.

## What's new in v1.4.0

**Fidelity release.** No API change. 26 commits, most of them fixing pages
that rendered visibly wrong.

- **Clips are honoured everywhere.** Antialiased fills under a
  non-rectangular clip painted the clip's full width on each row (a 10 × 10
  square inside a diamond clip covered 929 pixels instead of 100). Images
  ignored the clip entirely, so ClearScan pages whose black background image
  is clipped to the margins rendered 64–77% black. Both now match the
  reference.
- **Separation images render the right way round.** The tint transform was
  never evaluated, so `[/Separation /Black …]` images came out as their
  negative.
- **GPU fills are byte-identical to the CPU.** `--backend cuda` and
  `--backend vulkan` used different coverage maths and drifted on fill edges.
  The device now evaluates the CPU rasteriser's own scanline table, so the
  output matches the CPU byte for byte. The path ships dormant because it was
  slower than the CPU at every size measured. `PDF_RASTER_AA_FILL_THRESHOLD=0`
  enabled it. (The device AA fill and the variable were removed in v2.3.0.)
- **Performance.** VBMI/AVX-512 rewrites of four CPU hot paths (AA gamma map
  n=2500: 924 → 12 ns), and dormant-path GPU JPEG Phase 2 convergence from
  thousands of host passes to a handful.
- **Known issue (fixed in v1.4.1).** CMYK JPEGs stored as YCCK, and images
  whose `/Filter` is an indirect reference, failed to decode, and the whole
  page was dropped (7 of 601 pages on one test book).

## What's new in v1.3.0

**Correctness release.** No API change — 59 commits of rendering fixes,
hardening, and dependency currency.

- **The device-resident image cache produced wrong pixels.** With the `cache`
  feature built and CUDA selected, every image-bearing page diverged from the
  CPU render — 39.7% of bytes on one test page, deltas up to the full 255. The
  feature is opt-in and off by default, which is how it survived a release: the
  benchmarks compared cache-on against cache-on, and the kernel parity test
  checks the blit kernel in isolation, where it passes. Three defects were
  behind it — the CPU sampler's axis-aligned fast path snapped its per-row
  sampling origin to the image edge, the blit kernel inverse-mapped through its
  own `f32` copy of the CTM, and the page buffer was composited once at end of
  page so content drawn *after* an image ended up underneath it. Both paths now
  sample through one shared fixed-point grid and composite per image, with an
  end-to-end parity test guarding it.
- **GPU and parser hardening.** JPEG Phase 2 GPU sync rewritten as re-decode
  propagation (the previous scheme was unsound for multi-component streams);
  JPEG walkers hardened against truncation, restarts, and hostile symbols; the
  even-odd coverage fold and tile-fill edge-coverage integral corrected; mono
  glyph blitting fixed on clipped, short, and aarch64 inputs; TIFF predictor 2
  implemented, with out-of-cap predictor params now failing loudly.
- **Performance.** Vector interleave in `aa_coverage_span` (n=1024: 197 → 10.3
  ns), 15-bit fixed-point luma plus an SSE4.1 tier for `rgb_to_gray`, per-row
  PNG predictor dispatch, clean-run splicing in JPEG byte-unstuffing, adaptive
  PNG row-filter selection, and no more zero-filled GPU buffers uploaded over
  PCIe.
- **Dependencies.** `flate2` 1.1.10, `libdeflater` 1.26.0, `moxcms` 0.9.1,
  `log` 0.4.34, `clap` 4.6.7.

## What's new in v1.2.0

**Comic / scan archives as a first-class input.** Books sometimes ship as a
`.cbz`/`.cb7`/`.cbt` archive of page images rather than a PDF. The new
`rasterrocket-comic` crate turns such an archive into the same grayscale
`RenderedPage` stream a PDF produces, so it flows into Tesseract / GCV
unchanged, and `rrocket` accepts these archives as input directly.

- **`rasterrocket-comic`** — `open_comic(path, &ComicOptions)` reads a `.cbz`
  (ZIP), `.cb7` (7-Zip), or `.cbt` (TAR) archive, decodes its JPEG/PNG/WebP/TIFF
  pages (sniffed by magic bytes, ordered by a numeric-aware natural sort), and
  yields grayscale `RenderedPage`s. Unsupported entries are skipped with a
  warning. `.cbr` (RAR) is intentionally unsupported — RAR is proprietary with
  no permissively-licensed Rust decoder — and returns a clear convert-to-`.cbz`
  message instead of failing obscurely. (Since v2.2.0 `.cbr` is read; see below.)
- **PDF inside an archive.** If an archive holds a single PDF instead of loose
  images, it is rendered via the PDF path; an archive with images *and* a PDF
  renders the images (the PDF is ignored with a warning); an archive with no
  images and several PDFs is a clear "ambiguous" error rather than a silent
  guess.
- **`rasterrocket::raster_pdf_from_bytes`** — renders a PDF held in memory (no
  temp file), mirroring `raster_pdf`. Useful on its own for any in-memory PDF,
  and the mechanism behind PDF-in-archive support.
- **`rrocket book.cbz out`** — comic archives reuse the exact same output
  encoder and page selector as the PDF path, so `--gray`, `--mono`, the output
  format, `--first-page`/`--last-page`, and `--odd`/`--even`/`--singlefile` all
  behave identically across input types.

The new archive and image-decode paths parse untrusted input and are hardened
against decompression bombs (a per-entry decompressed-size cap) and decode bombs
(image dimensions are validated before the codec allocates its pixel buffer).
No change to the existing PDF render path; the API is purely additive.

## What's new in v1.1.1

**Hotfix: rotated pages no longer render horizontally mirrored.** Every
page with `/Rotate` 90, 180, or 270 was mirrored left-to-right (only
`/Rotate 0` rendered correctly). The bug was silent — a mirrored scan
still looks clean and full-length, so downstream OCR produced reversed,
unusable text that slipped past word-count checks. Two-up fax scans, a
common `/Rotate 90` layout, were hit hardest.

- The page-`/Rotate` transform (`build_initial_ctm`) composed the
  rotation with the deferred device Y-flip incorrectly for all three
  non-zero rotations. The matrices are corrected and verified against two
  independent reference renderers; unrotated pages are unchanged.
- Added end-to-end corner-mapping tests for all four rotations so a
  future sign error fails a test instead of shipping a mirror.
- Review-pass hardening: a non-spec `/Rotate` value now fails loudly in
  debug and renders upright in release; removed a `f64→f32→f64` scale
  round-trip that left the CTM minutely inconsistent with the pixel
  extent; dropped the dead `--cropbox` CLI flag.

No public API changes.

## What's new in v1.1.0

**Google Cloud Vision input optimization.** First public API addition
since 1.0. A new in-process path produces an upload-ready, size-fitted
grayscale JPEG for a text extraction → rasterrocket → GCV pipeline — no
external `image` crate, no network guesswork, so the only bottleneck
left is GCV's own round-trip.

- **`encode::jpeg_gray`** — a baseline 8-bit grayscale JPEG codec
  (`rasterrocket-encode`). Removes the dependency every cloud-OCR
  integrator previously had to add by hand.
- **`rasterrocket::encode_for_gcv` + `GcvBudget` / `GcvImage` /
  `GcvError`** — deterministically fits a `RenderedPage` to GCV's
  *binding* limit (10 MB of base64 in the `images:annotate` request, not
  the 20 MB file limit): step quality down, then aspect-preserving
  downscale only if needed (never below GCV's ~1024 px OCR floor, never
  over the 75 MP cap), else `Unfittable` — never an over-budget payload.
  `GcvImage` gives you raw `jpeg` bytes plus `to_base64()`.

```rust
use std::path::Path;
use rasterrocket::{RasterOptions, raster_pdf, encode_for_gcv, GcvBudget};

let opts = RasterOptions::default(); // deskew off: GCV deskews internally
let budget = GcvBudget::default(); // 10 MB base64 ceiling baked in

for (page_num, result) in raster_pdf(Path::new("scan.pdf"), &opts) {
    let img = encode_for_gcv(&result?, &budget)?;
    let _b64 = img.to_base64(); // drop into the GCV annotate request body
}
```

Pure in-RAM, no intermediate files; rasterrocket renders pixels and
hands back a correctly-sized payload — it is not a GCV API client (no
HTTP/auth/batching in-tree). See the
[LLM Vision OCR Integration](https://github.com/pthomasfournet/rasterrocket/wiki/LLM-Vision-OCR-Integration) wiki.
No behavioural change to the existing render path; the API is purely
additive.

## What's new in v1.0.3

**v1.0.2 remediation + hardening.** A broad external corpus exposed
silent rendering loss after v1.0.2 — blank or partially-blank pages on
input variants the curated suite did not cover. Every root cause is
fixed and the codebase hardened per-commit; a 238-PDF exhaustive corpus
is now 100% legible (zero silent loss, zero crash) measured by OCR
against an independent reference renderer. No public API changes. See
[ROADMAP.md](ROADMAP.md#release-history) for the full breakdown
(NF-1…NF-12 silent-loss roots, the per-commit hardening pass, DoS caps,
and the page/annotation JavaScript-disclosure work).

## What's new in v1.0.0

- **Spec-correct simple-font text.** The `Widths`-array lookup now prevails over the font program's own metrics for all embedded and non-embedded simple fonts, per PDF §9.2.4. Academic and English-language PDFs show the largest improvement: average RMSE against pdftoppm dropped 17–19 points on corpus-05 and corpus-14.
- **Vulkan compute backend.** `--features vulkan` or `--backend vulkan` runs the GPU kernels on any Vulkan 1.3+ device — NVIDIA, AMD, Intel, or Apple via `MoltenVK`. Runs on an RTX 5070, an AMD integrated GPU (RADV) and, under Windows, an RTX 2080 SUPER and an Intel UHD 630; select one with `--vulkan-device`. (The AA-fill and parallel-Huffman JPEG kernels it shipped with have since been removed; `auto` now renders on the CPU.)
- **Process-static GPU init.** The CUDA and Vulkan contexts are initialised once per process (not once per `open_session`). Short-lived multi-document pipelines no longer pay ~240 ms per document. Changed in v2.4.0: sessions open at the same time share one Vulkan device and one CUDA context, the last of them to drop destroys it, and a later session builds it again; a `DeviceHold` keeps them open across sessions.
- **`PDF_RASTER_BACKEND` env var.** Switch backends at runtime without recompiling. Valid values: `auto`, `cpu`, `cuda`, `vaapi`, `vulkan`, `d3d12`. The CLI `--backend` flag takes precedence.
- **Parallel-Huffman JPEG.** GPU-accelerated Huffman decode (`gpu-jpeg-huffman` feature), dormant by default. Removed in v2.4.0: it lost to the multi-threaded CPU decoder on every measured workload.
- **`RasterOptions::default()`** — `dpi = 300`, `first_page = 1`, `last_page = u32::MAX`, `deskew = false`, `pages = None`. (Since v2.0.0 the struct is `#[non_exhaustive]`, so `..RasterOptions::default()` does not compile outside the crate: start from `RasterOptions::new(dpi)` or `default()` and assign fields.)
- **`PageSet`** — render a sparse subset of pages without visiting intermediate ones.

```rust
use std::path::Path;
use rasterrocket::{RasterOptions, raster_pdf};

let opts = RasterOptions::new(300.0);

for (page_num, result) in raster_pdf(Path::new("scan.pdf"), &opts) {
    let page = result?;
    // page.pixels.as_u8() — 8-bit greyscale, width × height, top-to-bottom
    // page.dpi — pixels per physical inch; pass it to your OCR engine
    // See the OCR Integration wiki for Tesseract and ocrs, and the LLM Vision wiki for cloud OCR.
}
```

## Documentation

| Document | Contents |
|---|---|
| [Getting Started](docs/getting-started.md) | Installation, quickstart, Tesseract integration, DPI guidance, error handling, security |
| Platform guides: [Linux](docs/platforms/linux.md), [macOS](docs/platforms/macos.md), [BSD and Windows](docs/platforms/other.md) | Installing, fonts, RAM output, GPU support and known gaps on each operating system |
| [API Reference](docs/api-reference.md) | Full signatures for `raster_pdf`, `raster_pdf_from_bytes`, `render_channel`, `RasterOptions`, `RenderedPage`, `RasterError`, `PageDiagnostics`, `rasterrocket-comic`'s `open_comic`, `rasterrocket-camera`, feature flags, GPU dispatch thresholds |
| [CLI Reference](docs/cli-reference.md) | All `rrocket` command-line flags, output format matrix, size limits, examples, pixel-diff comparison |
| [Benchmarks](https://github.com/pthomasfournet/rasterrocket/wiki/Benchmarks) | Current results (CPU defaults, GPU start-up, `--gpu-pages`), dated historical tables, reproduction steps |
| [OCR Integration](https://github.com/pthomasfournet/rasterrocket/wiki/OCR-Integration) | Tesseract (`leptess`) and ocrs — instance reuse, raw-pixel input, DPI wiring, multi-threaded examples, preparing scans |
| [LLM Vision OCR Integration](https://github.com/pthomasfournet/rasterrocket/wiki/LLM-Vision-OCR-Integration) | Google Cloud Vision, OpenAI and Mistral — encoding helper, Rust and Python examples |

## Crates

| Crate | What you get |
|---|---|
| `rasterrocket` | Library — `raster_pdf`, `raster_pdf_from_bytes`, `render_channel`, `RasterOptions`, `RenderedPage`; `pdf_to_image_pdf` (a PDF as a PDF of page images with its outline), `RasterSession::outline` |
| `rasterrocket-comic` | Library — `open_comic` for `.cbz`/`.cb7`/`.cbt`/`.cbr` comic-archive input |
| `rasterrocket-camera` | Library — camera-capture page cleanup measured on 8-bit grayscale and replayed at 8 or 16 bits: crop, rectify, spread split, dewarp; OCR preparation of scans: background normalisation, Sauvola binarisation, border cleanup; no dependencies |
| `rasterrocket-cli` | `rrocket` binary — renders pages to PPM/PGM/PBM/PNG/JPEG/TIFF files, or to one PDF of page images with the document's outline (`--pdf`), with flags for resolution, page range, scaling and output format; also reads comic archives; prepares scans for OCR (`--deskew`, `--clean-borders`, `--clean-background`, `--threshold sauvola`) |

All four are built from this repository. Nothing here is maintained on
crates.io (see the note at the top).

## Hardware compatibility

### Tested hardware

Current results in these docs come from the machines below (benchmark
records from 2026-05 to 2026-07 also name the i7-8700K + RTX 2080 SUPER
machine, which is back in service since 2026-11).
Code for other hardware is written and built, but a target not listed here
is **untested**: it is expected to work, nothing more.

| Hardware | What runs on it |
|---|---|
| AMD Ryzen 9 9900X3D (Zen 5, AVX-512), Linux x86-64 (until 2026-11-18; the machine now runs Windows 11) | everything: the test suites, the AVX-512, AVX2 and scalar tiers, the benchmarks |
| NVIDIA RTX 5070 (Blackwell, `sm_120`), same machine | CUDA 13 (nvJPEG, nvJPEG2000, ICC lookup table, NPP deskew, image cache, `--gpu-pages`) and Vulkan |
| AMD Raphael iGPU (the 9900X3D's), same machine | Vulkan through RADV; VA-API JPEG decode (VCN 4.0, Mesa radeonsi) |
| llvmpipe (Mesa's CPU Vulkan driver), on both Linux machines | Vulkan, including `--gpu-pages` |
| Intel Core i7-8700K (Coffee Lake, AVX2, no AVX-512), Linux x86-64 | the AVX2 and SSE tiers, the fixture byte comparisons and timings |
| NVIDIA RTX 2080 SUPER (Turing, `sm_75`), Linux, driver 570 for the runs in this row (the machine has had driver 620.70 and CUDA 13.5 since 2026-11-18; the only CUDA 13 run recorded on Linux is of the JPEG 2000 device tests with nvJPEG2000 0.12.0, every codestream the checks take byte-identical to the CPU), same machine | Vulkan, including `--gpu-pages`. CUDA only from a build with Ubuntu's nvcc 12.4 (ICC lookup table, nvJPEG and image cache byte-identical to the CPU; NPP deskew within 2 grey levels inside the page; up to 182 at its edge before the edge was recomputed with the CPU kernel, a fix tested on the RTX 5070 only, whose NPP 13.1 gave the same differences; no nvJPEG2000): a CUDA 13 build, the toolkit this project builds with, fails to load its kernels on driver 570 (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`; CUDA 13 needs driver 580 or later). On driver 620.70 with CUDA 13.5 (`sm_75`), the CUDA page device: the GPU crate's CUDA page suite and `gpu_page_render_parity` under `RR_GPU_PAGE_POLICY=cuda`, byte-identical to the CPU at 8 and 16 bits |
| NVIDIA RTX 2080 SUPER, Windows, driver 621.24, same machine | CUDA 13.5 with the VS 2026 Build Tools (nvJPEG, nvJPEG2000 0.12.0, ICC lookup table, NPP deskew, image cache): the GPU suites, and every fixture page under `--backend cuda` byte-identical to the CPU but for nvJPEG2000's JPEG 2000 decodes (up to 19 levels; nvJPEG2000 differs on the RTX 5070 too, and the codestreams concerned, under the irreversible 9-7 wavelet, now decode on the CPU; that fix is verified on the RTX 5070 only) and `--deskew` (within 1 level). Vulkan from a build with the LunarG SDK 1.4.363.1: the GPU-page, image-cache and ICC suites, and every fixture page under `--backend vulkan`, `--gpu-pages` and `--gpu-devices all` byte-identical to the CPU at 8 and 16 bits. See [BSD and Windows](docs/platforms/other.md#windows) |
| NVIDIA RTX 5070, AMD Radeon iGPU (the 9900X3D's) and WARP 1.0.22, Windows 11, on the 9900X3D machine | Direct3D 12 (`--backend d3d12`): the GPU crate's D3D12 tests and the ICC, image-cache and GPU-page parity suites on all three, and every fixture page (corpus-01 to 11, 8 and 16 bits, RGB and gray, 12 096 per variant) byte-identical to `--backend cpu` under `--backend d3d12`, with and without `--gpu-pages`, on the RTX 5070 and on the Radeon, and under `--gpu-pages --gpu-devices all` with both; WARP ran corpus-01 only. The D3D12 tests and the parity suites also ran under the debug layer on WARP and the RTX 5070, without a validation error |
| Intel UHD 630 (the i7-8700K's), Windows, driver 31.0.101.2141 (Vulkan 1.3.215) | Vulkan: the GPU crate's Vulkan tests and the GPU-page, image-cache, ICC and teardown suites on it, and every fixture page under `--backend vulkan`, `--gpu-pages` and `--gpu-devices all` (with the RTX 2080 SUPER) byte-identical to the CPU at 8 and 16 bits; it has `shaderInt64`, so it takes the paths kernel. Its `maxStorageBufferRange` is 1 GiB, which bounds the device page of a band (3 bytes a pixel at 8 bits, 6 at 16, gray included, each row rounded up to whole words); a taller page renders on the device in bands. The TDR gate ran on its largest pages, `corpus-09` at 950 dpi (1.0 GB at three samples a pixel) and `corpus-06` / `corpus-02` at 1200 dpi in 16 bits (0.8 GB), before the device stored whole-word pixels; the packed rows the device writes now are the same size as then, not rerun. The 26.20.100.7642 driver it had before reports Vulkan 1.1 and is listed as unusable |
| Apple A18 Pro, 8 GB, macOS 27.2 | NEON tiers, the macOS build and system fonts; Vulkan through MoltenVK 1.4.2, including `--gpu-pages` |
| GitHub Actions runners | x86-64 Linux: the full CPU test suite; arm64 Linux: clippy and the NEON tests; macOS (Apple-silicon virtual machine, no GPU): clippy and the renderer, interpreter, library and font suites; Windows x86-64: clippy and the CPU suites listed in [BSD and Windows](docs/platforms/other.md#windows), and the Direct3D 12 tests, the GPU crate's unit tests and the GPU-page and ICC parity suites on the pinned WARP 1.0.22. No runner has a GPU |
| CUPS on the Linux machine | `--print` through an `everywhere` queue on `ippeveprinter`, a virtual IPP printer |
| Windows 11 Pro (build 26200) on the i7-8700K machine | `--print` through GDI to Microsoft Print to PDF with `--print-file`, A4 and Letter |
| Windows 11 (build 26200), an emulated IPP printer | `--print` by PDF pass-through to `ippeveprinter` behind a queue on the Microsoft IPP Class Driver, from an interactive session; no real printer |

**Untested:**
- **M-series Macs** (M1–M4 and later): no hands-on run; only CI's
  virtualised runner, CPU suites only. MoltenVK has run on the A18 Pro's GPU
  alone.
- **Intel GPUs** (UHD/Iris iGPUs, Arc): Vulkan through ANV and VA-API on the
  Intel media driver are untested, and so are Intel GPUs under Windows other
  than the UHD 630.
- **Intel CPUs other than the i7-8700K**; CI's x86-64 runners also run
  the AVX2 tiers, on a CPU model GitHub does not fix.
- **NVIDIA GPUs other than the RTX 5070 and the RTX 2080 SUPER**: other
  `CUDA_ARCH` targets (see [the table](#picking-cuda_arch-for-your-gpu))
  and datacenter cards (A100, H100); on the RTX 2080 SUPER under Linux, a
  CUDA 13 build beyond the nvJPEG2000 device tests and the CUDA page
  device. `--gpu-pages` on several CUDA devices at once has not run (no
  machine has two NVIDIA GPUs).
- **Windows GPUs:** CUDA on Windows on any GPU but the RTX 2080 SUPER,
  Vulkan on any but it and the UHD 630, and Direct3D 12 on any adapter but
  the RTX 5070, the AMD Radeon iGPU and WARP. **Direct3D 12 has never run on
  an Intel adapter.**
- **aarch64 Linux hardware** other than CI's arm64 runner (Raspberry Pi,
  Graviton, Ampere), and the SVE2 kernels of the AV1 decoder (the A18 Pro
  has no SVE).
- **Intel Macs, FreeBSD, OpenBSD, NetBSD.**
- **Physical printers and fax:** no real printer (duplex back sides, copies)
  and no fax modem, CUPS fax queue or HylaFAX server; `--fax-to` is tested
  only against a stand-in `sendfax` and the `lp` command line it builds.

### Support

**CPU:** x86-64 (AMD and Intel) and `aarch64` (ARM, including Apple silicon). AVX2/AVX-512 on x86-64, selected at run time; NEON on aarch64. The default build targets the architecture's baseline and runs on any CPU of it; `RUSTFLAGS="-C target-cpu=native"` is the opt-in for a binary tied to the build host's CPU, which lets the compiler vectorise the remaining code at the host's vector width. Tested on the hardware above; the platform guides list what each CI leg runs.

**Byte identity across builds.** Output is the same bytes from a baseline build and a `target-cpu=native` build: every colour conversion, output profiles and soft proofs included, is evaluated by the project's own code, in `f64` or in integers, with no floating-point kernel chosen at run time. Across CPUs and operating systems this holds as far as the system maths library returns the same `pow` and `cbrt` results.

**GPU (optional):**
- **NVIDIA via CUDA 13** — nvJPEG2000, ICC CLUT, deskew and the image cache, plus nvJPEG, which is wired but dormant by default because the CPU decoder beats it. With the `cuda` feature, `--backend cuda --gpu-pages` renders pages whole on CUDA devices (one, or several with `--gpu-devices`), from the same Slang kernels as Vulkan compiled through CUDA C++ to PTX, byte-identical to the CPU at 8 and 16 bits; tested on the RTX 5070 and the RTX 2080 SUPER under Linux, untested under Windows and on datacenter GPUs (A100, H100). Under `auto`, nvJPEG2000 is dormant too: its decoder start-up costs more than it saves.  `cudarc` is pinned to the `cuda-13030` driver-API binding, so a CUDA 13.x driver is required. Tested on the RTX 5070; on the RTX 2080 SUPER from an nvcc 12.4 build under Linux and a CUDA 13.5 build under Windows (see [Tested hardware](#tested-hardware)).
- **Cross-vendor via Vulkan compute** — whole-page rendering (`--gpu-pages`) is written for any Vulkan 1.3+ device. The device computes exact-area coverage and renders fills, strokes, text, images, forms, transparency-group forms (isolated or not, at any constant alpha, nested up to four deep, under a page-level soft mask), the sixteen blend modes and the page group of a page that blends, annotation appearances, path clips and soft masks, byte-identical to the CPU at 8 and 16 bits; knockout groups, gray groups and groups of another colour space than the page's, groups nested more than four deep (three on a page that blends), soft masks inside a group or on a page that blends, hairlines under a blend mode, transparent backgrounds, patterns and shadings, Type 3 glyphs that run their CharProc, overprint simulation, pages composited in the wide working space (under an output profile) and pages past the 128 MiB command list stay on the CPU; a page larger than `--band-mib` is offered to the device whole. On the vector and image documents measured, a GPU page usually costs less than a CPU page and a single-threaded run is faster; beside all CPU workers it is level or slower, and it loses on cheap pages such as plain text, so the defaults stay on the CPU. GPU pages are tested on an RTX 5070, an RTX 2080 SUPER, an AMD integrated GPU (RADV), an Intel UHD 630 (under Windows), an A18 Pro's GPU (MoltenVK) and llvmpipe. Untested on Intel GPUs under Linux (ANV), on M-series Macs and on datacenter GPUs. Select a device with `--vulkan-device`, or several with `--gpu-devices` (tested with an RTX 5070 and the RADV iGPU under Linux, and an RTX 2080 SUPER and the UHD 630 under Windows).  The image cache (`cache` feature) and the ICC CMYK lookup table (`gpu-icc`) run under Vulkan too; nvJPEG does not.
- **Windows via Direct3D 12** — `--backend d3d12` (`BackendPolicy::ForceD3d12`, a Windows build with the `d3d12` feature) runs the ICC lookup table, the image cache and `--gpu-pages` on a Direct3D 12 adapter with shader model 6.0 or later, byte-identical to the CPU at 8 and 16 bits; `--d3d12-device` (an index, a name substring, `warp`, or WARP's listed index) picks the adapter, and `--gpu-devices all` takes every hardware adapter, never WARP. Tested on an RTX 5070, an AMD Radeon iGPU and WARP 1.0.22 (see [Tested hardware](#tested-hardware)); untested on Intel adapters. A page whose device buffers pass the 2^27 elements of a view (the 555 930 624-byte page of corpus-04 page 271 at 1200 dpi) renders on the CPU. A device removal (TDR) retires the device and the page renders on the CPU; the timeout itself is the user's to configure. Whole-process time on the RTX 5070 (`--gpu-pages`, 150 dpi, first 64 pages of each fixture, 2026-11-20) is 1.06 times Vulkan's in sum (gray output, the fastest of five runs of each fixture), and a one-page run takes 0.180 s against Vulkan's 0.186 s; on the largest page's device raster the two are level.
- **Linux iGPU/dGPU via VA-API** — JPEG baseline decode, wired but dormant, sharing nvJPEG's disabled size gate. Tested on the AMD Raphael iGPU (VCN); untested on Intel Quick Sync and Intel Arc.

All GPU features fall back to CPU automatically when unavailable.  AMD/Radeon ROCm and Apple Metal-native backends are not implemented (Vulkan covers Apple via `MoltenVK`).

## Build

```bash
# CPU-only (no CUDA).  The binary runs on any CPU of the architecture; the
# SIMD kernels (AVX2, AVX-512) are selected at run time.
cargo build --release -p rasterrocket-cli

# Tied to the build host's CPU: the compiler also vectorises the remaining
# code for it.  The binary may not start on another CPU.
RUSTFLAGS="-C target-cpu=native" cargo build --release -p rasterrocket-cli

# With the AV1 decoder's assembly kernels (AVIF comic pages decode about six
# times faster; a damaged picture can decode differently per CPU).  An x86
# build needs the nasm assembler on PATH; arm64 uses the C compiler.
cargo build --release -p rasterrocket-cli --features av1-asm

# With all GPU features (CUDA 13 toolkit, NVIDIA GPU required)
# Default CUDA_ARCH is sm_75 (Turing), which runs on every GPU CUDA 13 supports;
# set it to your card's architecture for code compiled for it ahead of time.
CUDA_ARCH=sm_120 cargo build --release -p rasterrocket-cli \
  --features "nvjpeg,nvjpeg2k,gpu-icc,gpu-deskew,cache"
# On Windows the same command needs CUDA 13.4 or later and the Visual Studio
# 2026 Build Tools, no developer prompt; see docs/platforms/other.md#windows.

# With Vulkan compute backend (cross-vendor; no NVIDIA dependency).
# Requires the LunarG Vulkan SDK on the build host (slangc compiles the
# .slang shaders to SPIR-V; the build finds it through VULKAN_SDK, then PATH,
# and SLANGC overrides both, on Linux and Windows alike).  Vulkan 1.3+ ICD on
# the runtime host.
cargo build --release -p rasterrocket-cli --features vulkan
```

The CLI crate forwards each feature name to the `rasterrocket` library.

The GPU crate's `d3d12` feature (`cargo build -p rasterrocket-gpu --features d3d12`)
compiles every kernel to DXIL and checks it, on any host that runs the two
compilers below; the CLI forwards it (`--features d3d12`, `--backend d3d12`, `--d3d12-device`).  On Windows it also opens a Direct3D 12 adapter (`D3d12Backend`, which
implements the GPU crate's `GpuBackend` (buffers, copies, the ICC and blit kernels)
and `PageDevice` (the whole-page raster); a `rasterrocket` session under
`BackendPolicy::ForceD3d12` runs its ICC conversion, image cache, image blits and GPU pages on it): a hardware adapter with shader model 6.0 or above, the
discrete one first, or the one a selector names (an index or a name substring,
as for `--vulkan-device`, or `warp` for the WARP software adapter);
`PDF_RASTER_D3D12_DEBUG=1` enables the Direct3D 12 debug layer.  `scripts/fetch_warp.ps1 DIR` fetches the pinned WARP (NuGet
`Microsoft.Direct3D.WARP` 1.0.22, SHA-256 checked) into `DIR`; beside a test binary it loads in
place of the system's, as the CI job `d3d12-warp` runs the tests (`RR_WARP_VERSION=1.0.22.0` makes
`pinned_warp_is_the_one_loaded` check it).  DXC 1.9.2609 publishes builds for Linux x86-64 and Windows only: a macOS
or Linux aarch64 host builds DXC from the source of that release
([releases](https://github.com/microsoft/DirectXShaderCompiler/releases)) and names
it in `DXC`, while slangc 2026.24.2 publishes builds for both
([releases](https://github.com/shader-slang/slang/releases)).
It needs two pinned compilers, and the build fails, printing the install commands,
when either is missing or of another version: slangc **2026.24.2** exactly (the
compiler of the Vulkan shaders too; `SLANGC` names it, else the Vulkan SDK's when
`VULKAN_SDK` is set, else `PATH`'s) and DXC **1.9.2609** (`DXC` names it, else
`PATH`'s), whose validator library must sit beside it so the containers are signed.

```bash
# Linux x86-64: slangc and DXC under ~/.local, on PATH through ~/.local/bin
mkdir -p ~/.local/slang ~/.local/bin && cd ~/.local/slang
curl -LO https://github.com/shader-slang/slang/releases/download/v2026.24.2/slang-2026.24.2-linux-x86_64.tar.gz
tar xzf slang-2026.24.2-linux-x86_64.tar.gz && rm slang-2026.24.2-linux-x86_64.tar.gz
ln -sf ~/.local/slang/bin/slangc ~/.local/bin/slangc
mkdir -p ~/.local/dxc && cd ~/.local/dxc
curl -LO https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/linux_dxc_2026_09_28.x86_x64.tar.gz
tar xzf linux_dxc_2026_09_28.x86_x64.tar.gz && rm linux_dxc_2026_09_28.x86_x64.tar.gz
chmod +x bin/dxc bin/dxv
ln -sf ~/.local/dxc/bin/dxc ~/.local/bin/dxc
```

```powershell
# Windows (PowerShell): both under C:\tools, named in the user's SLANGC and DXC
$ProgressPreference = 'SilentlyContinue'
Invoke-WebRequest https://github.com/shader-slang/slang/releases/download/v2026.24.2/slang-2026.24.2-windows-x86_64.zip -OutFile $env:TEMP\slang.zip
Expand-Archive $env:TEMP\slang.zip -DestinationPath C:\tools\slang -Force
Invoke-WebRequest https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/dxc_2026_09_29.zip -OutFile $env:TEMP\dxc.zip
Expand-Archive $env:TEMP\dxc.zip -DestinationPath C:\tools\dxc -Force
[Environment]::SetEnvironmentVariable('SLANGC', 'C:\tools\slang\bin\slangc.exe', 'User')
[Environment]::SetEnvironmentVariable('DXC', 'C:\tools\dxc\bin\x64\dxc.exe', 'User')
```

On Windows `SLANGC` matters: the Vulkan SDK's own slangc is another release, and
the build would otherwise take it through `VULKAN_SDK`.

### Picking `CUDA_ARCH` for your GPU

The `CUDA_ARCH` environment variable sets the Compute Capability the PTX kernels target. PTX runs on its target and every newer architecture (the driver compiles it for the device when it loads), never on an older one: a GPU older than the target is refused with the `CUDA_ARCH` to rebuild with, and one older than the toolkit supports (below `sm_75` for CUDA 13) is refused outright.

| GPU generation | Architecture | `CUDA_ARCH` | Tested |
|---|---|---|---|
| GTX 10-series | Pascal | `sm_61` | no; CUDA 13 no longer targets Pascal |
| RTX 20-series, Quadro RTX | Turing | `sm_75` | RTX 2080 SUPER (2026-11): on Linux built with nvcc 12.4 on driver 570 (ICC, nvJPEG, NPP and image-cache kernels; a CUDA 13 build needs driver 580 or later); on Windows built with CUDA 13.5 on driver 621.24, nvJPEG2000 included |
| RTX 30-series, A100 | Ampere | `sm_80` / `sm_86` | no |
| RTX 40-series | Ada Lovelace | `sm_89` | no |
| H100 / Hopper | Hopper | `sm_90` | no |
| RTX 50-series | Blackwell | `sm_120` | yes, RTX 5070 |

`sm_120` (RTX 5070) and `sm_75` (RTX 2080 SUPER) are tested; the other rows are untested. Look up your card's exact Compute Capability at [developer.nvidia.com/cuda-gpus](https://developer.nvidia.com/cuda-gpus). The build defaults to `sm_75` if `CUDA_ARCH` is unset, the oldest architecture CUDA 13 compiles for, so a default build runs on every GPU CUDA 13 supports; setting your card's own architecture lets nvcc compile the kernels for it ahead of time instead of the driver at load.

### Feature flags

| Flag | What it enables | Required runtime |
|---|---|---|
| `nvjpeg` | GPU JPEG decode for `DCTDecode` (dormant: `GPU_JPEG_THRESHOLD_PX = u32::MAX`) | `libnvjpeg.so` (ships with the CUDA 13 toolkit) |
| `nvjpeg2k` | GPU JPEG-2000 decode for `JPXDecode`: dormant under `auto` unless `PDF_RASTER_JPX_THRESHOLD` sets a pixel area; under `--backend cuda`, images of at least 2 097 152 px | `libnvjpeg2k.so` |
| `gpu-icc` | GPU CMYK→RGB ICC transform through the grid of the profile's tabulated table, for images of at least 128 000 px (`PDF_RASTER_ICC_CLUT_THRESHOLD` overrides); byte-identical to the CPU conversion | CUDA, Vulkan with `vulkan`, or Direct3D 12 with `d3d12` |
| `gpu-deskew` | GPU deskew rotation via NPP, under `--backend cuda` | CUDA + NPP |
| `cache` | Device-resident image cache (3-tier VRAM/host/disk) | CUDA, Vulkan, or Direct3D 12 with `d3d12` |
| `vaapi` | Linux iGPU/dGPU JPEG decode (tested on an AMD iGPU; untested on Intel) and `--backend vaapi` (dormant: shares `GPU_JPEG_THRESHOLD_PX`) | `libva.so.2` + DRM render node |
| `vulkan` | Vulkan compute backend (cross-vendor; see [Tested hardware](#tested-hardware)) for whole-page rendering (`--gpu-pages`: fills, strokes, text, images, forms, path clips and soft masks, byte-identical to the CPU), and with `cache` / `gpu-icc` for the image cache and ICC lookup table | Vulkan 1.3+ ICD. Slang shaders compiled to SPIR-V via `slangc` from the `LunarG` Vulkan SDK |
| `d3d12` (Windows) | `BackendPolicy::ForceD3d12`: the Direct3D 12 compute backend, with `gpu-icc` for the ICC lookup table, `cache` for the device image cache and its blit kernel, and `SessionConfig::gpu_pages` / `gpu_devices` for whole pages on one or several adapters. `rrocket` forwards it (`--backend d3d12`, `--d3d12-device`) | A Direct3D 12 adapter with shader model 6.0 or later, or WARP. slangc 2026.24.2 and DXC 1.9.2609 at build time |
| `bundled-fonts` (**on by default**) | Noto fallback faces for Greek, Cyrillic, Hebrew, Arabic, Devanagari, Thai, Bengali, Tamil, Armenian, Georgian, Ethiopic and symbols compiled into the binary (~0.75 MB, SIL OFL 1.1; CJK is left to installed faces), drawn for a character of a non-embedded font that no installed face covers, so a server without fonts still draws these scripts. `--no-default-features` builds without them | none |
| `comic` (**on by default**, CLI only) | Comic-archive input (`.cbz`, `.cb7`, `.cbt`, `.cbr` with JPEG, PNG, WebP, TIFF, JPEG XL and AVIF pages). A PDF-only build, `--no-default-features --features bundled-fonts`, drops 52 of the 172 packages the default build links and refuses comic input | none |
| `av1-asm` (CLI only) | The AV1 decoder's assembly kernels for AVIF comic pages: about six times faster, but a damaged picture can decode differently per CPU; implies `comic` | `nasm` on x86 |

All GPU features fall back to CPU automatically when the runtime requirement is missing, except `--backend cuda` / `--backend vulkan` / `--backend vaapi` which fail loudly with a clear error.

### Backend selection

The runtime backend is chosen from three sources, in priority order:

1. The CLI `--backend {auto,cpu,cuda,vaapi,vulkan,d3d12}` flag.
2. The `PDF_RASTER_BACKEND` environment variable (same valid values).
3. The compile-time default — `auto`.

`auto` initialises no GPU backend at start-up: it is a CPU session, with no Vulkan device, CUDA context, image cache or nvJPEG decoder (nvJPEG2000 is dormant under `auto`: in an `nvjpeg2k` build, only a pixel area set in `PDF_RASTER_JPX_THRESHOLD` makes a thread build its decoder, when it first draws a `JPXDecode` image of that area at more than half its size; `--gpu-pages` opens a Vulkan device of its own when the first page that may render on it is reached, so a one-page job never uses it). A GPU session's start-up costs more than the image cache and the ICC lookup table save on every document measured. `--backend cuda` / `--backend vulkan` initialise their backend and fail loudly when its runtime is unavailable; `--backend cuda` decodes a `JPXDecode` image of at least 2 097 152 px on the GPU (`PDF_RASTER_JPX_THRESHOLD` overrides the area).

```bash
# Select a backend per process:
PDF_RASTER_BACKEND=cuda rrocket input.pdf out

# CLI flag always wins over the env var:
PDF_RASTER_BACKEND=cuda rrocket --backend cpu input.pdf out   # uses CPU
```

On a host with more than one Vulkan device, `--vulkan-device <index|name>` (or `PDF_RASTER_VULKAN_DEVICE`) picks one by enumeration index or by a name substring such as `5070` or `radv`; a value that matches nothing lists the available devices. `PDF_RASTER_CUDA_DEVICE` does the same for the CUDA device of `--backend cuda`, by CUDA ordinal or name substring. See [docs/cli-reference.md](docs/cli-reference.md#backend-selection).

The library also takes `PDF_RASTER_BACKEND=d3d12` (`BackendPolicy::ForceD3d12`): in a Windows build of `rasterrocket` with the `d3d12` feature, the session opens a Direct3D 12 adapter, and with `gpu-icc` converts ICC CMYK images on it, byte-identical to the CPU, after the same one-time exactness probe as Vulkan; with `cache` the device image cache keeps its slabs on the adapter and the blit kernel draws them there, byte-identical to the CPU; with `SessionConfig::gpu_pages` qualifying pages render whole on the adapter, or on the adapters `SessionConfig::gpu_devices` lists (`all`: every hardware adapter, never WARP, which only an explicit `warp` or its index names), byte-identical to the CPU. `SessionConfig::d3d12_device` (from `PDF_RASTER_D3D12_DEVICE` in `SessionConfig::default()`) names the adapter by index, name substring, or `warp` for the WARP software adapter; without it the discrete hardware adapter is taken first. Other policies never read it. `rrocket --backend d3d12 [--d3d12-device SELECTOR] [--gpu-pages]` selects it.  A build without the feature refuses `d3d12` with `BackendUnavailable` naming the feature, and one for another platform with the same error saying Windows only, in `rrocket` too.

### Compile cache (`sccache`) — optional

`.cargo/config.toml` sets `SCCACHE_CACHE_MULTIARCH=1` so opt-in `-C target-cpu=native` builds *can* be cached, but the wrapper itself is opt-in: plain `cargo build` works without sccache.  To enable:

```bash
# one-time: install sccache from your distribution's packages or a release
# binary from https://github.com/mozilla/sccache/releases
export RUSTC_WRAPPER=sccache # add to ~/.bashrc to make it permanent
```

Shared with any other Rust project on the same machine that opts in — cross-project cache keys don't collide (sccache hashes the full compiler args).  Verify with `sccache --show-stats` (a healthy hit-rate after the first build is ≥ 70%).  Do not `rsync ~/.cache/sccache` between machines with different CPUs — `target-cpu=native` resolves differently per arch.

## Testing

```bash
# Unit tests (always filter by module, never run unfiltered)
cargo test -p rasterrocket --lib -- deskew
cargo test -p rasterrocket-gpu --lib -- icc

# Pixel-diff comparison against pdftoppm (needs target/release/rrocket)
tests/compare/compare.sh -r 150 tests/fixtures/corpus-01-native-text-small.pdf
```

## Security

rasterrocket parses untrusted PDF and comic-archive input. Its hardening posture:

- **Comic-archive input.** The `.cbz`/`.cb7`/`.cbt`/`.cbr` reader and the loose-image
  decoders (`rasterrocket-comic`) are memory-safe Rust and hold the same bar as the PDF
  path: a per-entry decompressed-size cap and a cap on the archive's
  decompressed total (`--max-archive-mib`) defuse decompression bombs, image
  dimensions are validated *before* a codec allocates its pixel buffer (defusing
  decode bombs), and a malformed entry is a bounded skip or a clear `Err`, never
  an OOM, hang, or panic. The 7-Zip decoders are bounded to 1 GiB of
  dictionary and model memory, and the RAR decoder to a 1 GiB dictionary
  and 2 GiB of working memory.
- **Memory-safe core.** The PDF parser, content interpreter, font-program
  parsing (TrueType, OpenType, CFF, Type 1) and glyph rasterisation, and the
  JBIG2 / CCITT / JPEG / JPEG 2000 / Flate / LZW decoders are memory-safe Rust. Malformed, truncated, adversarial, or hostile input is converted to a
  clear per-page `Err` or a bounded skip — never a silent wrong render, an
  unbounded allocation, an infinite loop, or a process abort. The render
  pipeline enforces a per-page operator/wall-clock/form-depth watchdog, an
  aggregate content-size cap, a filter-chain length and decompression-bomb
  cap, a per-page bitmap byte budget and a per-image decode budget (see
  [Size limits](docs/cli-reference.md#size-limits)); decoded object streams
  are cached under a 256 MiB budget with a bounded allowance for decoding
  evicted ones again, the undecoded bodies of parsed stream objects are kept
  under a 128 MiB budget, and a stream with neither a correct `/Length` nor a
  terminator of its own ends before the next object, so a small file cannot claim time or memory quadratic in its size. Release builds use
  `panic = "abort"`, so a panic would end the process; the fuzz targets
  exist to keep the renderer from reaching one.
- **No script execution.** rasterrocket has no JavaScript engine. A PDF
  containing JavaScript — catalog `/OpenAction`, `/AA`, `/Names/JavaScript`,
  `/AcroForm/AA`, a form field's `/AA` anywhere in the field hierarchy, or a
  page-level `/AA` / per-annotation/widget `/A`/`/AA` (checked as each page
  is rendered; one warning per document) — is rendered
  for its static appearance and a loud warning is logged per entry point;
  detection is purely structural and no `/JS` is ever decoded or evaluated.
- **Native code in the build.** Embedded fonts are parsed by local forks of
  `read-fonts` / `skrifa` and rasterised by rasterrocket's own coverage
  rasteriser; JPEG 2000 is decoded by a local fork of `hayro-jpeg2000`, JPEG
  by a local fork of `zune-jpeg`. The only C code
  in the default build is libdeflate
  and, in the `rrocket` binary, the mimalloc allocator, both compiled from
  vendored source; AVIF comic pages are decoded by a local fork of `rav1d`,
  Rust, with hand-written assembly kernels behind the opt-in `av1-asm`
  feature; the optional `nvjpeg` / `nvjpeg2k` GPU paths
  call NVIDIA's libraries and the optional `vaapi` path calls libva. `cargo audit` covers the registry dependency tree;
  the vendored forks are checked weekly against upstream commits, releases
  and RustSec advisories (`scripts/check_vendored.py`; an advisory judged for
  a fork is listed in its `UPSTREAM.toml` as reviewed). Dependency updates
  take no crates.io release younger than seven days (Cargo's minimum
  publish age, `.cargo/config.toml`).
- **Encrypted input.** Documents protected by the Standard security
  handler (RC4 40–128-bit, AES-128, AES-256; revisions 2–6; user or owner
  password, or none) are decrypted in process behind an opt-in, default-deny
  liability gate (see Getting Started). No subprocess, no temporary file,
  no plaintext on disk, from a path or from bytes.

## Performance

Benchmarks vs Poppler's `pdftoppm` on a 10-document corpus at 150 DPI. Full methodology, hardware details, and AVX2 vs AVX-512 comparison in **[the Benchmarks wiki page](https://github.com/pthomasfournet/rasterrocket/wiki/Benchmarks)**.

> These tables were captured at **v0.9.1** (CPU) and before v0.6.0 (GPU) and
> have not been re-run since, and nvJPEG is now disabled by default. Treat them as historical order-of-magnitude
> figures, not a measurement of today's `master`.

**CPU-only (no GPU), Ryzen 9 9900X3D + AVX-512, v0.9.1, RAM-backed output, cold cache, hyperfine 5 runs:**

| Document | Pages | rasterrocket |
|---|---|---|
| Native text, small | 16 | 41 ms ± 1 ms |
| Native vector + text | 16 | 18 ms ± 1 ms |
| Native text, dense | 254 | 231 ms ± 2 ms |
| Ebook, mixed | 358 | 278 ms ± 3 ms |
| Academic book | 601 | 582 ms ± 12 ms |
| Modern layout, DCT | 160 | 1 450 ms ± 10 ms |
| Journal, DCT-heavy | 162 | 783 ms ± 5 ms |
| 1927 scan, DCT | 390 | 1 652 ms ± 89 ms |
| 1836 scan, DCT | 490 | 2 859 ms ± 658 ms |
| Scan, JBIG2+JPX | 576 | 17 616 ms ± 260 ms |

Per-version regression history and the full pdftoppm comparison are in **[the Benchmarks wiki page](https://github.com/pthomasfournet/rasterrocket/wiki/Benchmarks)**.

**GPU-accelerated (CUDA: nvJPEG + nvJPEG2000), same machine + RTX 5070 (version not recorded):**

| Document | Pages | rasterrocket | pdftoppm | Speedup |
|---|---|---|---|---|
| Native text, dense | 254 | 4.3 s | 9.8 s | 2.3× |
| 1927 scan, DCT | 390 | 50 s | 279 s | **5.6×** |
| 1836 scan, DCT | 490 | 71 s | 356 s | **5.0×** |
| Scan, JBIG2+JPX | 576 | 19.6 s | 148.9 s | **7.6×** |

Largest gains on scan-heavy corpora where SIMD JPEG decoding (CPU) and nvJPEG/nvJPEG2000 (GPU) dominate. Short native-text PDFs are startup-bound and show modest gains. See [the Benchmarks wiki page](https://github.com/pthomasfournet/rasterrocket/wiki/Benchmarks) for the full table including an Intel i7-8700K (AVX2-only) comparison.

## Licence

rasterrocket is distributed under the MIT licence ([LICENSE](LICENSE)). A
built `rrocket` also contains third-party code and data under their own
licences: the Rust packages it links, the C sources some of them vendor,
the vendored forks under `crates/` (among them the AV1 decoder, whose
`PATENTS` grant asks to be reproduced with binaries), and the bundled
fonts, CMaps and ICC profiles. `scripts/third_party_notices.py` writes
their licence texts for a build (`--target`, `--features`,
`--no-default-features`) to `THIRD-PARTY-NOTICES`; the release workflow's
PGO + BOLT artifact carries that file and LICENSE beside the binary. When
you redistribute a binary you built, ship that file with it.
