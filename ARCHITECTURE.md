# rasterrocket — Architecture

End-to-end description of the codebase: crate topology, data flow, key
abstractions, and platform strategy.

---

## 1. Crate topology

```
rasterrocket-color
  │   pixel types, colour math, convert helpers
  │
  ├── rasterrocket-render
  │     software rasterizer — paths, fills, compositing, SIMD
  │     │
  │     ├── rasterrocket-font
  │     │     font programs → Path → coverage bitmaps; glyph cache
  │     │     │
  │     │     ├── skrifa, read-fonts  (crates/skrifa, crates/read_fonts: local forks)
  │     │     │     TrueType / OpenType / CFF / Type 1 parsing and outlines
  │     │     │
  │     │     └── harfrust  (crates/harfrust: local fork)
  │     │           GSUB / GPOS shaping of substitute-drawn text
  │     │
  │     ├── rasterrocket-encode
  │     │     PPM / PGM / PBM / PNG / JPEG output; TIFF (BigTIFF past 4 GiB),
  │     │     CCITT G3/G4 coded for fax; PDF of page images, Flate or
  │     │     JPEG, with outline and information (the --pdf output and
  │     │     the --print document); row-streamed writers; ICC profile
  │     │     tagging
  │     │
  │     └── rasterrocket-interp
  │           PDF content stream interpreter + operator dispatcher
  │           │
  │           ├── gpu  (optional, feature-gated)
  │           │     CUDA, Vulkan and Direct3D 12 kernels, whole-page raster
  │           │     on Vulkan or Direct3D 12, device image cache,
  │           │     nvJPEG/nvJPEG2k and VA-API decoders, NPP rotate
  │           │
  │           ├── zune-jpeg  (crates/zune_jpeg: local fork, pure Rust)
  │           │     JPEG decoder for DCTDecode
  │           │
  │           ├── hayro-jpeg2000  (crates/jpeg2000: local fork, pure Rust)
  │           │     JPEG 2000 decoder for JPXDecode
  │           │
  │           ├── hayro-jbig2, hayro-ccitt  (crates/jbig2, crates/ccitt: local forks)
  │           │     JBIG2Decode and CCITTFaxDecode
  │           │
  │           └── rasterrocket
  │                 public OCR library — raster_pdf(), render_channel(),
  │                 pdf_to_image_pdf()
  │                 │
  │                 └── rasterrocket-cli
  │                       `rrocket` binary; hands fax documents to lp (a fax
  │                       queue) or sendfax, and print documents to lp (CUPS)
  │                       or, on Windows, to the printer's driver through GDI
  │
  ├── rasterrocket-comic  (comic-archive input: .cbz/.cb7/.cbt/.cbr → RenderedPage;
  │     │                  depends on rasterrocket + render + color; used by the CLI)
  │     │
  │     ├── rav1d  (crates/rav1d: local fork)
  │     │     AV1 decoder for AVIF page images
  │     │
  │     └── rars → chrono  (crates/chrono: stand-in for the registry crate,
  │           Windows only: the local zone's UTC offset)
  │
  └── bench  (benchmark binaries: bench (fill throughput vs vello_cpu), contest_v11,
              os_bench, ocr_stages, paint_trace, page_gpu_bench; not linked
              by rasterrocket-cli)

Crates with no workspace dependency:

rasterrocket-parser  (in-tree lazy mmap PDF parser; used by rasterrocket-interp)

rasterrocket-camera  (camera-capture page cleanup on 8-bit gray: crop, rectify,
                      spread split, dewarp; std only; used by the CLI)

pdf_bridge  (poppler wrapper; nothing depends on it)
```

`rasterrocket-color` and `rasterrocket-render` are the foundation. Nothing above them has knowledge of PDF.
`rasterrocket-parser` reads the PDF file structure (cross-reference, objects,
streams, filters); `rasterrocket-interp` interprets content streams on top of
it. Everything below the interpreter is PDF-agnostic.

---

## 2. Data flow — one page, start to finish

```
PDF bytes on disk
    │
    ▼ rasterrocket_parser::Document  (in-tree lazy mmap parser)
rasterrocket_interp::open()
    │
    ▼ content::Operators  (an iterator: the content is decoded as it is executed)
PageRenderer::execute_page_content()         content tokenizer → operator decode (operands borrow the content)
    │
    ▼ PageCanvas  (blank, sized by PageGeometry::size_px or a band's window):
    │             Bitmap<Rgb8> / Bitmap<Rgb16>, or an ink canvas
    │             Bitmap<DeviceN8> / Bitmap<DeviceN16> of CMYK + four spot
    │             inks when overprint is simulated and page_uses_overprint
    │             holds, or the page is rendered as CMYK
rasterrocket_interp::PageRenderer::try_with_page_group_in(&PageView::whole(..), .., &CanvasRequest, CanvasBuffers)
    │                                 builds the canvas in the buffers of the
    │                                 previous page (PageBuffer); initial CTM
    ▼
PageRenderer::execute(ops)           dispatch loop:
    ├── path ops  ──────────────────▶ raster::fill / fill_area / stroke
    ├── text ops  ──────────────────▶ font::FontFace → GlyphBitmap
    │                                 raster::fill_glyph
    ├── image ops ──────────────────▶ resources::resolve_image
    │   DCT      ───────────────────▶ zune-jpeg fork (nvJPEG / VA-API behind
    │                                 their features)
    │   JPX      ───────────────────▶ hayro-jpeg2000, at the image's drawn
    │                                 resolution (or gpu::NvJpeg2kDecoder)
    │   CCITT/JBIG2 ────────────────▶ hayro-ccitt / hayro-jbig2
    │   Flate    ───────────────────▶ libdeflate (default) / flate2 fallback
    │   ICC CMYK ───────────────────▶ profile transform: its tabulated grid on
    │                                 the CPU or (gpu::backend::icc_clut) on
    │                                 a session's CUDA, Vulkan or Direct3D 12
    │                                 backend
    │                                 PageRenderer::blit_image
    ├── shading ops ────────────────▶ raster::shaded_fill / gouraud_triangle_fill
    ├── tiling ops  ────────────────▶ raster::TiledPattern
    └── transparency groups ────────▶ raster begin_group / paint_group
    │
    │   (with SessionConfig::gpu_pages, a qualifying page is recorded as
    │    gpu::page::PageCommands instead and rendered by
    │    PageDevice::render_page (Vulkan, Direct3D 12 or CUDA) into the same
    │    canvas; see §3.6)
    │
    ▼ PageRenderer::try_finish_keeping(transparent)
    │                                 page group onto white, unless rendered over
    │                                 a transparent background; the overprint
    │                                 preview's ink canvas is converted to sRGB
    │                                 (color::cmyk::ink_to_rgb_row, spots through
    │                                 their process equivalents), a CMYK page's
    │                                 finished as its process ink
    ▼ FinishedCanvas  Rgb8 / Rgb16 (+ alpha plane when transparent), Cmyk8 / Cmyk16
OutputProfile::convert (optional)    to an RGB profile in place, to a gray one into
    │                                 Gray8 / Gray16
rasterrocket::rgb_into_gray()        Y = 0.30 R + 0.59 G + 0.11 B (ISO 32000-1 §10.3.3),
    │                                 written over the RGB buffer in place
    │                                 (rgb16_to_gray16 at 16 bits)
    │
    ▼ Pixels::U8 / Pixels::U16  (width × height gray samples; a transparent
    │           render skips the gray step and yields RGBA, a CMYK one CMYK)
RenderedPage { page_num, pixels, format, width, height, dpi, diagnostics }
    │
    ▼
deskew (optional)                    projection-profile sweep ±7°
    │   gpu::npp_rotate  (or cpu bilinear fallback)
    │
    ▼
caller / Tesseract OCR
```

No file I/O after the initial `open()`, and no subprocess: an encrypted
document is decrypted in process as its objects are parsed.

---

## 3. Crates in detail

### 3.1 `rasterrocket-color`

Single source of truth for pixel types and colour math. No SIMD, no I/O.

**Types** (re-exported at the crate root)
- `Pixel` trait — `Copy + Pod + Zeroable + Send + Sync + 'static`, with its
  sample type and channel count
- `Sample` trait — `u8` and `u16`: the compositing arithmetic written once
  over `S::MAX` and a wide product type (`u32`, `u64`), conversions between
  depths; `SampleDepth` (`Eight`, `Sixteen`)
- Concrete: `Rgb8`, `Gray8`, `Cmyk8`, `DeviceN8`, and at 16 bits `Rgb16`,
  `Gray16`, `Cmyk16`, `DeviceN16`
- `PixelMode` enum — `Mono1 | Mono8 | Rgb8 | Bgr8 | Xbgr8 | Cmyk8 | DeviceN8 |
  Mono16 | Rgb16 | DeviceN16 | Cmyk16`
- `TransferLut` — `[u8; 256]` newtype for transfer functions

**Primitives** (`convert`)
- `div255(u32) → u8` — rounded division by 255, used throughout compositing
- `lerp_u8`, `luminosity`, `ycbcr_to_rgb`, `gray_to_u8`, `rgb_to_bytes`
- `floor_i32`, `ceil_i32`, `round_half_up_i32` — saturating `f64 → i32`

**DeviceCMYK** (`cmyk`)
- `cmyk_to_rgb`, `cmyk_f64_to_rgb`, `cmyk_to_rgb_row`, `cmyk_to_rgb_vec` —
  the process-ink model: multilinear interpolation over the sRGB colours of
  the sixteen solid and overprint corners, in fixed point, so the scalar
  code, the SIMD tiers (`cmyk/simd.rs`) and the GPU kernel give identical
  bytes
- `rgb_to_ink` (`cmyk/inverse.rs`) — the inverse of that model with
  grey-component replacement, tabulated on a 65³ grid built once per
  process on first use (about 0.75 s); neutrals come from a 256-entry grey
  table. `ink_to_rgb_row` converts a row of `[C, M, Y, K, S0..S3]` ink
  pixels to sRGB, folding each spot in through its `SpotLut`; `rgb_to_ink16`,
  `SpotLut16` and `ink_to_rgb_row16` are the same at 16 bits, and the
  ink-to-CMYK rows fold the spots into process ink for CMYK output
- `ink_reproducing` (`cmyk/matching.rs`) — the CMYK inks printing a given
  sRGB colour, solved from a given set of inks by projected Gauss-Newton on
  the same model: an ink given as 0 stays 0, and of the solutions the one
  nearest the given amounts is returned. `cmyk/model.rs` holds the corner
  weights and ink rounding the two solvers share

### 3.2 `rasterrocket-render`

~22 900 lines (with its tests). The software rendering engine. PDF-agnostic — takes paths,
bitmaps, and compositing parameters; knows nothing about operators or resources.

**`Bitmap<P: Pixel>`**
The primary output container. Width, height, stride, typed samples of `P`'s
sample type (8 or 16 bits), optional separate alpha plane. Generic over `P` — the compiler generates one code path
per pixel format with no runtime mode dispatch in hot loops.
`Bitmap::into_buffers` detaches the colour buffer and alpha plane as a
`BitmapBuffers`, and `Bitmap::try_new_filled_in` builds a later bitmap in
them, so a sequence of pages reuses one set of allocations.
`Bitmap::turned_cw` turns a bitmap by quarter turns, moving pixels without
resampling.

**Path pipeline**
```
PathBuilder  →  Path  →  flatten_path()  →  XPath (edge table)
                          make_stroke_path()      │
                                     ┌────────────┴────────────┐
                                     ▼                         ▼
                      coverage::AreaRaster          XPathScanner  →  ScanIterator
                      (antialiased: exact-area      (aliased: pixel-centre
                       coverage rows,                (x0, x1, y) spans)
                       CoverageTable)
```
Bézier flattening by De Casteljau subdivision: a curve is a segment once both
control points lie within the flatness of its chord segment (the interpreter
clamps the graphics state's flatness to 0.1–1.0 device pixels). A `moveto`
that follows a `moveto` replaces it, a closed one-point subpath is kept, and a
segment after a closepath starts a subpath at the closed one's first point
(`Path::closed_subpath_start`). Stroke expansion
produces a fill path from
the outline — strokes and fills share a single rasterizer. The outline is
built in the path's space, mapped to device space by the stroke's matrix and
then moved by `StrokeParams::shift`, a translation in device pixels; its
curves (round caps and joins) are flattened and its edges scanned there.
`StrokeParams::flatness` is a distance in the path's space: the path is
flattened to it there, and the outline in device space to the same distance
under the matrix's area scale `√|det|`. The geometry
stages are public on their own: `fill::aa_fill_outlines` (the outlines
an antialiased fill rasterises), `aa_stroke_outline` (that of a
stroke) and `hairline_runs` (the pixel runs of a zero-width
stroke), so a caller can scan-convert exactly as `fill` and `stroke` do and
composite elsewhere.

**Coverage rasteriser** (`coverage/`)
One integer rasteriser serves antialiased fills, clips, strokes and glyphs
(`rasterrocket-font` calls it too). `AreaRaster` scan-converts the flattened
outline in fixed point of 1/256 pixel: each segment, clipped to the raster
window, deposits per cell its signed cover and area, and a running sum along
each row gives every pixel the exact fraction of its area inside the outline
under the non-zero or even-odd rule, as a byte `round(255 · area)`. Moving an
outline and its window by whole pixels moves the coverage exactly, and a
pixel's coverage does not depend on the window, so tiles and bands of a page
match the whole-page render. A dropped `AreaRaster` leaves its vectors to
the thread's next one. A `CoverageTable` holds a region's coverage as
per-row spans, each fully covered or carrying one byte per pixel. With
vector antialiasing off, paths are scan-converted at pixel centres by
`XPathScanner`.

**Clip** (`clip/`)
A `Clip` is a rectangle intersected with a list of path regions, coverage
tables when antialiased and `XPathScanner`s otherwise. An axis-aligned
rectangular path narrows the rectangle; any other path adds a region over the
rectangle and narrows the rectangle to the whole pixels the region passes, so
every fill, stroke, glyph, image and shading drawn under the clip iterates
that box rather than the one before the path. The bounds are whole pixels, so
no pixel's coverage changes.

Three compositing pipeline variants, selected at paint time by `PipeState::no_transparency()` / `use_aa_path()`, each generic over the sample type, so one formula serves 8- and 16-bit canvases (coverage stays 8-bit and is widened exactly at the boundary):

| Variant | When |
|---|---|
| `simple` | `a_input=255`, Normal blend, no soft mask, no group |
| `aa` | Shape byte present, or `a_input<255` without one (at a shape of 255, which composites as `general` does), Normal blend, no soft mask, no group correction |
| `general` | Everything else — soft mask, blend modes, transparency groups |

A solid paint on an 8-bit RGB canvas without an alpha or painted-channels
plane, under `Normal` without a group backdrop and painting every channel
(`pipe::opaque_rgb8_paint`), is recognised once per glyph and once per
antialiased fill: its rows go straight to the `aa` kernel through a
`SolidRgb8Over`, and a fill's fully covered runs at full opacity to the
solid fill the `simple` pipe uses, without the per-span dispatch.

The pipe composites the source as given and applies no transfer function. The
interpreter maps every source through the transfer function in effect before
it reaches the pipe: a solid colour once, a pattern's spans as the pattern
yields them (`TransferredRgb` on an RGB canvas, `InkPattern` and
`TransferredInk` on an ink canvas, `renderer/page/canvas.rs`), so the function
acts on the object's colour and never on the backdrop or on a pixel the
object does not cover.

**Transparency groups**
`begin_group` / `paint_group` composite a group back into its parent with the
group's blend mode and opacity. The group bitmap is page-addressed but painted
only within the group's region (its `/BBox` ∩ clip ∩ page); the renderer keeps
a pool of transparent bitmaps, one per nesting level, and `paint_group`
composites and clears that region only, so per-group cost scales with the
region. Every group accumulates its own colour and alpha from transparent; a
non-isolated group also has the backdrop under it, which blend modes and
overprinting paints inside the group consult (ISO 32000-2 §11.4.7). The
parent is not painted while the group is open, so the backdrop
(`renderer/page/target.rs`, `LazyBackdrop`) holds the parent's canvas and is
copied (`Backdrop::copy`) only on its first read; a group whose content reads
none copies nothing. In a knockout group
(`/K true`, §11.4.6.2) the interpreter paints each object onto its region
cleared to transparent and merges the result with the group as it was,
interpolating by the object's shape (`renderer/page/knockout.rs`), so every
object composites with the group's initial backdrop.

**Overprint** (ISO 32000-1 §8.6.7, §11.7.4)
A paint may carry a channel mask (`PipeState::overprint`, a
`pipe::ChannelMask`) naming the channels it writes. `render_span` composites
the span as usual, then restores every channel outside the mask
(`restore_unpainted`) under the `CompatibleOverprint` rule, source value 0:
the channel keeps its premultiplied value, exactly over an opaque pixel;
inside a non-isolated group the stored value is solved so that the group
over its backdrop keeps the pre-paint colour. A mask of every channel, or none, takes the unmasked
path. The interpreter derives the mask per paint on an ink canvas: process
CMYK writes C, M, Y and K (under `OPM 1` without its zero components), a
`Separation` / `DeviceN` colour its colorants' channels, anything else every
channel; with overprint off, or on an RGB canvas, there is no mask.

**Page group** (ISO 32000-2 §11.4.7)
The page's content is itself a transparency group, composited onto the
white medium once complete: a blend mode on the page sees only what the page
has painted, never the paper. `pdf_interp::page_group` decides per page
whether that matters — a knockout `/Group`, or a blend mode other than
`Normal` reachable from the page's resources (through forms, patterns, Type 3
fonts) or its annotations' appearance streams — and only then is the page
painted onto a transparent bitmap that `finish` composites onto white; every
other page paints onto opaque white directly, which gives the same pixels.

**Soft masks**
An `ExtGState` `/SMask` renders its group into a page-sized mask plane
(luminosity or alpha, through the mask's transfer function). An object painted
under it is painted normally; the renderer then blends the result with a
snapshot taken before painting, weighted by the mask. The snapshot covers
only the device rectangle the object can touch (∩ clip), not the page.

**Pattern types**
- `TiledPattern` — implements `Pattern`; composites the rasterised cell at
  every point of the pattern lattice (`origin + col·col_step + row·row_step`,
  the image of `(XStep, YStep)` under the pattern matrix), so skewed and
  rotated patterns repeat along their own axes. A lattice finer than a pixel
  is served as its mean colour and coverage. Generic over the pixel type,
  so a cell rasterised in ink tiles an ink canvas.
- Shading patterns — axial, radial, function-based, Gouraud triangle mesh

**SIMD module** (`simd/`)
Per-arch dispatch helpers; each arch gets its own function, not a cfg/return chain:
```
blend_solid_rgb8 / blend_solid_gray8  (movdir64b → AVX2 → NEON → scalar)
composite_aa_rgb8_opaque              (AVX-512 → AVX2 → scalar)
unpack_mono_row                       (SSE2 → NEON → scalar)
```
`SolidRgb8Over` is `composite_aa_rgb8_opaque` for many spans of one paint
(a glyph, a fill): it selects the tier and builds the tier's colour vectors
once.  Under AVX2 a span below 32 pixels takes the tier's scalar loop,
compiled for AVX2.
The `movdir64b` fill takes spans over 256 pixels only while the page
canvases being painted (`raster::CanvasInFlight`, held by each page
renderer) exceed twice the last-level cache, read from sysfs; with fewer
the canvases stay cached and the AVX2 stores are faster, and where the
cache size is unknown the tier is not used.
The 8-bit kernels are reached through the sample's byte view; 16-bit
canvases take the generic scalar code.
A kernel whose soundness rests on the CPU's features alone (the composite
and glyph-unpack tiers here, the CMYK→RGB blocks, the gray conversion of
finished pages) is a safe `#[target_feature]` function: the call after the
dispatcher's runtime feature test is its only `unsafe`.  The deskew row
kernels stay `unsafe fn`, since their gather offsets are in bounds only
for the row parameters built for their source.

### 3.3 `rasterrocket-font`

Font programs, glyph rasterisation and the glyph cache.  No C font library:
programs are parsed by the local forks `crates/read_fonts` and `crates/skrifa`
(vendored like `crates/jpeg2000`; see their `CHANGES.md`).

- `FontProgram` — detects the format from the leading bytes (sfnt TrueType /
  OpenType / collection, bare CFF incl. CID-keyed, Type 1 PFA/PFB), parses it
  once, and answers charmap, glyph-name and CID → GID lookups, advances and
  unhinted outlines
- `FontEngine` — one per page renderer; parses programs, sharing one
  `FontProgram` between faces built from identical bytes or the same file, and
  draws face IDs from a `FaceIds` source that may be shared across engines
  (the interpreter shares one per document)
- `FontFace` — a program at one em → device matrix; `make_glyph*` → `GlyphBitmap`,
  `glyph_path*` → `raster::Path`; faces above 2048 px/em prefer path fill
- `PathPen` (`outline`) — outline commands → `raster::Path` with the matrix applied
- `coverage::rasterize` — exact-area, non-zero-winding coverage rasteriser
  (8-bit AA or 1-bit mask), bounded per glyph
- `GlyphCache` — `quick_cache::sync::Cache<GlyphKey, Arc<GlyphBitmap>>`, bounded
  by bitmap bytes; valid for every face whose ID comes from one `FaceIds`
  source, so the interpreter keeps one per document, shared by all its pages
- `GlyphKey` — `{ face_id, glyph_id, size_px, x_frac, x_scale, aa }`
- `FontProgram::vertical_selector` — maps a glyph to its vertical form through
  the face's `vert` / `vrt2` GSUB features, for vertical writing with a
  substitute face
- `sfnt_info` — family, weight, slant, serif class and `OS/2` code-page ranges
  of each face in an sfnt file, read from the `OS/2` and `name` tables alone,
  and a face's Unicode `Coverage`, read from its `cmap` table alone; the
  interpreter indexes installed fonts with it without loading them

### 3.4 `rasterrocket-encode`

Thin I/O layer. Takes `Bitmap<P>`, or an image as bands of whole rows
(`RowImage`, stored as a `RowLayout`), and writes file format bytes to a
`Write` sink.

- `write_ppm` — Netpbm P6 from `Rgb8`, `Bgr8`, `Xbgr8`, `Cmyk8` or `DeviceN8`;
  CMYK and DeviceN process channels convert through the process-ink model
- `write_pgm` — Netpbm P5 grayscale; a packed bitmap (`stride == width`) is
  written in 64 KiB slices, a padded one row by row
- `write_pbm` — Netpbm P4 1-bit
- `write_png` — `png` crate; `Gray8` as grayscale, the colour modes of
  `write_ppm` as RGB (RGBA when the bitmap has an alpha plane)
- `write_jpeg` — JPEG of a `Gray8`, `Rgb8`, `Bgr8` or `Cmyk8` bitmap (CMYK
  as Adobe YCCK, `APP14` transform 2) under `JpegOptions` (quality,
  progressive, optimised tables); `jpeg_gray` is the baseline grayscale form
  used by `encode_for_gcv`
- `write_tiff` / `TiffWriter` — baseline TIFF of RGB, RGBA (unassociated
  alpha), gray, CMYK (`Separated`, `InkSet` 1) or bilevel pages, 8 or 16
  bits per sample, uncompressed, PackBits, LZW, Deflate or, for bilevel
  pages, CCITT G3 / G4; a file past the 4 GiB of classic TIFF is written as
  BigTIFF
- Row-streamed writers — `PnmWriter` (PPM, PGM, PBM, 16-bit of maxval
  65535), `PngWriter` (bit depth 8 or 16), `TiffStream` / `TiffPageEncoder`
  (on a seekable sink, strips first and the directory last) and
  `PdfPageEncoder` take an image band by band, so a page larger than memory
  is written as it renders; the bytes do not depend on the band heights.
  `TiffPage::encode` and `PdfPage::encode` run through the same encoders
- `PdfWriter` (`pdf/`) — a PDF of page images, one image a page, 8 or 16
  bits per component: the image PDF of `pdf_to_image_pdf`, the `--pdf`
  output and the `--print` document. A page's image, content stream and
  page object are written when the page is added (`write_page`); the
  outline, page tree, catalogue, document information and cross-reference
  table at `finish`. A page (`PdfPage`, `PdfPageEncoder`) is compressed
  under a `PdfCompression`: `Flate` at either depth, or `Jpeg { quality }`,
  a baseline JPEG (`DCTDecode`) of 8-bit gray or RGB of at most 65 535 px a
  side, coded by the `write_jpeg` encoder with a fixed header; one file may
  hold both. Its media box is the image's size at its resolution, or a size
  in points given by `PdfPage::with_size_pts`, the image drawn across it; a
  side is finite, from 0.001 to 1 000 000 points. `set_outline` takes the
  outline as `OutlineEntry { title, page, level }` in document order
  (`pdf/outline.rs` links the entries; one that names a page not written
  fails `finish` with `EncodeError::OutlinePage`), `set_info` a `PdfInfo`
  of title and producer; both are PDF text strings (`pdf/text.rs`: a
  literal string for printable ASCII, UTF-16BE otherwise). The same build,
  given the same pages, options, outline and information, writes the same
  bytes: a file holds no date, no identifier and no string it was not given
- `IccProfile` — an RGB, gray or CMYK ICC profile, its header checked;
  written as a PNG `iCCP` chunk, TIFF tag 34675, JPEG `APP2` segments, or
  an `ICCBased` colour space on every page image of a `PdfWriter`, which
  takes an RGB or gray profile and refuses a CMYK one. A writer refuses a
  profile of another colour space than its image's

No pixel processing beyond colour-mode conversion at the boundary.

### 3.4a `rasterrocket-parser` (`crates/pdf`)

The file-structure layer: a lazy, memory-mapped parser. `Document::open`
reads only the cross-reference; objects are parsed on first access and
cached as `Arc<Object>`.

- **Byte source** (`document.rs`). A file of at least 256 KiB is
  memory-mapped, a smaller one read into memory;
  `OpenOptions::read_into_memory` reads a file of any size, for a file that
  may change while the document is open. `Document::from_bytes_owned` takes
  an owned buffer and `Document::from_shared` any
  `AsRef<[u8]> + Send + Sync` value (an `Arc<[u8]>`, a mapping the caller
  holds) without a copy; the value must return the same bytes on every
  call, since offsets are read from it once.
- **Cross-reference** (`xref.rs`). The chain of sections is walked newest
  first in a loop over visited offsets. Each section contributes its own
  entries, then those of its `/XRefStm` stream, before `/Prev` is followed
  (ISO 32000-1 §7.5.8.4). The first entry seen for an object number wins,
  free entries included, so an older section cannot resurrect a freed
  object.
- **Recovery** (`repair.rs`). When the chain cannot be read, or yields no
  `/Root`, one pass over the file records every `N G obj` header. It steps
  over each parsed body, so headers inside strings or stream data are not
  taken. It also expands `/Type /ObjStm` containers and merges `trailer` and
  `/Type /XRef` dictionaries. When an xref entry leads to the wrong object,
  to a free one, or is absent from the table, the same header scan locates
  the object by number, either as a direct header or as a member of a
  scanned object stream. If the scan has no header for that number, the
  object is missing; a different object is never returned in its place.
- **Header base.** Bytes before `%PDF-` (a mail header, a wrapper) offset
  every position in the file. `read_xref` returns that base with the table
  and `Document::body()` exposes the file from the header on, so offsets
  are applied as written.
- **Parsed objects** (`object_cache.rs`). An object is parsed once and kept
  by number. A stream object holds a copy of its undecoded body, so stream
  objects are kept within 128 MiB of bodies (256 bytes charged for each
  besides): past it the streams parsed first are dropped and parsed again
  when next read, and a stream whose body alone exceeds it is not kept. An
  object handed out lives as long as its holder.
- **Object streams** (`objstm.rs`). Decoded containers are cached under a
  256 MiB aggregate budget, least recently used first out; an evicted
  container is decoded again within an allowance of four budgets (1 GiB),
  past which it is an error, and a container that fails to open is cached as
  that failure. Objects are parsed on demand and looked up by number; the
  xref index is a hint checked against the directory, and a wrong one is
  resolved through a number-to-member map built once per container.
  A container is decoded only when it is an object stream (`/Type /ObjStm`,
  or untyped with integer `/N` and `/First`), and it is always read from a
  direct entry, so object streams never nest.
- **Streams and filters** (`stream.rs`). The decode filter chain, with
  bounded output. Abbreviated filter names (`/Fl`, `/A85`, …) are accepted
  on every stream, `BrotliDecode` is decoded, and the TIFF predictor is
  undone at 1, 2, 4, 8 and 16 bits per component. The same chain decodes
  cross-reference streams, and its filter set (`is_decoded_filter`) is the
  image path's set of transport filters. A page's `/Contents`
  elements decode independently: an element that fails is skipped with a
  warning, and the page fails only when none decodes. A filter that keeps
  the bytes decoded before corrupt or missing data (Flate, LZW, ASCII85,
  RunLength, Brotli) reports the truncation, and the element is listed as
  a partial `ContentFailure`.
- **Objects** (`object.rs`). Array and dictionary nesting is capped at 256
  levels. A dictionary value that does not parse drops only its key; the
  rest of the dictionary is kept.
- **Page tree** (`page_tree.rs`). Logarithmic descent by `/Count`. When a
  node's `/Count` equals its number of kids the kid is indexed directly,
  then probed: an interior node continues the descent. The descent and the
  eager walk (`get_pages`) classify nodes by one rule (`is_interior`):
  `/Type /Page` is a page, `/Type /Pages` is interior, and any other node
  is interior exactly when it has `/Kids`.
- **Derived values** (`derived.rs`). `Document::derived(id, make)` memoises
  a value that a higher layer computes from an object, keyed by object and
  type; `Document::derived_from_content(key, make)` keys it by a SHA-256
  digest of the content it derives from (`ContentKey`), so objects of equal
  content share one value. Every value is weighed (`Derived::heap_bytes`)
  at each request, and past `DERIVED_BUDGET` (64 MiB) the values least
  recently requested are dropped, to be derived again on their next
  request (`BudgetCache`, which the interpreter's font store uses too).
  The interpreter uses it to parse each `JBIG2Globals` stream once per
  document rather than once per image, and to compile each ICC profile
  content once per document, however many streams carry it.
- **Encryption** (`crypt/`). The Standard security handler (ISO 32000-2
  §7.6): revisions 2–4 derive the file key from the password with MD5 and
  check it against `/U` and `/O` (RC4); revisions 5 and 6 hash the password
  with SHA-256 (and, for 6, the AES/SHA-2 iteration of Algorithm 2.B) and
  unwrap the key from `/UE` or `/OE` with AES-256.  The empty user password
  is tried first, then the caller's password as user and as owner password.
  Every string and stream of an indirect object is decrypted as the object
  is parsed, under the per-object key of Algorithm 1 (RC4, AESV2) or the
  file key (AESV3), by the cipher its crypt filter names (`/StmF`, `/StrF`,
  a stream's own `/Crypt` filter, `/Identity`); cross-reference streams,
  objects inside object streams, the `/Encrypt` dictionary and (under
  `/EncryptMetadata false`) metadata streams are left as written.  Whether
  decryption is permitted at all is the caller's decision
  (`OpenOptions::decrypt_authorized`); a password is only an input to it.
  Public-key encryption (`/Adobe.PubSec`) is not supported and is refused by
  name.
- **Text strings** (`text_string.rs`). `text_string::decode` reads a PDF
  text string (ISO 32000-2 §7.9.2.2): UTF-16BE or UTF-8 after a byte order
  mark, `PDFDocEncoding` otherwise. The language tags of a UTF-16BE string
  (U+001B, a language code, U+001B) are left out of the text. Annotation
  text and outline titles are read through it.

A reference that resolves to nothing is the null object (§7.3.10). For
example, a missing `/Contents` element is skipped and the rest of the page
is drawn.

### 3.5 `rasterrocket-interp`

PDF parsing and operator dispatch. Uses the in-tree `rasterrocket-parser` crate (lazy mmap parser).

**Sub-modules**

```
content/
  tokenizer.rs       — byte-level PDF token scanner; nesting capped at 256
  operands.rs        — operand stack + type coercion
  operator.rs        — Operator: one typed variant per content operator
                       (69, Unknown included)
  mod.rs             — parse(bytes) → Vec<Operator>

intent.rs            — RenderingIntent and IntentSet: the intents a page's
                       marking operators painted under
output_profile.rs    — OutputProfile: a finished page converted to an RGB or
                       gray ICC output profile, compiled once per intent and
                       black-point compensation; a CMYK profile's separation
                       table
output_profile/      — source.rs: the working space as the conversion's
                       source, the intent's adjustments folded in;
                       convert.rs: the conversion, exact to a matrix/TRC
                       destination, a grid over the working cube through a
                       table one; separate.rs: a CMYK profile's separation table;
                       link.rs: one CMYK profile's ink converted to
                       another's; preserve.rs: black preservation in that
                       conversion (PreserveBlack); proof.rs: SoftProof, a
                       press's ink converted to the display space
output_intent.rs     — output intents (§14.11.5): the press a document or
                       page was prepared for; the soft proof's press profile
pcs.rs, pcs/         — the ICC profile connection space and ICC-absolute
                       colorimetry; black.rs: black points (ISO 18619);
                       grid.rs: GridTable, a conversion tabulated over the
                       device cube; lut.rs: ProfileLut, a profile's
                       device ↔ PCS tables evaluated; model.rs:
                       DeviceModel, one direction of a profile's device ↔
                       PCS conversion, its table else its matrix/TRC model;
                       accuracy.rs: the conversions against transicc
working_space.rs     — WorkingSpace: the RGB space pages composite in (sRGB,
                       or the wide one of ROMM RGB primaries)
separation.rs        — CanvasRequest (sRGB, overprint preview, CMYK) and the
                       Separator that turns non-ink colours into ink: the
                       process-ink inverse, a CMYK profile's separation, or
                       the ISO 32000-2 §10.4.2.3 device conversion
separation/          — press.rs: the separation through a CMYK output
                       profile, one table per intent; group.rs: the ink of
                       a group in an ICC CMYK space; group_rgb.rs: the RGB
                       of a group in a CalRGB or non-sRGB ICC space
optional_content.rs  — OptionalContent: the /OCProperties /D configuration
                       resolved once per session for a RenderPurpose; OCG and
                       OCMD (/P, /VE) visibility for BDC /OC, XObject /OC and
                       annotation /OC
page_group.rs        — the page group (§11.4.7): whether a page is painted as
                       an isolated group over white (a knockout page group, or
                       a blend mode reachable from its resources or annotations);
                       page_uses_overprint: whether an ExtGState reachable the
                       same way sets OP or op. Both walk forms to the
                       renderer's form depth
prescan.rs           — classify page content without rendering pixels
rotation.rs          — Rotation: quarter turns added to a page's /Rotate
                       (PageGeometry::rotated)
unsupported.rs       — UnsupportedFeature: ignored features found by a
                       structural scan under a step budget
form_type.rs         — FormType of the catalog's form (AcroForm, XFA)
cache/               — device image-cache helpers + background prefetcher
                       (`cache` feature)

renderer/
  mod.rs             — re-exports PageRenderer, PageView, PageDiagnostics
  gstate.rs          — CTM, graphics state, GStateStack; q depth capped at
                       16 384, q/Q balanced within each nested stream
  color.rs           — colour values → device components (DeviceCMYK via
                       the process-ink model in `color::cmyk`)
  text.rs            — text state (Tc, Tw, Tz, TL, Ts, Tr)
  font_cache/        — font loading; per-page FontCache, per-document
                       DocumentFonts store and GlyphCache; code_to_gid.rs:
                       the code → glyph table of a loaded face; vertical.rs:
                       vertical forms drawn from horizontal glyphs
  document_images.rs — decoded image XObjects shared by the pages of a
                       document, kept from a second page's request on
  document_binding.rs — the one document a per-document store serves
  encodings.rs       — base encodings of Annex D
  fallback.rs        — per-character fallback of a substitute to installed faces
  substitutes.rs     — substitute programs for non-embedded fonts
  system_fonts/      — installed CJK / Arabic / Thai faces; per-character fallback faces
  bundled_fonts.rs   — Noto fallback faces compiled in (`bundled-fonts`)
  page/
    mod.rs           — PageRenderer: construction, execute(), finish()
    target.rs        — PaintTarget: the canvas, working space, ink setup,
                       ink map and group context paints land on, replaced
                       whole by a soft mask's group and an other-space group
    stream.rs        — StreamContext: the resources, pattern matrix, form and
                       pattern depths, active forms and marked content of the
                       content stream being executed, replaced whole by a form;
                       with_resources runs a Type 3 glyph or an annotation's
                       text in other resources and restores them
    shared.rs        — PageShared: the page-wide state every renderer of a
                       page carries (PageMemos, Watchdog, diagnostics, glyph
                       census, trace, warned operators, optional content);
                       for_child / fold_child for cells and glyphs (the
                       watchdog, image filter counts and the failures a
                       child can produce fold into the page's)
    canvas.rs        — PageCanvas: an RGB or an ink (DeviceN8 / DeviceN16)
                       bitmap at 8 or 16 bits; with_canvas! dispatch;
                       InkPattern converts sRGB sources (shadings, tiling
                       cells, images, meshes) to ink
    finished.rs      — FinishedCanvas, the bitmap a canvas finishes as, and
                       its narrowing from 16 to 8 bits
    group_space.rs   — transparency groups composited in their /CS space
                       (ISO 32000-2 §11.3.4, §11.6.6)
    space_convert.rs — pixels converted between canvas spaces (working-space
                       RGB, process and spot ink, a group's own RGB)
    colour_set.rs    — fill and stroke colours, converted under the
                       rendering intent in effect
    depth.rs         — CanvasSample: paint sources and buffers at the
                       canvas's depth; 8-bit sources widened exactly
    band.rs          — PageState: what the renderers of one page's bands
                       share (decoded images, forms, shadings, tiling cells,
                       tint budget, spot slots, diagnostics)
    ink_map.rs       — InkMap: spot colorants of a page assigned to the four
                       spot channels, each with its SpotLut; the
                       ColorantPlan of each Separation / DeviceN space
    image_compositor.rs — image samples onto a page or group bitmap
    view.rs          — PageView: device-space placement and initial CTM
                       (rotation, UserUnit, window)
    operators.rs     — execute_one: one operator → renderer call
    paint.rs         — path painting: colour, clip, fill and stroke
    fill_stroke.rs   — B / B* / b / b* as one object (stroke knocks out fill)
    xobject.rs       — Do: image and form XObjects, form groups
    form_memo.rs     — parsed form XObjects of one page, kept from their
                       second use on
    image_blit.rs    — a decoded image or stencil mask onto the page through
                       the clip, on the CPU or the device blit kernel
    device_blit.rs   — a device-resident image through the blit kernel of the
                       image cache's backend, or read back to the host
    device_page.rs   — record_for_device: a page's paints (fills, strokes,
                       glyphs, images, forms, path clips, soft-masked
                       objects) recorded as PageCommands for the GPU page
                       raster; device_page/: clips.rs, glyphs.rs,
                       images.rs, soft_masks.rs
    diagnostics.rs   — PageDiagnostics, DevicePage, ImageFailure, RenderAbort
    text_census.rs   — GlyphCounts: shown glyphs by text rendering mode, or
                       by why a glyph cannot mark the page
    devices.rs       — Devices: the GPU decoders, compute backends and image
                       cache a renderer holds (none on a child renderer)
    text.rs          — show_text: a string's glyph layout, by code or by
                       shaped run
    text_layout.rs   — glyph positions of a shown string and of its shaped
                       runs, chains of runs fitted as one
    text_glyphs.rs   — a shown string's glyphs filled, stroked and clipped
                       as its rendering mode requires
    text_context.rs  — the neighbouring strings on a baseline that are a
                       string's shaping context
    text_stroke.rs   — per-glyph stroke coverage of stroked text (Tr 1, 2, 5, 6)
    type3.rs         — show_text_type3; coverage cache of d1 glyphs
    text_ops.rs      — text-space arithmetic shared by show_text and TJ
    text_shaping.rs  — runs of substitute-drawn text shaped with the face's
                       GSUB/GPOS
    annotations/
      mod.rs         — annotation appearance streams: /F flags, /OC,
                       appearance state, Algorithm 8.1 fit, NoRotate;
                       synthesised appearances drawn as forms, in
                       resources built once per pass for each font
      markup.rs      — appearances synthesised for markup annotations
                       without /AP /N, from geometry and colours
      widget.rs      — appearances synthesised for form field widgets
                       (text, choice, check/radio, push button) from /V,
                       /DA, /MK (with its /R rotation) and /AcroForm /DR,
                       when /AP /N is absent or, for text and choice
                       fields, /NeedAppearances is set
      free_text.rs   — appearances synthesised for FreeText without /AP /N:
                       /C fill, border in the /DA colour, /Contents (else
                       the plain text of /RC) wrapped in the /RD box,
                       aligned by /Q; /CL callout with its /LE ending
      popup.rs       — pop-ups: drawn only when /Open; without /AP /N, a
                       window holding the parent's /T and /Contents
      line_ending.rs — /LE line endings (arrows, square, circle, diamond,
                       butt, slash) in a frame along the line
      text.rs        — /DA parsing, the /DR-derived resources, text strings
                       and rich text reduced to plain text
      typeset.rs     — Unicode text set as runs of codes in font resources;
                       line wrapping and layout; each line in visual
                       order (UAX #9), mirrored at right-to-left levels
      encoder.rs     — Unicode → codes of a font (inverse of its encoding,
                       ToUnicode or collection); CJK fallback Type 0 fonts
                       for characters the /DA font cannot encode
      content.rs     — object access and content-stream fragments shared
                       by the synthesised appearances
    patterns.rs      — tiling patterns on the pattern lattice
    pattern_memo.rs  — resolved shadings and tiling cells of one page
    shading_paint.rs — `sh` and shading patterns
    soft_mask.rs     — ExtGState SMask: luminosity / alpha masks; one
                       object's painting under the mask in effect
    knockout.rs      — one object's painting in a knockout group
    pixel_rect.rs    — device-pixel rectangles (group and snapshot bounds)
    image_sampler.rs — fixed-point sampling grid; nearest / bilinear
    image_reduce.rs  — area-averaging of minified images
    image_hairline.rs — an image thinner than a device pixel widened to one
    trace/           — the paint trace: one line of text per painting
                       operation (rasterrocket::dev::paint_trace)
    image_memo.rs    — decoded images of one page: XObjects by object,
                       inline images by context and bytes

resources/
  mod.rs             — PageResources; lazy resolve_*
  page_resources.rs  — the resource dictionaries in effect for a content
                       stream; named-resource lookup
  dict_view.rs       — DictView: typed readers of a dictionary that follow
                       indirect references in values and array elements
  ext_gstate.rs      — ExtGState dictionaries: the parameters `gs` sets
  black_generation.rs — BG / UCR black generation and undercolour removal
                       (§8.4.5, §10.4.2)
  transparency_group.rs — transparency group dictionaries of forms and pages
  font/              — font dictionaries and descriptors; cid.rs: Type 0
                       fonts, CIDToGIDMap, W / W2 metrics; type3.rs: Type 3
                       fonts, each CharProc parsed once
  font_substitute.rs — typeface class of a non-embedded font
  cmap.rs            — CMap / ToUnicode parsing
  cmap_predefined.rs — predefined CMaps compiled into the binary
  colorspace.rs      — colour-space taxonomy for `cs` / `CS`; Separation /
                       DeviceN tint transforms, Indexed lookups, `/None`
                       colorants, DefaultGray / DefaultRGB / DefaultCMYK
                       (selected per resource context, memoised in
                       `PageResources`)
  colorspace/
    cal.rs           — CalGray / CalRGB through WhitePoint, Gamma, Matrix
    icc.rs           — ICCBased compiled once per document: matrix/TRC
                       shaper (black-point compensation and the absolute
                       intent folded into its curves and matrix), or a
                       gray, RGB, Lab, XYZ or CMYK device → PCS table
                       tabulated on a grid, else `/Alternate`
    lab.rs           — Lab through Range and WhitePoint, Bradford-adapted
                       to D65
  icc_shaper.rs      — matrix/TRC ICC input profiles evaluated to sRGB
  lattice.rs         — multilinear interpolation corners over a regular grid
  tiling.rs          — Type 1 tiling pattern dictionaries
  transfer.rs        — ExtGState /TR and /TR2 tabulated to 256-entry tables,
                       applied to painted colours and image samples
  shading/           — shading types 1–7 (a Type 1 function is evaluated
                       only at the lattice points that interpolate a pixel
                       of the clip or painted object)
    gouraud.rs       — Type 4 / 5 triangle meshes
    patch/           — Type 6 / 7 patch meshes
    stream.rs        — packed mesh vertex data
    mesh.rs          — vertex colours; at most 2^22 triangles per mesh
    triangles.rs     — mesh triangles indexed by device row
    function.rs      — PDF functions compiled once per document, evaluated
                       by arithmetic (Types 0, 2, 3, 4)
    function/        — sampled.rs (Type 0), postscript.rs (Type 4)
  image/
    mod.rs           — ImageDescriptor; XObject resolution
    dispatch.rs      — filter chain → samples → colour conversion (images
                       and masks)
    raw.rs           — raw / Flate samples expanded to one byte each
    error.rs         — DecodeError: why an image's samples were not decoded
                       (transport filters, filter, depth, budget, codec)
    bitpack.rs       — 1/2/4/16-bpc expansion
    codecs/          — dct/, jpx/ (device.rs: the nvJPEG2000 path),
                       ccitt.rs, jbig2.rs; JPX decodes at
                       `ImageRequest::draw_size` unless masked; CMYK/YCCK
                       JPEG samples are ink; dct/stream.rs reads the frame
                       header that routes and budgets a JPEG and repairs
                       two producer faults before any decoder reads it
    icc_device.rs    — ICC CMYK → RGB through the profile's lookup table on
                       the session's backend (see §3.6)
    colorspace/      — ImageColour: the samples' colour space and their
                       conversion to gray / RGB
    smask.rs         — SMask decode and /Matte removal
    inline.rs        — BI … ID … EI; data length from the dictionary, a
                       named colour space resolved through the resources
```

**Image colour** (`resources/image/colorspace/`)

Every codec yields samples in the image's own colour space, before
`/Decode`: stencil bytes, or `n` bytes per pixel.  `ImageColour`, resolved
once per image from the dictionary and the `/ColorSpace` resources in
effect, converts them through the same `ColorSpace` conversions the fill
operators use, so an image is drawn exactly as a fill of the same colour
would be: `CalRGB` and `CalGray` parameters, Lab, ICC profiles (matrix/TRC
as a shaper, a table-based one through a grid tabulated from its
device → PCS table, an unusable one through its `/Alternate`), `Separation` / `DeviceN` tint transforms, `Indexed`
palettes, and the `/Default*` space of a device space.  A one-component
image converts through a 256-entry table with `/Decode` folded in, kept one
byte per pixel when every entry is neutral; three- and four-component
images remap `/Decode` at 8 bits and then convert (a shaper, a profile
transform, the device CMYK model, or a memoised per-pixel conversion for Lab
and `DeviceN`).  An image whose colorants are all `/None` is not drawn.
A JPEG 2000 image whose dictionary names no colour space converts through
the ICC profile of its `colr` box, when it has one.  Colour-key masks are
compared with the samples before any of this.

**Image decode budget** (`resources/image/limits.rs`)

An image's sides may each reach `MAX_IMAGE_SIDE` (131 071), and its
decoded samples `width × height × components` may reach
`MAX_DECODED_BYTES` (1 GiB); a larger image is refused before anything is
decoded or allocated and reported as a decode failure, so a hostile
dictionary cannot drive the process to an allocation abort.  Within the
budget every sample buffer the decoders and the colour conversion create
is reserved fallibly: an allocation the machine cannot satisfy fails the
image, not the process.

**Ink canvas** (`renderer/page/canvas.rs`, `ink_map.rs`)

A page simulated under overprint is painted in `[C, M, Y, K, S0..S3]`
ink and converted to sRGB once finished. The first four distinct spot
colorants met on the page take the four spot slots; the `InkMap` is shared
by the renderers of the page's tiling cells and Type 3 glyphs, so a spot
takes one slot throughout the page. Each `Separation` / `DeviceN` space
resolves once per page into a `ColorantPlan`: the channels each component
paints, or, when its spots do not all hold a slot, the process ink of its
alternate colour (listed in `PageDiagnostics::unslotted_spots`). Solid
colours, shadings (their ramps and mesh vertices carry ink samples) and
sampled images (their tints resampled beside the sRGB samples) paint
through the plan, so they write only their colorants' channels and leave
the others to the overprint mask. A coloured tiling cell is rasterised on
an ink child canvas, and the tile paints the union of the channels its
paints wrote at the pixels the cell covers (a paint that reaches none,
outside the cell's `BBox` or clipped away, adds none), narrowed at each
pixel to those written there when they differ. An ICC-based CMYK solid colour paints the process ink that
reproduces the profile's sRGB colour (`color::cmyk::ink_reproducing`,
memoised per page), keeping its zero components zero. Transfer functions
act on ink as on the additive complement: red, green and blue on C, M and
Y, gray on K and the spots; ink derived from sRGB is converted first and
then mapped. The device blit's samples go through the image compositor's ink
conversion, so it produces the CPU's ink bytes.

The same canvas serves CMYK output (`CanvasRequest::Cmyk`): overprint is
simulated only when the session asks for it, and the finished page is its
process ink with the slotted spots folded in (`FinishedCanvas::Cmyk8` /
`Cmyk16`). `DeviceCMYK`, `ICCBased` CMYK and the process colorants of
`Separation` / `DeviceN` colours keep their values; every other colour is
separated as it is painted, through the CMYK output profile's table
(`OutputProfile::separation`) or the ISO 32000-2 §10.4.2.3 device conversion.

**16 bits per sample** (`renderer/page/depth.rs`). A page canvas, RGB or ink,
holds 8- or 16-bit samples, chosen per render. Shadings evaluate straight to
16 bits, mesh shadings subdivide to a tolerance of the canvas's depth,
images of more than 8 bits decode at 16 bits, and soft masks, groups and
blend modes composite at the canvas's depth.

**Bands** (`renderer/page/band.rs`). A page rendered in bands is drawn by
one renderer per band window over the whole content stream; `PageState`
carries what one renderer decoded and resolved to the next, so each image is
decoded once per page, spot slots are assigned as in the whole-page render,
and the page reports one set of diagnostics. Every matrix a renderer holds
maps into the whole page's device space, and a device coordinate is moved
into the window by the window's integer origin, an exact subtraction for a
point at or past that origin (`view::page_to_window`). A fill's path is
moved point by point; a stroke is built under the whole page's matrix and
its outline moved by the same integers (`PageRenderer::stroke_shape`), so
its edges are rounded as the whole page's are.

**Fonts** (`renderer/font_cache/` and its neighbours)

- **Embedded programs.** A font with an embedded program draws it. Simple
  fonts map code → glyph through `/Encoding` and `/Differences` over a base
  encoding (`renderer/encodings.rs`, the tables of Annex D), then the program's
  own cmap or glyph names.
- **Substitutes for non-embedded fonts.** `resources/font_substitute.rs`
  classifies a non-embedded font as sans-serif, serif or monospaced, regular,
  bold, italic or bold italic. The class is read from `/BaseFont` first and
  from the descriptor's `/Flags`, `/FontWeight` and `/ItalicAngle` where the
  name is silent. `renderer/substitutes.rs` then picks an installed
  metric-compatible face (Liberation, Arial, Times New Roman, Courier New)
  when one is found. Otherwise it uses the base-14 face compiled into the
  binary (`crates/pdf_interp/fonts/foxit/`, BSD-3). Symbol and ZapfDingbats
  always draw with their compiled-in faces and built-in encodings.
- **Installed fonts.** A `FontLibrary` (`renderer/system_fonts/`) walks
  the session's font directories (`SessionConfig::font_dirs`, from
  `RROCKET_FONT_DIR` by default), then, unless `SessionConfig::system_fonts`
  is off, the standard font directories of the build target (the Windows
  and macOS ones only on those targets), on first use, and indexes every
  sfnt face by family and `OS/2` code-page range. One walk lists the font
  files of a library: a directory reached through several paths or a
  symbolic link is read once (keyed by device and inode on Unix), and the
  walk stops at 10 000 directories with a warning. The installed
  metric-compatible substitutes are looked up in the same listing. Libraries are shared
  process-wide per directory list and switch; each holds its parsed
  programs, fallback rankings and installed substitutes.
- **Scripts the bundled faces do not cover.** For CJK, Arabic and Thai the
  library selects a face by script, serif class, weight and slant. A non-embedded CID
  font whose ordering is Japan1, GB1, CNS1 or Korea1 maps CID → Unicode →
  glyph in that face.
- **Per-character fallback.** A code whose Unicode value is known (its
  glyph name in a simple font; its CID in a known collection, or its
  `ToUnicode` entry, in a composite font) and which the substitute cannot
  draw is drawn from the first installed face, ranked by serif class,
  per-script preference, weight and slant, whose `cmap` maps it. A face's
  `cmap` coverage is read when a lookup first reaches it. Resolution is
  lazy (`renderer/fallback.rs`): the codes a text operator shows are
  looked up before its glyph loop, each character once per font, and the
  fallback face is loaded at the font's matrix. Every script an installed
  font covers draws, whatever the font's classified script.
- **Bundled fallback faces.** With the `bundled-fonts` feature (on by
  default in `rasterrocket` and the CLI), Noto subsets for Greek and
  Cyrillic, Hebrew, Arabic, Devanagari, Thai, Bengali, Tamil, Armenian,
  Georgian and Ethiopic (sans-serif and serif) and three symbol faces are
  compiled in (`crates/pdf_interp/fonts/noto/`, zlib-compressed, ~0.75 MB;
  `renderer/bundled_fonts.rs`). They are the last resort of the
  per-character fallback, after every installed face. The faces of scripts
  that need shaping keep their layout features; the Devanagari, Bengali
  and Tamil faces also carry U+25CC, the dotted circle the shaper inserts
  for a broken cluster, and the Bengali and Tamil ones the danda and
  double danda.
- **Shaping.** In a string shown with a substitute, the codes of a run in a
  script that needs shaping (right-to-left: Hebrew, Arabic, Syriac and
  neighbours; left-to-right: the Indic scripts, Thai, Lao, Tibetan, Myanmar,
  Khmer, Mongolian) drawn by one face are shaped together with that face's
  `GSUB`/`GPOS` (`renderer/page/text_shaping.rs`, through the harfrust fork
  in `crates/harfrust`). A right-to-left run, in visual order in the string,
  is reversed to logical order first. The shaped glyphs fill the advance
  the document gives the run's codes, condensed when wider and centred when
  narrower, so the pen moves exactly as without shaping. A run never
  crosses a show string, but the characters of the strings shown next to
  it on its baseline (`renderer/page/text_context.rs`: the next string read
  ahead, the previous one kept; both in the same content stream, at most
  0.1 em apart or 0.5 em overlapping, separated only by operators that change the text state, the colour or
  marked content) are its shaping context, so a word split between strings
  joins across the split.
- **Composite fonts.** `resources/cmap.rs` parses `CMap` streams: codespace
  ranges of mixed width, `usecmap`, and `ToUnicode`. The predefined `CMaps`
  of ISO 32000-2 Table 116 are compressed into the binary
  (`crates/pdf_interp/cmaps/*.z`) and parsed on first use
  (`resources/cmap_predefined.rs`).
- **Vertical writing.** With `WMode 1` the glyph origin moves by the
  descendant's `/W2` / `/DW2` metrics and the pen advances down by `w1y`.
  Substitute faces take their vertical glyph forms from GSUB, as do the
  vertical-form CIDs of a collection (those only its `UCS2-V` `CMap`
  reaches), in either writing mode. A collection CID keeps every code
  point that maps to it and draws the first the substitute maps.
- **Stroked text.** In the stroking render modes, under a solid, opaque,
  undashed stroke in the normal blend mode with antialiasing on, each
  glyph's stroke is rendered once into coverage at its quarter-pixel phase
  (`renderer/page/text_stroke.rs`), kept in the document glyph cache under
  a face identifier derived from the face and the stroke parameters, and
  composited in the stroke colour. Any other stroke strokes the union of
  the run's device-space outlines as a path.
- **Type 3 glyphs.** A `CharProc` runs per glyph under the glyph-to-device
  matrix. A `d1` glyph of an indirect font, shown with an opaque colour in
  the normal blend mode, is a stencil: its coverage is rendered once per
  matrix and 1/16-pixel phase by running the `CharProc` in a child renderer
  onto a transparent bitmap sized from the declared bounding box, kept in
  the document glyph cache and composited in the fill colour. Content that
  reaches the bitmap's margin runs directly instead.
- **Sharing.** Descriptors, parsed programs, code → glyph tables and glyph
  bitmaps of indirect font dictionaries live in a `DocumentFonts` store
  shared by every page of a document, which holds fonts up to
  `DOCUMENT_FONT_BUDGET` (128 MiB) bytes and drops those least recently
  selected past it; a dropped font is resolved again on its next
  selection. Installed substitute and fallback
  programs are shared by every document of a font library, compiled-in
  substitutes process-wide.

**PageResources** — holds an immutable reference to the `rasterrocket_parser::Document`. All resource
resolution is stateless and on-demand; no per-page pre-computation. This
makes unit testing straightforward: inject a `Document` and page `ObjectId`.

**GPU integration points** (feature-gated; `renderer/page/device_blit.rs`,
`device_page.rs`, `resources/image/icc_device.rs`, the thresholds in
`resources/image/thresholds.rs`)
- DCTDecode: `gpu::NvJpegDecoder::decode_sync()` if pixels ≥
  `GPU_JPEG_THRESHOLD_PX` (dormant: `u32::MAX`)
- JPXDecode: `gpu::NvJpeg2kDecoder::decode_sync()` if pixels ≥
  `GPU_JPEG2K_ATTACHED_THRESHOLD_PX` (2 097 152) for the decoder `ForceCuda`
  attaches, or `GPU_JPEG2K_THRESHOLD_PX` (dormant: `u32::MAX`, so no
  decoder is built) under `Auto`; `PDF_RASTER_JPX_THRESHOLD` overrides both;
  under either only when the draw does not reduce the image to half its
  size or less on both axes (the CPU decoder then skips a resolution level
  the device would decode), and under `Auto` the thread's decoder is then
  built on demand
- ICC CMYK→RGB: with a GPU backend in the session, an image of at least
  `GPU_ICC_CLUT_THRESHOLD` pixels (128 000; `PDF_RASTER_ICC_CLUT_THRESHOLD`
  overrides) whose conversion is tabulated converts through the table's
  grid (`color::grid::CmykGrid`) by `gpu::backend::icc_clut` on the
  device, which interpolates it in the integer arithmetic of the CPU
  conversion, to 8-bit samples or, through `gpu::backend::icc_clut16`, to
  16-bit ones where the CPU converts the samples widened at 16 bits. The
  Vulkan or Direct3D 12 backend converts when the session holds one (a
  session holds at most one of them), otherwise CUDA. Smaller images, and
  those the device declines or fails, convert on the CPU, so a GPU
  session's output is a CPU session's byte for byte. A Vulkan or Direct3D
  12 device that fails a one-time exactness probe
  (`VulkanBackend::icc_clut_is_exact`, `D3d12Backend::icc_clut_is_exact`)
  is not used.
- Image blit: an image held in the device image cache is sampled by the
  blit kernel of the cache's backend and composited on the host; a draw
  that reduces the image, or a blit that does not start, draws through the
  image's host copy.
- Whole page: `PageRenderer::record_for_device` (see §3.6, *Page raster*).

GPU decoders, CUDA streams, page-locked staging buffers and the NPP rotator live in
thread-local storage on rayon worker threads (one set per thread). They are torn down
eagerly via a `rasterrocket::release_gpu_thread_state()` broadcast before the rayon
pool drops — this avoids the CUDA driver teardown race at process exit. A thread's
stream or staging set on a context whose `GpuCtx` has dropped is also dropped when the
thread next creates one (`gpu::live`).

The CUDA context (`GpuCtx`) and the Vulkan and Direct3D 12 backends are held weakly by
process-wide registries (`registry::shared`; one per API for the page backends,
`SessionDevice::registry`): sessions alive at once share them, the last to drop
destroys them, and a `DeviceHold` keeps them open across sessions.

**Error handling**
- Malformed operators — silently discarded (lenient parsing; real PDFs have junk)
- Missing resources — the operator naming one draws nothing; a font name the
  resources do not define draws in Helvetica and is listed in
  `PageDiagnostics::missing_fonts`
- JavaScript — **not** an error. There is no JavaScript engine and `/JS` is never
  decoded, so a script's structural presence cannot change the static render.
  Detection is structural (`/S /JavaScript` only) and emits a loud `WARN` per
  entry point; the document opens and renders normally. The catalog entry
  points, the `/AcroForm /Fields` tree through `/Kids` included, are checked
  at open; page `/AA`, annotation `/A`/`/AA` and each widget's `/Parent`
  chain are checked per rendered page, warned once per session
  (`ScriptLocation`; the field hierarchy is walked at most 64 levels, each
  object once).  `unsupported.rs` reports
  every ignored feature as a typed `UnsupportedFeature`: per document
  (`document_unsupported_features`: catalog JavaScript, XFA, portable
  collection), returned by `RasterSession::unsupported_features`, and per
  page (`page_unsupported_features`: page and annotation JavaScript, 3D and
  multimedia annotations), in `PageDiagnostics::unsupported_features` from
  a render and from a prescan. Detection reads only dictionary keys and
  `/S` / `/Subtype` names, never a script, model or media stream, and each
  scan is bounded by a step budget. `InterpError` (`#[non_exhaustive]`) has no
  `JavaScript` variant — its variants are `Pdf`, `PageOutOfRange` and
  `InvalidPageGeometry`.
- XFA — not processed. `form_type.rs` classifies the catalog's form
  (`/AcroForm`, `/XFA`, `/NeedsRendering`) as `FormType`; a dynamic XFA form
  warns once at open, and the type is carried on the session and in every
  page's `PageDiagnostics::form_type`.

### 3.6 `gpu`

GPU compute kernels (CUDA, Vulkan, Direct3D 12), CUDA decoders, and VA-API
decoders.  Not linked unless at least one of `nvjpeg`, `nvjpeg2k`, `vaapi`,
`gpu-icc`, `gpu-deskew`, `cache`, `vulkan`, `d3d12` or `gpu-validation` is
active.

**Backend abstraction.**  `crates/gpu/src/backend/` factors the per-page state
machine out of `GpuCtx`:

```text
GpuBackend trait          (backend/mod.rs)
├── CudaBackend           (backend/cuda/)   — wraps GpuCtx + per-page recorder
├── VulkanBackend         (backend/vulkan/) — ash 0.38 + gpu-allocator + slangc-compiled SPIR-V
└── D3d12Backend          (backend/d3d12/)  — windows 0.62 + slangc → HLSL → dxc-compiled DXIL (Windows)

PageDevice: GpuBackend    (backend/page_device.rs) — whole-page raster; VulkanBackend, D3d12Backend, CudaBackend (`cuda` feature)
```

The trait surface is `begin_page → record_* → submit_page → wait_page`
(`run_page` wraps the four and abandons a page whose step fails), with two
kernel `record_*` methods (blit, ICC CLUT), the copy and zero-fill records, `alloc_device` / `alloc_host_pinned`
/ `upload` / `download`, and `scratch()`.  GATs (`type DeviceBuffer`) make it
usable only as a generic parameter, not `dyn` — callers monomorphise per
backend; the trait is sealed to the three backends of the crate.  The
backend-generic operations (`backend::blit_image`, `backend::icc_clut`) each
run as one page: uploads, kernel and download.
Their device buffers come from the backend's `DeviceScratch`, one
`ScratchPool` per operation, which lends a scratch to each operation in
flight and keeps it, at the largest size it served, for later pages.  The
renderer holds `Option<Arc<GpuCtx>>` for CUDA, `Option<Arc<VulkanBackend>>`
for Vulkan and `Option<Arc<D3d12Backend>>` for Direct3D 12 as parallel
fields (`renderer/page/devices.rs`), and the image cache as the
backend-erased `gpu::cache::ImageCache`.

**`GpuCtx`** (CUDA) — one per device (`SessionConfig::cuda_device`, an
ordinal or a name substring resolved to an ordinal before the registry
lookup; device 0 without one), holds the CUDA context and all compiled
PTX kernels as `cudarc` modules, one module per PTX file.  Shared via
`Arc<GpuCtx>`.  `cudarc` is pinned to the `cuda-13030` driver-API binding,
so a CUDA 13.x driver is required.  The CUDA blit's page buffers are lent
from a pool on the context.  After any failed operation the context is
synchronised; an error that leaves a CUDA context unusable (an illegal
address, a launch failure or timeout, an uncorrectable ECC error) latches
it lost (`GpuCtx::is_lost`, `gpu::lost`): its ICC conversion, blit, page
buffers and `CudaBackend` then refuse work, the renderer converts and
draws on the CPU, and a later session is not given the context.

**`VulkanBackend`** — one per device, shared by every session naming it by any
selector (`SessionConfig::vulkan_device`, an entry of `gpu_devices`, or none:
a selector is resolved to its device index before the registry lookup, and a
backend opened for the automatically ranked device on a device that already
has one is dropped for the live one); uses the process's Vulkan instance
(created by the first backend and never destroyed, so the loader stays
loaded), picks a device
(an index or a name substring when selected, otherwise ranked discrete >
integrated > virtual > CPU), creates a single compute queue, and lazy-loads
SPIR-V → `VkPipeline` per kernel.  Backends open and tear down one at a
time across the process (`device::lifecycle`), never while another is
opening or being destroyed.  Persistent `VkPipelineCache` blob at
`$XDG_CACHE_HOME/rasterrocket/vulkan_pipeline_cache-<vendor>-<device>-<driver>-<uuid>.bin`
across runs, one file per device and driver, replaced by rename.  Shared
via `Arc<VulkanBackend>`.  The renderer dispatches the ICC grid conversion
and the cached-image blit through it, and it renders whole pages through
`PageDevice` (*Page raster* below).  On Linux and Android a page's canvas is
faulted in (`MADV_POPULATE_WRITE`, `backend/vulkan/host_pages.rs`) before
the page's device buffers are allocated, so the canvas takes the free huge
pages first; elsewhere it faults in on first write.  A failed wait on a
page, a transfer or the device marks the backend lost: it refuses further
work, leaks the buffers freed meanwhile and, dropped without a confirmed
drain, leaks its device rather than destroy it under running work, as the
Direct3D 12 backend does.  ICC and blit dispatches bind only the range the
kernel addresses, and pooled buffers stop growing at
`GpuBackend::max_binding_bytes` (`maxStorageBufferRange`).

**`D3d12Backend`** (`d3d12` feature, Windows only; the adapter selection of
`backend/d3d12/select.rs` is plain data and builds and is tested on every
host) — one per adapter, however a selector names it (`SessionConfig::d3d12_device`: an index or
a name substring over DXGI's high-performance enumeration order, or `warp`),
opened only under `BackendPolicy::ForceD3d12`; `Auto` never opens it.
Without a selector it takes the first usable hardware adapter with dedicated
video memory, else the first usable hardware adapter; it needs shader model
6.0. The WARP software adapter is named only by `warp` or its own listed
index: it is never chosen automatically and never included in
`gpu_devices` `all`. The backend creates one compute queue and a root
signature and pipeline state per kernel, and runs the same Slang kernels
compiled to DXIL: the ICC grid conversion (after the same exactness check,
`D3d12Backend::icc_clut_is_exact`), the image cache and its blit, and the
page raster. Buffers are committed resources (the DEFAULT heap on the
device, the UPLOAD and READBACK heaps for transfers). A view holds at most
2^27 elements, so a page or an input past that is a
`BackendError::DeviceLimit` and renders on the CPU.
`PDF_RASTER_D3D12_DEBUG=1` enables the debug layer; the device then keeps
its info queue, and a stored validation error fails the page or transfer
that reads it. Tested on an RTX 5070,
an AMD Radeon iGPU and WARP 1.0.22 under Windows 11; untested on Intel
adapters.

**`PageDevice`** (`backend/page_device.rs`) is the whole-page interface the
three page backends implement: device selection without opening
(`check_selector`, `resolve_devices`, `usable_gpus`; `open` opens one),
`render_page` and `render_page_timed` (the latter returns `PageTimes`: the
host stages, and the device stages measured by timestamps), `page_paths`
(64-bit integers in kernels: `shaderInt64` on Vulkan, `Int64ShaderOps` on
Direct3D 12, always on CUDA), `page_mean` (an exponentially weighted mean of the time a page
raster holds the device, the newest weighing 1/8), and `retires_device`
(every error but `DeviceLimit` and `OutOfMemory`, which concern the page
alone). Concurrent `render_page` calls stage their inputs and read their
pixels in parallel, each in one of three buffer sets kept between pages,
and run on the device one at a time. `rasterrocket` builds on it through
`SessionDevice` (`device_init.rs`: the API's selector, registry and forcing
policy) and `SessionDevicePages` (`device_pages/`: Vulkan under `Auto` and
`ForceVulkan`, Direct3D 12 under `ForceD3d12`, CUDA under `ForceCuda`; §3.7).
The CUDA page device (`backend/cuda/page.rs`) runs the same Slang kernels,
compiled to CUDA C++ by `slangc` and to PTX by nvcc
(`build_support/cuda_page_build.rs`), on the calling thread's stream.  A
kernel reads its push constants' device address and each buffer's address
and element count from the module constant `SLANG_globalParams`, at the
offsets of `kernels/cuda_params.rs` (checked against slangc's reflection at
build time); one constant serves every launch of a module, so a band writes
it, launches and waits under the backend's page lock.  The device stages are
timed by CUDA events.  A band's pixels are bounded by 4 GiB (the kernels'
32-bit indices) and the device memory `cuMemGetInfo` reports free beside
the inputs; `CUDA_ERROR_OUT_OF_MEMORY` is `BackendError::OutOfMemory`.

**Backend start-up under `Auto`.**  A session under `BackendPolicy::Auto`
initialises no GPU backend, image cache or nvJPEG decoder: it renders on the
CPU, except JPEG 2000 images for which, when `PDF_RASTER_JPX_THRESHOLD` sets a
pixel area, a thread's nvJPEG2000 decoder is built on demand, and the
Vulkan devices of `gpu_pages` are opened when the first page that may render
on one is reached.  `ForceCuda` / `ForceVulkan` / `ForceD3d12` initialise
their backend.

**Kernel inventory** (`kernels/kernel_list.rs`).  Two kernel sources exist in
**both** `.cu` (CUDA, compiled to PTX by `nvcc`) and `.slang` (compiled by
`slangc` to SPIR-V under the `vulkan` feature, to HLSL, then DXIL by
`dxc`, under `d3d12`, and the Slang-only kernels to CUDA C++, then PTX by
nvcc, under `cuda`); `page_raster` exists in Slang only, compiled as
`page_raster` and `page_raster_paths` (and, for the tests only,
`page_raster_paths_poisoned`, with `FLOOR_DIV_POISON`), and the test-only
`floor_div_probe` kernels check the 64-bit floor division (`floor_div.slang`) the paths
kernel uses.

| Kernel | CUDA file | Slang file | Operation | Threshold |
|---|---|---|---|---|
| `icc_cmyk_clut` | icc_clut.cu | icc_clut.slang | ICC CMYK→RGB through a tabulated conversion's grid, in its simplices in integers (byte-identical to `CmykGrid::convert`) | 128 000 px |
| `icc_cmyk_matrix` | icc_clut.cu | — | profile-free CMYK→RGB by the process-ink model; not dispatched by the renderer | — |
| `blit_image` | blit_image.cu | blit_image.slang | Cached-image sampling onto an RGBA target (`cache` feature) | always |
| `page_raster` | — | page_raster.slang (+ page_image.slang, page_modifiers.slang, page_groups.slang) | Whole page from a `PageCommands` list, one workgroup per 16-px tile: coverage tables, glyph masks, images, path clips, soft-masked objects and transparency groups | `gpu_pages`, device without 64-bit integers |
| `page_raster_paths` | — | page_raster.slang with `PAGE_PATHS` | As `page_raster`, and computes the exact-area coverage of outlines with the CPU rasteriser's integer walk; needs 64-bit integers | `gpu_pages`, device with 64-bit integers |

Six kernel-level parity tests in `crates/gpu/tests/cu_vs_slang_parity.rs` (the
ICC grid and five blit cases) run the Vulkan kernel against the CUDA kernel
or the host evaluator and require byte-equal output; the page-device tests
(`backend/page_device/`) run on each page backend the build tests and
compare it with the host model of the page raster.

**Page raster** (`gpu::page`, `backend/page_job.rs`, `backend/vulkan/page.rs`,
`backend/d3d12/page.rs`, `backend/cuda/page.rs`; `PageDevice`).  A
`PageCommands` list holds a page as paint commands over an opaque RGB page
of 8 or 16 bits per sample, each limited to an inclusive pixel rectangle and
painted in push order: one colour at a constant alpha whose per-pixel
coverage is a coverage table the CPU's exact-area rasteriser computed
(`CoverageRows`), a closed outline whose coverage the device computes with
that rasteriser's integer walk (`AreaPath`), or a coverage mask the page
holds once and any number of commands place (`MaskId`, the glyph cache's
bitmaps); or an image sampled per pixel through the CPU image sampler's
tables (`ImageDraw`).  A command may be clipped by the coverage tables of
the CPU's path-clip regions (`ClipId`), and the commands of an object
painted under a soft mask are blended back toward the pixels before them by
the mask's plane (`PlaneId`).  Tables, outlines, masks and samples are
copied into shared flat arrays, and the device inputs, binning included,
are bounded by `PAGE_COMMANDS_MAX_BYTES` (128 MiB): a push past it fails
and leaves the list unchanged.  The host bins the commands into 16-pixel
tiles (`PageCommands::bin`); an outline's tile lists the segments that may
deposit a cell in it and its backdrop, and an outline tile covered fully
and opaquely hides the items below it.  `PageDevice::render_page` stages
the inputs, runs one workgroup per tile that walks its items in order and
composites each pixel as the CPU's `aa` pipe (or, for an image at full
opacity, the CPU's direct image composite) does, and reads the page back,
in one submission and one wait.  A page with outlines zeroes its status
words first; a division the outline walk could not complete exactly
(`floor_div.slang`) fails the page with `BackendError::KernelFault` before
any pixel is copied.  Outlines need 64-bit integers in kernels
(`page_raster_paths`); on a device without them an outline is recorded as
its coverage table and the page runs `page_raster`, and so is an outline
past the device's integer range (`PATH_COORD_LIMIT`, `PATH_SEGMENTS`,
`PATH_TILE_SEGMENTS`).  `gpu::page::reference`
is the host model of the kernel, independent of the backend.

The interpreter records a page (`PageRenderer::record_for_device`,
`renderer/page/device_page.rs` and its `glyphs`, `images`, `clips`,
`soft_masks` and `groups` modules) instead of painting it.  A fill or stroke of a solid
colour is appended as the outlines the CPU's rasteriser would rasterise
(`raster::fill::aa_fill_outlines`, `raster::aa_stroke_outline`), an opaque
hairline as the runs it paints (`raster::hairline_runs`); a glyph drawn from
a cached coverage bitmap (cached glyph strokes and cached Type 3 glyphs
included) as a mask command; an image, inline image or stencil mask, which
the CPU decodes, colour-converts and downsamples as usual, as an image
command; a form `XObject` or annotation appearance as the paints of its
content; a path clip as its regions' coverage tables, the clipping text
modes 4–7 becoming ordinary path clips at `ET`; a soft mask as the plane
the CPU renders when `gs` sets it, holding only its non-uniform part.  A
transparency-group form is recorded as a group (`PageCommands::begin_group`
… `end_group`, `page/group.rs`): its content's commands, recorded under the
state the CPU paints the group's bitmap with (the region
`GroupParams::within` gives, the clip within it, alpha constants at 1,
`Normal`, no soft mask), carry the group's stamp, and its record holds its
parent, its depth, the alpha it composites at and, for a group drawn on the
page under a soft mask, the mask's plane and the rectangle the CPU blends
back (the region within the clip rectangle left when the content has
executed).  The kernel (`page_groups.slang`) keeps, per pixel, the colour
and alpha of each open group, at most four (`PAGE_GROUP_DEPTH`): a command
of a group composites onto that group's pixel with the arithmetic of the
CPU's pipe on a bitmap with alpha, and a group that closes composites its
pixel onto the one below with its alpha as the shape, then blends back by
its mask; an isolated and a non-isolated group composite alike, each from a
transparent pixel.  A paint outside that model — a pattern or shading, a
blend mode other than `Normal`, a Type 3 glyph whose CharProc runs, a
translucent hairline or translucent fill-and-stroke, a transfer function on
an image, a knockout group ("knockout group"), a gray group on an RGB canvas
("gray transparency group"), a group of another colour space than the
canvas's ("transparency group colour space"), a fifth nested group
("transparency group depth"), a soft mask applying to an object or to a
group inside a group ("soft mask in transparency group") — refuses the
recording with a reason and stops the content stream, and so does a page
past the command budget ("command list size").
An ink canvas (overprint simulation; a CMYK page is on one), a page group,
vector antialiasing off, or a content-stream operator that paints by a
shading or runs a Type 3 CharProc rule the page out before interpretation
(`renderer::device_page_ineligible`), and the page queue keeps a page of
the wide working space on the CPU.  The device composites every command
with the CPU's arithmetic, so a recorded page is byte-identical to the CPU
page at 8 and 16 bits.  The queue that offers pages to the device is
`rasterrocket`'s (§3.7).

**Build-script model.**  `crates/gpu/build.rs` probes `nvcc --version` directly:
when nvcc works, real PTX is compiled regardless of features.  When nvcc fails
(no CUDA toolkit on a CI runner), 0-byte placeholder PTX files are written and
`cargo:rustc-cfg=ptx_placeholder` is emitted; `GpuCtx::init` short-circuits
under that cfg with a clear error pointing at the build host.  Slang→SPIR-V
compile is gated on `CARGO_FEATURE_VULKAN`.  Slang→HLSL→DXIL compile is gated
on `CARGO_FEATURE_D3D12` (`build_support/dxil_build.rs`) and requires
slangc 2026.24.2 and DXC 1.9.2609; another version, or a missing compiler,
fails the build with the install commands.  Slang→CUDA C++→PTX is gated on
`CARGO_FEATURE_CUDA` and a working nvcc (`build_support/cuda_page_build.rs`):
nvcc compiles with `-fmad=false`, since slangc does not carry the `precise`
qualifier of `floor_div.slang` into CUDA C++, and without nvcc the page
PTX are placeholders too, so the CUDA page device fails to open.

**Optional decoders** (feature-gated)
- `nvjpeg` — `NvJpegDecoder`, TLS one-per-thread, primary `GPU_HYBRID`, fallback `DEFAULT`
- `nvjpeg2k` — `NvJpeg2kDecoder`, same TLS pattern; C++ exception shim in `shim/nvjpeg2k_shim.cpp`
- `gpu-deskew` — `npp_rotate::rotate_gray8()` / `rotate_gray16()` via `nppiRotate_8u_C1R_Ctx` / `nppiRotate_16u_C1R_Ctx`
- `vaapi` — `VapiJpegDecoder`; VA-API JPEG baseline decode on Linux iGPU/dGPU (AMD VCN, tested on Raphael VCN 4.0; Intel Quick Sync and Intel Arc untested); links `libva.so.2` + `libva-drm.so.2`. Dispatch priority: nvJPEG → VA-API → zune-jpeg (CPU). CMYK and progressive JPEG fall through to CPU. Dormant: VA-API shares `GPU_JPEG_THRESHOLD_PX` (`u32::MAX`), so no JPEG reaches it by default.

**Device image cache** (`cache` feature, CUDA, Vulkan or Direct3D 12)
- `DeviceImageCache<B: CacheBackend>` — three tiers: VRAM (refcount-pinned LRU), host RAM (demote-on-evict / promote-on-hit; `cuMemAllocHost` slabs on CUDA, ordinary memory on Vulkan and Direct3D 12), disk (`<root>/<doc-blake3>/<content-hash>.bin` sidecar files, shared by every backend; opt-in via `PDF_RASTER_CACHE_DIR`).  `CacheBackend` extends `GpuBackend` with the cache's transfers outside a page; a slab is the backend's `DeviceBuffer`.  `ImageCache` and `CachedImage` erase the backend: a session builds its cache on the Vulkan or Direct3D 12 backend when it holds one, otherwise on the CUDA context.
- CUDA blit: `DevicePageBuffer` — zero-init RGBA8 per page; lazy-allocated on first GPU image. Each blit samples the cached image through the same Q32 column/row tables the CPU sampler uses (`renderer/page/image_sampler.rs`), then the touched rows are downloaded, source-over composited onto the host bitmap in content-stream order, and re-zeroed.  Vulkan and Direct3D 12 blit: `backend::blit_image_box` uploads the tables, zero-fills a target the size of the draw's bounding box, runs the kernel and reads the box back as one page, and the box is composited through the same `composite_rgba_rows`.  Either way cache-on and cache-off renders are byte-identical. A draw that reduces the image (`image_reduce::draw_reduces`) first copies the cached pixels back to the host (`DeviceImageCache::download`) so they are area-averaged exactly as host-resident pixels are; the kernel samples only images drawn at or near full resolution, and a JPEG drawn below its resolution is never put in the cache.
- BLAKE3 content hashing (`ContentHash::of`) keys cross-document dedup; `(DocId, ObjId)` alias keys same-document fast paths.

**CPU fallbacks** — every GPU function has a pure-Rust CPU counterpart. The
dispatch logic is in the same function; the threshold is the only branch.

**CMYK CPU path** — the process-ink model of `color::cmyk`, in three tiers on
x86-64: AVX-512 (`avx512f+avx512bw+avx512vbmi`), AVX2 and scalar, selected by
runtime detection. aarch64 uses NEON (`vld4q_u8` / `vst3q_u8`), always on.
The GPU's profile-free CMYK kernel evaluates the same fixed-point arithmetic.

### 3.7 `rasterrocket`

Public library crate. The stable API surface.

```rust
RasterOptions::new(dpi)   // #[non_exhaustive]; fields: dpi, first_page, last_page, deskew,
                          // pages, strict, purpose, annotations, text_antialias,
                          // vector_antialias, overprint, decrypt_authorized, password,
                          // read_into_memory, font_dirs, system_fonts, image_budget,
                          // max_page_bytes, page_box, rotation, transparent_background,
                          // gray_alpha, depth, output_profile, intent,
                          // black_point_compensation, preserve_black, proof, color, cancel,
                          // lookahead

raster_pdf(path, opts) → impl Iterator<Item = (u32, Result<RenderedPage, RasterError>)>
raster_pdf_from_bytes(bytes, opts) → impl Iterator<Item = (u32, Result<RenderedPage, RasterError>)>
render_channel(path, opts, capacity) → Receiver<(u32, Result<RenderedPage, RasterError>)>
open_session(path, config) → Result<RasterSession, RasterError>
open_session_from_bytes(bytes, config) → Result<RasterSession, RasterError>
open_session_from_shared(impl AsRef<[u8]> + Send + Sync, config) → Result<RasterSession, RasterError>
open_session_from_reader(impl Read, config) → Result<RasterSession, RasterError>
render_page_gray(session, page_num, &RasterOptions) → Result<RenderedPage, RasterError>
render_page_rgba(session, page_num, &RasterOptions) → Result<RenderedPage, RasterError>   // transparent
render_page_cmyk(session, page_num, &RasterOptions) → Result<RenderedPage, RasterError>   // CMYK
render_page_gray_alpha(session, page_num, &RasterOptions) → Result<RenderedPage, RasterError>   // gray + alpha
render_page_rgb(session, page_num, scale) → Result<Bitmap<Rgb8>, RasterError>
render_page_rgb_with(session, page_num, &RenderParams) → Result<Bitmap<Rgb8>, RasterError>
render_page_rgb_with_diagnostics(session, page_num, &RenderParams)
    → Result<(Bitmap<Rgb8>, PageDiagnostics), RasterError>
    // RenderParams { scale_x, scale_y, region: Option<RenderRegion>, policy,
    //                cancel: Option<CancelToken>, transparent_background,
    //                band_rows, depth, intent, black_point_compensation,
    //                preserve_black, color }
render_page_canvas(session, page_num, &RenderParams) → Result<FinishedCanvas, RasterError>
    // at the requested depth and colour model: Rgb8 / Rgb16 / Gray8 / Gray16 / Cmyk8 / Cmyk16
render_page_canvas_with_diagnostics(session, page_num, &RenderParams)
    → Result<(FinishedCanvas, PageDiagnostics), RasterError>
render_page_bands(session, page_num, &RenderParams, sink: FnMut(Band) → Result<(), E>)
    → Result<PageDiagnostics, BandError<E>>   // a page as bands of rows
PageBuffer::new().render_{gray,rgb,rgba,gray_alpha}_into(session, page_num, &opts, out, stride)
    → Result<PageInfo, RasterError>   // into a caller-owned buffer
session.page_geometry(page_num) → Result<PageGeometry, RasterError>   // size, rotation, boxes; size_px(sx, sy)
session.outline() → Vec<OutlineItem>   // title, page (from 1, or None), level; document order
outline_entries(&[OutlineItem], written: Fn(u32) → Option<usize>) → (Vec<OutlineEntry>, u32)
pdf_to_image_pdf(session, out: impl Write, &ImagePdfOptions)
    → Result<(W, ImagePdfReport), ImagePdfError>   // every page as one image, with the outline
pdf_file_to_image_pdf(path, out: impl Write, &ImagePdfOptions)
    → Result<(W, ImagePdfReport), ImagePdfError>
session.unsupported_features() → &[UnsupportedFeature]
session.device_page_counts() → Option<DevicePageCounts>   // gpu_pages: where pages went
is_encrypted(path) / is_encrypted_bytes(bytes) → bool
prescan_session(session, page_num) → Result<PageDiagnostics, RasterError>
encode_for_gcv(page, budget) → Result<GcvImage, GcvError>   // Cloud Vision input
release_gpu_thread_state()   // call via pool.broadcast() before pool drops
DeviceHold::open(&config)    // keep the config's GPU devices open across sessions
```

The `*_from_bytes` variants render an in-memory PDF with no temp file, with
the same decryption behaviour as the path variants; `open_session_from_shared`
parses bytes the caller shares without copying them
(`Document::from_shared`), and `open_session_from_reader` reads its source to
the end into memory first. Every function and type
is exported at the crate root; the modules that implement them are private,
except `deskew` and the hidden `dev` module (development tools of the
library's tests and benchmarks: the paint trace, the commands the GPU page
queue records for a page, the loaded WARP module).

`RenderedPage` carries: `page_num`, `pixels: Pixels` (`U8` or `U16`, tightly
packed, in `format`: gray, RGBA under `transparent_background`, CMYK under
`ColorModel::Cmyk`, at 8 or 16 bits), `width`, `height`, `format`, `dpi`
(pixels per physical inch), and `PageDiagnostics`.

**Page budget and bands.** A render's canvas holds at most
`SessionConfig::max_page_bytes` (default `DEFAULT_MAX_PAGE_BYTES`, 1.8 GB),
counted by `CanvasLayout::bytes_per_px` (`RasterSession::canvas_layout`
gives a page's layout; its `CanvasSamples` are the renderer's canvas kind
without the depth): 3 bytes a pixel for 8-bit RGB, 4 with alpha, 8 on an
ink canvas (a CMYK page, a page on the overprint preview, or one whose page
group composites in CMYK), 9 with alpha, twice as many at 16 bits; no side exceeds
`MAX_PX_SIDE` (2²⁴). `render_page_bands` renders a page as horizontal bands
of `RenderParams::band_rows` rows, else as many as `SessionConfig::band_bytes`
hold (default 64 MiB), each band a window of the page drawn by its own
renderer (§3.5, *Bands*); stacked, the bands are the whole-page bitmap byte
for byte.

**Output profile.** `SessionConfig::output_profile` converts each finished
page, or band, to an RGB or gray ICC profile under the page's rendering
intent (`RenderParams::intent`, else the one intent its content used, else
relative colorimetric), with optional black-point compensation: a
matrix/TRC destination's model evaluated exactly (its colorant matrix
composed with the working space's, each tone curve inverted at 16-bit
precision), a table destination's PCS → device table evaluated in floating
point at the nodes of a 64³ grid over the working cube and interpolated in
its simplices (`output_profile/convert.rs`); a CMYK
profile separates CMYK pages as they are painted instead, each paint under
its own intent (`separation/press.rs`). A colour given in another CMYK
profile converts to the output profile's ink through the PCS
(`output_profile/link.rs`), keeping its black under
`RenderParams::preserve_black` (`PreserveBlack`, `rrocket
--preserve-black`).

**Working space.** `SessionConfig::working_space` (`WorkingSpace`, `rrocket
--working-space`) is the RGB space pages are composited in before the
output conversion. By default a page under an output profile composites in
the wide space (`WorkingSpace::Wide`: ROMM RGB primaries, the sRGB tone
curve), painted at 16 bits at either output depth, so colours outside sRGB
keep their gamut up to the conversion; every other page composites in sRGB.
A page painted as an overprint preview composites in sRGB. A transparency
group whose `/CS` names a space other than its parent's composites in that
space (`renderer/page/group_space.rs`); a space the renderer approximates
is listed in `PageDiagnostics::approximated_group_spaces`.

**Soft proof.** `SessionConfig::proof` (`ProofIntent`, `RasterOptions::proof`,
`rrocket --proof`) shows each page as the press of its output intent prints
it (`output_intent.rs`: the page's own `/OutputIntents`, else the
document's; the first `GTS_PDFX` intent that embeds a profile, else the
first that does; the profile must be CMYK, else `open_session` returns
`RasterError::OutputIntent`). The page is painted on an ink canvas whose
colours not given as ink are separated by the press profile, and the
finished ink converts to the display space (the working space, or an RGB or
gray output profile) through the press's profile, under relative or
absolute colorimetry (`output_profile/proof.rs`). Each press profile is
read once per session and its proof tabulated on the first page that names
it (`proof.rs`), shared by every page that does: a grid over the ink cube
whose cells subdivide those of the press's CLUT, each node the press's
device → PCS model and the display's PCS → device model
(`pcs::model::DeviceModel`) evaluated in floating point.

`PageDiagnostics::suggested_dpi(min, max)` — hint for re-rendering at native image
resolution. Returns `None` for vector/text-only pages.

**Page geometry.** `SessionConfig::page_box` (`PageBox`: `Media`, `Crop`
— the default — `Bleed`, `Trim`, `Art`) selects the boundary box a page is
measured and rendered in; every box other than the `MediaBox` is
intersected with it, and a missing `BleedBox` / `TrimBox` / `ArtBox` falls
back to the effective `CropBox`. `SessionConfig::rotation` (`Rotation`, a
quarter-turn count) is added to each page's `/Rotate` before the page is
drawn, so content is rasterised in the turned orientation and a quarter
turn exchanges the page's width and height in every reported size.

**Transparent background.** Under `transparent_background` the page is
painted as an isolated page group (`transparent_page_group`, knockout as the
page's `/Group` says) and finished without the composite onto paper: the
bitmap keeps the group's alpha plane, colour not premultiplied, colour and
alpha 0 where nothing was painted. Deskew is refused with it.

**Caller-owned buffers.** A `PageBuffer` keeps the page canvases between
renders (`CanvasBuffers`: the RGB bitmap's and the ink canvas's
`raster::BitmapBuffers`) and writes each finished page into the caller's
buffer at a given stride, in the page's pixel format. Once its buffers have
grown to the largest page, a render allocates no page-sized buffer: neither
canvas, alpha plane nor output. The bytes are those of the owned-buffer
entry points.

**GPU page queue** (`device_pages/`). With `SessionConfig::gpu_pages`
(requires the `vulkan` feature under `Auto` or `ForceVulkan`, or the `d3d12`
feature on Windows under `ForceD3d12`, and vector antialiasing; otherwise
`open_session` returns `InvalidOptions`), pages render on one device or on
several (`SessionConfig::gpu_devices`, `rrocket --gpu-devices`; `all` is
every usable GPU of the API, never a CPU implementation of Vulkan or WARP),
all of one API (`SessionDevicePages`). Under `ForceVulkan` and
`ForceD3d12` `open_session` opens every device and fails as it fails for
its own. Under `Auto` each device is opened on a thread of its own when the
first page not ruled out (`device_page_ineligible`) asks for one, so a job
none of whose pages qualifies opens none; a device that does not open is
logged at `error`. Every page that qualifies renders on a device: its
worker waits for a device to open (at most `GPU_PAGE_OPEN_WAIT`, 30 s,
counted from the first page that waits, with a warning then; while none is
open afterwards, pages render on the CPU), takes the open device in service
where it expects the shortest wait (the pages holding the device and its
own, times the device's mean page raster, `PageDevice::page_mean`;
`choose`), records the page and renders it there. A page holds its device
from before its recording, since what it records depends on the device
(`page_paths`). Workers record in parallel; each device rasterises one page
at a time while others stage their inputs or read their pixels back. A
page ruled out renders on the CPU, and so does a page of the wide working
space, with a warning at the first. The canvas is not cleared: the device
writes every sample. A page whose recording is refused, or which the device
fails on, is executed again on the CPU in the first pass's bitmap buffers,
drawing the images the first pass decoded, sharing the page's deadline,
with its own operator budget. A device error retires that device for the
session (later pages go to the session's other devices, or to the CPU once
none is in service); a page beyond the device's limits, or the memory it
has left, renders on the CPU and leaves it in service (`DevicePage::DeviceLimit`,
counted apart from failures). `render_page_bands` offers a page larger
than one band (`--band-mib`) to the device whole (`device_pages::offer`),
the device banding it to its own limits, and hands a page the device
renders to its sink as one band; only a page the device declines is drawn
in CPU bands, under the device's outcome. Pages are returned by index, so
output order does not depend on where a page rendered;
`PageDiagnostics::device_page` (`DevicePage`) records each page's outcome,
and `RasterSession::device_page_counts` (`DevicePageCounts`) where every
page went, by device, which is logged at `info` when the session drops.
Each device is one process-wide backend, whatever selector names it
(`device_init.rs` and `registry.rs`, generic over `SessionDevice`), held weakly: sessions open at once share
it, the last of them to drop destroys it, and a `DeviceHold` of the
configuration keeps it open across sessions.

`render_channel` drives each document from a thread of its own
(`rasterrocket-channel`) that feeds pages into a bounded `sync_channel` and is the
only thread blocked when it is full. The pages render on a private Rayon pool
(`rasterrocket-render-N`, built once, never dropped) shared by every channel and
running nothing else, so a consumer on any pool cannot starve a render or its
deskew sweep. The channel thread runs its pages through `ordered::run_in_order`
(`pdf_raster/src/ordered.rs`): up to `RasterOptions::lookahead` pages past the
first one not yet sent render at once (default two per pool thread), and the
thread sends them in page order, so a channel holds at most `capacity +
lookahead` rendered pages. The CLI's comic output and its spool (the `--pdf`
output and the print job) use the same driver on their own pool. Typical use:
`capacity=4`, Tesseract consumes from the other end while the next pages
render.

**Outline** (`outline.rs`). `RasterSession::outline` reads the document
outline (ISO 32000-2 §12.3.3) into `OutlineItem`s in document order: the
title decoded by the parser's `text_string`, the level, and the page the
entry opens, a page number of the session. The page comes from the entry's
`/Dest`, or without one (or with a null one) from a `/GoTo` action: an
explicit destination (a page reference or a page index), or a named one
looked up in the catalogue's `/Dests` dictionary and then in the
`/Names /Dests` name tree; names are collected over the whole outline and
the tree is walked once. Every structure read is the document's and may be
malformed or cyclic, so no function recurses on it and every loop is
bounded: by the set of objects already visited (an entry linked a second
time ends its chain of siblings), by 100 000 entries, by 16 MiB of title
strings, by 64 levels of name tree and by 4 194 304 name-tree pairs and
kids a call, an array counted once for every node that refers to it. The
call returns no error; a damaged outline is a shorter one, and each kind
of cut is logged once at `warn`. Nothing is cached in the session.

**Image PDF** (`image_pdf.rs`, `outline_entries.rs`). `pdf_to_image_pdf`
writes every page of a session's document through `encode::PdfWriter`: an
8-bit gray or RGB image (`render_page_gray`, `render_page_rgb_with`),
compressed as `ImagePdfOptions::compression`, on a page of the size
`page_geometry` reports (`PdfPage::with_size_pts`), then the outline
(`outline_entries` over `outline()`) and the options' `PdfInfo`. Nothing
else of the source is written. Pages are taken `window` at a time (default
two per thread of the current Rayon pool): a window renders and compresses
in parallel (an indexed `par_iter`, collected in page order), is written in
order and dropped before the next begins, so the call holds at most a
window of compressed pages and one canvas per thread, and the bytes depend
on neither the window nor the thread count. A failed page ends the call
with `ImagePdfError::Page` for the lowest failing page of its window: the
lowest failed page is kept in an atomic, a render above it is not started,
and every page below it still renders, so the page named does not depend
on the order the renders ran in. `Options` (an unusable `dpi`), `Session`
(a session with an output profile, the page images being untagged),
`Empty` and a token raised before the call (`Cancelled`) are returned
before anything is written; `Write` is the sink's failure, `Open` that of
`pdf_file_to_image_pdf`, which opens the file in a CPU session of the
default configuration. `outline_entries` maps `OutlineItem`s to the
writer's `OutlineEntry`s through a function from a source page number to
the index of the first output page made from it: an item whose page was
not written, or that opens none, takes the page of the first item below it
that was, and is left out, and counted, when there is none.

### 3.8 `hayro-jpeg2000` (`crates/jpeg2000`)

A local fork of the pure-Rust JPEG 2000 decoder, vendored with its licence
files and upstream test suite (`cargo test -p hayro-jpeg2000 --features image`).
It is not published, not released by `cargo release` (`release = false`), and
changes are never sent upstream; `crates/jpeg2000/CHANGES.md` lists every
local change. The local changes cut memory traffic under parallel decoding
(a line-based IDWT, fused MCT and level shift, no redundant zeroing or
copying) and add `Image::decode_u8`, which fuses the inverse MCT into the
8-bit output. Each keeps output byte-identical to the vendored baseline.
The floating-point kernels (9-7 wavelet, irreversible component transform,
sYCC and CIELAB conversions) round each product before its sum, where
upstream fuses the two when the CPU or the build has the instruction, so a
lossy image decodes to the same samples at every SIMD level and in every
build.
The fork adds an HTJ2K (ISO/IEC 15444-15) block decoder, which upstream
lacks: an HT code-block yields the sign, magnitude and bitplane the Annex D
decoder produces, so reconstruction and dequantisation are shared; a
tile-component mixing HT and Annex D code-blocks is refused when its COD or
COC marker is read. A
codestream whose header asks for more than 2^30 decoded samples over all
components, or more than 65 535 tiles, is refused before its buffers are
allocated (`ValidationError::ImageTooLarge`).

### 3.8a `read-fonts` and `skrifa` (`crates/read_fonts`, `crates/skrifa`)

Local forks of the font-parsing crates, vendored like `crates/jpeg2000`: not
published, not released by `cargo release`, never sent upstream, base recorded
in each `UPSTREAM.toml`, every local change listed in each `CHANGES.md`.
Their test suites take upstream's test fonts from the `font-test-data`
crate (pinned to the release of the forks' base), so both run (`cargo test -p read-fonts -p skrifa`). The local
changes make embedded PDF font programs load where upstream rejected them
(Type 1 programs with an unknown `/Encoding`, a `%!PS-Adobe-3.0
Resource-Font` header or single-token procedures such as `{3}`; sfnt
programs without `hhea`/`hmtx`).

### 3.8b `hayro-jbig2` and `hayro-ccitt` (`crates/jbig2`, `crates/ccitt`)

Local forks of the JBIG2 and CCITT fax decoders. They are vendored in the
same way as `crates/jpeg2000`: not published, never sent upstream, the base
recorded in `UPSTREAM.toml`, every local change listed in `CHANGES.md`. The
JBIG2 fork depends on the local CCITT fork.

Both bases are ahead of their last crates.io releases by upstream fixes
(overflows, truncated-data recovery, a strict mode). The JBIG2 API parses
embedded global segments once into `Globals`, then opens each image with
`Page::new_embedded`. The interpreter builds `Globals` with the `std`
feature, which makes them `Send + Sync` so they can be shared across pages. The interpreter keeps a CCITT or JBIG2 image as packed bits
(`ImageData::Bilevel`, one bit a sample with its two sample values; the JBIG2
fork returns its `PageBitmap` for it); a reduced draw resamples from the
bits, and `ImageData::as_cpu` expands them to bytes only on first request.

### 3.8c `zune-jpeg` and `rav1d` (`crates/zune_jpeg`, `crates/rav1d`)

Local forks vendored in the same way (base in `UPSTREAM.toml`, every change
in `CHANGES.md`). `zune-jpeg` decodes `DCTDecode` images, the JPEG pages of
comic archives and the JPEG-compressed strips and tiles of comic TIFF pages,
which the comic crate decodes itself (the `tiff` crate is built without its
`jpeg` feature, so no registry `zune-jpeg` enters the build). The fork decodes sequential frames coded in several
scans and arithmetic-coded frames (SOF9, SOF10; the `arith` feature, on by
default), reads and skips a DNL segment, and adds
`JpegDecoder::intact_rows` (the rows decoded from intact scan data; the
interpreter reports an image with fewer as partial) and
`JpegDecoder::set_max_coefficient_bytes` (a bound on the coefficients a
frame holds whole), and `JpegDecoder::adobe_transform` and
`JpegDecoder::set_input_colorspace`, with which the interpreter applies a
`DCTDecode` filter's `/ColorTransform` to a stream without an Adobe `APP14`
segment. `rav1d` decodes the AV1 pictures of AVIF comic pages
through the fork's safe single-picture entry point `decode_still`
(`still_layout` reads a stream's chroma layout without decoding); its
`asm` feature builds the assembly kernels.

### 3.9 `rasterrocket-cli`

Binary entry point. Thin glue over `rasterrocket` + `rasterrocket-encode`.

```
clap Args → Config::resolve (flags validated, --fax / --print presets,
              output profile read) → Config + SessionConfig
  → open_session → rayon ThreadPool
  → pool.install(|| per page: prescan_session,
                    render_page_bands (streamed outputs) or render_page_canvas,
                    tone (gray, mono, invert) per band,
                    encode::PnmWriter / PngWriter / TiffStream / write_jpeg,
                    or encode::PdfPageEncoder → Spool (--pdf, --print))
  → pool.broadcast(release_gpu_thread_state) // teardown before pool drops
  → main returns ExitCode                   // RAM-output guard and pool drop
```

`Args` holds the flags as clap parsed them and is not changed afterwards;
`Config` (`args/config.rs`) is built from it once, and what the presets
settle (bilevel TIFF and the fax resolution under `--fax`, the per-page
print resolution under `--print`, the output profile's ICC tag) is read
from `Config`'s methods only.  A Windows printer's sheet, known once its
job begins, travels with the print document (`print::Sheet`).

All rendering is inside `pool.install()`. The broadcast teardown is the last thing
that happens before the pool is dropped, ensuring GPU decoders are released while
the CUDA driver is fully live. Every exit path returns from `main` rather than
calling `process::exit`, so the RAM output directory is removed after a failed
page too. An interrupt (Ctrl-C, `SIGTERM`, `SIGHUP`; the console events on
Windows) cancels the run as a failed page does, so no page is begun after it
and the directory is removed as well. Page files are written as `<name>.part`
and renamed once complete. The spool (`print.rs`, `Spool`) collects a
document of page images: each page is compressed on the worker that
rendered it (`PageSink`, a `PdfPageEncoder` of the run's `PdfCompression`: Flate, or JPEG under `--pdf-jpeg`)
and appended once every page before it is done, a fixed number of pages per
thread being begun past the first one not yet appended. It has two uses.
Under `--print` on Linux and macOS the document (`print/pdf_doc.rs`, a
`PdfWriter` over a file) is the job handed to CUPS; on Windows the pages go
to GDI. Under `--pdf` (`pdf_out.rs`, flags in `args/pdf_flags.rs`) the same
document is written, on every platform, to a temporary file beside the
output (`<output>.<random>.part`); once every page is appended, `PdfOut::complete`
sets the information (`--pdf-title`, `--pdf-producer`) and, unless
`--no-outline`, the outline (`outline_entries` over `session.outline()`,
each entry opening the first page appended for its source page, so page
ranges and split spreads count output pages), finishes the document and
renames the file to the output's name. A failed page, a failed write or an
interrupt drops the temporary file, which removes it, and an earlier file
of the output's name is left as it was. A page written whole takes the
source page's size in points; an area of a page, or a page a camera stage
reshapes, is its pixels over the resolution. The RAM spill policy (`ram.rs`) reads the
available memory and, with `statvfs`, the RAM file system's free space, and
a write that finds that file system full is retried on disk.

`--box`, `--rotate`, `--gpu-pages` and `--gpu-devices` set
`SessionConfig::page_box`, `rotation`, `gpu_pages` and `gpu_devices`;
`--backend`, `--vulkan-device` and `--d3d12-device` set `policy`,
`vulkan_device` and `d3d12_device`; `--working-space`, `--proof` and
`--preserve-black` set `working_space`, `proof` and
`RenderParams::preserve_black`; `--transparent` sets
`RenderParams::transparent_background`; it requires PNG or TIFF output,
which carry the alpha plane, and PDF input. `--depth`, `--cmyk` (and
`--jpegcmyk`), `--intent` and `--bpc` set `RenderParams::depth`, `color`,
`intent` and `black_point_compensation`, `--output-profile` sets
`SessionConfig::output_profile` and tags the files with it, and
`--max-page-mib` / `--band-mib` set `max_page_bytes` and `band_bytes`
(`bands.rs`: PPM, PNG, TIFF and the spool's pages, under `--pdf` and
`--print`, are written band by band; JPEG, `--fax`, `--invert=auto` and the camera stages take the page as
one band). Under `--print` without a resolution flag each page takes 600
dpi, or 360 dpi when its 600 dpi canvas would pass the bytes of a 600 Mpx
8-bit RGB page.

`--crop`, `--rectify`, `--split-spreads` and `--dewarp` run `rasterrocket-camera`
on each rendered page before encoding (PDF and comic input alike). Detection
runs on the page luma; gray and mono output is written from the processed luma,
and RGB output replays the computed geometry (`Report::replay`) on each colour
channel. Split halves are written as `out-07a` / `out-07b`.

### 3.10 `rasterrocket-camera`

Cleanup of camera-captured pages on 8-bit grayscale images, independent of PDF
and of every other workspace crate (std only). Input is a borrowed, strided
`GrayView`; output is owned, packed `GrayPage`s.

```
process(GrayView, &CameraOptions) → Result<Processed { pages, report }, CameraError>

crop or rectify   page quad: Otsu mask → max-area hull quad → sub-pixel edge refit
                  crop:    axis-aligned bounding box of the quad (a view, no copy)
                  rectify: homography onto an upright rectangle at the physical
                           aspect ratio; supersedes crop
split             gutter shadow or facing inner margins near the centre (a view)
dewarp, per page  text-line tracking → surface fit → vertical resample (experimental)
```

A detector that is not confident declines and the page passes through; the
`Report` records each stage's outcome and reason, the quad, crop rectangle,
gutter (framed and source coordinates), homography and per-stage timings.
`CameraError` is reserved for malformed input. Everything runs on the calling
thread with no global state, and a randomized sweep (`tests/no_panic.rs`)
checks that no input panics any entry point. Deskew is not part of the crate;
it stays in `rasterrocket`.

### 3.11 `rasterrocket-comic`

Comic and scan archives as a stream of `RenderedPage`s, the artefact the PDF
path produces. `open_comic(path, &ComicOptions)` returns `ComicPages`, an
iterator of `(page_num, Result<RenderedPage, _>)` in natural-sort order of
the image entries (`order.rs`); a corrupt page yields its error and the
iteration continues.

```
archive/   zip.rs (.cbz), sevenz.rs (.cb7), tar.rs (.cbt), rar.rs (.cbr: RAR 1.3–7,
           decode only)
decode/    jpeg.rs (zune-jpeg fork), png.rs, webp.rs, tiff.rs (every page of a
           multi-page file, one per image file directory; tiff/jpeg.rs: the
           JPEG-compressed strips and tiles, by the zune-jpeg fork), jxl.rs (first frame),
           avif/ (container.rs: the HEIF item structure read here; AV1 pictures
           by the rav1d fork; color.rs: planes to 8-bit gray or RGB)
turn.rs    the session's Rotation applied to each page image
```

Every page-image entry is decompressed when the archive opens and held until
its pages are rendered. One `ArchiveBudget` is charged by every entry
whatever the container: an entry is capped at 512 MiB and the sum over the
archive at `ComicOptions::max_archive_bytes` (default 4 GiB, `rrocket
--max-archive-mib`); an archive past it is refused with
`ComicError::ArchiveTooLarge` before the first page renders. The AVIF
container parser checks every offset against its buffer, caps every table
across the file and descends a fixed set of boxes without recursing on
input. An embedded PDF entry is rendered through `rasterrocket` with
`ComicOptions::session`.

---

## 4. Feature flag graph

```
rasterrocket-cli    → rasterrocket       → rasterrocket-interp → rasterrocket-gpu
──────────────────────────────────────────────────────────────────────────────────
nvjpeg              → nvjpeg             → nvjpeg              → nvjpeg
nvjpeg2k            → nvjpeg2k           → nvjpeg2k            → nvjpeg2k
vaapi               → vaapi              → vaapi               → vaapi
gpu-icc             → gpu-icc            → gpu-icc             → (crate only)
gpu-deskew          → gpu-deskew         →                     → gpu-deskew
cache               → cache              → cache               → cache
vulkan              → vulkan             → vulkan              → vulkan
d3d12               → d3d12              → d3d12               → d3d12   (Windows)
gpu-validation      → gpu-validation     →                     → gpu-validation
bundled-fonts *     → bundled-fonts *    → bundled-fonts       →

* on by default

comic *    (CLI only) → rasterrocket-comic  (comic-archive input; refused without it)
av1-asm    (CLI only) → comic + rasterrocket-comic/av1-asm  (rav1d assembly; x86 needs nasm)

rasterrocket-render features (orthogonal, no cross-crate effect):
  simd-avx2        default on; enables blend/fill AVX2 paths

AVX-512 tiers are selected at runtime via `is_x86_feature_detected!`, so they
need no feature flag.
```

`dep:gpu` in `rasterrocket` and `rasterrocket-interp` is optional — the `gpu`
crate is only compiled when at least one GPU feature is active. CPU-only builds
require no CUDA toolkit.

---

## 5. SIMD and platform strategy

### Dispatch pattern

All public SIMD functions delegate to a private per-arch `dispatch_*` helper.
Each arch gets its own clean function; no cfg/return fallthrough chains.

```rust
pub fn unpack_mono_row(packed: &[u8], width: usize, out: &mut [u8]) {
    dispatch_unpack(packed, width, out);
}

#[cfg(target_arch = "x86_64")]
fn dispatch_unpack(packed: &[u8], width: usize, out: &mut [u8]) {
    /* sse2 → scalar */
}

#[cfg(target_arch = "aarch64")]
fn dispatch_unpack(packed: &[u8], width: usize, out: &mut [u8]) {
    /* neon, always present */
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn dispatch_unpack(packed: &[u8], width: usize, out: &mut [u8]) {
    /* scalar */
}
```

### Coverage by operation and platform

| Operation | File | Ryzen (AVX-512) | Intel consumer (AVX2) | ARM NEON |
|---|---|---|---|---|
| Solid fill (RGB) | `raster/src/simd/blend.rs` | `movdir64b` → AVX2 | AVX2 | `vst3q_u8` |
| Solid fill (Gray) | `raster/src/simd/blend.rs` | `movdir64b` → AVX2 | AVX2 | `vst1q_u8` |
| AA composite | `raster/src/simd/composite.rs` | AVX-512 | AVX2 | scalar |
| Glyph unpack | `raster/src/simd/glyph_unpack.rs` | SSE2 | SSE2 | `vtstq_u8` |
| CMYK→RGB | `color/src/cmyk/simd.rs` | AVX-512 VBMI | AVX2 | `vld4q_u8` + `vst3q_u8` |
| Deskew rotation (bilinear rows) | `pdf_raster/src/deskew/simd.rs` | AVX-512 | AVX2 + FMA | NEON |
| JPEG IDCT, YCbCr→RGB, up-sampling | `zune_jpeg/src/{idct,color_convert,upsampler}/` | AVX-512 (`ZUNE_JPEG_NO_AVX512` opts out) | AVX2 | NEON |

Exact-area coverage (`raster/src/coverage/`) is integer scalar code on every
platform.

### Key platform facts

Tested on a Ryzen 9 9900X3D (AVX-512, and the AVX2 and scalar tiers), an
Intel i7-8700K (the AVX2 and SSE tiers; no AVX-512) and an Apple A18 Pro
(NEON), plus CI's GitHub-hosted runners. See the README's
[Tested hardware](README.md#tested-hardware).

The hosted x86-64 runners' CPU varies from run to run, and none is
guaranteed to have AVX-512 or `movdir64b`. The CPU-only job prints the
runner's CPU model and which of `avx512f`, `avx512bw`, `avx512vl`,
`avx512vbmi` and `movdir64b` its `/proc/cpuinfo` lists, then runs the
kernel tests of those tiers with their skip lines shown. Under
`RR_REQUIRE_SIMD=1`, which that job sets, a kernel test that would skip
for a feature `/proc/cpuinfo` lists fails (`tests/support/simd_tier.rs`),
so a runner with a tier cannot pass without running its tests; a run on a
runner without it says nothing about that tier.

**x86-64 (Intel consumer)**
- AVX2 is the ceiling on all Alder/Raptor/Arrow Lake. AVX-512 is architecturally
  disabled on Arrow Lake; disabled by microcode on Raptor. No current Intel consumer
  CPU has usable AVX-512 — Xeon only.
- `movdir64b` is present on i9-14900K and Core Ultra 9 285K; absent on i7-8700K.

**ARM / aarch64**
- NEON is mandatory on all ARMv8-A. No runtime detection needed — `#[cfg(target_arch = "aarch64")]` is sufficient.
- No kernel uses SVE2; the NEON tiers serve every aarch64 target.

### iGPU / integrated compute

**Intel iGPU (UHD/Iris/Arc laptop) and AMD VCN**
VA-API JPEG baseline decode is implemented (`vaapi` feature) but dormant
behind `GPU_JPEG_THRESHOLD_PX` (`u32::MAX`); it is tested on an AMD Raphael
iGPU (VCN 4.0, Mesa radeonsi); untested on Intel. Hardware handles
YUV surface allocation and IDCT; the result is extracted to an `Rgb8` bitmap.
Transfer overhead makes other compute (ICC, fill) not worth it on non-UMA x86.
CMYK and progressive JPEGs fall through to CPU; the `nvjpeg` feature takes
priority when both are active.

**Apple Silicon**
No native Metal backend exists; the Vulkan backend runs through `MoltenVK`,
tested on an A18 Pro (MoltenVK 1.4.2, byte-identical to the CPU). The CPU
paths use NEON. M-series chips (M1–M4) are untested, CPU and GPU alike,
except for CI's virtualised Apple-silicon runner (CPU suites only).

**Raspberry Pi 4/5**
VideoCore GPU is not accessible as a general-purpose compute API via a stable
userspace interface. NEON is the correct answer on Pi; untested on Pi
hardware.

---

## 6. Concurrency model

```
main thread
  │
  ├── rayon ThreadPool (N workers, default = logical cores)
  │     │
  │     ├── worker 0: render page N   ─── TLS NvJpegDecoder (lazy init)
  │     ├── worker 1: render page N+1 ─── TLS NvJpegDecoder
  │     └── ...
  │
  ├── GPU page device openers (gpu_pages under Auto, one per device):
  │     started by the first page that may use a device, each opens its
  │     device, then exits (joined when the session drops); qualifying
  │     pages wait for an open device and take the one with the shortest
  │     expected wait; each device rasterises one page at a time while
  │     other pages record, stage or read back
  │
  │   pool.install() blocks until all pages done
  │
  ├── pool.broadcast(release_gpu_thread_state) ← explicit teardown while driver live
  │
  └── pool dropped
```

**GPU decoder lifecycle**
Each rayon worker thread lazily initialises a `NvJpegDecoder` on first use and
stores it in thread-local storage (under `Auto`, only when the nvJPEG
threshold enables it; a thread's `NvJpeg2kDecoder` is built when its first
qualifying JPEG 2000 image is drawn, and only while `PDF_RASTER_JPX_THRESHOLD`
enables it under `Auto`); its CUDA streams, staging buffers and NPP rotator are
thread-local as well. A dropped pool's threads are not joined, so their TLS
destructors can run while the process runs its exit handlers, racing the CUDA
driver's own atexit shutdown. The fix: call `release_gpu_thread_state()` via
`pool.broadcast()` after `pool.install()` returns. This drops each object while the
driver is still fully live; the TLS destructors find nothing to destroy.

**Font engine**
Each page renderer owns its `FontEngine`. What depends only on an indirect font
dictionary (descriptor, parsed program, code → glyph table, face IDs) lives in
the session's `DocumentFonts` store, a byte-budgeted map (`pdf::BudgetCache`,
least recently selected dropped first) of entries whose fields are
`OnceLock`s, so it is resolved once per document while held; one `GlyphCache` per document
holds the glyph bitmaps of every page through `quick_cache::sync::Cache`
(sharded, no write lock on read hits).

---

## 7. Error model

**Per-document errors** — abort the whole document:
- `InterpError::Pdf` — PDF parse failure (`rasterrocket-parser`)
- (JavaScript is **not** a per-document error — it is detected, warned about, and
  rendered; see §3.5)
- `ImagePdfError` — `pdf_to_image_pdf` wrote no complete file: `Page` (the
  lowest failing page of its window, with its `RasterError`), `Cancelled`
  and `Write` (the sink may hold part of a file), and `Options`, `Session`,
  `Empty` and `Open`, returned before anything is written

**Per-page errors** — skip the page, continue rendering:
- `InterpError::PageOutOfRange`
- `InterpError::InvalidPageGeometry`
- `RasterError::PageDegenerate` / `RasterError::PageTooLarge` /
  `RasterError::PageExceedsCeiling`
- `RasterError::PageAllocationFailed` — the page bitmap could not be allocated
- `RasterError::OutputBufferTooSmall` / `RasterError::OutputStrideTooSmall` —
  a `PageBuffer` render's output buffer cannot hold the page; it is left
  untouched
- `RasterError::PageBudgetExceeded` — operator budget or wall-clock deadline
  (`BudgetExceeded::Render`, carrying the renderer's `RenderAbort`), or under
  `strict` a form nested too deep (`BudgetExceeded::FormNesting`)
- `RasterError::Cancelled` — stopped through a `CancelToken`
- `RasterError::ImageDecodeFailed` / `RasterError::ContentDecodeFailed` —
  only under `strict`

**Reported degradation** — the page renders, the loss is listed in
`PageDiagnostics`:
- an image that cannot be decoded or drawn, or is drawn only in part —
  `image_failures`
- a `/Contents` element that cannot be decoded, or decodes only in part —
  `content_failures`
- a font name the resources do not define — `missing_fonts`
- a spot colorant that found no spot slot on the ink canvas and printed as
  its process equivalent — `unslotted_spots`
- a feature the renderer ignores — `unsupported_features`
- a form XObject nested deeper than `MAX_FORM_DEPTH` forms, not drawn —
  `forms_too_deep`
- a transparency group whose colour space was approximated —
  `approximated_group_spaces`

**Silent degradation** — never exposed to the caller:
- Unrecognised PDF operators — discarded
- GPU unavailable / below threshold — CPU path used
- GPU page refused or failed — the page is rendered again on the CPU with
  the same bytes (`PageDiagnostics::device_page` records where it rendered)
- Resource bounds (q depth, mesh triangles, dash count, CMap size) — the
  excess is cut off; see the CLI reference's Size limits
- A damaged or oversized outline — `RasterSession::outline` returns the
  entries read before the cut, each kind of cut logged once at `warn`

**Invariant violations** — panic (not user-triggerable):
- CUDA returns success but gives null handle — driver bug only
- `OUT_DIR` missing during build — cargo invariant

---

## 8. Key design decisions

**Everything in process.**
Everything runs in-process, decryption included. The Poppler wrapper (`pdf_bridge`) is kept in
the workspace but nothing depends on it: the pixel comparisons (`tests/compare/`) run the
reference renderers' own binaries, and it is never linked in the production render path.

**Generic over pixel type.**
`Bitmap<P>` and all fill functions are generic over `P: Pixel`. The compiler
monomorphises one code path per pixel format. This eliminates runtime mode
dispatch in hot loops at the cost of slightly larger binaries.

**Lazy resource resolution.**
`PageResources` holds an immutable `&Document`. Fonts, images, colour spaces,
and shadings are resolved on first access. No per-page pre-computation pass.

**Compositing pipeline is selected, not branched.**
`PipeState::no_transparency()` / `use_aa_path()` select one of three monomorphised pipeline variants
before the fill loop starts. The inner loop has no mode branches.

**GPU is additive, not required.**
Every GPU function has a CPU counterpart. Feature flags gate the GPU dep entirely.
A `cargo build` without any `gpu-*` feature produces a fully functional binary that
requires no CUDA toolkit and links no NVIDIA libraries.

**One GPU context per process.**
`GpuCtx` is `Arc<_>`, initialised once, shared by all worker threads. PTX kernels
are loaded at init time. The driver serialises concurrent CUDA calls internally.
A `VulkanBackend` or `D3d12Backend` is built once per device, under any selector, and shared
the same way; its page rasters (`PageDevice::render_page`) run on the device one
at a time, and its kernel pages (`GpuBackend::run_page`) one at a time under its
single recording state.

**SIMD dispatch is per-arch, not per-feature.**
ARM NEON is unconditionally available on aarch64 — no runtime probe. x86 SIMD
uses `is_x86_feature_detected!` at runtime. Each arch gets a private `dispatch_*`
function; there is no single god-function with cfg-gated returns.
