# CLI Reference

```
rrocket [OPTIONS] <INPUT> <OUTPUT_PREFIX>
rrocket --pdf [OPTIONS] <INPUT> <OUTPUT>
rrocket --print [OPTIONS] <INPUT>
rrocket --printer NAME [--print-file PATH] [OPTIONS] <INPUT>
rrocket --list-printers
```

Renders pages to image files. Flags select the resolution, page range, scaling, output format and output
naming; behaviour that needs care is described under each section (for one,
the CropBox, not the MediaBox, is rendered by default).

`-h` / `--help` lists the flags and `-V` / `--version` prints the version.

**Arguments:**

- `<INPUT>` — path to the input file. A PDF, or a comic/scan archive whose
  extension is `.cbz` (ZIP), `.cb7` (7-Zip), `.cbt` (TAR) or `.cbr` (RAR, from
  RAR 1.3 to RAR 7). The format is chosen by extension: comic archives take the
  comic path, everything else is treated as a PDF. `-` reads a PDF from standard input
  (`rrocket - out < doc.pdf`); an encrypted one is decrypted only under
  `--decrypt-owned`, since no terminal is left to prompt on. A path that
  begins with `-` must follow a literal `--` (or be written `./-name.pdf`) so
  it is not read as an option.
- `<OUTPUT>` — with `--pdf`, the name of the PDF written; see [PDF output](#pdf-output).
- `<OUTPUT_PREFIX>` — output filename prefix. The page number and extension are appended automatically, the number zero-padded to the width of the document's page count (prefix `out` → `out-1.ppm` … `out-9.ppm` for a 9-page document, `out-01.ppm` … `out-12.ppm` for a 12-page one). A bare prefix such as `out` writes to a temporary directory in RAM, not the current directory; see [Output destination](#output-destination-ram-backed-by-default). The input, the prefix, `--ram-path`, `--output-profile` and `--print-file` are taken as the system gives them, so a name that is not valid UTF-8 is used byte for byte.

**Comic archives:** pages are the archive's image entries, ordered by a
numeric-aware natural sort, decoded from JPEG/PNG/WebP/TIFF/JPEG XL/AVIF (a multi-page TIFF
gives one page per image). All output flags
below (page range, format, `--gray`/`--mono`, `--odd`/`--even`, `--singlefile`,
the camera-capture flags) behave identically to the PDF path. Pages are decoded
to grayscale, so colour output carries gray pixels; `-r` only sets the
resolution recorded for the page, never its pixel size. Under `--depth 16`
a PNG, TIFF, JPEG XL or AVIF image of more than 8 bits a sample keeps its
levels, an 8-bit image is widened exactly (`v · 257`), and an embedded PDF
renders at 16 bits. An archive that
contains a single PDF instead of loose images renders that PDF, with the
rendering flags (`--aa`, `--aaVector`, `--overprint`, `--hide-annotations`,
`--no-system-fonts`), `--box`, `--rotate`, `--strict`, `--purpose` and the backend flags; an
invalid backend combination is refused for comic input as for a PDF. The
crop, scale-to and password flags apply to PDF input only and have no effect
on comic input; `--threads` sizes the page pool for both, and `--progress` and
`--timings` report comic pages as they report PDF pages. A `--first-page` /
`--last-page` selection that selects no page, or lies outside the archive's page
count, is refused with the message the PDF path prints, not as a malformed
archive; a render pool that cannot start says so without naming the archive. An archive's entries are decompressed into memory when it opens;
`--max-archive-mib MIB` (default 4096, at least 1) bounds their total, and an archive over it is refused
whole as a possible decompression bomb, exit status 1. A page image is held to `--max-page-mib`
as decoded, at 3 bytes a pixel (6 under `--depth 16`).

---

## Page range

| Flag | Short | Default | Description |
|---|---|---|---|
| `--first-page N` | `-f N` | `1` | First page to render (1-based). |
| `--last-page N` | `-l N` | last page | Last page to render (1-based). |
| `--odd` | `-o` | off | Render only odd-numbered pages. |
| `--even` | `-e` | off | Render only even-numbered pages. |
| `--singlefile` | | off | Write only the first selected page, as `<prefix>.<ext>` with no page number (`--split-spreads` halves: `<prefix>-a`, `<prefix>-b`). |

`--odd` and `--even` are mutually exclusive.

If `--first-page` < 1, it is clamped to 1 with a warning. If `--last-page` exceeds the document length, it is clamped to the last page with a warning.

---

## Resolution and scaling

| Flag | Default | Description |
|---|---|---|
| `-r DPI` / `--resolution DPI` | `150` | Render resolution for both axes. |
| `--rx DPI` | same as `-r` | Horizontal resolution only (overrides `-r` for X). |
| `--ry DPI` | same as `-r` | Vertical resolution only (overrides `-r` for Y). Unequal `--rx`/`--ry` give non-square pixels: the page is `width × rx / 72` by `height × ry / 72` pixels. |
| `--scale-to PIXELS` | — | Fit each page in a PIXELS × PIXELS box: the longer edge is PIXELS pixels, aspect ratio kept. Overrides the resolution flags and `--scale-to-x`/`--scale-to-y`. |
| `--scale-to-x PIXELS` | — | Scale each page to PIXELS pixels wide; without `--scale-to-y` the height keeps the aspect ratio. Overrides `-r`/`--rx`. |
| `--scale-to-y PIXELS` | — | Scale each page to PIXELS pixels high; without `--scale-to-x` the width keeps the aspect ratio. Overrides `-r`/`--ry`. Both together give exactly the two sizes (non-square pixels). |

DPI values must be positive finite numbers and scale-to sizes positive integers; other values are rejected at startup.

---

## Crop

| Flag | Short | Description |
|---|---|---|
| `--crop-x PIXELS` | `-x PIXELS` | Left edge of the written area, pixels from the page's left edge (default 0). |
| `--crop-y PIXELS` | `-y PIXELS` | Top edge of the written area, pixels from the page's top edge (default 0). |
| `--crop-width PIXELS` | `-W PIXELS` | Width of the written area (default: to the right edge; clipped to it). |
| `--crop-height PIXELS` | `-H PIXELS` | Height of the written area (default: to the bottom edge; clipped to it). |

Coordinates are pixels of the page as rendered at the chosen resolution or
scale. Only the selected area is rendered, so a crop of a page too large to
render whole at that resolution still succeeds. An offset outside a page
fails that page. These flags apply to PDF input; comic-archive pages are
written whole.

---

## Page box

| Flag | Default | Description |
|---|---|---|
| `--box BOX` | `crop` | The page boundary box rendered: `media`, `crop`, `bleed`, `trim` or `art` (ISO 32000-2 §14.11.2). |
| `--cropbox` | | An alias of `--box crop`. Refused together with `--box`. |

`crop` renders the CropBox intersected with the MediaBox (the MediaBox when
the page has no CropBox); `media` renders the whole MediaBox. `bleed`, `trim` and `art` render the
page's own BleedBox, TrimBox or ArtBox intersected with the MediaBox; these
three are not inherited from the page tree, and a page without the box named
renders its CropBox. The pixel coordinates of the crop flags, the
`--scale-to` sizes, `--print` and `--fax` all measure the selected box. For a
comic archive holding a PDF, `--box` applies to that PDF.

---

## Rotation

| Flag | Default | Description |
|---|---|---|
| `--rotate DEG` | `0` | Turn every page DEG degrees clockwise on top of its own `/Rotate`: a multiple of 90, negative for counter-clockwise, reduced modulo 360 (`-90` is `270`). Other values are rejected at startup. |

The page is drawn turned, not turned as a bitmap afterwards, so a quarter
turn exchanges its width and height, and the crop flags, the `--scale-to`
sizes, the camera-capture flags, `--print` and `--fax` all work on the
turned page. Comic-archive page images are turned pixel for pixel, and a
comic archive holding a PDF turns that PDF's pages.

---

## Size limits

**Page raster.** One page (or the area `-x`/`-y`/`-W`/`-H` select) is at
most `--max-page-mib` of canvas: 3 bytes a pixel for 8-bit RGB, 4 under
`--transparent`, 8 on the ink canvas of a `--cmyk` page or of a page
`--overprint` simulates, and twice as many under `--depth 16`:
by default 1 716 MiB (1.8 GB, a 600 MP page; A0 at 600 dpi fits). No page is
more than 16 777 216 pixels on a side, whatever the budget. Both are checked
from the page geometry before any pixel buffer is allocated. A page over
either is refused: rrocket prints `rrocket: page N: render error: a W×H page
is B bytes, over the page budget of L bytes; …` (or `page pixel dimensions
W×H exceed the per-side ceiling of 16777216 px; …`) followed by a hint naming
`--max-page-mib`, `-r` and the tile flags, the other pages still render, and
the run exits with status 1. Raise `--max-page-mib` for a genuinely large page
(a poster, a roll banner).

**Bands.** A page larger than `--band-mib` (default 64 MiB) renders in
horizontal bands of whole rows, each written to the output as it completes,
so memory holds a band per render thread rather than the page: a 44 × 120 in
roll at 360 dpi (15 840 × 43 200 px, 2 GB of RGB) prints or writes in well
under 1 GB. PPM, PNG, TIFF, `--pdf` and `--print` output stream this way, and the file
is byte for byte the one a single band writes. JPEG output, `--fax`,
`--invert=auto`, the camera stages, `--deskew`, `--clean-borders`,
`--clean-background` and `--threshold sauvola` need the whole page and render
it in one band, under the page budget. A TIFF whose data would pass 4 GiB is written
as BigTIFF. Every band executes the page's content, so a page of many bands
takes longer to interpret than one of few. Under `--gpu-pages` a page larger
than one band is offered to the GPU device whole first (the device renders it
in bands of its own when it exceeds the device's buffers), and a page the
device renders is held and written whole; only a page the device declines is
rendered in CPU bands.

**Images.** An image may declare at most 131 071 pixels on a side and decode
to at most 1 GiB of samples (width × height × components). An image over
either is refused before it is decompressed: it is skipped, the page renders
without it, and a warning naming the page and image goes to stderr; the
library reports it in `PageDiagnostics::image_failures`. With `--strict` the
page fails instead. A JPEG 2000 codestream is further limited to 2³⁰ decoded
samples over all components and 65 535 tiles.

**Other bounds.** The interpreter bounds the work and memory one page can
demand. None of these bounds fails the page; the rest of the page renders:

| Bound | Limit | Beyond it |
|---|---|---|
| Graphics-state saves (`q`) | 16 384 nested | deeper `q`/`Q` pairs share one state (one warning) |
| Array and dictionary nesting in a content stream | 256 levels | a deeper container is read as empty and its contents as elements of the enclosing one |
| Tokens of one array or dictionary operand in a content stream, nested ones included | 2²⁰ | the rest of the operand is read and dropped |
| Operands before one operator | 1 024 | the earlier ones, which no operator takes, are dropped |
| Operators between a string and the string shown next to it, whose characters shape its ends (contextual forms, ligatures and kerning of a substituted font) | 4 096 | the two strings are shaped apart |
| Triangles decoded from one mesh shading | 2²² | the rest of the mesh is not drawn (one warning) |
| Dashes in one stroke | 2²⁰ | the stroke is drawn solid |
| `CMap` stream | 16 MiB | the stream is ignored and codes map by identity (warning) |
| Mappings of one `CMap` | 2¹⁸ | the rest are ignored (warning) |
| Type 3 `CharProc` | 4 MiB of content each and 64 MiB per font; 16 MiB of parsed operators each and 64 MiB per font | the glyph is skipped (warning) |
| Parsed operators of one tiling pattern's cell | 64 MiB | the pattern is not painted (warning) |
| Tint-transform work of one image (`Separation`, `DeviceN` and the other spaces converted colour by colour) | 2²⁸ interpreted operations, and 2³² for the images of a page together | the image converts through a lattice of exact conversions with multilinear interpolation (warning); when no lattice fits what is left, the image is not drawn (warning) |
| Tokens of one Type 4 (PostScript calculator) function | 100 000; procedures nest to any depth within it | the function is refused |
| One run of a Type 4 (PostScript calculator) function | 2²⁰ operations, `copy` and `roll` counting each entry they move | the evaluation fails (one warning per function) |
| JBIG2 page decode | memory besides the page bitmap: 16 × the page area + 2²⁶ bits, at most 2³³ bits (1 GiB); compositing work: 64 page areas + 2²⁸ pixels, at most 2³⁶ | the image fails (warning), as an image over the image limits does |

---

## Output format

| Flag | Extension | Description |
|---|---|---|
| _(default)_ | `.ppm` | RGB PPM (Netpbm P6). |
| `--gray` | `.pgm` | Grayscale PGM (Netpbm P5), converted with the PDF `DeviceRGB` → `DeviceGray` weights (0.30 R + 0.59 G + 0.11 B), or by a gray `--output-profile` (see [Colour management](#colour-management)). The page is rendered in RGB and converted in place, so peak memory is that of the RGB render. Can combine with `--png`, `--jpeg` and `--tiff`. |
| `--mono` | `.pbm` | 1-bit mono PBM (Netpbm P4): luma below 128 black, black by a local threshold with `--threshold sauvola`, or halftoned with `--dither halftone`. Can combine with `--png`, `--jpeg` and `--tiff`. |
| `--png` | `.png` | PNG. Combine with `--gray` for grayscale PNG, `--mono` for a PNG of bit depth 1, or `--transparent` for RGBA (gray and alpha with `--gray`). A `pHYs` chunk records `-r` / `--rx` / `--ry` in pixels per metre. |
| `--jpeg` | `.jpg` | JPEG, colour or, with `--gray` / `--mono`, gray. The JFIF density records `-r` / `--rx` / `--ry` in whole dots per inch; a resolution that does not round to 1–65 535 dpi fails the page. |
| `--jpegopt OPTIONS` | | JPEG options: `quality=N` (0–100, default 75), `progressive=y\|n`, `optimize=y\|n` (optimal Huffman tables), comma-separated, e.g. `--jpegopt quality=90,progressive=y`. Needs `--jpeg` or `--jpegcmyk`. |
| `--jpegcmyk` | `.jpg` | CMYK JPEG: `--jpeg --cmyk`. |
| `--cmyk` | | Render CMYK pages (see [CMYK output](#cmyk-output)) and write them as CMYK TIFF (with `--tiff`) or CMYK JPEG (with `--jpeg`). |
| `--tiff` | `.tif` | Baseline TIFF, one file per page: RGB (RGBA with `--transparent`), gray with `--gray` (gray and alpha, two samples, with `--transparent`), or 1 bit per pixel with `--mono` (`WhiteIsZero`, the fax interpretation). The resolution tags carry `-r` / `--rx` / `--ry`. |
| `--depth 8\|16` | | Bits per sample of the rendered pages, default `8`. `--depth 16` renders at 16 bits per channel throughout: colour conversions, shadings (evaluated straight to 16 bits), soft masks, transparency groups, blend modes, overprint simulation and images of more than 8 bits keep their levels, so smooth gradients do not band at 256 levels. Written as 16-bit PPM/PGM (maxval 65535, big-endian), PNG (bit depth 16), TIFF (`BitsPerSample` 16) or, with `--pdf` or `--print`, a PDF 1.5 file of `/BitsPerComponent 16` images (refused with `--print` on Windows, whose GDI print bitmaps are 8-bit; `--pdf` takes it on every platform). Combines with `--gray`, `--transparent`, `--invert`, `--overprint`, `--gpu-pages` (the device composites at 16 bits, byte-identical to the CPU) and the band and size flags; a 16-bit page costs twice the memory (see [Size limits](#size-limits)). Combines with `--cmyk --tiff` for 16-bit CMYK TIFF, with the camera-capture flags (`--crop`, `--rectify`, `--split-spreads`, `--dewarp`; measured on the page's 8-bit levels, resampled at 16 bits) and with comic-archive input, whose images of more than 8 bits a sample keep their levels. Refused at startup with `--mono`, `--dither`, `--fax`, `--jpeg`/`--jpegopt`/`--jpegcmyk` ("--depth 16 is refused with --mono: it writes 1-bit pages; use --gray for 16-bit gray"), exit status 1. GPU decode and conversion paths return the CPU's samples; under `--backend cuda` nvJPEG2000 decodes a JPEG 2000 image, of 8 bits a component or of 9 to 16, only under the reversible 5-3 wavelet, and one under the irreversible 9-7 wavelet decodes on the CPU (logged once). |
| `--transparent` (`--transp`) | | Render over a transparent background instead of white paper, RGBA PNG, or a TIFF with a fourth, unassociated-alpha sample (`ExtraSamples` 2); with `--gray`, or under a gray `--output-profile`, a gray and alpha PNG (colour type 4) or a TIFF of a gray and an unassociated-alpha sample, the gray the `--gray` luma of the RGBA page's colour (or the profile's gray), equal to the opaque `--gray` page wherever the alpha is full. Alpha is the page's coverage × opacity and the colour is not premultiplied by it; a pixel nothing paints is `0, 0, 0, 0`. The page is painted as an isolated transparency group (a knockout one when its `/Group` says so), so a blend mode on the page sees only what the page painted. Needs `--png` or `--tiff`: PPM and JPEG carry no alpha and are refused at startup ("--transparent needs an output with an alpha channel: PPM has none; add --png or --tiff"), exit status 1, nothing rendered. Also refused with `--mono`, `--invert`, `--crop`, `--rectify`, `--dewarp`, `--split-spreads`, `--deskew`, `--clean-borders`, `--clean-background`, `--fax`, `--print` and comic-archive input. Works with every `--backend`. |
| `--tiffcompression METHOD` | | TIFF compression: `none` (default), `packbits`, `lzw`, `deflate`, or, with `--mono`, the CCITT fax codings `g3` (one-dimensional, MH), `g3-2d` (two-dimensional, MR; period 4 at 150 lines per inch or more, else 2) and `g4` (MMR, the most compact for bilevel pages). Fax-coded pages are one strip with byte-aligned end-of-line codes. `jpeg` is refused: use `--jpeg` for JPEG files. Needs `--tiff`. |
| `--fax` | `.tif` | A fax document: one TIFF Class F file (RFC 2306), `OUTPUT_PREFIX.tif`, holding every selected page. Each page is 1728 pixels across (the ITU-T T.4 scan line) at 204 pixels per inch, laid by its shorter side — a landscape page is turned a quarter counterclockwise, its top edge to the left — at `--fax-resolution` lines per inch, bilevel, one strip, coded `g3` (one-dimensional, the Class F baseline every fax reader takes; the default), `g3-2d` or `g4` by `--tiffcompression`. Pages reversed out of a flat dark ground are inverted (`--invert=auto`) unless `--invert` says otherwise; `--dither halftone` applies. If any page fails to render, no document is written and the pages not yet started are skipped. A page that runs longer than 364 mm on the fax (the T.30 B4 length) is sent as consecutive fax pages of at most 297 mm (the A4 length every receiver accepts); A4, Letter, Legal, A3 and Tabloid stay whole, since only the ratio of a page's sides sets its fax length. A very long, narrow page (a receipt roll) can still exceed the page budget at fax resolution and then fails the document. The document is always written to disk, even for a bare output prefix: `--ram` and `--ram-path` are refused. Fixes the format, geometry and resolution of its pages: refuses `--png`, `--jpeg`, `--gray`, `-r`/`--rx`/`--ry`, the `--scale-to` flags, `-x`/`-y`/`-W`/`-H`, and the camera stages `--crop`, `--rectify`, `--dewarp` and `--split-spreads`. At most 65 535 fax pages, counting the pieces of cut pages. PDF input only. |
| `--fax-resolution fine\|standard` | `fine` | Fax lines per inch: 196 (`fine`) or 98 (`standard`). Needs `--fax`. |
| `--fax-to NUMBER` | | Send the fax document once written, through the operating system's fax service: the CUPS fax queue `--fax-queue` names (`lp -d NAME -o phone=DIAL`), else HylaFAX (`sendfax -n -d DIAL`). Implies `--fax`. The number is dial characters — digits, `+`, `*`, `#`, the pause `,` — and the separators space, `-`, `.`, `(`, `)`, beginning with a digit, `+`, `*` or `#`; the dial string handed to the service drops the separators (`"+1 (555) 010-9999"` dials `+15550109999`). rrocket waits for the service to accept the job, the service's output going to standard error; a refusal or a missing service exits with status 1, naming where the document is. No modem code: dialling is the service's. Refused on Windows, where neither service exists and Windows documents no way to hand an IPP Fax Out printer the number: write the document with `--fax` and send it with a fax service. |
| `--fax-queue NAME` | | The CUPS fax queue `--fax-to` submits to: a name without white space or control characters, not beginning with `-`. Needs `--fax-to`. |
| `--dither METHOD` | | How `--mono` and `--fax` render intermediate grays: `none` (default), a 50% threshold that keeps text, line art and scanned text sharp, or `halftone`, dot patterns that keep photographs and shading legible but also dot text that is gray rather than black (a photographed or scanned page): a 4 × 4 dispersed ordered dither below 300 dpi, a stochastic clustered dot at 300 dpi or more. Needs `--mono` or `--fax`. |
| `--invert[=WHEN]` | | Invert the page's tones, as a negative, before encoding: `always` (also `--invert` alone), `never` (default; `auto` under `--fax`), or `auto`, only pages reversed out of a flat dark ground — over three fifths of the pixels within one band of 32 luma levels below mid-gray, as light text on a black or dark-coloured ground. A dark photograph or a page of saturated colours spreads over many bands and is left as it is. Applies to every format; with `--gray` / `--mono` the test and the inversion use the luma. The value takes `=`: `--invert auto` reads `auto` as the input file. |

`--gray` and `--mono` are mutually exclusive, and at most one of `--png`,
`--jpeg` and `--tiff` may be given; a conflicting pair exits with status 1.

**Extension matrix:**

| Format flag | `--mono` | `--gray` | Neither |
|---|---|---|---|
| _(default / PPM)_ | `.pbm` | `.pgm` | `.ppm` |
| `--png` | `.png` | `.png` | `.png` |
| `--jpeg` | `.jpg` | `.jpg` | `.jpg` |
| `--tiff` | `.tif` | `.tif` | `.tif` |

A gray `--output-profile` writes gray pages and names them as `--gray` does.

---

## CMYK output

`--cmyk` (with `--tiff` or `--jpeg`) and `--jpegcmyk` render each page in
the process inks of a CMYK printer, C, M, Y and K, 0 no ink:

- `DeviceCMYK` colours, images and shadings, `ICCBased` CMYK colours and
  images, and the process colorants of `Separation` and `DeviceN` colours
  keep their values: a `0 0 0 1 k` text is black ink alone, a 100 % cyan
  swatch cyan alone.  Under a CMYK `--output-profile`, `ICCBased` CMYK of
  another profile (a press other than the output's) converts to the output
  profile's ink, through the two profiles' tables under `--intent` and
  `--bpc` (so a K-only black of one
  press becomes the other's four-colour black, unless `--preserve-black`
  keeps it black ink alone); of the same profile (equal tags, whatever the
  header) it keeps its values.  An `Indexed` image over
  `DeviceCMYK`, ICC CMYK, `Separation` or `DeviceN` paints its palette's
  ink.
- Spot colorants fold into their process equivalents (their alternate
  colour's process ink).  The first four spot colorants of a page are kept
  as inks while it is painted, so an overprinting spot keeps the inks
  beneath it under `--overprint`; further ones print their alternate colour.
- Every other colour (`DeviceGray`, `DeviceRGB`, `Lab`, `CalRGB`, `ICCBased`
  RGB and gray, images and shadings in them) separates through the CMYK
  `--output-profile` when one is given, under `--intent` (default relative
  colorimetric) and `--bpc`; without one, by the conversion ISO 32000-2
  §10.4.2 defines for a device without a profile: `c = 1 − r`, `m = 1 − g`,
  `y = 1 − b`, `k = min(c, m, y)`, then `C = c − UCR(k)` (likewise M, Y)
  and `K = BG(k)`, under the `ExtGState` black-generation and
  undercolour-removal functions in effect (`BG2`/`BG`, `UCR2`/`UCR`;
  `/Default` and the initial state move the whole common part to black).
  A gray (`DeviceGray`, `CalGray`, ICC gray) is black ink alone (`0.5 g` is
  50 % K) under any functions, so black text is K only.
- Overprint (`OP`, `op`, `OPM`) is simulated with `--overprint`, as on RGB
  output; without it every object knocks out every ink beneath it.

A CMYK TIFF is `Separated` (Photometric 5) with `InkSet` 1, four samples of
8 or 16 bits (`--depth 16`), written band by band like other TIFFs, under any
`--tiffcompression` but the fax codings.  A CMYK JPEG is 8-bit, written as
Adobe JPEGs are: an `APP14` marker of colour transform 2 (YCCK), its samples
in the inverted sense that marker implies, so that readers of Adobe CMYK
JPEGs (Photoshop, Pillow) recover the inks.  `--jpegopt` applies.  With a CMYK
`--output-profile` both are tagged with it (TIFF tag 34675, JPEG `APP2`).

A CMYK page is painted on a canvas of eight inks a pixel, against the page
budget (see [Size limits](#size-limits)): 8 bytes a pixel, 16 at 16 bits.

Refused at start-up, exit status 1, nothing rendered: PNG and PPM, which hold
no CMYK ("--cmyk needs an output that holds CMYK: PPM has none; add --tiff or
--jpeg"); `--print`, `--fax`, `--mono`, `--gray`, `--dither`,
`--transparent`, `--invert`, `--crop`, `--rectify`, `--split-spreads`,
`--dewarp`, `--deskew`, `--clean-borders`, `--clean-background`, `--gpu-pages`
and comic-archive input ("--cmyk is refused with
--gray: it writes gray pages"); `--jpegcmyk` with `--depth 16`; an RGB or gray
`--output-profile` with CMYK output, and a CMYK one without it.

`--tiff --overprint` writes RGB, and CMYK TIFF is `--tiff --cmyk`.
Spot inks fold into process ink as the union of coverages
(`a + b − a·b`).

```bash
# CMYK TIFF of a press PDF at 300 dpi, overprint simulated
rrocket --cmyk --tiff --overprint -r 300 press.pdf ./out

# CMYK JPEG, separated through the printer's profile
rrocket --jpegcmyk --jpegopt quality=95 --output-profile coated.icc press.pdf ./out
```

---

## Colour management

Pages are composited in a working space (`--working-space`): sRGB, or under
an output profile by default a wide RGB space.  With an output profile each
page is then converted, once composited and band by band, to the profile's
device values,
and the output is tagged with the profile so that a colour-managed RIP or
viewer reads the values for what they are.

| Flag | Default | Description |
|---|---|---|
| `--output-profile FILE` | | Convert every page to the ICC profile `FILE` and tag the output with it: a PNG `iCCP` chunk, TIFF tag 34675 (`InterColorProfile`), JPEG `APP2` `ICC_PROFILE` segments, and with `--pdf` or `--print` an `ICCBased` colour space on every image of the PDF (PDF 1.5, 1.6 or 1.7 as the profile's ICC version needs; refused with `--print` on Windows, whose driver takes sRGB bitmaps). PPM and PGM cannot carry a profile: their pixels are still converted, and a warning says so at start-up. The profile is an RGB, gray or CMYK profile of the output (`prtr`), display (`mntr`) or colour-space (`spac`) class, with an XYZ or Lab connection space; table-based (`AToB`/`BToA`) printer profiles, the kind paper profiles are, and matrix/TRC profiles alike. A gray profile writes gray pages (PGM, gray PNG, JPEG or TIFF, gray spool pages), the gray coming from the profile rather than the luma weights of `--gray`. A CMYK profile takes `--cmyk` or `--jpegcmyk` and separates the colours that are not CMYK already (see [CMYK output](#cmyk-output)). Works at both `--depth`s (the conversion runs on 16-bit samples either way) and with `--transparent` (the alpha is unchanged; a gray profile writes gray and alpha). `--invert` complements the converted device values. Refused at start-up, exit status 1, nothing rendered: an unreadable file, a file that is not an ICC profile, a CMYK profile without `--cmyk` / `--jpegcmyk` and an RGB or gray one with them, a device-link, abstract, named-colour or input profile, an RGB profile with `--gray`, and `--mono`, `--dither`, `--fax` and comic-archive input. |
| `--intent INTENT` | the content's, else `relative` | The rendering intent of the conversion (of the separation, for a CMYK profile, which by default separates each object under its own intent): `perceptual`, `relative` (relative colorimetric), `saturation` or `absolute` (absolute colorimetric: the source white is reproduced on the paper, its tint simulated). Without it, a page converts under the one intent its content paints with (`ri`, an `ExtGState` `/RI`, an image's `/Intent`; relative colorimetric where it sets none), and a page that mixes intents converts relative colorimetric, with one warning naming the intents seen. With it, the conversion is compiled at start-up, so a profile that cannot convert under it fails before anything renders. Under `--proof`, the intent of the separation to the press (default each object's own). Needs `--output-profile` or `--proof`. |
| `--bpc` | off | Black-point compensation (ISO 18619): the page's black maps to the profile's darkest neutral, so shadow detail is kept on a paper whose black is lighter than the page's. A perceptual or saturation conversion to an ICC v4 profile always compensates, as the v4 perceptual connection space requires; so does every perceptual or saturation conversion of an `ICCBased` colour into the working space, itself a v4 profile, with or without `--bpc`. To a CMYK profile the black is the one the profile reaches as a conversion source, the round trip of its perceptual black under relative colorimetry. Under `--proof`, compensation of the separation to the press. Needs `--output-profile` or `--proof`; refused with `--intent absolute`. |
| `--preserve-black[=MODE]` | off | Keep black ink black where `ICCBased` CMYK of another profile converts to the ink of a CMYK `--output-profile` (under `--proof`, of the press). `k-only` (the bare flag): a colour of black ink alone (C = M = Y = 0) prints as black ink alone, its K through the K → K curve that matches the two profiles' blacks by L\*, so K-only text stays K-only; every other colour converts as without the flag. `k-plane`: in addition every other colour takes the curve's K and its C, M and Y are solved so that the press prints its colour, scaled down to the press's total ink limit; a colour that K cannot print within ΔE76 1 converts as without the flag. The `=` is required. Needs `--cmyk` or `--jpegcmyk` with `--output-profile`, or `--proof`; refused with `--intent absolute`. |
| `--working-space SPACE` | `wide` with `--output-profile`, else `srgb` | The RGB space the pages are composited in before the conversion to `--output-profile`: `wide`, the ROMM RGB primaries with the D50 white and the sRGB tone curve, which keeps colours outside sRGB (wide-gamut images, saturated `Lab` and CMYK colours) up to the conversion, or `srgb`. `DeviceRGB`, `DeviceCMYK` and the other device colours keep their sRGB meaning in either. Blending, and transparency groups that declare no colour space of their own, composite in the working space, and transfer functions map its components. `wide` is painted at 16 bits at either `--depth`, so its canvas counts 6 bytes a pixel against `--max-page-mib`; an 8-bit page is rounded to 8 bits after the conversion. `srgb` is painted at the `--depth` given. Pages simulating overprint (`--overprint`) are composited in sRGB, and `--gpu-pages` renders wide pages on the CPU. `wide` without `--output-profile` is refused at start-up ("--working-space wide carries its gamut to the conversion to the output profile: add --output-profile"), exit status 1. |
| `--proof[=INTENT]` | off | Soft-proof the pages: show how they print on the press their output intent names (see [Soft proofing](#soft-proofing)). `relative` (the bare flag): the paper maps to white; `absolute`: the paper's white and the press's black as measured ("simulate paper white"). The `=` is required. |

The conversion matches Little CMS (`transicc`) within ΔE00 1 on every patch
of a test chart, for every intent with and without `--bpc`, at 8 and 16 bits.
In the sRGB working space a page's colours outside sRGB are clipped to it
before the conversion; the wide working space keeps them up to it.  An RGB
or gray profile converts a page under a single intent: objects of different
intents on one page share it.  A CMYK profile, and the press under
`--proof`, separates each object under its own intent unless `--intent` is
given.

### Soft proofing

`--proof` shows on screen how a document prints on the press it was prepared
for. The press is the output intent of the page (a page's own
`/OutputIntents`, PDF 2.0) or of the document (the catalog's): of the array,
the first intent of subtype `GTS_PDFX` that embeds a `/DestOutputProfile`,
else the first of any subtype (`GTS_PDFA1`, `ISO_PDFE1`, …) that does. Its
profile must be CMYK. Each page is painted as that press's process ink, as
`--cmyk` paints it: `DeviceCMYK`, `ICCBased` CMYK of the press's profile and
process colorants keep their values, `ICCBased` CMYK of another profile
converts to the press's ink, spot colorants fold into their process
equivalents, and every other colour separates through the press profile under
`--intent` (default each object's own intent) and `--bpc`; `--overprint` simulates overprint, so
overprinted inks proof as printed. The ink is then converted to sRGB, or to an
RGB or gray `--output-profile` (the display profile, which the output is
tagged with), under the proof intent, without black-point compensation.
`--proof=absolute` takes any display profile, matrix/TRC or table-based.

The proof matches Little CMS's soft proof (`transicc -p … -m`) within ΔE00 1
at 16 bits and within 1.2 at 8 bits, where the page's ink and the display
values are each rounded to 8 bits; colours darker than the press's black are
excluded from the 8-bit comparison. Every page of a proof is painted on the
ink canvas, which takes 8 bytes a pixel at 8 bits (16 at 16) where an RGB page
takes 3; the page budget (`--max-page-mib`) counts it.

Refused at start-up, exit status 1, nothing rendered: a document without
`/OutputIntents` (and no page with its own), an output intent that embeds no
profile or refers to an external one (`/DestOutputProfileRef`), a profile that
does not parse, and one that is not CMYK, such as the sRGB intent of a PDF/A
file, which describes a display: there is nothing to proof against, and
`--output-profile` takes a display profile. Also refused: `--cmyk`,
`--jpegcmyk`, `--transparent`, a CMYK `--output-profile`, `--mono`,
`--dither`, `--fax` and comic-archive input.

```bash
# How a PDF/X file prints, on this screen's profile, paper white simulated
rrocket --png --proof=absolute --output-profile display.icc -r 150 book.pdf ./proof

# With overprint simulated and perceptual separation
rrocket --png --proof --overprint --intent perceptual book.pdf ./proof
```

```bash
# A fine-art print file: 16-bit TIFF for the paper profile, perceptual
rrocket --depth 16 --tiff --output-profile paper.icc --intent perceptual -r 360 art.pdf ./out

# Print through the profile, with black-point compensation
rrocket --print --output-profile paper.icc --bpc art.pdf
```

---

## PDF output

`rrocket --pdf [OPTIONS] <INPUT> <OUTPUT>` writes one PDF holding each
selected page as a single image, instead of a file per page.

| Flag | Default | Description |
|---|---|---|
| `--pdf` | | Write the selected pages as one PDF of page images, named `OUTPUT`, with `.pdf` appended unless it already ends in `.pdf` (in either case). Each page is one image at `-r` / `--rx` / `--ry` (default 150 dpi), in colour, or gray with `--gray` or a gray `--output-profile`, of 8 bits a sample or 16 with `--depth 16` (PDF 1.5), tagged with `--output-profile` (an RGB or gray profile, an `ICCBased` colour space on every image; a CMYK profile is refused, the PDF holding RGB or gray pages), on every platform. It takes the page range flags, `--box`, `--rotate`, the page area (`-x`/`-y`/`-W`/`-H`), `--invert`, the camera-capture flags, `--deskew`, `--clean-borders` and `--clean-background` as the image outputs do, and pages render for viewing unless `--purpose` says otherwise. The output holds the page images, the outline and the information given, and nothing else of the source: no text, fonts, annotations, links, metadata, dates or identifier. The same input and flags write the same bytes with the same build, whatever the thread count. Pages are begun in page order and appended as they finish, as under `--print`, so a long document is not held in memory. PDF input only. |
| `--pdf-jpeg[=QUALITY]` | off (Flate) | Store the page images as baseline JPEG (`DCTDecode`) of quality 1 to 100, 75 when no quality is given, instead of lossless Flate. The quality is given with `=` (`--pdf-jpeg=85`). 8-bit pages of at most 65 535 pixels a side; refused with `--depth 16`. Needs `--pdf`. |
| `--pdf-title TEXT` | none | The document's title. The source's title is not copied. Needs `--pdf`. |
| `--pdf-producer TEXT` | none | The producer recorded in the document. Needs `--pdf`. |
| `--no-outline` | off | Do not copy the document's outline. Needs `--pdf`. |

**Page size.** A page written whole takes the source page's size (the
rendered box, after `--rotate`), also under unequal `--rx` / `--ry`. A page
that is an area of the source page (`-x`/`-y`/`-W`/`-H`) or that a stage
reshapes (`--crop`, `--rectify`, `--split-spreads`, `--dewarp`) is its pixels
over the resolution.

**Outline.** The source's outline is copied by page: titles, nesting and the
page each entry opens, at its top left corner. Entries count output pages:
under a page range (`-f`/`-l`, `--odd`, `--even`) an entry opens the page
written for its source page, and under `--split-spreads` the first of the
pages made from it. An entry whose page is not written, or that opens no
page, opens the page of the first entry below it whose page is written; with
none, it is left out. Entry styles, zoom and the open or closed state are not
copied: top-level entries are shown, the entries below them closed.

**The file is complete or absent.** The document is written to a temporary
file beside the output (`OUTPUT.pdf.<random>.part`) that takes the output's
name once the last page is in it. If a page fails to render (the run then
exits with status 1 naming the page, the pages not yet started skipped), the
output cannot be written, or the run is interrupted, the temporary file is
removed, an earlier file of the output's name is left as it was and the
message ("no PDF written: …") names the output. Only a process that ends
without returning leaves a `.part` file: one killed outright, interrupted a
second time (the second interrupt ends it at once) or aborted. Its name is
unique to the run, so no later run writes to it or removes it, and a
leftover `.part` file is safe to delete. The output is always written
where it is named, also for a bare name such as `out`: RAM output does not
apply, `--ram` and `--ram-path` are refused and `--no-ram` changes nothing.
An output that is the input file is refused, and so is one with no file
name (a name ending in a path separator, `.` or `..`): name the PDF.

**Refused with `--pdf`**, at start-up, exit status 1, nothing written:
`--png`, `--jpeg` / `--jpegcmyk`, `--tiff`, `--mono`, `--dither`, `--fax`,
`--print`, `--cmyk`, `--transparent`, `--singlefile`, `--sep`, `--forcenum`,
the `--scale-to` flags, `--ram` / `--ram-path`, and comic-archive input.

```bash
# A 300 dpi gray image PDF of a document, its outline kept
rrocket --pdf --gray -r 300 in.pdf out

# JPEG page images of quality 80, pages 10 to 40, with a title
rrocket --pdf --pdf-jpeg=80 -f 10 -l 40 --pdf-title "Chapter 2" in.pdf chapter2.pdf
```

---

## Printing

| Flag | Default | Description |
|---|---|---|
| `--print` | | Print the selected pages through the operating system's print service instead of writing files; no `OUTPUT_PREFIX` is given. The pages are rendered at `-r` / `--rx` / `--ry` (default 600 dpi, or 360 dpi for a page whose 600 dpi canvas would hold more than the 1.8 GB of a 600 MP 8-bit RGB page: at 8 bits a page of more than about 1 667 sq in, larger than A0 or 36 × 44 in; under `--depth 16` or in the `wide` working space, half that area; on the ink canvas of a page simulating overprint or whose page group composites in CMYK, 3/8 of it), in colour, or gray with `--gray` / `--mono`, for printing (`--purpose print` unless `--purpose` is given), and written as one PDF holding each page as a single image at that resolution, which CUPS's `lp` submits. The queue's filters fit the images to the printer — media and orientation, colour, resolution and two-sided sheets — without rendering the pages again. On Windows an IPP printer that accepts PDF is handed the same PDF, and for every other job the pages go to the printer's driver through GDI instead (see [Printing on Windows](#printing-on-windows)). Pages are begun in page order and appended to the spool in page order as they finish, a page once it and every page before it are done; no page is begun more than two per render thread past the first page not yet appended, so a long document is not held in memory. On Linux and macOS the spool is an anonymous temporary file, readable by no other user and gone however rrocket ends, in `$TMPDIR` when set, else `/var/tmp`; `lp` reads it as its standard input. If any page fails to render, nothing is submitted (on Windows the job is aborted) and the pages not yet started are skipped. rrocket waits for `lp` to accept the job, `lp`'s output going to standard error; a refusal exits with status 1. The job is named after the input file. Refuses `--png`, `--jpeg`, `--tiff`, `--singlefile`, `--fax`, `--ram` / `--ram-path` / `--no-ram`, `--sep`, `--forcenum` and the `--scale-to` flags. PDF input only. |
| `--printer NAME` | default destination | The CUPS destination (`lp -d NAME`), a queue or `queue/instance`; on Windows a printer's name as `--list-printers` writes it (`"Microsoft Print to PDF"`). `--list-printers` lists them. Implies `--print`. When `lp` refuses the job, the message points at `--list-printers`. |
| `--print-file PATH` | | Windows: the file a printer that prints to a file writes — one whose port is `PORTPROMPT:` or `FILE:` or a path, as Microsoft Print to PDF and the XPS Document Writer — which it would otherwise ask for in a dialog. Such a printer is refused without it, before anything renders, and it is refused with any other printer and on Linux and macOS. A relative path is taken from the working directory. Implies `--print`. If the job fails, the file is removed. |
| `--list-printers` | | List the printers `--printer` can name, one per line, the default one followed by a tab and `default`, then exit: the CUPS destinations (`lpstat -e`, the default from `lpstat -d`), or on Windows the local and connected printers (`EnumPrintersW`, the default from `GetDefaultPrinterW`). Takes no input, output prefix or other flag. With no printers, writes nothing to standard output and says so on standard error. |
| `--copies N` | the queue's setting | Copies (1–9999), `lp -n N`. On Windows a printer handed the PDF takes them in the job's print ticket (`psk:JobCopiesAllDocuments`), which needs its `copies-supported` to reach N; otherwise the job goes through GDI, where the driver makes them, collated, when it says it can make that many collated and keeps them in its settings, and else rrocket renders and sends the pages N times in one job, in order (logged at `info`), and under `--duplex` a copy of an odd number of pages ends with a blank back, so that the next copy starts on a sheet of its own. Needs `--print`. |
| `--duplex long\|short` | the printer's setting | Two-sided printing, the sheet turning on its long or short edge (`-o sides=two-sided-long-edge` / `two-sided-short-edge`). On Windows a printer handed the PDF takes it in the job's print ticket (`psk:JobDuplexAllDocumentsContiguously`), which needs that keyword in its `sides-supported`; otherwise the job goes through GDI (`dmDuplex` `DMDUP_VERTICAL` / `DMDUP_HORIZONTAL`), where a printer whose driver does not print two-sided, or drops the setting, is refused before anything renders. Needs `--print`. |

```bash
# The queues --printer can name
rrocket --list-printers

# Print pages 1–4 to the default printer at 600 dpi
rrocket --print -l 4 document.pdf

# Two copies, two-sided, gray, on the queue "Office"
rrocket --printer Office --copies 2 --duplex long --gray document.pdf

# Windows: Microsoft Print to PDF, writing report-printed.pdf
rrocket --printer "Microsoft Print to PDF" --print-file report-printed.pdf report.pdf
```

### Printing on Windows

A Windows print job takes one of two routes, chosen before the first page
renders:

- **PDF pass-through.** A printer on an IPP queue that accepts
  `application/pdf` is handed the PDF of page images that CUPS's `lp` is
  handed elsewhere, untouched, through the spooler; the printer fits the
  pages to its media. `--copies` and `--duplex` go in the job's print
  ticket. The document is written to an anonymous temporary file in the
  system's temporary directory while the pages render, and the printer's
  job is started only once it is complete: a page that fails to render, or
  an interrupt before then, leaves no job in the queue. If the queue then
  does not take the job, rrocket exits with status 1 and one message naming
  the queue, the step that failed and the system's error code ("the print
  job was not accepted by …"); nothing is sent again through GDI.
- **GDI.** Every other job: a printer that is not an IPP queue or does not
  accept PDF, a job with `--print-file`, a session that is not interactive
  (ssh, a service, a scheduled task not run in the user's logon session:
  Windows passes documents through from an interactive session only), and
  a job whose `--copies` is more than the printer's `copies-supported` or
  whose `--duplex` edge is not in its `sides-supported` (a printer that
  reports neither attribute is handed the PDF only for a job with neither
  flag). The rest of this section describes this route.

With `RUST_LOG=info`, a job handed over as PDF logs `printing "NAME" as
PDF`, and a job that an IPP queue accepting PDF still takes through GDI
logs `printing "NAME" through GDI:` and the reason. The `RR_PRINT_ROUTE`
environment variable overrides the choice: `gdi` sends every job through
GDI without asking the queue; `pdf` hands over the PDF or exits with an
error saying why the job cannot be handed over; `auto`, or the variable
unset, is the rule above; any other value is an error before anything
renders. `--depth 16` and `--output-profile` are refused with `--print` on
Windows on either route.

On the GDI route nothing fits the pages to the printer for rrocket, so it
does what CUPS's filters do, page by page:

- **Paper:** the printer's default paper for the user (there is no
  `--media`, as on CUPS).
- **Orientation:** a page wider than tall is printed on the sheet turned to
  landscape (`dmOrientation`, `ResetDCW` between pages), a page not wider
  than tall on the upright sheet; mixed sizes and orientations in one job are
  handled page by page. Where the driver does not turn the sheet, rrocket
  turns the page a quarter counter-clockwise, its top to the sheet's left
  edge.
- **Fit:** a page larger than the printable area (`HORZRES` × `VERTRES`)
  is scaled down to fit it, keeping its aspect; a smaller page prints at its
  size. Either is centred on the sheet (`PHYSICALWIDTH` × `PHYSICALHEIGHT`,
  less `PHYSICALOFFSETX`/`Y`), as far as the printable area allows, so
  unequal margins do not shift it.
- **Resolution:** without a resolution flag each page renders at the
  printer's resolution (`LOGPIXELSX`/`LOGPIXELSY`, the lower of the two), at
  most the 600 / 360 dpi default above, times the fit scale, so the copy to
  the device is 1:1; a resolution flag renders at that resolution, and the
  page is stretched to its place (`HALFTONE`). A page whose printed size is
  known only after it renders (`--crop`, `--rectify`, `--split-spreads`,
  `-x`/`-y`/`-W`/`-H`) renders at the printer's resolution within the
  default, and is scaled down to its place only where it is fitted.
- **Bitmaps:** colour pages go out as 24-bit bitmaps, gray pages as 8-bit
  ones with a gray palette, `--mono` pages as 1-bit ones. GDI has no 16-bit
  print bitmap, so `--depth 16` is refused with `--print` on Windows. A page is sent with
  `StretchDIBits` in bands of at most 16 MiB of bitmap; a page stretched to
  its place sends each band with a row past each inner edge and clips it to
  its own rows, so the `HALFTONE` filter shows no seam between bands. A band
  the driver does not draw aborts the job, naming the rows.
- **Colour:** `--gray` and `--mono` ask the driver for monochrome
  (`dmColor`); colour pages leave the printer's setting. The bitmaps reach
  the driver as sRGB, so `--output-profile` (and with it `--working-space
  wide`) is refused with `--print` on Windows, before anything renders.
- **Order:** pages are drawn in page order by one thread, which owns the
  printer's device context; the render threads never touch it.

The GDI job starts before the first page renders and ends after the last; a
page that fails to render, a page the driver refuses, or an interrupt
aborts it, and the `--print-file` it was writing is removed. An interrupt is
Ctrl-C or Ctrl-Break, the console closing, the user logging off or the
system shutting down: no further page is begun, the pages rendering finish,
and rrocket exits with status 1 ("nothing printed: interrupted"). A second
Ctrl-C quits at once, and the console closing gives rrocket only the
system's few seconds of grace; either can leave the incomplete job to the
spooler and the file in place. An interrupt once the last page is drawn
and the job is being handed to the spooler cannot abort it: rrocket says
so ("the print job is already with the spooler"), and the job prints
unless cancelled in the printer's queue. rrocket never shows a print dialog.
Print to PDF writes the file before rrocket exits on the machine tested.

Printing is tested through a CUPS `everywhere` queue on `ippeveprinter`, a
virtual IPP printer, on Linux, and on Windows 11 through Microsoft Print to
PDF with `--print-file` (A4 and Letter paper, mixed page sizes and
orientations, the fit and centring checked by rendering the PDF it wrote,
`--copies 2` sent twice). No physical printer has been tested, so
`--duplex` back-side orientation and `--copies` on a printer without copy
support are untested, and on Windows duplex and driver-made copies are
untested (Print to PDF prints one-sided, one copy at a time). The PDF
pass-through route is tested only on an emulated IPP printer
(`ippeveprinter` behind a queue on the Microsoft IPP Class Driver, Windows
11 build 26200, from an interactive session): no real printer has been
handed a PDF, so how a printer fits pages that differ from its media, and
whether it honours the ticket's copies and sides, are untested. The
automated tests reach no IPP queue; they cover the route's choice, its
print ticket and its refusals. `--fax-to` is tested only against a stand-in `sendfax` and by
checking the `lp` command line it builds; no fax has been sent through a
CUPS fax queue or HylaFAX.

---

## Rendering

| Flag | Default | Description |
|---|---|---|
| `--aa yes\|no` | `yes` | Antialias text. `no` draws glyphs with hard, bilevel edges. |
| `--aaVector yes\|no` | `yes` | Antialias path fills, strokes and clips. `no` draws them with hard, bilevel edges. |
| `--overprint` | off | Simulate overprint (`OP`, `op`, `OPM`; ISO 32000-1 §8.6.7) for pages that use it. Without it every object knocks out what lies beneath it. A page on which some graphics state reachable from its content or from a drawn annotation sets `OP` or `op` is painted in four process and four spot inks and converted to RGB at the end of the page; an overprinting object leaves the inks it does not paint. A transfer function (`TR`, `TR2`) maps the inks: its red, green, blue and gray functions apply to cyan, magenta, yellow, and to black and the spot inks. The first four spot colorants of a page take the spot inks; further ones print their alternate colour in process ink and are named in a warning. Other pages render exactly as without the flag. With `--cmyk` the same simulation runs on the CMYK page, which is then written as its inks. The first overprint page builds a colour table once per process (about 0.75 s, 4.4 MB); pages rendering in parallel wait for it, so the first overprint page of a run is that much slower. Images, shadings and tiling-pattern cells paint the inks of their own colorants, `DeviceCMYK` ones their process inks; `ICCBased` CMYK colours print as the process ink that reproduces their profile's colour. Not simulated: a transparency group as a whole paints every ink. A black or near-black gray or RGB colour prints as a rich black balanced so that its antialiased edges stay neutral, within two counts of black when solid. |
| `--text-layers-only` | off | Draw layered (mixed raster content) scans as their text layers alone, for OCR. **Lossy.** An image drawn through a one-bit mask (a stencil `/Mask`, or an `/SMask` of one bit a sample), a layered scan's text layer, is painted black through its mask, its own colour samples not decoded; an image that is not a text layer and whose drawn box contains the box of a text layer the page's content stream draws (within one pixel), the scan's background, is not drawn. The colours of the text and the background, photographs in the background included, are lost. Pages without a text layer, and the other content of a page with one (vector text, other images), render as without the flag. Images inside forms are drawn as text layers too, but only text layers drawn by the page's own content stream mark a background. |
| `--draft-jpeg` | off | Decode JPEG (`DCTDecode`) images approximately where it saves work, for OCR and previews. A JPEG drawn at half, a quarter or an eighth of its pixel size or less, whose width and height that fraction divides, is decoded at that size: each block transformed straight to fewer samples, each the mean of the square of samples it stands for, and subsampled chroma (4:2:0) decoded on the same grid instead of up-sampled. Pixels change slightly (see the measurements in ROADMAP.md); off, every JPEG decodes exactly as before. A 4:2:2 or 4:4:0 colour JPEG, one whose frame size differs from its dictionary's, and GPU decodes are decoded in full. PDF input only. |
| `--hide-annotations` | off | Draw no annotations (form fields, comments, stamps): the page content alone. |
| `--no-system-fonts` | off | Do not search the system font directories for fonts the document does not embed: draw them from `RROCKET_FONT_DIR` and the faces compiled into the binary only. |

Fonts a document does not embed are drawn with substitutes: the installed
Liberation (or Arial / Times New Roman / Courier New) family when found,
else faces compiled into the binary; CJK, Arabic and Thai text uses an
installed face of that script, and any character the substitute lacks is
drawn from an installed face that covers it. `RROCKET_FONT_DIR` names extra directories
to search first, in `PATH` syntax (`RROCKET_FONT_DIR=/opt/fonts:$HOME/fonts`), for both
the substitutes and the per-character faces; library callers set the same list through
`SessionConfig::font_dirs`. A character no installed face covers is drawn from the Noto
fallback faces compiled into the binary (Greek, Cyrillic, Hebrew, Arabic, Devanagari, Thai,
Bengali, Tamil, Armenian, Georgian, Ethiopic, symbols; the default `bundled-fonts` feature), so these scripts draw on a server with no
fonts installed; a build with `--no-default-features` omits them.

The font directories are read once per process and directory list, including
their subdirectories; a directory reached through more than one path or a
symbolic link is read once, and the walk stops after 10 000 directories with
a warning. The system directories searched are those of the operating
system rrocket was built for: the Windows and macOS font directories are
searched only on Windows and macOS.

---

## Camera-captured pages

These flags run [`rasterrocket-camera`](api-reference.md#rasterrocket-camera-crate--camera-capture-page-cleanup)
on each rendered page. A stage whose detector is not confident leaves the page
unchanged, so flatbed scans and born-digital pages are written exactly as
without the flags.

| Flag | Default | Description |
|---|---|---|
| `--crop` | off | Find a page photographed on a darker surround and crop to its bounding box. Unrelated to `-x`/`-y`/`-W`/`-H`, which crop a fixed pixel region. |
| `--rectify` | off | Find that page, correct the perspective and crop to the page. Supersedes `--crop` when it applies. |
| `--split-spreads` | off | Split a double-page spread at its gutter. The halves of page N are written with an `a` (left) and `b` (right) suffix: `out-07a.png`, `out-07b.png`. Pages not detected as spreads keep their usual name. |
| `--dewarp` | off | Straighten text lines curved by a page bending toward the spine. Experimental: vertical displacement only. Pages whose lines are already straight, or with fewer than five text lines, are written unchanged. |
| `--deskew` | off | Straighten a page scanned at a slant: measure the tilt of its lines, up to ±6.75°, to about 2/W radians on a page W pixels wide (0.05° for A4 at 300 dpi), and rotate the page about its centre to correct it, white filling the corners; the page keeps its size. A page without a confident angle (the profile of its rows varies less than threefold across the angles searched: photographs, blank pages, pages without lines of text) or tilted by less than 0.05° is written unchanged. Gray output only: needs `--gray`, `--mono`, `--fax` or a gray `--output-profile`, and is refused at start-up otherwise ("--deskew applies to gray pages only: add --gray, --mono or --fax, or drop --deskew"), with `--cmyk` and with `--transparent`, exit status 1. Works at `--depth 16` (measured on the 8-bit levels, rotated at 16 bits). Renders the page whole. |

The stages run crop or rectify → split → dewarp → deskew, on PDF and
comic-archive input alike. Detection runs on the page's luma, its nearest 8-bit levels under
`--depth 16`. `--gray` and `--mono` output is written from the processed
luma; colour output applies the same geometry to each colour channel, so
colour is kept, and a 16-bit page is resampled at 16 bits.

```bash
# Phone captures of an open book, held square to the camera: crop and split
rrocket --crop --split-spreads --gray --png -r 300 book.pdf ./out

# Captures at an angle: rectify, split and straighten each page
rrocket --rectify --split-spreads --dewarp --gray --png -r 300 book.pdf ./out
```

---

## Scans for OCR

These flags prepare scanned pages for text recognition, through the
[OCR-preparation operations](api-reference.md#ocr-preparation) of
`rasterrocket-camera`. Each measures the page and leaves it unchanged when the
measurement declines, so born-digital pages are written exactly as without the
flags. The arithmetic is integer, so output is identical on every platform.

| Flag | Default | Description |
|---|---|---|
| `--clean-borders` | off | Whiten the dark strips and wedges a scanner leaves along the edges of a smaller or askew page: dark regions (luma below 128) joined to the edge that lie wholly within a band 6 % of the shorter side deep. The page keeps its size and resolution. A bar or rule running further into the page is kept whole; a page with no such region, or on a dark ground (more than half of it dark, as a reversed-out or full-bleed page), is written unchanged. Punch holes and soft gray gutter shadows are left. |
| `--clean-background` | off | Make the paper white under uneven lighting: the paper level is measured in tiles of 1/8 inch and divided out, so a sample at or above 15/16 of the paper around it becomes white and ink keeps its tone relative to the paper. A page whose background is already white (a born-digital page) is written unchanged. A light photograph loses its gradual shading, and a paper tint survives in colour output, since one gain scales every channel: meant for scans, not for pages with a text layer. |
| `--threshold METHOD` | `fixed` | How `--mono` and `--fax` choose black: `fixed`, luma below 128, or `sauvola`, black where a pixel is darker than `m · (1 − 0.34 · (1 − s / 128))`, `m` and `s` the mean and standard deviation of the 0.33-inch square around it; luma below 32 is always black. It follows paper whose brightness varies across the page where a fixed threshold blackens the dim parts. Needs `--mono` or `--fax` ("--threshold sauvola applies to bilevel output only: add --mono or --fax, or drop --threshold") and is refused with `--dither halftone`, exit status 1. A reversed-out page needs `--invert`, which runs first; a halftoned photograph is thresholded dot by dot. |

`--clean-borders` and `--clean-background` measure on the page's luma (its
nearest 8-bit levels under `--depth 16`) and apply to every colour channel at
the page's depth; with `--gray`, `--mono` or `--fax` they process the luma.
They work with colour, gray, mono and fax output at 8 or 16 bits, and are
refused with `--cmyk` and `--transparent`. All three render the page whole.
Windows are sized by the smaller output resolution; for comic-archive input,
whose pages carry none, by the long side over 11 inches.

The stages run crop or rectify → split → dewarp → deskew → `--clean-borders`
→ `--clean-background` → `--invert` → the threshold.

```bash
# A batch of unevenly lit flatbed scans, bilevel for OCR
rrocket --deskew --clean-borders --clean-background --mono --threshold sauvola --tiff -r 300 scans.pdf ./out
```

---

## Passwords

| Flag | Description |
|---|---|
| `--password PASSWORD` | Password for an encrypted PDF, tried as the user password and then as the owner password. `--upw` and `--opw` are aliases. Not needed when the user password is empty. |
| `--decrypt-owned` | Authorise decrypting an encrypted (Standard Security Handler) document without the interactive confirmation. Use it only for documents you own or are entitled to access. `RROCKET_DECRYPT_OWNED=1` does the same. |

Decryption runs in process (RC4, AES-128 and AES-256; revisions 2 to 6);
nothing is written to disk. Without `--decrypt-owned` or
`RROCKET_DECRYPT_OWNED=1`, an encrypted document prompts for a private-copy /
liability confirmation (default: no). A non-interactive run with neither set
exits with an error instead of removing the protection silently. A password
is an input to decryption, not an authorisation: `--password` alone does not
pass the gate. A wrong password, or none where one is needed, is an error
that says so.

---

## Parallelism and output

| Flag | Default | Description |
|---|---|---|
| `--threads N` | `0` (auto) | Number of render threads. `0` = `RAYON_NUM_THREADS` when set, else one thread per physical core of the CPUs rrocket may run on (Linux: its affinity mask and the CPU topology; macOS: `hw.physicalcpu`; elsewhere, or when the topology cannot be read, one per logical CPU), never more than the logical CPUs a CPU quota allows. A second thread on a core shares its caches and memory bandwidth, which bound a page's area-proportional passes: on a 12-core, 24-thread Ryzen 9 9900X3D, 12 threads render text documents 8–9 % faster than 24 at 150 dpi RGB and 12–37 % faster at 300 dpi gray, and a scanned document 5 % slower at 150 dpi. Windows counts logical CPUs (untested there). |
| `--max-page-mib MIB` | `1716` (1.8 GB) | The most a page's bitmap may hold, in MiB of canvas (3 bytes a pixel for 8-bit RGB, 4 under `--transparent`, 8 on the ink canvas of `--cmyk` and `--overprint` pages, twice as many under `--depth 16`), 1 to 2³¹. A larger page is refused before anything is allocated; see [Size limits](#size-limits). Comic pages are held to it as decoded. |
| `--band-mib MIB` | `64` | The memory of a band of a page while it renders, 1 to 65 536. A page larger than one band renders in bands written as each completes; see [Size limits](#size-limits). |
| `--max-archive-mib MIB` | `4096` | Comic input: the most an archive's entries may decompress to in total, at least 1. An archive over it is refused whole as a possible decompression bomb (exit status 1). |
| `--sep CHAR` | `-` | Separator between prefix and page number (`out-1.ppm`, `out_1.ppm`, etc.). |
| `--forcenum DIGITS` | — | Zero-pad page numbers to at least DIGITS digits (`001`, `002`, …), 1 to 10: a page number has at most 10 digits. |
| `-P` / `--progress` | off | Print per-page progress (page done, elapsed, ETA) to stderr. |
| `--timings` | off | Print per-page wall time and thread index to stderr for profiling. |
| `--strict` | off | Fail a page when one of its images or content streams cannot be decoded or drawn, or decodes only in part, or when one of its shadings has a `Function` that yields no colour. Without it the image, stream or shading is skipped (or drawn from the data that decoded), the page is written, and a warning naming the page and object goes to stderr. |
| `--purpose view\|print` | `view` (`print` under `--print`) | What the pages are rendered for. `view`: optional-content groups (layers) take their View usage state, and annotations flagged NoView are omitted. `print`: layers take their Print usage state, and only annotations flagged Print are drawn. Annotations flagged Hidden are never drawn. |

---

## Output destination (RAM-backed by default)

| Flag | Default | Description |
|---|---|---|
| `--ram` | (heuristic) | Force RAM-backed output even when `OUTPUT_PREFIX` looks like a path. Refused on systems without `/dev/shm`; use `--ram-path` there. Mutually exclusive with `--no-ram`. |
| `--no-ram` | (heuristic) | Force on-disk output. Disables the default tmpfs redirect for bare stems and writes pages exactly at `OUTPUT_PREFIX`. Mutually exclusive with `--ram`. |
| `--ram-path PATH` | `/dev/shm/rrocket-<pid>-<nanos>/` | Override the tmpfs directory used by RAM-backed output. Implies `--ram`. The path must not exist: rrocket creates the directory and removes it, with everything in it, on exit like the default one; an existing path is refused. |

By default `rrocket` redirects rendered pages to a freshly-created tmpfs directory under `/dev/shm` whenever the output prefix is a bare stem, because writing to disk is 10–20× slower than RAM and dominates wall time on JPEG-heavy workloads. The directory is printed on stderr at startup and on stdout, for a consumer that reads the pages while rrocket runs (the directory is removed when it exits, see below), and the prefix's file name is the stem inside it (`<dir>/out-1.ppm`, …). The examples in this reference write to `./out`, a path, so their pages stay on disk. On systems without `/dev/shm` (macOS, Windows, the BSDs) there is no default redirect: a bare stem writes to the working directory, `--ram` is refused, and RAM-backed output needs `--ram-path` pointing into a RAM disk you have mounted. On macOS, `diskutil erasevolume APFS rrocket $(diskutil image attach --noMount ram://4194304)` mounts a 2 GiB one at `/Volumes/rrocket` (`hdiutil attach -nomount ram://4194304` on releases without `diskutil image`). On Apple-silicon Macs a RAM disk is no faster than the internal SSD for page output. RAM output is refused where the system's available memory cannot be read (the BSDs), since pages could not be moved to disk before memory runs out. The RAM directory is readable by its owner only.

**The RAM directory is removed when rrocket exits**, whether every page rendered or not, and when it is interrupted. RAM output is for a consumer that reads pages while rrocket is still running; to keep the pages, give a path-like prefix (`./out`, `/data/out`) or pass `--no-ram`. An interrupt (below) stops the run and removes the directory. A process killed outright (`SIGKILL`, a second interrupt) or aborted by a panic leaves the directory behind; `/dev/shm` and a RAM disk are cleared at reboot, a `--ram-path` elsewhere is not. A standard output that is a closed pipe does not fail the run: the directory's name is written to no one.

**Interrupting a run.** Ctrl-C (`SIGINT`), and on Linux and macOS also `SIGTERM` and `SIGHUP`; on Windows Ctrl-C, Ctrl-Break, the console closing, the user logging off and the system shutting down. The first interrupt stops the run: no further page is begun, the pages rendering finish, the RAM directory is removed and rrocket exits with status 1 (`rrocket: interrupted: ...`). A second Ctrl-C ends rrocket at once. A signal ignored when rrocket starts (`nohup`) stays ignored. An interrupt before the output is set up (the decryption prompt, a document still arriving on standard input) ends rrocket at once, as before.

**Page files are complete or absent.** Each page file, on disk or in RAM, is written as `<name>.part` and renamed to its name once complete, so a reader that sees `out-07.ppm` sees all of it. A page that fails is removed. Only a process that ends without returning while a page is being written leaves a `.part` file: one killed outright, interrupted a second time (the second interrupt ends it at once) or aborted. An existing page file that rrocket cannot open for writing is left as it was, and the page fails.

**Bare stem vs path heuristic:** prefixes containing `/` or starting with `.` (e.g. `./out`, `/tmp/p`, `out/dir/p`) are treated as path-like and write to disk literally. Bare stems (e.g. `out`, `p`, `cover`) are redirected to tmpfs. `--ram` overrides the heuristic to redirect anyway; `--no-ram` overrides it to write to disk anyway.

A built-in spill policy reads the kernel's available-memory estimate and the free space of the RAM file system before each page is written (at most once per 100 ms). From the first page that finds the available memory below 1 GiB, or the free space below one page per render thread (the largest page written so far) plus 64 MiB, that page and every later one are written to disk at `OUTPUT_PREFIX`, with a one-shot warning on stderr. The free space matters because a RAM file system has a size of its own (`/dev/shm` is half the memory by default), reached before memory runs out. A page whose write finds the RAM file system full anyway is written again on disk, and every later page with it; a page written in bands is rendered again for that. The free space is read with `statvfs` on Linux and macOS; on Windows only a full RAM disk's failed write spills. The estimate is `MemAvailable` from `/proc/meminfo` on Linux, `kern.memorystatus_level` × `hw.memsize` on macOS and `ullAvailPhys` of `GlobalMemoryStatusEx` on Windows.

---

## Backend selection

| Flag | Default | Description |
|---|---|---|
| `--backend auto\|cpu\|cuda\|vaapi\|vulkan\|d3d12` | `auto` | Compute backend for image decoding and the GPU kernels. |
| `--vaapi-device PATH\|auto` | `auto` | VA-API DRM render node; `auto` probes for one (only used with `auto` or `vaapi`). |
| `--vulkan-device INDEX\|NAME` | automatic | Vulkan device, by index or name substring (only used with `auto` or `vulkan`). |
| `--d3d12-device INDEX\|NAME\|warp` | automatic | Direct3D 12 adapter, by index, name substring or `warp` for the WARP software adapter (only used with `d3d12`; `PDF_RASTER_D3D12_DEVICE` when absent). |
| `--gpu-pages` | off | Render qualifying pages whole on a Vulkan, Direct3D 12 or CUDA GPU beside the CPU workers, byte-identical to the CPU. Needs a build with the `vulkan` feature and `--backend auto` or `vulkan`, a Windows build with the `d3d12` feature and `--backend d3d12`, or a build with the `cuda` feature and `--backend cuda`; and `--aaVector yes`; see below. |
| `--gpu-devices LIST\|all` | the `--gpu-pages` device | The devices `--gpu-pages` renders on: comma-separated indices (CUDA ordinals under `--backend cuda`) or name substrings, or `all` (every usable GPU). Needs `--gpu-pages`; see below. |
| `--prefetch` | off | Prefetch image XObjects into the device-resident image cache when the document is opened. Present only in a binary built with the `cache` feature; worth it for long or repeated renders of one document. At a fixed resolution (no `--scale-to*`, fax or per-page print resolution) an image every draw of which on its page is smaller than the image is not prefetched: such a draw is resampled on the CPU and never reads the cache. |

When `--backend` is omitted, the `PDF_RASTER_BACKEND` environment variable is
read (same values; `vaapi` only in a build with the `vaapi` feature, and an
unrecognised value warns and means `auto`); if neither is set the backend is `auto`.

**`auto`** — the CPU. `auto` initialises no GPU backend at start-up: no Vulkan device, CUDA context, image cache or nvJPEG decoder (`--gpu-pages` opens a Vulkan device of its own when the first page that may render on it is reached). A GPU session's start-up (a CUDA context and its kernels, about 70 ms, or a Vulkan device, 50–100 ms, plus their teardown) costs more than the image cache and the ICC lookup table save on every document measured, scanned, vector and mixed, 1 to 40 pages at 150 and 300 dpi. In an `nvjpeg2k` build, nvJPEG2000 is dormant under `auto`: no JPEG 2000 image is decoded on the GPU unless `PDF_RASTER_JPX_THRESHOLD` sets a pixel area. With one set, `auto` decodes a `JPXDecode` image of at least that area on the GPU unless the page draws it at half its size or less on both axes (the CPU then decodes a lower resolution level, which is faster); a rendering thread builds its nvJPEG2000 decoder when it first meets such an image, and never otherwise. `--backend cuda` builds its decoder before the page renders and decodes every `JPXDecode` image of at least 2 097 152 px on the GPU, or of the area `PDF_RASTER_JPX_THRESHOLD` sets. `--backend cuda`, `--backend vulkan` and `--backend d3d12` always initialise their backend. VA-API (`vaapi` builds) is unaffected. A set `PDF_RASTER_JPX_THRESHOLD` that cannot act (a build without `nvjpeg2k`, or `--backend cpu`, `vulkan` or `vaapi`) draws a warning, once.

**`cpu`** — CPU only. All GPU init is skipped entirely. Use this for benchmarking, debugging, or on machines without a GPU.

**`cuda`** — Require CUDA. Exits with an error if the CUDA context cannot be initialised, or if the binary was built with none of the `gpu-icc`, `cache`, `gpu-deskew` and `nvjpeg2k` features (the CUDA paths that need a context); a binary whose only CUDA feature is `cuda` (`cargo build --release -p rasterrocket-cli --features cuda`) runs `--backend cuda` with `--gpu-pages` alone, which renders pages whole on a CUDA device (below). Use this to confirm the GPU path is actually active rather than silently falling back. The error names the cause: the driver library (`libcuda`) missing; no CUDA device visible (`nvidia-smi`; an empty or wrong `CUDA_VISIBLE_DEVICES` hides every device); a kernel module and user-space driver of different versions (reboot or reload the module after a driver update); kernels compiled by a newer CUDA than the driver supports, with both versions named; kernels compiled for a newer architecture than the GPU, with the `CUDA_ARCH` to rebuild with; or a GPU older than every architecture of the CUDA that compiled the kernels (below `sm_75` for CUDA 13), which only the Vulkan backend or the CPU can serve.

**`vulkan`** — Require the Vulkan compute backend.  Exits with an error if Vulkan initialisation fails or the binary was built without `--features vulkan`.  In a build with `cache`, the device-resident image cache keeps its images on the Vulkan device and draws them with the Vulkan blit kernel (a JPEG drawn below its resolution is not cached, under `--backend cuda` too); with `gpu-icc`, ICC CMYK→RGB runs on the Vulkan device.  Cross-vendor (NVIDIA, AMD, Intel, Apple via `MoltenVK`).

**`d3d12`** — Require the Direct3D 12 compute backend (Windows, `cargo build --release -p rasterrocket-cli --features d3d12`).  Exits with an error if the binary is not a Windows build with the `d3d12` feature (off Windows the error says the backend is Windows-only) or if no hardware adapter with shader model 6.0 or later opens (automatic choice never takes WARP; it is chosen only with `warp` or its own index).  With `gpu-icc` the ICC CMYK→RGB conversion and with `cache` the device image cache run on the adapter, byte-identical to the CPU; `--gpu-pages` and `--gpu-devices` render pages whole on it.  `--d3d12-device` picks the adapter (an index, a name substring, or `warp`); without it the discrete hardware adapter is taken first.  `--d3d12-device` is rejected with any other backend, and `--vulkan-device` and `--vaapi-device` with `d3d12`.  Under `--gpu-devices`, `all` is every hardware adapter, never WARP, which only `warp` or its index names.

**`vaapi`** — Require VA-API JPEG decoding (only in a binary built with the `vaapi` feature). Exits with an error if no usable render node is found or the given one cannot be opened. The decoder is opened, but VA-API dispatch shares the nvJPEG size gate (`GPU_JPEG_THRESHOLD_PX`), which is `u32::MAX`, so JPEGs are still decoded on the CPU.

**`--vaapi-device`** defaults to `auto`: rrocket walks `/dev/dri/renderD*` in ascending number and uses the first node whose driver initialises and offers VA-API baseline JPEG decode, so on an iGPU + dGPU host the node numbering does not matter. If none qualifies, `--backend vaapi` fails with a list of every node and why it was rejected, and `--backend auto` decodes JPEG on the CPU after one warning. If a path is given and cannot be used, the error lists the render nodes that exist:

```text
rrocket: backend unavailable: VA-API JPEG decoder unavailable on /dev/dri/renderD129: VA-API error -1: vaInitialize: unknown libva error
render nodes present:
  /dev/dri/renderD128 (pci 0000:72:00.0, amdgpu)
  /dev/dri/renderD129 (pci 0000:01:00.0, nvidia)
```

`RUST_LOG=debug` logs the chosen node once per process, with its PCI address, kernel driver and VA-API vendor string. `--vaapi-device` has no effect with `--backend cpu`, `--backend cuda`, `--backend vulkan` or `--backend d3d12` — rrocket will reject the combination with a clear error rather than silently ignoring it, and those backends never open a render node.

**`--vulkan-device`** picks the Vulkan device on a host with more than one. The value is either an index in Vulkan enumeration order, counted from 0 (the `GPU0`, `GPU1`, … numbering of `vulkaninfo --summary`), or a case-insensitive substring of the device name (`5070`, `radv`, `llvmpipe`). A number that is not a valid index is matched as a name, so a model number works. An exact name match beats substring matches. A value that matches no device, or more than one, is an error that lists every device:

```text
rrocket: invalid raster options: Vulkan device selector "nosuch": no device name contains it
available Vulkan devices:
  0: NVIDIA GeForce RTX 5070 (DISCRETE_GPU, 12227 MiB device-local, pci 0000:01:00.0)
  1: AMD Ryzen 9 9900X3D 12-Core Processor (RADV RAPHAEL_MENDOCINO) (INTEGRATED_GPU, 10498 MiB device-local, pci 0000:72:00.0)
  2: llvmpipe (LLVM 21.1.8, 256 bits) (CPU, 30471 MiB device-local)
```

That error is fatal under `--backend auto` as well, because a selector that matches nothing is a typo, not missing hardware. When `--vulkan-device` is omitted, the `PDF_RASTER_VULKAN_DEVICE` environment variable is read (same syntax). Without either, rrocket prefers a discrete GPU, then integrated, virtual, and CPU devices; a device it passes over (an API version below 1.3, a missing feature or no compute queue) is named in a warning. Among devices of the same type it takes the one with more device-local memory, then the lower PCI address, then the lower device UUID, so the choice does not depend on the order the driver lists devices in. No vendor is preferred: on a host with an NVIDIA and a non-NVIDIA discrete GPU with a Vulkan kernel enabled, pass `--vulkan-device` to choose the device, or `--backend cuda` to run on CUDA. With every GPU kernel dormant, `auto` leaves Vulkan idle and renders on the CPU. `RUST_LOG=debug` logs the chosen device and how it was chosen. `--vulkan-device` is rejected with `--backend cpu`, `cuda`, `vaapi` or `d3d12`.

**`--gpu-pages`** opens a GPU device beside the CPU workers: under `--backend d3d12`, the backend's Direct3D 12 adapter (the one `--d3d12-device` or `PDF_RASTER_D3D12_DEVICE` names, else the discrete hardware adapter first); under `--backend cuda` (a build with the `cuda` feature), the CUDA device `PDF_RASTER_CUDA_DEVICE` names, else device 0, opened at start-up with its page kernels (the same Slang kernels as on Vulkan and Direct3D 12, compiled through CUDA C++ to PTX for `CUDA_ARCH`); otherwise a Vulkan device (the backend's own device under `--backend vulkan`, else the one `--vulkan-device` or `PDF_RASTER_VULKAN_DEVICE` names, else the automatically ranked one). Under `--backend auto` the device opens when the first page that may render on it is reached, so a document with no such page opens none. Every page that may render on the device does: its worker thread waits for the device to open (the session's one wait, `GPU_PAGE_OPEN_WAIT`, 30 seconds counted from the first page that waits, polled every 100 ms so that a cancelled page stops waiting; once it has passed, pages render on the CPU at once while no device is open, with one warning, and a device that opens later is still taken), records the page's paint commands and waits for the device, which renders one page at a time while up to two others stage their inputs or read their pixels back. The workers record pages in parallel, so on cheap pages the device, not the CPU, sets the pace. The device computes exact-area coverage with the CPU's integer arithmetic and renders fills, strokes, text (glyph masks from the glyph cache, cached Type 3 glyphs included), images and inline images (decoded, colour-converted and downsampled on the CPU), form XObjects, transparency-group forms (isolated or not, composited at the constant alpha and under the blend mode in effect, nested up to four deep, the outermost under a soft mask or not; each pixel keeps the colour and alpha of every group open over it and composites them as the CPU composites the groups' bitmaps), the sixteen blend modes (on fills, strokes, text, images and groups; a blend mode inside a group that is not isolated reads the group's backdrop) with the page group a blending page is painted as (one of the four group levels), annotation appearances, path clips (text clip modes 4–7 included) and soft masks (each mask rendered on the CPU), byte-identical to `--backend cpu` at 8 and 16 bits. A page renders on the CPU, with identical output, when it draws a knockout group ("knockout group"), a gray group on an RGB page ("gray transparency group") or a group of another colour space than the page's ("transparency group colour space"), nests groups more than four deep ("transparency group depth"), applies a soft mask to an object or a group inside a group, the page group of a blending page included ("soft mask in transparency group"), is itself a knockout page group or one that blends in gray, strokes a hairline under a blend mode other than Normal ("blended hairline"), is rendered over a transparent background (`--transparent`, "transparent background"), paints with a pattern or shading, shows a Type 3 glyph that runs its CharProc, is one whose overprint `--overprint` simulates (an ink canvas), is composited in the wide working space (`--working-space wide`), or needs more than 128 MiB of device commands ("command list size"). A page larger than one `--band-mib` band (64 MiB by default) is offered to the device whole, which bands it to its own limits as below, and is held whole in host memory when the device renders it; a page the device declines renders in `--band-mib` bands on the CPU and is counted under the device's reason. On the vector and image documents measured, a GPU page usually costs less than a CPU page and a run with few threads is faster (corpus-07, 120 pages at 150 dpi on the RTX 5070: 2.2 s against 3.0 s on one thread, 0.72 s against 0.79 s on four); with many threads the CPU is faster, by 1.1–4× on the fixtures at 24 threads (corpus-05 at 300 dpi: 1.5 s against 0.38 s), most on cheap pages such as plain text, so it is off by default. On Vulkan it is tested on an RTX 5070, an RTX 2080 SUPER, an AMD Raphael iGPU (RADV), an Intel UHD 630 (Windows driver), an A18 Pro (MoltenVK) and llvmpipe; on Direct3D 12 on an RTX 5070, an AMD Radeon iGPU and WARP; on CUDA on an RTX 5070 (`sm_120`) and an RTX 2080 SUPER (`sm_75`), both under Linux. Intel GPUs under Linux (ANV), M-series Macs, CUDA under Windows and datacenter GPUs (A100, H100) are untested. The flag is refused when the arguments are checked, before a password prompt and for comic input as well, with exit status 1: in a build without `vulkan` or `cuda` ("GPU page rendering (`gpu_pages`, --gpu-pages) needs a build with the `vulkan` or `cuda` feature; …"), `--backend d3d12` in a build without the `d3d12` feature or off Windows, `--backend cuda` in a build without the `cuda` feature, `--backend auto` or `vulkan` in a build without `vulkan`, with `--backend cpu` or `vaapi`, or the same value in `PDF_RASTER_BACKEND` ("… runs on Vulkan or Direct3D 12, which backend `cpu` (`policy`, --backend cpu or PDF_RASTER_BACKEND=cpu) does not use; use --backend auto, --backend vulkan or --backend d3d12, or drop --gpu-pages", naming CUDA and `--backend cuda` too in a `cuda` build), and with `--aaVector no` ("… paints antialiased vector paths only, and vector antialiasing is off (`vector_antialias`, --aaVector no); use --aaVector yes or drop --gpu-pages"). A device that does not open is logged at `error` and every page renders on the CPU. A page whose pixels exceed the device's largest buffer binding (Vulkan's `maxStorageBufferRange`, Direct3D 12's 2^27-element view, on CUDA the 4 GiB the kernels' 32-bit indices address) renders on the device in horizontal bands of whole 16-pixel tile rows, one submission each over the same paint commands, byte-identical to the page rendered whole; so does one whose buffers do not fit in the device's memory beside those of the pages it is rendering, once the idle buffer sets are freed and the allocation retried, its band halved down to one tile row. Bands are tested on an RTX 5070 and llvmpipe with the band height forced small; real large-format pages on datacenter GPUs, and bands on Direct3D 12, are untested. A page whose paint commands alone exceed the binding, one of whose tile rows does, or whose buffers do not fit even for one tile row, renders on the CPU with a warning and leaves the device in service (the exit summary counts it as `device limit`); any other device error retires the device for the session with one warning, and that page and every later one render on the CPU (counted as `device failed`, and later pages as `device retired`). `RUST_LOG=rasterrocket=debug` logs each page the device renders, with its command count, and why each page it declines renders on the CPU.

**`--gpu-devices`** spreads the GPU pages over several devices of one API: Vulkan devices under `--backend auto` and `--backend vulkan`, a comma-separated list of selectors in the `--vulkan-device` syntax (`--gpu-devices 0,1`, `--gpu-devices 5070,radv`); Direct3D 12 adapters under `--backend d3d12`, selectors in the `--d3d12-device` syntax, where `warp` or WARP's own index names the WARP adapter; CUDA devices under `--backend cuda`, selectors in the `PDF_RASTER_CUDA_DEVICE` syntax (a CUDA ordinal or a name substring). `all` is every usable GPU of the API (every CUDA device under `--backend cuda`) (discrete, integrated or virtual); it never includes a CPU implementation such as llvmpipe or the WARP adapter, which an entry can still name. Each page that may render on a device takes the open device where it expects the shortest wait (the pages the device holds and itself, times the device's recent mean time per page raster, an exponentially weighted mean of the page rasters that succeeded, the device's first excluded; a device that has rendered none yet counts the fastest known mean), so a faster device takes more pages; every device renders the CPU's bytes. Under `--backend auto` the devices open one after another when the first such page is reached (device creation is serialised in the process), and a page waits for the first to open; under `--backend vulkan`, `--backend d3d12` and `--backend cuda` all open before the first page. The list is resolved against the enumerated devices before any page renders: an entry matching no device or several, two entries naming the same device, `all` beside other entries, or `all` on a host with no usable GPU is an error that lists the devices. It needs `--gpu-pages`; under `--backend auto` it replaces `--vulkan-device` (giving both is an error, and `PDF_RASTER_VULKAN_DEVICE` is not read), while under `--backend vulkan` `--vulkan-device`, under `--backend d3d12` `--d3d12-device`, and under `--backend cuda` `PDF_RASTER_CUDA_DEVICE`, still picks the device of the session's other kernels. The info line at exit names the pages of each device (`RUST_LOG=rasterrocket=info`; on Direct3D 12 by adapter description). Tested on two devices of different vendors on each API (an RTX 5070 and an AMD Raphael iGPU: RADV on Vulkan, the Radeon iGPU on Direct3D 12), and on Vulkan under Windows with an RTX 2080 SUPER and an Intel UHD 630; CUDA on several devices, more devices, and datacenter GPUs such as the A100 and H100 (their Vulkan driver included), are untested.

```bash
# Confirm CUDA is active (fails loudly if no NVIDIA GPU)
rrocket --backend cuda -r 150 document.pdf ./out

# Confirm Vulkan is active (fails loudly if no Vulkan 1.3+ device)
rrocket --backend vulkan -r 150 document.pdf ./out

# Force CPU-only (useful for benchmarking without GPU)
rrocket --backend cpu -r 150 document.pdf ./out

# Run the Vulkan backend on the integrated GPU instead of the discrete one
rrocket --backend vulkan --vulkan-device radv document.pdf ./out

# Render GPU pages on every usable GPU at once
rrocket --gpu-pages --gpu-devices all document.pdf ./out

# Render GPU pages on CUDA (a build with the `cuda` feature)
rrocket --backend cuda --gpu-pages document.pdf ./out

# Use VA-API on a specific render node instead of the probed one
rrocket --backend vaapi --vaapi-device /dev/dri/renderD129 document.pdf ./out
```

---

## Environment variables

Read at run time:

| Variable | Build | Effect |
|---|---|---|
| `PDF_RASTER_BACKEND` | any | The backend when `--backend` is not given: `auto`, `cpu`, `cuda`, `vulkan`, `d3d12`, or `vaapi` in a `vaapi` build. An unrecognised value warns and means `auto`. `d3d12` needs a Windows build with the `d3d12` feature; elsewhere `rrocket` exits with an error saying so (Windows only, or the feature to rebuild with). `vaapi` in a build without the `vaapi` feature is refused at start-up the same way ("PDF_RASTER_BACKEND=vaapi: this rrocket was built without VA-API …"), exit status 1. |
| `PDF_RASTER_D3D12_DEVICE` | `d3d12` | The Direct3D 12 adapter when `--d3d12-device` is not given, in the same syntax; read under `--backend d3d12` only (`PDF_RASTER_VULKAN_DEVICE` is read under `auto` and `vulkan` only). |
| `PDF_RASTER_D3D12_DEBUG` | `d3d12` | `1` enables the Direct3D 12 debug layer once per process, before the first device is created; any other value leaves it off. |
| `PDF_RASTER_VULKAN_DEVICE` | `vulkan` | The Vulkan device when `--vulkan-device` is not given, in the same syntax. |
| `PDF_RASTER_CUDA_DEVICE` | `gpu-icc` or `cache` | The CUDA device of the CUDA context (ICC transforms, the device image cache and its blit kernel) under `--backend cuda` and `vaapi`: a CUDA ordinal (the driver's order, as `nvidia-smi` and `CUDA_VISIBLE_DEVICES` number them) or a case-insensitive name substring; a value matching no device or several is an error listing the devices. Unset: device 0. The nvJPEG and nvJPEG2000 decoders and the NPP deskew stay on device 0. Read under those two backends only. |
| `PDF_RASTER_JPX_THRESHOLD` | `nvjpeg2k` | A pixel area, in decimal: `JPXDecode` images of at least that area decode on nvJPEG2000, under `auto` (otherwise dormant) and under `cuda` (otherwise 2 097 152 px). A value that is not a non-negative integer warns and keeps the default. Set where it cannot act (a build without `nvjpeg2k`, or `--backend cpu`, `vulkan` or `vaapi`), it draws one warning. |
| `PDF_RASTER_ICC_CLUT_THRESHOLD` | `gpu-icc` | The pixel area from which an ICC CMYK image converts on the GPU backend (default 128 000; `0` every image). A value that is not a non-negative integer warns and keeps the default. |
| `PDF_RASTER_CACHE_DIR` | `cache` | Enables the image cache's disk tier, rooted at this directory (created if missing). Unset, the cache keeps its device and host tiers only; set but empty, it warns and does the same. |
| `PDF_RASTER_RGB_CANVAS` | any | Set (to any value), gray output renders every page on an RGB canvas and reduces it to gray at the end, instead of starting a page on a gray canvas; the output is byte-identical either way. |
| `PDF_RASTER_CACHE_BYTES` | `cache` | The disk tier's byte budget, for everything under the cache directory (what earlier runs left counts); unset or `0`, unbounded. Over budget, the least recently written documents are removed first; the document being written is kept, and an entry that would take it past the budget on its own is not kept. A value that is not an integer warns and means unbounded. |
| `ZUNE_JPEG_NO_AVX512` | x86-64 | Any value, read once per process, keeps every JPEG decode on the AVX2 kernels (inverse DCT, up-sampling and colour conversion) on a CPU that also has AVX-512; the output is the same. |
| `RROCKET_FONT_DIR` | any | Extra font directories, searched first, in `PATH` syntax; see [Rendering](#rendering). |
| `RROCKET_DECRYPT_OWNED` | any | `1` authorises decryption as `--decrypt-owned` does; any other value does not. |
| `TMPDIR` | any | The directory of the `--print` spool; unset, `/var/tmp` where it exists, else the system's temporary directory. |
| `RR_PRINT_ROUTE` | Windows | The route of a `--print` job: `auto` (or unset) hands an IPP queue that accepts PDF the document and sends every other job through GDI; `gdi` sends every job through GDI; `pdf` hands over the PDF or exits with an error saying why it cannot. Any other value is an error. See [Printing on Windows](#printing-on-windows). |
| `VULKAN_SDK` | `vulkan`, macOS | An absolute path whose `lib/libvulkan.1.dylib` is tried when the default Vulkan loader is not found; see [macOS](platforms/macos.md#vulkan-through-moltenvk). |
| `XDG_CACHE_HOME`, `HOME` | `vulkan` | The Vulkan pipeline cache is kept at `$XDG_CACHE_HOME/rasterrocket/vulkan_pipeline_cache-<vendor>-<device>-<driver>-<uuid>.bin`, one file per device and driver, else under `$HOME/.cache`; with neither set, no pipeline cache is kept. |
| `RUST_LOG` | any | The log filter (`env_logger` syntax); default `warn`. `RUST_LOG=debug` adds the device choices, `RUST_LOG=rasterrocket=debug` where each `--gpu-pages` page rendered, and for a page rendered on a device the time of each stage in milliseconds: the host's (`prepare`, `write`, `record`, `wait`, `read`, in order) and the device's (`upload`, `raster`, `download`, which lie within the host's `record` and `wait`). A device that measures no stages (a Vulkan compute queue without timestamps) reports none. |

Read when building the `rasterrocket-gpu` crate (the CUDA, Vulkan and D3D12 features):

| Variable | Effect |
|---|---|
| `CUDA_ARCH` | The PTX target architecture, default `sm_75`; see the README's [Picking `CUDA_ARCH`](../README.md#picking-cuda_arch-for-your-gpu). |
| `NVCC` | The `nvcc` to run; default `/usr/local/cuda/bin/nvcc` when it exists, else `nvcc` on `PATH`. |
| `CUDA_PATH` | Windows: the CUDA toolkit root; `bin\nvcc.exe` there is the default `nvcc`. |
| `NVCC_CCBIN` | Windows: the host C++ compiler nvcc runs; set, the MSVC lookup is skipped. |
| `NVJPEG2K_PATH` | Windows: the root of NVIDIA's nvJPEG2000 redistributable archive (`include`, `lib`, `bin`). |
| `NVJPEG2K_INCLUDE_DIR` | The nvJPEG2000 header directory (`nvjpeg2k` builds); default `/usr/include/libnvjpeg2k/13`. |
| `SLANGC` | The Slang compiler that builds the Vulkan shaders (`vulkan` builds) and the HLSL of the DXIL (`d3d12` builds, which require slangc 2026.24.2 exactly); default the Vulkan SDK's (`$VULKAN_SDK/bin/slangc`) when it exists, else `slangc` on `PATH`. |
| `DXC` | The DirectX Shader Compiler that compiles the kernels to DXIL (`d3d12` builds, which require DXC 1.9.2609); default `dxc` on `PATH`. |

---

## Exit codes

| Code | Meaning |
|---|---|
| `0` | All pages rendered. A page with a skipped image, content stream or shading counts as rendered unless `--strict` is set; the warning is on stderr. |
| `1` | One or more pages failed (errors printed to stderr), the document could not be opened (or its decryption was not authorised), or the arguments are invalid. Clap's own argument errors exit `2`. |

Errors go to stderr as `rrocket: <message>` (`rrocket: page N: <message>` for a
page), sorted by page number, each followed by one `  caused by: <cause>` line
per level of its source chain that adds information the message does not
already contain.

---

## Examples

```bash
# Render all pages at 150 DPI (default) to ./out-1.ppm, ./out-2.ppm, …
rrocket document.pdf ./out

# Render pages 3–7 at 300 DPI, grayscale PNG
rrocket -f 3 -l 7 -r 300 --gray --png document.pdf ./out

# Render all pages at 300 DPI, 4 threads, with progress
rrocket -r 300 --threads 4 -P document.pdf ./out

# Render only odd pages
rrocket --odd document.pdf ./out

# Render the first page only, to cover.ppm
rrocket --singlefile document.pdf ./cover

# Render at 150 DPI, zero-pad page numbers to 3 digits: out-001.ppm
rrocket -r 150 --forcenum 3 document.pdf ./out

# Render with underscore separator: out_1.ppm
rrocket --sep _ document.pdf ./out

# Render only the top-left 1000 × 800 pixels of each page at 300 DPI
rrocket -r 300 -x 0 -y 0 -W 1000 -H 800 --png document.pdf ./tile

# Fit each page in a 2000-pixel box
rrocket --scale-to 2000 --png document.pdf ./out

# Encrypted document you own, with its password, no prompt
rrocket --decrypt-owned --password secret document.pdf ./out

# Print rendering: layers in their Print state, print-flagged annotations only
rrocket --purpose print document.pdf ./out

# Print-production file: simulate overprint and spot inks, PNG on disk
rrocket --overprint -r 300 --png document.pdf ./proof

# One PDF of page images at 300 DPI, gray, the outline kept: out.pdf
rrocket --pdf --gray -r 300 document.pdf out

# Compare output against a reference renderer (pixel-diff test)
tests/compare/compare.sh -r 150 -f 1 -l 5 document.pdf
```

---

## Pixel-diff comparison

`tests/compare/compare.sh` compares rrocket output page by page against a reference renderer (pdftoppm, run with `-cropbox`, by default; pdfium through a `pypdfium2` virtualenv with `-R pdfium`). A page fails when its tile delta exceeds `-k`, when its RMSE exceeds `-t` (if `-t` is a number), or when the two renders differ in size by more than 1 px in either dimension; renders within 1 px of each other are cropped to their common size before scoring. A document fails as a whole when rrocket exits non-zero.

The tile delta is the largest difference in the mean of one channel (R, G or B) over 32 × 32 px tiles. Antialiasing and hinting move coverage within a tile and barely change its mean (text pages score 4–8 against pdftoppm at 150 dpi), while content missing from one render changes it wholesale (one dropped word scores about 26), and a change of hue at equal luminance counts in full. RMSE is reported but not judged by default: glyph-edge coverage alone puts a correct text page at RMSE 15–33 against pdftoppm at 150 dpi. Over the 3024 pages of `corpus-01` … `corpus-11` (2026-11-19) the 3000 passing pages score RMSE 0–40 (median 14.8, tile at most 11.98), and the 24 registered divergences RMSE 5.0–21.4 (tile 12.2–28.0): every RMSE limit that passes the correct pages also passes every divergence, so `-t` stays `none`. Renders go to a work directory below `COMPARE_WORK_ROOT` (default `target/compare`), on disk.

**Requirements:** the reference renderer, `rrocket` built in release mode at `target/release/rrocket` (`RROCKET_BIN` names another binary), ImageMagick (`compare`, `identify`, `convert`), `bc`, `python3`. The pdfium virtualenv is `tests/compare/.venv` unless `PDFIUM_VENV` names another; `PDF_OXIDE_BIN` locates the `oxide` reference.

```bash
tests/compare/compare.sh [OPTIONS] <PDF>
tests/compare/compare.sh [OPTIONS] <DIR>   # every *.pdf under DIR, one summary row each

  -r DPI          Render resolution, a positive integer (default: 150)
  -f PAGE         First page (default: 1)
  -l PAGE         Last page (default: all)
  -t THRESHOLD    Max RMSE per page, 0–255 scale, or none (default: none)
  -k TILE_DELTA   Max tile delta per page, 0–255 scale (default: 12)
  -R RENDERER     Reference renderer: pdftoppm (default), pdfium or oxide
  -v              Verbose: print per-page stats even when passing
  -o DIR          Write diff images to DIR
  -n              Dry run: print commands without executing
  -s              Print one tab-separated summary row instead of the report
  -E FILE         Expectations registry (default tests/compare/expectations.json; '' for none)
  -U              Rewrite the registry from this run (--update-expectations)
  -S              Fail on surprise passes too (--strict)
  -h              Print the usage and exit
```

Exit code 0 when no page fails unexpectedly (see below); 1 on unexpected failures or errors. With `-U` and a registry the exit code is 0 unless an error stopped the run; `-U` with `-E ''` records nothing, and a failing run stays fatal. A dry run (`-n`) always exits 0. Before rendering, the registry is loaded once (`python3 -I tests/compare/expectations.py check`); a malformed one stops the run with a single error rather than failing every document.

The `-s` row, and each row of directory mode, holds the tab-separated columns `status pages failed size avg_rmse max_rmse tile stderr pdf`: `status` is the worst verdict (`ERROR` in directory mode when the run stopped before scoring), `failed` counts the pages over the limits, expected or not, and the average RMSE is over the pages scored, size mismatches and missing pages excluded. Directory mode prints a tally of the rows by status on standard error.

```bash
# Example output
── Summary ──────────────────────────────────────────────────────────────
  PDF:        document.pdf
  Reference:  pdftoppm
  DPI:        150
  Pages:      5 total, 5 within the limits, 0 over (0 size mismatches)
  Avg RMSE:   0.8432 / 255
  Max RMSE:   1.2100 / 255  (page-3)
  Max tile:   5.1200 / 255  (page-3)
  Thresholds: tile 12.0 / 255 (RMSE not judged)
  rrocket stderr: 0 lines
  Verdicts:   0 unexpected failures, 0 expected failures, 0 surprise passes
  Registry:   tests/compare/expectations.json
─────────────────────────────────────────────────────────────────────────
PASSED
```

### Expected results

`compare.sh` and `tests/compare/pdfium_corpus.py` (rrocket on a reference renderer's own test corpus, scored against its expected images) share an expectations registry, `tests/compare/expectations.json`, so that known, accepted differences do not hide a new one. The registry holds one list of entries per suite: the harness with the settings that decide what passes (reference renderer, resolution, tile limit and, when judged, RMSE limit; `compare.sh` judges the tile delta alone by default, `pdfium_corpus.py` both, with RMSE at most 2). An entry names a document, or one of its pages, the failure expected (`differs`, `size`, `missing`, `unreadable` for a page; `error`, `strict`, `panic`, … for a document), a mandatory `reason`, and for `differs` optional `rmse` / `tile` limits that replace the suite's for that page; a limit is a finite, non-negative number, and a registry with any other value is malformed:

```json
{"file": "tests/fixtures/corpus-06-modern-layout-dct.pdf", "page": 64,
 "outcome": "differs", "tile": 14.05, "reason": "divergence: image extent; ..."}
```

Each document and page is classified; a document that renders is an observed pass, so a document entry for a failure that no longer occurs is a surprise pass:

| Verdict | Meaning |
|---|---|
| `PASS` | within the limits, not registered |
| `XFAIL` | a registered failure, within the registered limits |
| `FAIL` | unexpected: not registered, a different failure, or worse than registered |
| `XPASS` | surprise pass: registered but now passing; remove the entry |

Both harnesses exit 1 on any `FAIL`; a surprise pass is reported, and is fatal only with `--strict` (`-S`). The summary row of `compare.sh -s` carries the worst verdict in its status column, and `pdfium_corpus.py` adds a `verdict` column to its tables.

`--update-expectations` (`-U`) rewrites the registry from the run instead of failing: each new `FAIL`, or one with an outcome other than the registered one, becomes an entry with the reason `unclassified (seeded YYYY-MM-DD)` and limits 2 % above the observed values over the suite's limits, rounded up to 0.01; a `FAIL` worse than registered, of the registered outcome, gets those limits but keeps its reason, followed by `(worsened YYYY-MM-DD)`; an `XFAIL` `differs` entry's limits are lowered to 2 % above the observed values where that is lower, so an improvement is locked in, and a registered limit at or above the suite's own is dropped once its metric is within the suite's limit; each `XPASS` entry is removed; and entries for documents or pages the run did not cover are kept. Concurrent `-U` runs on one registry are serialised by a lock on `.expectations.json.lock` beside it, so parallel runs over different PDFs lose no entry. Review the diff, and replace each seeded reason with the actual cause: `aa: …` (edge coverage only), `divergence: <cause>; <evidence>` (a reference behaviour not followed, with the arithmetic or a second reference that agrees with this render), or `defect: <cause>` (a rendering bug not yet fixed).

```bash
# Seed or refresh the entries for the corpus fixtures
for f in tests/fixtures/corpus-*.pdf; do tests/compare/compare.sh -s -U "$f"; done

# The same for a reference renderer's own test corpus
python3 -I tests/compare/pdfium_corpus.py --pdfium path/to/checkout --out target/corpus-compare --update-expectations
```

A PDF inside the repository is registered under its repository path, any other under its file name. The classification logic has a unit test, `python3 -I tests/compare/test_expectations.py`, which CI runs.

---

## Build and backend A/B comparison

Two scripts compare one `rrocket` binary against another byte for byte. Use them to check that a change leaves output untouched, or that a GPU backend matches the CPU. Both need bash 4.4 or later; on macOS that means Homebrew's `bash`. Each render runs under `timeout`, or `gtimeout` on macOS, when one is installed.

```bash
# Every output mode (RGB PNG, JPEG, gray PNG, mono PNG, gray PGM), 50 dpi, first 3 pages
tests/compare/ab_render.sh BEFORE AFTER OUTDIR [--] PDF...

# Corpus scan: 50 dpi gray, first 4 pages; LIST holds one PDF path per line
tests/compare/ab_archive.sh BEFORE AFTER OUTPREFIX [LIST]

# A GPU backend against the CPU, with one binary
AFTER_FLAGS="--backend vulkan" tests/compare/ab_render.sh \
  target/release/rrocket target/release/rrocket target/ab -- tests/fixtures/*.pdf
```

`BEFORE_FLAGS` and `AFTER_FLAGS` append arguments to one side only, and `AB_TIMEOUT` sets the per-render limit in seconds. `ab_render.sh` prints a `DIFF` line for each differing file, an `EXIT` line when the two exit statuses differ, a `COUNT` line when the two sides exited alike but wrote different numbers of pages, and a `FAILED` line when both failed alike. It renders into a temporary directory inside `OUTDIR` and removes it on exit, and it fails when no output was compared at all.

Without a `LIST`, `ab_archive.sh` scans the repository fixtures plus a fixed sample of 150 PDFs from the directory `$AB_ARCHIVE` names. The sample is the same on every run, and the archive is skipped when `AB_ARCHIVE` is unset or names no directory. It writes `OUTPREFIX.list`, `OUTPREFIX.diffs` and `OUTPREFIX.errors`. The diffs file has a `PAGE`, `EXIT` or `COUNT` line for each difference: differing pixels on a page both sides wrote, a different exit status, or differing page counts under the same exit status. The errors file keeps the output of every render that exited non-zero. A file both builds fail on alike prints a `FAILED` line with the first line of the error.

Both scripts exit with 0 when nothing differs and something was compared, 1 when something differs or nothing was compared, and 2 on bad usage. The archive sample needs `shuf` (`gshuf` from Homebrew `coreutils` on macOS).

---

## Cross-OS benchmark

`tests/compare/os_bench.sh` is the Linux driver of a benchmark that runs the same rows on Linux and Windows on one machine and separates process start-up, per-page file cost and render time. The rows (in-memory library renders, `rrocket` start-up, whole-process renders to disk or to a RAM file system, the AVX2 tiers against a build without them, and GPU backend start-up) are listed once in `tests/compare/os_bench_rows.tsv`, and the `os_bench` harness of `crates/bench` times them.

```bash
# Build first, then run every group into a new directory
cargo build --release -p rasterrocket-cli
cargo build --release -p bench --bin os_bench
tests/compare/os_bench.sh target/os-bench/linux

# Check the setup: one document per row, one repetition, no machine-state checks;
# ram rows are skipped unless --ram-root names a qualifying mount
tests/compare/os_bench.sh --smoke -g library -g startup target/os-bench/smoke

# Print the commands only
tests/compare/os_bench.sh --dry-run -g disk target/os-bench/dry

# Two result directories (Linux first) as one Markdown table
target/release/os_bench summarize target/os-bench/linux target/os-bench/windows
```

Options: `-g GROUP` (repeatable; `library`, `startup`, `disk`, `ram`, `avx2`, `gpu`; default all), `--only ROW`, `--reps K` (default 3), `--smoke`, `--ram-root DIR` (default `/mnt/rr-bench-ram`), `--gpu-features LIST` (default `nvjpeg,gpu-icc,gpu-deskew,cache,vulkan`) and `--dry-run`. One-thread rows run under `taskset -c 2`, N-thread rows under `taskset -c 0-(N-1)`, with `RAYON_NUM_THREADS` set to match. The start-up rows (`S-version`, `S-page`, `G-cuda-start`, `G-vulkan-start`) are one-thread rows, so a process and every runtime or driver thread it starts share CPU 2; a GPU start-up row less `S-page` is that backend's initialisation on one core. Disk rows write under the output directory with `--no-ram` and a path prefix. RAM rows write to `--ram-path` under the RAM root, which must itself be a tmpfs mountpoint of at most 4 GiB, writable and empty apart from the driver's own `rr-os-bench` directory; on the benchmark machine that takes `sudo mkdir -p /mnt/rr-bench-ram && sudo mount -t tmpfs -o size=4G,mode=1777 tmpfs /mnt/rr-bench-ram`, done only with the owner's go-ahead. `RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS` and `CARGO_BUILD_RUSTFLAGS` must be unset: the driver builds every binary with `RUSTFLAGS="-C target-cpu=native"`, tied to the host's CPU. A full run also requires the `performance` governor on every CPU, transparent huge pages set to `madvise` or `never` (recorded as the env key `thp`), and a working tree equal to `HEAD`; each failed check prints its remedy. `--smoke` skips those three checks, and skips the RAM rows, with a note, when the RAM root does not qualify. A row whose spread (max − min) / median exceeds 5 % is run again with 5 repetitions into `rerun.tsv`, which replaces its samples in the summary.

The output directory must be new or empty. It receives `env.tsv` (machine state from a fixed key list, with no host or user name), `results.tsv`, `pages.tsv` (per-page times of `L1`), `build.log`, `skipped.txt` (rows the host cannot run, with the reason) and, last, `done.flag`. Once the run has started, any error, or an interrupt (`SIGINT`, `SIGTERM`, `SIGHUP`), writes `failed.flag` instead, holding the first failing step and command; a usage error or a non-empty output directory exits with status 2 and writes no flag. `build.log` and `failed.flag` may name the home directory and are not for publication; the TSV files and `skipped.txt` hold no host or user name.

`tests/compare/os_bench.ps1` is the Windows driver, for Windows PowerShell 5.1, with its helpers in `tests/compare/os_bench_lib.ps1`. It reads the same rows file, builds the same three binaries (HEAD, the pre-AVX2 worktree, the GPU-feature build with `CUDA_ARCH=sm_75`) and writes the same files. In `env.tsv`, `os` is `windows`, and the Linux keys give way to the operating system's caption and build number (`os_build`, `kernel`), the active power scheme (`power`), the driver's priority class, which every child inherits (`priority`), hardware-accelerated GPU scheduling (`hags`: `on`, `off` or `default`), Defender real-time protection (`defender_rt`) and whether the run excluded its files from Defender (`defender_excl`). The Linux driver records its niceness as `priority` too. There is no `thp` key: large pages need a privilege an ordinary process does not hold. The files the harness reads, `skipped.txt`, the flags and `launch-params.txt` are ASCII without a byte-order mark; `build.log` and `harness.log` hold the tools' raw bytes. Each harness call runs as `cmd /c "start /b /wait /affinity MASK …"`, with mask `4` (logical CPU 2) for one-thread rows and `FFF` for twelve threads. The harness's standard error goes to `harness.log` after a `== row LABEL` marker, and a failure adds the failing row's lines to `failed.flag`. Messages, `failed.flag` and dry-run output show `X:\Users\NAME` as `~` and the console user and machine name as `<user>`.

```powershell
# On the Windows machine, from the clone; -Group is repeatable or a comma list
powershell -NoProfile -ExecutionPolicy Bypass -File tests\compare\os_bench.ps1 -Out $HOME\rr-bench\win

# Smoke test, or print the commands only
powershell -NoProfile -ExecutionPolicy Bypass -File tests\compare\os_bench.ps1 -Smoke -Group library -Group startup -Out $HOME\rr-bench\smoke
powershell -NoProfile -ExecutionPolicy Bypass -File tests\compare\os_bench.ps1 -DryRun -Group disk -Out $HOME\rr-bench\dry

# Start the run as a scheduled task in the console user's session and return
powershell -NoProfile -ExecutionPolicy Bypass -File tests\compare\os_bench.ps1 -Launch -Out $HOME\rr-bench\win
```

```bash
# On Linux: wait for that -Launch run to end (absolute Windows path)
tests/compare/os_bench_wait.sh HOST 'C:\Users\NAME\rr-bench\win' 14400
```

Options: `-Out DIR` (required), `-Group G` (repeatable, or a comma-separated list), `-Only ROW`, `-Label NAME` (with `-Only`, not for `S-version`: the samples carry `NAME`), `-Reps K`, `-Smoke`, `-RamRoot R:\`, `-DefenderExcluded`, `-GpuFeatures LIST`, `-DryRun` and `-Launch`. A full run requires the Normal priority class, the High performance or Ultimate Performance power scheme and a working tree equal to `HEAD`. `-Smoke` skips those checks, but not the check that `RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS` and `CARGO_BUILD_RUSTFLAGS` are unset. The ram rows run only with `-RamRoot`, which must be the root of a volume that identifies itself as a RAM disk: drive type 6, or a fixed disk labelled `RR-BENCH-RAM` (give that label when formatting the RAM disk). It must also hold at most 4 GiB, must not be the system drive or the drive of the output directory or the repository, and must be empty apart from the driver's `rr-os-bench` directory. Without `-RamRoot` the ram rows are skipped, each with a line in `skipped.txt`. `-DefenderExcluded` takes `-Only ROW` and runs `ROW-excl` when the rows file has that row (so `-Only D12` gives `D12-excl`). It adds Defender exclusions for the output directory and `rrocket.exe` and removes them when the run ends; exclusions that were already present are left in place. It needs an elevated session, which a `-Launch` task has. `-Launch` runs the checks, writes the other arguments to `DIR\launch-params.txt`, and registers and starts the scheduled task `rr-os-bench` (removing a task of that name first, and refusing while one is Running or Queued). The task runs the driver on that file in the session of the user logged in at the console, at normal priority (the scheduler's default is below normal) and with the highest run level, so that `D12` and `D12-excl` run under the same token and the run can remove its own task. The run deletes `launch-params.txt` once it has read it and unregisters the task when it ends. From then on, every failure, usage errors included, writes `failed.flag`. The user name is read at run time and written to no file. Ctrl-C stops the running child process tree and writes `failed.flag`, and so does a cleanup step that fails (removing the RAM directory, a Defender exclusion or the task); either one replaces `done.flag`. A task ended from outside is killed outright and leaves neither flag. `os_bench_wait.sh HOST DIR [TIMEOUT_S]` checks the flags and the task over `ssh` every 60 s. It exits with 0 on `done.flag`; with 2 on `failed.flag`, which it prints; with 3 when `DIR` does not exist; with 4 when neither flag exists and the task is no longer running or registered, after printing the task's state and last result; and with 124 when `TIMEOUT_S` (default 14400) passes. An unreachable host is reported, and polling goes on until the deadline.

