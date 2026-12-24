# Getting Started

rasterrocket renders PDF pages and comic archives to pixel buffers in process, ready for OCR, and to image files, a printer or a fax through the `rrocket` command.

## What it does

Given a PDF file, rasterrocket renders each page to an 8-bit grayscale buffer in memory. The primary use case is feeding pages directly into Tesseract OCR without writing any intermediate files. The same pages can also be rendered as RGB, RGBA or gray and alpha over a transparent backdrop, or CMYK, at 8 or 16 bits per sample, and converted to an output ICC profile; see [Colour, depth and CMYK](#colour-depth-and-cmyk).

## Hardware requirements

### CPU

**Supported:** x86-64 (AMD and Intel) and `aarch64` (ARM / Apple Silicon). The hardware each claim was tested on is listed in the README's [Tested hardware](../README.md#tested-hardware); anything else is untested.

**x86-64:**
- AVX2 SIMD paths are runtime-detected with a scalar fallback. The image resampler, the separable image sampler and the 8-bit ICC matrix conversion also run compiled for x86-64-v3 (AVX2, FMA) on a CPU that has it, with identical output.
- AVX-512 (`avx512f/bw/vl/dq/vnni/vpopcntdq` and extensions) paths are runtime-detected too: a default build uses them on a CPU that has them. Developed and benchmarked on an AMD Ryzen 9900X3D.
- The default build targets the x86-64 baseline and runs on any x86-64 CPU. `RUSTFLAGS="-C target-cpu=native"` is the opt-in for a binary tied to the build host's CPU, which lets the compiler vectorise the remaining code at the host's vector width; it may not start on another CPU.
- All Intel consumer CPUs (Alder/Raptor/Arrow Lake) have AVX2; AVX-512 is disabled on them — Xeon only. Of Intel CPUs only an i7-8700K (Coffee Lake, AVX2) is tested.

**aarch64:**
- NEON is used unconditionally (mandatory on all ARMv8-A).
- Tested by hand on an Apple A18 Pro (macOS). CI runs clippy and the NEON tests on GitHub's arm64 Linux runner, and clippy with the renderer, interpreter, library and font suites and the memory probe on its Apple-silicon macOS runner (a virtual machine, CPU only). No M-series Mac and no aarch64 Linux machine beyond that runner has been tested; no Apple Metal GPU backend.

### GPU (optional)

GPU backends: CUDA, Vulkan and VA-API on Linux; CUDA, Vulkan and Direct3D 12 on Windows; Vulkan through MoltenVK on macOS.

**NVIDIA (CUDA 13.x):** tested on an RTX 5070 (`sm_120`), and on an RTX 2080 SUPER (`sm_75`) from an nvcc 12.4 build under Linux and a CUDA 13.5 build under Windows (see the README's [Tested hardware](../README.md#tested-hardware)); other NVIDIA GPUs are untested.

| Feature | Minimum GPU | Library required |
|---|---|---|
| `nvjpeg` | Any CUDA-capable NVIDIA GPU | `libnvjpeg.so` (ships with the CUDA 13 toolkit) |
| `nvjpeg2k` | Any CUDA-capable NVIDIA GPU | `libnvjpeg2k.so` (separate download; the build looks under `/usr/lib/x86_64-linux-gnu/libnvjpeg2k/13`, headers under `/usr/include/libnvjpeg2k/13` unless `NVJPEG2K_INCLUDE_DIR` names another directory) |
| `gpu-icc` | Any CUDA-capable NVIDIA GPU | CUDA runtime |
| `gpu-deskew` | Any CUDA-capable NVIDIA GPU | CUDA NPP (`libnppig.so`, `libnppc.so`) |
| `cache` | Any CUDA-capable NVIDIA GPU, or a Vulkan 1.3+ device with `vulkan` | CUDA runtime or Vulkan ICD; opt-in disk-tier persistence via `PDF_RASTER_CACHE_DIR` |

`cudarc` is pinned to the `cuda-13030` driver-API binding, so a CUDA 13.x driver is required.

**Vulkan compute (cross-vendor — NVIDIA, AMD, Intel (tested on a UHD 630 under Windows only), Apple via `MoltenVK`):**

| Feature | Supported hardware | Libraries required |
|---|---|---|
| `vulkan` | Any Vulkan 1.3+ device | Vulkan ICD (e.g. `mesa-vulkan-drivers`, `nvidia-driver`); `slangc` from the LunarG Vulkan SDK at *build* time |

With `cache`, the device image cache runs on the Vulkan device under `--backend vulkan`, and with `gpu-icc` the ICC CMYK lookup table does (after a one-time exactness probe of the device, byte-identical to the CPU evaluator); there is no `nvjpeg` support.  `--gpu-pages` (`SessionConfig::gpu_pages`) renders pages whole on the Vulkan device, beside the CPU workers and with the same bytes at 8 and 16 bits: fills, strokes, text, images, forms, transparency-group forms (isolated or not, at any constant alpha, nested up to four deep, under a page-level soft mask), the sixteen blend modes and the page group of a page that blends, annotation appearances, path clips and soft masks; knockout groups, gray groups and groups of another colour space than the page's, groups nested more than four deep (three on a page that blends), soft masks inside a group or on a page that blends, hairlines under a blend mode, transparent backgrounds, patterns and shadings, Type 3 glyphs that run their CharProc, overprint simulation, the wide working space of an output profile and pages past 128 MiB of device commands stay on the CPU; a page larger than one `--band-mib` band is offered to the device whole and rendered in CPU bands only when the device declines it. It is off by default: it beats the CPU with few threads on most vector and image documents measured, but every page that may render on the device waits for it, so with many threads the CPU is faster.  `--gpu-devices LIST|all` (`SessionConfig::gpu_devices`) spreads them over several devices.  GPU pages are tested on the RTX 5070, an RTX 2080 SUPER, AMD RADV (a Raphael iGPU), an Intel UHD 630 (under Windows), an A18 Pro's GPU through MoltenVK (see [macOS](platforms/macos.md#vulkan-through-moltenvk)) and llvmpipe.  Intel GPUs under Linux (ANV), M-series Macs and datacenter GPUs are untested.

**Direct3D 12 compute (Windows):**

| Feature | Supported hardware | Libraries required |
|---|---|---|
| `d3d12` | A Direct3D 12 adapter with shader model 6.0 or later (tested: RTX 5070, AMD Radeon iGPU), or WARP | the in-box Direct3D 12 runtime; slangc 2026.24.2 and DXC 1.9.2609 at *build* time |

`BackendPolicy::ForceD3d12` (`PDF_RASTER_BACKEND=d3d12`) opens the adapter `SessionConfig::d3d12_device` (`PDF_RASTER_D3D12_DEVICE`: an index, a name substring or `warp`) names, and with `gpu-icc` runs the ICC CMYK lookup table on it after the same exactness probe as Vulkan, byte-identical to the CPU, and with `cache` keeps the device image cache on it and draws cached images with its blit kernel, byte-identical to the CPU.  With `SessionConfig::gpu_pages` it renders qualifying pages whole on the adapter, or on the adapters `SessionConfig::gpu_devices` lists (`all` takes every hardware adapter, never WARP), byte-identical to the CPU.  `rrocket --backend d3d12` (built with `--features d3d12`) selects it, with `--d3d12-device` for the adapter.

**CUDA page device:**

| Feature | Supported hardware | Libraries required |
|---|---|---|
| `cuda` | An NVIDIA GPU of `sm_75` or later (tested: RTX 5070, RTX 2080 SUPER, under Linux) | the NVIDIA driver; CUDA 13 (nvcc) and slangc 2026.24.2 at *build* time |

`BackendPolicy::ForceCuda` with `SessionConfig::gpu_pages` (`--backend cuda --gpu-pages`) renders pages whole on the CUDA device `SessionConfig::cuda_device` (`PDF_RASTER_CUDA_DEVICE`) names, or on the devices of `gpu_devices`, from the Slang page kernels compiled through CUDA C++ to PTX, byte-identical to the CPU at 8 and 16 bits. CUDA under Windows and datacenter GPUs (A100, H100) are untested.

**VA-API (Linux iGPU/dGPU — AMD VCN; Intel Quick Sync and Intel Arc untested):**

| Feature | Supported hardware | Libraries required |
|---|---|---|
| `vaapi` | AMD VCN (tested on Raphael, VCN 4.0); Intel UHD 630+ and Intel Arc (untested) | `libva.so.2`, `libva-drm.so.2` |

VA-API provides hardware JPEG baseline decode; CMYK and progressive JPEGs fall through to the CPU. It shares the nvJPEG size gate (`GPU_JPEG_THRESHOLD_PX`), which is `u32::MAX`, so in a default build JPEGs are decoded on the CPU even with `vaapi` enabled.

All GPU features fall back to CPU automatically if initialisation fails — a message is logged but no error is returned.  Use `--backend cuda` / `--backend vulkan` / `--backend d3d12` / `--backend vaapi` to convert silent fallbacks into hard errors.

## Platform support

| Operating system | CPU | GPU | Status | Guide |
|---|---|---|---|---|
| Linux x86-64 | AVX-512 / AVX2 | CUDA, Vulkan, VA-API | **Supported**; tested on an i7-8700K with an RTX 2080 SUPER, and (until 2026-11) on a Ryzen 9 9900X3D with an RTX 5070 and its AMD iGPU; CI runs the test suite | [Linux](platforms/linux.md) |
| Linux aarch64 | NEON | Vulkan (untested) | **Supported**; CI runs clippy and the NEON tests on GitHub's arm64 runner; no other hardware tested | [Linux](platforms/linux.md) |
| macOS on Apple silicon | NEON | Vulkan through MoltenVK (slower than the CPU; tested on the A18 Pro only); no Metal backend | **Supported**; tested on an A18 Pro; CI runs clippy and the renderer, interpreter, library and font suites and the memory probe; untested on M-series hardware | [macOS](platforms/macos.md) |
| macOS on Intel | AVX2 | none | Expected to work, untested | [macOS](platforms/macos.md) |
| FreeBSD, OpenBSD, NetBSD | as the CPU | untested | Untested | [BSD and Windows](platforms/other.md) |
| Windows x86-64 | AVX-512 / AVX2 | CUDA 13.4+, Vulkan, Direct3D 12 (`d3d12`) | **Supported**; tested on an RTX 2080 SUPER (CUDA, Vulkan) and a UHD 630 (Vulkan), and on an RTX 5070, a Radeon iGPU and WARP (Direct3D 12); CI runs clippy and the CPU suites on GitHub's Windows runner, and the Direct3D 12 tests on pinned WARP | [BSD and Windows](platforms/other.md) |

AMD ROCm and a native Apple Metal backend are not implemented; Vulkan covers
Radeon GPUs.

## Installation

Add `rasterrocket` to your `Cargo.toml` as a git dependency on a release tag:

```toml
[dependencies]
rasterrocket = { git = "https://github.com/pthomasfournet/rasterrocket", tag = "v2.6.0" }
```

A minor release may change public API (there is no written stability promise
yet); the release notes in [ROADMAP.md](../ROADMAP.md#release-history) list
every change. Move the tag deliberately, after reading them; a dependency
without a tag follows `master`.

> **Not distributed via crates.io.** `rasterrocket` and `rasterrocket-cli` were
> published there once at 1.0.1 and then abandoned; those versions are frozen,
> unmaintained, and missing everything added since. Use the git dependency
> above, not a crates.io version.

For GPU acceleration — NVIDIA (CUDA 13) + Vulkan (cross-vendor) + VA-API (Linux iGPU/dGPU):

```toml
[dependencies]
# CUDA GPU features (NVIDIA only; full feature set including the image cache):
rasterrocket = { git = "https://github.com/pthomasfournet/rasterrocket", tag = "v2.6.0", features = ["nvjpeg", "nvjpeg2k", "gpu-icc", "gpu-deskew", "cache"] }

# Vulkan compute (cross-vendor — NVIDIA, AMD, Intel (untested), Apple via MoltenVK):
rasterrocket = { git = "https://github.com/pthomasfournet/rasterrocket", tag = "v2.6.0", features = ["vulkan"] }

# VA-API (AMD iGPU on Linux, Intel untested — libva required):
rasterrocket = { git = "https://github.com/pthomasfournet/rasterrocket", tag = "v2.6.0", features = ["vaapi"] }
```

A commit (`rev = "..."`) pins as firmly as a tag. Do not use `cargo add rasterrocket` without `--git`: it would resolve to the abandoned crates.io release.

## Quickstart

`RasterOptions` and the other option types are `#[non_exhaustive]`: start from
`RasterOptions::new(dpi)` or `RasterOptions::default()` and assign the fields
you change.

```rust
use std::path::Path;
use rasterrocket::{RasterOptions, raster_pdf};

let opts = RasterOptions::new(300.0);

for (page_num, result) in raster_pdf(Path::new("document.pdf"), &opts) {
    match result {
        Ok(page) => {
            // page.pixels: Pixels::U8 under these options, 8-bit grayscale;
            // page.pixels.as_u8() is the &[u8], of length page.width * page.height
            // layout: top-to-bottom, left-to-right, no padding (stride == width)
            println!("page {page_num}: {}×{} px", page.width, page.height);
        }
        Err(e) => eprintln!("page {page_num}: {e}"),
    }
}
```

## Tesseract integration

The buffer maps directly onto Tesseract's raw-image input. With the
[`leptess`](https://crates.io/crates/leptess) crate (see the wiki's OCR
Integration page for the full pattern, including reusing one engine per thread):

```rust
use std::path::Path;
use rasterrocket::{RasterOptions, raster_pdf};

let mut opts = RasterOptions::new(300.0);
opts.deskew = true;

for (page_num, result) in raster_pdf(Path::new("scan.pdf"), &opts) {
    let page = match result {
        Ok(p) => p,
        Err(e) => { eprintln!("page {page_num}: {e}"); continue; }
    };
    // Hand Tesseract:
    //   data            = page.pixels.as_u8().expect("8-bit page")
    //   width, height   = page.width, page.height
    //   bytes per pixel = 1 (8-bit grayscale)
    //   bytes per line  = page.width (stride == width, no padding)
    //   resolution      = page.dpi
    //
    // page.dpi is pixels per physical inch (the page's UserUnit included);
    // a wrong resolution degrades recognition.
}
```

**Do not binarise the pixels before passing to Tesseract.** The LSTM engine reads grayscale values directly for feature extraction; binarising discards information it would have used. For uneven scan backgrounds, configure Tesseract's Sauvola thresholding instead:

```rust
// has_images && !has_vector_text is a reliable heuristic for scanned pages
if page.diagnostics.has_images && !page.diagnostics.has_vector_text {
    // Sauvola handles uneven backgrounds better than Otsu
    tesseract_handle.set_variable("thresholding_method", "2");
}
```

## DPI guidelines

| Document type | Recommended DPI | Notes |
|---|---|---|
| Scanned documents | 300 | Standard for OCR |
| High-quality scans | 400–600 | When source scan is high-res |
| Native/vector PDFs | 150–200 | Text is resolution-independent |
| Thumbnails / preview | 72–96 | Not for OCR |

Use `page.diagnostics.suggested_dpi(min, max)` to re-render at the document's native image resolution:

```rust
// `page` is a RenderedPage rendered with `opts`.
if let Some(native_dpi) = page.diagnostics.suggested_dpi(150.0, 600.0) {
    if (native_dpi - opts.dpi).abs() > 10.0 {
        // Re-render at native resolution to avoid up/downsampling artefacts
    }
}
```

## Concurrent rendering

For multi-document pipelines, use `render_channel` to render pages in the background while OCR processes the previous one. It renders several pages ahead at once on its own thread pool and delivers them in page order; `opts.lookahead` bounds how many (default: two per pool thread), and a channel holds up to `capacity + lookahead` rendered pages:

```rust
use std::path::Path;
use rasterrocket::{RasterOptions, render_channel};

let mut opts = RasterOptions::new(300.0);
opts.last_page = 100;
opts.deskew = true;

// capacity=4: up to 4 rendered pages buffered before the producer blocks;
// opts.lookahead = std::num::NonZeroUsize::new(8) would cap the pages
// rendered ahead (and so the memory held) at 8.
let rx = render_channel(Path::new("scan.pdf"), &opts, 4);

for (page_num, result) in rx {
    match result {
        Ok(page) => { /* OCR page.pixels.as_u8() */ }
        Err(e)   => eprintln!("page {page_num}: {e}"),
    }
}
```

## Error handling

Per-page errors do not abort the remaining pages. Handle them per-iteration:

```rust
use std::path::Path;
use rasterrocket::{RasterError, RasterOptions, RenderedPage, raster_pdf};

fn render_all(path: &Path, opts: &RasterOptions, mut process: impl FnMut(RenderedPage)) -> Result<(), RasterError> {
    for (page_num, result) in raster_pdf(path, opts) {
        match result {
            Ok(page) => process(page),
            Err(RasterError::PageTooLarge { width, height, .. }) => {
                eprintln!("page {page_num}: {width}×{height} exceeds limit — skipping");
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
```

`RasterError` is `#[non_exhaustive]`, so a `match` on it always needs a catch-all arm.

Document-open errors (bad path, corrupt PDF, an encrypted document without authorisation) are yielded as `(1, Err(...))` and the iterator ends immediately after.

A page's bitmap holds at most `RasterOptions::max_page_bytes` (default 1.8 GB,
a 600 MP RGB page) and at most `MAX_PX_SIDE` pixels on a side; a larger one is
`PageTooLarge` or `PageExceedsCeiling`, and can be rendered in tiles or bands
through the session API below.
A page within those limits whose bitmap cannot be allocated is
`PageAllocationFailed`.
Images have their own decode budget. See
[Size limits](cli-reference.md#size-limits).

An image that cannot be decoded or drawn does not fail its page. The image is
skipped, the rest of the page renders, a warning names the page and image, and
the failure is listed in `page.diagnostics.image_failures` (image name and
codec error). Check that list to flag a page for review or re-OCR:

```rust
if !page.diagnostics.image_failures.is_empty() {
    eprintln!("page {}: {} image(s) missing", page.page_num, page.diagnostics.image_failures.len());
}
```

A `/Contents` stream that cannot be decoded is treated the same way: the page
is drawn from its other content streams and the skipped one is listed in
`page.diagnostics.content_failures`. A stream or image whose data ends early
(a truncated download, a corrupt filter) is drawn from what decoded and listed
with `partial: true`. A shading whose function yields no colour is left out
and listed in `page.diagnostics.shading_failures`.
`page.diagnostics.has_omissions()` is `true` when any of these lists, or the
missing fonts, forms past the depth limit or unsupported features, is not
empty.

Set `RasterOptions::strict` to make such a page an `Err` instead
(`RasterError::ImageDecodeFailed`, `RasterError::ContentDecodeFailed` or
`RasterError::ShadingFailed`).

## Page geometry, regions, non-square pixels and cancellation

The session API opens a document once and renders pages on demand, from any
number of threads. `render_page_rgb` and `render_page_rgb_with` return RGB
bitmaps (`rgb_to_gray` converts them, `rgb_into_gray` in the RGB buffer
itself); `render_page_gray` returns the
grayscale `RenderedPage` that `raster_pdf` yields for the page.

```rust
use std::path::Path;
use rasterrocket::{
    CancelToken, RasterError, RenderParams, RenderRegion, SessionConfig, open_session,
    render_page_rgb_with,
};

fn top_left_tile(path: &Path) -> Result<(), RasterError> {
    let session = open_session(path, &SessionConfig::default())?;
    let geometry = session.page_geometry(1)?; // size, rotation, UserUnit, boxes; no content parsed
    let (sx, sy) = (600.0 / 72.0, 300.0 / 72.0); // 600 × 300 dpi: non-square pixels
    let (width, height) = geometry.size_px(sx, sy);

    let cancel = CancelToken::new(); // clone it to another thread and call cancel() there
    let params = RenderParams::new_xy(sx, sy)
        .with_region(RenderRegion::new(0, 0, width.min(4096), height.min(4096)))
        .with_cancel(cancel.clone());
    let tile = render_page_rgb_with(&session, 1, &params)?;
    println!("{}×{} tile of a {width}×{height} page", tile.width, tile.height);
    Ok(())
}
```

A region holds exactly the pixels the whole-page render puts there, so tiles
stitch into the whole page. A cancelled render returns `RasterError::Cancelled`
before its next content-stream operator.

## Colour, depth and CMYK

`raster_pdf` and `render_channel` yield `PixelFormat::Gray8` pages by
default. `RasterOptions` selects the others:

- `transparent_background`: `Rgba8`, straight alpha over a transparent
  backdrop; with `gray_alpha` also set, `GrayAlpha8` (`[Y, A]`), the gray of
  the opaque gray page wherever the alpha is full.
- `depth = SampleDepth::Sixteen`: `Gray16` (or `Rgba16`) pages whose samples
  are `Pixels::U16` (`page.pixels.as_u16()`); shadings, soft masks, colour
  conversions and images of more than 8 bits keep their levels.
- `color = ColorModel::Cmyk`: `Cmyk8` (or `Cmyk16`) pages of process inks,
  `[C, M, Y, K]`, 0 no ink.
- `output_profile`, with `intent` and `black_point_compensation`: every page
  is converted to an ICC output profile (RGB, gray or CMYK).

The session API returns the same pages as bitmaps through
`render_page_canvas` (`FinishedCanvas`) and, a band of rows at a time for a
page larger than memory, `render_page_bands`. Each canvas pixel counts
against `max_page_bytes`: 3 bytes for 8-bit RGB, 4 with alpha, 8 on the ink
canvas of a CMYK or overprint page, twice as many at 16 bits. See the
[API reference](api-reference.md#session-api) for the details and the
[CLI reference](cli-reference.md#cmyk-output) for `--depth`, `--cmyk`,
`--output-profile` and `--band-mib`.

## Annotations, form fields and layers

Annotations are drawn after the page content, in `/Annots` order, from their normal appearance stream (`/AP /N`). Set `RasterOptions::annotations = false` (CLI: `--hide-annotations`) to render the page content alone. The annotation flags apply for the render purpose (`RasterOptions::purpose`, `--purpose`). Hidden annotations are never drawn. NoView annotations are omitted when viewing. When printing, only annotations flagged Print are drawn. An annotation, an XObject or a marked-content sequence whose optional content group (layer) is off in the document's default configuration is not drawn.

An annotation without a normal appearance is drawn from its dictionary. Square, Circle, Line, PolyLine, Polygon, Ink, Highlight, Underline, StrikeOut, Squiggly and Text (note icon) annotations use their geometry and colours; Line and PolyLine carry their `/LE` line endings. FreeText annotations show `/Contents` (else the plain text of the rich text `/RC`) in their `/DA` font, size and colour, wrapped in their box, with any `/CL` callout line. Form field widgets of text, choice, check/radio and push-button fields show the field value or caption, styled by `/DA`, `/MK` (including its `/R` rotation) and the form's `/DR`; a rich text field shows the plain text of its `/RV`. When the form sets `/NeedAppearances`, text and choice fields are always redrawn this way, because their stored appearance may not show the value. A filled form whose values live only in `/V` therefore renders with its values, which OCR then reads. Text is encoded for the `/DA` font, a composite (CJK) `/DR` font included; characters that font cannot encode are drawn from a fallback font: a CJK one for Chinese, Japanese and Korean, which needs an installed CJK font (none is built in, so without one these characters leave gaps), else one per Unicode block. Each line is put in visual order by the Unicode bidirectional algorithm, so Arabic and Hebrew read right to left, and words in scripts that need shaping are shaped like any non-embedded text (below). A pop-up is drawn only when its `/Open` flag is set; without an appearance stream it shows its parent annotation's `/T` and `/Contents` in a yellow window.

## Security

rasterrocket is a rasterizer with no JavaScript engine: it never parses, decodes, or executes `/JS`. JavaScript-bearing PDFs (common in Acrobat/InDesign interactive exports and gov/tax/bank forms) still open and render — refusing them would be a false-negative total loss on valid documents. When a JavaScript entry point is detected, a loud `WARN` is emitted on stderr (by default, no `RUST_LOG` opt-in needed) naming each location, so the operator knows the script was ignored. Detection is purely structural (dict-key presence and `/S` subtype names); no JavaScript string is ever read.

Flagged only when genuinely JavaScript (never on bare key presence — that would cry wolf):

- `/Catalog/OpenAction` whose action has `/S /JavaScript`
- `/Catalog/AA` with a `/S /JavaScript` sub-action (a transition/GoTo `/AA` is not flagged)
- `/Catalog/Names/JavaScript` (the JS-specific name subtree)
- `/Catalog/AcroForm/AA` with a `/S /JavaScript` sub-action (a `/S /SubmitForm` AcroForm is not flagged)
- page-level `/AA` and per-annotation/widget `/A`/`/AA` with a `/S /JavaScript` action (the calculate/format/validate JS of a fillable form lives here — the most common real-world placement)
- the `/AA` of a form field higher in the hierarchy: each field in the `/Catalog/AcroForm/Fields` tree (walked through `/Kids`), and, per page, the fields on a widget's `/Parent` chain (a non-terminal field's keystroke/format scripts apply to all its widgets); the hierarchy is followed at most 64 levels and each object once, so a cyclic `/Parent` or `/Kids` link ends the walk

The catalog locations (including the field tree) are checked when the document opens, with one warning per location. Opening reads no page objects, so page and annotation actions are checked as each page is rendered: the first rendered page that carries JavaScript produces one warning for the document, naming that page. A page that is never rendered is never inspected, and at most 8192 annotations are inspected per page.

### XFA forms

XFA is not processed either. A dynamic XFA form (`/AcroForm /XFA` with catalog `/NeedsRendering true`) renders the placeholder page stored in the file, usually a notice asking for an XFA-capable viewer. Opening one logs a `WARN`, and `PageDiagnostics::form_type` (and `RasterSession::form_type()`) report `FormType::XfaFull`, so OCR pipelines can tell that page from real content. Static XFA forms (`FormType::XfaForeground`) carry ordinary pages and render normally.

### Encrypted PDFs

A PDF encrypted with the Standard security handler — RC4 (40 to 128 bits),
AES-128 or AES-256, revisions 2 to 6 — is decrypted in process, behind an
opt-in gate. The library refuses by default: an encrypted document makes
`open_session` (and `open_session_from_bytes`) return a `RasterError::Pdf`
that says so. Set `SessionConfig::decrypt_authorized` (or
`RasterOptions::decrypt_authorized`) to allow it. The CLI asks for a
private-copy / liability confirmation, or takes `--decrypt-owned` (or
`RROCKET_DECRYPT_OWNED=1`) for unattended runs. Use it only for documents you
own or are entitled to access.

A document whose user password is empty (permissions-only protection) opens
with no password. One that needs a password takes it from
`SessionConfig::password` / `RasterOptions::password` (CLI: `--password`,
alias `--upw` / `--opw`); it is tried as the user password and then as the
owner password, and a wrong one is an error naming the problem. A password
is an input to decryption, not an authorisation: without the gate it does
nothing. Public-key encryption (`/Adobe.PubSec`) is not supported. Nothing
is written to disk and no subprocess runs, for encrypted or unencrypted
input.

## Building the CLI

```bash
# CPU-only (no CUDA dependency); runs on any CPU of the architecture
cargo build --release -p rasterrocket-cli

# Tied to the build host's CPU (may not start on another CPU)
RUSTFLAGS="-C target-cpu=native" cargo build --release -p rasterrocket-cli

# With all GPU features
# Default CUDA_ARCH is sm_75 (Turing): it runs on every GPU CUDA 13 supports.
CUDA_ARCH=sm_120 cargo build --release -p rasterrocket-cli \
  --features "nvjpeg,nvjpeg2k,gpu-icc,gpu-deskew,cache"

# Vulkan backend (needs slangc from the LunarG SDK at build time)
cargo build --release -p rasterrocket-cli --features vulkan
```

The CLI crate forwards each of these feature names to the library.

`CUDA_ARCH` must match your GPU's Compute Capability (e.g. `sm_75` for RTX 20-series, `sm_86` for RTX 30-series, `sm_89` for RTX 40-series, `sm_120` for RTX 50-series; `sm_120` and `sm_75` are tested, the latter from an nvcc 12.4 build under Linux and a CUDA 13.5 build under Windows). Look yours up at [developer.nvidia.com/cuda-gpus](https://developer.nvidia.com/cuda-gpus). See the [README's GPU matrix](../README.md#picking-cuda_arch-for-your-gpu) for the common-case table and the [feature-flag list](../README.md#feature-flags).

### Dependencies

**To build:** a Rust toolchain (1.100 or newer, edition 2024), the platform's C linker
(`build-essential` on Debian/Ubuntu, the Xcode Command Line Tools on macOS).
`--features av1-asm` adds the AV1 decoder's assembly kernels for AVIF comic pages (about six
times faster; a damaged picture can decode differently per CPU), which on x86 need the `nasm`
assembler (`nasm` on Debian/Ubuntu and in Homebrew); arm64 builds assemble them with the C
compiler. The CPU build
needs nothing else; the GPU features add the CUDA 13 toolkit or the Vulkan SDK (`slangc`),
and the GPU crate's `d3d12` feature slangc 2026.24.2 and DXC 1.9.2609 (install commands in the
[README](../README.md#build)).
Build the CLI with `-p rasterrocket-cli`.  `cargo build --workspace` also builds the
`pdf_bridge` reference crate, which needs a poppler source tree (`POPPLER_SRC`).

**To run:** nothing. Fonts that a document does not embed are drawn from `RROCKET_FONT_DIR`
and the installed system fonts, and from the faces built into the binary for characters no
installed face covers. Text in those fonts in scripts that need shaping (Arabic, Hebrew,
the Indic scripts, Thai and others) is shaped with the drawing face's OpenType tables, so
Arabic letters join and Indic vowel signs and conjuncts take their places. No CJK faces are
built in, so CJK text in non-embedded fonts needs an installed CJK font. Encrypted documents are decrypted in
process (`--decrypt-owned`), with no external tool.

**To compare and benchmark** (`tests/compare/`, `crates/bench`):

| Tool | Used by | Debian/Ubuntu | macOS (Homebrew) |
|---|---|---|---|
| `pdftoppm`, `pdfinfo` | reference renders, page counts | `poppler-utils` | `poppler` |
| `compare`, `identify` | pixel scoring (`score_pair.sh`) | `imagemagick` | `imagemagick` |
| `bc` | score arithmetic | `bc` | built in |
| bash ≥ 4.4 | the `.sh` harnesses | built in | `bash` (the system bash is 3.2) |
| `pypdfium2`, `pillow` | the pdfium reference | in a venv: `uv venv tests/compare/.venv` then `uv pip install --python tests/compare/.venv/bin/python pypdfium2 pillow` | same |
| `qpdf` | the `contest_v11` bench's archive builder | `qpdf` | `qpdf` |
| `taskset`, `findmnt`, `cpupower` | the cross-OS benchmark driver (`os_bench.sh`, Linux only) | `util-linux`; `cpupower` in `linux-tools-$(uname -r)` on Ubuntu, `linux-cpupower` on Debian | — |
| `ssh`, Windows PowerShell 5.1, `nasm` | the cross-OS benchmark's Windows side (`os_bench.ps1` on the Windows machine, which needs NASM for the build; `os_bench_wait.sh` on Linux, which needs `ssh` to it) | `openssh-client` | `openssh` (built in) |

The release binary lands at `target/release/rrocket`. There is no `cargo install`
path — the crates.io packages are abandoned at 1.0.1.

### A note on output destination

The CLI defaults to writing rendered pages into a fresh `/dev/shm/rrocket-<pid>-<nanos>/` tmpfs directory whenever `OUTPUT_PREFIX` looks like a bare stem (e.g. `out`, `p`), and **removes that directory when it exits or is interrupted** (Ctrl-C, `SIGTERM`, `SIGHUP`); the directory is printed on stdout so a consumer running alongside can read the pages. To keep the pages, give a path-like prefix (anything containing `/` or starting with `.`, e.g. `./out`), which writes where you asked, or pass `--no-ram`. `--ram-path <DIR>` overrides the tmpfs location. A built-in spill policy falls through to disk when available memory drops below 1 GiB or the RAM file system's free space below one page per render thread plus 64 MiB. On systems without `/dev/shm` (macOS, the BSDs, Windows) there is no default redirect and a bare stem writes to the working directory; see the [macOS guide](platforms/macos.md#writing-output-to-ram) for RAM disks there.

`--pdf` writes one file instead of a file per page, a PDF holding each page as an image and the document's outline, always where it is named:

```bash
rrocket --pdf --gray -r 300 in.pdf out
```

See [cli-reference.md](cli-reference.md) for CLI usage.
