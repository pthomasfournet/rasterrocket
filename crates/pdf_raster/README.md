# rasterrocket

The library entry point of the rasterrocket workspace: PDF pages to 8-bit
grayscale pixel buffers (or gray and alpha, RGB, RGBA and CMYK, at 8 or 16
bits per sample),
in process, ready for Tesseract or any other OCR engine.

```rust
use std::path::Path;
use rasterrocket::{RasterOptions, raster_pdf};

let mut opts = RasterOptions::new(300.0); // every other option at its default
opts.deskew = true;
for (page_num, result) in raster_pdf(Path::new("scan.pdf"), &opts) {
    match result {
        Ok(page) => { /* page.pixels.as_u8(): width × height bytes; page.dpi */ }
        Err(e) => eprintln!("page {page_num}: {e}"),
    }
}
```

- `raster_pdf`, `raster_pdf_from_bytes`, `render_channel`: page iterators
  and a bounded channel, driven by a thread of its own and rendered on a
  private pool, so it can be drained from inside any Rayon pool; the
  channel renders up to `RasterOptions::lookahead` pages ahead and delivers
  them in page order.
- `open_session` + `render_page_rgb_with` / `render_page_gray`: one open
  document, per-page renders from any thread, with `RenderParams` for
  per-axis scale, a `RenderRegion` window and a `CancelToken`.
- `PageBuffer::render_gray_into` / `render_gray16_into` / `render_gray_alpha_into` /
  `render_rgb_into` / `render_rgba_into`: pages written into a buffer the
  caller owns and reuses, at its stride, with the page canvas kept between
  renders, failed ones included; `RasterSession::page_size_px`
  sizes the buffer first.
- `open_session_from_shared` (`Arc<[u8]>`, `&'static [u8]` or any other
  `AsRef<[u8]>` storage, read in place) and `open_session_from_reader`
  (any `Read`, read to its end) beside `open_session` and
  `open_session_from_bytes`; `read_into_memory` makes `open_session` copy
  the file instead of mapping it.
- `page_box` (`PageBox`, default the `CropBox`) and `rotation` (`Rotation`,
  quarter turns added to each page's `/Rotate`) set the page geometry.
- `RasterSession::unsupported_features` and
  `PageDiagnostics::unsupported_features` list the features the renderer
  ignores: JavaScript, XFA, portable collections, 3D and multimedia
  annotations.
- `SessionConfig::gpu_pages` (`vulkan` feature, or `d3d12` on Windows) renders pages whole on a
  Vulkan or Direct3D 12 GPU beside the CPU workers (fills, strokes, text, images, forms,
  path clips and soft masks), with the same bytes at 8 and 16 bits;
  `gpu_devices` spreads them over several devices;
  `PageDiagnostics::device_page` reports where each page rendered and why
  a page stayed on the CPU, and `RasterSession::device_page_counts` totals
  them.
- `transparent_background` (off by default) renders over a transparent
  backdrop: RGBA pages (`PixelFormat::Rgba8`, straight alpha) from the batch
  entry points and `render_page_rgba`, and an RGB bitmap with an alpha plane
  from `render_page_rgb_with` with `RenderParams::with_transparent_background`;
  with `gray_alpha`, gray and alpha pages (`PixelFormat::GrayAlpha8` /
  `GrayAlpha16`, `render_page_gray_alpha`).
- `encode_for_gcv`: a size-fitted grayscale JPEG for Google Cloud Vision.
- `pdf_to_image_pdf` / `pdf_file_to_image_pdf`: a PDF as a PDF of page
  images, one image per page at the source page's size, gray or RGB, Flate
  or JPEG, with the source's outline (`RasterSession::outline`,
  `outline_entries`) and a title and producer of the caller's; nothing else
  of the source is carried over, the output is byte-identical from run to
  run at any thread count, and memory is bounded by a window of pages.
- Encrypted documents are decrypted in process when `decrypt_authorized` is set.
- `overprint` (off by default) simulates overprint and spot inks on pages
  that set it; see the [API reference](../../docs/api-reference.md#sessionconfig).
- `depth` (`SampleDepth::Sixteen`) renders at 16 bits per sample:
  `Pixels::U16` pages from the batch entry points, `FinishedCanvas` bitmaps
  from `render_page_canvas`.
- `color` (`ColorModel::Cmyk`) renders CMYK pages of process inks
  (`PixelFormat::Cmyk8` / `Cmyk16`, `render_page_cmyk`).
- `output_profile` (an `OutputProfile` read from ICC bytes), `intent` and
  `black_point_compensation` convert every page to an RGB, gray or CMYK
  output profile.
- `max_page_bytes` bounds the bitmap of a page (default 1.8 GB), and
  `render_page_bands` renders a larger page as bands of rows, byte-identical
  to a whole-page render.
- `PageDiagnostics::has_omissions()` tells whether a page was drawn with
  something left out (an image, content stream or shading skipped, a form
  too deep, a missing font, an unsupported feature); `strict` fails such
  pages instead.
- `PageDiagnostics::glyphs` counts the glyphs shown by text rendering mode,
  and `has_visible_text()` tells a page of native text from a scan with an
  invisible OCR layer.
- `rgb_to_gray` / `rgb_into_gray` (in place, no second buffer),
  `rgb16_to_gray16` and `gray8_into_rendered_page` for callers that build
  their own gray pages.

Public types are `#[non_exhaustive]`: start from `RasterOptions::new(dpi)`,
`SessionConfig::default()` or `RenderParams::new(scale)` and assign or chain.
The GPU features, and the default `bundled-fonts` feature (Noto fallback
faces for non-CJK scripts, ~0.75 MB; `default-features = false` omits them),
are listed in the [API reference](../../docs/api-reference.md#feature-flags).

Distributed from GitHub only; depend on it with
`rasterrocket = { git = "https://github.com/pthomasfournet/rasterrocket", tag = "v2.5.0" }`
(a minor release may change public API; its release notes list the changes).
The crates.io release (1.0.1) is abandoned and receives no updates. Full
documentation: [Getting Started](../../docs/getting-started.md) and the
[API reference](../../docs/api-reference.md).
