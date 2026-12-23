//! `DCTDecode` (JPEG): the CPU decoder, the GPU decoders behind their
//! features, and the device image cache.

#[cfg(feature = "cache")]
use crate::resources::image::ImageData;
use crate::resources::image::colorspace::{Layout, Samples};
use crate::resources::image::error::{Codec, DecodeError};

#[cfg(test)]
mod color_transform_tests;
#[cfg(test)]
mod draft_tests;
#[cfg(test)]
mod repair_tests;
mod stream;

use stream::jpeg_sof;

#[cfg(feature = "cache")]
use gpu::cache::{
    CachedImage, ContentHash, DocId, ImageCache, ImageLayout as CacheImageLayout, InsertRequest,
    ObjId,
};

// ── DCTDecode (JPEG) ──────────────────────────────────────────────────────────

/// The fraction of its size a `DCTDecode` image of `width × height`
/// samples is decoded at, under a draft, for a draw over `draw_size`
/// device pixels, as its denominator: the largest of 8, 4 and 2 that
/// divides both dimensions and leaves the image no smaller than the draw
/// along either axis, else 1.  A dimension the denominator does not divide
/// would leave a last column or row that averages the frame's padding.
pub(crate) fn dct_scale_denominator(width: u32, height: u32, draw_size: Option<(u32, u32)>) -> u8 {
    let Some((draw_w, draw_h)) = draw_size else {
        return 1;
    };
    [8_u8, 4, 2]
        .into_iter()
        .find(|&d| {
            let d = u32::from(d);
            width.is_multiple_of(d)
                && height.is_multiple_of(d)
                && width / d >= draw_w
                && height / d >= draw_h
        })
        .unwrap_or(1)
}

/// Decode a `DCTDecode` (JPEG) stream.
///
/// `pdf_w` and `pdf_h` from the PDF stream dict are used only for a size sanity
/// check; the actual dimensions come from the JPEG SOF marker and are
/// authoritative.
///
/// A four-component stream yields CMYK samples as the dictionary describes
/// them: an Adobe JPEG that stores inverted ink carries `/Decode [1 0 1 0 1
/// 0 1 0]`, which the colour conversion applies, so no inversion is implied
/// by the JPEG itself.  A YCCK stream is converted to CMYK here.
///
/// `reduce_for`, the device-pixel extent of the draw under a
/// [`JpegDraft`](crate::resources::image::JpegDraft) that allows it, asks,
/// on the CPU, for a decode at a fraction of the frame's size when the
/// frame has the dictionary's dimensions (see [`dct_scale_denominator`]).
/// Such a decode is neither looked up in nor kept by the device image
/// cache.
///
/// `color_transform` is the `/ColorTransform` entry of the filter's
/// parameters ([`color_transform`]).  A stream with an Adobe APP14 segment
/// takes its colour transform from that segment.  Without one, a
/// `/ColorTransform` of 0 makes three components RGB, unconverted, and a
/// non-zero one makes four components YCCK.  Otherwise the decoder decides:
/// three components are YCbCr and four CMYK, the entry's defaults of 1 and
/// 0, except that three components identified `R`, `G`, `B` with no JFIF
/// segment are RGB.
///
/// # Errors
/// [`DecodeError::Codec`] for a stream without a usable frame header, of
/// a component count other than 1, 3 or 4, or that the decoder refuses;
/// [`DecodeError::OverBudget`] for a frame over the decode budget.
#[expect(
    clippy::too_many_lines,
    reason = "GPU dispatch paths (nvjpeg, vaapi) plus the CPU decode path are each short; \
              combining them in one function keeps the fallback logic visible"
)]
#[cfg_attr(
    not(feature = "nvjpeg"),
    expect(
        clippy::needless_pass_by_ref_mut,
        reason = "only the nvjpeg handle is borrowed mutably"
    )
)]
pub(in crate::resources::image) fn decode_dct(
    data: &[u8],
    pdf_w: u32,
    pdf_h: u32,
    #[cfg_attr(
        not(any(feature = "nvjpeg", feature = "vaapi")),
        expect(
            unused_variables,
            reason = "every handle in the context is feature-gated"
        )
    )]
    ctx: &mut crate::resources::image::ImageDecodeCtx<'_>,
    color_transform: Option<bool>,
    reduce_for: Option<(u32, u32)>,
    #[cfg(feature = "cache")] cache_ctx: Option<&DctCacheCtx<'_>>,
) -> Result<Samples, DecodeError> {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace as ZColorSpace;
    use zune_core::options::DecoderOptions;
    use zune_jpeg::JpegDecoder;

    let repaired = stream::repair(data, pdf_w, pdf_h);
    let data: &[u8] = &repaired;

    #[cfg(feature = "nvjpeg")]
    let gpu = ctx.nvjpeg.as_deref_mut();
    #[cfg(feature = "vaapi")]
    let vaapi = ctx.vaapi;

    // A stream whose input colour space `/ColorTransform` may replace is
    // decoded on the CPU alone: the device decoders resolve the colour space
    // from the stream, and the image cache shares samples between streams of
    // equal bytes, whatever their parameters.
    #[cfg(any(feature = "cache", feature = "nvjpeg", feature = "vaapi"))]
    let host_only = color_transform.is_some_and(|transform| {
        jpeg_sof(data).is_some_and(|sof| forced_input(sof.components, transform).is_some())
    });

    // The denominator of the decode's scale: the frame's dimensions must
    // be the dictionary's, which every draw of the image shares.
    let denominator = jpeg_sof(data)
        .filter(|sof| (u32::from(sof.width), u32::from(sof.height)) == (pdf_w, pdf_h))
        .map_or(1, |_| dct_scale_denominator(pdf_w, pdf_h, reduce_for));

    #[cfg(feature = "cache")]
    let cache_ctx =
        cache_ctx.filter(|ctx| !host_only && denominator == 1 && !ctx.draw_reduces(data));

    // Device-image-cache fast path: if a cache is wired in and the encoded
    // bytes are already cached (cross-document content-hash dedup),
    // return the device-resident handle with zero CPU decode work.
    // On miss, retain the precomputed BLAKE3 hash so the post-decode
    // insert at the bottom of this function doesn't re-hash the same
    // bytes — that would double the per-image hashing cost on cold
    // misses (~250 µs per 500 KB JPEG → ~250 ms per 1000-image render).
    #[cfg(feature = "cache")]
    let cache_miss_hash: Option<ContentHash> = match cache_ctx {
        Some(ctx) => match try_decode_dct_cached_lookup(data, pdf_w, pdf_h, ctx) {
            Ok(img) => return Ok(img),
            Err(hash) => Some(hash),
        },
        None => None,
    };

    #[cfg(any(feature = "nvjpeg", feature = "vaapi"))]
    let area = pdf_w.saturating_mul(pdf_h);

    // Peek at the JPEG SOF marker to route to the correct decoder.
    // Prevents sending progressive JPEG to VA-API (baseline-only).
    #[cfg(any(feature = "nvjpeg", feature = "vaapi"))]
    let jpeg_variant = gpu::jpeg_sof_type(data);

    // ── nvJPEG fast path (baseline + progressive) ─────────────────────────────
    // The `>= GPU_JPEG_THRESHOLD_PX` comparison can be `false` for any input
    // when the threshold is `u32::MAX` (current consumer-Blackwell setting —
    // see the constant's docs). The expect is on the per-call site; the
    // threshold itself is not a constant truth.
    #[cfg(feature = "nvjpeg")]
    if let Some(dec) = gpu.filter(|_| !host_only) {
        let is_eligible = matches!(
            jpeg_variant,
            Some(gpu::JpegVariant::Baseline | gpu::JpegVariant::Progressive)
        );
        #[expect(
            clippy::absurd_extreme_comparisons,
            reason = "GPU_JPEG_THRESHOLD_PX is u32::MAX on consumer Blackwell to disable nvJPEG dispatch; tunable per hardware"
        )]
        let area_above_threshold = area >= crate::resources::image::GPU_JPEG_THRESHOLD_PX;
        if is_eligible
            && area_above_threshold
            && let Some(img) = decode_dct_gpu_path(data, pdf_w, pdf_h, dec)
        {
            return Ok(img);
        }
    }

    // ── VA-API fast path (baseline only, via decode queue) ───────────────────
    // Progressive JPEG is skipped — VA-API VAEntrypointVLD supports baseline DCT only.
    // Jobs are routed through a dedicated worker thread (JpegQueueHandle) that owns
    // the VapiJpegDecoder, eliminating Mesa driver contention across Rayon workers.
    #[cfg(feature = "vaapi")]
    if let Some(handle) = vaapi
        && !host_only
        && matches!(jpeg_variant, Some(gpu::JpegVariant::Baseline))
        && {
            #[expect(
                clippy::absurd_extreme_comparisons,
                reason = "see GPU_JPEG_THRESHOLD_PX docs — set to u32::MAX on consumer Blackwell"
            )]
            let above = area >= crate::resources::image::GPU_JPEG_THRESHOLD_PX;
            above
        }
        && let Some(img) = decode_dct_queue_path(data, pdf_w, pdf_h, handle)
    {
        return Ok(img);
    }

    // ── CPU path ──────────────────────────────────────────────────────────────
    let Some(sof) = jpeg_sof(data) else {
        return Err(DecodeError::codec(Codec::Dct, "not a valid JPEG stream"));
    };
    if stream::height_unknown(sof.height) {
        // The repair takes such a frame's height from `/Height` when the
        // widths agree; otherwise the line count, and with it the extent of
        // the image the page maps the samples onto, is unknown.
        return Err(DecodeError::codec(
            Codec::Dct,
            format!(
                "frame height {:#06X} (unknown) and width {} differs from /Width {pdf_w}",
                sof.height, sof.width
            ),
        ));
    }
    let components = match sof.components {
        n @ (1 | 3 | 4) => n,
        n => {
            return Err(DecodeError::codec(
                Codec::Dct,
                format!("unexpected component count {n}"),
            ));
        }
    };
    // The frame header's dimensions, not the dictionary's, size the decode,
    // so the budget is applied to them; the decoder's own per-side cap is
    // lifted to the format's maximum so the budget is the one size policy.
    // The coefficients a decoder holds whole (a progressive frame, a
    // sequential one coded in several scans) get what the samples leave.
    let (sof_w, sof_h) = (u32::from(sof.width), u32::from(sof.height));
    crate::resources::image::decode_budget(sof_w, sof_h, usize::from(components))
        .map_err(|e| DecodeError::OverBudget(format!("DCTDecode: {e}")))?;
    let coefficient_budget = crate::resources::image::MAX_DECODED_BYTES.saturating_sub(
        crate::resources::image::decoded_bytes(sof_w, sof_h, usize::from(components)),
    );

    // Choose the output colorspace to request from the decoder.
    let out_cs = match components {
        1 => ZColorSpace::Luma,
        3 => ZColorSpace::RGB,
        // CMYK — request raw CMYK output (4 bytes/pixel), convert to RGB below.
        _ => ZColorSpace::CMYK,
    };

    // The decode is not strict: scan data that ends short of the frame's
    // rows, or is damaged, is drawn as far as it decodes, and the decoder
    // reports how many rows it decoded from data that was present.
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(out_cs)
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
        .set_strict_mode(false);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.set_max_coefficient_bytes(usize::try_from(coefficient_budget).unwrap_or(usize::MAX));
    decoder.set_scale_denominator(denominator);

    // The decoder resolves the input colour space from the headers; with no
    // Adobe APP14 segment, `/ColorTransform` may replace it.
    if components > 1 {
        decoder
            .decode_headers()
            .map_err(|e| DecodeError::codec(Codec::Dct, format!("header error: {e}")))?;
        if decoder.adobe_transform().is_none()
            && let Some(input) =
                color_transform.and_then(|transform| forced_input(components, transform))
        {
            decoder
                .set_input_colorspace(input)
                .map_err(|e| DecodeError::codec(Codec::Dct, format!("/ColorTransform: {e}")))?;
        }
    }

    // An Adobe APP14 transform other than 0, or a `/ColorTransform` other
    // than 0, marks a four-component stream as YCCK. The decoder has no
    // YCCK → CMYK mapping, so request YCCK unchanged and convert it below.
    let ycck = components == 4 && decoder.input_colorspace() == Some(ZColorSpace::YCCK);
    if ycck {
        decoder.set_options(options.jpeg_set_out_colorspace(ZColorSpace::YCCK));
    }

    let mut pixels = decoder
        .decode()
        .map_err(|e| DecodeError::codec(Codec::Dct, format!("decode error: {e}")))?;
    let intact_rows = decoder.intact_rows();
    let partial = (intact_rows < usize::from(sof.height)).then(|| {
        format!(
            "DCTDecode: the scan data is incomplete or damaged ({intact_rows} of {} rows \
             are whole); the image is drawn as far as it decodes",
            sof.height
        )
    });
    if ycck {
        ycck_to_adobe_cmyk(&mut pixels);
    }

    // The decoded size: the frame's, or a fraction of it.
    let (jw, jh) = decoder
        .scaled_dimensions()
        .and_then(|(w, h)| Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?)))
        .ok_or_else(|| DecodeError::codec(Codec::Dct, "JPEG info unavailable after decode"))?;

    if jw == 0 || jh == 0 {
        return Err(DecodeError::codec(
            Codec::Dct,
            format!("JPEG reported zero dimensions {jw}×{jh}"),
        ));
    }

    // Validate the pixel buffer length against the dimensions used below.
    // A mismatch means the JPEG SOF markers misreported dimensions; trust jw/jh
    // only when the buffer is consistent with them.
    let expected_pixels = (jw as usize)
        .checked_mul(jh as usize)
        .and_then(|n| n.checked_mul(usize::from(components)));
    if expected_pixels.is_none_or(|e| pixels.len() < e) {
        return Err(DecodeError::codec(
            Codec::Dct,
            format!(
                "pixel buffer length {} inconsistent with {jw}×{jh}×{components}",
                pixels.len()
            ),
        ));
    }

    if (u32::from(sof.width), u32::from(sof.height)) != (pdf_w, pdf_h) {
        log::debug!(
            "image: DCTDecode: PDF dict says {pdf_w}×{pdf_h}, JPEG reports {}×{} — using JPEG dims",
            sof.width,
            sof.height
        );
    }

    let mut cpu = Samples::cpu(jw, jh, Layout::Color(components), pixels);
    if partial.is_some() {
        // An incomplete decode is not cached: a later hit would draw it
        // without reporting that the page is incomplete.
        cpu.partial = partial;
        return Ok(cpu);
    }

    // Insert into the cache so the next render of this PDF
    // (or a different PDF with the same image content) hits the
    // device-resident fast path instead of decoding again.  Reuse
    // the hash from the lookup-miss path to skip a second BLAKE3.
    #[cfg(feature = "cache")]
    if let (Some(ctx), Some(hash)) = (cache_ctx, cache_miss_hash) {
        return Ok(try_decode_dct_cached_insert(cpu, hash, ctx));
    }
    Ok(cpu)
}

/// The `/ColorTransform` entry of a `DCTDecode` filter's parameters `parms`
/// (PDF 32000-1 §7.4.8, Table 13): whether the encoder transformed the
/// colour components, `None` when the entry is absent or not a number.
/// The dictionary and the entry may be indirect.
pub(in crate::resources::image) fn color_transform(
    doc: &pdf::Document,
    parms: Option<&pdf::Object>,
) -> Option<bool> {
    let parms = doc.resolve(parms?).ok()?;
    let parms = crate::resources::DictView::new(doc, parms.as_dict()?);
    parms.i64(b"ColorTransform").map(|transform| transform != 0)
}

/// The input colour space a `/ColorTransform` of `transform` gives a
/// stream of `components` without an Adobe APP14 segment, where it differs
/// from the one the decoder resolves: RGB for three untransformed
/// components, YCCK for four transformed ones.
const fn forced_input(
    components: u8,
    transform: bool,
) -> Option<zune_core::colorspace::ColorSpace> {
    use zune_core::colorspace::ColorSpace;
    match (components, transform) {
        (3, false) => Some(ColorSpace::RGB),
        (4, true) => Some(ColorSpace::YCCK),
        _ => None,
    }
}

/// Device-image-cache plumbing for `decode_dct`.  When set, [`decode_dct`]
/// (a) probes the cache by content hash before any decode work and,
/// on a miss, (b) inserts the decoded bytes after the CPU decode
/// completes so the next render hits the cache.
#[cfg(feature = "cache")]
pub(in crate::resources::image) struct DctCacheCtx<'a> {
    /// Device-resident image cache.  Borrowed; the cache outlives the
    /// renderer for the duration of a `raster_pdf` call.
    pub cache: &'a ImageCache,
    /// Stable identifier for the source PDF.
    pub doc_id: DocId,
    /// Per-image PDF object id (the `XObject`'s stream object number).
    pub obj_id: ObjId,
    /// The device-pixel extent of the draw (`image_draw_size`), when known.
    pub draw_size: Option<(u32, u32)>,
}

#[cfg(feature = "cache")]
impl<'a> DctCacheCtx<'a> {
    /// Build the cache context from the renderer's cache reference,
    /// the document id, and the PDF object id of the image stream.
    ///
    /// Returns `None` when either the cache is absent or the `doc_id`
    /// is absent — in that case `decode_dct` skips both the lookup
    /// fast path and the post-decode insert.
    ///
    /// The `(u32, u16)` PDF `ObjectId` is mapped to `u32` by dropping
    /// the generation.  See [`gpu::cache::ObjId`] for the lossy-
    /// mapping rationale.
    pub(in crate::resources::image) fn from_resources(
        cache: Option<&'a ImageCache>,
        doc_id: Option<DocId>,
        stream_id: pdf::ObjectId,
        draw_size: Option<(u32, u32)>,
    ) -> Option<Self> {
        let cache = cache?;
        let doc_id = doc_id?;
        Some(Self {
            cache,
            doc_id,
            obj_id: ObjId(stream_id.0),
            draw_size,
        })
    }

    /// Whether the draw reduces the JPEG `data`, by its frame header's
    /// dimensions (see [`frame_draw_reduces`]).
    fn draw_reduces(&self, data: &[u8]) -> bool {
        frame_draw_reduces(data, self.draw_size)
    }
}

/// Whether the JPEG `data`, at the dimensions of its frame header, reduces
/// when drawn over `draw` device pixels.  Such a draw is resampled on the
/// host from host-resident samples, so the image is neither looked up in
/// the device image cache nor inserted.  A stream without a frame header
/// does not reduce; its decode fails.
#[cfg(feature = "cache")]
fn frame_draw_reduces(data: &[u8], draw: Option<(u32, u32)>) -> bool {
    draw.zip(jpeg_sof(data)).is_some_and(|(draw, sof)| {
        crate::renderer::page::draw_reduces(u32::from(sof.width), u32::from(sof.height), draw)
    })
}

/// Probe the cache.  On a hit returns the device-resident
/// `ImageDescriptor`; on a miss returns `Err(ContentHash)` so the
/// caller can pass the already-computed hash to
/// [`try_decode_dct_cached_insert`] and avoid re-hashing the same
/// bytes after CPU decode.
#[cfg(feature = "cache")]
fn try_decode_dct_cached_lookup(
    data: &[u8],
    pdf_w: u32,
    pdf_h: u32,
    ctx: &DctCacheCtx<'_>,
) -> Result<Samples, ContentHash> {
    // Same-document fast path: alias by (DocId, ObjId) skips BLAKE3 hashing.
    if let Some(cached) = ctx.cache.lookup_by_id(ctx.doc_id, ctx.obj_id) {
        log::debug!(
            "decode_dct: cache hit by alias for ({:?}, {:?})",
            ctx.doc_id,
            ctx.obj_id,
        );
        return Ok(samples_from_cached(cached, pdf_w, pdf_h));
    }
    // Three-tier probe: VRAM → host RAM → disk (when enabled).
    // Re-binds the alias on hit so the same image referenced from a
    // later page goes through the alias fast path.
    let hash = ContentHash::of(data);
    if let Some(cached) = ctx
        .cache
        .lookup_by_hash_for_doc(ctx.doc_id, ctx.obj_id, &hash)
    {
        log::debug!("decode_dct: cache hit by content hash; alias rebound");
        return Ok(samples_from_cached(cached, pdf_w, pdf_h));
    }
    Err(hash)
}

/// Wrap a freshly-decoded JPEG into the cache, returning
/// device-resident samples.  Skipped (returns the caller's CPU
/// samples) on insert error so the renderer still gets pixels —
/// typically a budget violation; not fatal.
///
/// `hash` should be the value returned from
/// [`try_decode_dct_cached_lookup`]'s `Err` arm; reusing it avoids
/// hashing the same bytes a second time.
#[cfg(feature = "cache")]
fn try_decode_dct_cached_insert(cpu: Samples, hash: ContentHash, ctx: &DctCacheCtx<'_>) -> Samples {
    // Only cache RGB / Gray samples (the layouts the blit kernel can
    // sample); CMYK samples await conversion and stay on the CPU.
    let layout = match cpu.layout {
        Layout::Color(3) => CacheImageLayout::Rgb,
        Layout::Color(1) => CacheImageLayout::Gray,
        _ => return cpu,
    };
    let Some(pixels) = cpu.data.as_cpu() else {
        return cpu;
    };
    let req = InsertRequest {
        doc: ctx.doc_id,
        obj: ctx.obj_id,
        hash,
        width: cpu.width,
        height: cpu.height,
        layout,
        pixels,
    };
    match ctx.cache.insert(req) {
        Ok(cached) => samples_from_cached(cached, cpu.width, cpu.height),
        Err(e) => {
            log::warn!(
                "decode_dct: cache insert failed ({e}); returning CPU samples — image will use CPU blit path"
            );
            cpu
        }
    }
}

#[cfg(feature = "cache")]
fn samples_from_cached(cached: CachedImage, pdf_w: u32, pdf_h: u32) -> Samples {
    let layout = match cached.layout() {
        CacheImageLayout::Rgb => Layout::Color(3),
        CacheImageLayout::Gray => Layout::Color(1),
        CacheImageLayout::Mask => Layout::Mask,
    };
    // Prefer the cached entry's actual dimensions over the PDF
    // dict's claim — the dict can lie; the decoded image can't.
    let width = cached.width();
    let height = cached.height();
    if (width, height) != (pdf_w, pdf_h) {
        log::debug!(
            "decode_dct: cache hit dimensions {width}×{height} differ from PDF dict {pdf_w}×{pdf_h}; using cache",
        );
    }
    Samples {
        width,
        height,
        layout,
        data: ImageData::Gpu(cached),
        smask: None,
        embedded_profile: None,
        partial: None,
        key_source: None,
    }
}

/// Attempt JPEG decode via any [`gpu::GpuJpegDecoder`] implementation.
///
/// Returns `None` if the decoder rejects the image (unsupported encoding,
/// component count, or any transient decode error). The caller must then
/// fall through to the CPU path.
#[cfg(feature = "nvjpeg")]
fn decode_dct_gpu_path<D: gpu::GpuJpegDecoder>(
    data: &[u8],
    pdf_w: u32,
    pdf_h: u32,
    dec: &mut D,
) -> Option<Samples> {
    use gpu::DecodedImage;

    let decoded: DecodedImage = dec
        .decode_jpeg(data, pdf_w, pdf_h)
        .map_err(|e| log::warn!("image: DCTDecode: GPU path failed: {e}"))
        .ok()?;
    device_samples(decoded, "GPU decoder")
}

/// The samples of a device decoder's output, when it holds one or three
/// components; `what` names the decoder in the log otherwise.
#[cfg(any(feature = "nvjpeg", feature = "vaapi"))]
fn device_samples(decoded: gpu::DecodedImage, what: &str) -> Option<Samples> {
    let layout = match decoded.components {
        n @ (1 | 3) => Layout::Color(n),
        n => {
            log::warn!(
                "image: DCTDecode: {what} returned unexpected component count {n}; falling back to CPU"
            );
            return None;
        }
    };
    Some(Samples::cpu(
        decoded.width,
        decoded.height,
        layout,
        decoded.data,
    ))
}

/// Attempt JPEG decode via a [`gpu::JpegQueueHandle`] (VA-API worker thread).
///
/// Mirrors [`decode_dct_gpu_path`] but routes through the dedicated OS worker
/// thread rather than calling the decoder directly on the Rayon thread.  Returns
/// `None` if the worker is unavailable or the decoder rejects the image; the
/// caller must then fall through to the CPU path.
#[cfg(feature = "vaapi")]
fn decode_dct_queue_path(
    data: &[u8],
    pdf_w: u32,
    pdf_h: u32,
    handle: &gpu::JpegQueueHandle,
) -> Option<Samples> {
    use gpu::DecodedImage;

    // Arc<[u8]> is required to send the JPEG bytes to the worker thread without
    // unsafe lifetime extension.  One memcpy of the JPEG payload; negligible vs
    // VCN hardware decode time (1–5 ms/frame for ≥512×512 images).
    let arc_data: std::sync::Arc<[u8]> = std::sync::Arc::from(data);
    let decoded: DecodedImage = handle.decode(arc_data, pdf_w, pdf_h)?;
    device_samples(decoded, "VA-API queue")
}

/// Rewrite decoded YCCK samples, in place, as the CMYK samples the stream
/// encodes: `(Y, Cb, Cr, K)` → `(255 − R, 255 − G, 255 − B, K)`, where RGB is
/// the full-range Y′CbCr conversion of the first three channels.  The result
/// is in the same convention as a JPEG stored as CMYK and takes the same
/// path.  A trailing partial pixel is left unchanged.
fn ycck_to_adobe_cmyk(pixels: &mut [u8]) {
    for px in pixels.as_chunks_mut::<4>().0 {
        let (r, g, b) = color::convert::ycbcr_to_rgb(px[0], px[1], px[2]);
        px[0] = 255 - r;
        px[1] = 255 - g;
        px[2] = 255 - b;
    }
}

#[cfg(all(test, feature = "cache"))]
mod cache_tests {
    use super::frame_draw_reduces;

    /// SOI and a baseline frame header of 64 × 48 samples.
    const FRAME: &[u8] = &[
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x30, 0x00, 0x40, 0x01, 0x01, 0x11, 0x00,
    ];

    #[test]
    fn the_cache_bypass_follows_the_frame_header() {
        assert!(frame_draw_reduces(FRAME, Some((32, 48))));
        assert!(frame_draw_reduces(FRAME, Some((64, 24))));
        assert!(!frame_draw_reduces(FRAME, Some((64, 48))));
        assert!(!frame_draw_reduces(FRAME, Some((640, 480))));
        assert!(!frame_draw_reduces(FRAME, None));
        assert!(!frame_draw_reduces(b"not a jpeg", Some((1, 1))));
    }
}

#[cfg(all(test, any(feature = "nvjpeg", feature = "vaapi")))]
mod tests {
    #[cfg(feature = "nvjpeg")]
    use super::*;

    fn minimal_baseline_jpeg() -> Vec<u8> {
        vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xC0, // SOF0
            0x00, 0x05, // length = 5
            0x08, // precision
            0x00, 0x01, // height = 1
            0xFF, 0xD9, // EOI
        ]
    }

    fn minimal_progressive_jpeg() -> Vec<u8> {
        vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xC2, // SOF2
            0x00, 0x05, // length = 5
            0x08, // precision
            0x00, 0x01, // height = 1
            0xFF, 0xD9, // EOI
        ]
    }

    #[test]
    fn jpeg_variant_baseline_detected() {
        let data = minimal_baseline_jpeg();
        assert_eq!(gpu::jpeg_sof_type(&data), Some(gpu::JpegVariant::Baseline));
    }

    #[test]
    fn jpeg_variant_progressive_detected() {
        let data = minimal_progressive_jpeg();
        assert_eq!(
            gpu::jpeg_sof_type(&data),
            Some(gpu::JpegVariant::Progressive)
        );
    }

    // ── decode_dct_gpu_path ───────────────────────────────────────────────────

    #[cfg(feature = "nvjpeg")]
    mod gpu_path_tests {
        use super::*;

        struct AlwaysGray;

        impl gpu::GpuJpegDecoder for AlwaysGray {
            fn decode_jpeg(
                &mut self,
                _data: &[u8],
                _width: u32,
                _height: u32,
            ) -> Result<gpu::DecodedImage, gpu::GpuDecodeError> {
                Ok(gpu::DecodedImage {
                    data: vec![128u8; 4],
                    width: 2,
                    height: 2,
                    components: 1,
                })
            }
        }

        struct AlwaysFail;

        impl gpu::GpuJpegDecoder for AlwaysFail {
            fn decode_jpeg(
                &mut self,
                _data: &[u8],
                _width: u32,
                _height: u32,
            ) -> Result<gpu::DecodedImage, gpu::GpuDecodeError> {
                Err(gpu::GpuDecodeError::new(std::io::Error::other(
                    "simulated failure",
                )))
            }
        }

        struct AlwaysRgb;

        impl gpu::GpuJpegDecoder for AlwaysRgb {
            fn decode_jpeg(
                &mut self,
                _data: &[u8],
                _width: u32,
                _height: u32,
            ) -> Result<gpu::DecodedImage, gpu::GpuDecodeError> {
                Ok(gpu::DecodedImage {
                    data: vec![255u8; 12],
                    width: 2,
                    height: 2,
                    components: 3,
                })
            }
        }

        struct AlwaysCmyk;

        impl gpu::GpuJpegDecoder for AlwaysCmyk {
            fn decode_jpeg(
                &mut self,
                _data: &[u8],
                _width: u32,
                _height: u32,
            ) -> Result<gpu::DecodedImage, gpu::GpuDecodeError> {
                Ok(gpu::DecodedImage {
                    data: vec![0u8; 16],
                    width: 2,
                    height: 2,
                    components: 4,
                })
            }
        }

        #[test]
        fn generic_gpu_path_gray() {
            let mut dec = AlwaysGray;
            let result = decode_dct_gpu_path(&[], 2, 2, &mut dec);
            let img = result.expect("should succeed");
            assert_eq!(img.layout, Layout::Color(1));
            assert_eq!(img.width, 2);
            assert_eq!(img.height, 2);
            assert_eq!(img.data.as_cpu().unwrap(), &vec![128u8; 4]);
        }

        #[test]
        fn generic_gpu_path_failure_returns_none() {
            let mut dec = AlwaysFail;
            let result = decode_dct_gpu_path(&[], 2, 2, &mut dec);
            assert!(result.is_none());
        }

        #[test]
        fn generic_gpu_path_rgb() {
            let mut dec = AlwaysRgb;
            let result = decode_dct_gpu_path(&[], 2, 2, &mut dec);
            let img = result.expect("should succeed");
            assert_eq!(img.layout, Layout::Color(3));
            assert_eq!(img.data.heap_bytes(), 12);
        }

        #[test]
        fn generic_gpu_path_rejects_cmyk() {
            let mut dec = AlwaysCmyk;
            let result = decode_dct_gpu_path(&[], 2, 2, &mut dec);
            assert!(result.is_none());
        }
    }
}
