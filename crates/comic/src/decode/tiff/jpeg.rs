//! JPEG-compressed TIFF images (`Compression` 7).
//!
//! Every strip or tile is a JPEG stream of its own.  Its bytes are taken
//! from the file by the chunk's offset and byte count, cut at the end of the
//! file; a `JPEGTables` tag holds the quantisation and Huffman tables the
//! streams share as an abbreviated stream, and a chunk is decoded as those
//! tables without their last two bytes (the EOI marker) followed by the
//! chunk without its first two (the SOI marker).
//!
//! A chunk's samples keep the colour space its stream is coded in, without
//! conversion, except under `PhotometricInterpretation` YCbCr, whose
//! samples are converted to RGB.  A chunk's frame covers at least the part
//! of the image the chunk holds and may be larger (an edge tile is coded at
//! the full tile size); the excess is cropped.  `WhiteIsZero` gray samples
//! are inverted to `BlackIsZero`, extra samples past the colour type's own
//! dropped, and planar images interleaved, so the samples match those the
//! other compressions yield.  A `Predictor` tag does not apply to JPEG data
//! and is ignored.

use std::borrow::Cow;
use std::io::{Read, Seek};

use tiff::ColorType;
use tiff::decoder::{ChunkType, Decoder};
use tiff::tags::Tag;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use super::{PLANAR, codec, interleave_planes};
use crate::decode::{DecodeError, MAX_SAMPLES, Target, guard_dimensions, keep_leading_samples};

/// `Compression` value of a JPEG-compressed image whose chunks are each a
/// complete or abbreviated JPEG stream.
pub(super) const COMPRESSION: u16 = 7;

/// `PhotometricInterpretation` value of gray samples that are zero at white.
const WHITE_IS_ZERO: u16 = 0;

/// The 8-bit samples of the JPEG-compressed image of `dec`, a `w` × `h`
/// image of colour type `color` stored in `file`, in chunky order with as
/// many samples per pixel as the colour type it is returned with: `color`
/// itself, or RGB for a YCbCr image.
///
/// # Errors
///
/// [`DecodeError::TooLarge`] when a chunk's frame exceeds the page limits;
/// [`DecodeError::Codec`] when the directory's chunk layout is
/// inconsistent, a chunk lies outside the file, a chunk does not decode or
/// its frame does not cover the chunk, or the colour type is not one of
/// 8-bit gray, gray with extra samples, RGB, RGBA or YCbCr.
pub(super) fn decode<R: Read + Seek>(
    dec: &mut Decoder<R>,
    file: &[u8],
    (w, h): (u32, u32),
    color: ColorType,
    target: Target,
) -> Result<(ColorType, Vec<u8>), DecodeError> {
    let layout = Layout::of(dec, color)?;
    let Layout {
        samples,
        channels,
        planar,
        to_rgb,
        ..
    } = layout;
    let (planes, chunk_samples) = if planar { (samples, 1) } else { (1, samples) };
    let grid = Grid::of(dec, w, h)?;
    let (offsets, counts) = chunk_locations(dec, grid.per_plane, planes)?;
    let tables = match dec.find_tag(Tag::JPEGTables).map_err(codec)? {
        Some(value) => {
            let tables = value.into_u8_vec().map_err(codec)?;
            if tables.len() < 2 {
                return Err(DecodeError::Codec("tiff: JPEGTables too short".to_owned()));
            }
            Some(tables)
        }
        None => None,
    };

    let plane_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(chunk_samples));
    let total = plane_len.and_then(|n| n.checked_mul(planes));
    let (Some(plane_len), Some(total)) = (plane_len, total.filter(|&n| n <= MAX_SAMPLES)) else {
        return Err(DecodeError::TooLarge {
            width: w,
            height: h,
        });
    };
    let mut out = vec![0u8; total];
    let mut damaged = 0usize;
    for (index, (&offset, &count)) in offsets.iter().zip(&counts).enumerate() {
        let stream = chunk_stream(file, offset, count, tables.as_deref())
            .map_err(|e| DecodeError::Codec(format!("tiff: chunk {index}: {e}")))?;
        let region = grid.region(index % grid.per_plane);
        let frame = decode_chunk(&stream, chunk_samples, to_rgb, target)
            .map_err(|e| chunk_error(index, e))?;
        if frame.width < region.width || frame.height < region.height {
            return Err(DecodeError::Codec(format!(
                "tiff: chunk {index}: {}x{} frame does not cover its {}x{} region",
                frame.width, frame.height, region.width, region.height
            )));
        }
        if frame.intact_rows < region.height {
            damaged += 1;
        }
        let plane = &mut out[index / grid.per_plane * plane_len..][..plane_len];
        place(plane, w as usize, chunk_samples, &frame, region);
    }
    if damaged > 0 {
        log::warn!(
            "tiff: the JPEG data of {damaged} of {} chunks is incomplete or damaged; \
             the image is drawn as far as it decodes",
            offsets.len()
        );
    }

    if planar {
        out = interleave_planes(&out, samples);
    }
    if samples > channels {
        keep_leading_samples(&mut out, samples, channels);
    }
    if layout.white_is_zero {
        for v in &mut out {
            *v = !*v;
        }
    }
    Ok((layout.color, out))
}

/// How the samples of a JPEG-compressed image are stored and returned.
#[derive(Clone, Copy)]
struct Layout {
    /// The colour type of the samples returned.
    color: ColorType,
    /// Samples per pixel returned: the leading ones of the stored samples.
    channels: usize,
    /// Samples per pixel stored.
    samples: usize,
    /// Whether each sample is a plane of its own.
    planar: bool,
    /// Whether the streams' samples are converted to RGB.
    to_rgb: bool,
    /// Whether gray samples are inverted.
    white_is_zero: bool,
}

impl Layout {
    /// The layout of the image of `dec`, of colour type `color`.
    fn of<R: Read + Seek>(dec: &mut Decoder<R>, color: ColorType) -> Result<Self, DecodeError> {
        let unsupported = || {
            DecodeError::Codec(format!(
                "tiff: unsupported color type {color:?} in a JPEG-compressed image"
            ))
        };
        let (out_color, channels, to_rgb) = match color {
            ColorType::Gray(8) => (color, 1, false),
            ColorType::Multiband {
                bit_depth: 8,
                num_samples,
            } => (color, usize::from(num_samples), false),
            ColorType::RGB(8) => (color, 3, false),
            ColorType::RGBA(8) => (color, 4, false),
            ColorType::YCbCr(8) => (ColorType::RGB(8), 3, true),
            _ => return Err(unsupported()),
        };
        let photometric = dec.get_tag_u32(Tag::PhotometricInterpretation).ok();
        let white_is_zero = photometric == Some(u32::from(WHITE_IS_ZERO));
        if white_is_zero && !matches!(color, ColorType::Gray(_)) {
            return Err(unsupported());
        }
        let samples = usize::from(
            dec.find_tag_unsigned::<u16>(Tag::SamplesPerPixel)
                .map_err(codec)?
                .unwrap_or(1),
        );
        if samples < channels {
            return Err(DecodeError::Codec(format!(
                "tiff: {samples} samples per pixel hold no {color:?} pixel"
            )));
        }
        let planar = samples > 1
            && dec
                .find_tag_unsigned::<u32>(Tag::PlanarConfiguration)
                .map_err(codec)?
                == Some(PLANAR);
        if planar && to_rgb {
            // Each plane is a stream of its own, so no stream holds the
            // three components a YCbCr conversion takes.
            return Err(DecodeError::Codec(
                "tiff: planar YCbCr JPEG-compressed image unsupported".to_owned(),
            ));
        }
        Ok(Self {
            color: out_color,
            channels,
            samples,
            planar,
            to_rgb,
            white_is_zero,
        })
    }
}

/// The offsets and byte counts of the chunks of the image of `dec`:
/// `planes` planes of `per_plane` chunks each.
fn chunk_locations<R: Read + Seek>(
    dec: &mut Decoder<R>,
    per_plane: usize,
    planes: usize,
) -> Result<(Vec<u64>, Vec<u64>), DecodeError> {
    let (offsets, counts) = match dec.get_chunk_type() {
        ChunkType::Strip => (Tag::StripOffsets, Tag::StripByteCounts),
        ChunkType::Tile => (Tag::TileOffsets, Tag::TileByteCounts),
    };
    let offsets = dec.get_tag_u64_vec(offsets).map_err(codec)?;
    let counts = dec.get_tag_u64_vec(counts).map_err(codec)?;
    if per_plane.checked_mul(planes) != Some(offsets.len()) || offsets.len() != counts.len() {
        return Err(DecodeError::Codec(format!(
            "tiff: {} chunk offsets and {} byte counts for {planes} planes of {per_plane} chunks",
            offsets.len(),
            counts.len(),
        )));
    }
    Ok((offsets, counts))
}

/// A chunk failure, naming the chunk; a frame past the page limits stays
/// [`DecodeError::TooLarge`].
fn chunk_error(index: usize, e: DecodeError) -> DecodeError {
    match e {
        DecodeError::Codec(m) => DecodeError::Codec(format!("tiff: chunk {index}: {m}")),
        other => other,
    }
}

/// The JPEG stream of the chunk of `count` bytes at `offset` in `file`,
/// cut at the end of the file, with `tables` spliced in front.
fn chunk_stream<'a>(
    file: &'a [u8],
    offset: u64,
    count: u64,
    tables: Option<&[u8]>,
) -> Result<Cow<'a, [u8]>, String> {
    let start = usize::try_from(offset)
        .ok()
        .filter(|&start| start <= file.len())
        .ok_or_else(|| format!("offset {offset} lies past the end of the file"))?;
    let len = usize::try_from(count).unwrap_or(usize::MAX);
    let data = &file[start..start.saturating_add(len).min(file.len())];
    match tables {
        None => Ok(Cow::Borrowed(data)),
        Some(tables) => {
            let (Some(tables), Some(data)) = (tables.get(..tables.len() - 2), data.get(2..)) else {
                return Err(format!("{} bytes hold no JPEG stream", data.len()));
            };
            let mut stream = Vec::with_capacity(tables.len() + data.len());
            stream.extend_from_slice(tables);
            stream.extend_from_slice(data);
            Ok(Cow::Owned(stream))
        }
    }
}

/// The chunks of one plane: a row of strips of the image width, or a grid
/// of tiles.
struct Grid {
    w: u32,
    h: u32,
    /// The nominal width and height of a chunk.
    chunk_w: u32,
    chunk_h: u32,
    /// Chunks per row of the grid.
    across: usize,
    /// Chunks per plane.
    per_plane: usize,
}

impl Grid {
    /// The chunk grid of the `w` × `h` image of `dec`.
    fn of<R: Read + Seek>(dec: &Decoder<R>, w: u32, h: u32) -> Result<Self, DecodeError> {
        let (chunk_w, chunk_h) = dec.chunk_dimensions();
        if chunk_w == 0 || chunk_h == 0 {
            return Err(DecodeError::Codec(format!(
                "tiff: zero chunk dimensions {chunk_w}x{chunk_h}"
            )));
        }
        let across = w.div_ceil(chunk_w) as usize;
        let down = h.div_ceil(chunk_h) as usize;
        let per_plane = across
            .checked_mul(down)
            .ok_or_else(|| DecodeError::Codec("tiff: too many chunks".to_owned()))?;
        Ok(Self {
            w,
            h,
            chunk_w,
            chunk_h,
            across,
            per_plane,
        })
    }

    /// The part of the image chunk `k` of a plane covers.
    fn region(&self, k: usize) -> Region {
        // `k < per_plane`, so both quotients fit `u32` with the image sides.
        let col = u32::try_from(k % self.across).unwrap_or(u32::MAX);
        let row = u32::try_from(k / self.across).unwrap_or(u32::MAX);
        let x = col.saturating_mul(self.chunk_w);
        let y = row.saturating_mul(self.chunk_h);
        Region {
            x,
            y,
            width: self.chunk_w.min(self.w.saturating_sub(x)),
            height: self.chunk_h.min(self.h.saturating_sub(y)),
        }
    }
}

/// A rectangle of the image.
#[derive(Clone, Copy)]
struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// A decoded chunk.
struct Frame {
    width: u32,
    height: u32,
    /// Tight samples, `width · height · components`.
    samples: Vec<u8>,
    /// The leading rows decoded from scan data that was present and well
    /// formed.
    intact_rows: u32,
}

/// Decode a chunk's JPEG `stream` of `components` components: to RGB when
/// `to_rgb`, otherwise in the colour space it is coded in.
fn decode_chunk(
    stream: &[u8],
    components: usize,
    to_rgb: bool,
    target: Target,
) -> Result<Frame, DecodeError> {
    let jpeg = |e: zune_jpeg::errors::DecodeErrors| DecodeError::Codec(format!("jpeg: {e}"));
    let side_cap = pdf_raster::MAX_PX_SIDE as usize;
    // Not strict: the rows a damaged stream still holds are drawn, and the
    // decoder counts them.
    let opts = DecoderOptions::default()
        .set_max_width(side_cap)
        .set_max_height(side_cap)
        .set_strict_mode(false);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(stream), opts);
    dec.decode_headers().map_err(jpeg)?;
    let info = dec
        .info()
        .ok_or_else(|| DecodeError::Codec("jpeg: no image info".to_owned()))?;
    let (width, height) = (u32::from(info.width), u32::from(info.height));
    if width == 0 || height == 0 {
        return Err(DecodeError::Codec(format!(
            "jpeg: zero dimensions {width}x{height}"
        )));
    }
    guard_dimensions(width, height, target)?;
    let input = dec
        .input_colorspace()
        .ok_or_else(|| DecodeError::Codec("jpeg: no colour space".to_owned()))?;
    if input.num_components() != components {
        return Err(DecodeError::Codec(format!(
            "jpeg: {} components where the image has {components} samples per chunk pixel",
            input.num_components()
        )));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(components))
        .filter(|&n| n <= MAX_SAMPLES)
        .ok_or(DecodeError::TooLarge { width, height })?;
    let out = if to_rgb { ColorSpace::RGB } else { input };
    dec.set_options(dec.options().jpeg_set_out_colorspace(out));
    let samples = dec.decode().map_err(jpeg)?;
    if samples.len() != expected {
        return Err(DecodeError::Codec(format!(
            "jpeg: {} samples where a {width}x{height} frame of {components} components has \
             {expected}",
            samples.len()
        )));
    }
    let intact_rows = u32::try_from(dec.intact_rows()).map_or(height, |rows| rows.min(height));
    Ok(Frame {
        width,
        height,
        samples,
        intact_rows,
    })
}

/// Copy the top left `region`-sized part of `frame` into `region` of
/// `plane`, an image `w` pixels wide of `components` samples per pixel.
/// The frame covers the region, and the region lies inside the image.
fn place(plane: &mut [u8], w: usize, components: usize, frame: &Frame, region: Region) {
    let row_len = region.width as usize * components;
    let src_stride = frame.width as usize * components;
    let dst_stride = w * components;
    let dst_start = (region.y as usize * w + region.x as usize) * components;
    let src_rows = frame.samples.chunks_exact(src_stride);
    let dst_rows = plane[dst_start..].chunks_mut(dst_stride);
    for (dst, src) in dst_rows.zip(src_rows).take(region.height as usize) {
        dst[..row_len].copy_from_slice(&src[..row_len]);
    }
}

#[cfg(test)]
mod tests;
