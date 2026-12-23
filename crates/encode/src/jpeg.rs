//! Baseline and progressive JPEG encoding of 8-bit gray, RGB and CMYK
//! bitmaps.
//!
//! A CMYK image is written as the Adobe `APP14` marker describes it, with
//! colour transform 2 (YCCK) and its samples in the inverted sense that
//! marker implies, so a reader of Adobe CMYK JPEGs recovers the ink
//! amounts: C, M and Y are coded as the R, G and B of a YCbCr image and K
//! as `255 − k`.

use std::io::Write;

use color::{Pixel, PixelMode};
use raster::Bitmap;

use crate::EncodeError;
use crate::icc::{self, IccProfile};
use crate::rows::{RowImage, RowLayout};

use jpeg_encoder::{
    ColorType, Encoder, ImageBuffer, JpegColorType, PixelDensity, PixelDensityUnit, rgb_to_ycbcr,
};

/// How [`write_jpeg`] encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JpegOptions {
    /// Quality, `1..=100`; values outside are clamped.
    pub quality: u8,
    /// Write a progressive JPEG instead of a baseline one.
    pub progressive: bool,
    /// Compute Huffman tables optimal for the image instead of the
    /// standard tables.
    pub optimize: bool,
}

impl Default for JpegOptions {
    /// Quality 75, baseline, the standard Huffman tables of ITU-T T.81
    /// Annex K.
    fn default() -> Self {
        Self {
            quality: 75,
            progressive: false,
            optimize: false,
        }
    }
}

/// Encode a gray (`Gray8`/`Mono8`), `Rgb8`, `Bgr8` or `Cmyk8` bitmap as
/// JPEG into `out`, at `dpi` and tagged with `icc` when given.
///
/// The resolution `dpi` (horizontal, vertical) is the JFIF density, rounded
/// to whole dots per inch; without one the density is the pixel aspect
/// ratio 1:1.  The profile `icc` is written as `APP2` `ICC_PROFILE`
/// segments.  A CMYK image is coded as YCCK (see the module documentation).
///
/// Stride padding is excluded: only the live `width` pixels of each row
/// are encoded.
///
/// # Errors
///
/// - [`EncodeError::UnsupportedMode`] for other pixel modes.
/// - [`EncodeError::InvalidInput`] for a zero-width or zero-height bitmap
///   (JPEG has no empty-image encoding), or when a dimension exceeds
///   `u16::MAX` (the JPEG format ceiling, 65535 px/side), for a profile
///   of another colour space than the image's, or for a resolution that
///   does not round to 1 to 65535 dots per inch.
/// - [`EncodeError::Io`] when writing or flushing `out` fails.
/// - [`EncodeError::Jpeg`] on another encoder failure, a profile too large
///   for the 255 segments it can span among them.
pub fn write_jpeg<P: Pixel<Sample = u8>, W: Write>(
    bitmap: &Bitmap<P>,
    options: JpegOptions,
    dpi: Option<(f64, f64)>,
    mut out: W,
    icc: Option<&IccProfile>,
) -> Result<(), EncodeError> {
    let (color, layout) = match P::MODE {
        PixelMode::Mono8 => (ColorType::Luma, RowLayout::Gray),
        PixelMode::Rgb8 => (ColorType::Rgb, RowLayout::Rgb),
        PixelMode::Bgr8 => (ColorType::Bgr, RowLayout::Rgb),
        PixelMode::Cmyk8 => (ColorType::CmykAsYcck, RowLayout::Cmyk),
        PixelMode::Mono1
        | PixelMode::Xbgr8
        | PixelMode::DeviceN8
        | PixelMode::DeviceN16
        | PixelMode::Cmyk16
        | PixelMode::Mono16
        | PixelMode::Rgb16 => {
            return Err(EncodeError::UnsupportedMode(
                "JPEG accepts Gray8, Rgb8, Bgr8 and Cmyk8: convert other modes to Rgb8 first",
            ));
        }
    };
    if bitmap.width == 0 || bitmap.height == 0 {
        return Err(EncodeError::InvalidInput(
            "zero-width or zero-height bitmap: JPEG cannot encode an empty image",
        ));
    }
    let width = u16::try_from(bitmap.width)
        .map_err(|_| EncodeError::InvalidInput("width exceeds the JPEG limit of 65535 px"))?;
    let height = u16::try_from(bitmap.height)
        .map_err(|_| EncodeError::InvalidInput("height exceeds the JPEG limit of 65535 px"))?;

    icc::check(icc, layout)?;
    let density = dpi.map(jfif_density).transpose()?;
    let encoder = encoder(&mut out, options, density, icc)?;
    if color == ColorType::Luma {
        encoder.encode_image(BitmapRows {
            bitmap,
            width,
            height,
        })?;
    } else {
        encoder.encode(&crate::live_bytes(bitmap), width, height, color)?;
    }
    out.flush()?;
    Ok(())
}

/// A JPEG encoder writing to `out`: every JPEG of this crate is made by
/// one.
///
/// The JFIF header holds `density` when given and otherwise the pixel
/// aspect ratio 1:1 without a unit; `icc` is written as `APP2` segments.
/// The quality is clamped to `1..=100`.  The chroma of a YCbCr or YCCK
/// image is halved in both directions below quality 90 and kept whole
/// from 90.
fn encoder<W: Write>(
    out: W,
    options: JpegOptions,
    density: Option<PixelDensity>,
    icc: Option<&IccProfile>,
) -> Result<Encoder<W>, EncodeError> {
    let mut encoder = Encoder::new(out, options.quality.clamp(1, 100));
    if let Some(density) = density {
        encoder.set_density(density);
    }
    if let Some(icc) = icc {
        encoder.add_icc_profile(icc.bytes())?;
    }
    encoder.set_progressive(options.progressive);
    encoder.set_optimized_huffman_tables(options.optimize);
    Ok(encoder)
}

/// Encode `samples`, the unpadded rows of a `width × height` image of
/// `color`, as a JPEG of `options` into `out`, its header and chroma
/// those of [`encoder`], without a density or a profile.
///
/// # Errors
///
/// [`EncodeError::Io`] on a write failure; [`EncodeError::Jpeg`] on
/// another encoder failure.
pub(crate) fn encode_samples<W: Write>(
    samples: &[u8],
    (width, height): (u16, u16),
    color: ColorType,
    options: JpegOptions,
    out: W,
) -> Result<(), EncodeError> {
    encoder(out, options, None, None)?.encode(samples, width, height, color)?;
    Ok(())
}

/// Encode `image`, a whole 8-bit RGB or gray image of `width × height`
/// pixels, as [`encode_samples`] encodes its unpadded rows, byte for byte,
/// its rows read from the bitmap itself.
///
/// # Errors
///
/// As [`encode_samples`]; [`EncodeError::InvalidInput`] for an image of
/// another kind.
pub(crate) fn encode_rows<W: Write>(
    image: RowImage<'_>,
    (width, height): (u16, u16),
    options: JpegOptions,
    out: W,
) -> Result<(), EncodeError> {
    let encoder = encoder(out, options, None, None)?;
    match image {
        RowImage::Rgb(bitmap) => encoder.encode_image(BitmapRows {
            bitmap,
            width,
            height,
        })?,
        RowImage::Gray(bitmap) | RowImage::Bilevel(bitmap) => encoder.encode_image(BitmapRows {
            bitmap,
            width,
            height,
        })?,
        RowImage::Rgb16(_) | RowImage::Gray16(_) | RowImage::Cmyk(_) | RowImage::Cmyk16(_) => {
            return Err(EncodeError::InvalidInput(
                "a JPEG coded from an image's rows is 8-bit RGB or gray",
            ));
        }
    }
    Ok(())
}

/// The rows of an RGB (`Rgb8`) or gray bitmap, handed to the encoder a row
/// at a time from the bitmap itself: the live `width` pixels of each row,
/// an RGB row converted to YCbCr as the encoder converts RGB samples.
struct BitmapRows<'a, P: Pixel<Sample = u8>> {
    bitmap: &'a Bitmap<P>,
    width: u16,
    height: u16,
}

impl<P: Pixel<Sample = u8>> BitmapRows<'_, P> {
    /// Whether the rows are RGB; else they are gray.
    const RGB: bool = matches!(P::MODE, PixelMode::Rgb8);
}

impl<P: Pixel<Sample = u8>> ImageBuffer for BitmapRows<'_, P> {
    fn get_jpeg_color_type(&self) -> JpegColorType {
        if Self::RGB {
            JpegColorType::Ycbcr
        } else {
            JpegColorType::Luma
        }
    }

    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        /// Pixels converted at a time, into arrays the compiler vectorises.
        const CHUNK: usize = 16;
        let row = self.bitmap.row_bytes(u32::from(y));
        let width = usize::from(self.width);
        if !Self::RGB {
            buffers[0].extend_from_slice(&row[..width]);
            return;
        }
        let [luma, cb, cr, _] = buffers;
        for pixels in row[..width * 3].as_chunks::<3>().0.chunks(CHUNK) {
            let mut converted = [[0u8; CHUNK]; 3];
            for (i, &[r, g, b]) in pixels.iter().enumerate() {
                (converted[0][i], converted[1][i], converted[2][i]) = rgb_to_ycbcr(r, g, b);
            }
            luma.extend_from_slice(&converted[0][..pixels.len()]);
            cb.extend_from_slice(&converted[1][..pixels.len()]);
            cr.extend_from_slice(&converted[2][..pixels.len()]);
        }
    }
}

/// `(x, y)` dots per inch as a JFIF density: whole dots per inch, each
/// within `1..=65535`.
fn jfif_density((x, y): (f64, f64)) -> Result<PixelDensity, EncodeError> {
    let whole = |dpi| {
        crate::whole_units(dpi, u32::from(u16::MAX))
            .and_then(|v| u16::try_from(v).ok())
            .ok_or(EncodeError::InvalidInput(
                "JPEG resolution must round to 1 to 65535 dots per inch",
            ))
    };
    Ok(PixelDensity {
        density: (whole(x)?, whole(y)?),
        unit: PixelDensityUnit::Inches,
    })
}

/// Encode an 8-bit grayscale (`Gray8`/`Mono8`) bitmap to baseline JPEG
/// bytes at `quality` (clamped to `1..=100`).
///
/// # Errors
///
/// As [`write_jpeg`]; a colour bitmap is [`EncodeError::UnsupportedMode`].
pub fn jpeg_gray<P: Pixel<Sample = u8>>(
    bitmap: &Bitmap<P>,
    quality: u8,
) -> Result<Vec<u8>, EncodeError> {
    if P::MODE != PixelMode::Mono8 {
        return Err(EncodeError::UnsupportedMode(
            "non-grayscale bitmap: jpeg_gray accepts Gray8/Mono8 only",
        ));
    }
    let mut out = Vec::new();
    write_jpeg(
        bitmap,
        JpegOptions {
            quality,
            ..JpegOptions::default()
        },
        None,
        &mut out,
        None,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use color::{Gray8, Rgb8};
    use raster::Bitmap;

    fn make_gray_bitmap(w: u32, h: u32, fill: u8) -> Bitmap<Gray8> {
        let mut bmp = Bitmap::new(w, h, 1, false);
        for y in 0..h {
            bmp.row_bytes_mut(y).fill(fill);
        }
        bmp
    }

    /// A solid `w × h` RGB bitmap of `rgb`.
    fn solid_rgb(w: u32, h: u32, rgb: [u8; 3]) -> Bitmap<Rgb8> {
        let mut bmp = Bitmap::new(w, h, 1, false);
        for y in 0..h {
            for px in bmp.row_bytes_mut(y).as_chunks_mut::<3>().0 {
                *px = rgb;
            }
        }
        bmp
    }

    fn encode(bmp: &Bitmap<Rgb8>, options: JpegOptions) -> Vec<u8> {
        let mut out = Vec::new();
        write_jpeg(bmp, options, None, &mut out, None).expect("encodes");
        out
    }

    /// A JPEG coded from a bitmap's rows is, byte for byte, the one coded
    /// from its unpadded samples: at widths on both sides of the encoder's
    /// vector widths, with stride padding, with and without halved chroma.
    #[test]
    fn rows_and_samples_code_the_same_jpeg() {
        for (w, h) in [(1, 1), (7, 3), (16, 16), (33, 9), (67, 21)] {
            let (width, height) = (u16::try_from(w).unwrap(), u16::try_from(h).unwrap());
            let mut rgb: Bitmap<Rgb8> = Bitmap::new(w, h, 4, false);
            let mut gray: Bitmap<Gray8> = Bitmap::new(w, h, 4, false);
            for y in 0..h {
                for (i, v) in rgb.row_bytes_mut(y).iter_mut().enumerate() {
                    *v = (i * 37 + y as usize * 101).to_le_bytes()[0];
                }
                for (i, v) in gray.row_bytes_mut(y).iter_mut().enumerate() {
                    *v = (i * 13 + y as usize * 59).to_le_bytes()[0];
                }
            }
            for quality in [60, 95] {
                let options = JpegOptions {
                    quality,
                    ..JpegOptions::default()
                };
                let (image, color, samples) =
                    (RowImage::Rgb(&rgb), ColorType::Rgb, crate::live_bytes(&rgb));
                let (mut rows, mut flat) = (Vec::new(), Vec::new());
                encode_rows(image, (width, height), options, &mut rows).unwrap();
                encode_samples(&samples, (width, height), color, options, &mut flat).unwrap();
                assert_eq!(rows, flat, "RGB {w}x{h} at quality {quality}");

                let samples = crate::live_bytes(&gray);
                for image in [RowImage::Gray(&gray), RowImage::Bilevel(&gray)] {
                    let (mut rows, mut flat) = (Vec::new(), Vec::new());
                    encode_rows(image, (width, height), options, &mut rows).unwrap();
                    encode_samples(
                        &samples,
                        (width, height),
                        ColorType::Luma,
                        options,
                        &mut flat,
                    )
                    .unwrap();
                    assert_eq!(rows, flat, "gray {w}x{h} at quality {quality}");
                }
            }
        }
        let cmyk: Bitmap<color::Cmyk8> = Bitmap::new(2, 2, 1, false);
        assert!(matches!(
            encode_rows(
                RowImage::Cmyk(&cmyk),
                (2, 2),
                JpegOptions::default(),
                Vec::new()
            ),
            Err(EncodeError::InvalidInput(_))
        ));
    }

    #[test]
    fn rgb_decodes_back_to_its_colour() {
        let bytes = encode(&solid_rgb(16, 8, [200, 40, 90]), JpegOptions::default());
        let mut decoder =
            zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(&bytes));
        let pixels = decoder.decode().expect("decodes");
        assert_eq!(decoder.dimensions(), Some((16, 8)));
        for px in pixels.as_chunks::<3>().0 {
            for (got, want) in px.iter().zip([200u8, 40, 90]) {
                assert!(got.abs_diff(want) <= 3, "{px:?}");
            }
        }
    }

    #[test]
    fn progressive_writes_a_progressive_frame() {
        let bmp = solid_rgb(16, 16, [10, 120, 250]);
        let has_marker = |bytes: &[u8], m: u8| bytes.windows(2).any(|w| w == [0xFF, m]);
        let baseline = encode(&bmp, JpegOptions::default());
        let progressive = encode(
            &bmp,
            JpegOptions {
                progressive: true,
                ..JpegOptions::default()
            },
        );
        assert!(has_marker(&baseline, 0xC0) && !has_marker(&baseline, 0xC2));
        assert!(
            has_marker(&progressive, 0xC2),
            "SOF2 marks a progressive frame"
        );
    }

    /// The ink of each pixel of a CMYK JPEG, decoded as YCCK and inverted
    /// as its Adobe marker prescribes.
    fn decode_cmyk(bytes: &[u8]) -> Vec<[u8; 4]> {
        use zune_jpeg::zune_core::colorspace::ColorSpace;
        use zune_jpeg::zune_core::options::DecoderOptions;
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::YCCK);
        let mut decoder = zune_jpeg::JpegDecoder::new_with_options(
            zune_jpeg::zune_core::bytestream::ZCursor::new(bytes),
            options,
        );
        let samples = decoder.decode().expect("decodes");
        assert_eq!(decoder.input_colorspace(), Some(ColorSpace::YCCK));
        samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[y, cb, cr, k]| {
                let (y, cb, cr) = (f64::from(y), f64::from(cb) - 128.0, f64::from(cr) - 128.0);
                let rgb = [
                    1.402f64.mul_add(cr, y),
                    0.714_136f64.mul_add(-cr, 0.344_136f64.mul_add(-cb, y)),
                    1.772f64.mul_add(cb, y),
                ];
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to 0..=255 first"
                )]
                let [c, m, y] = rgb.map(|v| v.round().clamp(0.0, 255.0) as u8);
                [c, m, y, 255 - k]
            })
            .collect()
    }

    #[test]
    fn cmyk_is_written_as_adobe_ycck_and_decodes_to_its_ink() {
        let inks = [
            [222u8, 3, 0, 0],
            [255, 117, 13, 46],
            [0, 0, 0, 255],
            [128, 128, 128, 0],
        ];
        let mut bmp: Bitmap<color::Cmyk8> = Bitmap::new(32, 8, 1, false);
        for y in 0..8 {
            for (x, px) in bmp
                .row_bytes_mut(y)
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                *px = inks[x / 8];
            }
        }
        let options = JpegOptions {
            quality: 100,
            ..JpegOptions::default()
        };
        let mut bytes = Vec::new();
        write_jpeg(&bmp, options, None, &mut bytes, None).expect("encodes");
        // APP14 "Adobe", version 100, flags 0 and 0, transform 2.
        let app14 = bytes
            .windows(2)
            .position(|w| w == [0xFF, 0xEE])
            .expect("an APP14 marker");
        assert_eq!(&bytes[app14 + 4..app14 + 9], b"Adobe");
        assert_eq!(bytes[app14 + 15], 2, "colour transform YCCK");
        let decoded = decode_cmyk(&bytes);
        for (i, got) in decoded.iter().enumerate() {
            let want = inks[i % 32 / 8];
            // Away from the 8-pixel block edges between swatches.
            if (2..6).contains(&(i % 8)) {
                for (g, w) in got.iter().zip(want) {
                    assert!(g.abs_diff(w) <= 2, "pixel {i}: {got:?} for {want:?}");
                }
            }
        }
    }

    #[test]
    fn device_n_bitmaps_are_refused() {
        let bmp: Bitmap<color::DeviceN8> = Bitmap::new(8, 1, 1, false);
        let result = write_jpeg(&bmp, JpegOptions::default(), None, Vec::new(), None);
        assert!(matches!(result, Err(EncodeError::UnsupportedMode(_))));
    }

    #[test]
    fn jpeg_gray_produces_valid_jpeg_with_soi_marker() {
        let bmp = make_gray_bitmap(16, 16, 200);
        let bytes = jpeg_gray::<Gray8>(&bmp, 85).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8], "missing SOI marker");
        assert_eq!(
            &bytes[bytes.len() - 2..],
            &[0xFF, 0xD9],
            "missing EOI marker"
        );
    }

    #[test]
    fn higher_quality_yields_larger_output() {
        let mut bmp = Bitmap::<Gray8>::new(64, 64, 1, false);
        for y in 0..64 {
            let row = bmp.row_bytes_mut(y);
            for (x, px) in row.iter_mut().enumerate().take(64) {
                *px = (x * 7 + y as usize * 13).to_le_bytes()[0].wrapping_mul(3);
            }
        }
        let low = jpeg_gray::<Gray8>(&bmp, 20).unwrap();
        let high = jpeg_gray::<Gray8>(&bmp, 95).unwrap();
        assert!(
            high.len() > low.len(),
            "q95 ({}) should exceed q20 ({})",
            high.len(),
            low.len()
        );
    }

    #[test]
    fn rgb8_returns_unsupported_error() {
        let bmp: Bitmap<Rgb8> = Bitmap::new(1, 1, 1, false);
        let result = jpeg_gray::<Rgb8>(&bmp, 85);
        assert!(
            matches!(result, Err(EncodeError::UnsupportedMode(_))),
            "Rgb8 must return UnsupportedMode for jpeg_gray"
        );
    }

    #[test]
    fn zero_dimension_is_invalid_input() {
        for (w, h) in [(0, 4), (4, 0), (0, 0)] {
            let bmp: Bitmap<Gray8> = Bitmap::new(w, h, 1, false);
            let result = jpeg_gray::<Gray8>(&bmp, 85);
            assert!(
                matches!(result, Err(EncodeError::InvalidInput(_))),
                "{w}x{h} bitmap must return InvalidInput, got {result:?}"
            );
        }
    }

    #[test]
    fn dimension_over_u16_returns_error() {
        let bmp: Bitmap<Gray8> = Bitmap::new(70_000, 1, 1, false);
        let result = jpeg_gray::<Gray8>(&bmp, 85);
        assert!(
            matches!(result, Err(EncodeError::InvalidInput(_))),
            "dimension > u16::MAX must return InvalidInput, got {result:?}"
        );
    }

    /// A sink whose every write fails.
    struct Full;

    impl std::io::Write for Full {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(std::io::ErrorKind::StorageFull, "full"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_failing_sink_is_an_io_error() {
        let bmp = make_gray_bitmap(16, 16, 200);
        let result = write_jpeg(&bmp, JpegOptions::default(), None, Full, None);
        assert!(
            matches!(&result, Err(EncodeError::Io(e)) if e.kind() == std::io::ErrorKind::StorageFull),
            "{result:?}"
        );
    }

    #[test]
    fn stride_padding_excluded() {
        // Gray8 is 1 byte/pixel: row_pad=4 → stride=4, row_pad=1 → stride=3.
        // These bitmaps carry identical live pixels but different stride values.
        // If the encoder used the full stride rather than the live width, the
        // padding byte (0x00) would mix into one stream and the outputs would
        // diverge — so byte-identical output is the proof that stride exclusion works.
        let mut padded: Bitmap<Gray8> = Bitmap::new(3, 1, 4, false);
        let mut tight: Bitmap<Gray8> = Bitmap::new(3, 1, 1, false);

        // Confirm the strides genuinely differ before asserting anything else.
        assert_eq!(padded.stride, 4, "padded bitmap should have stride 4");
        assert_eq!(tight.stride, 3, "tight bitmap should have stride 3");

        // Write the same non-zero pixels into the 3 live columns of both bitmaps.
        padded.row_bytes_mut(0)[..3].copy_from_slice(&[10, 20, 30]);
        tight.row_bytes_mut(0)[..3].copy_from_slice(&[10, 20, 30]);

        let bytes_padded = jpeg_gray::<Gray8>(&padded, 85).unwrap();
        let bytes_tight = jpeg_gray::<Gray8>(&tight, 85).unwrap();

        assert_eq!(
            bytes_padded, bytes_tight,
            "stride padding must not affect JPEG output"
        );
        assert_eq!(&bytes_tight[..2], &[0xFF, 0xD8], "missing SOI marker");
    }

    #[test]
    fn multi_row_padded_stride_matches_tight() {
        // The single-row stride test cannot distinguish the stride==w fast
        // path from the row-strip path: with one row there is no inter-row
        // padding to interleave. A MULTI-row padded bitmap does — if the
        // fast path were taken on a padded buffer, padding bytes would mix
        // into the pixel stream between rows and the output would diverge
        // from the tight encoding. Identical output proves both branches
        // of the stride dispatch are correct.
        let w = 5;
        let h = 4;
        let mut padded: Bitmap<Gray8> = Bitmap::new(w, h, 8, false);
        let mut tight: Bitmap<Gray8> = Bitmap::new(w, h, 1, false);
        assert!(
            padded.stride > w as usize,
            "padded stride {} must exceed width {w}",
            padded.stride
        );
        assert_eq!(tight.stride, w as usize, "tight stride must equal width");

        for y in 0..h {
            // Distinct per-pixel content so any row/padding misalignment
            // changes the encoded bytes.
            let row: Vec<u8> = (0..w)
                .map(|x| (y * 31 + x * 7 + 1).to_le_bytes()[0])
                .collect();
            padded.row_bytes_mut(y)[..w as usize].copy_from_slice(&row);
            tight.row_bytes_mut(y)[..w as usize].copy_from_slice(&row);
        }

        let bytes_padded = jpeg_gray::<Gray8>(&padded, 85).unwrap();
        let bytes_tight = jpeg_gray::<Gray8>(&tight, 85).unwrap();
        assert_eq!(
            bytes_padded, bytes_tight,
            "multi-row padded vs tight must encode identically"
        );
    }

    /// A gray bitmap's rows, handed over a row at a time, encode to the
    /// bytes the encoder writes from the same samples as one tight buffer.
    #[test]
    fn gray_rows_encode_as_the_tight_samples() {
        let (w, h) = (37, 29);
        let mut padded: Bitmap<Gray8> = Bitmap::new(w, h, 16, false);
        let mut tight = Vec::new();
        for y in 0..h {
            let row: Vec<u8> = (0..w)
                .map(|x| (x * x + 3 * y * x + 11 * y).to_le_bytes()[0])
                .collect();
            padded.row_bytes_mut(y)[..w as usize].copy_from_slice(&row);
            tight.extend_from_slice(&row);
        }
        for quality in [10, 75, 100] {
            let mut expected = Vec::new();
            Encoder::new(&mut expected, quality)
                .encode(&tight, 37, 29, ColorType::Luma)
                .unwrap();
            let got = jpeg_gray::<Gray8>(&padded, quality).unwrap();
            assert_eq!(got, expected, "quality {quality}");
        }
    }

    /// The units and densities of the JFIF `APP0` segment of `jpeg`.
    fn jfif_density_of(jpeg: &[u8]) -> (u8, u16, u16) {
        let at = jpeg
            .windows(5)
            .position(|w| w == b"JFIF\0")
            .expect("a JFIF segment");
        let d = &jpeg[at + 7..at + 12];
        (
            d[0],
            u16::from_be_bytes([d[1], d[2]]),
            u16::from_be_bytes([d[3], d[4]]),
        )
    }

    /// A resolution is written as the JFIF density in whole dots per inch;
    /// without one the density is the 1:1 aspect ratio; one JFIF cannot
    /// hold is refused.
    #[test]
    fn the_resolution_is_written_as_the_jfif_density() {
        let bmp = solid_rgb(8, 8, [1, 2, 3]);
        let mut out = Vec::new();
        write_jpeg(
            &bmp,
            JpegOptions::default(),
            Some((300.4, 199.6)),
            &mut out,
            None,
        )
        .unwrap();
        assert_eq!(jfif_density_of(&out), (1, 300, 200));
        assert_eq!(
            jfif_density_of(&encode(&bmp, JpegOptions::default())),
            (0, 1, 1)
        );
        for dpi in [0.2, 65_535.6, f64::NAN] {
            assert!(
                matches!(
                    write_jpeg(
                        &bmp,
                        JpegOptions::default(),
                        Some((72.0, dpi)),
                        Vec::new(),
                        None
                    ),
                    Err(EncodeError::InvalidInput(_))
                ),
                "{dpi}"
            );
        }
    }
}
