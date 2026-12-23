//! Image encoding — write a `raster::Bitmap<P>` to PPM, PGM, PBM, PNG, JPEG,
//! TIFF, and raster pages as PDF.
//!
//! # Supported formats
//!
//! | Function | Format | Accepted pixel types |
//! |----------|--------|--------------------|
//! | [`write_ppm`] | Netpbm P6 binary | colour modes (`Rgb8`, `Bgr8`, `Xbgr8`, `Cmyk8`, `DeviceN8`) |
//! | [`write_pgm`] | Netpbm P5 binary | `Gray8` |
//! | [`write_pbm`] | Netpbm P4 binary | `Gray8` (luma below 128 = black) |
//! | [`write_png`] | PNG | `Gray8` and the colour modes of [`write_ppm`] |
//! | [`write_png_bilevel`] | PNG of bit depth 1 | `Gray8` (luma below 128 = black) |
//! | [`write_jpeg`] | JPEG (baseline or progressive) | `Gray8`, `Rgb8`, `Bgr8`, `Cmyk8` (Adobe YCCK) |
//! | [`jpeg_gray`] | JPEG (baseline), to a byte vector | `Gray8` |
//! | [`write_tiff`], [`TiffWriter`], [`TiffStream`] | TIFF (`BigTIFF` past 4 GiB), one or more pages | `Rgb8` and `Rgb16` (RGBA with an alpha plane), `Gray8`, `Gray16`, `Cmyk8`, `Cmyk16`, bilevel from `Gray8` |
//! | [`PdfWriter`] | PDF of raster pages, one image each, Flate or baseline JPEG ([`PdfCompression`]) | `Rgb8`, `Gray8`, `Rgb16`, `Gray16` (JPEG: `Rgb8`, `Gray8`) |
//!
//! # PDF documents
//!
//! A [`PdfWriter`] takes an outline (a list of [`OutlineEntry`], each a
//! title, a page and a depth), and a title and a producer ([`PdfInfo`]),
//! and writes no other information: no date, no identifier, no author.
//! A page image is Flate-compressed or, at 8 bits, a baseline JPEG
//! ([`PdfCompression`]), and its page is the image's size at its
//! resolution or a size given in points ([`PdfPage::with_size_pts`]).  The same
//! build of the library, given the same page images, options, outline and
//! information, writes the same bytes.
//!
//! # ICC profiles
//!
//! An [`IccProfile`] of RGB, gray or CMYK tags the image's colour: an `iCCP`
//! chunk in a PNG ([`write_png`], [`PngWriter`]), tag 34675 in a TIFF
//! ([`TiffStream`], [`TiffPageEncoder`]), `APP2` segments in a JPEG
//! ([`write_jpeg`]), and an `ICCBased` colour space for every page image of
//! a [`PdfWriter`].  A writer refuses a profile of another colour space
//! than its image's.  Netpbm has no place for one.
//!
//! [`PnmWriter`] and [`PngWriter`] also write 16-bit images (`Rgb16`,
//! `Gray16`): Netpbm of maxval 65535 and PNG of bit depth 16, samples
//! most significant byte first; a TIFF stores them least significant
//! byte first, as its `II` byte order declares.
//!
//! # Resolution
//!
//! TIFF records the resolution of every page.  PNG ([`write_png`],
//! [`write_png_bilevel`], [`PngWriter`]) records one given as a `pHYs`
//! chunk in pixels per metre, JPEG ([`write_jpeg`]) as the JFIF density in
//! dots per inch; each rounds it to the whole units the format stores and
//! refuses one outside them.  Netpbm has no place for one.
//!
//! All functions consume the output sink (`W: Write`).  Wrap in
//! [`std::io::BufWriter`] at the call site if buffering is needed.
//!
//! # Row-streamed writers
//!
//! [`PnmWriter`], [`PngWriter`], [`TiffStream`] (and [`TiffPageEncoder`])
//! and [`PdfPageEncoder`] take an image as bands of whole rows
//! ([`RowImage`]), in order, so an image is never held whole: an image
//! written in bands and the same image written as one band give the same
//! bytes.  A JPEG page of a [`PdfPageEncoder`] is the exception: its 8-bit
//! samples are held until the page is finished.
//!
//! # CMYK handling
//!
//! TIFF and JPEG hold CMYK: [`RowImage::Cmyk`] and [`RowImage::Cmyk16`]
//! are written as `Separated` TIFF (`InkSet` 1), and [`write_jpeg`] codes a
//! `Cmyk8` bitmap as Adobe YCCK (`APP14` transform 2).  Neither PPM nor PNG
//! supports CMYK: [`write_ppm`] and [`write_png`] convert CMYK/`DeviceN`
//! (process channels only) to RGB with the profile-free process-ink model
//! of `color::cmyk`.  For ICC-accurate colour, convert to `Rgb8` before
//! encoding.

pub(crate) mod icc;
pub(crate) mod jpeg;
pub(crate) mod pbm;
pub(crate) mod pdf;
pub(crate) mod pgm;
pub(crate) mod png;
pub(crate) mod pnm;
pub(crate) mod ppm;
pub(crate) mod rows;
pub(crate) mod tiff;

pub use icc::IccProfile;
pub use jpeg::{JpegOptions, jpeg_gray, write_jpeg};
pub use pbm::write_pbm;
pub use pdf::{OutlineEntry, PdfCompression, PdfInfo, PdfPage, PdfPageEncoder, PdfWriter};
pub use pgm::write_pgm;
pub use png::{PngColor, PngWriter, write_png, write_png_bilevel};
pub use pnm::{PnmKind, PnmWriter};
pub use ppm::write_ppm;
pub use rows::{RowImage, RowLayout};
pub use tiff::{TiffCompression, TiffPage, TiffPageEncoder, TiffStream, TiffWriter, write_tiff};

use std::borrow::Cow;
use std::io::{self, Write};

use color::Pixel;
use raster::Bitmap;

/// Slice length in which a packed bitmap is written.
///
/// A bitmap is packed when `stride == width * P::BYTES`. This is also the
/// largest write-buffer capacity at which those slices bypass the buffer: a
/// `BufWriter` whose capacity is at most this passes each slice to its sink
/// without copying it into the buffer.
pub const PACKED_WRITE_BYTES: usize = 64 * 1024;

/// Write the live bytes of every row of `bitmap` (`width * P::BYTES` per
/// row, stride padding excluded) to `out`, top to bottom. A packed bitmap is
/// written straight from its buffer in [`PACKED_WRITE_BYTES`] slices, a
/// padded one row by row.
pub(crate) fn write_live_rows<P: Pixel<Sample = u8>, W: Write>(
    bitmap: &Bitmap<P>,
    out: &mut W,
) -> io::Result<()> {
    let live = bitmap.width as usize * P::BYTES;
    if bitmap.stride == live {
        for chunk in bitmap.data().chunks(PACKED_WRITE_BYTES) {
            out.write_all(chunk)?;
        }
    } else {
        for y in 0..bitmap.height {
            out.write_all(&bitmap.row_bytes(y)[..live])?;
        }
    }
    Ok(())
}

/// The live bytes of every row of `bitmap`, top to bottom: its buffer when
/// packed, else a copy without the stride padding.
pub(crate) fn live_bytes<P: Pixel<Sample = u8>>(bitmap: &Bitmap<P>) -> Cow<'_, [u8]> {
    let live = bitmap.width as usize * P::BYTES;
    if bitmap.stride == live {
        Cow::Borrowed(&bitmap.data()[..live * bitmap.height as usize])
    } else {
        Cow::Owned(
            (0..bitmap.height)
                .flat_map(|y| &bitmap.row_bytes(y)[..live])
                .copied()
                .collect(),
        )
    }
}

/// `value` rounded to a whole number, when that lies within `1..=max`: a
/// resolution in the units a format stores.
pub(crate) fn whole_units(value: f64, max: u32) -> Option<u32> {
    let rounded = value.round();
    if !(1.0..=f64::from(max)).contains(&rounded) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded is a whole number within 1..=max ≤ u32::MAX, checked above"
    )]
    Some(rounded as u32)
}

/// Luma below which a pixel is black in bilevel output, the midpoint of
/// the 8-bit range; lighter pixels are white.
pub const BLACK_BELOW: u8 = 128;

/// Pack the luma of a row into `out`, one bit per pixel, most significant
/// first, 1 for black (below [`BLACK_BELOW`]).  `out` holds
/// `luma.len().div_ceil(8)` bytes and is overwritten.
///
/// [`BLACK_BELOW`] is 128, so a pixel is black exactly when the sign bit of
/// its luma is clear.  Eight pixels are read as a little-endian word, pixel
/// `i` in byte `i`; their sign bits, moved to bit `8i`, are multiplied by
/// `Σ 2^(63 − 9i)`, which carries bit `8i` to bit `63 − i` and no two
/// partial products onto one bit, so the top byte holds the sign bits most
/// significant first.
pub(crate) fn pack_bilevel_row(luma: &[u8], out: &mut [u8]) {
    const _: () = assert!(BLACK_BELOW == 0x80);
    const SIGNS: u64 = 0x0101_0101_0101_0101;
    const GATHER: u64 = 0x8040_2010_0804_0201;
    let (whole, tail) = luma.as_chunks::<8>();
    for (byte, pixels) in out.iter_mut().zip(whole) {
        let signs = (u64::from_le_bytes(*pixels) >> 7) & SIGNS;
        *byte = !signs.wrapping_mul(GATHER).to_be_bytes()[0];
    }
    if !tail.is_empty() {
        let bits = tail
            .iter()
            .fold(0u8, |bits, &l| (bits << 1) | u8::from(l < BLACK_BELOW));
        out[whole.len()] = bits << (8 - tail.len());
    }
}

/// Errors that can occur during encoding.
#[derive(Debug)]
pub enum EncodeError {
    /// An I/O error writing to the output sink.
    Io(io::Error),
    /// The pixel mode is not supported by the chosen encoder.
    ///
    /// The message describes what the caller should do instead.
    UnsupportedMode(&'static str),
    /// The image or its parameters lie outside what the format holds: an
    /// empty image, a dimension, page count, resolution or file size beyond
    /// the format's limits.
    InvalidInput(&'static str),
    /// An internal error from the `png` encoder (non-I/O).
    PngEncoder(::png::EncodingError),
    /// An internal error from the JPEG encoder.
    Jpeg(::jpeg_encoder::EncodingError),
    /// Entry `entry` (from 0) of a PDF's outline opens page `page` (from
    /// 0) of a document of `pages` pages.
    OutlinePage {
        /// The entry's index in the outline.
        entry: usize,
        /// The index of the page it opens.
        page: usize,
        /// The number of pages written.
        pages: usize,
    },
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::UnsupportedMode(m) => write!(f, "pixel mode not supported: {m}"),
            Self::InvalidInput(m) => write!(f, "cannot encode: {m}"),
            Self::PngEncoder(e) => write!(f, "PNG encoder error: {e}"),
            Self::Jpeg(e) => write!(f, "JPEG encoder error: {e}"),
            Self::OutlinePage { entry, page, pages } => write!(
                f,
                "outline entry {entry} opens page {page} of a document of {pages} pages"
            ),
        }
    }
}

impl std::error::Error for EncodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::PngEncoder(e) => Some(e),
            Self::Jpeg(e) => Some(e),
            Self::UnsupportedMode(_) | Self::InvalidInput(_) | Self::OutlinePage { .. } => None,
        }
    }
}

impl From<io::Error> for EncodeError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<::jpeg_encoder::EncodingError> for EncodeError {
    fn from(e: ::jpeg_encoder::EncodingError) -> Self {
        // Unwrap the I/O layer so EncodeError::Io is the canonical I/O path.
        match e {
            ::jpeg_encoder::EncodingError::IoError(io_err) => Self::Io(io_err),
            other => Self::Jpeg(other),
        }
    }
}

impl From<::png::EncodingError> for EncodeError {
    fn from(e: ::png::EncodingError) -> Self {
        // Unwrap the I/O layer so EncodeError::Io is the canonical I/O path.
        match e {
            ::png::EncodingError::IoError(io_err) => Self::Io(io_err),
            other => Self::PngEncoder(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{BLACK_BELOW, pack_bilevel_row};

    /// The packed row computed pixel by pixel.
    fn pack_pixel_by_pixel(luma: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; luma.len().div_ceil(8)];
        for (x, &l) in luma.iter().enumerate() {
            if l < BLACK_BELOW {
                out[x / 8] |= 0x80 >> (x % 8);
            }
        }
        out
    }

    #[test]
    fn every_luma_packs_by_its_threshold() {
        let luma: Vec<u8> = (0..=255).collect();
        let mut out = vec![0xA5; 32];
        pack_bilevel_row(&luma, &mut out);
        assert_eq!(out, pack_pixel_by_pixel(&luma));
        assert!(out[..16].iter().all(|&b| b == 0xFF));
        assert!(out[16..].iter().all(|&b| b == 0));
    }

    proptest! {
        #[test]
        fn packing_matches_a_pixel_by_pixel_threshold(
            luma in proptest::collection::vec(any::<u8>(), 0..200),
        ) {
            let mut out = vec![0x5A; luma.len().div_ceil(8)];
            pack_bilevel_row(&luma, &mut out);
            prop_assert_eq!(out, pack_pixel_by_pixel(&luma));
        }
    }
}
