//! A page of a PDF of raster pages: its image, compressed whole or band by
//! band, into memory or into a file of its own, losslessly (Flate) or as a
//! baseline JPEG.

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use jpeg_encoder::ColorType;

use super::Counting;
use crate::EncodeError;
use crate::jpeg::{JpegOptions, encode_rows, encode_samples};
use crate::rows::{ByteOrder, RowCount, RowImage, RowLayout};
use color::SampleDepth;

/// The smallest page side, in points, that four decimals write as nonzero.
const MIN_PAGE_PTS: f64 = 0.001;

/// The largest page side, in points, the writer takes: far above the
/// 14 400 units a side that viewers implement, and short enough that every
/// size is written in plain decimals.
const MAX_PAGE_PTS: f64 = 1_000_000.0;

/// `size`, a page's width and height in points, when both are finite and
/// within [`MIN_PAGE_PTS`] to [`MAX_PAGE_PTS`].
fn checked_size_pts(size: (f64, f64)) -> Result<(f64, f64), EncodeError> {
    // A side that is not a number is outside every range.
    let fits = |side| (MIN_PAGE_PTS..=MAX_PAGE_PTS).contains(&side);
    if fits(size.0) && fits(size.1) {
        Ok(size)
    } else {
        Err(EncodeError::InvalidInput(
            "a PDF page side is from 0.001 to 1 000 000 points",
        ))
    }
}

/// How a page image is compressed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PdfCompression {
    /// Lossless (`FlateDecode`), the default.
    #[default]
    Flate,
    /// Baseline JPEG (`DCTDecode`) of an 8-bit gray or RGB image, at most
    /// 65 535 pixels a side.
    ///
    /// The JPEG has the standard Huffman tables, no ICC segment and a
    /// JFIF header of density 1:1 without a unit, so its bytes do not
    /// depend on the page's resolution.  RGB is coded as YCbCr, the chroma
    /// halved in both directions below quality 90 and kept whole from 90,
    /// as [`crate::write_jpeg`] codes it.
    Jpeg {
        /// Quality, 1 to 100; values outside are clamped.
        quality: u8,
    },
}

/// A page's image, compressed, and its size.
pub struct PdfPage {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgb: bool,
    pub(super) depth: SampleDepth,
    /// The page's width and height in points.
    pub(super) size_pts: (f64, f64),
    /// How `data` is compressed, a JPEG quality within 1 to 100.
    pub(super) compression: PdfCompression,
    pub(super) data: PageData,
}

/// Where a page's compressed image is held.
pub(super) enum PageData {
    Memory(Vec<u8>),
    /// In `file`, from its start, `len` bytes.
    Spilled {
        file: File,
        len: u64,
    },
}

impl PageData {
    pub(super) const fn len(&self) -> u64 {
        match self {
            Self::Memory(data) => data.len() as u64,
            Self::Spilled { len, .. } => *len,
        }
    }

    /// Copy the bytes to `out`.
    pub(super) fn copy_to(&self, out: &mut impl Write) -> io::Result<()> {
        match self {
            Self::Memory(data) => out.write_all(data),
            Self::Spilled { file, len } => {
                let copied = io::copy(&mut SpillReader::new(file, *len), out)?;
                if copied == *len {
                    Ok(())
                } else {
                    Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "a page's spilled image is shorter than was written",
                    ))
                }
            }
        }
    }
}

/// The first `len` bytes of a spilled page's `file`, read by positional
/// reads, which neither use nor move the file's cursor on Unix and do not
/// depend on it on Windows: readers of one page, alive at once, do not
/// move each other.
struct SpillReader<'a> {
    file: &'a File,
    at: u64,
    len: u64,
}

impl<'a> SpillReader<'a> {
    const fn new(file: &'a File, len: u64) -> Self {
        Self { file, at: 0, len }
    }
}

impl Read for SpillReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = usize::try_from(self.len - self.at).unwrap_or(usize::MAX);
        let want = left.min(buf.len());
        if want == 0 {
            return Ok(0);
        }
        let read = read_at(self.file, &mut buf[..want], self.at)?;
        self.at += u64::try_from(read).map_err(io::Error::other)?;
        Ok(read)
    }
}

/// Read into `buf` from `file` at byte `at`.
#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, at)
}

/// Read into `buf` from `file` at byte `at`.
#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, at)
}

impl PdfPage {
    /// Compress `image`, a page at `dpi` (horizontal, vertical) pixels per
    /// inch: `DeviceRGB` for an RGB image, `DeviceGray` (0 black) for a
    /// gray or bilevel one, of the image's depth (a bilevel image is 8-bit
    /// gray).
    ///
    /// # Errors
    ///
    /// As [`PdfPageEncoder::new`].
    pub fn encode(image: RowImage<'_>, dpi: (f64, f64)) -> Result<Self, EncodeError> {
        Self::encode_with(image, dpi, PdfCompression::Flate)
    }

    /// As [`Self::encode`], the image compressed as `compression`.
    ///
    /// # Errors
    ///
    /// As [`PdfPageEncoder::with_compression`].
    pub fn encode_with(
        image: RowImage<'_>,
        dpi: (f64, f64),
        compression: PdfCompression,
    ) -> Result<Self, EncodeError> {
        let layout = match image {
            RowImage::Rgb(_) => RowLayout::Rgb,
            RowImage::Gray(_) | RowImage::Bilevel(_) => RowLayout::Gray,
            RowImage::Rgb16(_) => RowLayout::Rgb16,
            RowImage::Gray16(_) => RowLayout::Gray16,
            RowImage::Cmyk(_) => RowLayout::Cmyk,
            RowImage::Cmyk16(_) => RowLayout::Cmyk16,
        };
        PdfPageEncoder::with_compression(image.size(), layout, dpi, None, compression)?.whole(image)
    }

    /// The image's width and height in pixels.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Whether the image is RGB; else it is gray.
    #[must_use]
    pub const fn is_rgb(&self) -> bool {
        self.rgb
    }

    /// The depth of the image's samples.
    #[must_use]
    pub const fn depth(&self) -> SampleDepth {
        self.depth
    }

    /// The page's width and height in points: the image's size at its
    /// resolution, or the size [`Self::with_size_pts`] gave it.
    #[must_use]
    pub const fn size_pts(&self) -> (f64, f64) {
        self.size_pts
    }

    /// How the image is compressed; a JPEG quality is the one used, within
    /// 1 to 100.
    #[must_use]
    pub const fn compression(&self) -> PdfCompression {
        self.compression
    }

    /// The page with a media box of `width × height` points in place of
    /// the image's size at its resolution.  The image is drawn across the
    /// whole box.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] for a side that is not finite, is
    /// under 0.001 point or is over 1 000 000 points.
    pub fn with_size_pts(mut self, size: (f64, f64)) -> Result<Self, EncodeError> {
        self.size_pts = checked_size_pts(size)?;
        Ok(self)
    }

    /// The name of the filter that decodes the image's data.
    pub(super) const fn filter(&self) -> &'static str {
        match self.compression {
            PdfCompression::Flate => "FlateDecode",
            PdfCompression::Jpeg { .. } => "DCTDecode",
        }
    }

    /// The rows of a Flate image, decompressed, top row first: per pixel
    /// R, G and B for an RGB image and one gray sample (0 black)
    /// otherwise, a 16-bit sample most significant byte first, rows
    /// unpadded.  Any number of readers of one page may be alive at once.
    ///
    /// A JPEG image is not decoded: its reader fails on the first read
    /// with [`io::ErrorKind::Unsupported`].
    #[must_use]
    pub fn rows(&self) -> impl Read + '_ {
        if self.compression != PdfCompression::Flate {
            return Rows::Jpeg;
        }
        let data: Box<dyn Read + '_> = match &self.data {
            PageData::Memory(data) => Box::new(data.as_slice()),
            PageData::Spilled { file, len } => Box::new(SpillReader::new(file, *len)),
        };
        Rows::Flate(ZlibDecoder::new(data))
    }
}

/// The reader of a page's rows.
enum Rows<'a> {
    /// The rows of a Flate image, inflated.
    Flate(ZlibDecoder<Box<dyn Read + 'a>>),
    /// A JPEG image, whose every read fails.
    Jpeg,
}

impl Read for Rows<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Flate(rows) => rows.read(buf),
            Self::Jpeg => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a JPEG page image is not decoded: its rows cannot be read",
            )),
        }
    }
}

impl Counting<BufWriter<File>> {
    /// A buffered sink into `file`, a page's spill file.
    fn spill(file: File) -> Self {
        Self {
            out: BufWriter::with_capacity(crate::PACKED_WRITE_BYTES, file),
            written: 0,
        }
    }

    /// The file, flushed, as the page data written to it.
    fn into_spilled(self) -> io::Result<PageData> {
        let len = self.written;
        let file = self
            .out
            .into_inner()
            .map_err(io::IntoInnerError::into_error)?;
        Ok(PageData::Spilled { file, len })
    }
}

/// The sink of a page's compressed image.
enum Compressing {
    Memory(ZlibEncoder<Vec<u8>>),
    Spill(ZlibEncoder<Counting<BufWriter<File>>>),
    /// The rows pushed so far (none for a page coded from its whole image,
    /// which is read in place), in an allocation of the page's samples made
    /// with the first, to be coded as a JPEG of `quality` into `spill`
    /// when given, else into memory.
    Jpeg {
        samples: Vec<u8>,
        /// The page's width and height in pixels.
        size: (u16, u16),
        /// Within 1 to 100.
        quality: u8,
        spill: Option<File>,
    },
}

impl Compressing {
    /// How the sink compresses.
    const fn compression(&self) -> PdfCompression {
        match self {
            Self::Memory(_) | Self::Spill(_) => PdfCompression::Flate,
            Self::Jpeg { quality, .. } => PdfCompression::Jpeg { quality: *quality },
        }
    }
}

/// A page image compressed band by band, into memory or into a file of its
/// own.
///
/// Under Flate the rows are compressed as they arrive, so a page in bands
/// is held as compressed data and one row.  Under JPEG they are not: the
/// JPEG encoder takes an image whole and asks it for its rows, and cannot
/// be handed them as they come.  The 8-bit samples of a JPEG page pushed
/// in bands are therefore held until [`Self::finish`], which codes them at once, and a spill file
/// receives the finished JPEG.  The samples are held in one allocation of
/// the page's size, made when the first band arrives and refused as
/// [`EncodeError::InvalidInput`] when memory cannot hold it: the memory
/// held is one page's samples.
pub struct PdfPageEncoder {
    width: u32,
    height: u32,
    layout: RowLayout,
    size_pts: (f64, f64),
    rows: RowCount,
    row: Vec<u8>,
    sink: Compressing,
}

impl PdfPageEncoder {
    /// An encoder of a `width × height` page image stored as `layout` (RGB
    /// or gray, of 8 or 16 bits) at `dpi` (horizontal, vertical) pixels per
    /// inch, compressed
    /// into `spill` from its start when given (an empty file of the
    /// caller's) and into memory otherwise.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] for an empty image, a resolution that
    /// is not positive and finite, a page side at that resolution under
    /// 0.001 point or over 1 000 000 points, or a layout other than RGB and
    /// gray (alpha and bilevel layouts).
    pub fn new(
        size: (u32, u32),
        layout: RowLayout,
        dpi: (f64, f64),
        spill: Option<File>,
    ) -> Result<Self, EncodeError> {
        Self::with_compression(size, layout, dpi, spill, PdfCompression::Flate)
    }

    /// As [`Self::new`], the image compressed as `compression`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also [`EncodeError::InvalidInput`] for a JPEG of a
    /// 16-bit layout or of a side over 65 535 pixels.
    pub fn with_compression(
        (width, height): (u32, u32),
        layout: RowLayout,
        dpi: (f64, f64),
        spill: Option<File>,
        compression: PdfCompression,
    ) -> Result<Self, EncodeError> {
        let rows = RowCount::new(width, height).map_err(|_| {
            EncodeError::InvalidInput(
                "zero-width or zero-height bitmap: a PDF page cannot hold an empty image",
            )
        })?;
        if !matches!(
            layout,
            RowLayout::Rgb | RowLayout::Gray | RowLayout::Rgb16 | RowLayout::Gray16
        ) {
            return Err(EncodeError::InvalidInput(
                "a PDF page image is RGB or gray, of 8 or 16 bits",
            ));
        }
        if !(dpi.0.is_finite() && dpi.1.is_finite() && dpi.0 > 0.0 && dpi.1 > 0.0) {
            return Err(EncodeError::InvalidInput(
                "a PDF page needs a positive resolution",
            ));
        }
        let size_pts = checked_size_pts((
            f64::from(width) * 72.0 / dpi.0,
            f64::from(height) * 72.0 / dpi.1,
        ))?;
        let sink = match compression {
            PdfCompression::Flate => spill.map_or_else(
                || Compressing::Memory(ZlibEncoder::new(Vec::new(), Compression::fast())),
                |file| {
                    Compressing::Spill(ZlibEncoder::new(Counting::spill(file), Compression::fast()))
                },
            ),
            PdfCompression::Jpeg { quality } => {
                if layout.bits_per_sample() != 8 {
                    return Err(EncodeError::InvalidInput(
                        "a JPEG page image is 8-bit: use Flate for 16-bit pages",
                    ));
                }
                let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
                    return Err(EncodeError::InvalidInput(
                        "a JPEG page image is at most 65535 px a side: lower the resolution \
                         or use Flate",
                    ));
                };
                Compressing::Jpeg {
                    samples: Vec::new(),
                    size: (w, h),
                    quality: quality.clamp(1, 100),
                    spill,
                }
            }
        };
        Ok(Self {
            width,
            height,
            layout,
            size_pts,
            rows,
            row: Vec::with_capacity(layout.row_bytes(width)),
            sink,
        })
    }

    /// Compress the rows of `band`, the next rows of the page.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] for a band of another width, of more
    /// rows than the page has left, or of colour for a gray page or the
    /// reverse, or for a JPEG page whose samples memory cannot hold;
    /// [`EncodeError::Io`] on a write failure.
    pub fn push(&mut self, band: RowImage<'_>) -> Result<(), EncodeError> {
        self.rows.take(&band, self.layout)?;
        if let Compressing::Jpeg { samples, .. } = &mut self.sink
            && samples.capacity() == 0
        {
            // Every sample of the page, in one allocation.
            self.layout
                .row_bytes(self.width)
                .checked_mul(self.height as usize)
                .and_then(|bytes| samples.try_reserve_exact(bytes).ok())
                .ok_or(EncodeError::InvalidInput(
                    "a JPEG page image in bands is held whole until it is coded, and this                      one is too large to hold: lower the resolution or use Flate",
                ))?;
        }
        for y in 0..band.size().1 {
            self.row.clear();
            match &mut self.sink {
                Compressing::Memory(z) => {
                    band.row(y, self.layout, ByteOrder::Big, &mut self.row);
                    z.write_all(&self.row)?;
                }
                Compressing::Spill(z) => {
                    band.row(y, self.layout, ByteOrder::Big, &mut self.row);
                    z.write_all(&self.row)?;
                }
                Compressing::Jpeg { samples, .. } => {
                    band.row(y, self.layout, ByteOrder::Big, samples);
                }
            }
        }
        Ok(())
    }

    /// The page, once every row is pushed.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] when rows are missing;
    /// [`EncodeError::Io`] on a write failure.
    pub fn finish(self) -> Result<PdfPage, EncodeError> {
        self.finish_from(None)
    }

    /// The page of `image`, every row of it.  A JPEG is coded from the
    /// image's own rows: no sample of it is copied.
    fn whole(mut self, image: RowImage<'_>) -> Result<PdfPage, EncodeError> {
        if matches!(self.sink, Compressing::Jpeg { .. }) {
            self.rows.take(&image, self.layout)?;
            self.finish_from(Some(image))
        } else {
            self.push(image)?;
            self.finish()
        }
    }

    /// The page, once every row is counted: a JPEG coded from `whole`,
    /// the page's image, when given, and from the rows pushed otherwise.
    fn finish_from(self, whole: Option<RowImage<'_>>) -> Result<PdfPage, EncodeError> {
        self.rows.finished()?;
        let compression = self.sink.compression();
        let data = match self.sink {
            Compressing::Memory(z) => PageData::Memory(z.finish()?),
            Compressing::Spill(z) => z.finish()?.into_spilled()?,
            Compressing::Jpeg {
                samples,
                size,
                quality,
                spill,
            } => {
                let color = if matches!(self.layout, RowLayout::Rgb) {
                    ColorType::Rgb
                } else {
                    ColorType::Luma
                };
                let options = JpegOptions {
                    quality,
                    progressive: false,
                    optimize: false,
                };
                let encode = |out: &mut dyn Write| match whole {
                    Some(image) => encode_rows(image, size, options, out),
                    None => encode_samples(&samples, size, color, options, out),
                };
                match spill {
                    None => {
                        let mut jpeg = Vec::new();
                        encode(&mut jpeg)?;
                        PageData::Memory(jpeg)
                    }
                    Some(file) => {
                        let mut out = Counting::spill(file);
                        encode(&mut out)?;
                        out.into_spilled()?
                    }
                }
            }
        };
        Ok(PdfPage {
            width: self.width,
            height: self.height,
            rgb: matches!(self.layout, RowLayout::Rgb | RowLayout::Rgb16),
            depth: if self.layout.bits_per_sample() == 16 {
                SampleDepth::Sixteen
            } else {
                SampleDepth::Eight
            },
            size_pts: self.size_pts,
            compression,
            data,
        })
    }
}

impl std::fmt::Debug for PdfPage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdfPage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rgb", &self.rgb)
            .field("depth", &self.depth)
            .field("size_pts", &self.size_pts)
            .field("compression", &self.compression)
            .field("data_bytes", &self.data.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use color::{Gray8, SampleDepth};
    use raster::Bitmap;

    use super::{PdfPage, RowImage};

    fn gray(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Bitmap<Gray8> {
        let mut bmp: Bitmap<Gray8> = Bitmap::new(w, h, 4, false);
        for y in 0..h {
            for (x, px) in (0..w).zip(bmp.row_bytes_mut(y).iter_mut()) {
                *px = f(x, y);
            }
        }
        bmp
    }

    /// A page reads back as its rows, held in memory or in a spill file,
    /// with its size, colour, depth and size in points; a spilled page
    /// reads back more than once.
    #[test]
    fn a_page_reads_back_as_its_rows() {
        let bmp = gray(5, 3, |x, y| u8::try_from(x * 10 + y).unwrap());
        let mut encoder = super::PdfPageEncoder::new(
            (5, 3),
            crate::RowLayout::Gray,
            (144.0, 72.0),
            Some(tempfile::tempfile().unwrap()),
        )
        .unwrap();
        encoder.push(RowImage::Gray(&bmp)).unwrap();
        let spilled = encoder.finish().unwrap();
        let memory = PdfPage::encode(RowImage::Gray(&bmp), (144.0, 72.0)).unwrap();
        let want: Vec<u8> = (0..3)
            .flat_map(|y| bmp.row_bytes(y)[..5].to_vec())
            .collect();
        for page in [&memory, &spilled, &spilled] {
            assert_eq!(page.size(), (5, 3));
            assert!(!page.is_rgb());
            assert_eq!(page.depth(), SampleDepth::Eight);
            assert_eq!(page.size_pts(), (2.5, 3.0));
            let mut rows = Vec::new();
            let _ = page.rows().read_to_end(&mut rows).unwrap();
            assert_eq!(rows, want);
        }
    }

    /// A JPEG page in bands holds its samples in one allocation of the
    /// page's size, made when the first band arrives.
    #[test]
    fn a_banded_jpeg_page_reserves_its_samples_once() {
        let band = gray(7, 1, |x, _| u8::try_from(x).unwrap());
        let mut encoder = super::PdfPageEncoder::with_compression(
            (7, 40),
            crate::RowLayout::Gray,
            (72.0, 72.0),
            None,
            super::PdfCompression::Jpeg { quality: 80 },
        )
        .unwrap();
        let capacity = |encoder: &super::PdfPageEncoder| match &encoder.sink {
            super::Compressing::Jpeg { samples, .. } => samples.capacity(),
            _ => panic!("a JPEG page"),
        };
        assert_eq!(capacity(&encoder), 0);
        encoder.push(RowImage::Gray(&band)).unwrap();
        let reserved = capacity(&encoder);
        assert!(reserved >= 7 * 40);
        for _ in 1..40 {
            encoder.push(RowImage::Gray(&band)).unwrap();
            assert_eq!(capacity(&encoder), reserved);
        }
        assert_eq!(encoder.finish().unwrap().size(), (7, 40));
    }

    /// Two readers of one spill file, read in turns a byte at a time, each
    /// read its bytes whole: neither moves the other.
    #[test]
    fn readers_of_one_spill_file_do_not_move_each_other() {
        use std::io::Write as _;

        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"abcdefg").unwrap();
        let (mut a, mut b) = (
            super::SpillReader::new(&file, 6),
            super::SpillReader::new(&file, 6),
        );
        let (mut got_a, mut got_b) = (Vec::new(), Vec::new());
        let mut byte = [0];
        for _ in 0..8 {
            if a.read(&mut byte).unwrap() == 1 {
                got_a.push(byte[0]);
            }
            let mut pair = [0; 2];
            let n = b.read(&mut pair).unwrap();
            got_b.extend_from_slice(&pair[..n]);
        }
        assert_eq!(got_a, b"abcdef");
        assert_eq!(got_b, b"abcdef");
    }
}
