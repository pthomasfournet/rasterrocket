//! A page of a PDF of raster pages: its image, compressed whole or band by
//! band, into memory or into a file of its own.

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use super::Counting;
use crate::EncodeError;
use crate::rows::{ByteOrder, RowCount, RowImage, RowLayout};
use color::SampleDepth;

/// The smallest page side, in points, that four decimals write as nonzero.
const MIN_PAGE_PTS: f64 = 0.001;

/// A page's image, compressed, and its size.
pub struct PdfPage {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgb: bool,
    pub(super) depth: SampleDepth,
    /// The page's width and height in points.
    pub(super) size_pts: (f64, f64),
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
        let layout = match image {
            RowImage::Rgb(_) => RowLayout::Rgb,
            RowImage::Gray(_) | RowImage::Bilevel(_) => RowLayout::Gray,
            RowImage::Rgb16(_) => RowLayout::Rgb16,
            RowImage::Gray16(_) => RowLayout::Gray16,
            RowImage::Cmyk(_) => RowLayout::Cmyk,
            RowImage::Cmyk16(_) => RowLayout::Cmyk16,
        };
        let mut encoder = PdfPageEncoder::new(image.size(), layout, dpi, None)?;
        encoder.push(image)?;
        encoder.finish()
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
    /// resolution.
    #[must_use]
    pub const fn size_pts(&self) -> (f64, f64) {
        self.size_pts
    }

    /// The image's rows, decompressed, top row first: per pixel R, G and B
    /// for an RGB image and one gray sample (0 black) otherwise, a 16-bit
    /// sample most significant byte first, rows unpadded.  Any number of
    /// readers of one page may be alive at once.
    #[must_use]
    pub fn rows(&self) -> impl Read + '_ {
        let data: Box<dyn Read + '_> = match &self.data {
            PageData::Memory(data) => Box::new(data.as_slice()),
            PageData::Spilled { file, len } => Box::new(SpillReader::new(file, *len)),
        };
        ZlibDecoder::new(data)
    }
}

/// The sink of a page's compressed image.
enum Compressing {
    Memory(ZlibEncoder<Vec<u8>>),
    Spill(ZlibEncoder<Counting<BufWriter<File>>>),
}

/// A page image compressed as its rows arrive, band by band, into memory
/// or into a file of its own, so a page in bands is held as compressed
/// data and one row.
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
    /// is not positive and finite, a page side under 0.001 point, or a
    /// layout other than RGB and gray (alpha and bilevel layouts).
    pub fn new(
        (width, height): (u32, u32),
        layout: RowLayout,
        dpi: (f64, f64),
        spill: Option<File>,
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
        let size_pts = (
            f64::from(width) * 72.0 / dpi.0,
            f64::from(height) * 72.0 / dpi.1,
        );
        if size_pts.0 < MIN_PAGE_PTS || size_pts.1 < MIN_PAGE_PTS {
            return Err(EncodeError::InvalidInput(
                "a PDF page side is at least 0.001 point: lower the resolution",
            ));
        }
        let sink = spill.map_or_else(
            || Compressing::Memory(ZlibEncoder::new(Vec::new(), Compression::fast())),
            |file| {
                Compressing::Spill(ZlibEncoder::new(
                    Counting {
                        out: BufWriter::with_capacity(crate::PACKED_WRITE_BYTES, file),
                        written: 0,
                    },
                    Compression::fast(),
                ))
            },
        );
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
    /// reverse; [`EncodeError::Io`] on a write failure.
    pub fn push(&mut self, band: RowImage<'_>) -> Result<(), EncodeError> {
        self.rows.take(&band, self.layout)?;
        for y in 0..band.size().1 {
            self.row.clear();
            band.row(y, self.layout, ByteOrder::Big, &mut self.row);
            match &mut self.sink {
                Compressing::Memory(z) => z.write_all(&self.row)?,
                Compressing::Spill(z) => z.write_all(&self.row)?,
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
        self.rows.finished()?;
        let data = match self.sink {
            Compressing::Memory(z) => PageData::Memory(z.finish()?),
            Compressing::Spill(z) => {
                let counting = z.finish()?;
                let len = counting.written;
                let file = counting
                    .out
                    .into_inner()
                    .map_err(io::IntoInnerError::into_error)?;
                PageData::Spilled { file, len }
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
