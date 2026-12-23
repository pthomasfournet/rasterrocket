//! Raster pages as a PDF: each page one 8- or 16-bit image, compressed
//! with Flate or, at 8 bits, as a baseline JPEG ([`PdfCompression`]; one
//! file may hold both), spanning a media box of the image's size at its
//! resolution or of a size given in points ([`PdfPage::with_size_pts`]).
//! A file of 16-bit pages is PDF 1.5, the first version whose images take
//! 16 bits per component.  A file tagged with an ICC profile, of RGB or of
//! gray, holds it once, as object 3, and every page image's colour space
//! is `[/ICCBased 3 0 R]`; the file's version is then at least the one
//! that admits the profile's (PDF 1.7, Table 66: ICC 4.0 from PDF 1.5,
//! 4.1 from 1.6, 4.2 from 1.7).
//!
//! The file is written as it goes: a page's image, content stream and page
//! object when the page is added, the page tree, catalogue and
//! cross-reference table when it is finished.  Objects 1 and 2 are the
//! catalogue and the page tree, written last; a page takes the three
//! objects that follow the previous page's.  The outline
//! ([`OutlineEntry`]), when it has an entry, is the objects between the
//! last page and the page tree: its root, then an object per entry.  The
//! document information ([`PdfInfo`]), when a string of it is set, is the
//! object after the catalogue, named by the trailer.
//!
//! # The same input writes the same bytes
//!
//! The same build of the library, given the same page images, options,
//! outline and information, writes the same bytes.  A file holds no date,
//! no identifier and no string but those it is given: no `/CreationDate`,
//! `/ModDate`, `/ID`, `/Author`, `/Creator` or metadata stream.  Nothing is
//! promised across builds, whose compressors may differ.

mod outline;
mod page;
mod text;

pub use outline::OutlineEntry;
pub use page::{PdfCompression, PdfPage, PdfPageEncoder};

use std::io::{self, Write};

use flate2::Compression;
use flate2::write::ZlibEncoder;

use self::text::write_text_string;
use crate::EncodeError;
use crate::icc::IccProfile;
use color::SampleDepth;

/// The largest byte offset a cross-reference entry's ten digits hold.
const MAX_XREF_OFFSET: u64 = 9_999_999_999;

/// The document information of a PDF: the strings of its `/Info`
/// dictionary.  A string that is `None` is not written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PdfInfo {
    /// The document's title.
    pub title: Option<String>,
    /// The name of the product that made the file.
    pub producer: Option<String>,
}

/// A PDF of raster pages, written page by page.
///
/// The same build of the library, given the same page images, options,
/// outline and information, writes the same bytes.
#[derive(Debug)]
pub struct PdfWriter<W: Write> {
    out: Counting<W>,
    /// The byte offset of each object, from object 1.
    offsets: Vec<u64>,
    /// The pages written, in order.
    pages: Vec<PageRef>,
    /// The deepest page image the file's version admits.
    depth: SampleDepth,
    /// The colour channels of the profile every page image is tagged
    /// with, object 3: 3 or 1.
    icc_channels: Option<u8>,
    /// The document information.
    info: PdfInfo,
    /// The outline's entries, in document order.
    outline: Vec<OutlineEntry>,
}

/// A page written: what a destination on it names.
#[derive(Clone, Copy, Debug)]
struct PageRef {
    /// The page object's number.
    object: usize,
    /// The page's height in points.
    height_pts: f64,
}

impl<W: Write> PdfWriter<W> {
    /// Begin a PDF on `out` whose page images are at most `depth` deep
    /// and, when `icc` is given, are all of its colour space and tagged
    /// with it: write its header, of PDF 1.4 for 8-bit pages and of PDF
    /// 1.5 for 16-bit ones, or later for the profile's version, and the
    /// profile.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] for a profile that is neither RGB nor
    /// gray, as the page images are, with nothing written;
    /// [`EncodeError::Io`] on a write failure.
    pub fn new(out: W, depth: SampleDepth, icc: Option<&IccProfile>) -> Result<Self, EncodeError> {
        if icc.is_some_and(|icc| !matches!(icc.channels(), 1 | 3)) {
            return Err(EncodeError::InvalidInput(
                "a PDF of RGB and gray page images takes an RGB or a gray ICC profile",
            ));
        }
        let mut out = Counting { out, written: 0 };
        let minor = match depth {
            SampleDepth::Eight => 4,
            SampleDepth::Sixteen => 5,
        };
        let minor = icc.map_or(minor, |icc| match icc.version() {
            (4, 0) => minor.max(5),
            (4, 1) => minor.max(6),
            (4, _) => 7,
            _ => minor,
        });
        write!(out, "%PDF-1.{minor}")?;
        out.write_all(b"\n%\xE2\xE3\xCF\xD3\n")?;
        let mut writer = Self {
            out,
            // The catalogue and the page tree, placed when written.
            offsets: vec![0, 0],
            pages: Vec::new(),
            depth,
            icc_channels: icc.map(IccProfile::channels),
            info: PdfInfo::default(),
            outline: Vec::new(),
        };
        if let Some(icc) = icc {
            writer.write_profile(icc)?;
        }
        Ok(writer)
    }

    /// Set the document information, replacing any set before.  May be
    /// called at any time before [`Self::finish`].  With neither string
    /// set the file has no information dictionary.
    pub fn set_info(&mut self, info: PdfInfo) {
        self.info = info;
    }

    /// Replace the document's outline.  May be called at any time before
    /// [`Self::finish`].
    ///
    /// `entries` are in document order, a parent before its children.  The
    /// first entry is at the top level whatever its level; an entry whose
    /// level is more than one past the previous entry's place is placed
    /// one below that entry.  Top-level entries are shown and the entries
    /// below them closed.  An entry opens its page at the top left corner.
    /// An entry whose page is not written by then fails [`Self::finish`].
    /// An empty list is no outline.
    pub fn set_outline(&mut self, entries: Vec<OutlineEntry>) {
        self.outline = entries;
    }

    /// Write `icc` as object 3, Flate-compressed, its alternate space the
    /// device space of its channels.
    fn write_profile(&mut self, icc: &IccProfile) -> Result<(), EncodeError> {
        let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
        z.write_all(icc.bytes())?;
        let data = z.finish()?;
        self.begin(3)?;
        write!(
            self.out,
            "<</N {}/Alternate/{}/Filter/FlateDecode/Length {}>>\nstream\n",
            icc.channels(),
            device_space(icc.channels() == 3),
            data.len()
        )?;
        self.out.write_all(&data)?;
        self.out.write_all(b"\nendstream\nendobj\n")?;
        Ok(())
    }

    /// Append `page`.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] for a 16-bit page in a writer made for
    /// 8-bit pages, or a page of another colour space than the writer's
    /// profile; [`EncodeError::Io`] on a write failure.
    pub fn write_page(&mut self, page: &PdfPage) -> Result<(), EncodeError> {
        if page.depth == SampleDepth::Sixteen && self.depth == SampleDepth::Eight {
            return Err(EncodeError::InvalidInput(
                "a 16-bit page image needs a PDF 1.5 file: make the writer for 16-bit pages",
            ));
        }
        let page_channels = if page.rgb { 3 } else { 1 };
        let space = match self.icc_channels {
            None => format!("/{}", device_space(page.rgb)),
            Some(channels) if channels == page_channels => "[/ICCBased 3 0 R]".to_owned(),
            Some(_) => {
                return Err(EncodeError::InvalidInput(
                    "a page image of another colour space than the PDF's ICC profile",
                ));
            }
        };
        let image = self.offsets.len() + 1;
        let (w, h) = (fmt_num(page.size_pts.0), fmt_num(page.size_pts.1));

        self.begin(image)?;
        write!(
            self.out,
            "<</Type/XObject/Subtype/Image/Width {}/Height {}/ColorSpace{space}\
             /BitsPerComponent {}/Filter/{}/Length {}>>\nstream\n",
            page.width,
            page.height,
            page.depth.bits(),
            page.filter(),
            page.data.len()
        )?;
        page.data.copy_to(&mut self.out)?;
        self.out.write_all(b"\nendstream\nendobj\n")?;

        let content = format!("q {w} 0 0 {h} 0 0 cm /Im0 Do Q");
        self.begin(image + 1)?;
        write!(
            self.out,
            "<</Length {}>>\nstream\n{content}\nendstream\nendobj\n",
            content.len()
        )?;

        self.begin(image + 2)?;
        write!(
            self.out,
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 {w} {h}]\
             /Resources<</XObject<</Im0 {image} 0 R>>>>/Contents {} 0 R>>\nendobj\n",
            image + 1
        )?;
        self.pages.push(PageRef {
            object: image + 2,
            height_pts: page.size_pts.1,
        });
        Ok(())
    }

    /// Write the outline, page tree, catalogue, document information and
    /// cross-reference table, and return the sink.
    ///
    /// # Errors
    ///
    /// [`EncodeError::InvalidInput`] when no page was written, as a PDF
    /// holds at least one; [`EncodeError::OutlinePage`] for an outline
    /// entry that opens a page past the last one written, with nothing
    /// written after the pages; [`EncodeError::Io`] on a write failure.
    pub fn finish(mut self) -> Result<W, EncodeError> {
        if self.pages.is_empty() {
            return Err(EncodeError::InvalidInput("a PDF needs at least one page"));
        }
        let outline = self.write_outline()?;
        self.offsets[1] = self.indexable_offset()?;
        let kids: Vec<String> = self
            .pages
            .iter()
            .map(|p| format!("{} 0 R", p.object))
            .collect();
        write!(
            self.out,
            "2 0 obj\n<</Type/Pages/Kids[{}]/Count {}>>\nendobj\n",
            kids.join(" "),
            self.pages.len()
        )?;
        self.offsets[0] = self.indexable_offset()?;
        self.out
            .write_all(b"1 0 obj\n<</Type/Catalog/Pages 2 0 R")?;
        if let Some(outline) = outline {
            write!(self.out, "/Outlines {outline} 0 R")?;
        }
        self.out.write_all(b">>\nendobj\n")?;

        let info = self.write_info()?;

        let xref = self.out.written;
        let objects = self.offsets.len() + 1;
        write!(self.out, "xref\n0 {objects}\n0000000000 65535 f\r\n")?;
        for offset in &self.offsets {
            write!(self.out, "{offset:010} 00000 n\r\n")?;
        }
        write!(self.out, "trailer\n<</Size {objects}/Root 1 0 R")?;
        if let Some(info) = info {
            write!(self.out, "/Info {info} 0 R")?;
        }
        write!(self.out, ">>\nstartxref\n{xref}\n%%EOF\n")?;
        Ok(self.out.out)
    }

    /// Write the document information as the next object, holding the
    /// strings that are set, and return its number; nothing when none is.
    fn write_info(&mut self) -> Result<Option<usize>, EncodeError> {
        if self.info.title.is_none() && self.info.producer.is_none() {
            return Ok(None);
        }
        let id = self.offsets.len() + 1;
        self.begin(id)?;
        self.out.write_all(b"<<")?;
        if let Some(title) = &self.info.title {
            self.out.write_all(b"/Title")?;
            write_text_string(&mut self.out, title)?;
        }
        if let Some(producer) = &self.info.producer {
            self.out.write_all(b"/Producer")?;
            write_text_string(&mut self.out, producer)?;
        }
        self.out.write_all(b">>\nendobj\n")?;
        Ok(Some(id))
    }

    /// Record object `id` as starting here and write its header.
    fn begin(&mut self, id: usize) -> Result<(), EncodeError> {
        debug_assert_eq!(id, self.offsets.len() + 1);
        let offset = self.indexable_offset()?;
        self.offsets.push(offset);
        writeln!(self.out, "{id} 0 obj")?;
        Ok(())
    }

    /// The current byte offset, refused past what a cross-reference entry
    /// holds.
    const fn indexable_offset(&self) -> Result<u64, EncodeError> {
        if self.out.written > MAX_XREF_OFFSET {
            return Err(EncodeError::InvalidInput(
                "a PDF of more than 9 999 999 999 bytes cannot be indexed by a \
                 cross-reference table: write fewer pages, or at a lower resolution",
            ));
        }
        Ok(self.out.written)
    }
}

/// The device colour space of an RGB image, or of a gray one.
const fn device_space(rgb: bool) -> &'static str {
    if rgb { "DeviceRGB" } else { "DeviceGray" }
}

/// A number as a PDF real: at most four decimals, trailing zeros dropped.
fn fmt_num(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_owned()
}

/// A sink that counts the bytes written to it.
#[derive(Debug)]
struct Counting<W> {
    out: W,
    written: u64,
}

impl<W: Write> Write for Counting<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.out.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use color::{Gray8, Rgb8, SampleDepth};
    use flate2::read::ZlibDecoder;
    use raster::Bitmap;

    use super::{PdfPage, PdfWriter, fmt_num};
    use crate::{EncodeError, RowImage};

    /// A `w × h` gray bitmap whose pixel `(x, y)` is `f(x, y)`.
    pub(super) fn gray(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Bitmap<Gray8> {
        let mut bmp: Bitmap<Gray8> = Bitmap::new(w, h, 4, false);
        for y in 0..h {
            for (x, px) in (0..w).zip(bmp.row_bytes_mut(y).iter_mut()) {
                *px = f(x, y);
            }
        }
        bmp
    }

    fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    #[test]
    fn numbers_drop_trailing_zeros() {
        assert_eq!(fmt_num(612.0), "612");
        assert_eq!(fmt_num(595.275_590_55), "595.2756");
        assert_eq!(fmt_num(0.5), "0.5");
    }

    #[test]
    fn a_page_is_its_image_at_its_resolution() {
        // Letter at 100 dpi.
        let bmp = gray(850, 1100, |x, y| u8::try_from((x + y) % 256).unwrap());
        let page = PdfPage::encode(RowImage::Gray(&bmp), (100.0, 100.0)).unwrap();
        let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
        writer.write_page(&page).unwrap();
        let pdf = writer.finish().unwrap();
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.starts_with("%PDF-1.4\n"));
        assert!(text.contains("/MediaBox[0 0 612 792]"));
        assert!(text.contains("q 612 0 0 792 0 0 cm /Im0 Do Q"));
        assert!(text.contains("/Width 850/Height 1100/ColorSpace/DeviceGray"));
        // The image stream inflates to the pixels, row by row.
        let start = find(&pdf, b"stream\n").unwrap() + 7;
        let mut pixels = Vec::new();
        let n = ZlibDecoder::new(&pdf[start..])
            .read_to_end(&mut pixels)
            .unwrap();
        assert_eq!(n, 850 * 1100);
        assert_eq!(&pixels[850 * 3..850 * 4], &bmp.row_bytes(3)[..850]);
    }

    #[test]
    fn the_cross_reference_table_points_at_every_object() {
        let mut rgb: Bitmap<Rgb8> = Bitmap::new(3, 2, 4, false);
        rgb.row_bytes_mut(1)[..9].copy_from_slice(&[9; 9]);
        let page = PdfPage::encode(RowImage::Rgb(&rgb), (72.0, 144.0)).unwrap();
        let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
        writer.write_page(&page).unwrap();
        writer.write_page(&page).unwrap();
        let pdf = writer.finish().unwrap();
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("/MediaBox[0 0 3 1]"));
        assert!(text.contains("/ColorSpace/DeviceRGB"));
        assert!(text.contains("/Kids[5 0 R 8 0 R]/Count 2"));
        let startxref: usize = text
            .rsplit("startxref\n")
            .next()
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        // Offsets count bytes: read the table from the bytes themselves.
        let table = String::from_utf8(pdf[startxref..].to_vec()).unwrap();
        assert!(table.starts_with("xref\n0 9\n"));
        let entries = table
            .lines()
            .skip(3)
            .take(8)
            .map(|l| l[..10].parse::<usize>().unwrap());
        for (i, offset) in entries.enumerate() {
            let header = format!("{} 0 obj\n", i + 1);
            assert!(
                pdf[offset..].starts_with(header.as_bytes()),
                "object {}",
                i + 1
            );
        }
    }

    #[test]
    fn offsets_past_ten_digits_are_refused() {
        let page = PdfPage::encode(RowImage::Gray(&gray(1, 1, |_, _| 0)), (72.0, 72.0)).unwrap();
        let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
        writer.out.written = super::MAX_XREF_OFFSET + 1;
        let Err(EncodeError::InvalidInput(why)) = writer.write_page(&page) else {
            panic!("an offset of eleven digits is refused");
        };
        assert!(why.ends_with("write fewer pages, or at a lower resolution"));
    }

    #[test]
    fn empty_documents_images_and_resolutions_are_refused() {
        assert!(
            PdfWriter::new(Vec::new(), SampleDepth::Eight, None)
                .unwrap()
                .finish()
                .is_err()
        );
        let empty: Bitmap<Gray8> = Bitmap::new(0, 4, 4, false);
        assert!(PdfPage::encode(RowImage::Gray(&empty), (300.0, 300.0)).is_err());
        let bmp = gray(2, 2, |_, _| 0);
        assert!(PdfPage::encode(RowImage::Gray(&bmp), (0.0, 300.0)).is_err());
        assert!(PdfPage::encode(RowImage::Gray(&bmp), (f64::NAN, 300.0)).is_err());
        // Two pixels at 2 000 000 dpi measure 0.000072 point.
        assert!(PdfPage::encode(RowImage::Gray(&bmp), (2.0e6, 300.0)).is_err());
    }
}
