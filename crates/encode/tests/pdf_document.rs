//! The PDF writer's document: what a file holds beside its page images, and
//! that the same input writes the same bytes.

use color::{Gray8, Rgb8, SampleDepth};
use raster::Bitmap;
use rasterrocket_encode::{PdfInfo, PdfPage, PdfWriter, RowImage};

/// A `w × h` gray bitmap whose pixel `(x, y)` is `f(x, y)`.
fn gray(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Bitmap<Gray8> {
    let mut bmp: Bitmap<Gray8> = Bitmap::new(w, h, 4, false);
    for y in 0..h {
        for (x, px) in (0..w).zip(bmp.row_bytes_mut(y).iter_mut()) {
            *px = f(x, y);
        }
    }
    bmp
}

/// A `w × h` RGB bitmap whose pixel `(x, y)` is `f(x, y)`.
fn rgb(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Bitmap<Rgb8> {
    let mut bmp: Bitmap<Rgb8> = Bitmap::new(w, h, 4, false);
    for y in 0..h {
        for (x, px) in (0..w).zip(bmp.row_bytes_mut(y).as_chunks_mut::<3>().0) {
            *px = f(x, y);
        }
    }
    bmp
}

/// A 2×2 gray page and a 2×2 RGB page at 72 dpi.
fn two_small_pages() -> [PdfPage; 2] {
    let g = gray(2, 2, |x, y| u8::try_from((x + 2 * y) * 85).unwrap());
    let c = rgb(2, 2, |x, y| {
        let v = u8::try_from((x + 2 * y) * 60).unwrap();
        [v, 255 - v, v / 2]
    });
    [
        PdfPage::encode(RowImage::Gray(&g), (72.0, 72.0)).unwrap(),
        PdfPage::encode(RowImage::Rgb(&c), (72.0, 72.0)).unwrap(),
    ]
}

/// A file of `pages`, its writer first passed to `set`.
fn document(pages: &[PdfPage], set: impl FnOnce(&mut PdfWriter<Vec<u8>>)) -> Vec<u8> {
    let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
    set(&mut writer);
    for page in pages {
        writer.write_page(page).unwrap();
    }
    writer.finish().unwrap()
}

/// Whether `hay` holds `needle`.
fn holds(hay: &[u8], needle: &str) -> bool {
    hay.windows(needle.len()).any(|w| w == needle.as_bytes())
}

/// The file of [`two_small_pages`] as written before the writer took an
/// outline or information.
const TWO_SMALL_PAGES: &[u8] = b"\
    %PDF-1.4\n\
    %\xe2\xe3\xcf\xd3\n\
    3 0 obj\n\
    <</Type/XObject/Subtype/Image/Width 2/Height 2/ColorSpace/DeviceGray/BitsPerComponent 8/Filter/FlateDecode/Length 13>>\n\
    stream\n\
    x\x01\x02\x8c!t\xd5\x7f\x00\x03V\x01\xff\n\
    endstream\n\
    endobj\n\
    4 0 obj\n\
    <</Length 26>>\n\
    stream\n\
    q 2 0 0 2 0 0 cm /Im0 Do Q\n\
    endstream\n\
    endobj\n\
    5 0 obj\n\
    <</Type/Page/Parent 2 0 R/MediaBox[0 0 2 2]/Resources<</XObject<</Im0 3 0 R>>>>/Contents 4 0 R>>\n\
    endobj\n\
    6 0 obj\n\
    <</Type/XObject/Subtype/Image/Width 2/Height 2/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/FlateDecode/Length 21>>\n\
    stream\n\
    x\x01\x02\x8c\xe1?\x83\xcda\xb9\x8av\x9b-\xdeQ\x00\x1dv\x04\xb1\n\
    endstream\n\
    endobj\n\
    7 0 obj\n\
    <</Length 26>>\n\
    stream\n\
    q 2 0 0 2 0 0 cm /Im0 Do Q\n\
    endstream\n\
    endobj\n\
    8 0 obj\n\
    <</Type/Page/Parent 2 0 R/MediaBox[0 0 2 2]/Resources<</XObject<</Im0 6 0 R>>>>/Contents 7 0 R>>\n\
    endobj\n\
    2 0 obj\n\
    <</Type/Pages/Kids[5 0 R 8 0 R]/Count 2>>\n\
    endobj\n\
    1 0 obj\n\
    <</Type/Catalog/Pages 2 0 R>>\n\
    endobj\n\
    xref\n\
    0 9\n\
    0000000000 65535 f\r\n\
    0000000781 00000 n\r\n\
    0000000724 00000 n\r\n\
    0000000015 00000 n\r\n\
    0000000180 00000 n\r\n\
    0000000254 00000 n\r\n\
    0000000366 00000 n\r\n\
    0000000538 00000 n\r\n\
    0000000612 00000 n\r\n\
    trailer\n\
    <</Size 9/Root 1 0 R>>\n\
    startxref\n\
    826\n\
    %%EOF\n";

#[test]
fn a_file_without_outline_or_information_is_unchanged() {
    let pdf = document(&two_small_pages(), |_| {});
    assert_eq!(pdf, TWO_SMALL_PAGES);
}

/// A title and a producer.
fn info(title: Option<&str>, producer: Option<&str>) -> PdfInfo {
    PdfInfo {
        title: title.map(str::to_owned),
        producer: producer.map(str::to_owned),
    }
}

#[test]
fn information_holds_only_the_given_strings() {
    let pages = two_small_pages();
    let both = document(&pages, |w| w.set_info(info(Some("Été"), Some("p 1"))));
    assert!(holds(&both, "/Title<FEFF00C9007400E9>"));
    assert!(holds(&both, "/Producer(p 1)"));
    // The information is the object after the pages' and the trailer names it.
    assert!(holds(
        &both,
        "9 0 obj\n<</Title<FEFF00C9007400E9>/Producer(p 1)>>\nendobj\n"
    ));
    assert!(holds(
        &both,
        "trailer\n<</Size 10/Root 1 0 R/Info 9 0 R>>\n"
    ));

    let title = document(&pages, |w| w.set_info(info(Some("Été"), None)));
    assert!(holds(&title, "/Info 9 0 R"));
    assert!(holds(
        &title,
        "9 0 obj\n<</Title<FEFF00C9007400E9>>>\nendobj\n"
    ));
    assert!(!holds(&title, "/Producer"));

    let producer = document(&pages, |w| w.set_info(info(None, Some("p 1"))));
    assert!(holds(&producer, "9 0 obj\n<</Producer(p 1)>>\nendobj\n"));
    assert!(!holds(&producer, "/Title"));

    // Information without a string is no information.
    let neither = document(&pages, |w| w.set_info(PdfInfo::default()));
    assert_eq!(neither, TWO_SMALL_PAGES);
}

#[test]
fn nothing_dates_or_identifies_the_file() {
    let pdf = document(&two_small_pages(), |w| {
        w.set_info(info(Some("A title"), Some("a producer")));
    });
    for key in [
        "/CreationDate",
        "/ModDate",
        "/ID",
        "/Author",
        "/Creator",
        "/Metadata",
    ] {
        assert!(!holds(&pdf, key), "{key}");
    }
}

#[test]
fn the_same_input_writes_the_same_bytes() {
    let write = || {
        document(&two_small_pages(), |w| {
            w.set_info(info(Some("Été 𝄞"), Some("p 1")));
        })
    };
    assert_eq!(write(), write());
}
