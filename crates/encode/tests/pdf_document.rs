//! The PDF writer's document: what a file holds beside its page images, and
//! that the same input writes the same bytes.

use color::{Gray8, Rgb8, SampleDepth};
use raster::Bitmap;
use rasterrocket_encode::{EncodeError, OutlineEntry, PdfInfo, PdfPage, PdfWriter, RowImage};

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

/// The byte offset of each object of `pdf`, from object 1, read from its
/// cross-reference table.
fn object_offsets(pdf: &[u8]) -> Vec<usize> {
    let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]).into_owned();
    let start: usize = tail
        .rsplit("startxref\n")
        .next()
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let table = std::str::from_utf8(&pdf[start..]).unwrap();
    let mut lines = table.lines();
    assert_eq!(lines.next(), Some("xref"));
    let count: usize = lines
        .next()
        .unwrap()
        .strip_prefix("0 ")
        .unwrap()
        .parse()
        .unwrap();
    lines
        .skip(1)
        .take(count - 1)
        .map(|l| l[..10].parse().unwrap())
        .collect()
}

/// The body of object `id` of `pdf`, between its header line and
/// `endobj`, found through the cross-reference table.
fn object(pdf: &[u8], id: usize) -> String {
    let at = object_offsets(pdf)[id - 1];
    let header = format!("{id} 0 obj\n");
    assert!(pdf[at..].starts_with(header.as_bytes()), "object {id}");
    let body = &pdf[at + header.len()..];
    let end = body.windows(8).position(|w| w == b"\nendobj\n").unwrap();
    String::from_utf8_lossy(&body[..end]).into_owned()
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
            w.set_outline(vec![
                entry("One", 0, 0),
                entry("Été", 1, 1),
                entry("Two", 1, 0),
            ]);
        })
    };
    assert_eq!(write(), write());
}

/// An outline entry.
fn entry(title: &str, page: usize, level: u32) -> OutlineEntry {
    OutlineEntry {
        title: title.to_owned(),
        page,
        level,
    }
}

/// Three 2×2 pages: page objects 5, 8 and 11, the next object 12.
fn three_small_pages() -> Vec<PdfPage> {
    let [a, b] = two_small_pages();
    let [c, _] = two_small_pages();
    vec![a, b, c]
}

#[test]
fn an_outline_links_parents_siblings_and_children() {
    let pdf = document(&three_small_pages(), |w| {
        w.set_outline(vec![
            entry("A", 0, 0),
            entry("B", 1, 1),
            entry("C", 1, 1),
            entry("D", 2, 0),
        ]);
        w.set_info(info(Some("T"), None));
    });
    assert_eq!(
        object(&pdf, 1),
        "<</Type/Catalog/Pages 2 0 R/Outlines 12 0 R>>"
    );
    assert_eq!(
        object(&pdf, 12),
        "<</Type/Outlines/First 13 0 R/Last 16 0 R/Count 2>>"
    );
    assert_eq!(
        object(&pdf, 13),
        "<</Title(A)/Parent 12 0 R/Next 16 0 R/First 14 0 R/Last 15 0 R/Count -2\
         /Dest[5 0 R/XYZ 0 2 null]>>"
    );
    assert_eq!(
        object(&pdf, 14),
        "<</Title(B)/Parent 13 0 R/Next 15 0 R/Dest[8 0 R/XYZ 0 2 null]>>"
    );
    assert_eq!(
        object(&pdf, 15),
        "<</Title(C)/Parent 13 0 R/Prev 14 0 R/Dest[8 0 R/XYZ 0 2 null]>>"
    );
    assert_eq!(
        object(&pdf, 16),
        "<</Title(D)/Parent 12 0 R/Prev 13 0 R/Dest[11 0 R/XYZ 0 2 null]>>"
    );
    // The information follows the catalogue; the table indexes all 17.
    assert_eq!(object(&pdf, 17), "<</Title(T)>>");
    assert_eq!(object_offsets(&pdf).len(), 17);
    assert_eq!(
        object(&pdf, 2),
        "<</Type/Pages/Kids[5 0 R 8 0 R 11 0 R]/Count 3>>"
    );
    assert!(holds(
        &pdf,
        "trailer\n<</Size 18/Root 1 0 R/Info 17 0 R>>\n"
    ));
}

#[test]
fn a_level_past_its_parent_is_placed_one_below_the_previous_entry() {
    let pdf = document(&three_small_pages(), |w| {
        w.set_outline(vec![entry("A", 0, 7), entry("B", 1, 9), entry("C", 2, 9)]);
    });
    assert_eq!(
        object(&pdf, 12),
        "<</Type/Outlines/First 13 0 R/Last 13 0 R/Count 1>>"
    );
    assert_eq!(
        object(&pdf, 14),
        "<</Title(B)/Parent 13 0 R/First 15 0 R/Last 15 0 R/Count -1/Dest[8 0 R/XYZ 0 2 null]>>"
    );
    assert_eq!(
        object(&pdf, 15),
        "<</Title(C)/Parent 14 0 R/Dest[11 0 R/XYZ 0 2 null]>>"
    );
}

#[test]
fn a_destination_is_the_top_left_of_its_page() {
    let page = PdfPage::encode(RowImage::Gray(&gray(100, 50, |_, _| 9)), (72.0, 72.0)).unwrap();
    let pdf = document(&[page], |w| w.set_outline(vec![entry("Top", 0, 0)]));
    assert!(holds(&pdf, "/MediaBox[0 0 100 50]"));
    assert_eq!(
        object(&pdf, 7),
        "<</Title(Top)/Parent 6 0 R/Dest[5 0 R/XYZ 0 50 null]>>"
    );
}

#[test]
fn an_entry_past_the_last_page_is_an_error_at_finish() {
    let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
    writer.set_outline(vec![entry("Past", 3, 0)]);
    for page in &three_small_pages() {
        writer.write_page(page).unwrap();
    }
    let err = writer.finish().unwrap_err();
    assert!(
        matches!(
            err,
            EncodeError::OutlinePage {
                entry: 0,
                page: 3,
                pages: 3
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "outline entry 0 opens page 3 of a document of 3 pages"
    );

    // The entry named is the first that is out of range.
    let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
    writer.set_outline(vec![entry("In", 2, 0), entry("Past", 9, 5)]);
    for page in &three_small_pages() {
        writer.write_page(page).unwrap();
    }
    assert!(matches!(
        writer.finish(),
        Err(EncodeError::OutlinePage {
            entry: 1,
            page: 9,
            pages: 3
        })
    ));
}

#[test]
fn titles_survive_delimiters_and_astral_characters() {
    let pdf = document(&three_small_pages(), |w| {
        w.set_outline(vec![
            entry("a(b", 0, 0),
            entry("x\\", 0, 0),
            entry("𝄞 Été", 0, 0),
            entry("", 0, 0),
            entry("line\nbreak)", 0, 0),
        ]);
    });
    let title = |id: usize| {
        let body = object(&pdf, id);
        let rest = body.strip_prefix("<</Title").unwrap();
        rest[..rest.find("/Parent").unwrap()].to_owned()
    };
    assert_eq!(title(13), "(a\\(b)");
    assert_eq!(title(14), "(x\\\\)");
    assert_eq!(title(15), "<FEFFD834DD1E002000C9007400E9>");
    assert_eq!(title(16), "()");
    assert_eq!(
        title(17),
        "<FEFF006C0069006E0065000A0062007200650061006B0029>"
    );
    // Every object is where the table says, so no title broke the syntax.
    for id in 1..=17 {
        let _ = object(&pdf, id);
    }
}

#[test]
fn an_empty_outline_writes_nothing() {
    let pdf = document(&two_small_pages(), |w| w.set_outline(Vec::new()));
    assert_eq!(pdf, TWO_SMALL_PAGES);
    // A later call replaces an earlier one.
    let pdf = document(&two_small_pages(), |w| {
        w.set_outline(vec![entry("A", 0, 0)]);
        w.set_outline(Vec::new());
    });
    assert_eq!(pdf, TWO_SMALL_PAGES);
}

#[test]
fn ten_thousand_nested_levels_do_not_overflow_the_stack() {
    let entries: Vec<OutlineEntry> = (0..10_000u32).map(|i| entry("n", 0, i)).collect();
    let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, None).unwrap();
    writer.write_page(&two_small_pages()[0]).unwrap();
    writer.set_outline(entries);
    let pdf = writer.finish().unwrap();
    // Root 6, entries 7 to 10 006, each the only child of the one before.
    assert_eq!(
        object(&pdf, 10_006),
        "<</Title(n)/Parent 10005 0 R/Dest[5 0 R/XYZ 0 2 null]>>"
    );
    assert_eq!(
        object(&pdf, 7),
        "<</Title(n)/Parent 6 0 R/First 8 0 R/Last 8 0 R/Count -1/Dest[5 0 R/XYZ 0 2 null]>>"
    );
}
