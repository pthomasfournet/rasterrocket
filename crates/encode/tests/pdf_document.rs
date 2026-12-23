//! The PDF writer's document: what a file holds beside its page images, and
//! that the same input writes the same bytes.

use color::{Gray8, Rgb8, SampleDepth};
use raster::Bitmap;
use rasterrocket_encode::{
    EncodeError, IccProfile, OutlineEntry, PdfCompression, PdfInfo, PdfPage, PdfPageEncoder,
    PdfWriter, RowImage, RowLayout,
};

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

/// The file of [`two_small_pages`] with neither outline nor information.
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

/// A file of everything the writer holds: a Flate page and a JPEG page
/// of a size given in points, an outline of two levels and information.
fn full_document() -> Vec<u8> {
    let [flate, _] = two_small_pages();
    let jpeg = PdfPage::encode_with(RowImage::Rgb(&smooth_rgb()), (150.0, 150.0), JPEG_80)
        .unwrap()
        .with_size_pts((7.5, 7.75))
        .unwrap();
    document(&[flate, jpeg], |w| {
        w.set_info(info(Some("Été 𝄞"), Some("p 1")));
        w.set_outline(vec![
            entry("One", 0, 0),
            entry("Été", 1, 1),
            entry("Two", 1, 0),
        ]);
    })
}

#[test]
fn nothing_dates_or_identifies_the_file() {
    let pdf = full_document();
    // The file is the full one: both filters, an outline and information.
    for held in [
        "/Filter/FlateDecode",
        "/Filter/DCTDecode",
        "/Outlines ",
        "/Info ",
    ] {
        assert!(holds(&pdf, held), "{held}");
    }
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
    assert_eq!(full_document(), full_document());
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

const JPEG_80: PdfCompression = PdfCompression::Jpeg { quality: 80 };

/// A 16×16 gray gradient.
fn smooth_gray() -> Bitmap<Gray8> {
    gray(16, 16, |x, y| u8::try_from(x * 9 + y * 6).unwrap())
}

/// A 16×16 RGB image, each channel a gradient.
fn smooth_rgb() -> Bitmap<Rgb8> {
    rgb(16, 16, |x, y| {
        [x * 8, 200 - y * 8, 40 + (x + y) * 4].map(|v| u8::try_from(v).unwrap())
    })
}

/// The dictionary and the stream of stream object `id` of `pdf`, the
/// stream cut by its `/Length`.
fn stream(pdf: &[u8], id: usize) -> (String, Vec<u8>) {
    let at = object_offsets(pdf)[id - 1];
    let rest = &pdf[at..];
    let data = rest.windows(8).position(|w| w == b"\nstream\n").unwrap();
    let dict = String::from_utf8(rest[..data].to_vec()).unwrap();
    let len: usize = dict
        .rsplit("/Length ")
        .next()
        .unwrap()
        .trim_end_matches(">>")
        .parse()
        .unwrap();
    let bytes = &rest[data + 8..];
    assert!(bytes[len..].starts_with(b"\nendstream\nendobj\n"));
    (dict, bytes[..len].to_vec())
}

/// The samples of the JPEG `bytes`, decoded as gray when `gray` and as RGB
/// otherwise, after checking it is 16×16 of one component or of three.
fn decoded(bytes: &[u8], gray: bool) -> Vec<u8> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let (stored, out) = if gray {
        (ColorSpace::Luma, ColorSpace::Luma)
    } else {
        (ColorSpace::YCbCr, ColorSpace::RGB)
    };
    let options = DecoderOptions::default().jpeg_set_out_colorspace(out);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let samples = decoder.decode().expect("decodes");
    assert_eq!(decoder.dimensions(), Some((16, 16)));
    assert_eq!(decoder.input_colorspace(), Some(stored));
    samples
}

/// The live samples of `bmp`'s rows.
fn samples<P: color::Pixel<Sample = u8>>(bmp: &Bitmap<P>) -> Vec<u8> {
    let live = bmp.width as usize * P::BYTES;
    (0..bmp.height)
        .flat_map(|y| bmp.row_bytes(y)[..live].to_vec())
        .collect()
}

#[test]
fn a_jpeg_page_is_stored_dct() {
    let (g, c) = (smooth_gray(), smooth_rgb());
    let pages = [
        PdfPage::encode_with(RowImage::Gray(&g), (72.0, 72.0), JPEG_80).unwrap(),
        PdfPage::encode_with(RowImage::Rgb(&c), (72.0, 72.0), JPEG_80).unwrap(),
    ];
    assert_eq!(pages[0].compression(), JPEG_80);
    assert!(!pages[0].is_rgb() && pages[1].is_rgb());
    let pdf = document(&pages, |_| {});
    for (id, space, want) in [
        (3, "/DeviceGray", samples(&g)),
        (6, "/DeviceRGB", samples(&c)),
    ] {
        let (dict, data) = stream(&pdf, id);
        assert_eq!(
            dict,
            format!(
                "{id} 0 obj\n<</Type/XObject/Subtype/Image/Width 16/Height 16/ColorSpace{space}\
                 /BitsPerComponent 8/Filter/DCTDecode/Length {}>>",
                data.len()
            )
        );
        assert_eq!(data[..2], [0xFF, 0xD8]);
        assert_eq!(data[data.len() - 2..], [0xFF, 0xD9]);
        // Baseline: a SOF0 frame and no SOF2.
        assert!(data.windows(2).any(|w| w == [0xFF, 0xC0]));
        assert!(!data.windows(2).any(|w| w == [0xFF, 0xC2]));
        let got = decoded(&data, space == "/DeviceGray");
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.abs_diff(*w) <= 12, "{space} sample {i}: {g} for {w}");
        }
    }
}

#[test]
fn a_jpeg_has_a_fixed_header_and_no_profile() {
    let page = PdfPage::encode_with(RowImage::Gray(&smooth_gray()), (300.0, 150.0), JPEG_80);
    let pdf = document(&[page.unwrap()], |_| {});
    let (_, data) = stream(&pdf, 3);
    // SOI, then APP0 "JFIF" 1.2 with no unit and a density of 1:1, no
    // thumbnail.
    assert_eq!(
        data[..20],
        *b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x02\x00\x00\x01\x00\x01\x00\x00"
    );
    assert!(!data.windows(2).any(|w| w == [0xFF, 0xE2]), "no APP2");
}

#[test]
fn a_jpeg_quality_is_clamped_and_changes_the_size() {
    let c = smooth_rgb();
    let at = |quality| {
        PdfPage::encode_with(
            RowImage::Rgb(&c),
            (72.0, 72.0),
            PdfCompression::Jpeg { quality },
        )
        .unwrap()
    };
    assert_eq!(at(0).compression(), PdfCompression::Jpeg { quality: 1 });
    assert_eq!(at(255).compression(), PdfCompression::Jpeg { quality: 100 });
    let size = |page: &PdfPage| {
        stream(&document(std::slice::from_ref(page), |_| {}), 3)
            .1
            .len()
    };
    assert!(size(&at(10)) < size(&at(95)));
    assert_eq!(PdfCompression::default(), PdfCompression::Flate);
    let flate = PdfPage::encode(RowImage::Rgb(&c), (72.0, 72.0)).unwrap();
    assert_eq!(flate.compression(), PdfCompression::Flate);
}

#[test]
fn jpeg_refuses_sixteen_bits_and_oversized_sides() {
    let jpeg =
        |size, layout| PdfPageEncoder::with_compression(size, layout, (72.0, 72.0), None, JPEG_80);
    for refused in [
        jpeg((16, 16), RowLayout::Gray16),
        jpeg((16, 16), RowLayout::Rgb16),
        jpeg((65_536, 1), RowLayout::Gray),
        jpeg((1, 65_536), RowLayout::Rgb),
    ] {
        assert!(matches!(refused, Err(EncodeError::InvalidInput(_))));
    }
    // The largest side a JPEG holds is taken.
    assert!(jpeg((65_535, 1), RowLayout::Gray).is_ok());
    // Flate takes both.
    let flate = |size, layout| {
        PdfPageEncoder::with_compression(size, layout, (72.0, 72.0), None, PdfCompression::Flate)
    };
    assert!(flate((16, 16), RowLayout::Gray16).is_ok());
    assert!(flate((65_536, 1), RowLayout::Gray).is_ok());

    let deep: Bitmap<color::Gray16> = Bitmap::new(4, 4, 1, false);
    assert!(matches!(
        PdfPage::encode_with(RowImage::Gray16(&deep), (72.0, 72.0), JPEG_80),
        Err(EncodeError::InvalidInput(_))
    ));
}

#[test]
fn jpeg_bytes_do_not_depend_on_the_resolution() {
    let c = smooth_rgb();
    let at = |dpi| {
        let page = PdfPage::encode_with(RowImage::Rgb(&c), dpi, JPEG_80).unwrap();
        stream(&document(&[page], |_| {}), 3).1
    };
    assert_eq!(at((72.0, 72.0)), at((300.0, 300.0)));
    assert_eq!(at((72.0, 72.0)), at((299.7, 150.2)));
}

#[test]
fn rows_of_a_jpeg_page_fail_loudly() {
    use std::io::Read;
    let page = PdfPage::encode_with(RowImage::Gray(&smooth_gray()), (72.0, 72.0), JPEG_80).unwrap();
    let mut buf = [0; 16];
    let err = page.rows().read(&mut buf).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::Unsupported);
}

#[test]
fn a_file_mixes_flate_and_jpeg_pages() {
    let g = smooth_gray();
    let pages = [
        PdfPage::encode_with(RowImage::Gray(&g), (72.0, 72.0), PdfCompression::Flate).unwrap(),
        PdfPage::encode_with(RowImage::Gray(&g), (72.0, 72.0), JPEG_80).unwrap(),
    ];
    let pdf = document(&pages, |_| {});
    assert!(stream(&pdf, 3).0.contains("/Filter/FlateDecode/"));
    assert!(stream(&pdf, 6).0.contains("/Filter/DCTDecode/"));
    // The Flate page is the one `encode` makes.
    let plain = PdfPage::encode(RowImage::Gray(&g), (72.0, 72.0)).unwrap();
    assert_eq!(stream(&document(&[plain], |_| {}), 3), stream(&pdf, 3));
}

#[test]
fn a_page_takes_the_size_it_is_given() {
    let g = gray(100, 100, |x, y| u8::try_from((x + y) % 256).unwrap());
    let page = || PdfPage::encode(RowImage::Gray(&g), (72.0, 72.0)).unwrap();
    assert_eq!(page().size_pts(), (100.0, 100.0));
    let sized = page().with_size_pts((99.5, 100.25)).unwrap();
    assert_eq!(sized.size_pts(), (99.5, 100.25));
    assert_eq!(sized.size(), (100, 100));
    let pdf = document(&[sized], |w| w.set_outline(vec![entry("Top", 0, 0)]));
    assert!(holds(&pdf, "/MediaBox[0 0 99.5 100.25]"));
    assert_eq!(stream(&pdf, 4).1, b"q 99.5 0 0 100.25 0 0 cm /Im0 Do Q");
    assert!(holds(&pdf, "/Dest[5 0 R/XYZ 0 100.25 null]"));
    // The image is the one of the page before it was sized.
    assert_eq!(stream(&pdf, 3), stream(&document(&[page()], |_| {}), 3));

    for bad in [
        (0.0, 10.0),
        (f64::NAN, 10.0),
        (10.0, f64::INFINITY),
        (10.0, -1.0),
        (0.0009, 10.0),
        (1e300, 1.0),
        (10.0, 1_000_000.5),
    ] {
        assert!(
            matches!(page().with_size_pts(bad), Err(EncodeError::InvalidInput(_))),
            "{bad:?}"
        );
    }
    assert!(page().with_size_pts((0.001, 14_400.0)).is_ok());
    assert!(page().with_size_pts((1_000_000.0, 1_000_000.0)).is_ok());
}

#[test]
fn a_page_past_the_largest_size_is_refused() {
    let g = gray(100, 100, |_, _| 0);
    let at = |dpi| PdfPage::encode(RowImage::Gray(&g), dpi);
    // 100 px at 0.0072 dpi are a million points, give or take a rounding.
    assert_eq!(
        at((0.008, 0.008)).unwrap().size_pts(),
        (900_000.0, 900_000.0)
    );
    for dpi in [
        // The width overflows to infinity.
        (1e-310, 72.0),
        (72.0, 1e-310),
        (0.007, 72.0),
        (72.0, 0.007),
    ] {
        assert!(
            matches!(at(dpi), Err(EncodeError::InvalidInput(_))),
            "{dpi:?}"
        );
        assert!(
            matches!(
                PdfPageEncoder::with_compression((100, 100), RowLayout::Gray, dpi, None, JPEG_80),
                Err(EncodeError::InvalidInput(_))
            ),
            "{dpi:?}"
        );
    }
}

/// A header-only RGB profile of version 2: valid as far as the writer
/// reads.
fn rgb_profile() -> IccProfile {
    let mut bytes = vec![0u8; 128];
    bytes[..4].copy_from_slice(&128u32.to_be_bytes());
    bytes[8] = 2;
    bytes[16..20].copy_from_slice(b"RGB ");
    bytes[36..40].copy_from_slice(b"acsp");
    IccProfile::new(bytes).unwrap()
}

/// In a file tagged with a profile, object 3, every number is one past
/// its place in an untagged file: the images name the profile, the
/// outline the page objects, the trailer the information, and the
/// cross-reference table every object.
#[test]
fn a_tagged_file_numbers_its_objects_after_the_profile() {
    let c = smooth_rgb();
    let pages = [
        PdfPage::encode_with(RowImage::Rgb(&c), (72.0, 72.0), JPEG_80).unwrap(),
        PdfPage::encode(RowImage::Rgb(&c), (72.0, 72.0)).unwrap(),
    ];
    let mut writer = PdfWriter::new(Vec::new(), SampleDepth::Eight, Some(&rgb_profile())).unwrap();
    writer.set_info(info(Some("A title"), None));
    writer.set_outline(vec![entry("One", 0, 0), entry("Two", 1, 0)]);
    for page in &pages {
        writer.write_page(page).unwrap();
    }
    let pdf = writer.finish().unwrap();

    // The profile, then per page an image, its content and the page; the
    // outline's root and two entries; the information.
    let offsets = object_offsets(&pdf);
    assert_eq!(offsets.len(), 13);
    for (i, at) in offsets.iter().enumerate() {
        let header = format!("{} 0 obj\n", i + 1);
        assert!(
            pdf[*at..].starts_with(header.as_bytes()),
            "object {}",
            i + 1
        );
    }
    assert!(
        stream(&pdf, 3)
            .0
            .starts_with("3 0 obj\n<</N 3/Alternate/DeviceRGB/")
    );
    for (image, filter) in [(4, "DCTDecode"), (7, "FlateDecode")] {
        let (dict, _) = stream(&pdf, image);
        assert!(
            dict.contains(&format!(
                "/ColorSpace[/ICCBased 3 0 R]/BitsPerComponent 8/Filter/{filter}/"
            )),
            "{dict}"
        );
        assert!(object(&pdf, image + 2).contains(&format!(
            "/Type/Page/Parent 2 0 R/MediaBox[0 0 16 16]/Resources<</XObject<</Im0 {image} 0 R>>>>\
             /Contents {} 0 R",
            image + 1
        )));
    }
    assert_eq!(object(&pdf, 2), "<</Type/Pages/Kids[6 0 R 9 0 R]/Count 2>>");
    assert_eq!(
        object(&pdf, 1),
        "<</Type/Catalog/Pages 2 0 R/Outlines 10 0 R>>"
    );
    assert!(object(&pdf, 11).contains("/Dest[6 0 R/XYZ 0 16 null]"));
    assert!(object(&pdf, 12).contains("/Dest[9 0 R/XYZ 0 16 null]"));
    assert_eq!(object(&pdf, 13), "<</Title(A title)>>");
    assert!(holds(
        &pdf,
        "trailer\n<</Size 14/Root 1 0 R/Info 13 0 R>>\n"
    ));
}

/// A bilevel image under JPEG is its gray luma at 8 bits, whole or in
/// bands: the page of the same bitmap given as gray.
#[test]
fn a_bilevel_image_is_a_gray_jpeg_page() {
    let g = smooth_gray();
    let dpi = (72.0, 72.0);
    let as_gray = PdfPage::encode_with(RowImage::Gray(&g), dpi, JPEG_80).unwrap();
    let whole = PdfPage::encode_with(RowImage::Bilevel(&g), dpi, JPEG_80).unwrap();
    let mut encoder =
        PdfPageEncoder::with_compression((16, 16), RowLayout::Gray, dpi, None, JPEG_80).unwrap();
    encoder.push(RowImage::Bilevel(&g)).unwrap();
    let banded = encoder.finish().unwrap();
    let want = document(&[as_gray], |_| {});
    for page in [whole, banded] {
        assert!(!page.is_rgb());
        assert_eq!(page.depth(), SampleDepth::Eight);
        assert_eq!(page.compression(), JPEG_80);
        let pdf = document(&[page], |_| {});
        assert!(
            stream(&pdf, 3)
                .0
                .contains("/ColorSpace/DeviceGray/BitsPerComponent 8/Filter/DCTDecode/")
        );
        assert_eq!(pdf, want);
    }
    // A bilevel layout is no page image's, under either compression.
    assert!(matches!(
        PdfPageEncoder::with_compression((16, 16), RowLayout::Bilevel, dpi, None, JPEG_80),
        Err(EncodeError::InvalidInput(_))
    ));
}
