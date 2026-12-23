//! PDF text strings (ISO 32000-2 §7.9.2.2).

/// Decode a PDF text string (§7.9.2.2): UTF-16BE or UTF-8 with a byte order
/// mark, otherwise `PDFDocEncoding`.
#[must_use]
pub fn decode(bytes: &[u8]) -> String {
    if let Some(utf16) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = utf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|u| u16::from_be_bytes(*u))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if let Some(utf8) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(utf8).into_owned();
    }
    bytes.iter().map(|&b| pdf_doc_char(b)).collect()
}

/// The character of a `PDFDocEncoding` byte (Annex D.2).
fn pdf_doc_char(b: u8) -> char {
    /// The spacing accents of 0x18–0x1F.
    const ACCENTS: [u16; 8] = [
        0x02D8, 0x02C7, 0x02C6, 0x02D9, 0x02DD, 0x02DB, 0x02DA, 0x02DC,
    ];
    const HIGH: [u16; 32] = [
        0x2022, 0x2020, 0x2021, 0x2026, 0x2014, 0x2013, 0x0192, 0x2044, 0x2039, 0x203A, 0x2212,
        0x2030, 0x201E, 0x201C, 0x201D, 0x2018, 0x2019, 0x201A, 0x2122, 0xFB01, 0xFB02, 0x0141,
        0x0152, 0x0160, 0x0178, 0x017D, 0x0131, 0x0142, 0x0153, 0x0161, 0x017E, 0xFFFD,
    ];
    let table = |t: &[u16], i: u8| char::from_u32(u32::from(t[usize::from(i)])).unwrap_or('?');
    match b {
        0x18..=0x1F => table(&ACCENTS, b - 0x18),
        0x80..=0x9F => table(&HIGH, b - 0x80),
        0xA0 => '\u{20AC}',
        _ => char::from(b),
    }
}

#[cfg(test)]
mod tests {
    use super::decode;

    #[test]
    fn text_strings_decode_from_utf16_and_pdfdoc() {
        assert_eq!(decode(b"\xFE\xFF\x00H\x00\xE9"), "H\u{e9}");
        assert_eq!(decode(b"a\x80b"), "a\u{2022}b");
        assert_eq!(decode(b"caf\xE9"), "caf\u{e9}");
        assert_eq!(decode(b"\x18\x1F"), "\u{2d8}\u{2dc}");
    }

    #[test]
    fn empty_input_decodes_to_the_empty_string() {
        assert_eq!(decode(b""), "");
        assert_eq!(decode(b"\xFE\xFF"), "");
        assert_eq!(decode(b"\xEF\xBB\xBF"), "");
    }

    #[test]
    fn an_odd_length_utf16_string_drops_its_last_byte() {
        assert_eq!(decode(b"\xFE\xFF\x00"), "");
        assert_eq!(decode(b"\xFE\xFF\x00A\x00"), "A");
    }

    #[test]
    fn utf8_with_a_byte_order_mark_decodes_as_utf8() {
        assert_eq!(decode(b"\xEF\xBB\xBF\xC3\xA9t\xC3\xA9"), "\u{e9}t\u{e9}");
    }
}
