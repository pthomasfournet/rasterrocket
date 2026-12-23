//! PDF text strings (ISO 32000-2 §7.9.2.2).

/// The character that opens and closes a language tag in a UTF-16BE text
/// string.
const ESCAPE: u16 = 0x001B;

/// Decode a PDF text string (§7.9.2.2): UTF-16BE or UTF-8 with a byte order
/// mark, otherwise `PDFDocEncoding`.
///
/// The language tags of a UTF-16BE string (ISO 32000-1 §7.9.2.2: U+001B, a
/// language code with an optional country code, U+001B) are not part of
/// the text; an escape character without a closing one is dropped alone.
#[must_use]
pub fn decode(bytes: &[u8]) -> String {
    if let Some(utf16) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = utf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|u| u16::from_be_bytes(*u))
            .collect();
        return String::from_utf16_lossy(&without_language_tags(&units));
    }
    if let Some(utf8) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(utf8).into_owned();
    }
    bytes.iter().map(|&b| pdf_doc_char(b)).collect()
}

/// The UTF-16 code units `units` without each run from one [`ESCAPE`] to
/// the next, and without an [`ESCAPE`] that no other follows.
fn without_language_tags(units: &[u16]) -> Vec<u16> {
    let mut text = Vec::with_capacity(units.len());
    let mut rest = units;
    while let Some(at) = rest.iter().position(|&unit| unit == ESCAPE) {
        text.extend_from_slice(&rest[..at]);
        let after = &rest[at + 1..];
        rest = after
            .iter()
            .position(|&unit| unit == ESCAPE)
            .map_or(after, |end| &after[end + 1..]);
    }
    text.extend_from_slice(rest);
    text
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
    fn a_utf16_language_tag_is_not_text() {
        assert_eq!(decode(b"\xFE\xFF\x00\x1B\x00e\x00n\x00\x1B\x00A"), "A");
        // A language and a country code, between two runs of text.
        assert_eq!(
            decode(b"\xFE\xFF\x00A\x00\x1B\x00e\x00n\x00U\x00S\x00\x1B\x00B"),
            "AB"
        );
        assert_eq!(
            decode(b"\xFE\xFF\x00\x1B\x00e\x00n\x00\x1B\x00A\x00\x1B\x00f\x00r\x00\x1B\x00B"),
            "AB"
        );
    }

    #[test]
    fn an_unterminated_utf16_language_tag_drops_the_escape_only() {
        assert_eq!(decode(b"\xFE\xFF\x00\x1B\x00e\x00n\x00A"), "enA");
        assert_eq!(decode(b"\xFE\xFF\x00A\x00\x1B"), "A");
    }

    #[test]
    fn an_escape_byte_outside_utf16_is_its_character() {
        assert_eq!(decode(b"\x1Ben\x1BA"), "\u{2d9}en\u{2d9}A");
    }

    #[test]
    fn utf8_with_a_byte_order_mark_decodes_as_utf8() {
        assert_eq!(decode(b"\xEF\xBB\xBF\xC3\xA9t\xC3\xA9"), "\u{e9}t\u{e9}");
    }
}
