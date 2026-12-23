//! PDF text strings as the writer stores them: the titles of outline
//! entries and the strings of the document information.

use std::io::{self, Write};

/// The hexadecimal digits.
const HEX: &[u8; 16] = b"0123456789ABCDEF";

/// Write `s` as a PDF text string: a literal string with `(`, `)` and `\`
/// escaped when every character is printable ASCII (U+0020 to U+007E),
/// else a hexadecimal string of UTF-16BE after the byte order mark
/// `FE FF`, a character past U+FFFF as its surrogate pair.
pub(super) fn write_text_string(out: &mut impl Write, s: &str) -> io::Result<()> {
    if s.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
        let mut literal = Vec::with_capacity(s.len() + 2);
        literal.push(b'(');
        for b in s.bytes() {
            if matches!(b, b'(' | b')' | b'\\') {
                literal.push(b'\\');
            }
            literal.push(b);
        }
        literal.push(b')');
        out.write_all(&literal)
    } else {
        let mut hex = Vec::with_capacity(s.len() * 4 + 6);
        hex.extend_from_slice(b"<FEFF");
        for unit in s.encode_utf16() {
            for byte in unit.to_be_bytes() {
                hex.push(HEX[usize::from(byte >> 4)]);
                hex.push(HEX[usize::from(byte & 0xF)]);
            }
        }
        hex.push(b'>');
        out.write_all(&hex)
    }
}

#[cfg(test)]
mod tests {
    use super::write_text_string;

    fn written(s: &str) -> String {
        let mut out = Vec::new();
        write_text_string(&mut out, s).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn text_strings_are_ascii_literals_or_utf16_hex() {
        assert_eq!(written("Plain"), "(Plain)");
        assert_eq!(written(""), "()");
        assert_eq!(written(" ~"), "( ~)");
        assert_eq!(written("a(b)c\\"), "(a\\(b\\)c\\\\)");
        assert_eq!(written("Été"), "<FEFF00C9007400E9>");
        assert_eq!(written("𝄞"), "<FEFFD834DD1E>");
        // A line break is not printable ASCII.
        assert_eq!(written("a\nb"), "<FEFF0061000A0062>");
        assert_eq!(written("a\u{7F}"), "<FEFF0061007F>");
    }
}
