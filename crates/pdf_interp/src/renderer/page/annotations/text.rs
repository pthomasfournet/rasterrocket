//! Text in synthesised appearances: the default appearance string `/DA`
//! (ISO 32000-2 §12.7.4.3), the resources it selects a font from, text
//! strings (§7.9.2.2) and rich text strings, their encoding for a simple
//! font, and the layout of lines in a box.

use std::fmt::Write as _;

use pdf::{Dictionary, Document, Object};

use super::content::{n, string, text_or_stream};
use super::rich;
use super::typeset::{Paragraph, Style, name};

/// A default appearance string split into its `Tf` font and size and the
/// remaining operators (the text colour).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DefaultAppearance {
    /// The font resource name; `Helv` when the string has no `Tf`.
    pub font: Vec<u8>,
    /// The font size; 0 asks for automatic sizing.
    pub size: f64,
    /// The operators other than `Tf`, space-separated.
    pub rest: String,
}

impl DefaultAppearance {
    /// Split the default appearance string `da`.
    pub(super) fn parse(da: &[u8]) -> Self {
        let text = String::from_utf8_lossy(da);
        let tokens: Vec<&str> = text.split_ascii_whitespace().collect();
        let Some(tf) = tokens.iter().rposition(|t| *t == "Tf") else {
            return Self {
                font: b"Helv".to_vec(),
                size: 0.0,
                rest: tokens.join(" "),
            };
        };
        let font = tf
            .checked_sub(2)
            .and_then(|i| tokens[i].strip_prefix('/'))
            .map_or_else(|| b"Helv".to_vec(), |f| f.as_bytes().to_vec());
        let size = tf
            .checked_sub(1)
            .and_then(|i| tokens[i].parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .max(0.0);
        let start = tf.saturating_sub(2);
        let rest: Vec<&str> = tokens[..start]
            .iter()
            .chain(&tokens[tf + 1..])
            .copied()
            .collect();
        Self {
            font,
            size,
            rest: rest.join(" "),
        }
    }

    /// Begin a text object in `font` at `size` with these colours.
    pub(super) fn begin_text(&self, s: &mut String, font: &[u8], size: f64) {
        let _ = writeln!(s, "BT {} {} Tf {}", name(font), n(size), self.rest);
    }

    /// The components of the last `g`, `rg` or `k` operator, the colour
    /// text is filled with; `None` when there is none.
    pub(super) fn colour(&self) -> Option<Vec<f64>> {
        let tokens: Vec<&str> = self.rest.split_ascii_whitespace().collect();
        let (i, count) = tokens
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, t)| match *t {
                "g" => Some((i, 1)),
                "rg" => Some((i, 3)),
                "k" => Some((i, 4)),
                _ => None,
            })?;
        tokens[i.checked_sub(count)?..i]
            .iter()
            .map(|t| t.parse::<f64>().ok().filter(|v| v.is_finite()))
            .collect()
    }
}

/// The resource name of the font check marks are drawn in.
pub(super) const CHECK_FONT: &[u8] = b"ZaDb";

/// The resources text is drawn with: `dr`, a copy of the form's default
/// resources, and in its fonts, where it lacks the name, [`CHECK_FONT`] as
/// standard `ZapfDingbats`, each standard face name of
/// [`rich::STANDARD_FONTS`] as its face and each other name of `fonts` as
/// standard Helvetica, these in `WinAnsiEncoding`; and the fallback fonts.
///
/// A name selects one font in every synthesised appearance of a document,
/// whichever names each requests: the font cache identifies the fonts of
/// these resources by name alone.
pub(super) fn resources(doc: &Document, dr: Option<&Dictionary>, fonts: &[&[u8]]) -> Dictionary {
    let mut resources = dr.cloned().unwrap_or_default();
    let mut font_dict = resources
        .get(b"Font")
        .and_then(|o| crate::resources::resolve_dict(doc, o))
        .map_or_default(pdf::DictRef::into_owned);
    let standard = std::iter::once((CHECK_FONT, &b"ZapfDingbats"[..]))
        .chain(rich::STANDARD_FONTS.iter().flatten().copied())
        .chain(
            fonts
                .iter()
                .map(|&name| (name, rich::standard_base_font(name).unwrap_or(b"Helvetica"))),
        );
    for (name, base_font) in standard {
        if font_dict.get(name).is_none() {
            let mut font = Dictionary::new();
            font.set(b"Type", Object::Name(b"Font".to_vec()));
            font.set(b"Subtype", Object::Name(b"Type1".to_vec()));
            font.set(b"BaseFont", Object::Name(base_font.to_vec()));
            if name != CHECK_FONT {
                font.set(b"Encoding", Object::Name(b"WinAnsiEncoding".to_vec()));
            }
            font_dict.set(name, Object::Dictionary(font));
        }
    }
    super::encoder::add_fallback_fonts(&mut font_dict);
    resources.set(b"Font", Object::Dictionary(font_dict));
    resources
}

/// The text of the markup annotation `annot` (§12.5.6.2): `/Contents`,
/// or when it is absent or empty the plain text of the rich text `/RC`, a
/// text string or stream.
pub(super) fn markup_text(doc: &Document, annot: &Dictionary) -> String {
    string(doc, annot.get(b"Contents"))
        .map(|c| pdf::text_string::decode(&c))
        .filter(|t| !t.is_empty())
        .or_else(|| {
            let rc = text_or_stream(doc, annot.get(b"RC"))?;
            Some(plain_text(&pdf::text_string::decode(&rc)))
        })
        .unwrap_or_default()
}

/// The plain text of a rich text string (§12.7.4.3.4), an XHTML fragment:
/// its paragraphs, as [`rich::paragraphs`] reads them, joined by line
/// breaks.
pub(super) fn plain_text(rich: &str) -> String {
    let style = Style {
        font: Vec::new(),
        size: 1.0,
        paint: String::new(),
    };
    let base = rich::Base {
        style: &style,
        quadding: 0,
    };
    rich::paragraphs(rich, None, &base)
        .iter()
        .map(Paragraph::text)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Greatest offset of the `;` of a reference from its `&` that
/// [`decode_entities`] resolves; `&#x10FFFF;` needs 9.
const MAX_SEMICOLON_OFFSET: usize = 10;

/// `s` with the XML character references and the predefined entities
/// resolved; an unknown reference is kept as written.
pub(super) fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let Some(semi) = rest
            .bytes()
            .take(MAX_SEMICOLON_OFFSET + 1)
            .position(|b| b == b';')
        else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let entity = &rest[1..semi];
        let ch = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some('\u{a0}'),
            _ => entity
                .strip_prefix("#x")
                .or_else(|| entity.strip_prefix("#X"))
                .map_or_else(
                    || entity.strip_prefix('#').and_then(|d| d.parse().ok()),
                    |h| u32::from_str_radix(h, 16).ok(),
                )
                .and_then(char::from_u32),
        };
        if let Some(c) = ch {
            out.push(c);
            rest = &rest[semi + 1..];
        } else {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use pdf::Dictionary;

    use super::{DefaultAppearance, plain_text, resources};
    use crate::test_helpers::make_doc_with_object;

    #[test]
    fn a_font_name_selects_one_font_whatever_the_request() {
        let doc = make_doc_with_object(
            "<< /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >> >> >>",
        );
        let dr = doc.get_dictionary((2, 0)).expect("a dictionary");
        let base_font = |res: &Dictionary, name: &[u8]| {
            res.get(b"Font")
                .and_then(pdf::Object::as_dict)
                .and_then(|fonts| fonts.get(name))
                .and_then(pdf::Object::as_dict)
                .and_then(|font| font.get(b"BaseFont"))
                .and_then(pdf::Object::as_name)
                .map(<[u8]>::to_vec)
        };
        let as_text = resources(&doc, Some(&dr), &[b"ZaDb", b"F1", b"Helv"]);
        let plain = resources(&doc, Some(&dr), &[]);
        for res in [&as_text, &plain] {
            assert_eq!(
                base_font(res, b"ZaDb").as_deref(),
                Some(&b"ZapfDingbats"[..])
            );
            assert_eq!(base_font(res, b"F1").as_deref(), Some(&b"Times-Roman"[..]));
        }
        assert_eq!(
            base_font(&as_text, b"Helv").as_deref(),
            Some(&b"Helvetica"[..])
        );
    }

    #[test]
    fn the_default_appearance_splits_into_font_size_and_colours() {
        let da = DefaultAppearance::parse(b"/Helv 14 Tf 0 g");
        assert_eq!(
            (da.font.as_slice(), da.size, da.rest.as_str()),
            (&b"Helv"[..], 14.0, "0 g")
        );
        let da = DefaultAppearance::parse(b"0 0 1 rg /F1 0 Tf");
        assert_eq!(
            (da.font.as_slice(), da.size, da.rest.as_str()),
            (&b"F1"[..], 0.0, "0 0 1 rg")
        );
        let da = DefaultAppearance::parse(b"0 g");
        assert_eq!((da.font.as_slice(), da.size), (&b"Helv"[..], 0.0));
    }

    #[test]
    fn the_text_colour_is_the_last_fill_colour_operator() {
        let colour = |da: &[u8]| DefaultAppearance::parse(da).colour();
        assert_eq!(colour(b"0 0 1 rg /F1 8 Tf"), Some(vec![0.0, 0.0, 1.0]));
        assert_eq!(colour(b"/F1 8 Tf 0.5 g"), Some(vec![0.5]));
        assert_eq!(
            colour(b"1 g 0 0 0 1 k /F 0 Tf"),
            Some(vec![0.0, 0.0, 0.0, 1.0])
        );
        assert_eq!(colour(b"/F1 8 Tf"), None);
        assert_eq!(colour(b"rg"), None);
    }

    #[test]
    fn rich_text_reduces_to_paragraphs_of_plain_text() {
        let rc = "<?xml version=\"1.0\"?><body xmlns=\"http://www.w3.org/1999/xhtml\">\
                  <p dir=\"ltr\">Rich <span style=\"font-weight:bold\">bold</span>\n  \
                  &amp; &#x41;&#66;</p><p>second<br/>third</p></body>";
        assert_eq!(plain_text(rc), "Rich bold & AB\nsecond\nthird");
        assert_eq!(plain_text("plain"), "plain");
    }
}
