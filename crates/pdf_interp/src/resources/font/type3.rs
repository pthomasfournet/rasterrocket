//! Type 3 fonts: glyphs drawn by content streams (PDF §9.6.5).

use std::collections::HashMap;
use std::sync::Arc;

use pdf::{Dictionary, Document, Object, ObjectId};

use super::{
    BaseEncoding, FontDescriptor, PdfFontKind, extract_encoding, extract_widths, width_units,
};
use crate::content::Operator;
use crate::renderer::encodings::glyph_name_for_code;
use crate::resources::DictView;
use crate::resources::font_substitute::SubstituteStyle;

/// Decoded `CharProc` entry for a single Type 3 glyph.
#[derive(Debug, Clone)]
pub struct Type3Glyph {
    /// The glyph's paint procedure, parsed once and shared by every code
    /// whose glyph name selects it.
    pub ops: Arc<[Operator<'static>]>,
}

/// All data extracted from a Type 3 font dictionary.
///
/// Unlike fonts with a font program, Type 3 glyphs are PDF content streams that
/// must be executed by a child renderer.  Each `CharProc` stream begins with a
/// `d0` (coloured) or `d1` (shape-only) operator that declares the glyph
/// advance width.
#[derive(Debug, Clone)]
pub struct Type3Data {
    /// Resolved glyph content keyed by char code (0–255).
    /// Missing entries mean `.notdef`; the caller renders nothing for them.
    pub glyphs: Vec<Option<Type3Glyph>>,
    /// Advance width of every char code in glyph space, from the `Widths`
    /// array; 0 for a code outside `[FirstChar, LastChar]`.  A code without
    /// a `CharProc` advances by its width all the same (PDF §9.4.4).  Real
    /// valued: under a unit `FontMatrix` a width is a fraction of a
    /// text-space unit.
    pub widths: Vec<f64>,
    /// `FontMatrix`, mapping glyph space to text space; the identity when
    /// absent or malformed, the entry being required and without a
    /// default.
    pub font_matrix: [f64; 6],
    /// The font dictionary, when it is an indirect object carrying its own
    /// `/Resources`: the `CharProcs` resolve their named resources there
    /// instead of in the page's (PDF §9.6.5).
    pub resources: Option<ObjectId>,
}

impl Type3Data {
    /// Return the content for `char_code`, if any `CharProc` exists.
    #[must_use]
    pub fn glyph(&self, char_code: u8) -> Option<&Type3Glyph> {
        self.glyphs.get(usize::from(char_code))?.as_ref()
    }

    /// Advance width of `char_code` in glyph space.
    #[must_use]
    pub fn width(&self, char_code: u8) -> f64 {
        self.widths
            .get(usize::from(char_code))
            .copied()
            .unwrap_or(0.0)
    }
}

/// The identity matrix, the `FontMatrix` of a Type 3 font that has none.
const IDENTITY: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// Greatest decompressed size of one `CharProc` stream.
const MAX_CHARPROC_BYTES: usize = 4 << 20;

/// Greatest decompressed size of the `CharProcs` of one font together:
/// 256 glyphs of 256 KiB each, where a glyph is a few kilobytes of path or
/// inline-image operators.
const MAX_CHARPROCS_BYTES: usize = 64 << 20;

/// Greatest size of one `CharProc`'s parsed operators.  An operator of two
/// content bytes holds [`size_of::<Operator>`], so the content limits alone
/// leave the operators some thirty times larger.
const MAX_CHARPROC_OPERATOR_BYTES: usize = 16 << 20;

/// Greatest size of the parsed operators of one font's `CharProcs`
/// together.
const MAX_CHARPROCS_OPERATOR_BYTES: usize = 64 << 20;

/// What the `CharProcs` of one font may still take.
struct Budget {
    /// Decompressed content bytes.
    content: usize,
    /// Bytes of parsed operators.
    operators: usize,
}

/// Extract [`FontDescriptor`] for a Type 3 font.
///
/// Type 3 fonts have no embedded font program — each glyph is a PDF content
/// stream in the `CharProcs` dictionary.  The `Widths` array and `FirstChar`
/// key give the advance widths.  A code's `CharProc` is the one named by
/// `Differences`, else by the base encoding (`/Encoding /WinAnsiEncoding`,
/// `/BaseEncoding`), else by `StandardEncoding` (PDF §9.6.6.1).
pub(super) fn resolve_type3_font(
    doc: &Document,
    dict: &Dictionary,
    id: Option<ObjectId>,
) -> FontDescriptor {
    let (first_char, real_widths) = extract_widths(doc, dict);
    let font_matrix = DictView::new(doc, dict)
        .f64_n::<6>(b"FontMatrix")
        .filter(|m| m.iter().all(|v| v.is_finite()))
        .unwrap_or_else(|| {
            let font = id.map_or_else(|| "(direct)".to_owned(), |(n, g)| format!("({n}, {g})"));
            log::warn!(
                "font/type3: font {font} has no /FontMatrix of six numbers — glyph space taken as \
             text space"
            );
            IDENTITY
        });
    let (differences, base_encoding) = extract_encoding(doc, dict);
    let glyphs = dict
        .get(b"CharProcs")
        .and_then(|o| crate::resources::resolve_dict(doc, o))
        .map_or_else(
            || {
                log::warn!("font/type3: CharProcs dict missing or unresolvable — no glyphs");
                vec![None; 256]
            },
            |charprocs| charproc_glyphs(doc, &charprocs, &differences, base_encoding),
        );

    let code_widths = (0u32..256)
        .map(|code| {
            code.checked_sub(first_char)
                .and_then(|i| real_widths.get(i as usize).copied())
                .unwrap_or(0.0)
        })
        .collect();

    let resources = match (dict.get(b"Resources"), id) {
        (None, _) => None,
        (Some(_), Some(id)) => Some(id),
        (Some(_), None) => {
            log::warn!(
                "font/type3: /Resources of a direct font dictionary cannot be addressed — \
                 CharProcs resolve in the page's resources"
            );
            None
        }
    };

    FontDescriptor {
        kind: PdfFontKind::Other,
        program: None,
        widths: real_widths.iter().copied().map(width_units).collect(),
        first_char,
        // A Type 3 font advances by `Type3Data::widths` alone (PDF §9.6.5).
        missing_width: 0,
        differences,
        // The encoding selected the procedures of `type3.glyphs`; no
        // program resolves the codes again.
        base_encoding: BaseEncoding::Standard,
        cid_encoding: None,
        type3: Some(Type3Data {
            glyphs,
            widths: code_widths,
            font_matrix,
            resources,
        }),
        substitute: SubstituteStyle::default(),
        face_name: None,
        symbolic: false,
    }
}

/// The glyph of each code 0–255 from the `CharProcs` dictionary
/// `charprocs`: the procedure its glyph name selects.  Each distinct
/// procedure is parsed once and shared by every code that names it, and
/// the procedures together decompress to at most [`MAX_CHARPROCS_BYTES`]
/// and parse to at most [`MAX_CHARPROCS_OPERATOR_BYTES`] of operators.
fn charproc_glyphs(
    doc: &Document,
    charprocs: &Dictionary,
    differences: &[Option<Box<str>>; 256],
    base_encoding: BaseEncoding,
) -> Vec<Option<Type3Glyph>> {
    let mut by_name: HashMap<&str, Option<Type3Glyph>> = HashMap::new();
    let mut budget = Budget {
        content: MAX_CHARPROCS_BYTES,
        operators: MAX_CHARPROCS_OPERATOR_BYTES,
    };
    let mut glyphs = Vec::with_capacity(256);
    for code in 0..256 {
        let glyph = glyph_name_for_code(differences, base_encoding, code).and_then(|name| {
            by_name
                .entry(name)
                .or_insert_with(|| {
                    let stream = charprocs.get(name.as_bytes())?;
                    charproc(doc, stream, name, &mut budget)
                })
                .clone()
        });
        glyphs.push(glyph);
    }
    glyphs
}

/// The procedure of glyph `name`, parsed from the stream `obj` (direct or
/// indirect); `None`, logged, when it does not decompress or exceeds
/// [`MAX_CHARPROC_BYTES`], parses to more than
/// [`MAX_CHARPROC_OPERATOR_BYTES`] of operators, or exceeds what is left of
/// the font's `budget`, which it draws down.
fn charproc(doc: &Document, obj: &Object, name: &str, budget: &mut Budget) -> Option<Type3Glyph> {
    let content = match obj {
        Object::Stream(s) => s.decompressed_content(),
        Object::Reference(id) => doc
            .get_object(*id)
            .ok()?
            .as_stream()?
            .decompressed_content(),
        _ => return None,
    };
    let content = content
        .inspect_err(|e| log::warn!("font/type3: CharProc /{name} does not decompress: {e}"))
        .ok()?;
    let limit = MAX_CHARPROC_BYTES.min(budget.content);
    if content.len() > limit {
        log::warn!(
            "font/type3: CharProc /{name} is {} bytes, over the {limit}-byte limit — skipping it",
            content.len()
        );
        return None;
    }
    budget.content -= content.len();
    let limit = MAX_CHARPROC_OPERATOR_BYTES.min(budget.operators);
    let Some((ops, bytes)) =
        crate::content::collect_owned(crate::content::Operators::new(&content), limit)
    else {
        log::warn!(
            "font/type3: CharProc /{name} parses to more than {limit} bytes of operators — skipping it"
        );
        return None;
    };
    budget.operators -= bytes;
    Some(Type3Glyph { ops: ops.into() })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::super::resolve_font;
    use super::super::tests::make_dict;
    use crate::test_helpers::empty_doc;
    use pdf::Object;

    /// Codes whose glyph names select one `CharProc` share one parsed
    /// procedure.
    #[test]
    fn codes_naming_one_charproc_share_its_procedure() {
        let doc = crate::test_helpers::make_doc_with_stream(b"0 0 d0 0 0 1 1 re f", "");
        let mut charprocs = pdf::Dictionary::new();
        charprocs.set(b"g", Object::Reference((2, 0)));
        let encoding = make_dict(&[(
            b"Differences",
            Object::Array(vec![
                Object::Integer(65),
                Object::Name(b"g".to_vec()),
                Object::Name(b"g".to_vec()),
                Object::Name(b"missing".to_vec()),
            ]),
        )]);
        let d = make_dict(&[
            (b"Subtype", Object::Name(b"Type3".to_vec())),
            (b"CharProcs", Object::Dictionary(charprocs)),
            (b"Encoding", Object::Dictionary(encoding)),
        ]);
        let t3 = resolve_font(&doc, &d, None).type3.expect("Type 3 data");
        let (a, b) = (t3.glyph(65).expect("A"), t3.glyph(66).expect("B"));
        assert!(std::sync::Arc::ptr_eq(&a.ops, &b.ops));
        assert!(!a.ops.is_empty());
        assert!(t3.glyph(67).is_none(), "no CharProc of that name");
    }

    /// A Type 3 font whose codes from 65 name the `CharProc` streams
    /// `procs`, in order.
    fn font_of(procs: &[Vec<u8>]) -> super::Type3Data {
        let objects: Vec<(u32, Vec<u8>)> = procs
            .iter()
            .zip(4..)
            .map(|(content, id)| {
                let mut object = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
                object.extend_from_slice(content);
                object.extend_from_slice(b"\nendstream");
                (id, object)
            })
            .collect();
        let doc = crate::test_helpers::make_doc_with_objects(&objects);
        let mut charprocs = pdf::Dictionary::new();
        let mut differences = vec![Object::Integer(65)];
        for (id, _) in &objects {
            let name = format!("g{id}").into_bytes();
            charprocs.set(&name, Object::Reference((*id, 0)));
            differences.push(Object::Name(name));
        }
        let encoding = make_dict(&[(b"Differences", Object::Array(differences))]);
        let d = make_dict(&[
            (b"Subtype", Object::Name(b"Type3".to_vec())),
            (b"CharProcs", Object::Dictionary(charprocs)),
            (b"Encoding", Object::Dictionary(encoding)),
        ]);
        resolve_font(&doc, &d, None).type3.expect("Type 3 data")
    }

    /// Content of `operators` operators of two bytes each.
    fn dense(operators: usize) -> Vec<u8> {
        b"n ".repeat(operators)
    }

    /// A `CharProc` within the content limit whose operators exceed
    /// theirs is skipped; its neighbours are kept.
    #[test]
    fn a_charproc_of_too_many_operators_is_skipped() {
        let one = size_of::<crate::content::Operator<'static>>();
        let over = super::MAX_CHARPROC_OPERATOR_BYTES / one + 1;
        assert!(
            over * 2 <= super::MAX_CHARPROC_BYTES,
            "within the content limit"
        );
        let t3 = font_of(&[dense(over), dense(over - 1), dense(3)]);
        assert!(t3.glyph(65).is_none(), "one operator past the limit");
        assert_eq!(t3.glyph(66).expect("at the limit").ops.len(), over - 1);
        assert_eq!(t3.glyph(67).expect("small").ops.len(), 3);
    }

    /// The operators of a font's `CharProcs` together stay within the
    /// font's limit: the procedure that would pass it is skipped, a
    /// smaller one after it is kept.
    #[test]
    fn a_fonts_charprocs_share_one_operator_limit() {
        let one = size_of::<crate::content::Operator<'static>>();
        // Two operators short of a procedure's limit, so that what the
        // fitting procedures leave holds the small one.
        let each = super::MAX_CHARPROC_OPERATOR_BYTES / one - 2;
        let fit = super::MAX_CHARPROCS_OPERATOR_BYTES / (each * one);
        let mut procs = vec![dense(each); fit + 1];
        procs.push(dense(3));
        let t3 = font_of(&procs);
        for k in 0..fit {
            let code = u8::try_from(65 + k).unwrap();
            assert!(t3.glyph(code).is_some(), "procedure {k} fits");
        }
        let past = u8::try_from(65 + fit).unwrap();
        assert!(t3.glyph(past).is_none(), "past the font's limit");
        assert!(
            t3.glyph(past + 1).is_some(),
            "what is left takes a small one"
        );
    }

    /// The fractional widths of a Type 3 font drawn under a unit
    /// `FontMatrix` keep their value: truncated to integers they would
    /// all be 0, stacking every glyph at one position.
    #[test]
    fn type3_widths_are_real_valued() {
        let doc = empty_doc();
        let d = make_dict(&[
            (b"Subtype", Object::Name(b"Type3".to_vec())),
            (b"FirstChar", Object::Integer(65)),
            (
                b"Widths",
                Object::Array(vec![Object::Real(0.5), Object::Real(0.25)]),
            ),
            (
                b"FontMatrix",
                Object::Array(vec![
                    Object::Integer(1),
                    Object::Integer(0),
                    Object::Integer(0),
                    Object::Integer(1),
                    Object::Integer(0),
                    Object::Integer(0),
                ]),
            ),
        ]);
        let t3 = resolve_font(&doc, &d, None).type3.expect("Type 3 data");
        assert!((t3.width(65) - 0.5).abs() < 1e-6);
        assert!((t3.width(66) - 0.25).abs() < 1e-6);
        assert!(t3.width(67).abs() < f64::EPSILON);
    }

    /// A Type 3 font without a well-formed `FontMatrix` maps glyph space
    /// to text space unscaled.
    #[test]
    fn a_missing_or_malformed_font_matrix_is_the_identity() {
        let doc = empty_doc();
        for matrix in [None, Some(Object::Array(vec![Object::Integer(1)]))] {
            let mut entries = vec![(b"Subtype".as_slice(), Object::Name(b"Type3".to_vec()))];
            entries.extend(matrix.map(|m| (b"FontMatrix".as_slice(), m)));
            let t3 = resolve_font(&doc, &make_dict(&entries), None)
                .type3
                .expect("Type 3 data");
            assert_eq!(t3.font_matrix, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        }
    }
}
