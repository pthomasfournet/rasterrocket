//! The page group (ISO 32000-2 §11.4.7).
//!
//! A page's content is a transparency group that is composited onto the
//! output medium once it is complete, so a blend mode applied to an object
//! on the page sees only what the page has painted under the object, not
//! the medium.  The page group is therefore an isolated group whose result
//! composites over white; its `/Group` entry may also make it a knockout
//! group.
//!
//! Painting the page as a group costs an alpha plane and a final composite
//! over white.  Where no object can blend, compositing straight onto an
//! opaque white page gives the same pixels, so a page is painted as a group
//! only when it is a knockout group or when a blend mode other than `Normal`
//! is reachable from its resources: through its `ExtGState`s, its form
//! `XObject`s' and Type 3 fonts' resources, its patterns, and the appearance
//! streams of its annotations.
//!
//! The same walk finds the pages that set overprint, which are painted into
//! a separable-ink buffer when overprint is simulated.

use std::collections::HashMap;

use pdf::{DictRef, Dictionary, Document, Object, ObjectId};
use raster::types::BlendMode;

use crate::renderer::page::MAX_FORM_DEPTH;
use crate::resources::{
    DictView, GroupSpace, TransparencyGroupParams, parse_blend_mode, resolve_array, resolve_dict,
};

/// The page group of `page_id` when the page is to be painted as a group.
///
/// Its `/Group` attributes, with `isolated` set and the space it declares
/// (the canvas it is painted on is chosen from [`page_group_space`]), when
/// the page is a knockout
/// group or a blend mode other than `Normal` is reachable from its resources
/// or annotations; `None` when painting onto opaque white gives the same
/// result.
#[must_use]
pub fn page_group(doc: &Document, page_id: ObjectId) -> Option<TransparencyGroupParams> {
    let page = doc.get_dictionary(page_id).ok()?;
    let group = crate::resources::read_transparency_group(doc, &page).unwrap_or_default();
    let blends = group.knockout || page_reaches(doc, page_id, &page, true, &sets_blend_mode);
    blends.then_some(TransparencyGroupParams {
        isolated: true,
        ..group
    })
}

/// The page group of `page_id` for a render that keeps the page's alpha:
/// isolated, and a knockout group and of a space when the page's `/Group`
/// says so; see
/// [`PageRenderer::try_finish_transparent`].
///
/// This is [`page_group`] whenever that is `Some`, read without its walk
/// over the page's resources: the walk decides only whether the page is a
/// group, and here it always is.
///
/// [`PageRenderer::try_finish_transparent`]: crate::renderer::PageRenderer::try_finish_transparent
#[must_use]
pub fn transparent_page_group(doc: &Document, page_id: ObjectId) -> TransparencyGroupParams {
    let group = doc
        .get_dictionary(page_id)
        .ok()
        .and_then(|page| crate::resources::read_transparency_group(doc, &page))
        .unwrap_or_default();
    TransparencyGroupParams {
        isolated: true,
        ..group
    }
}

/// The colour space of the transparency group of page `page_id`.
///
/// That is its `/Group /CS` (ISO 32000-2 §11.4.7), the space the page
/// composites in.  A device RGB space resolves through the page's `DefaultRGB`.  `None`
/// when the page declares no group space.
#[must_use]
pub fn page_group_space(doc: &Document, page_id: ObjectId) -> Option<GroupSpace> {
    let page = doc.get_dictionary(page_id).ok()?;
    let space = crate::resources::read_transparency_group(doc, &page)?.space?;
    Some(space.with_default_rgb(doc, || {
        crate::resources::PageResources::new(doc, page_id)
            .device_space(crate::resources::ColorSpace::DeviceRgb)
    }))
}

/// Whether some `ExtGState` reachable from the page's resources, or from
/// its annotations' appearance streams when `annotations` (the
/// annotations are drawn), sets stroking or non-stroking overprint.
#[must_use]
pub fn page_uses_overprint(doc: &Document, page_id: ObjectId, annotations: bool) -> bool {
    doc.get_dictionary(page_id)
        .is_ok_and(|page| page_reaches(doc, page_id, &page, annotations, &sets_overprint))
}

/// Whether `pred` holds for an `ExtGState` dictionary reachable from the
/// resources of `page` or, when `annotations`, from the appearance
/// streams of its annotations.
fn page_reaches(
    doc: &Document,
    page_id: ObjectId,
    page: &Dictionary,
    annotations: bool,
    pred: &dyn Fn(DictView<'_>) -> bool,
) -> bool {
    let mut scan = Scan {
        doc,
        visited: HashMap::new(),
    };
    let resources = crate::resources::PageResources::new(doc, page_id).effective_dictionary();
    scan.resources_reach(&resources, 0, pred) || (annotations && scan.annotations_reach(page, pred))
}

/// Whether an `ExtGState` names a blend mode other than `Normal`.
fn sets_blend_mode(gs: DictView<'_>) -> bool {
    parse_blend_mode(gs).is_some_and(|bm| bm != BlendMode::Normal)
}

/// Whether an `ExtGState` turns stroking or non-stroking overprint on.
fn sets_overprint(gs: DictView<'_>) -> bool {
    gs.bool(b"OP") == Some(true) || gs.bool(b"op") == Some(true)
}

/// A walk over resource dictionaries that stops at the first `ExtGState` a
/// predicate accepts.
///
/// The resources of the page are at depth 0, those of a form, pattern or
/// Type 3 font named at depth `d` at depth `d + 1`; resources deeper than
/// [`MAX_FORM_DEPTH`], which the renderer does not execute, are not read.
struct Scan<'a> {
    doc: &'a Document,
    /// The indirect objects already walked, each with the shallowest depth
    /// of its resources so far.  An object is walked again only from a
    /// shallower depth, where more of what it names lies within the bound,
    /// so shared forms are read a bounded number of times and a cycle ends.
    visited: HashMap<ObjectId, u32>,
}

impl Scan<'_> {
    /// Whether `pred` holds for an `ExtGState` of `resources` or of the
    /// resources reachable from it.
    fn resources_reach(
        &mut self,
        resources: &Dictionary,
        depth: u32,
        pred: &dyn Fn(DictView<'_>) -> bool,
    ) -> bool {
        if depth > MAX_FORM_DEPTH {
            return false;
        }
        let sub = |key: &[u8]| resources.get(key).and_then(|o| resolve_dict(self.doc, o));
        if let Some(gstates) = sub(b"ExtGState")
            && gstates.iter().any(|(_, o)| {
                resolve_dict(self.doc, o).is_some_and(|gs| pred(DictView::new(self.doc, &gs)))
            })
        {
            return true;
        }
        if let Some(xobjects) = sub(b"XObject")
            && xobjects
                .iter()
                .any(|(_, o)| self.stream_resources_reach(o, depth, pred))
        {
            return true;
        }
        if let Some(patterns) = sub(b"Pattern")
            && patterns
                .iter()
                .any(|(_, o)| self.pattern_reaches(o, depth, pred))
        {
            return true;
        }
        sub(b"Font").is_some_and(|fonts| {
            fonts.iter().any(|(_, o)| {
                self.visit(o, depth + 1).is_some_and(|font| {
                    font.get(b"Resources")
                        .and_then(|r| resolve_dict(self.doc, r))
                        .is_some_and(|r| self.resources_reach(&r, depth + 1, pred))
                })
            })
        })
    }

    /// Whether the resources of the form `XObject` or appearance stream
    /// `obj`, named by resources at `depth`, reach an `ExtGState` accepted
    /// by `pred`.
    fn stream_resources_reach(
        &mut self,
        obj: &Object,
        depth: u32,
        pred: &dyn Fn(DictView<'_>) -> bool,
    ) -> bool {
        self.visit(obj, depth + 1)
            .filter(|dict| !DictView::new(self.doc, dict).name_is(b"Subtype", b"Image"))
            .is_some_and(|dict| {
                dict.get(b"Resources")
                    .and_then(|r| resolve_dict(self.doc, r))
                    .is_some_and(|r| self.resources_reach(&r, depth + 1, pred))
            })
    }

    /// Whether the pattern `obj`, named by resources at `depth`, reaches an
    /// `ExtGState` accepted by `pred`: a shading pattern through its
    /// `ExtGState`, a tiling pattern through its resources.
    fn pattern_reaches(
        &mut self,
        obj: &Object,
        depth: u32,
        pred: &dyn Fn(DictView<'_>) -> bool,
    ) -> bool {
        let Some(pattern) = self.visit(obj, depth + 1) else {
            return false;
        };
        if let Some(gs) = pattern
            .get(b"ExtGState")
            .and_then(|o| resolve_dict(self.doc, o))
            && pred(DictView::new(self.doc, &gs))
        {
            return true;
        }
        pattern
            .get(b"Resources")
            .and_then(|r| resolve_dict(self.doc, r))
            .is_some_and(|r| self.resources_reach(&r, depth + 1, pred))
    }

    /// Whether an appearance stream of an annotation of `page` reaches an
    /// `ExtGState` accepted by `pred`.
    fn annotations_reach(
        &mut self,
        page: &Dictionary,
        pred: &dyn Fn(DictView<'_>) -> bool,
    ) -> bool {
        resolve_array(self.doc, page.get(b"Annots"))
            .iter()
            .any(|annot| {
                let Some(normal) = resolve_dict(self.doc, annot)
                    .and_then(|a| resolve_dict(self.doc, a.get(b"AP")?)?.get(b"N").cloned())
                else {
                    return false;
                };
                match &normal {
                    Object::Reference(_) => {
                        if self.stream_resources_reach(&normal, 0, pred) {
                            return true;
                        }
                        // A dictionary of appearance states.
                        resolve_dict(self.doc, &normal).is_some_and(|states| {
                            states
                                .iter()
                                .any(|(_, s)| self.stream_resources_reach(s, 0, pred))
                        })
                    }
                    Object::Dictionary(states) => states
                        .iter()
                        .any(|(_, s)| self.stream_resources_reach(s, 0, pred)),
                    _ => false,
                }
            })
    }

    /// The dictionary of `obj` — a stream's or a plain one — whose
    /// resources lie at `depth`, unless the indirect object was already met
    /// with its resources at `depth` or shallower; `None` then, or when it
    /// is not a dictionary.
    fn visit<'o>(&mut self, obj: &'o Object, depth: u32) -> Option<DictRef<'o>> {
        if let Object::Reference(id) = obj {
            let seen = self.visited.entry(*id).or_insert(u32::MAX);
            if *seen <= depth {
                return None;
            }
            *seen = depth;
        }
        crate::resources::resolve_stream_dict(self.doc, obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::make_doc_with_objects;

    /// Page `(4, 0)` with resources `resources` and page entries `extra`.
    fn doc_with(resources: &str, extra: &str, objects: &[(u32, String)]) -> Document {
        let mut all = vec![(
            4,
            format!("<< /Type /Page /Resources << {resources} >> {extra} >>"),
        )];
        all.extend(objects.iter().cloned());
        make_doc_with_objects(&all)
    }

    #[test]
    fn page_uses_overprint_finds_nested_form() {
        let doc = doc_with(
            "/XObject << /F 5 0 R >>",
            "",
            &[(
                5,
                "<< /Type /XObject /Subtype /Form /Resources << /ExtGState << /O << /op true >> >> >> \
                 /Length 0 >>\nstream\n\nendstream"
                    .to_owned(),
            )],
        );
        assert!(page_uses_overprint(&doc, (4, 0), true));
        let doc = doc_with("/ExtGState << /O << /OP false /op false >> >>", "", &[]);
        assert!(!page_uses_overprint(&doc, (4, 0), true));
        let doc = doc_with("/ExtGState << /O << /OP true >> >>", "", &[]);
        assert!(page_uses_overprint(&doc, (4, 0), true), "page resources");
    }

    /// A form whose resources are `resources`, as an object body.
    fn form(resources: &str) -> String {
        format!(
            "<< /Type /XObject /Subtype /Form /Resources << {resources} >> \
             /Length 0 >>\nstream\n\nendstream"
        )
    }

    /// Forms `first`, `first + 1`, … `first + n - 1`, each naming the next
    /// as `/N`; the last names `last` instead.
    fn form_chain(first: u32, n: u32, last: &str) -> Vec<(u32, String)> {
        (first..first + n)
            .map(|id| {
                let next = if id + 1 == first + n {
                    last.to_owned()
                } else {
                    format!("/XObject << /N {} 0 R >>", id + 1)
                };
                (id, form(&next))
            })
            .collect()
    }

    /// The scan follows forms as deep as the renderer executes them, and
    /// no deeper.
    #[test]
    fn page_uses_overprint_follows_forms_to_the_render_depth() {
        let op = "/ExtGState << /O << /OP true >> >>";
        let deep = |n| doc_with("/XObject << /F 5 0 R >>", "", &form_chain(5, n, op));
        assert!(page_uses_overprint(&deep(MAX_FORM_DEPTH), (4, 0), true));
        assert!(!page_uses_overprint(
            &deep(MAX_FORM_DEPTH + 1),
            (4, 0),
            true
        ));
    }

    /// A tiling pattern first met beyond the depth bound, through the
    /// page's forms, is still walked when the page names it directly: the
    /// page's patterns are scanned after its forms.
    #[test]
    fn a_pattern_met_too_deep_first_is_walked_from_a_shallower_path() {
        let pattern = 5 + MAX_FORM_DEPTH;
        let mut objects = form_chain(
            5,
            MAX_FORM_DEPTH,
            &format!("/Pattern << /P {pattern} 0 R >>"),
        );
        objects.push((
            pattern,
            "<< /PatternType 1 /Resources << /ExtGState << /O << /op true >> >> >> \
             /Length 0 >>\nstream\n\nendstream"
                .to_owned(),
        ));
        let doc = doc_with(
            &format!("/XObject << /A 5 0 R >> /Pattern << /P {pattern} 0 R >>"),
            "",
            &objects,
        );
        assert!(page_uses_overprint(&doc, (4, 0), true));
    }

    #[test]
    fn page_uses_overprint_finds_pattern_and_appearance_stream() {
        let doc = doc_with(
            "/Pattern << /P << /PatternType 2 /ExtGState << /OP true >> >> >>",
            "",
            &[],
        );
        assert!(page_uses_overprint(&doc, (4, 0), true), "shading pattern");
        let doc = doc_with(
            "",
            "/Annots [<< /Subtype /Square /AP << /N 5 0 R >> >>]",
            &[(
                5,
                "<< /Type /XObject /Subtype /Form /Resources << /ExtGState << /S << /op true >> >> >> \
                 /Length 0 >>\nstream\n\nendstream"
                    .to_owned(),
            )],
        );
        assert!(page_uses_overprint(&doc, (4, 0), true), "appearance stream");
        assert!(
            !page_uses_overprint(&doc, (4, 0), false),
            "annotations not drawn"
        );
        assert!(page_group(&doc, (4, 0)).is_none(), "not a blend");
    }

    #[test]
    fn a_page_without_blend_modes_has_no_group() {
        let doc = doc_with("/ExtGState << /A << /ca 0.5 /BM /Normal >> >>", "", &[]);
        assert_eq!(page_group(&doc, (4, 0)), None);
        let doc = doc_with("", "/Group << /S /Transparency /I true >>", &[]);
        assert_eq!(
            page_group(&doc, (4, 0)),
            None,
            "isolation alone changes nothing"
        );
    }

    #[test]
    fn a_blend_mode_in_the_page_resources_makes_an_isolated_group() {
        let doc = doc_with("/ExtGState << /M << /BM /Multiply >> >>", "", &[]);
        assert_eq!(
            page_group(&doc, (4, 0)),
            Some(TransparencyGroupParams {
                isolated: true,
                knockout: false,
                space: None,
            })
        );
    }

    #[test]
    fn a_knockout_page_group_is_kept() {
        let doc = doc_with("", "/Group << /S /Transparency /K true >>", &[]);
        assert_eq!(
            page_group(&doc, (4, 0)),
            Some(TransparencyGroupParams {
                isolated: true,
                knockout: true,
                space: None,
            })
        );
    }

    #[test]
    fn the_transparent_page_group_is_isolated_and_knocks_out_as_the_page_says() {
        for (resources, page_extra) in [
            ("", ""),
            ("/ExtGState << /M << /BM /Multiply >> >>", ""),
            ("", "/Group << /S /Transparency /K true >>"),
            ("", "/Group << /S /Transparency /K false >>"),
        ] {
            let doc = doc_with(resources, page_extra, &[]);
            let want = page_group(&doc, (4, 0)).unwrap_or(TransparencyGroupParams {
                isolated: true,
                knockout: false,
                space: None,
            });
            assert_eq!(
                transparent_page_group(&doc, (4, 0)),
                want,
                "{resources} {page_extra}"
            );
        }
    }

    #[test]
    fn a_blend_mode_is_found_through_a_form_and_its_nested_form() {
        let doc = doc_with(
            "/XObject << /F 5 0 R >>",
            "",
            &[
                (
                    5,
                    "<< /Type /XObject /Subtype /Form /Resources << /XObject << /G 6 0 R >> >> \
                     /Length 0 >>\nstream\n\nendstream"
                        .to_owned(),
                ),
                (
                    6,
                    "<< /Type /XObject /Subtype /Form /Resources << /ExtGState << /S << /BM /Screen >> >> >> \
                     /Length 0 >>\nstream\n\nendstream"
                        .to_owned(),
                ),
            ],
        );
        assert!(page_group(&doc, (4, 0)).is_some());
    }

    #[test]
    fn a_cycle_of_forms_without_blend_modes_ends() {
        let doc = doc_with(
            "/XObject << /F 5 0 R >>",
            "",
            &[(
                5,
                "<< /Type /XObject /Subtype /Form /Resources << /XObject << /F 5 0 R >> >> \
                 /Length 0 >>\nstream\n\nendstream"
                    .to_owned(),
            )],
        );
        assert_eq!(page_group(&doc, (4, 0)), None);
    }

    #[test]
    fn a_blend_mode_is_found_in_a_shading_pattern_and_an_appearance_stream() {
        let doc = doc_with(
            "/Pattern << /P << /PatternType 2 /ExtGState << /BM /Darken >> >> >>",
            "",
            &[],
        );
        assert!(page_group(&doc, (4, 0)).is_some(), "shading pattern");
        let doc = doc_with(
            "",
            "/Annots [<< /Subtype /Square /AP << /N 5 0 R >> >>]",
            &[(
                5,
                "<< /Type /XObject /Subtype /Form /Resources << /ExtGState << /S << /BM /Screen >> >> >> \
                 /Length 0 >>\nstream\n\nendstream"
                    .to_owned(),
            )],
        );
        assert!(page_group(&doc, (4, 0)).is_some(), "appearance stream");
    }

    /// A page whose own `/Resources` has no `ExtGState` takes its parent's
    /// for the walk as the renderer takes it: the blend mode and the
    /// overprint that its content can set from there are found.
    #[test]
    fn the_walk_inherits_each_resource_category_as_the_renderer_does() {
        let doc = make_doc_with_objects(&[
            (
                4,
                "<< /Type /Page /Parent 5 0 R /Resources << /Font << >> >> >>".to_owned(),
            ),
            (
                5,
                "<< /Type /Pages /Kids [4 0 R] /Count 1 /Resources << /ExtGState << \
                 /D << /BM /Difference >> /O << /OP true >> >> >> >>"
                    .to_owned(),
            ),
        ]);
        let resources = crate::resources::PageResources::new(&doc, (4, 0));
        assert!(resources.ext_gstate(b"D").is_some(), "the renderer's rule");
        assert!(page_group(&doc, (4, 0)).is_some(), "blend mode");
        assert!(page_uses_overprint(&doc, (4, 0), false), "overprint");
    }
}
