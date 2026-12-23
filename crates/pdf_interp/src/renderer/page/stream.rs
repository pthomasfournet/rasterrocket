//! The stream context of a renderer: what the content stream being executed
//! resolves its names in and how deep it lies.
//!
//! A form `XObject` executes in a context of its own, which the renderer
//! installs whole and replaces whole by the enclosing one when the form
//! ends ([`PageRenderer::replace_stream`]).  The renderer of a tiling cell
//! or Type 3 glyph starts from a context derived from its parent's
//! ([`StreamContext::for_child`]), so nesting is counted per page across
//! renderers.

use pdf::{Document, ObjectId};

use super::PageRenderer;
use super::operators::MarkedContent;
use crate::renderer::gstate::Ctm;
use crate::resources::PageResources;

/// The resources, pattern matrix, nesting and marked content of the content
/// stream being executed.
pub(super) struct StreamContext<'doc> {
    /// Resource accessor for the current page or innermost form.
    pub(super) resources: PageResources<'doc>,
    /// The matrix from the default coordinate space of the content stream
    /// being executed to the device (PDF §8.7.3.1): the page's initial CTM,
    /// a form's CTM once its `Matrix` is applied, or a pattern tile's CTM.
    /// A shading pattern's `Matrix` is concatenated onto it.
    pub(super) pattern_ctm: Ctm,
    /// Current Form `XObject` nesting depth (0 = top-level page).
    pub(super) form_depth: u32,
    /// The form `XObject` streams being executed, outermost first.  A form
    /// already on this stack is not entered again.
    pub(super) active_forms: Vec<ObjectId>,
    /// Current tiling-pattern nesting depth (0 = top-level page).  Spawned
    /// tile renderers carry this incremented; capped at `MAX_PATTERN_DEPTH`
    /// to break self-referential pattern cycles (see `resolve_fill_pattern`).
    pub(super) pattern_depth: u32,
    /// Open marked-content sequences of the content stream being executed.
    /// Each content stream starts with none open (see
    /// [`PageRenderer::execute_content_stream`]).
    pub(super) marked_content: MarkedContent,
}

impl<'doc> StreamContext<'doc> {
    /// The context of a page's own content: the resources of `page_id` in
    /// `doc`, at nesting depth 0, under the pattern matrix `ctm`.
    pub(super) fn page(doc: &'doc Document, page_id: ObjectId, ctm: Ctm) -> Self {
        Self {
            resources: PageResources::new(doc, page_id),
            pattern_ctm: ctm,
            form_depth: 0,
            active_forms: Vec::new(),
            pattern_depth: 0,
            marked_content: MarkedContent::default(),
        }
    }

    /// The context a child renderer starts from: the resources of
    /// `context`, under the pattern matrix `ctm`, at this context's form
    /// and pattern depths with its active forms, no sequence open.
    pub(super) fn for_child(&self, context: ObjectId, ctm: Ctm) -> Self {
        Self {
            resources: PageResources::new(self.resources.doc(), context),
            pattern_ctm: ctm,
            form_depth: self.form_depth,
            active_forms: self.active_forms.clone(),
            pattern_depth: self.pattern_depth,
            marked_content: MarkedContent::default(),
        }
    }

    /// The context of the form `XObject` `form` invoked in this one: its
    /// resources, the pattern matrix `form_ctm`, one form deeper with the
    /// form active, no sequence open.
    pub(super) fn for_form(&self, form: &crate::resources::FormXObject, form_ctm: Ctm) -> Self {
        let mut active_forms = Vec::with_capacity(self.active_forms.len() + 1);
        active_forms.extend_from_slice(&self.active_forms);
        active_forms.push(form.resources_id);
        Self {
            resources: self.resources.for_form(form),
            pattern_ctm: form_ctm,
            form_depth: self.form_depth + 1,
            active_forms,
            pattern_depth: self.pattern_depth,
            marked_content: MarkedContent::default(),
        }
    }
}

impl<'doc> PageRenderer<'doc> {
    /// Execute in `stream` from now on, returning the context it replaces.
    pub(super) const fn replace_stream(
        &mut self,
        stream: StreamContext<'doc>,
    ) -> StreamContext<'doc> {
        std::mem::replace(&mut self.stream, stream)
    }

    /// Run `f` with the names of what it executes resolved in `resources`,
    /// the rest of the stream context unchanged, and the resources in
    /// effect before restored afterwards.
    pub(super) fn with_resources<T>(
        &mut self,
        resources: PageResources<'doc>,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let outer = std::mem::replace(&mut self.stream.resources, resources);
        let out = f(self);
        self.stream.resources = outer;
        out
    }
}
