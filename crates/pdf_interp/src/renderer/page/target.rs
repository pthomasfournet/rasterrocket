//! The paint target of a renderer: the canvas paints land on and the state
//! that says how a colour reaches it.
//!
//! A soft mask's group and a transparency group painted in another space
//! than its parent's are painted on a target of their own: the renderer
//! sets the parent's target aside whole and restores it whole
//! ([`PageRenderer::replace_target`]), so no part of the parent's target
//! leaks into the nested one or is lost on return.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use super::canvas::PageCanvas;
use super::{PageRenderer, SharedInkMap, depth, group_space, ink_map};
use crate::separation::InkSetup;

/// The canvas paints land on, the working space colours convert into, how
/// colours reach an ink canvas, the spot colorants' slots and the
/// transparency group being painted into.
pub(super) struct PaintTarget {
    /// Target pixel buffer.
    pub(super) canvas: PageCanvas,
    /// The working space colours convert into: the page's, sRGB while a
    /// soft-mask group is painted.
    pub(super) space: crate::WorkingSpace,
    /// The settings of an ink canvas: whether overprint is simulated, the
    /// separator of colours not given as ink, and whether the page
    /// finishes as CMYK.  Shared by the renderers of the page's content
    /// (see [`PageRenderer::try_child`]).
    pub(super) ink: InkSetup,
    /// The spot colorants of the page and their channels on an ink canvas.
    /// Shared by the renderers of the page's pattern cells and Type 3
    /// glyphs; a group painted in an ink of its own holds a map of its own.
    pub(super) ink_map: SharedInkMap,
    /// The transparency group being painted into.
    pub(super) group: GroupContext,
}

/// The transparency group being painted into: the page group, or a form's.
#[derive(Clone, Default)]
pub(super) struct GroupContext {
    /// The backdrop under a non-isolated group, consulted by blend modes
    /// applied inside it; `None` for an isolated group and for the page.
    pub(super) backdrop: Option<Arc<depth::CanvasBackdrop>>,
    /// Whether the group is a knockout group, in which each object
    /// composites with the group's initial backdrop (see the `knockout`
    /// module).
    pub(super) knockout: bool,
    /// The gray blending space of a group composited in gray, the space
    /// blend modes inside it blend in; `None` for a group blending in the
    /// components of its canvas.
    pub(super) gray: Option<Rc<group_space::GrayReduction>>,
}

impl PaintTarget {
    /// A target painting `canvas` in `space`, set up as `ink`, its spot
    /// colorants not yet slotted, outside any group but the page's.
    pub(super) fn new(canvas: PageCanvas, space: crate::WorkingSpace, ink: InkSetup) -> Self {
        let ink_map = ink_map::InkMap::new(canvas.kind().depth(), ink.separator.clone());
        Self {
            canvas,
            space,
            ink,
            ink_map: Rc::new(RefCell::new(ink_map)),
            group: GroupContext::default(),
        }
    }
}

impl PageRenderer<'_> {
    /// Paint on `target` from now on, returning the target it replaces.
    pub(super) const fn replace_target(&mut self, target: PaintTarget) -> PaintTarget {
        std::mem::replace(&mut self.target, target)
    }
}
