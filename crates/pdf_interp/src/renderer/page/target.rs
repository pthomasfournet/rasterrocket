//! The paint target of a renderer: the canvas paints land on and the state
//! that says how a colour reaches it.
//!
//! A soft mask's group and a transparency group painted in another space
//! than its parent's are painted on a target of their own: the renderer
//! sets the parent's target aside whole and restores it whole
//! ([`PageRenderer::replace_target`]), so no part of the parent's target
//! leaks into the nested one or is lost on return.

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use color::Pixel;
use raster::Bitmap;
use raster::transparency::Backdrop;

use super::canvas::{PageCanvas, with_canvas};
use super::depth::{CanvasBackdrop, CanvasSample};
use super::{PageRenderer, SharedInkMap, group_space, ink_map};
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
    /// and overprinting paints applied inside it and by the groups opened
    /// in it; `None` for an isolated group and for the page.
    pub(super) backdrop: Option<Rc<LazyBackdrop>>,
    /// Whether the group is a knockout group, in which each object
    /// composites with the group's initial backdrop (see the `knockout`
    /// module).
    pub(super) knockout: bool,
    /// The gray blending space of a group composited in gray, the space
    /// blend modes inside it blend in; `None` for a group blending in the
    /// components of its canvas.
    pub(super) gray: Option<Rc<group_space::GrayReduction>>,
}

/// The backdrop of a non-isolated group, copied when it is first read.
///
/// The backdrop is the parent's pixels under the group's region composited
/// over the parent's own backdrop ([`Backdrop::copy`]).  Neither changes
/// while the group is open: the parent is painted again only once the group
/// is composited onto it.  A pending backdrop holds the parent's canvas for
/// that time, and its first read copies the backdrop from it, which equals
/// the copy made when the group was opened; a group whose content reads no
/// backdrop copies none.
pub(super) struct LazyBackdrop {
    /// The backdrop, once copied.
    made: OnceCell<Arc<CanvasBackdrop>>,
    /// The parent's canvas and what else the copy needs, until the parent
    /// is given back by [`Self::release`].
    pending: RefCell<Option<PendingBackdrop>>,
}

/// What a [`LazyBackdrop`] is copied from.
struct PendingBackdrop {
    /// The canvas the group was opened over.
    parent: PageCanvas,
    /// The parent's own backdrop, when the parent is a non-isolated group.
    under: Option<Rc<LazyBackdrop>>,
    /// The group's region as half-open pixel ranges `(x0, y0, x1, y1)`.
    region: (u32, u32, u32, u32),
}

impl LazyBackdrop {
    /// The backdrop `backdrop`, already made.
    pub(super) fn made(backdrop: CanvasBackdrop) -> Self {
        Self {
            made: OnceCell::from(Arc::new(backdrop)),
            pending: RefCell::new(None),
        }
    }

    /// The backdrop of a group of `region` opened over `parent`, whose own
    /// backdrop is `under`, copied when first read.  The parent's canvas
    /// is held until [`Self::release`] gives it back.
    pub(super) const fn pending(
        parent: PageCanvas,
        under: Option<Rc<Self>>,
        region: (u32, u32, u32, u32),
    ) -> Self {
        Self {
            made: OnceCell::new(),
            pending: RefCell::new(Some(PendingBackdrop {
                parent,
                under,
                region,
            })),
        }
    }

    /// The backdrop, copied from the parent on the first call.
    ///
    /// # Panics
    ///
    /// Panics if the backdrop is first read after the parent was given
    /// back.
    pub(super) fn get(&self) -> Arc<CanvasBackdrop> {
        Arc::clone(self.made.get_or_init(|| {
            let pending = self.pending.borrow();
            let pending = pending
                .as_ref()
                .expect("a group's backdrop is read while the group is open");
            let under = pending.under.as_ref().map(|u| u.get());
            let under = under.as_deref();
            Arc::new(with_canvas!(&pending.parent, |b| copy_backdrop(
                b,
                under,
                pending.region
            )))
        }))
    }

    /// Give back the parent's canvas of a pending backdrop; `None` for a
    /// backdrop made when the group was opened.
    pub(super) fn release(&self) -> Option<PageCanvas> {
        self.pending.borrow_mut().take().map(|p| p.parent)
    }
}

/// The backdrop of `region` of `parent` over `under` (see
/// [`Backdrop::copy`]), at the depth of `parent`.
fn copy_backdrop<P: Pixel>(
    parent: &Bitmap<P>,
    under: Option<&CanvasBackdrop>,
    region: (u32, u32, u32, u32),
) -> CanvasBackdrop
where
    P::Sample: CanvasSample,
{
    let under = under.and_then(P::Sample::backdrop);
    P::Sample::into_backdrop(Backdrop::copy(parent, under, region))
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

#[cfg(test)]
mod tests {
    use super::*;
    use color::Rgb8;

    /// A 4 × 1 RGB canvas with an alpha plane, pixel `x` of colour
    /// `[10·x + base, 100, 200]` and alpha `alpha[x]`.
    fn canvas(base: u8, alpha: [u8; 4]) -> Bitmap<Rgb8> {
        let mut b: Bitmap<Rgb8> = Bitmap::new(4, 1, 1, true);
        for (px, x) in b
            .row_bytes_mut(0)
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(0u8..)
        {
            *px = [10 * x + base, 100, 200];
        }
        b.alpha_plane_mut()
            .expect("alpha plane")
            .copy_from_slice(&alpha);
        b
    }

    /// The colour and alpha of every pixel of `backdrop` on row 0.
    fn pixels(backdrop: &CanvasBackdrop) -> Vec<(Vec<u8>, u8)> {
        let CanvasBackdrop::U8(b) = backdrop else {
            panic!("an 8-bit backdrop");
        };
        let b = b.as_pipe_backdrop();
        (0..4)
            .filter_map(|x| b.pixel(x, 0, 3).map(|(c, a)| (c.to_vec(), a)))
            .collect()
    }

    /// A pending backdrop, nested in another, reads as the copies made
    /// when the groups open, and gives its parent's canvas back unchanged.
    #[test]
    fn pending_backdrops_read_as_the_copies_made_at_opening() {
        let page = canvas(0, [255, 255, 128, 0]);
        let outer_content = canvas(5, [0, 255, 64, 255]);
        let region = (0, 0, 4, 1);
        let outer_copy = Backdrop::copy(&page, None, region);
        let inner_copy = Backdrop::copy(&outer_content, Some(&outer_copy), region);

        let outer = Rc::new(LazyBackdrop::pending(
            PageCanvas::Rgb(canvas(0, [255, 255, 128, 0])),
            None,
            region,
        ));
        let inner = LazyBackdrop::pending(
            PageCanvas::Rgb(canvas(5, [0, 255, 64, 255])),
            Some(Rc::clone(&outer)),
            region,
        );
        assert_eq!(
            pixels(&inner.get()),
            pixels(&CanvasBackdrop::U8(inner_copy))
        );
        assert_eq!(
            pixels(&outer.get()),
            pixels(&CanvasBackdrop::U8(outer_copy))
        );
        let Some(PageCanvas::Rgb(back)) = inner.release() else {
            panic!("the parent's canvas comes back");
        };
        assert_eq!(back.data(), outer_content.data());
        assert_eq!(back.alpha_plane(), outer_content.alpha_plane());
        assert!(inner.release().is_none(), "given back once");
    }

    /// A backdrop nothing reads is never copied.
    #[test]
    fn an_unread_backdrop_is_not_copied() {
        let backdrop =
            LazyBackdrop::pending(PageCanvas::Rgb(canvas(0, [255; 4])), None, (0, 0, 4, 1));
        assert!(backdrop.release().is_some());
        assert!(backdrop.made.get().is_none());
    }
}
