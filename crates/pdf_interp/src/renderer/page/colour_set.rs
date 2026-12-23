//! Setting the fill and stroke colours of the graphics state, and the
//! rendering intent they are converted under.
//!
//! A colour is converted when it is set (see
//! [`PageRenderer::color_for_components`]), under the intent in effect.
//! A colour whose conversion depends on the intent keeps its components,
//! and an intent change that selects another conversion of its space
//! converts it again, so a painting operator always paints its colour as
//! converted under the intent in effect at that operator (PDF §8.6.5.8).
//!
//! On an ink canvas a colour not given as ink is converted to ink by the
//! separator of the paint (see [`PageRenderer::separator`]), which takes
//! in the graphics state.

use std::sync::Arc;

use super::PageRenderer;
use crate::ColourIntent;
use crate::renderer::gstate::{ColourMut, InterpGState};
use crate::resources::ColorSpace;
use crate::resources::black_generation::{DeviceBlack, KSetting};
use crate::separation::Separator;

/// The fill or the stroke colour of a graphics state.
type Select = for<'a> fn(&'a mut InterpGState) -> ColourMut<'a>;

impl PageRenderer<'_> {
    /// `g`, `rg`, `k`: select the device space `device`, or the default
    /// space that replaces it (PDF §8.6.5.6), for fill operations and set
    /// the fill colour to `comps` in that space (PDF §8.6.8).
    pub(super) fn set_fill_device(&mut self, device: ColorSpace, comps: &[f64]) {
        let space = self.stream.resources.device_space(device);
        self.set_fill_colour(space, comps);
    }

    /// `G`, `RG`, `K`: the stroking counterpart of [`Self::set_fill_device`].
    pub(super) fn set_stroke_device(&mut self, device: ColorSpace, comps: &[f64]) {
        let space = self.stream.resources.device_space(device);
        self.set_stroke_colour(space, comps);
    }

    /// Set the fill colour space to `space` and the fill colour to `comps`
    /// in it, clearing any fill pattern.
    pub(super) fn set_fill_colour(&mut self, space: ColorSpace, comps: &[f64]) {
        self.set_colour(InterpGState::fill_mut, space, comps);
    }

    /// The stroking counterpart of [`Self::set_fill_colour`].
    pub(super) fn set_stroke_colour(&mut self, space: ColorSpace, comps: &[f64]) {
        self.set_colour(InterpGState::stroke_mut, space, comps);
    }

    fn set_colour(&mut self, select: Select, space: ColorSpace, comps: &[f64]) {
        let colour = self.color_for_components(&space, comps);
        let components = Some(Arc::from(comps));
        let slot = select(self.gstate.current_mut());
        *slot.colour = colour;
        *slot.pattern = None;
        slot.pattern_components.clear();
        *slot.space = space;
        *slot.components = components;
    }

    /// `ri`, `gs /RI /UseBlackPtComp`: put `intent` into effect.  The fill
    /// and stroke colours whose spaces convert differently under `intent`
    /// than under the intent replaced convert again from their components,
    /// unless a `d1` glyph description has locked them.
    pub(super) fn set_colour_intent(&mut self, intent: ColourIntent) {
        let gs = self.gstate.current_mut();
        let replaced = std::mem::replace(&mut gs.colour_intent, intent);
        if replaced == intent || gs.colour_locked {
            return;
        }
        let doc = self.stream.resources.doc();
        self.reconvert_colours(|space| !space.converts_alike(doc, replaced, intent));
    }

    /// Convert the fill and stroke colours again from their components, in
    /// the spaces `stale` selects, for the canvas and working space now in
    /// effect.  A colour converts into the working space when it is set,
    /// so a change of working space or canvas, or of an intent its space
    /// converts under, leaves it in the space it replaced until converted
    /// again.  A colour set without components (a tint given to a pattern
    /// cell, the initial black) is kept.
    pub(super) fn reconvert_colours(&mut self, stale: impl Fn(&ColorSpace) -> bool) {
        for select in [InterpGState::fill_mut as Select, InterpGState::stroke_mut] {
            let slot = select(self.gstate.current_mut());
            let Some(comps) = slot.components.clone() else {
                continue;
            };
            if !stale(slot.space) {
                continue;
            }
            let space = slot.space.clone();
            let colour = self.color_for_components(&space, &comps);
            *select(self.gstate.current_mut()).colour = colour;
        }
    }

    /// The separator of a paint of a colour not given as ink under the
    /// graphics state's intent (see [`Self::separator_for`]).
    pub(super) fn separator(&self, gray: bool) -> Separator {
        self.separator_for(gray, None)
    }

    /// The separator of a paint of a colour not given as ink: the page's,
    /// under `own`, an image's own intent, else the graphics state's, with
    /// the graphics state's black generation and undercolour removal for a
    /// colour of a non-gray source; a colour of a gray source (`gray`)
    /// takes the device's own functions.
    pub(super) fn separator_for(
        &self,
        gray: bool,
        own: Option<crate::RenderingIntent>,
    ) -> Separator {
        let gs = self.gstate.current();
        let device = DeviceBlack::default();
        let black = if gray { &device } else { &gs.device_black };
        let intent = own.unwrap_or(gs.colour_intent.intent);
        self.target.ink.separator.for_paint(black, intent)
    }

    /// The separator of a paint in the fill colour.
    pub(super) fn fill_separator(&self) -> Separator {
        self.separator(self.gstate.current().fill_color_space.is_gray())
    }

    /// The separator of a paint in the stroke colour.
    pub(super) fn stroke_separator(&self) -> Separator {
        self.separator(self.gstate.current().stroke_color_space.is_gray())
    }

    /// `gs /BG /BG2 /UCR /UCR2`: put the settings given into effect.
    pub(super) fn set_device_black(&mut self, bg: Option<&KSetting>, ucr: Option<&KSetting>) {
        let gs = self.gstate.current_mut();
        gs.device_black = gs.device_black.with(bg, ucr);
    }
}
