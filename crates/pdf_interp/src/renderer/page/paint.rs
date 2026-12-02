//! Path painting: colour selection, clipping and the fill and stroke of a
//! path through the raster pipe.

use std::rc::Rc;
use std::sync::Arc;

use color::{Sample as _, SampleDepth};

use raster::{
    eo_fill, fill, fill_area,
    path::PathBuilder,
    pipe::{ChannelMask, GrayBlend, Pattern, PipeSrc, PipeState, TransferSet},
    stroke::{StrokeParams, stroke},
    transparency::Backdrop,
    types::{BlendMode, LineCap, LineJoin},
    xpath::XPath,
};

use super::super::color::{Inks, RasterColor, Srgb};
use super::super::gstate::{Ctm, ctm_transform, invert_affine};
use super::canvas::{CanvasKind, CanvasPattern, CanvasPipe, CanvasSource, with_canvas};
use super::depth::{CanvasBackdrop, CanvasSample};
use super::group_space::GrayReduction;
use super::patterns::{PatternPaint, Tile};
use super::pixel_rect::PixelRect;
use super::{DEVICE_MATRIX, PageRenderer};
use crate::resources::ColorSpace;
use crate::resources::transfer::Transfer;
use crate::separation::Separator;

/// `path` with every point mapped through `m`.  An affine map carries Bézier
/// control points to the control points of the mapped curve, so flags and
/// stroke-adjust hints carry over unchanged.
fn transform_path(path: &raster::path::Path, m: &[f64; 6]) -> raster::path::Path {
    raster::path::Path {
        pts: path
            .pts
            .iter()
            .map(|p| raster::xpath::transform(m, p.x, p.y))
            .collect(),
        ..path.clone()
    }
}

/// The compositing parameters of one paint: its constant alpha and blend
/// mode, the channels it writes, and the backdrop of the enclosing
/// non-isolated group that a paint consults (see
/// [`PageRenderer::paint_backdrop`]).  The pipe borrows them.
pub(super) struct PaintParams {
    /// The constant alpha of the painting operation.
    pub(super) alpha: u8,
    /// The blend mode in effect.
    pub(super) blend_mode: BlendMode,
    /// The channels the paint writes; `None` for all.
    pub(super) overprint: Option<ChannelMask>,
    /// The group backdrop the paint consults, if any.
    pub(super) backdrop: Option<Arc<CanvasBackdrop>>,
    /// The gray blending space the paint's blend mode acts in, if any.
    pub(super) gray: Option<Rc<GrayReduction>>,
}

impl PaintParams {
    /// The pipe of the paint for samples of type `S`, with the identity
    /// transfer.
    pub(super) fn pipe<S: CanvasSample>(&self) -> PipeState<'_, S> {
        self.pipe_with(None)
    }

    /// The pipe of the paint for samples of type `S`, applying the tables
    /// of `transfer` at that depth, if any: the constant alpha widened
    /// exactly, the backdrop of the samples' depth.
    pub(super) fn pipe_with<'a, S: CanvasSample>(
        &'a self,
        transfer: Option<&'a Transfer>,
    ) -> PipeState<'a, S> {
        PipeState {
            blend_mode: self.blend_mode,
            a_input: S::from_u8(self.alpha),
            transfer: transfer.map_or_else(|| TransferSet::identity_rgb(), transfer_set),
            backdrop: self
                .backdrop
                .as_deref()
                .and_then(S::backdrop)
                .map(Backdrop::as_pipe_backdrop),
            overprint: self.overprint,
            gray: self.gray.as_deref().map(|g| g as &dyn GrayBlend<S>),
        }
    }
}

/// The tables of `transfer` as the pipe applies them to a source that
/// is not mapped beforehand: a pattern's colours, a shading and its
/// background.  A solid fill or stroke colour is mapped before painting
/// (see `InterpGState::painted_fill_color`) and paints through the
/// identity.
pub(super) fn transfer_set<S: CanvasSample>(transfer: &Transfer) -> TransferSet<'_, S> {
    let id = S::identity_table();
    TransferSet::new(S::rgb_tables(transfer), id, [id; 4], [id; 8])
}

/// The area scale `√|det|` of the linear part of `m`: the factor by which
/// it scales lengths on average.  `None` for a singular or non-finite `m`,
/// whose inverse [`invert_affine`] does not give.
pub(super) fn area_scale(m: &[f64; 6]) -> Option<f64> {
    invert_affine(m).map(|_| m[0].mul_add(m[3], -(m[1] * m[2])).abs().sqrt())
}

/// The farthest a stroke `line_width` wide reaches past its path in device
/// pixels under `device`: half the width, stretched at most by the matrix's
/// largest singular value (bounded above by the Frobenius norm of its 2×2
/// part), times the miter limit, or √2 for a square cap.  Under a singular
/// matrix the width is taken in device pixels.
pub(super) fn stroke_reach(device: &[f64; 6], line_width: f64, miter_limit: f64) -> f64 {
    let [a, b, c, d, _, _] = *device;
    let stretch = invert_affine(device).map_or(1.0, |_| {
        a.mul_add(a, b.mul_add(b, c.mul_add(c, d * d))).sqrt()
    });
    line_width / 2.0 * stretch * miter_limit.max(std::f64::consts::SQRT_2)
}

impl PageRenderer<'_> {
    // ── Internal helpers ──────────────────────────────────────────────────────

    /// Resolve `sc`/`scn` (or `SC`/`SCN`) component operands against an
    /// already-selected colour space.
    ///
    /// For plain device spaces the raw components ARE the colour, so the
    /// fast [`components_to_color`] path is kept (and stays bit-identical
    /// for RGB/CMYK/Gray).  Parameterised spaces — `Separation`, `DeviceN`,
    /// `ICCBased`, `Indexed`, `Lab` — must run the components through the
    /// space's tint/profile transform (PDF §8.6.6): treating a Separation
    /// tint of `1.0` as a grey of `1.0` paints white and silently drops all
    /// content on spot-colour pages.
    ///
    /// On the canvas of a group of a `CalRGB` or ICC RGB space a colour of
    /// that space paints the complements of its components (see
    /// [`Separator::own_ink`](crate::separation::Separator::own_ink)).
    /// On an ink canvas a `Separation` or `DeviceN` colour is given as its
    /// colorants' tints, each in its own channel (see `InkMap`); on an RGB
    /// canvas it is its sRGB conversion, like every other colour.  An
    /// `Indexed` colour resolves as its palette entry in the base space.
    pub(super) fn color_for_components(&mut self, cs: &ColorSpace, comps: &[f64]) -> RasterColor {
        let doc = self.resources.doc();
        let depth = self.canvas.kind().depth();
        let target = self.colour_target();
        let srgb = |space: &ColorSpace| space.convert_to_srgb(doc, target, comps, depth);
        if let Some(ink) = self.ink.separator.own_ink(doc, cs, comps) {
            return RasterColor::with_ink(srgb(cs), Inks::from_unit(ink), ChannelMask::ALL);
        }
        match cs {
            // In a group's ICC CMYK space a `DeviceCMYK` colour is the
            // process-ink model's colour, separated into the group's ink;
            // in an additive group, its RGB.
            ColorSpace::DeviceCmyk if !self.ink.separator.paints_device_cmyk() => {
                RasterColor::from_srgb(srgb(cs))
            }
            // In an additive group a process colour is its RGB.
            ColorSpace::IccBased { n: 4, .. } if self.ink.separator.separates_process_colours() => {
                RasterColor::from_srgb(srgb(cs))
            }
            ColorSpace::DeviceGray | ColorSpace::DeviceRgb | ColorSpace::DeviceCmyk => {
                components_to_color(comps, self.space)
            }
            // Pattern operands are handled by the pattern dispatch, not here;
            // fall back to the legacy heuristic for any stray component.
            ColorSpace::Pattern { .. } => components_to_color(comps, self.space),
            // A four-component ICC space is a process CMYK space.  On the
            // preview's ink canvas its ink is the process ink printing the
            // profile's colour, with the components' zeros; on a canvas
            // finished as CMYK, the components, converted to the ink of an
            // output profile that is not the space's (see
            // `ColorSpace::process_ink`).
            ColorSpace::IccBased { n: 4, .. } => match comps {
                &[c, m, y, k] => {
                    let rgb = srgb(cs);
                    let cmyk = [c, m, y, k];
                    if !self.ink.separator.reproduces_process_colour() {
                        let Some(link) = self.separator(false).cmyk_link(doc, cs) else {
                            return RasterColor::with_process_inks(rgb, cmyk);
                        };
                        let linked = link.ink(cmyk.map(u16::from_unit));
                        return RasterColor::with_process_ink_of(rgb, cmyk, Inks::process(linked));
                    }
                    let mut map = self.ink_map.borrow_mut();
                    let ink = match self.canvas.kind() {
                        CanvasKind::Ink => Inks::process(map.ink_reproducing(rgb.bytes, cmyk)),
                        CanvasKind::Ink16 => Inks::process(map.ink_reproducing(rgb.wide, cmyk)),
                        CanvasKind::Rgb | CanvasKind::Rgb16 => {
                            return RasterColor::with_process_inks(rgb, cmyk);
                        }
                    };
                    RasterColor::with_process_ink_of(rgb, cmyk, ink)
                }
                _ => RasterColor::from_srgb(srgb(cs)),
            },
            ColorSpace::Separation { .. } | ColorSpace::DeviceN { .. }
                if self.canvas.kind().is_ink() =>
            {
                let separator = self.separator(false);
                let mut map = self.ink_map.borrow_mut();
                let paint = (target, &separator);
                let (ink, paints) = match depth {
                    SampleDepth::Eight => {
                        let (ink, paints) = map.colorant_ink::<u8>(doc, paint, cs, comps);
                        (Inks::of(ink), paints)
                    }
                    SampleDepth::Sixteen => {
                        let (ink, paints) = map.colorant_ink::<u16>(doc, paint, cs, comps);
                        (Inks::of(ink), paints)
                    }
                };
                RasterColor::with_ink(srgb(cs), ink, paints)
            }
            // An indexed colour is its palette entry's colour in the base
            // space.
            ColorSpace::Indexed { .. } => match cs.indexed_base_components(comps) {
                Some((base, entry)) => self.color_for_components(base, &entry),
                None => RasterColor::from_srgb(srgb(cs)),
            },
            _ => RasterColor::from_srgb(srgb(cs)),
        }
    }

    pub(super) fn path_builder(&mut self) -> &mut PathBuilder {
        self.path.get_or_insert_with(PathBuilder::new)
    }

    /// Transform a user-space point to device space using the current CTM.
    /// Applies a y-flip because PDF uses bottom-left origin but bitmaps use top-left.
    pub(super) fn to_device(&self, x: f64, y: f64) -> (f64, f64) {
        let ctm = &self.gstate.current().ctm;
        let (dx, dy) = ctm_transform(ctm, x, y);
        self.page_to_window((dx, f64::from(self.page_height) - dy))
    }

    /// Move a point in the whole page's device space (y down) into the
    /// drawn window (see [`super::view::page_to_window`]).
    pub(super) fn page_to_window(&self, point: (f64, f64)) -> (f64, f64) {
        super::view::page_to_window(self.window_origin, point)
    }

    /// `ctm`, a matrix into the whole page's space, re-based to map into
    /// the drawn window (see [`super::view::window_ctm`]); unchanged when the
    /// renderer draws the whole page.
    pub(super) fn window_ctm(&self, ctm: &Ctm) -> Ctm {
        super::view::window_ctm(ctm, self.window_origin, self.height, self.page_height)
    }

    /// The user-space → device-space matrix: the CTM, re-based to the
    /// window, followed by the y-flip.
    pub(super) fn device_matrix(&self) -> [f64; 6] {
        let m = self.window_ctm(&self.gstate.current().ctm);
        [
            m[0],
            -m[1],
            m[2],
            -m[3],
            m[4],
            f64::from(self.height) - m[5],
        ]
    }

    /// Apply a pending `W`/`W*` clip using the current path, then discard the path.
    ///
    /// Called by `EndPath` (`n`) when no painting follows.
    pub(super) fn apply_pending_clip(&mut self) {
        if let Some(even_odd) = self.pending_clip.take() {
            if let Some(builder) = self.path.take() {
                self.clip_path_into_gstate(&builder.build(), even_odd);
            } else {
                log::debug!("rasterrocket-interp: W/W* with no current path — clip unchanged");
            }
        }
    }

    /// Apply a pending `W`/`W*` clip using an already-built path.
    ///
    /// The path a painting operator has painted becomes the clip of the
    /// operations that follow it, not of its own paint (ISO 32000-1 §8.5.4).
    pub(super) fn apply_pending_clip_with(&mut self, path: &raster::path::Path) {
        if let Some(even_odd) = self.pending_clip.take() {
            self.clip_path_into_gstate(path, even_odd);
        }
    }

    /// Intersect `path` into the current graphics-state clip region.
    pub(super) fn clip_path_into_gstate(&mut self, path: &raster::path::Path, even_odd: bool) {
        self.trace_clip_path(path, even_odd);
        self.intersect_clip_path(path, even_odd);
    }

    /// [`Self::clip_path_into_gstate`] unrecorded in the paint trace: the
    /// clip of an operation the trace records as a whole.
    pub(super) fn intersect_clip_path(&mut self, path: &raster::path::Path, even_odd: bool) {
        let flatness = self.gstate.current().device_flatness();
        let xpath = XPath::new(path, &DEVICE_MATRIX, flatness, true);
        self.gstate
            .current_mut()
            .clip
            .clip_to_path(&xpath, even_odd);
    }

    /// The backdrop a paint under `blend_mode` writing the channels
    /// `overprint` consults: the enclosing non-isolated group's, unless the
    /// mode is `Normal` and the paint writes every channel.  A `Normal`
    /// paint of every channel does not depend on the backdrop; a masked
    /// paint keeps its unpainted channels relative to it whatever the mode.
    pub(super) fn paint_backdrop(
        &self,
        blend_mode: BlendMode,
        overprint: Option<ChannelMask>,
    ) -> Option<Arc<CanvasBackdrop>> {
        (blend_mode != BlendMode::Normal || overprint.is_some())
            .then(|| self.group.backdrop.clone())
            .flatten()
    }

    /// The parameters of a paint at constant alpha `alpha` under
    /// `blend_mode` that writes the channels `overprint` (`None` for
    /// all) of a colour carried in the channels `carries`, with the
    /// backdrop it consults.
    pub(super) fn paint_params(
        &self,
        alpha: u8,
        blend_mode: BlendMode,
        overprint: Option<ChannelMask>,
        carries: ChannelMask,
    ) -> PaintParams {
        self.record_painted(overprint, carries);
        PaintParams {
            alpha,
            blend_mode,
            overprint,
            backdrop: self.paint_backdrop(blend_mode, overprint),
            gray: (blend_mode != BlendMode::Normal)
                .then(|| self.group.gray.clone())
                .flatten(),
        }
    }

    /// The parameters of a paint of the solid colour `colour` by the
    /// stroking (`stroke`) or non-stroking operation at constant alpha
    /// `alpha` under `blend_mode`: it writes the channels of
    /// [`Self::overprint_mask`].
    pub(super) fn solid_paint(
        &self,
        stroke: bool,
        colour: &RasterColor,
        alpha: u8,
        blend_mode: BlendMode,
    ) -> PaintParams {
        self.paint_params(
            alpha,
            blend_mode,
            self.overprint_mask(stroke, colour),
            colour.carries(),
        )
    }

    /// The channels a paint of the stroking (`stroke`) or non-stroking
    /// operation writes when its source paints the channels `paints`
    /// (ISO 32000-1 §8.6.7): `paints` with overprint set for the operation on an
    /// ink canvas that simulates overprint; otherwise `None`, every
    /// channel — on an RGB canvas, on an ink canvas that does not simulate
    /// overprint, with overprint off, and when `paints` covers every
    /// channel.
    pub(super) fn overprint_channels(
        &self,
        stroke: bool,
        paints: ChannelMask,
    ) -> Option<ChannelMask> {
        if !self.simulates_overprint() {
            return None;
        }
        let gs = self.gstate.current();
        let overprint = if stroke {
            gs.overprint_stroke
        } else {
            gs.overprint_fill
        };
        (overprint && paints != ChannelMask::ALL).then_some(paints)
    }

    /// The channels a paint of the tiling pattern `tile` writes on an ink
    /// canvas that simulates overprint, `None` for every channel: those
    /// its cell's content painted, narrowed at each pixel to those painted
    /// there for a tile that records them.  The cell's own paints carry
    /// their overprint, whatever the overprint state of the paint that
    /// uses the pattern.
    pub(super) fn tile_overprint(&self, tile: &Tile) -> Option<ChannelMask> {
        let paints = tile.paints();
        (self.simulates_overprint() && (paints != ChannelMask::ALL || tile.records_channels()))
            .then_some(paints)
    }

    /// Whether the canvas is of ink and simulates overprint.
    pub(super) const fn simulates_overprint(&self) -> bool {
        self.canvas.kind().is_ink() && self.ink.overprint
    }

    /// The channels a fill or stroke of the solid colour `colour` writes
    /// under the overprint state and mode in effect (see
    /// [`Self::overprint_channels`] and [`RasterColor::paints_with_opm`]).
    pub(super) fn overprint_mask(&self, stroke: bool, colour: &RasterColor) -> Option<ChannelMask> {
        let mode = self.gstate.current().overprint_mode;
        self.overprint_channels(stroke, colour.paints_with_opm(mode))
    }

    pub(super) fn do_fill(&mut self, even_odd: bool) {
        self.paint_current_path(Some(even_odd), false, |r, path| {
            r.fill_path(path, even_odd);
        });
    }

    pub(super) fn do_stroke(&mut self) {
        self.paint_current_path(None, true, Self::stroke_path);
    }

    pub(super) fn do_fill_then_stroke(&mut self, even_odd: bool) {
        self.paint_current_path(Some(even_odd), true, |r, path| {
            r.fill_and_stroke(path, even_odd);
        });
    }

    /// End the current path with a painting operator: `paint` draws it,
    /// then a pending `W`/`W*` intersects it into the clip, so the paint
    /// is not clipped by the path it consumes (ISO 32000-1 §8.5.4).  The
    /// trace records the paint as filled under the even-odd rule
    /// `fill` (`None` when unfilled) and stroked when `stroke`.  Without
    /// a current path nothing is painted and the pending clip is dropped.
    fn paint_current_path(
        &mut self,
        fill: Option<bool>,
        stroke: bool,
        paint: impl FnOnce(&mut Self, &raster::path::Path),
    ) {
        let Some(builder) = self.path.take() else {
            self.pending_clip = None;
            return;
        };
        let path = builder.build();
        self.trace_path_paint(&path, fill, stroke);
        paint(self, &path);
        self.apply_pending_clip_with(&path);
    }

    /// Fill `path` using the current fill colour or pattern, as the fill
    /// operators do: an antialiased fill draws a subpath enclosing no area
    /// as a line (see `raster::fill`).
    pub(super) fn fill_path(&mut self, path: &raster::path::Path, even_odd: bool) {
        self.fill_path_with(path, even_odd, true);
    }

    /// Fill the area `path` encloses alone: a subpath enclosing no area
    /// paints nothing.  The fill of a path that is also stroked, or of a
    /// glyph outline.
    pub(super) fn fill_path_area(&mut self, path: &raster::path::Path, even_odd: bool) {
        self.fill_path_with(path, even_odd, false);
    }

    /// [`Self::fill_path`] when `zero_area_lines`, else
    /// [`Self::fill_path_area`].
    fn fill_path_with(&mut self, path: &raster::path::Path, even_odd: bool, zero_area_lines: bool) {
        let rule = FillRule {
            even_odd,
            zero_area_lines,
        };
        // Stroke adjustment is always on: a lone axis-aligned quadrilateral
        // fills whole device pixels.
        if self.gstate.current().fill_paints_nothing() {
            return;
        }
        let hinted = path.with_fill_adjust_hints();
        let path = hinted.as_ref().unwrap_or(path);
        let region = self.paint_region(path.pts.iter().map(|p| (p.x, p.y)), 1.0);
        let alpha = self.gstate.current().fill_alpha;
        self.paint_object(region, alpha, |r| {
            r.fill_within(path, rule, region);
        });
    }

    /// Fill `path`, whose pixels lie within `region`.
    pub(super) fn fill_within(
        &mut self,
        path: &raster::path::Path,
        rule: FillRule,
        region: Option<PixelRect>,
    ) {
        #[cfg(device_pages)]
        if self.device_recording() {
            self.record_device_fill(path, rule);
            return;
        }
        let gs = self.gstate.current();
        let clip = gs.clip.clone_shared();
        let flatness = gs.device_flatness();
        let (fill_alpha, blend_mode) = (gs.fill_alpha, gs.blend_mode);
        let transfer = gs.transfer.clone();

        // Resolve the fill source — pattern or solid colour.  The solid
        // colour is already mapped through the transfer function; a
        // pattern's colours map in the pipe.
        let pat_name = gs.fill_pattern.clone();
        let solid_color = gs.painted_fill_color();
        let extent = self.page_extent(path.pts.iter().map(|p| (p.x, p.y)), 1.0);

        // A pattern colour that does not resolve, or whose object lies
        // outside the clip, paints nothing: the fill colour is not a
        // fallback for it.
        let tiled = match pat_name
            .as_deref()
            .map(|name| region.and_then(|region| self.resolve_pattern(name, region, extent)))
        {
            Some(Some(PatternPaint::Shading(pattern))) => {
                self.paint_shading_pattern(&pattern, false, region, |r, pipe, shading| {
                    r.fill_with_shading(path, rule, clip, pipe, flatness, shading);
                });
                return;
            }
            Some(Some(PatternPaint::Tiled(tiled))) => Some(tiled),
            Some(None) => return,
            None => None,
        };
        // A tiling pattern writes the channels its cell's content painted;
        // a solid colour the channels of its space under the overprint
        // state in effect.
        let paint = tiled.as_ref().map_or_else(
            || self.solid_paint(false, &solid_color, fill_alpha, blend_mode),
            |tile| {
                self.paint_params(
                    fill_alpha,
                    blend_mode,
                    self.tile_overprint(tile),
                    tile.carries(),
                )
            },
        );
        let separator = self.fill_separator();
        let source = PaintSource::new(
            self.canvas.kind(),
            tiled.as_ref(),
            &solid_color,
            (transfer.as_deref(), &separator),
        );
        let pipe = source.pipe(&paint);
        let source = source.source();

        let antialias = self.vector_antialias;
        with_canvas!(&mut self.canvas, |b| {
            let pipe = pipe.at();
            source.paint(b, |b, src| {
                fill_device_path(b, &clip, path, &pipe, src, flatness, antialias, rule);
            });
        });
    }

    /// Stroke `path` with the current line width, widened to at least one
    /// device pixel.
    pub(super) fn stroke_path(&mut self, path: &raster::path::Path) {
        let line_width = self.min_stroke_width();
        self.stroke_path_at(path, line_width);
    }

    /// Stroke a text outline (render modes 1, 2, 5, 6) with the current line
    /// width as given: the outline's own fill carries the glyph shape, and a
    /// widened outline stroke thickens every stem.
    pub(super) fn stroke_text_outline(&mut self, path: &raster::path::Path) {
        let line_width = self.gstate.current().line_width;
        self.stroke_path_at(path, line_width);
    }

    pub(super) fn stroke_path_at(&mut self, path: &raster::path::Path, line_width: f64) {
        let region = self.stroke_bounds(path, line_width);
        let alpha = self.gstate.current().stroke_alpha;
        self.paint_object(region, alpha, |r| r.stroke_within(path, line_width, region));
    }

    /// The current line width, raised so the stroke is at least one device
    /// pixel thick, the device thickness being the user width times the
    /// CTM's area scale `√|det|`.  Width 0 keeps its one-pixel hairline;
    /// under a singular CTM the width is already in device pixels.
    pub(super) fn min_stroke_width(&self) -> f64 {
        let line_width = self.gstate.current().line_width;
        if line_width <= 0.0 {
            return line_width;
        }
        let scale = area_scale(&self.device_matrix()).unwrap_or(1.0);
        line_width.max(1.0 / scale)
    }

    /// The pixels a stroke of `path` can touch: the path's bounds grown by
    /// the stroke's reach — half the line width times the miter limit (or
    /// √2, for a square cap), in device pixels — within the clip.  Under a
    /// singular CTM the stroker works in device space with the line width
    /// unscaled.
    pub(super) fn stroke_bounds(
        &self,
        path: &raster::path::Path,
        line_width: f64,
    ) -> Option<PixelRect> {
        let gs = self.gstate.current();
        let reach = stroke_reach(&self.device_matrix(), line_width, gs.miter_limit);
        self.paint_region(path.pts.iter().map(|p| (p.x, p.y)), reach + 1.0)
    }

    /// The geometry of a stroke of `path`, in device space, `line_width`
    /// wide under the current graphics state.
    ///
    /// PDF §8.4.3.2 / §8.4.3.6: the line width and dash lengths are
    /// user-space distances under the CTM at stroke time.  The path is held
    /// in device space, so it is mapped back through the inverse device
    /// matrix and the stroker transforms the outline it builds; flatness
    /// stays a device-space tolerance.  A singular CTM collapses the path
    /// to a line or point, so it is stroked in device space unchanged.
    ///
    /// The matrix is that of the whole page, whatever window is drawn: the
    /// path is moved from the window to the page before it is mapped back,
    /// and the outline is moved to the window by the shape's integer
    /// shift.  A window's stroke is therefore the whole page's, with the
    /// same rounding at every step, moved by an exact translation (see
    /// [`super::view::page_to_window`]).
    pub(super) fn stroke_shape(&self, path: &raster::path::Path, line_width: f64) -> StrokeShape {
        let gs = self.gstate.current();
        let m = gs.ctm;
        let device = [
            m[0],
            -m[1],
            m[2],
            -m[3],
            m[4],
            f64::from(self.page_height) - m[5],
        ];
        let origin = (
            f64::from(self.window_origin.0),
            f64::from(self.window_origin.1),
        );
        let device_flatness = gs.device_flatness();
        let (path, matrix, shift, flatness) = match (invert_affine(&device), area_scale(&device)) {
            (Some(inv), Some(scale)) => {
                let mut on_page = path.clone();
                for p in &mut on_page.pts {
                    p.x += origin.0;
                    p.y += origin.1;
                }
                (
                    transform_path(&on_page, &inv),
                    device,
                    (-origin.0, -origin.1),
                    device_flatness / scale,
                )
            }
            _ => (path.clone(), DEVICE_MATRIX, (0.0, 0.0), device_flatness),
        };
        StrokeShape {
            path,
            matrix,
            shift,
            device_flatness,
            line_width,
            line_cap: gs.line_cap,
            line_join: gs.line_join,
            miter_limit: gs.miter_limit,
            flatness,
            line_dash: gs.dash.0.clone(),
            line_dash_phase: gs.dash.1,
            vector_antialias: self.vector_antialias,
        }
    }

    /// Stroke `path` `line_width` wide, whose stroke lies within `region`.
    pub(super) fn stroke_within(
        &mut self,
        path: &raster::path::Path,
        line_width: f64,
        region: Option<PixelRect>,
    ) {
        #[cfg(device_pages)]
        if self.device_recording() {
            self.record_device_stroke(path, line_width);
            return;
        }
        let gs = self.gstate.current();
        if gs.stroke_paints_nothing() {
            return;
        }
        let clip = gs.clip.clone_shared();
        let (stroke_alpha, blend_mode) = (gs.stroke_alpha, gs.blend_mode);
        let transfer = gs.transfer.clone();
        let pat_name = gs.stroke_pattern.clone();
        let solid_color = gs.painted_stroke_color();
        let reach = stroke_reach(&self.device_matrix(), line_width, gs.miter_limit);
        let extent = self.page_extent(path.pts.iter().map(|p| (p.x, p.y)), reach + 1.0);
        let shape = self.stroke_shape(path, line_width);
        let (path, matrix, device_flatness) = (&shape.path, &shape.matrix, shape.device_flatness);
        let params = shape.params();

        // Resolve the stroke source — pattern or solid colour.  A pattern
        // colour that does not resolve paints nothing.
        let tiled = match pat_name
            .as_deref()
            .map(|name| region.and_then(|region| self.resolve_pattern(name, region, extent)))
        {
            Some(Some(PatternPaint::Shading(pattern))) => {
                self.paint_shading_pattern(&pattern, true, region, |r, pipe, shading| {
                    r.stroke_with_shading(
                        path,
                        matrix,
                        &params,
                        clip,
                        pipe,
                        device_flatness,
                        shading,
                    );
                });
                return;
            }
            Some(Some(PatternPaint::Tiled(tiled))) => Some(tiled),
            Some(None) => return,
            None => None,
        };
        let paint = tiled.as_ref().map_or_else(
            || self.solid_paint(true, &solid_color, stroke_alpha, blend_mode),
            |tile| {
                self.paint_params(
                    stroke_alpha,
                    blend_mode,
                    self.tile_overprint(tile),
                    tile.carries(),
                )
            },
        );
        let separator = self.stroke_separator();
        let source = PaintSource::new(
            self.canvas.kind(),
            tiled.as_ref(),
            &solid_color,
            (transfer.as_deref(), &separator),
        );
        let pipe = source.pipe(&paint);
        let source = source.source();

        with_canvas!(&mut self.canvas, |b| {
            let pipe = pipe.at();
            source.paint(b, |b, src| {
                stroke(b, &clip, path, &pipe, src, matrix, &params);
            });
        });
    }
}

/// Which points of a path a fill paints.
#[derive(Clone, Copy, Debug)]
pub(super) struct FillRule {
    /// The even-odd rule, else non-zero winding.
    pub(super) even_odd: bool,
    /// Whether a subpath enclosing no area is drawn as a line
    /// (`raster::fill`), else left empty (`raster::fill_area`).
    pub(super) zero_area_lines: bool,
}

/// Fill the device-space `path` on `bitmap` under `rule`.
#[expect(
    clippy::too_many_arguments,
    reason = "the destination, clip, geometry, compositing state and rasterisation options are independent inputs"
)]
pub(super) fn fill_device_path<P: color::Pixel>(
    bitmap: &mut raster::Bitmap<P>,
    clip: &raster::Clip,
    path: &raster::path::Path,
    pipe: &PipeState<'_, P::Sample>,
    src: &PipeSrc<'_, P::Sample>,
    flatness: f64,
    antialias: bool,
    rule: FillRule,
) {
    let m = &DEVICE_MATRIX;
    match (rule.zero_area_lines, rule.even_odd) {
        (true, false) => fill(bitmap, clip, path, pipe, src, m, flatness, antialias),
        (true, true) => eo_fill(bitmap, clip, path, pipe, src, m, flatness, antialias),
        (false, eo) => fill_area(bitmap, clip, path, pipe, src, m, flatness, antialias, eo),
    }
}

/// The geometry of a stroke as the stroker takes it (see
/// [`PageRenderer::stroke_shape`]).
pub(super) struct StrokeShape {
    /// The path, in the space `matrix` followed by `shift` maps to the
    /// device pixels of the drawn window.
    pub(super) path: raster::path::Path,
    /// The map from the path's space to the device pixels the shift is
    /// applied to.
    pub(super) matrix: [f64; 6],
    /// The integer translation that follows `matrix`.
    pub(super) shift: (f64, f64),
    /// The flatness tolerance in device pixels.
    pub(super) device_flatness: f64,
    line_width: f64,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f64,
    /// The flatness tolerance in the path's space.
    flatness: f64,
    line_dash: Vec<f64>,
    line_dash_phase: f64,
    vector_antialias: bool,
}

impl StrokeShape {
    /// The stroker's parameters.
    pub(super) fn params(&self) -> StrokeParams<'_> {
        StrokeParams {
            line_width: self.line_width,
            line_cap: self.line_cap,
            line_join: self.line_join,
            miter_limit: self.miter_limit,
            flatness: self.flatness,
            line_dash: &self.line_dash,
            line_dash_phase: self.line_dash_phase,
            stroke_adjust: false,
            vector_antialias: self.vector_antialias,
            shift: self.shift,
        }
    }
}

/// What a fill or stroke paints, as the canvas takes it: a tiling pattern
/// or a solid colour.
struct PaintSource<'a> {
    /// The tiling pattern, if the paint has one.
    pattern: Option<CanvasPattern<'a>>,
    /// The solid colour.
    solid: &'a RasterColor,
    /// The separator of colours not given as ink.
    separator: &'a Separator,
    /// The transfer function the pipe applies to the pattern's colours.
    pipe_transfer: Option<&'a Transfer>,
}

impl<'a> PaintSource<'a> {
    /// The source of a paint of `tiled`, or else of `solid`, on a canvas of
    /// `kind`.  `solid` is already mapped through the transfer function on
    /// every canvas.  `transfer` applies to the pattern's colours only:
    /// the pipe takes its tables on an RGB canvas, the pattern applies it
    /// before conversion on an ink canvas; a tile of ink maps its ink.
    /// `separator` converts colours not given as ink on an ink canvas.
    fn new(
        kind: CanvasKind,
        tiled: Option<&'a Tile>,
        solid: &'a RasterColor,
        (transfer, separator): (Option<&'a Transfer>, &'a Separator),
    ) -> Self {
        Self {
            pattern: tiled.map(|tile| match tile {
                Tile::Rgb(p) => CanvasPattern::new(kind, p as &dyn Pattern, (transfer, separator)),
                Tile::Rgb16(p) => CanvasPattern::wide(kind, p, (transfer, separator)),
                Tile::Ink { pattern, channels } => {
                    CanvasPattern::ink(pattern, transfer, channels.carries)
                }
                Tile::Ink16 { pattern, channels } => {
                    CanvasPattern::ink16(pattern, transfer, channels.carries)
                }
            }),
            solid,
            separator,
            pipe_transfer: tiled.and_then(|_| CanvasPattern::pipe_transfer(kind, transfer)),
        }
    }

    /// The pipe of `paint` for the source.
    const fn pipe<'p>(&self, paint: &'p PaintParams) -> CanvasPipe<'p>
    where
        'a: 'p,
    {
        CanvasPipe {
            paint,
            transfer: self.pipe_transfer,
        }
    }

    /// The source as a canvas of any depth takes it.
    fn source(&self) -> CanvasSource<'_> {
        self.pattern.as_ref().map_or(
            CanvasSource::Solid(self.solid, self.separator),
            CanvasSource::Pattern,
        )
    }
}

// ── Component → colour helpers ────────────────────────────────────────────────

/// Map a raw component slice to a [`RasterColor`] of the working space
/// `space` by channel count: gray, `DeviceRGB` or `DeviceCMYK`, each of its
/// sRGB meaning.
pub(super) fn components_to_color(comps: &[f64], space: crate::WorkingSpace) -> RasterColor {
    match *comps {
        [g] => RasterColor::gray(g),
        [r, g, b] => RasterColor::from_srgb(Srgb::from_unit([r, g, b]).in_space(space)),
        [c, m, y, k] => RasterColor::with_process_inks(
            Srgb::of_cmyk([c, m, y, k]).in_space(space),
            [c, m, y, k],
        ),
        _ => RasterColor::default(),
    }
}

/// Map a PDF line cap integer (0–2) to [`LineCap`]; defaults to `Butt`.
pub(super) const fn int_to_cap(v: i32) -> LineCap {
    match v {
        1 => LineCap::Round,
        2 => LineCap::Projecting,
        _ => LineCap::Butt,
    }
}

/// Map a PDF line join integer (0–2) to [`LineJoin`]; defaults to `Miter`.
pub(super) const fn int_to_join(v: i32) -> LineJoin {
    match v {
        1 => LineJoin::Round,
        2 => LineJoin::Bevel,
        _ => LineJoin::Miter,
    }
}
