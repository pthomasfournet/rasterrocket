//! `Do`: image and form `XObjects`, and the transparency groups of forms.

use std::rc::Rc;
use std::sync::Arc;

use raster::pipe::ChannelMask;
use raster::{transparency::GroupParams, types::BlendMode};

use super::super::document_images::{self, ImageKey, Lookup, Outcome};
use super::super::gstate::{ctm_multiply, ctm_transform};
use super::canvas::PageCanvas;
use super::form_memo::{FormKey, KeptForm};
use super::pixel_rect::PixelRect;
use super::target::LazyBackdrop;
use super::{GroupContext, MAX_FORM_DEPTH, PageRenderer};
use crate::content::{Operator, Operators};
use crate::resources::FormXObject;
use crate::resources::image::ImageResolution;

/// Device-pixel extent `(width, height)` of an image drawn under `ctm`: the
/// lengths of the images of its unit x and y vectors, rounded up.  Correct
/// under rotation and skew.  `None` for a degenerate or non-finite matrix.
pub(crate) fn image_draw_size(ctm: &[f64; 6]) -> Option<(u32, u32)> {
    let extent = |dx: f64, dy: f64| {
        let len = dx.hypot(dy).ceil();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "len is finite, at least 1 and at most u32::MAX, checked first"
        )]
        (len.is_finite() && (1.0..=f64::from(u32::MAX)).contains(&len)).then_some(len as u32)
    };
    Some((extent(ctm[0], ctm[1])?, extent(ctm[2], ctm[3])?))
}

#[cfg(test)]
thread_local! {
    /// The image `XObject` decodes the renderers of this thread started.
    pub(super) static IMAGE_DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where a form's operators come from.
#[derive(Clone, Copy)]
pub(super) enum FormContent<'a> {
    /// Parsed from its content, then kept at the key once repeated.
    Stream(FormKey),
    /// Parsed from its content and not kept: a form without a stream of
    /// its own, or one drawn other than by `Do`.
    Unkeyed,
    /// Already parsed.
    Kept(&'a [Operator<'static>]),
}

impl PageRenderer<'_> {
    // ── XObject rendering ─────────────────────────────────────────────────────

    /// Execute a `Do` operator: look up and render the named `XObject`.
    ///
    /// An `XObject` whose `/OC` is hidden is neither decoded nor drawn.
    /// Image `XObjects` are blitted directly.  Form `XObjects` are executed
    /// recursively via [`Self::do_form_xobject`].
    pub(super) fn do_xobject(&mut self, name: &[u8]) {
        if let Some(oc) = self.stream.resources.xobject_optional_content(name)
            && !self.oc_visible(&oc)
        {
            self.trace_hidden(name);
            return;
        }
        // Try Form first (cheap dict lookup, no pixel decoding).
        if let Some((id, own_resources)) = self.stream.resources.form_xobject_entry(name) {
            let key = (
                id,
                (!own_resources)
                    .then(|| self.stream.resources.color_space_source())
                    .flatten(),
            );
            let kept = self.page.memos.form.borrow().get(&key);
            if let Some(kept) = kept {
                self.run_form_xobject(&kept.form, FormContent::Kept(&kept.ops));
                return;
            }
            if let Some(form) = self.stream.resources.form_from_stream_id(id) {
                self.run_form_xobject(&form, FormContent::Stream(key));
                return;
            }
        }
        if self.draw_as_text_layer(name) {
            return;
        }
        self.record_intent(self.stream.resources.xobject_intent(name));
        self.trace_image_xobject(name);
        let draw_size = image_draw_size(&self.gstate.current().ctm);
        let key = self.stream.resources.xobject_id(name).map(|id| ImageKey {
            id,
            context: self.default_spaces_context(),
            depth: self.target.canvas.kind().depth(),
            target: self.painting_target(self.stream.resources.xobject_intent(name)),
            draft: self.jpeg_draft,
        });
        let Some(key) = key else {
            let (resolution, _) = self.decode_image_xobject(name, draw_size);
            self.handle_image_resolution(name, resolution, None, false);
            return;
        };
        // Decode the image only when neither this page nor, for an image
        // other pages draw too, the document holds a decode.
        let memoized = self
            .page
            .memos
            .image
            .borrow()
            .get(key, draw_size, self.keeps_tints());
        if let Some(decoded) = memoized {
            if let Some(reason) = &decoded.partial {
                self.record_partial_image(Some(name), reason.clone());
            }
            self.draw_image_xobject(name, &decoded);
            return;
        }
        let failed = self
            .page
            .memos
            .image
            .borrow()
            .failure(key, draw_size)
            .map(str::to_owned);
        if let Some(reason) = failed {
            self.record_image_failure(Some(name), reason);
            return;
        }
        if self.draw_shared_image(name, key, draw_size) {
            return;
        }
        let (resolution, shareable) = self.decode_image_xobject(name, draw_size);
        self.handle_image_resolution(name, resolution, Some((key, draw_size)), shareable);
    }

    /// Draw the image `XObject` `name` (`key`) at `draw_size` from the
    /// document's shared decodes when it is drawn on another page too,
    /// decoding it there first when no page has; `false` when the page is
    /// to decode it itself.  A page drawing a shared decode records its
    /// partial-decode or failure diagnostic and keeps it in its own memo,
    /// as a decode on the page does.
    fn draw_shared_image(
        &mut self,
        name: &[u8],
        key: ImageKey,
        draw_size: Option<(u32, u32)>,
    ) -> bool {
        let (document, page) = {
            let memo = self.page.memos.image.borrow();
            (Arc::clone(memo.document()), memo.page())
        };
        let Lookup::Shared(cell) = document.lookup(key, page) else {
            return false;
        };
        let mut local = None;
        let (outcome, kept) = document.resolve(key, &cell, || {
            match self.decode_image_xobject(name, draw_size) {
                (resolution, false) => {
                    local = Some(resolution);
                    Outcome::Local
                }
                (ImageResolution::Ok(decoded), true) if !decoded.image.data.is_host() => {
                    local = Some(ImageResolution::Ok(decoded));
                    Outcome::Local
                }
                (ImageResolution::Ok(decoded), true) => Outcome::Image {
                    image: Arc::new(decoded),
                    draw_size,
                },
                (ImageResolution::DecodeFailed(reason), true) => {
                    Outcome::Failed { reason, draw_size }
                }
                (ImageResolution::Absent, true) => Outcome::Absent,
            }
        });
        match outcome {
            Outcome::Image {
                image,
                draw_size: made,
            } if document_images::serves(
                &image,
                key.draft,
                made,
                draw_size,
                self.keeps_tints(),
            ) =>
            {
                if let Some(reason) = &image.partial {
                    self.record_partial_image(Some(name), reason.clone());
                }
                self.page
                    .memos
                    .image
                    .borrow_mut()
                    .insert_shared(key, draw_size, &image, kept);
                self.draw_image_xobject(name, &image);
            }

            Outcome::Local => match local {
                // This page made the decode; the store does not keep it.
                Some(resolution) => {
                    self.handle_image_resolution(name, resolution, Some((key, draw_size)), false);
                }
                None => return false,
            },
            Outcome::Failed {
                reason,
                draw_size: made,
            } if made == draw_size => self.handle_image_resolution(
                name,
                ImageResolution::DecodeFailed(reason),
                Some((key, draw_size)),
                false,
            ),
            // A JPEG 2000 decode at another resolution level, or a failure
            // at another draw size, says nothing of this request.
            Outcome::Image { .. } | Outcome::Failed { .. } => return false,
            Outcome::Absent => {
                self.handle_image_resolution(name, ImageResolution::Absent, None, false);
            }
        }
        true
    }

    /// Decode the image `XObject` `name` for a draw at `draw_size`, and
    /// whether other pages may share the result: not when the page's
    /// remaining tint-transform work curtailed its colours (see
    /// [`TintBudget::curtailments`](crate::resources::image::colorspace::TintBudget::curtailments)).
    #[cfg_attr(
        not(any(feature = "nvjpeg", feature = "nvjpeg2k", feature = "gpu-icc")),
        expect(
            clippy::needless_pass_by_ref_mut,
            reason = "the GPU decoders are borrowed mutably and the device ICC counts \
                      recorded, each behind its feature"
        )
    )]
    fn decode_image_xobject(
        &mut self,
        name: &[u8],
        draw_size: Option<(u32, u32)>,
    ) -> (ImageResolution, bool) {
        #[cfg(test)]
        IMAGE_DECODES.with(|n| n.set(n.get() + 1));
        let curtailed = self.page.memos.tint.curtailments();
        #[cfg(feature = "nvjpeg2k")]
        let nvjpeg2k = self.nvjpeg2k_offered(name, draw_size);
        let request = crate::resources::ImageRequest { name, draw_size };
        #[cfg(feature = "gpu-icc")]
        let icc_counts = crate::resources::image::DeviceIccCounts::default();
        let keep_tints = self.keeps_tints();
        let target = self.painting_target(self.stream.resources.xobject_intent(name));
        let mut ctx = crate::resources::image::ImageDecodeCtx {
            doc: self.stream.resources.doc(),
            color_spaces: self.stream.resources.color_space_dict(),
            tint_budget: Some(&self.page.memos.tint),
            #[cfg(feature = "nvjpeg")]
            nvjpeg: self.devices.nvjpeg.as_mut(),
            #[cfg(feature = "vaapi")]
            vaapi: self.devices.vaapi_jpeg_queue.as_ref(),
            #[cfg(feature = "nvjpeg2k")]
            nvjpeg2k: nvjpeg2k
                .then(|| {
                    let threshold = self.devices.nvjpeg2k_supply.jpx_threshold();
                    crate::resources::image::DeviceJpx::new(
                        &mut self.devices.nvjpeg2k,
                        self.devices.nvjpeg2k_supply.source(),
                        threshold,
                    )
                })
                .flatten(),
            #[cfg(feature = "gpu-icc")]
            icc: crate::resources::image::IccHandles {
                gpu_ctx: self.devices.gpu_ctx.as_ref(),
                #[cfg(feature = "vulkan")]
                vk_backend: self.devices.vk_backend.as_deref(),
                #[cfg(all(windows, feature = "d3d12"))]
                d3d12_backend: self.devices.d3d12_backend.as_deref(),
                counts: Some(&icc_counts),
            },
            #[cfg(feature = "cache")]
            image_cache: self.devices.cache_state.as_ref().map(|cs| &cs.cache),
            #[cfg(feature = "cache")]
            doc_id: self.devices.cache_state.as_ref().map(|cs| cs.doc_id),
            keep_tints,
            target,
            depth: self.target.canvas.kind().depth(),
            jpeg_draft: self.jpeg_draft,
        };
        let resolution = self.stream.resources.image(request, &mut ctx);
        #[cfg(feature = "gpu-icc")]
        self.page.diag.add_device_icc(&icc_counts);
        (resolution, self.page.memos.tint.curtailments() == curtailed)
    }

    /// Dispatch on an [`ImageResolution`] returned from
    /// [`PageResources::image`](crate::resources::PageResources::image).
    ///
    /// - `Ok` → blit the image, keeping it in the page's image memo under
    ///   `memo_key` (the image and the draw size it was decoded for) when
    ///   given, and offering it to the document store when `share`.
    /// - `DecodeFailed` → record the failure in the page diagnostics and skip
    ///   the image; the pixel region keeps what was painted beneath it.
    /// - `Absent` → a non-image `XObject` subtype with no raster appearance;
    ///   log a debug message and skip.
    pub(super) fn handle_image_resolution(
        &mut self,
        name: &[u8],
        resolution: ImageResolution,
        memo_key: Option<(ImageKey, Option<(u32, u32)>)>,
        share: bool,
    ) {
        match resolution {
            ImageResolution::Ok(decoded) => {
                if let Some(reason) = &decoded.partial {
                    self.record_partial_image(Some(name), reason.clone());
                }
                match memo_key {
                    Some((key, draw_size)) => {
                        let decoded = self
                            .page
                            .memos
                            .image
                            .borrow_mut()
                            .insert(key, draw_size, decoded, share);
                        self.draw_image_xobject(name, &decoded);
                    }
                    None => self.draw_image_xobject(name, &decoded),
                }
            }
            ImageResolution::DecodeFailed(msg) => {
                if let Some((key, draw_size)) = memo_key {
                    self.page
                        .memos
                        .image
                        .borrow_mut()
                        .insert_failure(key, draw_size, msg.clone());
                }
                self.record_image_failure(Some(name), msg);
            }
            ImageResolution::Absent => {
                log::debug!(
                    "rasterrocket-interp: Do /{} skipped (no raster appearance)",
                    String::from_utf8_lossy(name)
                );
            }
        }
    }

    /// Blit the decoded image `XObject` `name`, attributing a blit failure
    /// to it.
    pub(super) fn draw_image_xobject(
        &mut self,
        name: &[u8],
        decoded: &crate::resources::DecodedImage,
    ) {
        self.blit_image(decoded, Some(name));
    }

    /// Execute a Form `XObject`'s content stream in the current graphics context.
    ///
    /// PDF §8.10.1: the form's `Matrix` is concatenated onto the current CTM,
    /// graphics state is saved/restored around execution, and the form's own
    /// `Resources` dict (if present) is used to resolve fonts and images inside
    /// the form.
    ///
    /// When the form carries a `Group /S /Transparency` entry, content is rendered
    /// into an intermediate group bitmap and composited back (PDF §11.6.6).
    ///
    /// A form invoked while it is already executing, directly or through
    /// other forms, draws nothing, as does one invoked [`MAX_FORM_DEPTH`]
    /// forms deep, which is recorded in
    /// [`PageDiagnostics::forms_too_deep`](super::PageDiagnostics::forms_too_deep).
    pub(super) fn do_form_xobject(&mut self, form: &FormXObject) {
        self.run_form_xobject(form, FormContent::Unkeyed);
    }

    /// [`Self::do_form_xobject`], with the form's operators taken from
    /// `source`.
    fn run_form_xobject(&mut self, form: &FormXObject, source: FormContent<'_>) {
        if self.stream.form_depth >= MAX_FORM_DEPTH {
            self.record_form_too_deep(form.resources_id);
            return;
        }
        // Propagate an already-tripped budget: a recursive form call after
        // the outer execute() set budget_exceeded must not execute further.
        if self.page.watchdog.budget_exceeded.is_some() {
            return;
        }
        if self.stream.active_forms.contains(&form.resources_id) {
            log::warn!(
                "rasterrocket-interp: Form XObject ({}, {}) invokes itself — recursive Do skipped",
                form.resources_id.0,
                form.resources_id.1
            );
            return;
        }
        self.trace_form(form);

        // Capture the parent's compositing state before saving, so the group is
        // painted using the opacity/blend that was active when the form was invoked
        // (PDF §11.6.6: the group is composited using the surrounding context).
        let parent_fill_alpha = self.gstate.current().fill_alpha;
        let parent_blend_mode = self.gstate.current().blend_mode;

        // Save graphics state (equivalent to `q`).
        self.gstate.save();

        // Concatenate the form's Matrix onto the current CTM.
        // PDF §8.10.1: the form's /Matrix maps form space to the parent user
        // space in effect when `Do` was invoked; it pre-multiplies, exactly as
        // `cm` does (§8.3.4) — new_CTM = form.matrix × old_CTM, never the
        // reverse.  Post-multiplying scales the matrix's translation by the
        // wrong factor and pushes nested-form content off the device page.
        let old_ctm = self.gstate.current().ctm;
        let form_ctm = ctm_multiply(&form.matrix, &old_ctm);
        self.gstate.current_mut().ctm = form_ctm;
        // The form executes in a stream context of its own: its resources,
        // one form deeper, with the form active; the parent's context is
        // restored whole when the form ends.
        let parent_stream = self.replace_stream(self.stream.for_form(form, form_ctm));
        // PDF §8.10.1: the form's BBox, in form space, clips its content.
        if let Some(bbox) = form.bbox {
            self.clip_to_user_rect(&bbox, true);
        }

        let parent = (parent_fill_alpha, parent_blend_mode);
        #[cfg(device_pages)]
        let recorded = match form.transparency {
            Some(tg) if self.device_recording() => {
                self.record_form_group(form, tg, source, parent);
                true
            }
            _ => false,
        };
        #[cfg(not(device_pages))]
        let recorded = false;
        if !recorded {
            self.paint_form_group(form, source, parent);
        }

        // Restore the parent's stream context and graphics state.
        self.stream = parent_stream;
        self.gstate.restore();
        self.trace_close(Some("form end"));
    }

    /// Execute the content of `form`, in the stream context and graphics
    /// state already set up for it, from `source`: into an intermediate
    /// group bitmap composited back at the alpha and under the blend mode
    /// `parent`, those in effect at the `Do`, when the form is a
    /// transparency group; directly otherwise.
    fn paint_form_group(
        &mut self,
        form: &FormXObject,
        source: FormContent<'_>,
        (parent_fill_alpha, parent_blend_mode): (u8, BlendMode),
    ) {
        // Transparency group: render into an intermediate bitmap, then
        // composite it back onto the page.  A group bitmap the allocator
        // refuses stops the render, so the form's content executes nothing.
        // A group painted in another space than its parent's is opened on
        // a canvas of that space (see the `group_space` module).
        let (mut group, target) = form.transparency.map_or((None, None), |tg| {
            let (group, target) = self.open_form_group(tg, form.bbox);
            (group, Some(target))
        });

        // Swap in the group bitmap when present.  PDF §11.6.6: the alpha
        // constants and blend mode start at their initial values inside a
        // transparency group; the parent's values apply once, when the group
        // is composited.
        // A group is one object under the soft mask in effect: the mask
        // applies when the group is composited, not to its content.
        let group_mask = group
            .as_ref()
            .and_then(|_| self.gstate.current_mut().soft_mask.take());

        // Blend modes inside the group see its own backdrop: the parent's
        // pixels for a non-isolated group, nothing for an isolated one; and
        // its objects knock out one another when it is a knockout group,
        // whatever the enclosing group is.
        let mut switched = None;
        let mut held = None;
        let parent_group = group.as_mut().zip(target.as_ref()).map(|(g, target)| {
            switched = self.enter_form_group(g, target);
            let backdrop = if switched.is_none() && !g.isolated() {
                held = Some(self.hold_parent_as_backdrop(g));
                held.clone()
            } else {
                g.take_backdrop().map(|b| Rc::new(LazyBackdrop::made(b)))
            };
            let (x0, y0, x1, y1) = g.region();
            let gs = self.gstate.current_mut();
            gs.fill_alpha = 255;
            gs.stroke_alpha = 255;
            gs.blend_mode = BlendMode::Normal;
            // The content is clipped to the region, so the group bitmap is
            // painted nowhere else and clearing the region restores it.
            gs.clip
                .clip_to_rect(f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1));
            let space = form.transparency.and_then(|tg| tg.space);
            let context = GroupContext {
                backdrop,
                knockout: form.transparency.is_some_and(|tg| tg.knockout),
                gray: self.group_gray(target, space, self.target.group.gray.as_ref()),
            };
            std::mem::replace(&mut self.target.group, context)
        });

        // Parse and execute the form's content stream.  Its `Q`s cannot
        // pop the state saved above.
        self.execute_form_content(form, source);

        // The parent's canvas held by the group's backdrop returns to the
        // group, to be exchanged with the group's content.
        if let (Some(g), Some(held)) = (group.as_mut(), held) {
            Self::release_parent(g, &held);
        }

        // Swap the group bitmap back and composite it as one object of the
        // parent group, using the parent's opacity/blend (captured before
        // gstate.save() — the form's own state is irrelevant here).
        let group = group
            .zip(target)
            .and_then(|(g, target)| self.leave_form_group(g, &target, switched));
        if let Some(parent_group) = parent_group {
            self.target.group = parent_group;
        }
        if let Some(g) = group {
            // The group's paints recorded the channels their colours carry.
            let paint = self.paint_params(
                parent_fill_alpha,
                parent_blend_mode,
                None,
                ChannelMask::new(0),
            );
            let (x0, y0, x1, y1) = g.region();
            let region = PixelRect::new(x0, y0, x1, y1);
            let composite = |r: &mut Self| {
                let bitmap = r.target.canvas.paint_group(g, &paint);
                r.group_pool.push(bitmap);
            };
            self.paint_knocking_out(region, parent_fill_alpha, |r| match group_mask {
                Some(mask) => r.paint_through_soft_mask(&mask, region, composite),
                None => composite(r),
            });
        }
    }

    /// Execute the operators of `form` from `source`, in the resources and
    /// graphics state already set up for it; a stream form parsed for the
    /// second time is kept in the page's form memo when its operators fit
    /// there.  A form that is not kept is executed as it is parsed.
    pub(super) fn execute_form_content(&mut self, form: &FormXObject, source: FormContent<'_>) {
        if let FormContent::Kept(ops) = source {
            self.execute_content_stream(ops);
            return;
        }
        // The resources in effect, apart from the renderer the operators
        // are executed on.
        let resources = self.stream.resources.inherited();
        let components = |name: &[u8]| resources.inline_image_components(name);
        let operators = || Operators::new(&form.content).with_inline_components(Some(&components));
        if let FormContent::Stream(key) = source
            && self.page.memos.form.borrow_mut().repeated(key)
        {
            let ops = self.page.memos.form.borrow_mut().collect(key, operators());
            if let Some(ops) = ops {
                let form = KeptForm {
                    form: form.without_content(),
                    ops,
                };
                let kept = self.page.memos.form.borrow_mut().insert(key, form);
                self.execute_content_stream(&kept.ops);
                return;
            }
        }
        self.execute_nested_stream(|r| r.execute_stream(operators()));
    }

    /// A transparent canvas of the current canvas's kind and size for a
    /// transparency group: one of that kind and size from the pool, or a
    /// fresh one; `None`, with the render stopped, when the allocator
    /// refuses a fresh one.  Pooled canvases of another kind or size stay
    /// in the pool.
    pub(super) fn group_bitmap(&mut self) -> Option<PageCanvas> {
        let (kind, (width, height)) = (self.target.canvas.kind(), self.target.canvas.dims());
        self.group_pool
            .iter()
            .rposition(|b| b.kind() == kind && b.dims() == (width, height))
            .map(|i| self.group_pool.swap_remove(i))
            .or_else(|| self.try_canvas(kind, width, height))
    }

    /// The parameters of a transparency group `tg` whose form has `bbox`:
    /// the box's extent under the current CTM, in device pixels, or the
    /// whole page when the form has no box.  `None` when the extent is
    /// non-finite; the form then paints directly onto the page.
    pub(super) fn group_params(
        &self,
        bbox: Option<[f64; 4]>,
        tg: crate::resources::TransparencyGroupParams,
    ) -> Option<GroupParams> {
        let Some(bbox) = bbox else {
            return Some(GroupParams {
                x_min: 0,
                y_min: 0,
                x_max: i32::try_from(self.width).unwrap_or(i32::MAX),
                y_max: i32::try_from(self.height).unwrap_or(i32::MAX),
                isolated: tg.isolated,
            });
        };
        // The box is bounded on the whole page's device grid and moved into
        // the window by whole pixels, so a window bounds it as the page does.
        let ctm = self.gstate.current().ctm;
        let page_h = f64::from(self.page_height);
        let (ox, oy) = (
            f64::from(self.window_origin.0),
            f64::from(self.window_origin.1),
        );
        let [bx0, by0, bx1, by1] = bbox;
        let corners = [
            ctm_transform(&ctm, bx0, by0),
            ctm_transform(&ctm, bx1, by0),
            ctm_transform(&ctm, bx0, by1),
            ctm_transform(&ctm, bx1, by1),
        ];
        if corners
            .iter()
            .any(|(x, y)| !x.is_finite() || !y.is_finite())
        {
            log::warn!(
                "rasterrocket-interp: transparency group BBox is non-finite — rendering without group"
            );
            return None;
        }
        let left = corners
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::INFINITY, f64::min)
            .floor()
            - ox;
        let top = corners
            .iter()
            .map(|(_, y)| page_h - y)
            .fold(f64::INFINITY, f64::min)
            .floor()
            - oy;
        let right = corners
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil()
            - ox;
        let bottom = corners
            .iter()
            .map(|(_, y)| page_h - y)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil()
            - oy;

        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64→i32 cast saturates in Rust ≥ 1.45 (no UB); \
                      begin_group clamps GroupParams to bitmap bounds"
        )]
        let params = GroupParams {
            x_min: left as i32,
            y_min: top as i32,
            x_max: right as i32,
            y_max: bottom as i32,
            isolated: tg.isolated,
        };
        Some(params)
    }
}
