//! Transparency groups recorded for the whole-page GPU raster.
//!
//! A form that is a transparency group is recorded as a device group:
//! the paints of its content are recorded under the state the CPU paints
//! them with on the group's bitmap (the alpha constants at 1, the `Normal`
//! blend mode, no soft mask, the clip intersected with the group's region,
//! the region the CPU computes), between the group's begin and end.  The
//! group composites at the fill alpha and under the blend mode in effect
//! at its `Do`, and under the soft mask in effect there, over the rectangle the CPU blends back: the
//! region within the clip rectangle once the content has executed.  No
//! bitmap is exchanged: the device keeps the group's pixels.
//!
//! The device composites a group as the CPU does when the group is not a
//! knockout group, paints in the canvas's own colour space, does not
//! reduce to gray, is nested no deeper than the device's stack, and no
//! soft mask applies inside a group; any other group refuses the
//! recording.  A group that is not isolated is recorded as such: a blend
//! mode painted inside it reads its backdrop, which the device takes from
//! the pixels below the group.

use color::{Sample, SampleDepth};
use gpu::page::GroupMask;
use raster::types::BlendMode;

use super::super::PageRenderer;
use super::super::pixel_rect::PixelRect;
use super::super::xobject::FormContent;
use super::soft_masks::{MASK_IN_GROUP, pixel_bounds};
use super::{command_refusal, device_blend};
use crate::resources::{FormXObject, TransparencyGroupParams};

impl PageRenderer<'_> {
    /// Record the transparency group `tg` of `form`, whose stream context,
    /// matrix and box clip are in effect, with its content from `source`;
    /// `parent` is the fill alpha and blend mode in effect at its `Do`.
    /// A group the device does not composite refuses the recording.
    pub(in crate::renderer::page) fn record_form_group(
        &mut self,
        form: &FormXObject,
        tg: TransparencyGroupParams,
        source: FormContent<'_>,
        (parent_alpha, parent_blend): (u8, BlendMode),
    ) {
        let target = self.group_target(tg.space);
        // A group without a finite extent paints as a form that is none.
        let Some(params) = self.group_params(form.bbox, tg) else {
            self.execute_form_content(form, source);
            return;
        };
        let refusal = if tg.knockout {
            Some("knockout group")
        } else if target.gray {
            Some("gray transparency group")
        } else if target.space != self.canvas_space() {
            Some("transparency group colour space")
        } else {
            None
        };
        if let Some(reason) = refusal {
            return self.refuse_device(reason);
        }
        let isolated = params.isolated;
        let (width, height) = self.target.canvas.dims();
        let (x0, y0, x1, y1) = params
            .within(&self.gstate.current().clip, width, height)
            .region();
        let region = PixelRect::new(x0, y0, x1, y1);
        let page = (self.width, self.height);
        let mask = {
            let gs = self.gstate.current_mut();
            let mask = gs.soft_mask.take();
            gs.fill_alpha = 255;
            gs.stroke_alpha = 255;
            gs.blend_mode = BlendMode::Normal;
            gs.clip
                .clip_to_rect(f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1));
            mask.filter(|m| (m.width, m.height) == page)
        };
        let a_input = match self.target.canvas.kind().depth() {
            SampleDepth::Eight => u16::from(parent_alpha),
            SampleDepth::Sixteen => u16::from_u8(parent_alpha),
        };
        let Some(recording) = self.device_page.as_mut() else {
            return;
        };
        let begun = if mask.is_some() && recording.commands.group_depth() > 0 {
            Err(MASK_IN_GROUP)
        } else {
            mask.as_ref()
                .map(|m| recording.plane_of(m))
                .transpose()
                .and_then(|plane| {
                    // The rectangle is set once the content has executed.
                    let mask = plane.zip(region.and_then(pixel_bounds));
                    let mask = mask.map(|(plane, rect)| GroupMask { plane, rect });
                    recording
                        .commands
                        .begin_group_under(a_input, mask, device_blend(parent_blend), isolated)
                        .map_err(|e| command_refusal(&e))
                })
        };
        if let Err(reason) = begun {
            return self.refuse_device(reason);
        }
        // No recorded paint reads the renderer's group context: the device
        // keeps the backdrop, and a knockout or gray group refuses the
        // recording.
        let outer = std::mem::take(&mut self.target.group);
        self.execute_form_content(form, source);
        self.target.group = outer;
        let rect = region.and_then(|r| self.within_clip(r));
        if let Some(recording) = self.device_page.as_mut() {
            recording
                .commands
                .set_group_mask_rect(rect.and_then(pixel_bounds));
            recording.commands.end_group();
        }
    }
}
