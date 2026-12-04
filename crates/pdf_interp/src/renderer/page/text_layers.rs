//! Layered scans drawn as their text layers alone.
//!
//! A layered (mixed raster content) scan paints each page as a background
//! image and, over it, one or more foreground images each drawn through a
//! bilevel mask, the text layers (see
//! [`TextLayerMask`](crate::resources::image::TextLayerMask)).  In this
//! mode a text layer is painted black through its mask, its own samples not
//! decoded, and an image that is not a text layer and whose drawn box
//! contains the box of a text layer the page's content stream draws, a
//! background, is not drawn.

use super::super::gstate::{Ctm, ctm_multiply, ctm_transform};
use super::PageRenderer;
use crate::content::{Operator, Operators};
use crate::resources::ColorSpace;
use crate::resources::image::{TextLayerMask, decode_text_layer};

/// The slack, in device pixels, by which a background's box may fall short
/// of a text layer's on each side and still contain it.
const CONTAINMENT_SLACK_PX: f64 = 1.0;

/// The most graphics states the scan of a content stream keeps saved; a
/// deeper `q` is not tracked.
const MAX_SCAN_SAVES: usize = 256;

/// The device boxes `[x0, y0, x1, y1]` of the text layers a page's content
/// stream draws.
#[derive(Debug, Default)]
pub(super) struct TextLayers {
    boxes: Vec<[f64; 4]>,
}

impl TextLayers {
    /// Whether the unit square drawn under `ctm` contains the box of a text
    /// layer, within [`CONTAINMENT_SLACK_PX`].
    fn contained_by(&self, ctm: &Ctm) -> bool {
        let [x0, y0, x1, y1] = unit_box(ctm);
        let s = CONTAINMENT_SLACK_PX;
        self.boxes
            .iter()
            .any(|b| x0 <= b[0] + s && y0 <= b[1] + s && x1 >= b[2] - s && y1 >= b[3] - s)
    }
}

/// The device bounding box `[x0, y0, x1, y1]` of the unit square under
/// `ctm`.
fn unit_box(ctm: &Ctm) -> [f64; 4] {
    let corners =
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(x, y)| ctm_transform(ctm, x, y));
    corners.iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |[x0, y0, x1, y1], &(x, y)| [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
    )
}

impl PageRenderer<'_> {
    /// Draw a layered scan as its text layers alone when `on`: each image
    /// drawn through a bilevel mask is painted black through its mask, and
    /// an image whose drawn box contains such an image's box, as the
    /// page's content stream draws them, is not drawn.  The page's other
    /// content is drawn as it is.  Default `false`.  Call before execute.
    pub fn set_text_layers_only(&mut self, on: bool) {
        self.require_unstarted("set_text_layers_only");
        self.text_layers = on.then(TextLayers::default);
    }

    /// Record the boxes of the text layers the page's content `content`
    /// draws with `Do`, under the matrix `q`, `Q` and `cm` set there, when
    /// the mode is on and the page's `XObject` resources hold a text layer.
    pub(super) fn find_text_layers(&mut self, content: &[u8]) {
        let Some(layers) = &self.text_layers else {
            return;
        };
        debug_assert!(layers.boxes.is_empty(), "text layers are found once a page");
        let resources = &self.stream.resources;
        let mut ctm = self.gstate.current().ctm;
        let mut saved: Vec<Ctm> = Vec::new();
        let mut skipped_saves = 0_usize;
        let mut boxes = Vec::new();
        let inherited = resources.inherited();
        let components = |name: &[u8]| inherited.inline_image_components(name);
        for op in Operators::new(content).with_inline_components(Some(&components)) {
            match op {
                Operator::Save if saved.len() < MAX_SCAN_SAVES => saved.push(ctm),
                Operator::Save => skipped_saves += 1,
                Operator::Restore if skipped_saves > 0 => skipped_saves -= 1,
                Operator::Restore => {
                    if let Some(prev) = saved.pop() {
                        ctm = prev;
                    }
                }
                Operator::ConcatMatrix(m) => ctm = ctm_multiply(&m, &ctm),
                Operator::PaintXObject(name) if resources.xobject_text_layer(&name).is_some() => {
                    boxes.push(unit_box(&ctm));
                }
                _ => {}
            }
        }
        if let Some(layers) = &mut self.text_layers {
            layers.boxes = boxes;
        }
    }

    /// Draw the image `XObject` `name` as the mode of
    /// [`Self::set_text_layers_only`] does; `false`, drawing nothing, when
    /// the mode is off or `name` is neither a text layer nor a background.
    pub(super) fn draw_as_text_layer(&mut self, name: &[u8]) -> bool {
        let Some(layers) = &self.text_layers else {
            return false;
        };
        let Some(mask) = self.stream.resources.xobject_text_layer(name) else {
            if self.stream.resources.xobject_is_image(name)
                && layers.contained_by(&self.gstate.current().ctm)
            {
                log::debug!(
                    "rasterrocket-interp: Do /{} skipped (the background of a text layer)",
                    String::from_utf8_lossy(name)
                );
                return true;
            }
            return false;
        };
        self.draw_text_layer(name, mask);
        true
    }

    /// Paint the stencil of the text layer `name`, whose mask is `mask`,
    /// in black.
    fn draw_text_layer(&mut self, name: &[u8], mask: TextLayerMask) {
        let mut ctx = crate::resources::image::ImageDecodeCtx::cpu(self.stream.resources.doc());
        ctx.target = self.painting_target(self.stream.resources.xobject_intent(name));
        ctx.depth = self.target.canvas.kind().depth();
        let decoded = match decode_text_layer(&mut ctx, mask) {
            Ok(decoded) => decoded,
            Err(reason) => {
                log::warn!("image: /{}: {reason}", String::from_utf8_lossy(name));
                self.record_image_failure(Some(name), reason);
                return;
            }
        };
        self.gstate.save();
        self.set_fill_colour(ColorSpace::DeviceGray, &[0.0]);
        self.blit_image(&decoded, Some(name));
        self.gstate.restore();
    }
}

#[cfg(test)]
mod tests {
    use super::super::{PageGeometry, PageRenderer, PageView};

    /// An image `XObject` stream of the dictionary entries `dict` and the
    /// hexadecimal samples `hex`.
    fn image(dict: &str, hex: &str) -> String {
        format!(
            "<< /Type /XObject /Subtype /Image {dict} /Filter /ASCIIHexDecode /Length {} >>\n\
             stream\n{hex}>\nendstream",
            hex.len() + 1
        )
    }

    /// A 4 × 2 pt page drawing a red background `/Bg` over the page, a
    /// blue 1 × 1 pt image `/Ph` at its lower left and a green foreground
    /// `/Fg` over the page through the mask entry `fg_mask`, which names a
    /// 4 × 2 mask stream of the entries `mask_dict` and the samples
    /// `mask_hex`, rendered at 1 px/pt in the mode `text_layers_only`: its
    /// RGB pixels, row after row.
    fn render(
        (fg_mask, mask_dict, mask_hex): (&str, &str, &str),
        text_layers_only: bool,
    ) -> Vec<[u8; 3]> {
        let rgb = "/Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8";
        let doc = crate::test_helpers::make_doc_with_objects(&[
            (
                4,
                "<< /Type /Page /Resources << /XObject << /Bg 5 0 R /Fg 6 0 R /Ph 8 0 R >> >> >>"
                    .to_owned(),
            ),
            (5, image(rgb, "FF0000")),
            (6, image(&format!("{rgb} {fg_mask}"), "00FF00")),
            (
                7,
                image(&format!("/Width 4 /Height 2 {mask_dict}"), mask_hex),
            ),
            (8, image(rgb, "0000FF")),
        ]);
        let geom = PageGeometry {
            width_pts: 4.0,
            height_pts: 2.0,
            rotate_cw: 0,
            user_unit: 1.0,
            origin_x: 0.0,
            origin_y: 0.0,
            media_box: None,
            crop_box: None,
        };
        let view = PageView::whole(&geom, (1.0, 1.0));
        let mut renderer = PageRenderer::with_view(&view, &doc, (4, 0));
        renderer.set_text_layers_only(text_layers_only);
        renderer.execute_page_content(
            b"q 4 0 0 2 0 0 cm /Bg Do Q q 1 0 0 1 0 0 cm /Ph Do Q q 4 0 0 2 0 0 cm /Fg Do Q",
        );
        let (bitmap, diag) = renderer.finish();
        assert!(diag.image_failures.is_empty(), "{:?}", diag.image_failures);
        bitmap.data().as_chunks::<3>().0.to_vec()
    }

    const K: [u8; 3] = [0, 0, 0];
    const W: [u8; 3] = [255; 3];
    const R: [u8; 3] = [255, 0, 0];
    const G: [u8; 3] = [0, 255, 0];
    const B: [u8; 3] = [0, 0, 255];

    /// A stencil `/Mask` (rows `0101`, `1011`, 0 showing the image) and a
    /// one-bit `/SMask` of the same coverage: the text layer is painted
    /// black where its mask shows it, the background containing it is left
    /// out, and the image it does not contain is drawn; without the mode
    /// the page draws its colours.
    #[test]
    fn a_text_layer_paints_black_over_no_background() {
        let stencil = ("/Mask 7 0 R", "/ImageMask true", "50B0");
        let soft = (
            "/SMask 7 0 R",
            "/ColorSpace /DeviceGray /BitsPerComponent 1",
            "A040",
        );
        for mask in [stencil, soft] {
            assert_eq!(render(mask, true), [K, W, K, W, B, K, W, W], "{}", mask.0);
            assert_eq!(render(mask, false), [G, R, G, R, B, G, R, R], "{}", mask.0);
        }
    }

    /// An image whose soft mask is not bilevel is no text layer: the page
    /// draws as it does without the mode.
    #[test]
    fn an_eight_bit_soft_mask_is_no_text_layer() {
        let mask = (
            "/SMask 7 0 R",
            "/ColorSpace /DeviceGray /BitsPerComponent 8",
            "FF00FF0000FF0000",
        );
        assert_eq!(render(mask, true), render(mask, false));
    }
}
