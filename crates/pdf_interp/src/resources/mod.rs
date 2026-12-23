//! PDF resource resolution — fonts, colour spaces, `XObject`s, shadings.
//!
//! [`PageResources`] resolves the named resources of a content stream
//! through the resource dictionaries in effect for it; the submodules parse
//! each kind of resource.  This module holds the dictionary readers they
//! share.

pub(crate) mod black_generation;
pub(crate) mod cmap;
pub(crate) mod cmap_predefined;
pub(crate) mod colorspace;
pub(crate) mod dict_view;
mod ext_gstate;
pub(crate) mod font;
pub(crate) mod font_substitute;
pub(crate) mod icc_shaper;
pub(crate) mod image;
pub(crate) mod lattice;
mod page_resources;
pub(crate) mod shading;
pub(crate) mod tiling;
pub(crate) mod transfer;
mod transparency_group;

use pdf::{DictRef, Document, Object};

pub(crate) use dict_view::{DictView, array_of, finite_number, number};

pub use colorspace::{ColorSpace, GroupSpace, RgbGroupSpace};
pub(crate) use ext_gstate::parse_blend_mode;
pub use ext_gstate::{ExtGStateParams, OverprintMode, SoftMaskParams};
pub use font::{BaseEncoding, FontDescriptor, PdfFontKind, resolve_font};
/// Re-exported from [`gpu::nvjpeg`] for callers that enable the `nvjpeg` feature.
/// Create via [`gpu::nvjpeg::NvJpegDecoder::new`] with a raw `CUstream` handle,
/// then pass to the page renderer's `set_nvjpeg` configuration entry point.
#[cfg(feature = "nvjpeg")]
pub use gpu::nvjpeg::NvJpegDecoder;
pub use image::{
    DecodedImage, IMAGE_FILTER_COUNT, ImageColorSpace, ImageDescriptor, ImageFilter, ImageRequest,
    ImageResolution, ImageTints, JpegDraft, SoftMask, TintData, resolve_image,
};
pub use page_resources::{
    FormXObject, PageResources, ResourceIdentity, ResourceKey, ShadingPattern,
};
pub use transparency_group::{TransparencyGroupParams, read_transparency_group};

/// Convert a [`pdf::Object`] (Real or Integer) to `f64`.
///
/// Returns `None` for any non-numeric object type.
pub(crate) fn obj_to_f64(obj: &Object) -> Option<f64> {
    match obj {
        Object::Real(r) => Some(f64::from(*r)),
        #[expect(
            clippy::cast_precision_loss,
            reason = "PDF numeric values fit within f64 mantissa in all real-world uses"
        )]
        Object::Integer(n) => Some(*n as f64),
        _ => None,
    }
}

/// The dictionary `obj` is, or the dictionary or stream dictionary the
/// reference `obj` names, shared with the document's object cache rather
/// than copied; `None` for any other object.
///
/// Use [`resolve_stream_dict`] when the referent may itself be a reference.
pub(crate) fn resolve_dict<'a>(doc: &Document, obj: &'a Object) -> Option<DictRef<'a>> {
    match obj {
        Object::Dictionary(d) => Some(DictRef::direct(d)),
        Object::Reference(id) => doc.get_dictionary(*id).ok(),
        _ => None,
    }
}

/// The elements of the array `obj`, following one indirect reference;
/// empty when it is absent or not an array.
pub(crate) fn resolve_array(doc: &Document, obj: Option<&Object>) -> Vec<Object> {
    match obj {
        Some(Object::Array(a)) => a.clone(),
        Some(Object::Reference(id)) => doc
            .get_object(*id)
            .ok()
            .and_then(|o| o.as_array().map(<[Object]>::to_vec))
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Like [`resolve_dict`], and also through a reference to a reference.
///
/// Used where the entry names a stream whose dictionary carries the
/// metadata, such as the profile stream of an `ICCBased` colour space.
pub(crate) fn resolve_stream_dict<'a>(doc: &Document, obj: &'a Object) -> Option<DictRef<'a>> {
    match obj {
        Object::Dictionary(d) => Some(DictRef::direct(d)),
        Object::Reference(id) => {
            let referent = doc.get_object(*id).ok()?;
            match *referent {
                Object::Stream(_) | Object::Dictionary(_) => DictRef::shared(referent),
                Object::Reference(next) => doc.get_dictionary(next).ok(),
                _ => None,
            }
        }
        _ => None,
    }
}
