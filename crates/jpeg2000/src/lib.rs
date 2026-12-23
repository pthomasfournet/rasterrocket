/*!
A memory-safe, pure-Rust JPEG 2000 decoder.

`hayro-jpeg2000` can decode both raw JPEG 2000 codestreams (`.j2c`) and images wrapped
inside the JP2 container format. The decoder supports the vast majority of features
defined in the JPEG2000 core coding system (ISO/IEC 15444-1) as well as some color
spaces from the extensions (ISO/IEC 15444-2). There are still some missing pieces
for some "obscure" features(like for example support for progression order
changes in tile-parts), but all features that actually commonly appear in real-life
images should be supported (if not, please open an issue!).

The decoder abstracts away most of the internal complexity of JPEG2000
and yields decoded image components, which can be inspected directly or packed
into a simple 8-bit image with either greyscale, RGB, CMYK or an ICC-based color
space.

# Example
```rust,no_run
use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};

let data = std::fs::read("image.jp2").unwrap();
let image = Image::new(&data, &DecodeSettings::default()).unwrap();

println!(
    "{}x{} image in {:?} with alpha={}",
    image.width(),
    image.height(),
    image.color_space(),
    image.has_alpha(),
);

let mut ctx = DecoderContext::default();
let decoded = image.decode(&mut ctx).unwrap();
let bitmap = decoded.data_u8();
```

If you want to see a more comprehensive example, please take a look
at the example in [GitHub](https://github.com/LaurenzV/hayro/blob/main/hayro-jpeg2000/examples/png.rs),
which shows you the main steps needed to convert a JPEG2000 image into PNG for example.

# Testing
The decoder has been tested against 20.000+ images scraped from random PDFs
on the internet and also passes a large part of the `OpenJPEG` test suite. So you
can expect the crate to perform decently in terms of decoding correctness.

# Performance
A decent amount of effort has already been put into optimizing this crate
(both in terms of raw performance but also memory allocations). However, there
are some more important optimizations that have not been implemented yet, so
there is definitely still room for improvement (and I am planning on implementing
them eventually).

Overall, you should expect this crate to have worse performance than `OpenJPEG`,
but the difference gap should not be too large.

# Safety
By default, the crate has the `simd` feature enabled, which uses the
[`fearless_simd`](https://github.com/linebender/fearless_simd) crate to accelerate
important parts of the pipeline. If you want to eliminate any usage of unsafe
in this crate as well as its dependencies, you can simply disable this
feature, at the cost of worse decoding performance. Unsafe code is forbidden
via a crate-level attribute.

The crate is `no_std` compatible but requires an allocator to be available.
*/

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![forbid(missing_docs)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use crate::error::{bail, err};
use crate::j2c::Header;
use crate::jp2::ImageBoxes;
use crate::jp2::cdef::{ChannelAssociation, ChannelType};
use crate::jp2::cmap::ComponentMappingType;
use crate::jp2::colr::{CieLab, EnumeratedColorspace};
use crate::jp2::icc::ICCMetadata;

pub mod error;
pub(crate) mod math;

use crate::math::{SIMD_WIDTH, Simd, dispatch, f32x8};
pub use error::{
    ColorError, DecodeError, DecodingError, FormatError, MarkerError, Result, TileError,
    ValidationError,
};
pub use j2c::{Completeness, ComponentData, DecoderContext, Survey};
pub use jp2::DecodedImage;

#[cfg(feature = "image")]
pub mod integration;
mod j2c;
mod jp2;
pub(crate) mod reader;
#[cfg(all(test, feature = "simd"))]
mod simd_level_tests;

/// JP2 signature box: 00 00 00 0C 6A 50 20 20
pub(crate) const JP2_MAGIC: &[u8] = b"\x00\x00\x00\x0C\x6A\x50\x20\x20";
/// Codestream signature: FF 4F FF 51 (SOC + SIZ markers)
pub(crate) const CODESTREAM_MAGIC: &[u8] = b"\xFF\x4F\xFF\x51";

/// Settings to apply during decoding.
#[derive(Debug, Copy, Clone)]
pub struct DecodeSettings {
    /// Whether palette indices should be resolved.
    ///
    /// JPEG2000 images can be stored in two different ways. First, by storing
    /// RGB values (depending on the color space) for each pixel. Secondly, by
    /// only storing a single index for each channel, and then resolving the
    /// actual color using the index.
    ///
    /// If you disable this option, in case you have an image with palette
    /// indices, they will not be resolved, but instead a grayscale image
    /// will be returned, with each pixel value corresponding to the palette
    /// index of the location.
    pub resolve_palette_indices: bool,
    /// Whether strict mode should be enabled when decoding.
    ///
    /// It is recommended to leave this flag disabled, unless you have a
    /// specific reason not to.
    pub strict: bool,
    /// A hint for the target resolution that the image should be decoded at.
    pub target_resolution: Option<(u32, u32)>,
}

impl Default for DecodeSettings {
    fn default() -> Self {
        Self {
            resolve_palette_indices: true,
            strict: false,
            target_resolution: None,
        }
    }
}

/// A JPEG2000 image or codestream.
pub struct Image<'a> {
    /// The codestream containing the data to decode, after its main
    /// header.
    pub(crate) tile_data: &'a [u8],
    /// The codestream from its SOC marker.
    pub(crate) stream: &'a [u8],
    /// The header of the J2C codestream.
    pub(crate) header: Header,
    /// The JP2 boxes of the image. In the case of a raw codestream, we
    /// will synthesize the necessary boxes.
    pub(crate) boxes: ImageBoxes,
    /// Settings that should be applied during decoding.
    pub(crate) settings: DecodeSettings,
    /// Whether the image has an alpha channel.
    pub(crate) has_alpha: bool,
    /// The color space of the image.
    pub(crate) color_space: ColorSpace,
}

impl<'a> Image<'a> {
    /// Try to create a new JPEG2000 image from the given data.
    ///
    /// An image with more than 2^30 samples over all components at the
    /// decoded resolution, or more than 65 535 tiles, fails with
    /// [`ValidationError::ImageTooLarge`]; a smaller `target_resolution` in
    /// `settings` can bring a large image within the sample limit. Decoding
    /// fails the same way for a tile with more precincts or code-blocks than
    /// the decoder holds.
    pub fn new(data: &'a [u8], settings: &DecodeSettings) -> Result<Self> {
        if data.starts_with(JP2_MAGIC) {
            jp2::parse(data, *settings)
        } else if data.starts_with(CODESTREAM_MAGIC) {
            j2c::parse(data, settings, None)
        } else {
            err!(FormatError::InvalidSignature)
        }
    }

    /// Try to create a new image from a raw codestream whose colour
    /// channels are known from outside it: `color_channels` channels, gray,
    /// RGB or CMYK for one, three or four and an unknown space otherwise,
    /// plus an alpha channel when the codestream has one more component.
    ///
    /// No colour transform is inferred from the components, such as the
    /// YCbCr reading of subsampled chroma that [`Image::new`] applies.  Data
    /// that is not a raw codestream fails with
    /// [`FormatError::InvalidSignature`], and a codestream whose component
    /// count is neither `color_channels` nor one more with
    /// [`ValidationError::InvalidComponentMetadata`]; the limits of
    /// [`Image::new`] apply.
    pub fn from_codestream(
        data: &'a [u8],
        color_channels: u8,
        settings: &DecodeSettings,
    ) -> Result<Self> {
        if data.starts_with(CODESTREAM_MAGIC) {
            j2c::parse(data, settings, Some(color_channels))
        } else {
            err!(FormatError::InvalidSignature)
        }
    }

    /// Whether the image has an alpha channel.
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    /// The color space of the image.
    pub fn color_space(&self) -> &ColorSpace {
        &self.color_space
    }

    /// The width of the image.
    pub fn width(&self) -> u32 {
        self.header.size_data.image_width()
    }

    /// The height of the image.
    pub fn height(&self) -> u32 {
        self.header.size_data.image_height()
    }

    /// The original bit depth of the image. You usually don't need to do anything
    /// with this parameter, it just exists for informational purposes.
    pub fn original_bit_depth(&self) -> u8 {
        // Note that this only works if all components have the same precision.
        self.header.component_infos[0].size_info.precision
    }

    /// Decode the image and return it as interleaved unsigned 8-bit samples:
    /// the same bytes as [`Image::decode`] followed by
    /// [`DecodedImage::data_u8`].
    ///
    /// For one or three 8-bit components without alpha, palette, channel
    /// definitions or a converted colour space, the DC level shift (and for
    /// three components the inverse MCT) and the conversion to bytes run as
    /// one pass, so the shifted samples are never written back to the
    /// component buffers.
    pub fn decode_u8(&'a self, decoder_context: &mut DecoderContext<'a>) -> Result<Vec<u8>> {
        if !self.fused_u8_path() {
            return Ok(self.decode(decoder_context)?.data_u8());
        }
        match j2c::decode(self.tile_data, &self.header, decoder_context, true)? {
            j2c::Deferred::Mct(pending) => Ok(j2c::mct::inverse_into_rgb8(
                &decoder_context.channel_data,
                pending,
            )),
            j2c::Deferred::Shift(offset) => Ok(decoder_context.channel_data[0].shifted_u8(offset)),
            // Every transform applied: palette, channel definitions and
            // colour conversion are all absent, so `decode` would return the
            // components as they are.
            j2c::Deferred::Nothing => Ok(DecodedImage {
                decoded_components: &mut decoder_context.channel_data,
                boxes: self.boxes.clone(),
            }
            .data_u8()),
        }
    }

    /// Whether [`Image::decode_u8`] may fuse the DC level shift and inverse
    /// MCT into the 8-bit conversion: every step [`Image::decode`] takes
    /// after them must be a no-op, and `data_u8` must take its one- or
    /// three-component 8-bit path.
    fn fused_u8_path(&self) -> bool {
        self.sample_transform().is_none()
            && matches!(self.header.component_infos.len(), 1 | 3)
            && self
                .header
                .component_infos
                .iter()
                .all(|c| c.size_info.precision == 8)
    }

    /// The first step [`Image::decode`] takes after reconstructing the
    /// components that changes them: a colour conversion the colour
    /// specification calls for, the split of an alpha channel, palette
    /// resolution, or a channel definition.
    fn sample_transform(&self) -> Option<NotPlain> {
        let converted = matches!(
            self.boxes
                .color_specification
                .as_ref()
                .map(|c| &c.color_space),
            Some(jp2::colr::ColorSpace::Enumerated(
                EnumeratedColorspace::Sycc
                    | EnumeratedColorspace::CieLab(_)
                    | EnumeratedColorspace::Ycck
            ))
        );
        if converted {
            Some(NotPlain::ColourConversion)
        } else if self.has_alpha {
            Some(NotPlain::Alpha)
        } else if self.boxes.palette.is_some() {
            Some(NotPlain::Palette)
        } else if self.boxes.channel_definition.is_some() {
            Some(NotPlain::ChannelDefinitions)
        } else {
            None
        }
    }

    /// `Ok` when the samples [`Image::decode_u8`] returns are the
    /// codestream's components as reconstructed, interleaved: one or three
    /// components, each unsigned, of 8 bits and on the image grid, with no
    /// colour conversion, alpha channel, palette or channel definition
    /// applied after them; otherwise the first property that fails.
    pub fn plain_u8(&self) -> core::result::Result<(), NotPlain> {
        self.plain(8..=8)
    }

    /// [`Image::plain_u8`] for components of 9 to 16 bits: `Ok` when
    /// [`Image::decode`] returns the codestream's components as
    /// reconstructed, one or three, each unsigned, of 9 to 16 bits and on
    /// the image grid, with no colour conversion, alpha channel, palette or
    /// channel definition applied after them; otherwise the first property
    /// that fails.
    pub fn plain_wide(&self) -> core::result::Result<(), NotPlain> {
        self.plain(9..=16)
    }

    /// `Ok` when the decoded components are the codestream's as
    /// reconstructed, one or three, unsigned, on the image grid, each of a
    /// precision in `precisions`.
    fn plain(
        &self,
        precisions: core::ops::RangeInclusive<u8>,
    ) -> core::result::Result<(), NotPlain> {
        if let Some(transform) = self.sample_transform() {
            return Err(transform);
        }
        let components = &self.header.component_infos;
        if !matches!(components.len(), 1 | 3) {
            return Err(NotPlain::Components(components.len()));
        }
        for c in components {
            let size = &c.size_info;
            if !precisions.contains(&size.precision) {
                return Err(NotPlain::Precision(size.precision));
            }
            if size.signed {
                return Err(NotPlain::Signed);
            }
            if size.horizontal_resolution != 1 || size.vertical_resolution != 1 {
                return Err(NotPlain::SubSampled);
            }
        }
        Ok(())
    }

    /// The codestream of the image, from its SOC marker: the contents of
    /// the contiguous codestream box of a JP2 file, or the data of a raw
    /// codestream.
    pub fn codestream(&self) -> &'a [u8] {
        self.stream
    }

    /// The [`Survey`] of the codestream: its tile-part headers parsed as
    /// [`Image::decode`] parses them, without decoding a code-block.  Its
    /// completeness is the one a decode would report; an error is one the
    /// decode would fail with before decoding a tile.
    pub fn survey(&self) -> Result<Survey> {
        j2c::survey(self.tile_data, &self.header)
    }

    /// Decode the image and return its decoded components.
    pub fn decode<'b>(
        &'a self,
        decoder_context: &'b mut DecoderContext<'a>,
    ) -> Result<DecodedImage<'b>> {
        let settings = &self.settings;
        j2c::decode(self.tile_data, &self.header, decoder_context, false)?;
        let mut decoded_image = DecodedImage {
            decoded_components: &mut decoder_context.channel_data,
            boxes: self.boxes.clone(),
        };

        // Resolve palette indices.
        if settings.resolve_palette_indices {
            let components = core::mem::take(decoded_image.decoded_components);
            *decoded_image.decoded_components =
                resolve_palette_indices(components, &decoded_image.boxes, &self.header)?;
        }

        if let Some(cdef) = &decoded_image.boxes.channel_definition {
            // Sort by the channel association. Note that this will only work if
            // each component is referenced only once.
            let mut components = decoded_image
                .decoded_components
                .iter()
                .cloned()
                .zip(
                    cdef.channel_definitions
                        .iter()
                        .map(|c| match c._association {
                            ChannelAssociation::WholeImage => u16::MAX,
                            ChannelAssociation::Colour(c) => c,
                        }),
                )
                .collect::<Vec<_>>();
            components.sort_by_key(|c1| c1.1);
            *decoded_image.decoded_components = components.into_iter().map(|c| c.0).collect();
        }

        // Note that this is only valid if all images have the same bit depth.
        let bit_depth = decoded_image.decoded_components[0].bit_depth;
        convert_color_space(&mut decoded_image, bit_depth)?;

        Ok(decoded_image)
    }
}

pub(crate) fn resolve_alpha_and_color_space(
    boxes: &ImageBoxes,
    header: &Header,
    settings: &DecodeSettings,
) -> Result<(ColorSpace, bool)> {
    let mut num_components = header.component_infos.len();

    // Override number of components with what is actually in the palette box
    // in case we resolve them.
    if settings.resolve_palette_indices
        && let Some(palette_box) = &boxes.palette
    {
        num_components = palette_box.columns.len();
    }

    let mut has_alpha = false;

    if let Some(cdef) = &boxes.channel_definition {
        let last = cdef.channel_definitions.last().unwrap();
        has_alpha = last.channel_type == ChannelType::Opacity;
    }

    let mut color_space = get_color_space(boxes, num_components)?;

    // If we didn't resolve palette indices, we need to assume grayscale image.
    if !settings.resolve_palette_indices && boxes.palette.is_some() {
        has_alpha = false;
        color_space = ColorSpace::Gray;
    }

    let actual_num_components = header.component_infos.len();

    // Validate the number of channels.
    if boxes.palette.is_none()
        && actual_num_components
            != (color_space.num_channels() + if has_alpha { 1 } else { 0 }) as usize
    {
        if !settings.strict
            && actual_num_components == color_space.num_channels() as usize + 1
            && !has_alpha
        {
            // See OPENJPEG test case orb-blue10-lin-j2k. Assume that we have an
            // alpha channel in this case.
            has_alpha = true;
        } else {
            // Color space is invalid, attempt to repair.
            if actual_num_components == 1 || (actual_num_components == 2 && has_alpha) {
                color_space = ColorSpace::Gray;
            } else if actual_num_components == 3 {
                color_space = ColorSpace::RGB;
            } else if actual_num_components == 4 {
                if has_alpha {
                    color_space = ColorSpace::RGB;
                } else {
                    color_space = ColorSpace::CMYK;
                }
            } else {
                color_space = ColorSpace::Unknown {
                    num_channels: u8::try_from(actual_num_components - usize::from(has_alpha))
                        .map_err(|_| ValidationError::TooManyChannels)?,
                };
            }
        }
    }

    Ok((color_space, has_alpha))
}

/// The first property of an image that keeps the samples of
/// [`Image::decode_u8`] or [`Image::decode`] from being its codestream's
/// components as reconstructed (see [`Image::plain_u8`] and
/// [`Image::plain_wide`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotPlain {
    /// The colour specification calls for a conversion of the components
    /// (sYCC, CIELab or YCCK).
    ColourConversion,
    /// A component is an alpha channel.
    Alpha,
    /// The components are palette indices.
    Palette,
    /// A channel definition box maps the components.
    ChannelDefinitions,
    /// The codestream has this many components, neither one nor three.
    Components(usize),
    /// A component has this precision in bits, outside the range asked
    /// for (8 for [`Image::plain_u8`], 9 to 16 for [`Image::plain_wide`]).
    Precision(u8),
    /// A component is signed.
    Signed,
    /// A component is sub-sampled relative to the image grid.
    SubSampled,
}

impl core::fmt::Display for NotPlain {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ColourConversion => f.write_str("a colour conversion of its components"),
            Self::Alpha => f.write_str("an alpha channel"),
            Self::Palette => f.write_str("palette indices"),
            Self::ChannelDefinitions => f.write_str("a channel definition box"),
            Self::Components(n) => write!(f, "{n} components"),
            Self::Precision(bits) => write!(f, "{bits}-bit components"),
            Self::Signed => f.write_str("signed components"),
            Self::SubSampled => f.write_str("sub-sampled components"),
        }
    }
}

/// The color space of the image.
#[derive(Debug, Clone)]
pub enum ColorSpace {
    /// A grayscale image.
    Gray,
    /// An RGB image.
    RGB,
    /// A CMYK image.
    CMYK,
    /// An unknown color space.
    Unknown {
        /// The number of channels of the color space.
        num_channels: u8,
    },
    /// An image based on an ICC profile.
    Icc {
        /// The raw data of the ICC profile.
        profile: Vec<u8>,
        /// The number of channels used by the ICC profile.
        num_channels: u8,
    },
}

impl ColorSpace {
    /// Return the number of expected channels for the color space.
    pub fn num_channels(&self) -> u8 {
        match self {
            Self::Gray => 1,
            Self::RGB => 3,
            Self::CMYK => 4,
            Self::Unknown { num_channels } => *num_channels,
            Self::Icc {
                num_channels: num_components,
                ..
            } => *num_components,
        }
    }
}

/// A bitmap storing the decoded result of the image.
pub struct Bitmap {
    /// The color space of the image.
    pub color_space: ColorSpace,
    /// The raw pixel data of the image. The result will always be in
    /// 8-bit (in case the original image had a different bit-depth,
    /// hayro-jpeg2000 always scales to 8-bit).
    ///
    /// The size is guaranteed to equal
    /// `width * height * (num_channels + (if has_alpha { 1 } else { 0 })`.
    /// Pixels are interleaved on a per-channel basis, the alpha channel always
    /// appearing as the last channel, if available.
    pub data: Vec<u8>,
    /// Whether the image has an alpha channel.
    pub has_alpha: bool,
    /// The width of the image.
    pub width: u32,
    /// The height of the image.
    pub height: u32,
    /// The original bit depth of the image. You usually don't need to do anything
    /// with this parameter, it just exists for informational purposes.
    pub original_bit_depth: u8,
}

impl DecodedImage<'_> {
    /// The decoded components of the image.
    pub fn components(&self) -> &[ComponentData] {
        self.decoded_components
    }

    /// Return the decoded image as interleaved unsigned 8-bit sample data.
    pub fn data_u8(&self) -> Vec<u8> {
        let components = self.components();
        let buffer_size = components[0].samples().len() * components.len();
        let mut buf = vec![0; buffer_size];
        self.store_u8_into(&mut buf);
        buf
    }

    /// Store the decoded image as interleaved unsigned 8-bit sample data into `buf`.
    ///
    /// The buffer must have the correct size.
    pub fn store_u8_into(&self, buf: &mut [u8]) {
        interleave_and_convert(self, buf);
    }
}

fn interleave_and_convert(image: &DecodedImage<'_>, buf: &mut [u8]) {
    let components = &*image.decoded_components;
    let num_components = components.len();

    let mut all_same_bit_depth = Some(components[0].bit_depth);

    for component in components.iter().skip(1) {
        if Some(component.bit_depth) != all_same_bit_depth {
            all_same_bit_depth = None;
        }
    }

    let max_len = components[0].container.truncated().len();

    let mut output_iter = buf.iter_mut();

    fn to_u8_scale(bit_depth: u8) -> f32 {
        255.0 / ((1_u32 << bit_depth) - 1) as f32
    }

    if let Some(bit_depth) = all_same_bit_depth
        && num_components <= 4
    {
        let scale = to_u8_scale(bit_depth);
        let plane = |c: usize| &components[c].container[..max_len];

        match num_components {
            // Gray-scale.
            1 => interleave_to_u8([plane(0)], scale, buf),
            // Gray-scale with alpha.
            2 => interleave_to_u8([plane(0), plane(1)], scale, buf),
            // RGB
            3 => interleave_to_u8([plane(0), plane(1), plane(2)], scale, buf),
            // RGBA or CMYK.
            4 => interleave_to_u8([plane(0), plane(1), plane(2), plane(3)], scale, buf),
            _ => unreachable!(),
        }
    } else {
        let scales = components
            .iter()
            .map(|c| to_u8_scale(c.bit_depth))
            .collect::<Vec<_>>();

        for sample in 0..max_len {
            for (channel, scale) in components.iter().zip(&scales) {
                *output_iter.next().unwrap() = math::round_to_u8(channel.container[sample] * scale);
            }
        }
    }
}

fn interleave_to_u8<const N: usize>(planes: [&[f32]; N], scale: f32, out: &mut [u8]) {
    dispatch!(crate::math::level(), simd => interleave_to_u8_impl(simd, planes, scale, out));
}

#[inline(always)]
fn interleave_to_u8_impl<S: Simd, const N: usize>(
    simd: S,
    planes: [&[f32]; N],
    scale: f32,
    out: &mut [u8],
) {
    let pixels = planes
        .iter()
        .map(|plane| plane.len())
        .fold(out.len() / N, usize::min);
    let blocks = pixels / 16 * 16;
    let (out, tail) = out[..pixels * N].split_at_mut(blocks * N);
    let plane = |c: usize| planes[c][..blocks].as_chunks::<16>().0;

    match N {
        1 => {
            for (out, c0) in out.as_chunks_mut::<16>().0.iter_mut().zip(plane(0)) {
                math::round_and_interleave(simd, [c0], scale, out);
            }
        }
        2 => {
            for ((out, c0), c1) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(plane(0))
                .zip(plane(1))
            {
                math::round_and_interleave(simd, [c0, c1], scale, out);
            }
        }
        3 => {
            for (((out, c0), c1), c2) in out
                .as_chunks_mut::<48>()
                .0
                .iter_mut()
                .zip(plane(0))
                .zip(plane(1))
                .zip(plane(2))
            {
                math::round_and_interleave(simd, [c0, c1, c2], scale, out);
            }
        }
        4 => {
            for ((((out, c0), c1), c2), c3) in out
                .as_chunks_mut::<64>()
                .0
                .iter_mut()
                .zip(plane(0))
                .zip(plane(1))
                .zip(plane(2))
                .zip(plane(3))
            {
                math::round_and_interleave(simd, [c0, c1, c2, c3], scale, out);
            }
        }
        _ => unreachable!(),
    }

    for (i, pixel) in tail.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        for (value, plane) in pixel.iter_mut().zip(planes) {
            *value = math::round_to_u8(plane[blocks + i] * scale);
        }
    }
}

fn convert_color_space(image: &mut DecodedImage<'_>, bit_depth: u8) -> Result<()> {
    if let Some(jp2::colr::ColorSpace::Enumerated(e)) = &image
        .boxes
        .color_specification
        .as_ref()
        .map(|i| &i.color_space)
    {
        match e {
            EnumeratedColorspace::Sycc => {
                dispatch!(crate::math::level(), simd => {
                    sycc_to_rgb(simd, image.decoded_components, bit_depth)
                })?;
            }
            EnumeratedColorspace::CieLab(cielab) => {
                dispatch!(crate::math::level(), simd => {
                    cielab_to_rgb(simd, image.decoded_components, bit_depth, cielab)
                })?;
            }
            EnumeratedColorspace::Ycck => {
                dispatch!(crate::math::level(), simd => {
                    ycck_to_cmyk(simd, image.decoded_components, bit_depth)
                })?;
            }
            _ => {}
        }
    }

    Ok(())
}

fn get_color_space(boxes: &ImageBoxes, num_components: usize) -> Result<ColorSpace> {
    let cs = match boxes
        .color_specification
        .as_ref()
        .map(|c| &c.color_space)
        .unwrap_or(&jp2::colr::ColorSpace::Unknown)
    {
        jp2::colr::ColorSpace::Enumerated(e) => {
            match e {
                EnumeratedColorspace::Cmyk | EnumeratedColorspace::Ycck => ColorSpace::CMYK,
                EnumeratedColorspace::Srgb => ColorSpace::RGB,
                EnumeratedColorspace::RommRgb => {
                    // Use an ICC profile to process the RommRGB color space.
                    ColorSpace::Icc {
                        profile: include_bytes!("../assets/ProPhoto-v2-micro.icc").to_vec(),
                        num_channels: 3,
                    }
                }
                EnumeratedColorspace::EsRgb => ColorSpace::RGB,
                EnumeratedColorspace::Greyscale => ColorSpace::Gray,
                EnumeratedColorspace::Sycc => ColorSpace::RGB,
                EnumeratedColorspace::CieLab(_) => ColorSpace::Icc {
                    profile: include_bytes!("../assets/LAB.icc").to_vec(),
                    num_channels: 3,
                },
                _ => bail!(FormatError::Unsupported),
            }
        }
        jp2::colr::ColorSpace::Icc(icc) => {
            if let Some(metadata) = ICCMetadata::from_data(icc) {
                ColorSpace::Icc {
                    profile: icc.clone(),
                    num_channels: metadata.color_space.num_components(),
                }
            } else {
                // See OPENJPEG test orb-blue10-lin-jp2.jp2. They seem to
                // assume RGB in this case (even though the image has 4
                // components with no opacity channel, they assume RGBA instead
                // of CMYK).
                ColorSpace::RGB
            }
        }
        jp2::colr::ColorSpace::Unknown => match num_components {
            1 => ColorSpace::Gray,
            3 => ColorSpace::RGB,
            4 => ColorSpace::CMYK,
            _ => ColorSpace::Unknown {
                num_channels: u8::try_from(num_components)
                    .map_err(|_| ValidationError::TooManyChannels)?,
            },
        },
    };

    Ok(cs)
}

fn resolve_palette_indices(
    components: Vec<ComponentData>,
    boxes: &ImageBoxes,
    header: &Header,
) -> Result<Vec<ComponentData>> {
    let Some(palette) = boxes.palette.as_ref() else {
        // Nothing to resolve.
        return Ok(components);
    };

    let mapping = boxes
        .component_mapping
        .as_ref()
        .filter(|mapping| !mapping.entries.is_empty())
        .ok_or(ColorError::PaletteResolutionFailed)?;
    let max_index = palette.entries.len() as i64 - 1;
    let mut resolved = Vec::with_capacity(mapping.entries.len());

    for entry in &mapping.entries {
        let component_idx = entry.component_index as usize;
        let component = components
            .get(component_idx)
            .ok_or(ColorError::PaletteResolutionFailed)?;

        match entry.mapping_type {
            ComponentMappingType::Direct => resolved.push(component.clone()),
            ComponentMappingType::Palette { column } => {
                let column_idx = column as usize;
                let column_info = palette
                    .columns
                    .get(column_idx)
                    .ok_or(ColorError::PaletteResolutionFailed)?;

                // The samples of a signed component carry the DC level shift
                // of an unsigned one; its indices are the values without it.
                let size = &header.component_infos[component_idx].size_info;
                let shift = if size.signed {
                    (1_u32 << (size.precision - 1)) as f32
                } else {
                    0.0
                };

                let mut mapped =
                    Vec::with_capacity(component.container.truncated().len() + SIMD_WIDTH);

                for &sample in component.container.truncated() {
                    // Lossy decoding can reconstruct indices outside the palette.
                    let index = ((sample - shift + 0.5) as i64).clamp(0, max_index);
                    let value = palette
                        .map(index as usize, column_idx)
                        .ok_or(ColorError::PaletteResolutionFailed)?;
                    mapped.push(value as f32);
                }

                resolved.push(ComponentData {
                    container: math::SimdBuffer::new(mapped),
                    bit_depth: column_info.bit_depth,
                });
            }
        }
    }

    Ok(resolved)
}

#[inline(always)]
fn cielab_to_rgb<S: Simd>(
    simd: S,
    components: &mut [ComponentData],
    bit_depth: u8,
    lab: &CieLab,
) -> Result<()> {
    let (head, _) = components
        .split_at_mut_checked(3)
        .ok_or(ColorError::LabConversionFailed)?;

    let [l, a, b] = head else {
        unreachable!();
    };

    let prec0 = l.bit_depth;
    let prec1 = a.bit_depth;
    let prec2 = b.bit_depth;

    // Prevent underflows/divisions by zero further below.
    if prec0 < 4 || prec1 < 4 || prec2 < 4 {
        bail!(ColorError::LabConversionFailed);
    }

    let rl = lab.rl.unwrap_or(100);
    let ra = lab.ra.unwrap_or(170);
    let rb = lab.rb.unwrap_or(200);
    let ol = lab.ol.unwrap_or(0);
    let oa = lab.oa.unwrap_or(1 << (bit_depth - 1));
    let ob = lab
        .ob
        .unwrap_or((1 << (bit_depth - 2)) + (1 << (bit_depth - 3)));

    // Copied from OpenJPEG.
    let min_l = -(rl as f32 * ol as f32) / ((1_u32 << prec0) - 1) as f32;
    let max_l = min_l + rl as f32;
    let min_a = -(ra as f32 * oa as f32) / ((1_u32 << prec1) - 1) as f32;
    let max_a = min_a + ra as f32;
    let min_b = -(rb as f32 * ob as f32) / ((1_u32 << prec2) - 1) as f32;
    let max_b = min_b + rb as f32;

    let bit_max = (1_u32 << bit_depth) - 1;

    // Note that we are not doing the actual conversion with the ICC profile yet,
    // just decoding the raw LAB values.
    // We leave applying the ICC profile to the user.
    let divisor_l = ((1_u32 << prec0) - 1) as f32;
    let divisor_a = ((1_u32 << prec1) - 1) as f32;
    let divisor_b = ((1_u32 << prec2) - 1) as f32;

    let scale_l_final = bit_max as f32 / 100.0;
    let scale_ab_final = bit_max as f32 / 255.0;

    let l_offset = min_l * scale_l_final;
    let l_scale = (max_l - min_l) / divisor_l * scale_l_final;
    let a_offset = (min_a + 128.0) * scale_ab_final;
    let a_scale = (max_a - min_a) / divisor_a * scale_ab_final;
    let b_offset = (min_b + 128.0) * scale_ab_final;
    let b_scale = (max_b - min_b) / divisor_b * scale_ab_final;

    let l_offset_v = f32x8::splat(simd, l_offset);
    let l_scale_v = f32x8::splat(simd, l_scale);
    let a_offset_v = f32x8::splat(simd, a_offset);
    let a_scale_v = f32x8::splat(simd, a_scale);
    let b_offset_v = f32x8::splat(simd, b_offset);
    let b_scale_v = f32x8::splat(simd, b_scale);

    // Note that we are not doing the actual conversion with the ICC profile yet,
    // just decoding the raw LAB values.
    // We leave applying the ICC profile to the user.
    for ((l_chunk, a_chunk), b_chunk) in l
        .container
        .as_chunks_mut::<SIMD_WIDTH>()
        .0
        .iter_mut()
        .zip(a.container.as_chunks_mut::<SIMD_WIDTH>().0)
        .zip(b.container.as_chunks_mut::<SIMD_WIDTH>().0)
    {
        let l_v = f32x8::from_slice(simd, l_chunk);
        let a_v = f32x8::from_slice(simd, a_chunk);
        let b_v = f32x8::from_slice(simd, b_chunk);

        l_v.mul_add(l_scale_v, l_offset_v).store(l_chunk);
        a_v.mul_add(a_scale_v, a_offset_v).store(a_chunk);
        b_v.mul_add(b_scale_v, b_offset_v).store(b_chunk);
    }

    Ok(())
}

#[inline(always)]
fn ycck_to_cmyk<S: Simd>(simd: S, components: &mut [ComponentData], bit_depth: u8) -> Result<()> {
    // Convert YCbCr to CMY, preserving K (T.801, Table M.25).
    sycc_to_rgb(simd, components, bit_depth)?;

    let max_value = ((1_u32 << bit_depth) - 1) as f32;
    let max_v = f32x8::splat(simd, max_value);

    for component in components.iter_mut().take(3) {
        let (chunks, remainder) = component.container.as_chunks_mut::<SIMD_WIDTH>();
        for chunk in chunks {
            (max_v - f32x8::from_slice(simd, chunk)).store(chunk);
        }
        for value in remainder {
            *value = max_value - *value;
        }
    }

    Ok(())
}

fn sycc_to_rgb<S: Simd>(simd: S, components: &mut [ComponentData], bit_depth: u8) -> Result<()> {
    let max_value = ((1_u32 << bit_depth as u32) - 1) as f32;

    let (head, _) = components
        .split_at_mut_checked(3)
        .ok_or(ColorError::SyccConversionFailed)?;

    let [y, cb, cr] = head else {
        unreachable!();
    };

    // The chroma components may have a precision of their own; they are
    // brought to the range of the luma, whose precision `bit_depth` is.
    let chroma = |c: &ComponentData| {
        let offset = (1_u32 << (c.bit_depth - 1)) as f32;
        let scale = max_value / ((1_u32 << c.bit_depth) - 1) as f32;
        (offset, scale)
    };
    let (cb_offset, cb_scale) = chroma(cb);
    let (cr_offset, cr_scale) = chroma(cr);

    let cb_offset_v = f32x8::splat(simd, cb_offset);
    let cr_offset_v = f32x8::splat(simd, cr_offset);
    let max_v = f32x8::splat(simd, max_value);
    let zero_v = f32x8::splat(simd, 0.0);
    let cr_to_r = f32x8::splat(simd, 1.402);
    let cb_to_g = f32x8::splat(simd, -0.344136);
    let cr_to_g = f32x8::splat(simd, -0.714136);
    let cb_to_b = f32x8::splat(simd, 1.772);

    for ((y_chunk, cb_chunk), cr_chunk) in y
        .container
        .as_chunks_mut::<SIMD_WIDTH>()
        .0
        .iter_mut()
        .zip(cb.container.as_chunks_mut::<SIMD_WIDTH>().0)
        .zip(cr.container.as_chunks_mut::<SIMD_WIDTH>().0)
    {
        let y_v = f32x8::from_slice(simd, y_chunk);
        let cb_v = (f32x8::from_slice(simd, cb_chunk) - cb_offset_v) * cb_scale;
        let cr_v = (f32x8::from_slice(simd, cr_chunk) - cr_offset_v) * cr_scale;

        // r = y + 1.402 * cr
        let r = cr_v.mul_add(cr_to_r, y_v);
        // g = y - 0.344136 * cb - 0.714136 * cr
        let g = cr_v.mul_add(cr_to_g, cb_v.mul_add(cb_to_g, y_v));
        // b = y + 1.772 * cb
        let b = cb_v.mul_add(cb_to_b, y_v);

        r.min(max_v).max(zero_v).store(y_chunk);
        g.min(max_v).max(zero_v).store(cb_chunk);
        b.min(max_v).max(zero_v).store(cr_chunk);
    }

    cb.bit_depth = bit_depth;
    cr.bit_depth = bit_depth;

    Ok(())
}
