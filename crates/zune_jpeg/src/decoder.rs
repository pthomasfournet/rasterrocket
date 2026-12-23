/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! Main image logic.
#![allow(clippy::doc_markdown)]

use alloc::string::ToString;
use alloc::vec::Vec;
use alloc::{format, vec};

use zune_core::bytestream::{ZByteReaderTrait, ZReader};
use zune_core::colorspace::ColorSpace;
use zune_core::log::{error, trace, warn};
use zune_core::options::DecoderOptions;

use crate::bitstream::BitStreamHuffman;
#[cfg(feature = "arith")]
use crate::bitstream_arith::{ArithACTables, ArithDCTables, BitStreamArithmetic};
use crate::color_convert::{choose_ycbcr_to_rgb_convert_func, choose_ycbcr_to_rgb_convert_func_32};
use crate::components::{Components, SampleRatios};
use crate::errors::{DecodeErrors, UnsupportedSchemes};
#[cfg(feature = "arith")]
use crate::headers::parse_dac;
use crate::headers::{
    parse_app1, parse_app13, parse_app14, parse_app2, parse_dqt, parse_huffman, parse_sos,
    parse_start_of_frame,
};
use crate::huffman::HuffmanTable;
use crate::idct::{choose_idct_1x1_func, choose_idct_4x4_func, choose_idct_func};
use crate::marker::Marker;
use crate::misc::{try_filled, SOFMarkers};
use crate::upsampler::{
    choose_horizontal_samp_function, choose_hv_samp_function, choose_v_samp_function,
    generic_sampler, upsample_no_op,
};

/// Maximum components
pub(crate) const MAX_COMPONENTS: usize = 4;

/// Maximum image dimensions supported.
pub(crate) const MAX_DIMENSIONS: usize = 1 << 27;

/// Color conversion function that can convert YCbCr colorspace to RGB(A/X) for
/// 16 values
///
/// The following are guarantees to the following functions
///
/// 1. The `&[i16]` slices passed contain 16 items
///
/// 2. The slices passed are in the following order
///    `y,cb,cr`
///
/// 3. `&mut [u8]` is zero initialized
///
/// 4. `&mut usize` points to the position in the array where new values should
///    be used
///
/// The pointer should
/// 1. Carry out color conversion
/// 2. Update `&mut usize` with the new position
pub type ColorConvert16Ptr = fn(&[i16; 16], &[i16; 16], &[i16; 16], &mut [u8], &mut usize);
/// Converts 32 pixels of Y, Cb and Cr samples to the start of the output.
pub type ColorConvert32Ptr = fn(&[i16; 32], &[i16; 32], &[i16; 32], &mut [u8]);

/// IDCT  function prototype
///
/// This encapsulates a dequantize and IDCT function which will carry out the
/// following functions
///
/// Multiply each 64 element block of `&mut [i16]` with `&Aligned32<[i32;64]>`
/// Carry out IDCT (type 3 dct) on ach block of 64 i16's
pub type IDCTPtr = fn(&mut [i32; 64], &mut [i16], usize);

/// An encapsulation of an ICC chunk
pub(crate) struct ICCChunk {
    pub(crate) seq_no: u8,
    pub(crate) num_markers: u8,
    pub(crate) data: Vec<u8>,
}

// A separate struct to allow &borrowing tables while &mut borrowing components
pub(crate) struct EntropyTables {
    /// DC Huffman Tables with a maximum of 4 tables for each  component
    pub(crate) dc_huffman: [Option<HuffmanTable>; MAX_COMPONENTS],
    /// AC Huffman Tables with a maximum of 4 tables for each component
    pub(crate) ac_huffman: [Option<HuffmanTable>; MAX_COMPONENTS],
    /// Arithmetic coding initial conditioning parameters and statistics (has a default value)
    #[cfg(feature = "arith")]
    pub(crate) dc_arithmetic: [ArithDCTables; MAX_COMPONENTS],
    /// Arithmetic coding initial conditioning parameters and statistics  (has a default value)
    #[cfg(feature = "arith")]
    pub(crate) ac_arithmetic: [ArithACTables; MAX_COMPONENTS],
}

/// A JPEG Decoder Instance.
#[allow(clippy::upper_case_acronyms, clippy::struct_excessive_bools)]
pub struct JpegDecoder<T> {
    /// Struct to hold image information from SOI
    pub(crate) info: ImageInfo,
    ///  Quantization tables, will be set to none and the tables will
    /// be moved to `components` field
    pub(crate) qt_tables: [Option<[i32; 64]>; MAX_COMPONENTS],
    // Entropy coding tables
    pub(crate) entropy_tables: EntropyTables,
    /// Image components, holds information like DC prediction and quantization
    /// tables of a component
    pub(crate) components: Vec<Components>,
    /// maximum horizontal component of all channels in the image
    pub(crate) h_max: usize,
    // maximum vertical component of all channels in the image
    pub(crate) v_max: usize,
    /// mcu's  width (interleaved scans)
    pub(crate) mcu_width: usize,
    /// MCU height(interleaved scans
    pub(crate) mcu_height: usize,
    /// Number of MCU's in the x plane
    pub(crate) mcu_x: usize,
    /// Number of MCU's in the y plane
    pub(crate) mcu_y: usize,
    /// Is the image interleaved?
    pub(crate) is_interleaved: bool,
    /// Image input colorspace, should be YCbCr for a sane image, might be
    /// grayscale too
    pub(crate) input_colorspace: ColorSpace,
    /// The transform of an Adobe APP14 segment, wherever it stands among
    /// the headers; with the frame's component count it gives the input
    /// colour space once the headers are read.
    pub(crate) adobe_transform: Option<u8>,
    // Is the image using arithmetic coding?
    pub(crate) is_arithmetic: bool,
    // Progressive image details
    /// Is the image progressive?
    pub(crate) is_progressive: bool,

    /// Start of spectral scan
    pub(crate) spec_start: u8,
    /// End of spectral scan
    pub(crate) spec_end: u8,
    /// Successive approximation bit position high
    pub(crate) succ_high: u8,
    /// Successive approximation bit position low
    pub(crate) succ_low: u8,
    /// Number of components.
    pub(crate) num_scans: u8,
    /// For a scan, check if any component has vertical/horizontal sampling.
    pub(crate) scan_subsampled: bool,
    // Function pointers, for pointy stuff.
    /// Dequantize and idct function
    // This is determined at runtime which function to run, statically it's
    // initialized to a platform independent one and during initialization
    // of this struct, we check if we can switch to a faster one which
    // depend on certain CPU extensions.
    pub(crate) idct_func: IDCTPtr,
    /// Specialized IDCT when we can guarantee only few coefficients are non-zero.
    ///
    /// **The callee must uphold a contract**. See [`choose_idct_4x4_func`].
    pub(crate) idct_4x4_func: IDCTPtr,
    pub(crate) idct_1x1_func: IDCTPtr,
    /// The size asked for, as the denominator of the fraction of the
    /// frame's size: 1, 2, 4 or 8 (see [`Self::set_scale_denominator`]).
    pub(crate) scale_request: u8,
    /// Samples along a side of a decoded block of a component sampled at
    /// the frame's highest rate: 8, or 4, 2 or 1 in a decode at a reduced
    /// size.  Set when a decode starts.
    pub(crate) block: usize,
    // Color convert function which acts on 16 YCbCr values
    pub(crate) color_convert_16: ColorConvert16Ptr,
    /// A conversion of 32 pixels at a time to the output colour space, when
    /// the CPU has one; its output equals `color_convert_16`'s.
    pub(crate) color_convert_32: Option<ColorConvert32Ptr>,
    pub(crate) z_order: [usize; MAX_COMPONENTS],
    /// restart markers
    pub(crate) restart_interval: usize,
    pub(crate) todo: usize,
    // decoder options
    pub(crate) options: DecoderOptions,
    // byte-stream
    pub(crate) stream: ZReader<T>,
    // Indicate whether headers have been decoded
    pub(crate) headers_decoded: bool,
    pub(crate) seen_sof: bool,

    // exif data, lifted from app2
    pub(crate) icc_data: Vec<ICCChunk>,
    pub(crate) is_mjpeg: bool,
    /// Whether a JFIF APP0 segment was seen. It makes a three-component image YCbCr.
    pub(crate) is_jfif: bool,
    pub(crate) coeff: usize, // Solves some weird bug :)
    /// The leading image rows decoded from entropy-coded data that was all
    /// present and well formed; see [`Self::intact_rows`].
    pub(crate) intact_rows: usize,
    /// Image rows that one block row of the scan being decoded spans, and
    /// the block row in progress.
    pub(crate) scan_row_height: usize,
    pub(crate) scan_row: usize,
    /// Bit `i` is set once a scan has coded component `i`.
    pub(crate) components_coded: u8,
    /// For a progressive frame: the lowest point transform (`Al`) at which
    /// a scan has coded each coefficient of each component, `u8::MAX` for
    /// a coefficient no scan has coded.
    pub(crate) coefficient_precision: [[u8; 64]; MAX_COMPONENTS],
    /// Extended XMP segments
    pub(crate) extended_xmp_segments: Vec<ExtendedXmpSegment>,
    /// The bytes of data in `extended_xmp_segments`.
    pub(crate) extended_xmp_bytes: usize,
    /// The largest number of bytes the coefficients of a frame buffered
    /// whole may take; see [`Self::set_max_coefficient_bytes`].
    pub(crate) max_coefficient_bytes: usize,
}

impl<T> JpegDecoder<T>
where
    T: ZByteReaderTrait,
{
    #[allow(clippy::redundant_field_names)]
    fn default(options: DecoderOptions, buffer: T) -> Self {
        let color_convert = choose_ycbcr_to_rgb_convert_func(ColorSpace::RGB, &options).unwrap();
        JpegDecoder {
            info: ImageInfo::default(),
            qt_tables: [None, None, None, None],
            entropy_tables: EntropyTables {
                dc_huffman: [None, None, None, None],
                ac_huffman: [None, None, None, None],
                #[cfg(feature = "arith")]
                dc_arithmetic: [
                    ArithDCTables::default(),
                    ArithDCTables::default(),
                    ArithDCTables::default(),
                    ArithDCTables::default(),
                ],
                #[cfg(feature = "arith")]
                ac_arithmetic: [
                    ArithACTables::default(),
                    ArithACTables::default(),
                    ArithACTables::default(),
                    ArithACTables::default(),
                ],
            },
            components: vec![],
            // Interleaved information
            h_max: 1,
            v_max: 1,
            mcu_height: 0,
            mcu_width: 0,
            mcu_x: 0,
            mcu_y: 0,
            is_interleaved: false,
            is_arithmetic: false,
            is_progressive: false,
            spec_start: 0,
            spec_end: 0,
            succ_high: 0,
            succ_low: 0,
            num_scans: 0,
            scan_subsampled: false,
            idct_func: choose_idct_func(&options),
            idct_4x4_func: choose_idct_4x4_func(&options),
            idct_1x1_func: choose_idct_1x1_func(&options),
            scale_request: 1,
            block: 8,
            color_convert_16: color_convert,
            color_convert_32: None,
            input_colorspace: ColorSpace::YCbCr,
            adobe_transform: None,
            z_order: [0; MAX_COMPONENTS],
            restart_interval: 0,
            todo: 0x7fff_ffff,
            options: options,
            stream: ZReader::new(buffer),
            headers_decoded: false,
            seen_sof: false,
            icc_data: vec![],
            is_mjpeg: false,
            is_jfif: false,
            coeff: 1,
            intact_rows: 0,
            scan_row_height: 8,
            scan_row: 0,
            components_coded: 0,
            coefficient_precision: [[u8::MAX; 64]; MAX_COMPONENTS],
            extended_xmp_segments: vec![],
            extended_xmp_bytes: 0,
            max_coefficient_bytes: usize::MAX,
        }
    }
    /// Decode a buffer already in memory
    ///
    /// The buffer should be a valid jpeg file, perhaps created by the command
    /// `std:::fs::read()` or a JPEG file downloaded from the internet.
    ///
    /// # Errors
    /// See DecodeErrors for an explanation
    pub fn decode(&mut self) -> Result<Vec<u8>, DecodeErrors> {
        self.decode_headers()?;
        let size = self.output_buffer_size().unwrap();
        let mut out = try_filled(0, size)?;
        self.decode_into(&mut out)?;
        Ok(out)
    }

    /// Create a new Decoder instance
    ///
    /// # Arguments
    ///  - `stream`: The raw bytes of a jpeg file.
    #[must_use]
    #[allow(clippy::new_without_default)]
    pub fn new(stream: T) -> JpegDecoder<T> {
        JpegDecoder::default(DecoderOptions::default(), stream)
    }

    /// Returns the image information
    ///
    /// This **must** be called after a subsequent call to [`decode`] or [`decode_headers`]
    /// it will return `None`
    ///
    /// # Returns
    /// - `Some(info)`: Image information,width, height, number of components
    /// - None: Indicates image headers haven't been decoded
    ///
    /// [`decode`]: JpegDecoder::decode
    /// [`decode_headers`]: JpegDecoder::decode_headers
    #[must_use]
    pub fn info(&self) -> Option<ImageInfo> {
        // we check for fails to that call by comparing what we have to the default, if
        // it's default we assume that the caller failed to uphold the
        // guarantees. We can be sure that an image cannot be the default since
        // its a hard panic in-case width or height are set to zero.
        if !self.headers_decoded {
            return None;
        }

        return Some(self.info.clone());
    }

    /// Return the number of bytes required to hold a decoded image frame
    /// decoded using the given input transformations
    ///
    /// # Returns
    ///  - `Some(usize)`: Minimum size for a buffer needed to decode the image
    ///  - `None`: Indicates the image was not decoded, or image dimensions would overflow a usize
    ///
    #[must_use]
    pub fn output_buffer_size(&self) -> Option<usize> {
        return if self.headers_decoded {
            let (width, height) = self.scaled_size();
            Some(
                width
                    .checked_mul(height)?
                    .checked_mul(self.options.jpeg_get_out_colorspace().num_components())?,
            )
        } else {
            None
        };
    }

    /// Get an immutable reference to the decoder options
    /// for the decoder instance
    ///
    /// This can be used to modify options before actual decoding
    /// but after initial creation
    ///
    /// # Example
    /// ```no_run
    /// use zune_core::bytestream::ZCursor;
    /// use zune_jpeg::JpegDecoder;
    ///
    /// let mut decoder = JpegDecoder::new(ZCursor::new(&[]));
    /// // get current options
    /// let mut options = decoder.options();
    /// // modify it
    ///  let new_options = options.set_max_width(10);
    /// // set it back
    /// decoder.set_options(new_options);
    ///
    /// ```
    #[must_use]
    pub const fn options(&self) -> &DecoderOptions {
        &self.options
    }
    /// Return the input colorspace of the image
    ///
    /// This indicates the colorspace that is present in
    /// the image, but this may be different to the colorspace that
    /// the output will be transformed to
    ///
    /// # Returns
    /// -`Some(Colorspace)`: Input colorspace
    /// - None : Indicates the headers weren't decoded
    #[must_use]
    pub fn input_colorspace(&self) -> Option<ColorSpace> {
        return if self.headers_decoded {
            Some(self.input_colorspace)
        } else {
            None
        };
    }
    /// The colour transform of the stream's Adobe APP14 segment (0, 1 or 2).
    ///
    /// # Returns
    /// - `Some(transform)`: the headers were decoded and hold an Adobe
    ///   APP14 segment
    /// - `None`: the stream has no Adobe APP14 segment, or the headers
    ///   were not decoded
    #[must_use]
    pub fn adobe_transform(&self) -> Option<u8> {
        if self.headers_decoded {
            self.adobe_transform
        } else {
            None
        }
    }
    /// Replaces the input colour space resolved from the headers, so the
    /// samples are taken as `colorspace` when they are converted to the
    /// output colour space.
    ///
    /// Takes effect for a decode that follows; the headers must have been
    /// decoded ([`decode_headers`](Self::decode_headers)).
    ///
    /// # Errors
    /// The headers were not decoded, or `colorspace` has a number of
    /// components other than the frame's.
    pub fn set_input_colorspace(&mut self, colorspace: ColorSpace) -> Result<(), DecodeErrors> {
        if !self.headers_decoded {
            return Err(DecodeErrors::FormatStatic(
                "The input colour space is set after the headers are decoded",
            ));
        }
        if colorspace.num_components() != self.components.len() {
            return Err(DecodeErrors::Format(format!(
                "Input colour space {colorspace:?} has {} components, the frame {}",
                colorspace.num_components(),
                self.components.len()
            )));
        }
        self.input_colorspace = colorspace;
        Ok(())
    }
    /// Decides the input colour space from the frame's component count,
    /// the Adobe APP14 transform and the component identifiers, in that
    /// order, whatever the order of the marker segments.
    fn resolve_input_colorspace(&mut self) -> Result<(), DecodeErrors> {
        let components = self.components.len();
        // The rules of libjpeg-turbo's `default_decompress_parms`, for one,
        // three and four components.
        self.input_colorspace = match (components, self.adobe_transform) {
            // One component is gray whatever an APP14 segment says.
            (1, _) => ColorSpace::Luma,
            // A JFIF segment makes three components YCbCr whatever APP14 says.
            (3, _) if self.is_jfif => ColorSpace::YCbCr,
            (3, Some(0)) => ColorSpace::RGB,
            // Any other transform of three components is taken as YCbCr.
            (3, Some(_)) => ColorSpace::YCbCr,
            (4, None | Some(0)) => ColorSpace::CMYK,
            // Any other transform of four components is taken as YCCK.
            (4, Some(_)) => ColorSpace::YCCK,
            (_, Some(0)) => ColorSpace::CMYK,
            (_, Some(2)) => ColorSpace::YCCK,
            (_, Some(_)) => ColorSpace::YCbCr,
            // Component identifiers 'R', 'G', 'B' with no APP14 segment.
            (3, None)
                if self
                    .components
                    .iter()
                    .zip(b"RGB")
                    .all(|(component, id)| component.id == *id) =>
            {
                ColorSpace::RGB
            }
            (_, None) => ColorSpace::YCbCr,
        };

        if self.input_colorspace.num_components() > components {
            if self.options.strict_mode() {
                return Err(DecodeErrors::Format(format!(
                    "Expected {} number of components but found {components}",
                    self.input_colorspace.num_components(),
                )));
            }
            if let Some(count) = u32::try_from(components)
                .ok()
                .and_then(core::num::NonZeroU32::new)
            {
                // Fewer components than the colour space has are decoded
                // as so many bands, with no colour conversion.
                warn!(
                    "Expected {} number of components but found {components}; decoding as multiband",
                    self.input_colorspace.num_components(),
                );
                self.input_colorspace = ColorSpace::MultiBand(count);
            }
        }
        Ok(())
    }

    /// Set decoder options
    ///
    /// This can be used to set new options even after initialization
    /// but before decoding.
    ///
    /// This does not bear any significance after decoding an image
    ///
    /// # Arguments
    /// - `options`: New decoder options
    ///
    /// # Example
    /// Set maximum jpeg progressive passes to be 4
    ///
    /// ```no_run
    /// use zune_core::bytestream::ZCursor;
    /// use zune_jpeg::JpegDecoder;
    /// let mut decoder =JpegDecoder::new(ZCursor::new(&[]));
    /// // this works also because DecoderOptions implements `Copy`
    /// let options = decoder.options().jpeg_set_max_scans(4);
    /// // set the new options
    /// decoder.set_options(options);
    /// // now decode
    /// decoder.decode().unwrap();
    /// ```
    pub fn set_options(&mut self, options: DecoderOptions) {
        self.options = options;
    }

    /// Sets the largest number of bytes the quantised coefficients of a
    /// frame may take when the decoder holds them whole: a progressive
    /// frame, and a sequential frame whose components are coded in several
    /// scans.  Such a frame holds two bytes per sample of every component
    /// (padded to whole blocks) besides its output; a frame over the limit
    /// is an error before the coefficients are allocated, whether the
    /// decode is strict or not.  The default is no limit.
    pub fn set_max_coefficient_bytes(&mut self, bytes: usize) {
        self.max_coefficient_bytes = bytes;
    }

    /// The coefficient planes of the frame's components, `plane_len(c)`
    /// values for component `c`, each `value`, or an error when together
    /// they exceed [`Self::set_max_coefficient_bytes`].
    pub(crate) fn coefficient_planes(
        &self,
        value: i16,
        plane_len: impl Fn(&Components) -> usize,
    ) -> Result<[Vec<i16>; MAX_COMPONENTS], DecodeErrors> {
        let lens: [usize; MAX_COMPONENTS] =
            core::array::from_fn(|i| self.components.get(i).map_or(0, &plane_len));
        let bytes = lens
            .iter()
            .fold(0_usize, |sum, &len| sum.saturating_add(len))
            .saturating_mul(core::mem::size_of::<i16>());
        if bytes > self.max_coefficient_bytes {
            return Err(DecodeErrors::Format(format!(
                "the frame's coefficients take {bytes} bytes, over the limit of {} bytes",
                self.max_coefficient_bytes
            )));
        }
        let mut planes = [const { Vec::new() }; MAX_COMPONENTS];
        for (plane, len) in planes.iter_mut().zip(lens) {
            *plane = try_filled(value, len)?;
        }
        Ok(planes)
    }
    /// Assembles the extended XMP segments once they hold as many bytes as
    /// they declare.  They are examined then and dropped, complete or not,
    /// so that the work is linear in their number.
    #[allow(clippy::cast_possible_truncation)]
    fn reassemble_extended_xmp(&mut self) {
        let Some(first) = self.extended_xmp_segments.first() else {
            return;
        };
        if self.extended_xmp_bytes < first.total_size as usize {
            return;
        }
        let mut segments = core::mem::take(&mut self.extended_xmp_segments);
        self.extended_xmp_bytes = 0;

        // Sort by offset
        segments.sort_unstable_by_key(|a| a.offset);

        let guid = &segments[0].guid;
        let total_size = segments[0].total_size;

        // Check for consistency
        for segment in &segments {
            if &segment.guid != guid || segment.total_size != total_size {
                error!("Inconsistent Extended XMP segments");
                return;
            }
        }

        let mut rolling_offset = 0;
        let mut complete = true;

        for segment in &segments {
            if segment.offset != rolling_offset {
                // Gap or overlap
                complete = false;
                break;
            }
            rolling_offset += segment.data.len() as u32;
        }

        if complete && rolling_offset == total_size {
            let mut result = Vec::with_capacity(total_size as usize);
            for segment in &segments {
                result.extend_from_slice(&segment.data);
            }
            self.info.extended_xmp = Some(result);
            self.info.extended_xmp_guid = Some(guid.clone());
        } else {
            error!("Extended XMP segments overlap or leave gaps");
        }
    }
    /// Decode Decoder headers
    ///
    /// This routine takes care of parsing supported headers from a Decoder
    /// image
    ///
    /// # Supported Headers
    ///  - APP(0)
    ///  - SOF(O)
    ///  - DQT -> Quantization tables
    ///  - DHT -> Huffman tables
    ///  - SOS -> Start of Scan
    /// # Unsupported Headers
    ///  - SOF(n) -> Decoder images which are not baseline/progressive
    ///  - DAC -> Images using Arithmetic tables
    ///  - JPG(n)
    fn decode_headers_internal(&mut self) -> Result<(), DecodeErrors> {
        if self.headers_decoded {
            trace!("Headers decoded!");
            return Ok(());
        }

        // match output colorspace here
        // we know this will only be called once per image
        // so makes sense
        // We only care for ycbcr to rgb/rgba here
        // in case one is using another colorspace.
        // May god help you
        let out_colorspace = self.options.jpeg_get_out_colorspace();

        if matches!(
            out_colorspace,
            ColorSpace::BGR | ColorSpace::BGRA | ColorSpace::RGB | ColorSpace::RGBA
        ) {
            self.color_convert_16 = choose_ycbcr_to_rgb_convert_func(
                self.options.jpeg_get_out_colorspace(),
                &self.options,
            )
            .unwrap();
            self.color_convert_32 = choose_ycbcr_to_rgb_convert_func_32(
                self.options.jpeg_get_out_colorspace(),
                &self.options,
            );
        }
        // First two bytes should be jpeg soi marker
        let magic_bytes = self.stream.get_u16_be_err()?;

        let mut last_byte = 0;
        let mut bytes_before_marker = 0;

        if magic_bytes != 0xffd8 {
            return Err(DecodeErrors::IllegalMagicBytes(magic_bytes));
        }

        loop {
            // read a byte
            let mut m = self.stream.read_u8_err()?;

            // AND OF COURSE some images will have fill bytes in their marker
            // bitstreams because why not.
            //
            // I am disappointed as a man.
            if (m == 0xFF || m == 0) && last_byte == 0xFF {
                // This handles the edge case where
                // images have markers with fill bytes(0xFF)
                // or byte stuffing (0)
                // I.e 0xFF 0xFF 0xDA
                // and
                // 0xFF 0 0xDA
                // It should ignore those fill bytes and take 0xDA
                // I don't know why such images exist
                // but they do.
                // so this is for you (with love)
                while m == 0xFF || m == 0x0 {
                    last_byte = m;
                    m = self.stream.read_u8_err()?;
                }
            }
            // Last byte should be 0xFF to confirm existence of a marker since markers look
            // like OxFF(some marker data)
            if last_byte == 0xFF {
                let marker = Marker::from_u8(m);
                if let Some(n) = marker {
                    if bytes_before_marker > 3 {
                        if self.options.strict_mode()
                        /*No reason to use this*/
                        {
                            return Err(DecodeErrors::FormatStatic(
                                "[strict-mode]: Extra bytes between headers",
                            ));
                        }

                        error!(
                            "Extra bytes {} before marker 0xFF{:X}",
                            bytes_before_marker - 3,
                            m
                        );
                    }

                    bytes_before_marker = 0;

                    self.parse_marker_inner(n)?;

                    if !self.extended_xmp_segments.is_empty() {
                        self.reassemble_extended_xmp();
                    }

                    // break after reading the start of scan.
                    // what follows is the image data
                    if n == Marker::SOS {
                        self.resolve_input_colorspace()?;
                        trace!("Input colorspace {:?}", self.input_colorspace);
                        self.headers_decoded = true;

                        return Ok(());
                    }
                } else {
                    bytes_before_marker = 0;

                    warn!("Marker 0xFF{m:X} not known");

                    let length = self.stream.get_u16_be_err()?;

                    if length < 2 {
                        return Err(DecodeErrors::Format(format!(
                            "Found a marker with invalid length : {length}"
                        )));
                    }

                    warn!("Skipping {} bytes", length - 2);
                    self.stream.skip((length - 2) as usize)?;
                }
            }
            last_byte = m;
            bytes_before_marker += 1;
        }
        // Check if image is RGB
    }
    #[allow(clippy::too_many_lines)]
    pub(crate) fn parse_marker_inner(&mut self, m: Marker) -> Result<(), DecodeErrors> {
        match m {
            Marker::SOF(0..=2) => {
                // choose marker
                let marker = match m {
                    Marker::SOF(0 | 1) => SOFMarkers::BaselineDct,
                    Marker::SOF(2) => {
                        self.is_progressive = true;
                        SOFMarkers::ProgressiveDctHuffman
                    }
                    _ => unreachable!(),
                };

                trace!("Image encoding scheme =`{marker:?}`");
                // get components
                parse_start_of_frame(marker, self)?;
            }
            #[cfg(feature = "arith")]
            Marker::SOF(9..=10) => {
                // choose marker
                self.is_arithmetic = true;
                let marker = match m {
                    Marker::SOF(9) => SOFMarkers::ExtendedSequentialDctArithmetic,
                    Marker::SOF(10) => {
                        self.is_progressive = true;
                        self.is_arithmetic = true;
                        SOFMarkers::ProgressiveDctArithmetic
                    }
                    _ => unreachable!(),
                };

                trace!("Image encoding scheme =`{marker:?}`");
                // get components
                parse_start_of_frame(marker, self)?;
            }
            // Start of Frame Segments not supported
            Marker::SOF(v) => {
                let feature = UnsupportedSchemes::from_int(0xC0 | v);

                if let Some(feature) = feature {
                    return Err(DecodeErrors::Unsupported(feature));
                }

                return Err(DecodeErrors::Format(format!(
                    "Unsupported image format (SOF_{v})"
                )));
            }
            //APP(0) segment
            Marker::APP(0) => {
                let mut length = self.stream.get_u16_be_err()?;

                if length < 2 {
                    return Err(DecodeErrors::Format(format!(
                        "Found a marker with invalid length:{length}\n"
                    )));
                }
                // skip for now
                if length > 5 {
                    let mut buffer = [0u8; 5];
                    self.stream.read_exact_bytes(&mut buffer)?;
                    if &buffer == b"AVI1\0" {
                        self.is_mjpeg = true;
                    }
                    // Like libjpeg-turbo, a JFIF segment counts only with the
                    // 14 bytes of a JFIF header.
                    if &buffer == b"JFIF\0" && length - 2 >= 14 {
                        self.is_jfif = true;
                    }
                    length -= 5;
                }

                self.stream.skip(length.saturating_sub(2) as usize)?;

                //parse_app(buf, m, &mut self.info)?;
            }
            Marker::APP(1) => {
                parse_app1(self)?;
            }

            Marker::APP(2) => {
                parse_app2(self)?;
            }
            // Quantization tables
            Marker::DQT => {
                parse_dqt(self)?;
            }
            // Huffman tables
            Marker::DHT => {
                parse_huffman(self)?;
            }
            // Start of Scan Data
            Marker::SOS => {
                parse_sos(self)?;
            }
            Marker::EOI => return Err(DecodeErrors::FormatStatic("Premature End of image")),

            #[cfg(feature = "arith")]
            Marker::DAC => {
                parse_dac(self)?;
            }

            Marker::DNL => {
                // The frame's line count is the one its header gives (a
                // header count of zero is refused when the header is
                // read), so the count a DNL segment defines is read and
                // not used.
                if self.stream.get_u16_be_err()? != 4 {
                    return Err(DecodeErrors::FormatStatic("Bad DNL length, Corrupt JPEG"));
                }
                let lines = self.stream.get_u16_be_err()?;
                trace!("DNL marker present ({lines} lines), frame height kept");
            }
            Marker::DRI => {
                if self.stream.get_u16_be_err()? != 4 {
                    return Err(DecodeErrors::Format(
                        "Bad DRI length, Corrupt JPEG".to_string(),
                    ));
                }

                self.restart_interval = usize::from(self.stream.get_u16_be_err()?);
                trace!("DRI marker present ({})", self.restart_interval);

                self.todo = self.restart_interval;
            }
            Marker::APP(14) => {
                parse_app14(self)?;
            }
            Marker::APP(13) => {
                parse_app13(self)?;
            }
            _ => {
                warn!("Capabilities for processing marker \"{m:?}\" not implemented");

                let length = self.stream.get_u16_be_err()?;

                if length < 2 {
                    return Err(DecodeErrors::Format(format!(
                        "Found a marker with invalid length:{length}\n"
                    )));
                }
                warn!("Skipping {} bytes", length - 2);
                self.stream.skip((length - 2) as usize)?;
            }
        }
        Ok(())
    }
    /// Get the embedded ICC profile if it exists
    /// and is correct
    ///
    /// One needs not to decode the whole image to extract this,
    /// calling [`decode_headers`] for an image with an ICC profile
    /// allows you to decode this
    ///
    /// # Returns
    /// - `Some(Vec<u8>)`: The raw ICC profile of the image
    /// - `None`: May indicate an error  in the ICC profile , non-existence of
    ///   an ICC profile, or that the headers weren't decoded.
    ///
    /// [`decode_headers`]:Self::decode_headers
    #[must_use]
    pub fn icc_profile(&self) -> Option<Vec<u8>> {
        let mut marker_present: [Option<&ICCChunk>; 256] = [None; 256];

        if !self.headers_decoded {
            return None;
        }
        let num_markers = self.icc_data.len();

        if num_markers == 0 || num_markers > 255 {
            return None;
        }
        // check validity
        for chunk in &self.icc_data {
            if usize::from(chunk.num_markers) != num_markers {
                // all the lengths must match
                return None;
            }
            if chunk.seq_no == 0 {
                warn!("Zero sequence number in ICC, corrupt ICC chunk");
                return None;
            }
            if marker_present[usize::from(chunk.seq_no)].is_some() {
                // duplicate seq_no
                warn!("Duplicate sequence number in ICC, corrupt chunk");
                return None;
            }

            marker_present[usize::from(chunk.seq_no)] = Some(chunk);
        }
        let mut data = Vec::with_capacity(1000);
        // assemble the data now
        for chunk in marker_present.get(1..=num_markers).unwrap() {
            if let Some(ch) = chunk {
                data.extend_from_slice(&ch.data);
            } else {
                warn!("Missing icc sequence number, corrupt ICC chunk ");
                return None;
            }
        }

        Some(data)
    }
    /// Return the exif data for the file
    ///
    /// This returns the raw exif data starting at the
    /// TIFF header
    ///
    /// # Returns
    /// -`Some(data)`: The raw exif data, if present in the image
    /// - None: May indicate the following
    ///
    ///    1. The image doesn't have exif data
    ///    2. The image headers haven't been decoded
    #[must_use]
    pub fn exif(&self) -> Option<&Vec<u8>> {
        return self.info.exif_data.as_ref();
    }
    /// Return the XMP data for the file
    ///
    /// This returns raw XMP data starting at the XML header
    /// One needs an XML/XMP decoder to extract valuable metadata
    ///
    ///
    /// # Returns
    ///  - `Some(data)`: Raw xmp data
    ///  - `None`: May indicate the following
    ///     1. The image does not have xmp data
    ///     2. The image headers have not been decoded
    ///
    /// # Example
    ///
    /// ```no_run
    /// use zune_core::bytestream::ZCursor;
    /// use zune_jpeg::JpegDecoder;
    /// let mut decoder = JpegDecoder::new(ZCursor::new(&[]));
    /// // decode headers to extract xmp metadata if present
    /// decoder.decode_headers().unwrap();
    /// if let Some(data) = decoder.xmp(){
    ///     let stringified = String::from_utf8_lossy(data);
    ///     println!("XMP")
    /// } else{
    ///     println!("No XMP Found")
    /// }
    ///
    /// ```
    pub fn xmp(&self) -> Option<&Vec<u8>> {
        return self.info.xmp_data.as_ref();
    }
    /// Return the IPTC data for the file
    ///
    /// This returns the raw IPTC data.
    ///
    /// # Returns
    /// -`Some(data)`: The raw IPTC data, if present in the image
    /// - None: May indicate the following
    ///
    ///    1. The image doesn't have IPTC data
    ///    2. The image headers haven't been decoded
    #[must_use]
    pub fn iptc(&self) -> Option<&Vec<u8>> {
        return self.info.iptc_data.as_ref();
    }
    /// Get the output colorspace the image pixels will be decoded into
    ///
    ///
    /// # Note.
    /// This field can only be regarded after decoding headers,
    /// as markers such as Adobe APP14 may dictate different colorspaces
    /// than requested.
    ///
    /// Calling `decode_headers` is sufficient to know what colorspace the
    /// output is, if this is called after `decode` it indicates the colorspace
    /// the output is currently in
    ///
    /// Additionally, not all input->output colorspace mappings are supported
    /// but all input colorspaces can map to RGB colorspace, so that's a safe bet
    /// if one is handling image formats
    ///
    ///# Returns
    /// - `Some(Colorspace)`: If headers have been decoded, the colorspace the
    ///   output array will be in
    ///- `None
    #[must_use]
    pub fn output_colorspace(&self) -> Option<ColorSpace> {
        return if self.headers_decoded {
            Some(self.options.jpeg_get_out_colorspace())
        } else {
            None
        };
    }

    /// Decode into a pre-allocated buffer
    ///
    /// It is an error if the buffer size is smaller than
    /// [`output_buffer_size()`](Self::output_buffer_size)
    ///
    /// If the buffer is bigger than expected, we ignore the end padding bytes
    ///
    /// # Example
    ///
    /// - Read  headers and then alloc a buffer big enough to hold the image
    ///
    /// ```no_run
    /// use zune_core::bytestream::ZCursor;
    /// use zune_jpeg::JpegDecoder;
    /// let mut decoder = JpegDecoder::new(ZCursor::new(&[]));
    /// // before we get output, we must decode the headers to get width
    /// // height, and input colorspace
    /// decoder.decode_headers().unwrap();
    ///
    /// let mut out = vec![0;decoder.output_buffer_size().unwrap()];
    /// // write into out
    /// decoder.decode_into(&mut out).unwrap();
    /// ```
    ///
    ///
    pub fn decode_into(&mut self, out: &mut [u8]) -> Result<(), DecodeErrors> {
        self.decode_headers_internal()?;

        let expected_size = self.output_buffer_size().unwrap();

        if out.len() < expected_size {
            // too small of a size
            return Err(DecodeErrors::TooSmallOutput(expected_size, out.len()));
        }

        // ensure we don't touch anyone else's scratch space
        let out_len = core::cmp::min(out.len(), expected_size);
        let out = &mut out[0..out_len];

        self.intact_rows = usize::from(self.info.height);
        self.components_coded = 0;
        self.coefficient_precision = [[u8::MAX; 64]; MAX_COMPONENTS];

        if self.is_arithmetic {
            #[cfg(feature = "arith")]
            {
                if self.is_progressive {
                    self.decode_mcu_ycbcr_progressive::<BitStreamArithmetic>(out)
                } else {
                    self.decode_mcu_ycbcr_baseline::<BitStreamArithmetic>(out)
                }
            }
            #[cfg(not(feature = "arith"))]
            unreachable!();
        } else if self.is_progressive {
            self.decode_mcu_ycbcr_progressive::<BitStreamHuffman>(out)
        } else {
            self.decode_mcu_ycbcr_baseline::<BitStreamHuffman>(out)
        }
    }

    /// The number of leading image rows the last decode produced from
    /// entropy-coded data that was all present and well formed.
    ///
    /// It is the image height after a decode of a complete stream, with or
    /// without its EOI marker.  It is smaller when a scan's data ended
    /// (at the end of the input, or at a marker) before the scan's last
    /// block, when the entropy decoder met an error that a decode that is
    /// not [strict](DecoderOptions::strict_mode) carries on from, or when a
    /// component was never coded: the rows from this one on were then
    /// decoded from made-up bits or left as they were.  For a frame in
    /// several scans it is the smallest count over the scans, and zero
    /// when the scans stop before every coefficient of a progressive frame
    /// has been coded to its full precision.
    ///
    /// An arithmetic-coded scan that stops at a marker short of its blocks
    /// is not detected (an arithmetic decoder reads zeros past a marker as
    /// a matter of course).
    ///
    /// Zero before a decode, and meaningless after one that returned an
    /// error.
    #[must_use]
    pub const fn intact_rows(&self) -> usize {
        self.intact_rows
    }

    /// Records that the scan in progress is incomplete or damaged from its
    /// block row `row` on.
    pub(crate) fn note_incomplete(&mut self, row: usize) {
        self.intact_rows = self
            .intact_rows
            .min(row.saturating_mul(self.scan_row_height));
    }

    /// Starts the status of a scan of `rows` block rows: records its
    /// components as coded and the image rows a block row spans.
    pub(crate) fn note_scan(&mut self, rows: usize) {
        let scan = &self.z_order[..usize::from(self.num_scans).min(MAX_COMPONENTS)];
        for &k in scan {
            if k < 8 {
                self.components_coded |= 1 << k;
            }
        }
        // A scan of one component has block rows of that component, which
        // span `8 * v_max / vertical_sample` image rows (rounded down, so
        // that no row is counted intact that is not); any other scan has
        // rows of MCUs.  A count of rows that is neither (a frame decoded
        // to gray with its rows regrouped) divides the height evenly.
        let mcu_rows = 8 * self.v_max.max(1);
        let component = match scan {
            [k] => self.components.get(*k),
            _ => None,
        };
        let component_rows = component
            .map(|c| (usize::from(self.info.height) * c.vertical_sample).div_ceil(mcu_rows));
        self.scan_row_height = if component_rows == Some(rows) {
            mcu_rows / component.map_or(1, |c| c.vertical_sample.max(1))
        } else if rows == self.mcu_y {
            mcu_rows
        } else {
            usize::from(self.info.height) / rows.max(1)
        }
        .max(1);
    }

    /// Whether the current scan has a component that an earlier scan of
    /// the frame coded.
    pub(crate) fn scan_repeats_component(&self) -> bool {
        self.z_order[..usize::from(self.num_scans).min(MAX_COMPONENTS)]
            .iter()
            .any(|&k| k < 8 && self.components_coded & (1 << k) != 0)
    }

    /// Records the coefficients of the progressive scan about to be
    /// decoded as coded down to its point transform.
    pub(crate) fn note_scan_precision(&mut self) {
        let (first, last) = (usize::from(self.spec_start), usize::from(self.spec_end));
        for &k in &self.z_order[..usize::from(self.num_scans).min(MAX_COMPONENTS)] {
            let Some(precision) = self.coefficient_precision.get_mut(k) else {
                continue;
            };
            for p in precision.iter_mut().take(last + 1).skip(first) {
                *p = (*p).min(self.succ_low);
            }
        }
    }

    /// Counts no row as intact when the scans decoded leave a component
    /// uncoded or, in a progressive frame, a coefficient short of its
    /// full precision.
    pub(crate) fn note_uncoded_components(&mut self) {
        let components = self.components.len().min(MAX_COMPONENTS);
        let complete = if self.is_progressive {
            self.coefficient_precision[..components]
                .iter()
                .all(|precision| precision.iter().all(|&p| p == 0))
        } else {
            u16::from(self.components_coded) == (1_u16 << components) - 1
        };
        if !complete {
            self.intact_rows = 0;
        }
    }

    /// Read only headers from a jpeg image buffer
    ///
    /// This allows you to extract important information like
    /// image width and height without decoding the full image
    ///
    /// # Examples
    /// ```no_run
    /// use zune_core::bytestream::ZCursor;
    /// use zune_jpeg::{JpegDecoder};
    ///
    /// let img_data = std::fs::read("a_valid.jpeg").unwrap();
    /// let mut decoder = JpegDecoder::new(ZCursor::new(&img_data));
    /// decoder.decode_headers().unwrap();
    ///
    /// println!("Total decoder dimensions are : {:?} pixels",decoder.dimensions());
    /// println!("Number of components in the image are {}", decoder.info().unwrap().components);
    /// ```
    /// # Errors
    /// See DecodeErrors enum for list of possible errors during decoding
    pub fn decode_headers(&mut self) -> Result<(), DecodeErrors> {
        self.decode_headers_internal()?;
        Ok(())
    }
    /// Create a new decoder with the specified options to be used for decoding
    /// an image
    ///
    /// # Arguments
    /// - `buf`: The input buffer from where we will pull in compressed jpeg bytes from
    /// - `options`: Options specific to this decoder instance
    #[must_use]
    pub fn new_with_options(buf: T, options: DecoderOptions) -> JpegDecoder<T> {
        JpegDecoder::default(options, buf)
    }

    /// Set up-sampling routines in case an image is down sampled
    pub(crate) fn set_upsampling(&mut self) {
        // no sampling, return early
        // check if horizontal max ==1
        if self.h_max == self.v_max && self.h_max == 1 {
            return;
        }
        // A decode at a reduced size has every component on the frame's
        // sample grid, by the size of its blocks.
        if self.block != 8 {
            return;
        }

        for comp in &mut self.components {
            let hs = self.h_max / comp.horizontal_sample;
            let vs = self.v_max / comp.vertical_sample;
            // The horizontal triangle filter is used for components more
            // than two samples wide, counting visible samples, not padding;
            // narrower ones are box-duplicated.
            let visible_width =
                (usize::from(self.info.width) * comp.horizontal_sample).div_ceil(self.h_max);

            let samp_factor = match (hs, vs) {
                (1, 1) => {
                    comp.sample_ratio = SampleRatios::None;
                    upsample_no_op
                }
                (2, 1) if visible_width > 2 => {
                    comp.sample_ratio = SampleRatios::H;
                    choose_horizontal_samp_function(&self.options)
                }
                (1, 2) => {
                    comp.sample_ratio = SampleRatios::V;
                    choose_v_samp_function(&self.options)
                }
                (2, 2) if visible_width > 2 => {
                    comp.sample_ratio = SampleRatios::HV;
                    choose_hv_samp_function(&self.options)
                }
                (hs, vs) => {
                    comp.sample_ratio = SampleRatios::Generic(hs, vs);
                    generic_sampler()
                }
            };
            comp.setup_upsample_scanline();
            comp.up_sampler = samp_factor;
        }
    }
    /// Asks for the image at `1 / denominator` of the frame's size along
    /// each axis, `denominator` being 1, 2, 4 or 8 (any other value is
    /// taken as 1).  Call it before decoding.
    ///
    /// Each block is transformed to `8 / denominator` samples a side, each
    /// the mean of the square of samples it stands for in the transform
    /// to 8 × 8 (before that transform's rounding and clamping).  A
    /// component sampled at `1 / r` of the frame's highest rate along both
    /// axes has blocks `r` times that size, so that every component is
    /// decoded on one grid and none is up-sampled; its samples are those
    /// of its own blocks averaged `denominator / r` a side, or transformed
    /// in full when that is 1.  The decoded image is therefore not the
    /// full decode averaged: the chroma of a subsampled frame is not
    /// up-sampled first, and no sample is clamped before it is averaged.
    ///
    /// The frame is decoded in full whatever was asked for when a
    /// component is sampled at different fractions of the highest rate
    /// along the two axes (4:2:2, 4:4:0), or at too low a rate for its
    /// blocks to stay within 8 samples: [`Self::scale_denominator`] tells,
    /// once the headers are read.  A frame whose width or height is not a
    /// multiple of the denominator has a last column or row that averages
    /// the encoder's padding with the image.
    pub fn set_scale_denominator(&mut self, denominator: u8) {
        self.scale_request = match denominator {
            2 | 4 | 8 => denominator,
            _ => 1,
        };
    }

    /// The denominator the decode uses: the one given to
    /// [`Self::set_scale_denominator`] when the frame can be decoded at
    /// that size, else 1.  Meaningful once the headers are read.
    #[must_use]
    pub fn scale_denominator(&self) -> u8 {
        match self.base_block() {
            4 => 2,
            2 => 4,
            1 => 8,
            _ => 1,
        }
    }

    /// The width and height of the decoded image: the frame's divided by
    /// [`Self::scale_denominator`], rounded up.  `None` before the headers
    /// are read.
    #[must_use]
    pub fn scaled_dimensions(&self) -> Option<(usize, usize)> {
        self.headers_decoded.then(|| self.scaled_size())
    }

    /// See [`Self::scaled_dimensions`].
    pub(crate) fn scaled_size(&self) -> (usize, usize) {
        let block = self.base_block();
        (
            (usize::from(self.info.width) * block).div_ceil(8),
            (usize::from(self.info.height) * block).div_ceil(8),
        )
    }

    /// Samples along a side of a decoded block of a component sampled at
    /// the frame's highest rate: 8 for a decode in full, else
    /// `8 / scale_request` when the frame's sampling factors allow it.
    pub(crate) fn base_block(&self) -> usize {
        let block = 8 / usize::from(self.scale_request.max(1));
        if block == 8 {
            return 8;
        }
        let h_max = self
            .components
            .iter()
            .map(|c| c.horizontal_sample)
            .max()
            .unwrap_or(1);
        let v_max = self
            .components
            .iter()
            .map(|c| c.vertical_sample)
            .max()
            .unwrap_or(1);
        // A frame of one component is decoded as unsampled whatever its
        // factors (see `reset_params`).
        if self.components.len() == 1 {
            return block;
        }
        // Gray out of a YCbCr frame decodes its first component alone.
        let luma_only = self.options.jpeg_get_out_colorspace() == ColorSpace::Luma
            && self.input_colorspace == ColorSpace::YCbCr;
        let decoded = if luma_only { 1 } else { self.components.len() };
        for component in &self.components[..decoded] {
            let (h, v) = (component.horizontal_sample, component.vertical_sample);
            if h == 0 || v == 0 || h_max % h != 0 || v_max % v != 0 {
                return 8;
            }
            let ratio = h_max / h;
            if ratio != v_max / v || block * ratio > 8 {
                return 8;
            }
        }
        block
    }

    /// The width of a decoded row and the samples a row of each component
    /// buffer holds.
    pub(crate) fn output_row_layout(&self) -> (usize, usize) {
        if self.block == 8 {
            let width = usize::from(self.info.width);
            (
                width,
                crate::misc::calculate_padded_width(width, self.info.sample_ratio),
            )
        } else {
            // Every component is decoded on the same grid.
            (
                self.scaled_size().0,
                self.components.first().map_or(0, |c| c.width_stride),
            )
        }
    }

    #[must_use]
    /// Get the width of the image as a u16
    ///
    /// The width lies between 1 and 65535
    pub(crate) fn width(&self) -> u16 {
        self.info.width
    }

    /// Get the height of the image as a u16
    ///
    /// The height lies between 1 and 65535
    #[must_use]
    pub(crate) fn height(&self) -> u16 {
        self.info.height
    }

    /// Get image dimensions as a tuple of width and height
    /// or `None` if the image hasn't been decoded.
    ///
    /// These are the frame's, whatever size the image is decoded at (see
    /// [`Self::scaled_dimensions`]).
    ///
    /// # Returns
    /// - `Some(width,height)`: Image dimensions
    /// -  None : The image headers haven't been decoded
    #[must_use]
    pub const fn dimensions(&self) -> Option<(usize, usize)> {
        return if self.headers_decoded {
            Some((self.info.width as usize, self.info.height as usize))
        } else {
            None
        };
    }
}

#[derive(Default, Clone, Eq, PartialEq, Debug)]
pub struct GainMapInfo {
    pub data: Vec<u8>,
}

#[derive(Default, Clone, Eq, PartialEq, Debug)]
pub(crate) struct ExtendedXmpSegment {
    pub(crate) offset: u32,
    pub(crate) total_size: u32,
    pub(crate) guid: Vec<u8>,
    pub(crate) data: Vec<u8>,
}

/// A struct representing Image Information
#[derive(Default, Clone, Eq, PartialEq)]
#[allow(clippy::module_name_repetitions)]
pub struct ImageInfo {
    /// Width of the image
    pub width: u16,
    /// Height of image
    pub height: u16,
    /// PixelDensity
    pub pixel_density: u8,
    /// Start of frame markers
    pub sof: SOFMarkers,
    /// Horizontal sample
    pub x_density: u16,
    /// Vertical sample
    pub y_density: u16,
    /// Number of components
    pub components: u8,
    /// Gain Map information, useful for
    /// UHDR images; that of the first segment that has any
    pub gain_map_info: Vec<GainMapInfo>,
    /// Multi picture information, useful for
    /// UHDR images
    pub multi_picture_information: Option<Vec<u8>>,
    /// Exif Data
    pub exif_data: Option<Vec<u8>>,
    /// XMP Data
    pub xmp_data: Option<Vec<u8>>,
    /// IPTC Data
    pub iptc_data: Option<Vec<u8>>,
    /// Extended XMP Data
    pub extended_xmp: Option<Vec<u8>>,
    /// Extended XMP Guid
    pub extended_xmp_guid: Option<Vec<u8>>,
    /// Image sub-sampling ratio
    pub sample_ratio: SampleRatios,
    /// The offset at which Multi picture information was found
    pub multi_picture_information_offset: Option<u64>,
}

impl ImageInfo {
    /// Set width of the image
    ///
    /// Found in the start of frame
    pub(crate) fn set_width(&mut self, width: u16) {
        self.width = width;
    }

    /// Set height of the image
    ///
    /// Found in the start of frame
    pub(crate) fn set_height(&mut self, height: u16) {
        self.height = height;
    }

    /// Set the image density
    ///
    /// Found in the start of frame
    pub(crate) fn set_density(&mut self, density: u8) {
        self.pixel_density = density;
    }

    /// Set image Start of frame marker
    ///
    /// found in the Start of frame header
    pub(crate) fn set_sof_marker(&mut self, marker: SOFMarkers) {
        self.sof = marker;
    }

    /// Set image x-density(dots per pixel)
    ///
    /// Found in the APP(0) marker
    #[allow(dead_code)]
    pub(crate) fn set_x(&mut self, sample: u16) {
        self.x_density = sample;
    }

    /// Set image y-density
    ///
    /// Found in the APP(0) marker
    #[allow(dead_code)]
    pub(crate) fn set_y(&mut self, sample: u16) {
        self.y_density = sample;
    }
}
