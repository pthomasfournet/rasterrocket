/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

#![allow(
    clippy::if_not_else,
    clippy::similar_names,
    clippy::inline_always,
    clippy::doc_markdown,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]

//! This file exposes a single struct that can decode a huffman encoded
//! Bitstream in a JPEG file
//!
//! This code is optimized for speed.
//! It's meant to be super duper super fast, because everyone else depends on this being fast.
//! It's (annoyingly) serial hence we cant use parallel bitstreams(it's variable length coding.)
//!
//! Furthermore, on the case of refills, we have to do bytewise processing because the standard decided
//! that we want to support markers in the middle of streams(seriously few people use RST markers).
//!
//! So we pull in all optimization steps:
//! - use `inline[always]`? ✅ ,
//! - pre-execute most common cases ✅,
//! - add random comments ✅
//! -  fast paths ✅.
//!
//! Speed-wise: It is probably the fastest JPEG BitStream decoder to ever sail the seven seas because of
//! a couple of optimization tricks.
//! 1. Fast refills from libjpeg-turbo
//! 2. As few as possible branches in decoder fast paths.
//! 3. Accelerated AC table decoding borrowed from stb_image.h written by Fabian Gissen (@ rygorous),
//!    improved by me to handle more cases.
//! 4. Safe and extensible routines(e.g. cool ways to eliminate bounds check)
//! 5. No unsafe here
//!
//! Readability comes as a second priority(I tried with variable names this time, and we are wayy better than libjpeg).
//!
//! Anyway if you are reading this it means your cool and I hope you get whatever part of the code you are looking for
//! (or learn something cool)
//!
//! Knock yourself out.
use alloc::format;
use alloc::string::ToString;

use zune_core::bytestream::{ZByteReaderTrait, ZReader};
use zune_core::log::warn;

use crate::decoder::EntropyTables;
use crate::errors::DecodeErrors;
use crate::huffman::{HuffmanTable, HUFF_LOOKAHEAD};
use crate::marker::Marker;
use crate::mcu::DCT_BLOCK;
use crate::misc::UN_ZIGZAG;

macro_rules! decode_huff {
    ($stream:tt,$symbol:tt,$table:tt) => {
        let mut code_length = $symbol >> HUFF_LOOKAHEAD;

        ($symbol) &= (1 << HUFF_LOOKAHEAD) - 1;

        if code_length > i32::from(HUFF_LOOKAHEAD)
        {
            // if the symbol cannot be resolved in the first HUFF_LOOKAHEAD bits,
            // we know it lies somewhere between HUFF_LOOKAHEAD and 16 bits since jpeg imposes 16 bit
            // limit, we can therefore look 16 bits ahead and try to resolve the symbol
            // starting from 1+HUFF_LOOKAHEAD bits.
            $symbol = ($stream).peek_bits::<16>() as i32;
            // (Credits to Sean T. Barrett stb library for this optimization)
            // maxcode is pre-shifted 16 bytes long so that it has (16-code_length)
            // zeroes at the end hence we do not need to shift in the inner loop.
            while code_length < 17{
                if $symbol < $table.maxcode[code_length as usize]  {
                    break;
                }
                code_length += 1;
            }

            if code_length == 17{
                // No code matches: an error, or 17 bits read as a zero symbol.
                ($stream).invalid_code($symbol)?;
                $symbol = 0;
            } else {
                $symbol >>= (16-code_length);
                ($symbol) = i32::from(
                    ($table).values
                        [(($symbol + ($table).offset[code_length as usize]) & 0xFF) as usize],
                );
            }
        }
        if code_length> i32::from(($stream).bits_left){
            return Err(DecodeErrors::Format(format!("Code length {code_length}  more than bits left {}",($stream).bits_left)))
        }
        // drop bits read
        ($stream).drop_bits(code_length as u8);
    };
}

/// The error of a strict decode whose scan stops at a marker too early.
pub(crate) const PREMATURE_MARKER: &str = "Premature marker in JPEG scan";

/// A common `BitStream` interface abstracting both Huffman and Arithmetic bitstream decoding
pub(crate) trait BitStream {
    type DCEntropyTable;
    type ACEntropyTable;

    fn new() -> Self;

    /// Create a new Bitstream for progressive decoding
    fn new_progressive(al: u8, spec_start: u8, spec_end: u8) -> Self;

    /// Whether malformed entropy-coded data that a decode otherwise carries
    /// on from is an error.
    fn set_strict(&mut self, _strict: bool) {}

    fn get_dc_table(
        tables: &mut EntropyTables,
        dc_pos: usize,
    ) -> Result<&mut Self::DCEntropyTable, DecodeErrors>;
    fn get_ac_table(
        tables: &mut EntropyTables,
        ac_pos: usize,
    ) -> Result<&mut Self::ACEntropyTable, DecodeErrors>;
    fn get_dc_ac_tables(
        tables: &mut EntropyTables,
        dc_pos: usize,
        ac_pos: usize,
    ) -> Result<(&mut Self::DCEntropyTable, &mut Self::ACEntropyTable), DecodeErrors>;

    fn reset_arith_tables(tables: &mut EntropyTables);

    fn refill<T>(&mut self, reader: &mut ZReader<T>) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait;

    #[allow(clippy::too_many_arguments)]
    fn decode_mcu_block<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &mut Self::DCEntropyTable,
        ac_table: &mut Self::ACEntropyTable,
        qt_table: &[i32; DCT_BLOCK],
        block: &mut [i32; 64],
        dc_prediction: &mut i32,
        last_dc_diff: &mut i32,
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait;

    fn discard_mcu_block<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &mut Self::DCEntropyTable,
        ac_table: &mut Self::ACEntropyTable,
        last_dc_diff: &mut i32,
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait;

    fn decode_prog_dc_first<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &mut Self::DCEntropyTable,
        block: &mut i16,
        dc_prediction: &mut i32,
        last_dc_diff: &mut i32,
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait;

    fn decode_prog_dc_refine<T>(
        &mut self,
        reader: &mut ZReader<T>,
        block: &mut i16,
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait;

    fn decode_mcu_ac_first<T>(
        &mut self,
        reader: &mut ZReader<T>,
        ac_table: &mut Self::ACEntropyTable,
        block: &mut [i16; 64],
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait;

    fn decode_mcu_ac_refine<T>(
        &mut self,
        reader: &mut ZReader<T>,
        table: &mut Self::ACEntropyTable,
        block: &mut [i16; 64],
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait;

    fn update_progressive_params(&mut self, _ah: u8, al: u8, spec_start: u8, spec_end: u8);

    fn reset(&mut self);

    fn overread_by(&self) -> usize;

    /// True if we have seen end of image marker.
    /// Don't read anything after that.
    fn seen_eoi(&mut self) -> &mut bool;

    /// Did we find a marker(RST/EOF) during decoding?
    fn marker(&mut self) -> &mut Option<Marker>;

    /// Whether the data ran out before the last block that was decoded, in
    /// a decode that carries on: every block up to the next restart marker
    /// is missing.
    fn data_missing(&self) -> bool {
        false
    }

    /// Drops the bits read ahead of a restart boundary at which the stream
    /// has no restart marker; they belong to no block.
    fn discard_buffered_bits(&mut self) {}

    fn eob_run(&mut self) -> &mut i32;

    /// The bits of the stream left in the buffer, made-up ones not counted.
    fn bits_left(&self) -> u8;

    /// Whether a marker with no bits left means the entropy-coded data is
    /// used up.  It does for Huffman data; an arithmetic decoder reads zero
    /// bytes after a marker until the scan is complete, and its
    /// `bits_left()` is a shift counter that is zero between any two bytes.
    fn marker_ends_data() -> bool;

    /// Whether decoding has consumed bits that are not in the stream since
    /// the last call: the stream ended, or a marker came, before the
    /// entropy-coded data that was decoded.  Clears the record.
    fn take_data_short(&mut self) -> bool;
}

/// A `BitStream` struct, a bit by bit reader with super powers
///
#[rustfmt::skip]
pub(crate) struct BitStreamHuffman {
    /// A MSB type buffer that is used for some certain operations
    buffer:              u64,
    /// A TOP  aligned MSB type buffer that is used to accelerate some operations like
    /// peek_bits and get_bits.
    ///
    /// By top aligned, I mean the top bit (63) represents the top bit in the buffer.
    aligned_buffer:      u64,
    /// Tell us the bits left the two buffer
    bits_left:           u8,
    /// Did we find a marker(RST/EOF) during decoding?
    marker:              Option<Marker>,
    /// An i16 with the bit corresponding to successive_low set to 1, others 0.
    successive_low_mask: i16,
    spec_start:          u8,
    spec_end:            u8,
    eob_run:             i32,/// Did we find a marker(RST/EOF) during decoding?
    overread_by:         usize,
    /// True if we have seen end of image marker.
    /// Don't read anything after that.
    seen_eoi:            bool,
    /// Bits appended to the buffer that are not in the stream (zeros past
    /// a marker or the end of the data) since the last reset.  They are
    /// the buffer's lowest bits, so one of them has been consumed exactly
    /// when `bits_left` is smaller.  The count is 64 bits wide: a scan of
    /// a frame of the largest dimensions decoded wholly from fill bits
    /// stays below 2^40 of them.
    fill_bits:           u64,
    /// A fill bit was consumed before a reset, or malformed data was
    /// carried on from.
    data_short:          bool,
    /// See [`BitStream::set_strict`].
    strict:              bool,
    /// Whether damaged data is decoded as libjpeg does, for a sequential
    /// frame in a decode that is not strict: an invalid code is a zero
    /// symbol, and data that ends early is followed by zero bits.
    recovers:            bool,
}

impl BitStreamHuffman {
    /// Appends 32 zero bits that are not in the stream, counted as such.
    /// The buffer holds fewer than 32 bits.
    #[inline]
    fn append_fill_bits(&mut self) {
        self.buffer <<= 32;
        self.bits_left += 32;
        self.fill_bits += 32;
        self.aligned_buffer = self.buffer << (64 - self.bits_left);
    }

    /// Acts on 16 bits that begin no code of the table: an error unless the
    /// decode recovers, which takes 17 bits as a zero symbol (a DC
    /// difference of zero, the end of a block) and counts the data as
    /// damaged.
    #[cold]
    fn invalid_code(&mut self, bits: i32) -> Result<(), DecodeErrors> {
        if !self.recovers {
            return Err(DecodeErrors::Format(format!(
                "Bad Huffman Code 0x{bits:X}, corrupt JPEG"
            )));
        }
        self.data_short = true;
        Ok(())
    }

    /// Whether the scan has no bit left for the block about to be decoded,
    /// which is an error in a strict decode.
    #[inline(always)]
    fn check_data_left(&self) -> Result<(), DecodeErrors> {
        if self.strict
            && u64::from(self.bits_left) <= self.fill_bits
            && (self.marker.is_some() || self.seen_eoi)
        {
            return Err(DecodeErrors::FormatStatic(PREMATURE_MARKER));
        }
        Ok(())
    }

    /// The zig-zag position of an AC coefficient whose run ends at `pos`.
    /// A run that ends past the last coefficient of the block is malformed:
    /// a strict decode fails, any other puts the coefficient on the last
    /// position and counts the data as damaged.
    #[inline(always)]
    fn ac_position(&mut self, pos: usize) -> Result<usize, DecodeErrors> {
        if pos <= 63 {
            return Ok(pos);
        }
        self.ac_run_past_block()
    }

    /// The next correction bit of a successive-approximation refinement.
    /// A refill that stops at a marker with no bit left is followed by one
    /// that supplies counted fill bits (the marker being recorded), so a
    /// correction bit read past the scan's data is a fill bit, as every
    /// other bit read there, and the block's rows are not counted intact.
    #[inline(always)]
    fn refine_bit<T>(&mut self, reader: &mut ZReader<T>) -> Result<u8, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        if self.bits_left < 1 {
            self.refill(reader)?;
            if self.bits_left < 1 {
                self.refill(reader)?;
            }
        }
        Ok(self.get_bit())
    }

    #[cold]
    fn ac_run_past_block(&mut self) -> Result<usize, DecodeErrors> {
        if self.strict {
            return Err(DecodeErrors::FormatStatic(
                "AC coefficient run past the end of the block",
            ));
        }
        self.data_short = true;
        Ok(63)
    }

    /// [`BitStream::refill`] within eight bytes of the end of the input:
    /// the same bytes into the buffer, with those read past the end (zeros
    /// the input does not hold) counted in `overread_by` and `fill_bits`.
    #[cold]
    #[inline(never)]
    fn refill_tail<T>(&mut self, reader: &mut ZReader<T>) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        for _ in 0..4 {
            let past_end = reader.eof()?;
            let byte = u64::from(reader.read_u8());
            if past_end {
                self.overread_by += 1;
                self.fill_bits += 8;
            }
            self.buffer = (self.buffer << 8) | byte;
            self.bits_left += 8;
            if byte != 0xFF {
                continue;
            }
            // A stuffed zero follows a data byte of 0xFF; anything else is
            // a marker, after any number of 0xFF fill bytes.
            let mut made_up = reader.eof()?;
            let mut next_byte = reader.read_u8();
            while next_byte == 0xFF {
                made_up = reader.eof()?;
                next_byte = reader.read_u8();
            }
            if next_byte == 0x00 {
                // A zero read past the end is no stuffed byte: the input
                // does not say whether the 0xFF is data or begins a marker,
                // so its bits count as made up.
                if made_up {
                    self.overread_by += 1;
                    self.fill_bits += 8;
                }
                continue;
            }
            // The 0xFF belongs to the marker, not to the data.
            self.buffer >>= 8;
            self.bits_left -= 8;
            if self.bits_left != 0 {
                self.aligned_buffer = self.buffer << (64 - self.bits_left);
            }
            let marker = Marker::from_u8(next_byte);
            self.marker = marker;
            if let Some(Marker::UNKNOWN(_)) = marker {
                return Err(DecodeErrors::Format(
                    "Unknown marker in bit stream".to_string(),
                ));
            }
            if next_byte == 0xD9 {
                // As in `refill`: a byte of zeros after an EOI.
                self.buffer <<= 8;
                self.bits_left += 8;
                self.fill_bits += 8;
                self.aligned_buffer = self.buffer << (64 - self.bits_left);
            }
            if self.recovers && self.bits_left < 32 {
                self.append_fill_bits();
            }
            return Ok(false);
        }
        self.aligned_buffer = self.buffer << (64 - self.bits_left);
        Ok(true)
    }

    /// Get a single bit from the bitstream
    fn get_bit(&mut self) -> u8 {
        let k = (self.aligned_buffer >> 63) as u8;
        // discard a bit
        self.drop_bits(1);
        return k;
    }

    /// Peek `look_ahead` bits ahead without discarding them from the buffer
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation)]
    const fn peek_bits<const LOOKAHEAD: u8>(&self) -> i32 {
        (self.aligned_buffer >> (64 - LOOKAHEAD)) as i32
    }

    /// Discard the next `N` bits without checking
    #[inline]
    fn drop_bits(&mut self, n: u8) {
        // PS: Its a good check, but triggers fuzzer and a lot of false positives
        //debug_assert!(self.bits_left >= n);
        //self.bits_left -= n;
        self.bits_left = self.bits_left.saturating_sub(n);
        self.aligned_buffer <<= n;
    }

    /// Read `n_bits` from the buffer  and discard them
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation)]
    fn get_bits(&mut self, n_bits: u8) -> i32 {
        let mask = (1_u64 << n_bits) - 1;

        self.aligned_buffer = self.aligned_buffer.rotate_left(u32::from(n_bits));
        let bits = (self.aligned_buffer & mask) as i32;
        self.bits_left = self.bits_left.wrapping_sub(n_bits);
        bits
    }

    /// Decode the DC coefficient in a MCU block.
    ///
    /// The decoded coefficient is written to `dc_prediction`
    ///
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::unwrap_used
    )]
    #[inline(always)]
    fn decode_dc<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &HuffmanTable,
        dc_prediction: &mut i32,
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        let (mut symbol, r);

        if self.bits_left < 32 {
            self.refill(reader)?;
        }
        // look a head HUFF_LOOKAHEAD bits into the bitstream
        symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
        symbol = dc_table.lookup[symbol as usize];

        decode_huff!(self, symbol, dc_table);

        if symbol != 0 {
            r = self.get_bits(symbol as u8);
            symbol = huff_extend(r, symbol);
        }
        // Update DC prediction
        *dc_prediction = dc_prediction.wrapping_add(symbol);

        return Ok(true);
    }

    /// Like `decode_dc` but we do not need the result of the component, we only want to remove it
    /// from the bitstream of the MCU.
    fn discard_dc<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &HuffmanTable,
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        let mut symbol;

        if self.bits_left < 32 {
            self.refill(reader)?;
        }
        // look a head HUFF_LOOKAHEAD bits into the bitstream
        symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
        symbol = dc_table.lookup[symbol as usize];

        decode_huff!(self, symbol, dc_table);

        if symbol != 0 {
            let _ = self.get_bits(symbol as u8);
        }

        return Ok(true);
    }
}

impl BitStream for BitStreamHuffman {
    type DCEntropyTable = HuffmanTable;
    type ACEntropyTable = HuffmanTable;

    #[inline(always)]
    fn get_dc_table(
        tables: &mut EntropyTables,
        dc_pos: usize,
    ) -> Result<&mut Self::DCEntropyTable, DecodeErrors> {
        let dc_table = tables
            .dc_huffman
            .get_mut(dc_pos)
            .ok_or_else(|| {
                DecodeErrors::Format(format!("No huffman table for DC component: {dc_pos}"))
            })?
            .as_mut()
            .ok_or_else(|| {
                DecodeErrors::Format(format!(
                    "DC Huffman table at index {dc_pos} not initialized"
                ))
            })?;

        Ok(dc_table)
    }

    #[inline(always)]
    fn get_ac_table(
        tables: &mut EntropyTables,
        ac_pos: usize,
    ) -> Result<&mut Self::ACEntropyTable, DecodeErrors> {
        let ac_table = tables
            .ac_huffman
            .get_mut(ac_pos)
            .ok_or_else(|| {
                DecodeErrors::Format(format!("No huffman table for AC component: {ac_pos}"))
            })?
            .as_mut()
            .ok_or_else(|| {
                DecodeErrors::Format(format!(
                    "AC Huffman table at index {ac_pos} not initialized"
                ))
            })?;

        Ok(ac_table)
    }
    #[inline(always)]
    fn get_dc_ac_tables(
        tables: &mut EntropyTables,
        dc_pos: usize,
        ac_pos: usize,
    ) -> Result<(&mut Self::DCEntropyTable, &mut Self::ACEntropyTable), DecodeErrors> {
        let dc_table = tables
            .dc_huffman
            .get_mut(dc_pos)
            .ok_or_else(|| {
                DecodeErrors::Format(format!("No huffman table for DC component: {dc_pos}"))
            })?
            .as_mut()
            .ok_or_else(|| {
                DecodeErrors::Format(format!(
                    "DC Huffman table at index {dc_pos} not initialized"
                ))
            })?;

        let ac_table = tables
            .ac_huffman
            .get_mut(ac_pos)
            .ok_or_else(|| {
                DecodeErrors::Format(format!("No huffman table for AC component: {ac_pos}"))
            })?
            .as_mut()
            .ok_or_else(|| {
                DecodeErrors::Format(format!(
                    "AC Huffman table at index {ac_pos} not initialized"
                ))
            })?;

        Ok((dc_table, ac_table))
    }

    #[inline(always)]
    fn reset_arith_tables(_: &mut EntropyTables) {
        // do nothing
    }

    /// Create a new BitStream
    #[rustfmt::skip]
    #[inline(always)]
    fn new() -> BitStreamHuffman {
        BitStreamHuffman {
            buffer:              0,
            aligned_buffer:      0,
            bits_left:           0,
            marker:              None,
            successive_low_mask: 1,
            spec_start:          0,
            spec_end:            0,
            eob_run:             0,
            overread_by:         0,
            seen_eoi:            false,
            fill_bits:           0,
            data_short:          false,
            strict:              false,
            recovers:            true,
        }
    }

    /// Create a new Bitstream for progressive decoding
    #[allow(clippy::redundant_field_names)]
    #[rustfmt::skip]
    #[inline(always)]
    fn new_progressive(al: u8, spec_start: u8, spec_end: u8) -> BitStreamHuffman {
        BitStreamHuffman {
            buffer:              0,
            aligned_buffer:      0,
            bits_left:           0,
            marker:              None,
            successive_low_mask: 1i16 << al,
            spec_start:          spec_start,
            spec_end:            spec_end,
            eob_run:             0,
            overread_by:         0,
            seen_eoi:            false,
            fill_bits:           0,
            data_short:          false,
            strict:              false,
            recovers:            false,
        }
    }

    fn set_strict(&mut self, strict: bool) {
        self.strict = strict;
        self.recovers &= !strict;
    }

    #[inline(always)]
    fn overread_by(&self) -> usize {
        self.overread_by
    }
    #[inline(always)]
    fn seen_eoi(&mut self) -> &mut bool {
        &mut self.seen_eoi
    }
    #[inline(always)]
    fn marker(&mut self) -> &mut Option<Marker> {
        &mut self.marker
    }
    #[inline(always)]
    fn eob_run(&mut self) -> &mut i32 {
        &mut self.eob_run
    }
    #[inline(always)]
    fn bits_left(&self) -> u8 {
        u64::from(self.bits_left).saturating_sub(self.fill_bits) as u8
    }

    #[inline(always)]
    fn data_missing(&self) -> bool {
        self.recovers && self.fill_bits > u64::from(self.bits_left)
    }

    fn discard_buffered_bits(&mut self) {
        // Once made-up bits are read, no other is left, and the count of
        // them tells that the data is missing.
        if self.fill_bits <= u64::from(self.bits_left) {
            self.fill_bits = 0;
            self.bits_left = 0;
            self.buffer = 0;
            self.aligned_buffer = 0;
        }
    }

    #[inline(always)]
    fn marker_ends_data() -> bool {
        true
    }

    /// Refill the bit buffer by (a maximum of) 32 bits
    ///
    /// # Arguments
    ///  - `reader`:`&mut BufReader<R>`: A mutable reference to an underlying
    ///    File/Memory buffer containing a valid JPEG stream
    ///
    /// This function will only refill if `self.count` is less than 32
    #[inline(always)] // to many call sites? ( perf improvement by 4%)
    fn refill<T>(&mut self, reader: &mut ZReader<T>) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        /// Macro version of a single byte refill.
        /// Arguments
        /// buffer-> our io buffer, because rust macros cannot get values from
        /// the surrounding environment bits_left-> number of bits left
        /// to full refill
        macro_rules! refill {
            ($buffer:expr,$byte:expr,$bits_left:expr) => {
                // read a byte from the stream
                $byte = u64::from(reader.read_u8());
                self.overread_by += usize::from(reader.eof()?);
                // append to the buffer
                // JPEG is a MSB type buffer so that means we append this
                // to the lower end (0..8) of the buffer and push the rest bits above..
                $buffer = ($buffer << 8) | $byte;
                // Increment bits left
                $bits_left += 8;
                // Check for special case  of OxFF, to see if it's a stream or a marker
                if $byte == 0xff {
                    // read next byte
                    let mut next_byte = u64::from(reader.read_u8());
                    // Byte snuffing, if we encounter byte snuff, we skip the byte
                    if next_byte != 0x00 {
                        // skip that byte we read
                        while next_byte == 0xFF {
                            next_byte = u64::from(reader.read_u8());
                        }

                        if next_byte != 0x00 {
                            // Undo the byte append and return
                            $buffer >>= 8;
                            $bits_left -= 8;

                            if $bits_left != 0 {
                                self.aligned_buffer = $buffer << (64 - $bits_left);
                            }

                            let marker = Marker::from_u8(next_byte as u8);
                            self.marker = marker;

                            if let Some(Marker::UNKNOWN(_)) = marker {
                                return Err(DecodeErrors::Format(
                                    "Unknown marker in bit stream".to_string(),
                                ));
                            }
                            if next_byte == 0xD9 {
                                // special handling for eoi, fill some bytes,even if its zero,
                                // removes some panics
                                self.buffer <<= 8;
                                self.bits_left += 8;
                                self.fill_bits += 8;
                                self.aligned_buffer = self.buffer << (64 - self.bits_left);
                            }
                            // A symbol finds the bits it reads after the
                            // marker too.
                            if self.recovers && self.bits_left < 32 {
                                self.append_fill_bits();
                            }

                            return Ok(false);
                        }
                    }
                }
            };
        }

        // 32 bits is enough for a decode(16 bits) and receive_extend(max 16 bits)
        if self.bits_left < 32 {
            if self.marker.is_some() || self.seen_eoi || self.overread_by > 0 {
                // Past a marker, an EOI or the end of the input the data
                // is over: zeros from here on, counted, so that a symbol
                // always finds the bits it reads.
                //
                // The end of the input is reached by the tail refill,
                // which counts the bytes it makes up, or inside a run of
                // 0xFF fill bytes, which leaves no telling what the buffer
                // holds.
                self.data_short |= self.overread_by > 0 && self.fill_bits == 0;
                self.append_fill_bits();
                return Ok(true);
            }

            // we optimize for the case where we don't have 255 in the stream and have 4 bytes left
            // as it is the common case
            //
            // so we always read 4 bytes, if read_fixed_bytes errors out, the cursor is
            // guaranteed not to advance in case of failure (is this true), so
            // we revert the read later on (if we have 255), if this fails, we use the normal
            // byte at a time read

            if let Ok(bytes) = reader.read_fixed_bytes_or_error::<4>() {
                // we have 4 bytes to spare, read the 4 bytes into a temporary buffer
                // create buffer
                let msb_buf = u32::from_be_bytes(bytes);
                // check if we have 0xff
                if !has_byte(msb_buf, 255) {
                    self.bits_left += 32;
                    self.buffer <<= 32;
                    self.buffer |= u64::from(msb_buf);
                    self.aligned_buffer = self.buffer << (64 - self.bits_left);
                    return Ok(true);
                }

                reader.rewind(4)?;
            }
            // A byte at a time from here on, for stuffed bytes and markers:
            // four bytes of data, each of which may be followed by a stuffed
            // zero.  With fewer than eight bytes left the reads could pass
            // the end of the input, and the tail refill counts those that do.
            if reader.read_fixed_bytes_or_error::<8>().is_err() {
                return self.refill_tail(reader);
            }
            reader.rewind(8)?;
            // This serves two reasons,
            // 1: Make clippy shut up
            // 2: Favour register reuse
            let mut byte;
            // 4 refills, if all succeed the stream should contain enough bits to decode a
            // value
            refill!(self.buffer, byte, self.bits_left);
            refill!(self.buffer, byte, self.bits_left);
            refill!(self.buffer, byte, self.bits_left);
            refill!(self.buffer, byte, self.bits_left);
            // Construct an MSB buffer whose top bits are the bitstream we are currently holding.
            self.aligned_buffer = self.buffer << (64 - self.bits_left);
        }
        return Ok(true);
    }

    /// Decode a Minimum Code Unit(MCU) as quickly as possible
    ///
    /// # Arguments
    /// - reader: The bitstream from where we read more bits.
    /// - dc_table: The Huffman table used to decode the DC coefficient
    /// - ac_table: The Huffman table used to decode AC values
    /// - block: A memory region where we will write out the decoded values
    /// - DC prediction: Last DC value for this component
    ///
    #[allow(
        clippy::many_single_char_names,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    #[inline(never)]
    fn decode_mcu_block<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &mut HuffmanTable,
        ac_table: &mut HuffmanTable,
        qt_table: &[i32; DCT_BLOCK],
        block: &mut [i32; 64],
        dc_prediction: &mut i32,
        _last_dc_diff: &mut i32,
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        // Get fast AC table as a reference before we enter the hot path
        let ac_lookup = ac_table.ac_lookup.as_ref().unwrap();

        let (mut symbol, mut r, mut fast_ac);
        // Decode AC coefficients
        let mut pos: usize = 1;
        self.check_data_left()?;
        // decode DC, dc prediction will contain the value
        self.decode_dc(reader, dc_table, dc_prediction)?;

        // set dc to be the dc prediction.
        block[0] = dc_prediction.wrapping_mul(qt_table[0]);

        while pos < 64 {
            self.refill(reader)?;
            symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
            fast_ac = ac_lookup[symbol as usize];
            symbol = ac_table.lookup[symbol as usize];

            if fast_ac != 0 {
                //  FAST AC path
                pos += ((fast_ac >> 4) & 15) as usize; // run
                let t_pos = UN_ZIGZAG[self.ac_position(pos)?] & 63;

                block[t_pos] = i32::from(fast_ac >> 8).wrapping_mul(qt_table[t_pos]); // Value
                self.drop_bits((fast_ac & 15) as u8);
                pos += 1;
            } else {
                decode_huff!(self, symbol, ac_table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol != 0 {
                    pos += r as usize;
                    r = self.get_bits(symbol as u8);
                    symbol = huff_extend(r, symbol);
                    let t_pos = UN_ZIGZAG[self.ac_position(pos)?] & 63;

                    block[t_pos] = symbol.wrapping_mul(qt_table[t_pos]);

                    pos += 1;
                } else if r != 15 {
                    return Ok(pos as u16);
                } else {
                    pos += 16;
                }
            }
        }

        return Ok(64);
    }

    /// Advance the bitstream over a block but ignore the data contained.
    ///
    /// This updates DC prediction but we never dequantize and we never do any Zig-Zag translation
    /// either. Still returns the index of the last component read.
    fn discard_mcu_block<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &mut HuffmanTable,
        ac_table: &mut HuffmanTable,
        _last_dc_diff: &mut i32,
    ) -> Result<u16, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        // Get fast AC table as a reference before we enter the hot path
        let ac_lookup = ac_table.ac_lookup.as_ref().unwrap();

        let (mut symbol, mut r, mut fast_ac);
        // Decode AC coefficients
        let mut pos: usize = 1;

        self.check_data_left()?;
        // decode DC, dc prediction will contain the value
        self.discard_dc(reader, dc_table)?;

        while pos < 64 {
            self.refill(reader)?;
            symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
            fast_ac = ac_lookup[symbol as usize];
            symbol = ac_table.lookup[symbol as usize];

            if fast_ac != 0 {
                //  FAST AC path
                pos += ((fast_ac >> 4) & 15) as usize; // run

                // Nothing is stored, but the same streams are malformed.
                self.ac_position(pos)?;
                self.drop_bits((fast_ac & 15) as u8);
                pos += 1;
            } else {
                decode_huff!(self, symbol, ac_table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol != 0 {
                    pos += r as usize;
                    self.ac_position(pos)?;
                    // Advance over bits but ignore.
                    let _ = self.get_bits(symbol as u8);

                    pos += 1;
                } else if r != 15 {
                    return Ok(pos as u16);
                } else {
                    pos += 16;
                }
            }
        }

        return Ok(64);
    }

    /// Decode a DC block
    #[allow(clippy::cast_possible_truncation)]
    #[inline]
    fn decode_prog_dc_first<T>(
        &mut self,
        reader: &mut ZReader<T>,
        dc_table: &mut HuffmanTable,
        block: &mut i16,
        dc_prediction: &mut i32,
        _last_dc_diff: &mut i32,
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        self.decode_dc(reader, dc_table, dc_prediction)?;
        *block = (*dc_prediction as i16).wrapping_mul(self.successive_low_mask);
        return Ok(());
    }
    #[inline]
    fn decode_prog_dc_refine<T>(
        &mut self,
        reader: &mut ZReader<T>,
        block: &mut i16,
    ) -> Result<(), DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        // refinement scan
        if self.refine_bit(reader)? == 1 {
            *block = block.wrapping_add(self.successive_low_mask);
        }

        Ok(())
    }

    fn decode_mcu_ac_first<T>(
        &mut self,
        reader: &mut ZReader<T>,
        ac_table: &mut HuffmanTable,
        block: &mut [i16; 64],
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        let fast_ac = ac_table.ac_lookup.as_ref().unwrap();
        let bit = self.successive_low_mask;

        let mut k = self.spec_start as usize;
        let (mut symbol, mut r, mut fac);

        // EOB runs are handled in mcu_prog.rs
        'block: loop {
            self.refill(reader)?;
            // Check for marker in the stream

            symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
            fac = fast_ac[symbol as usize];
            symbol = ac_table.lookup[symbol as usize];

            if fac != 0 {
                // fast ac path
                k += ((fac >> 4) & 15) as usize; // run
                block[UN_ZIGZAG[self.ac_position(k)?] & 63] = (fac >> 8).wrapping_mul(bit); // value
                self.drop_bits((fac & 15) as u8);
                k += 1;
            } else {
                decode_huff!(self, symbol, ac_table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol != 0 {
                    k += r as usize;
                    r = self.get_bits(symbol as u8);
                    symbol = huff_extend(r, symbol);
                    block[UN_ZIGZAG[self.ac_position(k)?] & 63] = (symbol as i16).wrapping_mul(bit);
                    k += 1;
                } else {
                    if r != 15 {
                        self.eob_run = 1 << r;
                        self.eob_run += self.get_bits(r as u8);
                        self.eob_run -= 1;
                        break;
                    }

                    k += 16;
                }
            }

            if k > self.spec_end as usize {
                break 'block;
            }
        }
        return Ok(true);
    }
    #[allow(clippy::too_many_lines)]
    fn decode_mcu_ac_refine<T>(
        &mut self,
        reader: &mut ZReader<T>,
        table: &mut HuffmanTable,
        block: &mut [i16; 64],
    ) -> Result<bool, DecodeErrors>
    where
        T: ZByteReaderTrait,
    {
        let bit = self.successive_low_mask;

        let mut k = self.spec_start;
        let (mut symbol, mut r);

        if self.eob_run == 0 {
            'no_eob: loop {
                // Decode a coefficient from the bit stream
                self.refill(reader)?;

                symbol = self.peek_bits::<HUFF_LOOKAHEAD>();
                symbol = table.lookup[symbol as usize];

                decode_huff!(self, symbol, table);

                r = symbol >> 4;
                symbol &= 15;

                if symbol == 0 {
                    if r != 15 {
                        // EOB run is 2^r + bits
                        self.eob_run = 1 << r;
                        self.eob_run += self.get_bits(r as u8);
                        // EOB runs are handled by the eob logic
                        break 'no_eob;
                    }
                } else {
                    // libjpeg-turbo also doesn't return an error here, so let's also warn.
                    if symbol != 1 {
                        warn!("Bad Huffman code, corrupt JPEG?");
                    }
                    // get sign bit
                    // We assume we have enough bits, which should be correct for sane images
                    // since we refill by 32 above
                    if self.get_bit() == 1 {
                        symbol = i32::from(bit);
                    } else {
                        symbol = i32::from(-bit);
                    }
                }

                // Advance over already nonzero coefficients  appending
                // correction bits to the non-zeroes.
                // A correction bit is 1 if the absolute value of the coefficient must be increased

                if k <= self.spec_end {
                    'advance_nonzero: loop {
                        let coefficient = &mut block[UN_ZIGZAG[k as usize & 63] & 63];

                        if *coefficient != 0 {
                            if self.refine_bit(reader)? == 1 && (*coefficient & bit) == 0 {
                                if *coefficient > 0 {
                                    *coefficient = coefficient.wrapping_add(bit);
                                } else {
                                    *coefficient = coefficient.wrapping_sub(bit);
                                }
                            }
                        } else {
                            r -= 1;

                            if r < 0 {
                                // reached target zero coefficient.
                                break 'advance_nonzero;
                            }
                        }

                        if k == self.spec_end {
                            break 'advance_nonzero;
                        }

                        k += 1;
                    }
                }

                if symbol != 0 {
                    let pos = UN_ZIGZAG[k as usize & 63];
                    // output new non-zero coefficient.
                    block[pos & 63] = symbol as i16;
                }

                k += 1;

                if k > self.spec_end {
                    break 'no_eob;
                }
            }
        }
        if self.eob_run > 0 {
            // only run if block does not consists of purely zeroes
            //
            // The DC term is zeroed and all 64 coefficients OR-ed together: a
            // whole-block fold vectorizes, unlike `&block[1..] != &[0; 63]` (a
            // 126-byte memcmp call) or a 63-element fold.
            let dc_term = block[0];
            block[0] = 0;
            let any_nonzero = block.iter().fold(0, |acc, &coefficient| acc | coefficient) != 0;
            block[0] = dc_term;
            if any_nonzero {
                self.refill(reader)?;

                while k <= self.spec_end {
                    let coefficient = &mut block[UN_ZIGZAG[k as usize & 63] & 63];

                    if *coefficient != 0 {
                        // Zero coefficients consume no correction bit.
                        if self.refine_bit(reader)? == 1 {
                            // check if we already modified it, if so do nothing, otherwise
                            // append the correction bit.
                            if (*coefficient & bit) == 0 {
                                if *coefficient >= 0 {
                                    *coefficient = coefficient.wrapping_add(bit);
                                } else {
                                    *coefficient = coefficient.wrapping_sub(bit);
                                }
                            }
                        }
                    }
                    k += 1;
                }
            }
            // count a block completed in EOB run
            self.eob_run -= 1;
        }

        return Ok(true);
    }

    fn update_progressive_params(&mut self, _ah: u8, al: u8, spec_start: u8, spec_end: u8) {
        self.successive_low_mask = 1i16 << al;
        self.spec_start = spec_start;
        self.spec_end = spec_end;
    }

    /// Reset the stream if we have a restart marker
    ///
    /// Restart markers indicate drop those bits in the stream and zero out
    /// everything
    #[cold]
    fn reset(&mut self) {
        self.data_short |= self.fill_bits > u64::from(self.bits_left);
        self.fill_bits = 0;
        self.bits_left = 0;
        self.marker = None;
        self.buffer = 0;
        self.aligned_buffer = 0;
        self.eob_run = 0;
    }

    #[inline]
    fn take_data_short(&mut self) -> bool {
        core::mem::take(&mut self.data_short) || self.fill_bits > u64::from(self.bits_left)
    }
}

/// Do the equivalent of JPEG HUFF_EXTEND
#[inline(always)]
fn huff_extend(x: i32, s: i32) -> i32 {
    // if x<s return x else return x+offset[s] where offset[s] = ( (-1<<s)+1)
    (x) + ((((x) - (1 << ((s) - 1))) >> 31) & (((-1) << (s)) + 1))
}

const fn has_zero(v: u32) -> bool {
    // Retrieved from Stanford bithacks
    // @ https://graphics.stanford.edu/~seander/bithacks.html#ZeroInWord
    return !((((v & 0x7F7F_7F7F) + 0x7F7F_7F7F) | v) | 0x7F7F_7F7F) != 0;
}

const fn has_byte(b: u32, val: u8) -> bool {
    // Retrieved from Stanford bithacks
    // @ https://graphics.stanford.edu/~seander/bithacks.html#ZeroInWord
    has_zero(b ^ ((!0_u32 / 255) * (val as u32)))
}

#[cfg(test)]
mod refine_tests {
    use zune_core::bytestream::ZReader;

    use super::{BitStream, BitStreamHuffman};
    use crate::huffman::HuffmanTable;
    use crate::misc::UN_ZIGZAG;

    /// Refine, inside an end-of-band run, a block of `nonzero` nonzero AC
    /// coefficients from 32 correction bits followed by a restart marker;
    /// whether the decode then reports data short.
    fn refine_before_marker(nonzero: usize) -> bool {
        let data = [0, 0, 0, 0, 0xFF, 0xD0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut reader = ZReader::new(std::io::Cursor::new(&data[..]));
        let mut codes = [0_u8; 17];
        codes[1] = 1;
        let mut table = HuffmanTable::new_unfilled(&codes, &[0], false, true).unwrap();
        let mut block = [0_i16; 64];
        for &pos in &UN_ZIGZAG[1..=nonzero] {
            block[pos] = 2;
        }
        let before = block;
        let mut stream = BitStreamHuffman::new_progressive(0, 1, 63);
        stream.eob_run = 1;
        assert!(stream
            .decode_mcu_ac_refine(&mut reader, &mut table, &mut block)
            .unwrap());
        assert_eq!(block, before, "zero correction bits change nothing");
        stream.take_data_short()
    }

    /// The 33rd correction bit of a block lies past the marker that ends
    /// the scan's 32 bits: it is a counted fill bit, so the block is short.
    #[test]
    fn a_correction_bit_past_a_marker_is_a_fill_bit() {
        assert!(!refine_before_marker(32));
        assert!(refine_before_marker(33));
    }
}

// mod tests {
//     use zune_core::bytestream::ZCursor;
//     use zune_core::colorspace::ColorSpace;
//     use zune_core::options::DecoderOptions;
//
//     use crate::JpegDecoder;
//
//     #[test]
//     fn test_image() {
//         let img = "/Users/etemesi/Downloads/test_IDX_45_RAND_168601280367171438891916_minimized_837.jpg";
//         let data = std::fs::read(img).unwrap();
//         let options = DecoderOptions::new_cmd().jpeg_set_out_colorspace(ColorSpace::RGB);
//         let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data[..]), options);
//
//         decoder.decode().unwrap();
//         println!("{:?}", decoder.options.jpeg_get_out_colorspace())
//     }
// }
