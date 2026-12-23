//! Symbol dictionary segment parsing and decoding (7.4.2, 6.5).

use alloc::vec;
use alloc::vec::Vec;

use crate::arithmetic_decoder::{ArithmeticDecoder, ArithmeticDecoderContext};
use crate::bitmap::{Bitmap, WORD_BITS};
use crate::budget::Budget;
use crate::decode::generic::{decode_bitmap_mmr, parse_adaptive_template_pixels};
use crate::decode::text::{
    DecodeContext, ReferenceCorner, SymbolIdCodes, SymbolSet, TextRegionContexts, TextRegionFlags,
    TextRegionHeader, TextRegionHuffmanFlags, decode_with,
};
use crate::decode::{
    AdaptiveTemplatePixel, CombinationOperator, RefinementTemplate, RegionSegmentInfo, Template,
    parse_refinement_at_pixels,
};
use crate::decode::{generic, generic_refinement};
use crate::error::{
    DecodeError, HuffmanError, OverflowError, ParseError, Result, SymbolError, bail,
};
use crate::huffman_table::{HuffmanTable, StandardHuffmanTables};
use crate::integer_decoder::IntegerDecoder;
use crate::reader::Reader;
use crate::sync::Arc;

pub(crate) const MAX_SYMBOLS: u32 = 1 << 20;

/// Decode a symbol dictionary segment (7.4.2, 6.5).
pub(crate) fn decode(
    header: &SymbolDictionaryHeader<'_>,
    input_symbols: &[&Arc<Bitmap>],
    referred_tables: &[HuffmanTable],
    standard_tables: &StandardHuffmanTables,
    input_contexts: Option<&RetainedContexts>,
    budget: &Budget,
) -> Result<SymbolDictionary> {
    let num_new_symbols = header.num_new_symbols;

    let mut ctx = SymbolDecodeContext {
        a_ctx: ArithmeticContext::new(header.data, header, input_contexts)?,
        h_ctx: HuffmanContext::new(header.data, header, referred_tables, standard_tables)?,
        symbols: Symbols {
            input: input_symbols,
            new: budget.vec_with_capacity(num_new_symbols as usize)?,
        },
        symbol_widths: budget.vec_with_capacity(num_new_symbols as usize)?,
        height_class_first_symbol: 0,
        symbols_decoded_count: 0,
        total_width: 0,
        height_class_height: 0,
        header,
        standard_tables,
        budget,
    };

    let read_height_class_delta = |ctx: &mut SymbolDecodeContext<'_>| {
        if ctx.header.flags.use_huffman {
            ctx.h_ctx
                .height_class_delta_table
                .decode(&mut ctx.h_ctx.reader)
        } else {
            Ok(ctx
                .a_ctx
                .height_class_delta_decoder
                .decode(&mut ctx.a_ctx.decoder))
        }
    };

    let read_symbol_width_delta = |ctx: &mut SymbolDecodeContext<'_>| {
        if ctx.header.flags.use_huffman {
            ctx.h_ctx
                .symbol_width_delta_table
                .decode(&mut ctx.h_ctx.reader)
        } else {
            Ok(ctx
                .a_ctx
                .symbol_width_delta_decoder
                .decode(&mut ctx.a_ctx.decoder))
        }
    };

    // A height class without symbols does not advance the loop; at most
    // `num_new_symbols` of them are admitted, so that a stream of them
    // fails instead of looping without end.
    let mut remaining_empty_height_classes = num_new_symbols;

    while ctx.symbols_decoded_count < num_new_symbols {
        let height_class_delta =
            read_height_class_delta(&mut ctx)?.ok_or(SymbolError::UnexpectedOob)?;

        ctx.height_class_height = ctx
            .height_class_height
            .checked_add_signed(height_class_delta)
            .ok_or(OverflowError::BitmapDimension)?;

        let mut symbol_width: u32 = 0;
        ctx.total_width = 0;
        ctx.height_class_first_symbol = ctx.symbols_decoded_count;

        // "If the result of this decoding is OOB then all the symbols
        // in this height class have been decoded."
        while let Some(width_delta) = read_symbol_width_delta(&mut ctx)? {
            // Prevent infinite loop for invalid files.
            if ctx.symbols_decoded_count >= num_new_symbols {
                bail!(SymbolError::TooManySymbols);
            }

            symbol_width = symbol_width
                .checked_add_signed(width_delta)
                .ok_or(OverflowError::BitmapDimension)?;
            ctx.total_width = ctx
                .total_width
                .checked_add(symbol_width)
                .ok_or(OverflowError::BitmapDimension)?;

            match (ctx.header.flags.use_huffman, ctx.header.flags.use_refagg) {
                (false, false) => {
                    // Decode a single symbol using a simple generic decoding procedure,
                    // described in 6.5.8.1.
                    let mut region =
                        Bitmap::new(symbol_width, ctx.height_class_height, ctx.budget)?;
                    generic::decode_bitmap_arithmetic_coding(
                        &mut region,
                        &mut ctx.a_ctx.decoder,
                        &mut ctx.a_ctx.generic_region_contexts,
                        ctx.header.flags.template,
                        false,
                        &ctx.header.adaptive_template_pixels,
                    )?;

                    ctx.symbols.new.push(ctx.budget.shared(region)?);
                }
                (true, false) => {
                    // Decode a single symbol width. We don't actually decode the symbols
                    // yet, those will be decoded later on from the collective bitmap.
                    ctx.symbol_widths.push(symbol_width);
                }
                (_, true) => {
                    // Also decode a single symbol, but using refinement-aggregation.
                    // In this case, we can have both, huffman and arithmetic coding.
                    let symbol = decode_refinement_aggregation_bitmap(&mut ctx, symbol_width)?;

                    ctx.symbols.new.push(ctx.budget.shared(symbol)?);
                }
            }

            ctx.symbols_decoded_count += 1;
        }

        if ctx.symbols_decoded_count == ctx.height_class_first_symbol {
            remaining_empty_height_classes = remaining_empty_height_classes
                .checked_sub(1)
                .ok_or(SymbolError::Invalid)?;
        }

        if ctx.header.flags.use_huffman && !ctx.header.flags.use_refagg {
            // In case we have huffman coding and no refinement-aggregation, we use
            // the previously decoded symbol widths to decode the collective bitmap
            // and extract the individual symbols from that bitmap.
            decode_height_class_collective_bitmap(&mut ctx)?;
        }
    }

    let exported = export_symbols(&mut ctx)?;

    let retained_contexts = if ctx.header.flags.bitmap_context_retained {
        // Every dictionary of a file may retain its contexts.
        let bytes = size_of_val(ctx.a_ctx.generic_region_contexts.as_slice())
            + size_of_val(ctx.a_ctx.refinement_region_contexts.as_slice());
        budget.charge_memory(bytes as u64 * 8)?;

        Some(RetainedContexts {
            template: ctx.header.flags.template,
            refinement_template: ctx.header.flags.refinement_template,
            generic_region: ctx.a_ctx.generic_region_contexts,
            refinement_region: ctx.a_ctx.refinement_region_contexts,
        })
    } else {
        None
    };

    Ok(SymbolDictionary {
        exported_symbols: exported,
        retained_contexts,
    })
}

#[derive(Debug, Clone)]
pub(crate) struct RetainedContexts {
    pub(crate) template: Template,
    pub(crate) refinement_template: RefinementTemplate,
    pub(crate) generic_region: Vec<ArithmeticDecoderContext>,
    pub(crate) refinement_region: Vec<ArithmeticDecoderContext>,
}

/// A decoded symbol dictionary segment.
#[derive(Debug)]
pub(crate) struct SymbolDictionary {
    pub(crate) exported_symbols: Vec<Arc<Bitmap>>,
    pub(crate) retained_contexts: Option<RetainedContexts>,
}

/// Decode a symbol bitmap using refinement/aggregate coding (6.5.8.2).
fn decode_refinement_aggregation_bitmap(
    ctx: &mut SymbolDecodeContext<'_>,
    symbol_width: u32,
) -> Result<Bitmap> {
    // 6.5.8.2.1 Number of symbol instances in the aggregation.
    let aggregation_instance_count = if ctx.header.flags.use_huffman {
        ctx.h_ctx
            .aggregation_instance_count_table
            .decode(&mut ctx.h_ctx.reader)?
    } else {
        ctx.a_ctx
            .aggregation_instance_count_decoder
            .decode(&mut ctx.a_ctx.decoder)
    }
    .ok_or(DecodeError::Symbol(SymbolError::UnexpectedOob))?;

    let instance_count = u32::try_from(aggregation_instance_count)
        .ok()
        .filter(|&count| count > 0)
        .ok_or(SymbolError::Invalid)?;

    if instance_count == 1 {
        decode_refinement_bitmap(ctx, symbol_width)
    } else {
        decode_aggregation_bitmap(ctx, symbol_width, instance_count)
    }
}

/// Decode a refinement bitmap symbol with a single aggregate (6.5.8.2).
fn decode_refinement_bitmap(
    ctx: &mut SymbolDecodeContext<'_>,
    symbol_width: u32,
) -> Result<Bitmap> {
    ctx.budget.charge_instance()?;

    let use_huffman = ctx.header.flags.use_huffman;
    let mut symbol_code_length = 32 - (ctx.total_symbols() - 1).leading_zeros();

    let (symbol_id, refinement_x_offset, refinement_y_offset) = if use_huffman {
        // See 6.5.8.2.3, the value should be at least 1 if we use huffman coding.
        symbol_code_length = symbol_code_length.max(1);

        let symbol_id = ctx
            .h_ctx
            .reader
            .read_bits(symbol_code_length as u8)
            .ok_or(ParseError::UnexpectedEof)? as usize;

        let refinement_x_offset = ctx
            .standard_tables
            .table_o()
            .decode(&mut ctx.h_ctx.reader)?
            .ok_or(HuffmanError::UnexpectedOob)?;

        let refinement_y_offset = ctx
            .standard_tables
            .table_o()
            .decode(&mut ctx.h_ctx.reader)?
            .ok_or(HuffmanError::UnexpectedOob)?;

        (symbol_id, refinement_x_offset, refinement_y_offset)
    } else {
        // Note that the contexts should be reused across multiple
        // bitmaps in the same symbol dictionary.
        let contexts = ctx
            .a_ctx
            .text_region_contexts
            .get_or_insert_with(|| TextRegionContexts::new(symbol_code_length));

        let symbol_id = contexts.iaid.decode(&mut ctx.a_ctx.decoder) as usize;

        let refinement_x_offset = contexts
            .iardx
            .decode(&mut ctx.a_ctx.decoder)
            .ok_or(SymbolError::UnexpectedOob)?;

        let refinement_y_offset = contexts
            .iardy
            .decode(&mut ctx.a_ctx.decoder)
            .ok_or(SymbolError::UnexpectedOob)?;

        (symbol_id, refinement_x_offset, refinement_y_offset)
    };

    let reference_region = ctx.symbols.get(symbol_id).ok_or(SymbolError::OutOfRange)?;
    let mut region = Bitmap::new(symbol_width, ctx.height_class_height, ctx.budget)?;

    if use_huffman {
        let bitmap_size = ctx
            .standard_tables
            .table_a()
            .decode(&mut ctx.h_ctx.reader)?
            .ok_or(HuffmanError::UnexpectedOob)? as usize;
        ctx.h_ctx.reader.align();

        let bitmap_data = ctx
            .h_ctx
            .reader
            .read_bytes(bitmap_size)
            .ok_or(ParseError::UnexpectedEof)?;

        let mut bitmap_decoder = ArithmeticDecoder::new(bitmap_data);

        generic_refinement::decode_bitmap(
            &mut bitmap_decoder,
            &mut ctx.a_ctx.refinement_region_contexts,
            &mut region,
            reference_region,
            refinement_x_offset,
            refinement_y_offset,
            ctx.header.flags.refinement_template,
            &ctx.header.refinement_at_pixels,
            false,
        )?;
    } else {
        generic_refinement::decode_bitmap(
            &mut ctx.a_ctx.decoder,
            &mut ctx.a_ctx.refinement_region_contexts,
            &mut region,
            reference_region,
            refinement_x_offset,
            refinement_y_offset,
            ctx.header.flags.refinement_template,
            &ctx.header.refinement_at_pixels,
            false,
        )?;
    }

    Ok(region)
}

/// Decode an aggregation bitmap with more than one aggregate (6.5.8.2).
fn decode_aggregation_bitmap(
    ctx: &mut SymbolDecodeContext<'_>,
    symbol_width: u32,
    aggregation_instance_count: u32,
) -> Result<Bitmap> {
    let use_huffman = ctx.header.flags.use_huffman;

    // "SBSYMS = SDINSYMS followed by the NSYMSDECODED symbols decoded so
    // far" (Table 17).
    let all_symbols = ctx.symbols.as_set();

    // Set all parameters according to Table 17.

    let symbol_code_length = 32 - (ctx.total_symbols() - 1).leading_zeros();

    let symbol_id_codes =
        use_huffman.then(|| SymbolIdCodes::Uniform(symbol_code_length.max(1) as u8));

    let huffman_flags = if use_huffman {
        Some(TextRegionHuffmanFlags {
            first_s_table: 0,
            delta_s_table: 0,
            delta_t_table: 0,
            refinement_width_table: 1,
            refinement_height_table: 1,
            refinement_x_table: 1,
            refinement_y_table: 1,
            refinement_size_table: 0,
        })
    } else {
        None
    };

    let header = TextRegionHeader {
        region_info: RegionSegmentInfo {
            width: symbol_width,
            height: ctx.height_class_height,
            x_location: 0,
            y_location: 0,
            combination_operator: CombinationOperator::Or,
        },
        flags: TextRegionFlags {
            use_huffman,
            use_refinement: true,
            log_strip_size: 0,
            reference_corner: ReferenceCorner::TopLeft,
            transposed: false,
            combination_operator: CombinationOperator::Or,
            default_pixel: false,
            delta_s_offset: 0,
            refinement_template: ctx.header.flags.refinement_template,
        },
        huffman_flags,
        refinement_at_pixels: ctx.header.refinement_at_pixels.clone(),
        num_instances: aggregation_instance_count,
        symbol_id_codes,
        data: &[], // Data comes from parent decoder context, not the header.
        strict: ctx.header.strict,
    };

    let decode_ctx = if use_huffman {
        DecodeContext::new_huffman(
            &mut ctx.h_ctx.reader,
            &header,
            &[],
            ctx.standard_tables,
            &mut ctx.a_ctx.refinement_region_contexts,
        )?
    } else {
        let contexts = ctx
            .a_ctx
            .text_region_contexts
            .get_or_insert_with(|| TextRegionContexts::new(symbol_code_length));

        DecodeContext::new_arithmetic(
            &mut ctx.a_ctx.decoder,
            contexts,
            &mut ctx.a_ctx.refinement_region_contexts,
        )
    };

    let mut bitmap = Bitmap::new_with(
        header.region_info.width,
        header.region_info.height,
        header.region_info.x_location,
        header.region_info.y_location,
        header.flags.default_pixel,
        ctx.budget,
    )?;
    decode_with(decode_ctx, all_symbols, &header, &mut bitmap, ctx.budget)?;
    Ok(bitmap)
}

struct Symbols<'a> {
    input: &'a [&'a Arc<Bitmap>],
    new: Vec<Arc<Bitmap>>,
}

impl Symbols<'_> {
    fn input_count(&self) -> u32 {
        self.input.len() as u32
    }

    fn as_set(&self) -> SymbolSet<'_> {
        SymbolSet {
            input: self.input,
            new: &self.new,
        }
    }

    fn get(&self, index: usize) -> Option<&Bitmap> {
        self.as_set().get(index)
    }
}

struct SymbolDecodeContext<'a> {
    header: &'a SymbolDictionaryHeader<'a>,
    a_ctx: ArithmeticContext<'a>,
    h_ctx: HuffmanContext<'a>,
    symbols: Symbols<'a>,
    standard_tables: &'a StandardHuffmanTables,
    budget: &'a Budget,
    symbol_widths: Vec<u32>,
    height_class_first_symbol: u32,
    symbols_decoded_count: u32,
    total_width: u32,
    height_class_height: u32,
}

impl SymbolDecodeContext<'_> {
    fn total_symbols(&self) -> u32 {
        self.symbols.input_count() + self.header.num_new_symbols
    }
}

struct ArithmeticContext<'a> {
    decoder: ArithmeticDecoder<'a>,
    /// `IADH`
    height_class_delta_decoder: IntegerDecoder,
    /// `IADW`
    symbol_width_delta_decoder: IntegerDecoder,
    /// `IAEX`
    export_run_length_decoder: IntegerDecoder,
    /// `IAAI`
    aggregation_instance_count_decoder: IntegerDecoder,
    generic_region_contexts: Vec<ArithmeticDecoderContext>,
    refinement_region_contexts: Vec<ArithmeticDecoderContext>,
    text_region_contexts: Option<TextRegionContexts>,
}

impl<'a> ArithmeticContext<'a> {
    fn new(
        data: &'a [u8],
        header: &SymbolDictionaryHeader<'_>,
        input_contexts: Option<&RetainedContexts>,
    ) -> Result<Self> {
        let decoder = ArithmeticDecoder::new(data);

        let height_class_delta_decoder = IntegerDecoder::new();
        let symbol_width_delta_decoder = IntegerDecoder::new();
        let export_run_length_decoder = IntegerDecoder::new();
        let aggregation_instance_count_decoder = IntegerDecoder::new();

        let (generic_region_contexts, refinement_region_contexts) =
            if header.flags.bitmap_context_used {
                let ctx = input_contexts.ok_or(SymbolError::Invalid)?;

                // "The values of [...] SDTEMPLATE, SDRTEMPLATE [...] must match the
                // corresponding values from the symbol dictionary whose context
                // values are being used." (7.4.2.2)
                if ctx.template != header.flags.template
                    || ctx.refinement_template != header.flags.refinement_template
                {
                    bail!(SymbolError::Invalid);
                }

                (ctx.generic_region.clone(), ctx.refinement_region.clone())
            } else {
                let template = header.flags.template;
                let num_contexts = 1 << template.context_bits();
                let refinement_template = header.flags.refinement_template;
                let num_refinement_contexts = 1 << refinement_template.context_bits();
                (
                    vec![ArithmeticDecoderContext::default(); num_contexts],
                    vec![ArithmeticDecoderContext::default(); num_refinement_contexts],
                )
            };

        Ok(Self {
            decoder,
            height_class_delta_decoder,
            symbol_width_delta_decoder,
            export_run_length_decoder,
            aggregation_instance_count_decoder,
            generic_region_contexts,
            refinement_region_contexts,
            text_region_contexts: None,
        })
    }
}

struct HuffmanContext<'a> {
    /// `SDHUFFDH`
    height_class_delta_table: &'a HuffmanTable,
    /// `SDHUFFDW`
    symbol_width_delta_table: &'a HuffmanTable,
    /// `SDHUFFBMSIZE`
    collective_bitmap_size_table: &'a HuffmanTable,
    /// `SDHUFFAGGINST`
    aggregation_instance_count_table: &'a HuffmanTable,
    export_run_length_table: &'a HuffmanTable,
    reader: Reader<'a>,
}

impl<'a> HuffmanContext<'a> {
    fn new(
        data: &'a [u8],
        header: &SymbolDictionaryHeader<'_>,
        referred_tables: &'a [HuffmanTable],
        standard_tables: &'a StandardHuffmanTables,
    ) -> Result<Self> {
        let reader = Reader::new(data);

        let custom_count = [
            header.flags.delta_height_table == HuffmanTableSelection::UserSupplied,
            header.flags.delta_width_table == HuffmanTableSelection::UserSupplied,
            header.flags.collective_bitmap_size_table == HuffmanTableSelection::UserSupplied,
            header.flags.aggregate_instance_table == HuffmanTableSelection::UserSupplied,
        ]
        .into_iter()
        .filter(|x| *x)
        .count();

        if referred_tables.len() < custom_count {
            bail!(HuffmanError::MissingTables);
        }

        let mut custom_table_idx = 0;
        let mut get_custom = || -> &HuffmanTable {
            let table = &referred_tables[custom_table_idx];
            custom_table_idx += 1;
            table
        };

        // Select Huffman tables based on flags (7.4.2.1.6).
        let mut get_table = |selection: HuffmanTableSelection| -> &HuffmanTable {
            match selection {
                HuffmanTableSelection::TableB1 => standard_tables.table_a(),
                HuffmanTableSelection::TableB2 => standard_tables.table_b(),
                HuffmanTableSelection::TableB3 => standard_tables.table_c(),
                HuffmanTableSelection::TableB4 => standard_tables.table_d(),
                HuffmanTableSelection::TableB5 => standard_tables.table_e(),
                HuffmanTableSelection::UserSupplied => get_custom(),
            }
        };

        let height_class_delta_table = get_table(header.flags.delta_height_table);
        let symbol_width_delta_table = get_table(header.flags.delta_width_table);
        let collective_bitmap_size_table = get_table(header.flags.collective_bitmap_size_table);
        let aggregation_instance_count_table = get_table(header.flags.aggregate_instance_table);
        let export_run_length_table = get_table(HuffmanTableSelection::TableB1);

        Ok(Self {
            reader,
            height_class_delta_table,
            symbol_width_delta_table,
            collective_bitmap_size_table,
            aggregation_instance_count_table,
            export_run_length_table,
        })
    }
}

/// Decode a height class collective bitmap (6.5.9).
fn decode_height_class_collective_bitmap(ctx: &mut SymbolDecodeContext<'_>) -> Result<()> {
    let bitmap_size = ctx
        .h_ctx
        .collective_bitmap_size_table
        .decode(&mut ctx.h_ctx.reader)?
        .ok_or(HuffmanError::UnexpectedOob)?;
    let bitmap_size = u32::try_from(bitmap_size).map_err(|_| OverflowError::BitmapDimension)?;

    ctx.h_ctx.reader.align();

    let collective_bitmap = if bitmap_size == 0 {
        // Bitmap is stored uncompressed, so we basically just copy-paste
        // each byte. Rows are padded to the byte boundary.
        // The data is read before the bitmap is allocated, so a declared size
        // that the segment cannot hold allocates nothing.
        let row_bytes = ctx.total_width.div_ceil(8) as usize;
        let data = row_bytes
            .checked_mul(ctx.height_class_height as usize)
            .and_then(|len| ctx.h_ctx.reader.read_bytes(len))
            .ok_or(ParseError::UnexpectedEof)?;

        let mut bitmap = Bitmap::new_wide(ctx.total_width, ctx.height_class_height, ctx.budget)?;
        for y in 0..ctx.height_class_height {
            let row = &data[y as usize * row_bytes..][..row_bytes];
            for (byte_x, byte) in (0_u32..).zip(row) {
                for bit in 0..8 {
                    let x = byte_x * 8 + bit;
                    if x < ctx.total_width {
                        let pixel = (byte >> (7 - bit)) & 1;
                        bitmap.set_pixel(x, y, pixel);
                    }
                }
            }
        }
        bitmap
    } else {
        // Otherwise, we need to use MMR decoding.
        let bitmap_data = ctx
            .h_ctx
            .reader
            .read_bytes(bitmap_size as usize)
            .ok_or(ParseError::UnexpectedEof)?;

        let mut bitmap = Bitmap::new_wide(ctx.total_width, ctx.height_class_height, ctx.budget)?;
        decode_bitmap_mmr(&mut bitmap, bitmap_data, ctx.header.strict)?;
        bitmap
    };

    // Finally, we simply chop up the collective bitmap into its constituent
    // symbols.
    let mut x_offset: u32 = 0;
    for symbol_idx in ctx.height_class_first_symbol..ctx.symbols_decoded_count {
        let symbol_width = ctx.symbol_widths[symbol_idx as usize];
        let mut symbol = Bitmap::new(symbol_width, ctx.height_class_height, ctx.budget)?;

        for y in 0..ctx.height_class_height {
            let src_bit_offset = x_offset % WORD_BITS;
            let src_word_start = x_offset / WORD_BITS;
            let dest_row = (y * symbol.stride) as usize;

            for w in 0..symbol.stride {
                let sw = src_word_start + w;
                let src1 = collective_bitmap.get_word(y, sw);
                let word = if src_bit_offset == 0 {
                    src1
                } else {
                    let src2 = collective_bitmap.get_word(y, sw + 1);
                    (src1 << src_bit_offset) | (src2 >> (WORD_BITS - src_bit_offset))
                };
                symbol.data[dest_row + w as usize] = word;
            }

            // Clear trailing bits in the last word beyond `symbol_width`.
            let trailing = symbol_width % WORD_BITS;
            if trailing != 0 && symbol.stride > 0 {
                let last = dest_row + (symbol.stride - 1) as usize;
                symbol.data[last] &= !0 << (WORD_BITS - trailing);
            }
        }

        ctx.symbols.new.push(ctx.budget.shared(symbol)?);
        x_offset = x_offset
            .checked_add(symbol_width)
            .ok_or(OverflowError::Index)?;
    }

    Ok(())
}

/// Exported symbols (6.5.10).
fn export_symbols(ctx: &mut SymbolDecodeContext<'_>) -> Result<Vec<Arc<Bitmap>>> {
    let total_symbols = ctx.total_symbols();

    let mut read_run_length = || -> Result<u32> {
        let value = if ctx.header.flags.use_huffman {
            ctx.h_ctx
                .export_run_length_table
                .decode(&mut ctx.h_ctx.reader)?
        } else {
            ctx.a_ctx
                .export_run_length_decoder
                .decode(&mut ctx.a_ctx.decoder)
        }
        .ok_or(HuffmanError::UnexpectedOob)?;

        u32::try_from(value).map_err(|_| HuffmanError::InvalidCode.into())
    };
    // At most `total_symbols` can be exported, and no more than declared,
    // so the charged reservation is never outgrown.
    let num_exported = ctx.header.num_exported_symbols.min(total_symbols) as usize;
    let mut exported = ctx.budget.vec_with_capacity(num_exported)?;
    let mut index: u32 = 0;
    let mut should_export = false;
    // A zero-length run does not advance `index`.  The run count is bounded
    // by 2 * total_symbols + 2, so that a stream of zero-length runs fails
    // instead of looping without end.
    let mut remaining_runs = total_symbols.saturating_mul(2).saturating_add(2);

    while index < total_symbols {
        remaining_runs = remaining_runs.checked_sub(1).ok_or(SymbolError::Invalid)?;
        let run_length = read_run_length()?;

        let end_index = index.checked_add(run_length).ok_or(OverflowError::Index)?;
        if end_index > total_symbols {
            bail!(SymbolError::OutOfRange);
        }

        if should_export {
            if (end_index - index) as usize > num_exported - exported.len() {
                bail!(SymbolError::NoSymbols);
            }

            for symbol_idx in index..end_index {
                let symbol = ctx
                    .symbols
                    .as_set()
                    .get_shared(symbol_idx as usize)
                    .ok_or(SymbolError::OutOfRange)?;
                exported.push(Arc::clone(symbol));
            }
        }

        index = end_index;
        should_export = !should_export;
    }

    if exported.len() != ctx.header.num_exported_symbols as usize {
        bail!(SymbolError::NoSymbols);
    }

    Ok(exported)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HuffmanTableSelection {
    TableB1,
    TableB2,
    TableB3,
    TableB4,
    TableB5,
    UserSupplied,
}

/// Parsed symbol dictionary segment flags (7.4.2.1.1).
#[derive(Debug, Clone)]
pub(crate) struct SymbolDictionaryFlags {
    pub(crate) use_huffman: bool,
    pub(crate) use_refagg: bool,
    pub(crate) delta_height_table: HuffmanTableSelection,
    pub(crate) delta_width_table: HuffmanTableSelection,
    pub(crate) collective_bitmap_size_table: HuffmanTableSelection,
    pub(crate) aggregate_instance_table: HuffmanTableSelection,
    pub(crate) bitmap_context_used: bool,
    pub(crate) bitmap_context_retained: bool,
    pub(crate) template: Template,
    pub(crate) refinement_template: RefinementTemplate,
}

/// Parsed symbol dictionary segment header (7.4.2.1).
#[derive(Debug, Clone)]
pub(crate) struct SymbolDictionaryHeader<'a> {
    pub(crate) flags: SymbolDictionaryFlags,
    pub(crate) adaptive_template_pixels: [AdaptiveTemplatePixel; 4],
    pub(crate) refinement_at_pixels: Vec<AdaptiveTemplatePixel>,
    pub(crate) num_exported_symbols: u32,
    pub(crate) num_new_symbols: u32,
    pub(crate) data: &'a [u8],
    pub(crate) strict: bool,
}

/// Parse a symbol dictionary segment header (7.4.2.1).
pub(crate) fn parse<'a>(
    reader: &mut Reader<'a>,
    strict: bool,
) -> Result<SymbolDictionaryHeader<'a>> {
    let flags_word = reader.read_u16().ok_or(ParseError::UnexpectedEof)?;
    let use_huffman = flags_word & 0x0001 != 0;
    let use_refagg = flags_word & 0x0002 != 0;

    let delta_height_table = match (flags_word >> 2) & 0x03 {
        0 => HuffmanTableSelection::TableB4,
        1 => HuffmanTableSelection::TableB5,
        3 => HuffmanTableSelection::UserSupplied,
        _ => bail!(HuffmanError::InvalidSelection),
    };

    let delta_width_table = match (flags_word >> 4) & 0x03 {
        0 => HuffmanTableSelection::TableB2,
        1 => HuffmanTableSelection::TableB3,
        3 => HuffmanTableSelection::UserSupplied,
        _ => bail!(HuffmanError::InvalidSelection),
    };

    let collective_bitmap_size_table = if flags_word & 0x0040 != 0 {
        HuffmanTableSelection::UserSupplied
    } else {
        HuffmanTableSelection::TableB1
    };

    let aggregate_instance_table = if flags_word & 0x0080 != 0 {
        HuffmanTableSelection::UserSupplied
    } else {
        HuffmanTableSelection::TableB1
    };

    let bitmap_context_used = flags_word & 0x0100 != 0;
    let bitmap_context_retained = flags_word & 0x0200 != 0;
    let template = Template::from_byte((flags_word >> 10) as u8);
    let refinement_template = RefinementTemplate::from_byte((flags_word >> 12) as u8);

    let flags = SymbolDictionaryFlags {
        use_huffman,
        use_refagg,
        delta_height_table,
        delta_width_table,
        collective_bitmap_size_table,
        aggregate_instance_table,
        bitmap_context_used,
        bitmap_context_retained,
        template,
        refinement_template,
    };

    let at_pixels = if !use_huffman {
        parse_adaptive_template_pixels(reader, template)?
    } else {
        // Unused.
        [AdaptiveTemplatePixel::default(); 4]
    };

    let refinement_at_pixels = if use_refagg && refinement_template == RefinementTemplate::Template0
    {
        parse_refinement_at_pixels(reader)?
    } else {
        Vec::new()
    };
    let num_exported_symbols = reader.read_u32().ok_or(ParseError::UnexpectedEof)?;
    let num_new_symbols = reader.read_u32().ok_or(ParseError::UnexpectedEof)?;

    if num_exported_symbols > MAX_SYMBOLS || num_new_symbols > MAX_SYMBOLS {
        bail!(OverflowError::SymbolCount)
    }

    let data = reader.tail().ok_or(ParseError::UnexpectedEof)?;

    Ok(SymbolDictionaryHeader {
        flags,
        adaptive_template_pixels: at_pixels,
        refinement_at_pixels,
        num_exported_symbols,
        num_new_symbols,
        data,
        strict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shortest code of `value` (`None` for OOB) in `table`, found by
    /// decoding every bit string of up to 16 bits.
    fn huffman_code(table: &HuffmanTable, value: Option<i32>) -> Vec<bool> {
        for len in 1..=16_u32 {
            for code in 0..1_u32 << len {
                let bits: Vec<bool> = (0..len).rev().map(|i| code >> i & 1 != 0).collect();
                let bytes = pack(&bits);
                let mut reader = Reader::new(&bytes);
                let consumed = |reader: &Reader<'_>| reader.byte_pos() * 8 + reader.bit_pos();
                if table.decode(&mut reader) == Ok(value) && consumed(&reader) == len as usize {
                    return bits;
                }
            }
        }
        panic!("no code of at most 16 bits for {value:?}");
    }

    /// `bits`, most significant first, padded with zeros to whole bytes.
    fn pack(bits: &[bool]) -> Vec<u8> {
        bits.chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |byte, (i, &bit)| byte | u8::from(bit) << (7 - i))
            })
            .collect()
    }

    /// A Huffman-coded symbol dictionary segment (7.4.2.1) with the default
    /// tables, defining one blank `size` × `size` symbol in an uncompressed
    /// collective bitmap (6.5.9) and exporting it.
    fn one_symbol_dictionary(size: u8) -> Vec<u8> {
        let tables = StandardHuffmanTables::new();
        let size_value = i32::from(size);

        let mut bits = huffman_code(tables.table_d(), Some(size_value));
        bits.extend(huffman_code(tables.table_b(), Some(size_value)));
        bits.extend(huffman_code(tables.table_b(), None));
        bits.extend(huffman_code(tables.table_a(), Some(0)));

        let mut data = vec![0, 0x01];
        data.extend_from_slice(&1_u32.to_be_bytes());
        data.extend_from_slice(&1_u32.to_be_bytes());
        data.extend(pack(&bits));
        data.extend(core::iter::repeat_n(
            0,
            usize::from(size).div_ceil(8) * usize::from(size),
        ));

        let mut export = huffman_code(tables.table_a(), Some(0));
        export.extend(huffman_code(tables.table_a(), Some(1)));
        data.extend(pack(&export));
        data
    }

    fn decode_dictionary(data: &[u8], budget: &Budget) -> Result<SymbolDictionary> {
        let header = parse(&mut Reader::new(data), true)?;
        decode(
            &header,
            &[],
            &[],
            &StandardHuffmanTables::new(),
            None,
            budget,
        )
    }

    /// The bits a dictionary of [`one_symbol_dictionary`]`(64)` is charged: its
    /// symbol and width lists, the collective bitmap, the symbol cut from it
    /// with its shared allocation, and the export list, which shares the
    /// symbol instead of copying it.
    fn one_symbol_dictionary_bits() -> u64 {
        let bitmap_bits = 64 * 64;
        let list_entry_bits = core::mem::size_of::<Arc<Bitmap>>() as u64 * 8;
        let shared_bits =
            (core::mem::size_of::<Bitmap>() + 2 * core::mem::size_of::<usize>()) as u64 * 8;

        list_entry_bits + 32 + bitmap_bits + bitmap_bits + shared_bits + list_entry_bits
    }

    /// A dictionary decodes within `bits` of memory and is refused one bit
    /// less.
    fn assert_charged(data: &[u8], bits: u64) {
        let dictionary = decode_dictionary(data, &Budget::with_limits(bits, 0)).unwrap();
        assert_eq!(dictionary.exported_symbols.len(), 1);

        assert_eq!(
            decode_dictionary(data, &Budget::with_limits(bits - 1, 0)).err(),
            Some(DecodeError::Overflow(OverflowError::MemoryBudget))
        );
    }

    #[test]
    fn dictionary_charges_every_allocation() {
        assert_charged(&one_symbol_dictionary(64), one_symbol_dictionary_bits());
    }

    /// The contexts a dictionary retains for later ones (7.4.2.2) are kept
    /// as long as its symbols and charged like them.
    #[test]
    fn retained_contexts_are_charged() {
        let mut data = one_symbol_dictionary(64);
        // Bit 9 of the flags: the bitmap coding contexts are retained.
        data[0] |= 0x02;
        let contexts = (1 << Template::Template0.context_bits())
            + (1 << RefinementTemplate::Template0.context_bits());
        let bits = contexts * core::mem::size_of::<ArithmeticDecoderContext>() as u64 * 8;

        assert_charged(&data, one_symbol_dictionary_bits() + bits);
    }

    /// The symbol ID of an aggregate is the plain SBSYMCODELEN-bit number
    /// (6.5.8.2.3). An ID beyond the declared symbols is out of range, and
    /// its cost does not depend on how many symbols the header declares.
    #[test]
    fn aggregate_symbol_ids_are_fixed_length_codes() {
        let tables = StandardHuffmanTables::new();

        for num_symbols in [3, MAX_SYMBOLS - 1] {
            let mut bits = huffman_code(tables.table_d(), Some(1));
            bits.extend(huffman_code(tables.table_b(), Some(1)));
            // REFAGGNINST, then the initial STRIPT, the strip's delta T and
            // the first S coordinate.
            bits.extend(huffman_code(tables.table_a(), Some(2)));
            bits.extend(huffman_code(tables.table_k(), Some(1)));
            bits.extend(huffman_code(tables.table_k(), Some(1)));
            bits.extend(huffman_code(tables.table_f(), Some(0)));
            // The all-ones symbol ID, equal to `num_symbols`, then R_I = 0.
            let id_bits = num_symbols.ilog2() + 1;
            bits.extend(core::iter::repeat_n(true, id_bits as usize));
            bits.push(false);

            // SDHUFF, SDREFAGG and SDRTEMPLATE 1.
            let mut data = 0x1003_u16.to_be_bytes().to_vec();
            data.extend_from_slice(&1_u32.to_be_bytes());
            data.extend_from_slice(&num_symbols.to_be_bytes());
            data.extend(pack(&bits));

            assert_eq!(
                decode_dictionary(&data, &Budget::with_limits(1 << 31, 1 << 20)).err(),
                Some(DecodeError::Symbol(SymbolError::OutOfRange)),
                "{num_symbols} symbols"
            );
        }
    }
}
