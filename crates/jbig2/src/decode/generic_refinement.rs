//! Generic refinement region segment parsing and decoding (7.4.7, 6.3).

use alloc::vec::Vec;

use super::{
    AdaptiveTemplatePixel, RefinementTemplate, RegionBitmap, RegionSegmentInfo,
    parse_refinement_at_pixels, parse_region_segment_info,
};
use crate::ScratchBuffers;
use crate::arithmetic_decoder::{
    ArithmeticDecoder, ArithmeticDecoderContext, ArithmeticRegisters, ArithmeticStream,
};
use crate::bitmap::{Bitmap, MAX_DIMENSION, WORD_BITS, WORD_SHIFT, Word};
use crate::decode::generic::ContextGatherer;
use crate::error::{ParseError, RegionError, Result, bail};
use crate::reader::Reader;

/// Generic refinement region decoding procedure (6.3).
pub(crate) fn decode(
    header: &GenericRefinementRegionHeader<'_>,
    reference: &Bitmap,
    ctx: &mut ScratchBuffers,
) -> Result<RegionBitmap> {
    let mut region = Bitmap::new_with(
        header.region_info.width,
        header.region_info.height,
        header.region_info.x_location,
        header.region_info.y_location,
        false,
        &ctx.budget,
    )?;

    decode_into(header, reference, &mut region, ctx)?;

    Ok(RegionBitmap {
        bitmap: region,
        combination_operator: header.region_info.combination_operator,
    })
}

/// Decode a generic refinement region directly into an existing bitmap.
pub(crate) fn decode_into(
    header: &GenericRefinementRegionHeader<'_>,
    reference: &Bitmap,
    region: &mut Bitmap,
    ctx: &mut ScratchBuffers,
) -> Result<()> {
    let data = header.data;

    if header.region_info.width > reference.width || header.region_info.height > reference.height {
        bail!(RegionError::InvalidDimension);
    }

    let reference_dx = reference.x_location - header.region_info.x_location;
    let reference_dy = reference.y_location - header.region_info.y_location;

    let mut decoder = ArithmeticDecoder::new(data);
    let num_context_bits = header.template.context_bits();
    ctx.contexts.clear();
    ctx.contexts
        .resize(1 << num_context_bits, ArithmeticDecoderContext::default());

    decode_bitmap(
        &mut decoder,
        &mut ctx.contexts,
        region,
        reference,
        reference_dx,
        reference_dy,
        header.template,
        &header.adaptive_template_pixels,
        header.tpgron,
    )?;

    Ok(())
}

/// Parsed generic refinement region segment header (7.4.7.1).
#[derive(Debug, Clone)]
pub(crate) struct GenericRefinementRegionHeader<'a> {
    pub(crate) region_info: RegionSegmentInfo,
    pub(crate) template: RefinementTemplate,
    pub(crate) tpgron: bool,
    pub(crate) adaptive_template_pixels: Vec<AdaptiveTemplatePixel>,
    pub(crate) data: &'a [u8],
}

/// Parse a generic refinement region segment header (7.4.7.1).
pub(crate) fn parse<'a>(reader: &mut Reader<'a>) -> Result<GenericRefinementRegionHeader<'a>> {
    let region_info = parse_region_segment_info(reader)?;
    let flags = reader.read_byte().ok_or(ParseError::UnexpectedEof)?;
    let template = RefinementTemplate::from_byte(flags);
    let tpgron = flags & 0x02 != 0;
    let adaptive_template_pixels = if template == RefinementTemplate::Template0 {
        parse_refinement_at_pixels(reader)?
    } else {
        Vec::new()
    };
    let data = reader.tail().ok_or(ParseError::UnexpectedEof)?;

    Ok(GenericRefinementRegionHeader {
        region_info,
        template,
        tpgron,
        adaptive_template_pixels,
        data,
    })
}

fn has_default_at_pixels(at_pixels: &[AdaptiveTemplatePixel]) -> bool {
    at_pixels.len() >= 2
        && at_pixels[0].x == -1
        && at_pixels[0].y == -1
        && at_pixels[1].x == -1
        && at_pixels[1].y == -1
}

/// Gathers the contexts of template 0 with AT pixels at other than their
/// default locations.
struct RefinementContextGatherer<'a> {
    at_pixels: &'a [AdaptiveTemplatePixel],
    reference_dx: i32,
    reference_dy: i32,
    reg_y: u32,
    reg_cur_x: u32,
    reg_m1: Word,
    reg_cur: Word,
    ref_cur_x: i32,
    ref_m1: Word,
    ref_cur: Word,
    ref_p1: Word,
    ctx: u16,
}

const SHIFT_MASK_T0_CUSTOM: u16 = 0b0_1000_1011_0110;

impl<'a> RefinementContextGatherer<'a> {
    fn new(at_pixels: &'a [AdaptiveTemplatePixel], reference_dx: i32, reference_dy: i32) -> Self {
        Self {
            at_pixels,
            reference_dx,
            reference_dy,
            reg_y: 0,
            reg_cur_x: 0,
            reg_m1: 0,
            reg_cur: 0,
            ref_cur_x: 0,
            ref_m1: 0,
            ref_cur: 0,
            ref_p1: 0,
            ctx: 0,
        }
    }

    fn start_row(&mut self, region: &Bitmap, reference: &Bitmap, y: u32) {
        self.reg_y = y;

        self.reg_cur_x = 0;
        self.reg_m1 = if y >= 1 {
            ContextGatherer::load_word(region, y - 1, 0)
        } else {
            0
        };
        self.reg_cur = 0;

        self.load_reference_words(reference, -self.reference_dx - 1);
        let rbx = 1;

        let reg_m1_0 = ContextGatherer::get_buf_pixel(self.reg_m1, 0);
        let ref_m1_0 = ContextGatherer::get_buf_pixel(self.ref_m1, rbx);
        let ref_cur_m1 = ContextGatherer::get_buf_pixel(self.ref_cur, rbx - 1);
        let ref_cur_0 = ContextGatherer::get_buf_pixel(self.ref_cur, rbx);
        let ref_p1_m1 = ContextGatherer::get_buf_pixel(self.ref_p1, rbx - 1);
        let ref_p1_0 = ContextGatherer::get_buf_pixel(self.ref_p1, rbx);
        self.ctx = (reg_m1_0 << 10)
            | (ref_m1_0 << 6)
            | (ref_cur_m1 << 4)
            | (ref_cur_0 << 3)
            | (ref_p1_m1 << 1)
            | ref_p1_0;
    }

    #[inline(always)]
    fn maybe_reload_buffers(&mut self, region: &Bitmap, reference: &Bitmap, x: u32) {
        if x + 1 >= self.reg_cur_x + WORD_BITS {
            let new_start = x.saturating_sub(1);
            self.reg_cur_x = new_start;
            self.reg_m1 = if self.reg_y >= 1 {
                ContextGatherer::load_word(region, self.reg_y - 1, new_start)
            } else {
                0
            };
            self.reg_cur = ContextGatherer::load_word(region, self.reg_y, new_start);
        }

        let ref_x = x as i32 - self.reference_dx;
        if ref_x + 1 >= self.ref_cur_x + WORD_BITS as i32 {
            self.load_reference_words(reference, ref_x - 1);
        }
    }

    /// Load the rows above, at and below the current row of the reference
    /// bitmap, starting at column `start`, which may be negative.
    fn load_reference_words(&mut self, reference: &Bitmap, start: i32) {
        let ref_y = self.reg_y as i32 - self.reference_dy;
        let load = |row: i32| {
            // Negative rows wrap to large values, which lie outside the bitmap.
            let row = row as u32;
            if start >= 0 {
                ContextGatherer::load_word(reference, row, start as u32)
            } else if start > -(WORD_BITS as i32) {
                ContextGatherer::load_word(reference, row, 0) >> start.unsigned_abs()
            } else {
                0
            }
        };

        self.ref_cur_x = start;
        self.ref_m1 = load(ref_y - 1);
        self.ref_cur = load(ref_y);
        self.ref_p1 = load(ref_y + 1);
    }

    /// The position of the reference pixel corresponding to region pixel `x`
    /// within the reference buffers.
    #[inline(always)]
    fn reference_buffer_x(&self, x: u32) -> u32 {
        (x as i32 - self.reference_dx - self.ref_cur_x) as u32
    }

    #[inline(always)]
    fn tpgr_all_same(&self, x: u32) -> bool {
        let rbx = self.reference_buffer_x(x);

        // The buffers are reloaded such that the pixels left and right of
        // `rbx` always lie within them.
        #[inline(always)]
        fn extract_3bits(buf: Word, rbx: u32) -> u32 {
            #[allow(trivial_numeric_casts)]
            #[allow(clippy::unnecessary_cast)]
            {
                ((buf >> (WORD_SHIFT - rbx - 1)) & 0b111) as u32
            }
        }

        let m1 = extract_3bits(self.ref_m1, rbx);
        let cur = extract_3bits(self.ref_cur, rbx);
        let p1 = extract_3bits(self.ref_p1, rbx);

        // Check that all 9 pixels are the same.
        m1 == cur && cur == p1 && (cur == 0 || cur == 0b111)
    }

    #[inline(always)]
    fn ref_center_pixel(&self, x: u32) -> u8 {
        let rbx = self.reference_buffer_x(x);

        ContextGatherer::get_buf_pixel(self.ref_cur, rbx) as u8
    }

    #[inline(always)]
    fn update_current_row(&mut self, x: u32, value: u8) {
        let bx = x - self.reg_cur_x;
        debug_assert!(bx < WORD_BITS);
        let bit_pos = WORD_SHIFT - bx;
        #[allow(trivial_numeric_casts)]
        let mask = (1 as Word) << bit_pos;
        self.reg_cur = (self.reg_cur & !mask) | ((value as Word) << bit_pos);
    }

    #[inline(always)]
    fn gather_template0_custom(&mut self, region: &Bitmap, reference: &Bitmap, x: u32) -> u16 {
        let bx = x - self.reg_cur_x;
        let ref_x_i = x as i32 - self.reference_dx;
        let rbx = self.reference_buffer_x(x);

        let xi = x as i32;
        let yi = self.reg_y as i32;
        let ref_y = yi - self.reference_dy;
        let at1 = self.at_pixels[0];
        let at2 = self.at_pixels[1];

        let new_pixels = ((region.get_pixel((xi + at1.x as i32) as u32, (yi + at1.y as i32) as u32)
            as u16)
            << 12)
            | (ContextGatherer::get_buf_pixel(self.reg_m1, bx + 1) << 10)
            | (ContextGatherer::get_buf_pixel(self.reg_cur, bx.wrapping_sub(1)) << 9)
            | ((reference.get_pixel(
                (ref_x_i + at2.x as i32) as u32,
                (ref_y + at2.y as i32) as u32,
            ) as u16)
                << 8)
            | (ContextGatherer::get_buf_pixel(self.ref_m1, rbx + 1) << 6)
            | (ContextGatherer::get_buf_pixel(self.ref_cur, rbx + 1) << 3)
            | ContextGatherer::get_buf_pixel(self.ref_p1, rbx + 1);

        self.ctx = ((self.ctx << 1) & SHIFT_MASK_T0_CUSTOM) | new_pixels;
        self.ctx
    }
}

/// Decode a refinement bitmap (6.3.5.6).
///
/// Rows after the decoder is exhausted (see
/// [`ArithmeticDecoder::is_exhausted`]) keep their initial value.
pub(crate) fn decode_bitmap(
    decoder: &mut ArithmeticDecoder<'_>,
    contexts: &mut [ArithmeticDecoderContext],
    region: &mut Bitmap,
    reference: &Bitmap,
    reference_dx: i32,
    reference_dy: i32,
    gr_template: RefinementTemplate,
    adaptive_template_pixels: &[AdaptiveTemplatePixel],
    tpgron: bool,
) -> Result<()> {
    // Bitmaps are at most `MAX_DIMENSION` pixels wide and high, so with
    // larger offsets all reference pixels lie outside the reference bitmap
    // anyway. Clamping keeps the coordinates within `i32`.
    const MAX_OFFSET: i32 = 4 * MAX_DIMENSION as i32;
    let dx = reference_dx.clamp(-MAX_OFFSET, MAX_OFFSET);
    let dy = reference_dy.clamp(-MAX_OFFSET, MAX_OFFSET);

    if gr_template == RefinementTemplate::Template0
        && !has_default_at_pixels(adaptive_template_pixels)
    {
        let mut gatherer = RefinementContextGatherer::new(adaptive_template_pixels, dx, dy);
        decode_custom(decoder, contexts, region, reference, &mut gatherer, tpgron);

        return Ok(());
    }

    let (mut regs, stream) = decoder.split();
    match gr_template {
        RefinementTemplate::Template0 => decode_default::<8192>(
            &mut regs,
            stream,
            contexts,
            region,
            reference,
            dx,
            dy,
            tpgron,
            SLTP_CONTEXT_T0,
            TEMPLATE0,
        ),
        RefinementTemplate::Template1 => decode_default::<1024>(
            &mut regs,
            stream,
            contexts,
            region,
            reference,
            dx,
            dy,
            tpgron,
            SLTP_CONTEXT_T1,
            TEMPLATE1,
        ),
    }
    decoder.merge(regs);

    Ok(())
}

/// The contexts used to decode SLTP (Figures 14 and 15).
const SLTP_CONTEXT_T0: usize = 0b0000000010000;
const SLTP_CONTEXT_T1: usize = 0b0000001000;

/// Decode a refinement bitmap with template 0 and AT pixels at other than
/// their default locations (6.3.5.6).
fn decode_custom(
    decoder: &mut ArithmeticDecoder<'_>,
    contexts: &mut [ArithmeticDecoderContext],
    region: &mut Bitmap,
    reference: &Bitmap,
    gatherer: &mut RefinementContextGatherer<'_>,
    tpgron: bool,
) {
    let mut ltp = false;

    for y in 0..region.height {
        if decoder.is_exhausted() {
            break;
        }

        if tpgron {
            ltp ^= decoder.read_bit(&mut contexts[SLTP_CONTEXT_T0]) != 0;
        }

        gatherer.start_row(region, reference, y);

        for x in 0..region.width {
            gatherer.maybe_reload_buffers(region, reference, x);
            let context = gatherer.gather_template0_custom(region, reference, x) as usize;

            // With LTP = 1, a pixel whose 3 × 3 pixel neighborhood in the
            // reference has a single color takes that color.
            let value = if ltp && gatherer.tpgr_all_same(x) {
                gatherer.ref_center_pixel(x)
            } else {
                decoder.read_bit(&mut contexts[context]) as u8
            };

            if value != 0 {
                region.set_pixel(x, y, value);
                gatherer.update_current_row(x, value);
            }
        }
    }
}

/// The context of a template with its default AT pixels, as the windows of
/// four rows and one bit of the current row (Figures 12 and 13).
#[derive(Clone, Copy)]
struct DefaultTemplate {
    /// Row y - 1 of the region.
    reg_m1: RowWindow,
    /// Rows y - 1, y and y + 1 of the reference.
    ref_m1: RowWindow,
    ref_cur: RowWindow,
    ref_p1: RowWindow,
    /// The context bit of the pixel to the left in the current row.
    cur_bit: u32,
}

const TEMPLATE0: DefaultTemplate = DefaultTemplate {
    reg_m1: RowWindow::new(0x1C00, 11),
    ref_m1: RowWindow::new(0x01C0, 7),
    ref_cur: RowWindow::new(0x0038, 4),
    ref_p1: RowWindow::new(0x0007, 1),
    cur_bit: 9,
};

const TEMPLATE1: DefaultTemplate = DefaultTemplate {
    reg_m1: RowWindow::new(0x0380, 8),
    ref_m1: RowWindow::new(0x0020, 5),
    ref_cur: RowWindow::new(0x001C, 3),
    ref_p1: RowWindow::new(0x0003, 1),
    cur_bit: 6,
};

/// The template pixels of one row.
#[derive(Clone, Copy)]
struct RowWindow {
    /// The context bits of the row's pixels.
    mask: u32,
    /// The context bit of the pixel in the current column.
    center: u32,
}

impl RowWindow {
    const fn new(mask: u32, center: u32) -> Self {
        Self { mask, center }
    }

    #[inline(always)]
    fn bits(self, window: u64) -> u32 {
        ((window >> (62 - self.center)) as u32) & self.mask
    }
}

/// The pixels around the current one: windows of four rows that hold the
/// pixel in the current column at bit 62, and the preceding pixels of the
/// current row, the latest in bit 0.
#[derive(Clone, Copy)]
struct Neighborhood {
    reg_m1: u64,
    ref_m1: u64,
    ref_cur: u64,
    ref_p1: u64,
    cur: Word,
}

impl DefaultTemplate {
    #[inline(always)]
    fn context(self, n: Neighborhood) -> usize {
        (self.reg_m1.bits(n.reg_m1)
            | self.ref_m1.bits(n.ref_m1)
            | self.ref_cur.bits(n.ref_cur)
            | self.ref_p1.bits(n.ref_p1)
            | ((n.cur & 1) << self.cur_bit)) as usize
    }
}

impl Neighborhood {
    /// Append the next pixel of the current row.
    #[inline(always)]
    fn push(&mut self, pixel: Word) {
        self.reg_m1 <<= 1;
        self.ref_m1 <<= 1;
        self.ref_cur <<= 1;
        self.ref_p1 <<= 1;
        self.cur = (self.cur << 1) | pixel;
    }
}

/// Decode a refinement bitmap whose template has its default AT pixels
/// (6.3.5.6). `N` is the number of contexts of the template.
#[inline(always)]
fn decode_default<const N: usize>(
    regs: &mut ArithmeticRegisters,
    stream: &mut ArithmeticStream<'_>,
    contexts: &mut [ArithmeticDecoderContext],
    region: &mut Bitmap,
    reference: &Bitmap,
    dx: i32,
    dy: i32,
    tpgron: bool,
    sltp_context: usize,
    template: DefaultTemplate,
) {
    let contexts: &mut [ArithmeticDecoderContext; N] =
        contexts.first_chunk_mut().expect("a context per label");
    let stride = region.stride as usize;
    let full_words = (region.width / WORD_BITS) as usize;
    let rem_bits = region.width % WORD_BITS;
    let mut ltp = false;

    for y in 0..region.height as i32 {
        if regs.is_exhausted(stream) {
            break;
        }

        if tpgron {
            ltp ^= regs.read_bit(stream, &mut contexts[sltp_context]) != 0;
        }

        let ref_y = y - dy;
        let mut cur = 0;

        for w in 0..stride {
            let pixels = if w < full_words { WORD_BITS } else { rem_bits };
            let x = w as i32 * WORD_BITS as i32;
            let ref_m1 = load_window(reference, ref_y - 1, x - dx);
            let ref_cur = load_window(reference, ref_y, x - dx);
            let ref_p1 = load_window(reference, ref_y + 1, x - dx);
            let mut n = Neighborhood {
                reg_m1: load_window(region, y - 1, x) << 30,
                ref_m1: ref_m1 << 30,
                ref_cur: ref_cur << 30,
                ref_p1: ref_p1 << 30,
                cur,
            };

            if ltp {
                // A typical pixel takes the value its reference neighborhood
                // has in common; the others are decoded.
                let typical = typical_pixels(ref_m1, ref_cur, ref_p1);

                if pixels == WORD_BITS && typical == Word::MAX {
                    n.cur = (ref_cur >> 1) as Word;
                } else {
                    for i in 0..pixels {
                        if (typical << i) >> WORD_SHIFT == 0 {
                            decode_bit(regs, stream, contexts, template, &mut n);
                        } else {
                            n.push((n.ref_cur >> 62) as Word & 1);
                        }
                    }
                }
            } else {
                decode_word(regs, stream, contexts, template, &mut n, pixels);
            }

            cur = n.cur;
            region.data[y as usize * stride + w] = cur << (WORD_BITS - pixels);
        }
    }
}

/// Decode the next `pixels` pixels, at most a word, into `n.cur`.
#[inline(always)]
fn decode_word<const N: usize>(
    regs: &mut ArithmeticRegisters,
    stream: &mut ArithmeticStream<'_>,
    contexts: &mut [ArithmeticDecoderContext; N],
    template: DefaultTemplate,
    n: &mut Neighborhood,
    pixels: u32,
) {
    // With no black pixel around, the context stays 0 as long as white
    // pixels are decoded.
    let blank = n.cur & 1 == 0
        && (n.reg_m1 | n.ref_m1 | n.ref_cur | n.ref_p1) == 0
        && contexts[0].mps() == 0;

    if blank && regs.decode_mps_run(contexts[0], pixels) {
        n.cur = 0;
        return;
    }

    for _ in 0..pixels {
        decode_bit(regs, stream, contexts, template, n);
    }
}

/// Decode the next pixel.
#[inline(always)]
fn decode_bit<const N: usize>(
    regs: &mut ArithmeticRegisters,
    stream: &mut ArithmeticStream<'_>,
    contexts: &mut [ArithmeticDecoderContext; N],
    template: DefaultTemplate,
    n: &mut Neighborhood,
) {
    let context = template.context(*n);
    n.push(regs.read_bit(stream, &mut contexts[context]));
}

/// The 34 pixels of `row` that start one to the left of `x`, in the low bits
/// with the first one highest. Pixels outside the bitmap are 0.
#[inline(always)]
fn load_window(bitmap: &Bitmap, row: i32, x: i32) -> u64 {
    const MASK: u64 = (1 << 34) - 1;

    if row < 0 || row >= bitmap.height as i32 {
        return 0;
    }

    let stride = bitmap.stride as usize;
    let row = &bitmap.data[row as usize * stride..][..stride];

    // Most symbols are at most one word wide.
    if let [word] = row {
        let word = u64::from(*word);
        let window = if x >= -1 {
            word.unbounded_shl((x + 1) as u32)
        } else {
            word.unbounded_shr((-x - 1) as u32)
        };

        return window & MASK;
    }

    let word = |i: i32| {
        usize::try_from(i)
            .ok()
            .and_then(|i| row.get(i))
            .map_or(0, |&word| u64::from(word))
    };

    let start = x - 1;
    let index = start.div_euclid(WORD_BITS as i32);
    let bit = start.rem_euclid(WORD_BITS as i32);
    let words = (word(index) << WORD_BITS) | word(index + 1);
    let window = if bit <= 30 {
        words >> (30 - bit)
    } else {
        (words << 1) | (word(index + 2) >> WORD_SHIFT)
    };

    window & MASK
}

/// The pixels, the first one highest, whose 3 × 3 pixel neighborhood in the
/// reference has a single color (6.3.5.6, step 3 d) i)), given the windows of
/// its three rows.
#[inline(always)]
fn typical_pixels(m1: u64, cur: u64, p1: u64) -> Word {
    let rows = [m1, cur, p1];
    let any = rows.iter().fold(0, |acc, r| acc | (r >> 1) | r | (r << 1));
    let all = rows
        .iter()
        .fold(u64::MAX, |acc, r| acc & (r >> 1) & r & (r << 1));

    ((!any | all) >> 1) as Word
}
