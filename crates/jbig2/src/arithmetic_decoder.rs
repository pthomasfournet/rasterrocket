//! The arithmetic decoder, described in Annex E.
//!
//! The arithmetic decoder keeps track of some state and continuously receives
//! context labels as input, each time yielding a new bit from the original data
//! as output.
//!
//! The state is that of the software conventions of Annex G with two changes
//! of representation. The C register holds up to 32 bits of lookahead below
//! the 16 bits it is compared on, so bytes are read ahead of the decision that
//! needs them. The A register is kept as its distance `slack` to the smallest
//! value for which a decision stays on the MPS path without renormalization,
//! which makes that path one subtraction and one comparison.

/// The number of bytes a decoder may supply past the end of its data before
/// it counts as exhausted. Data terminated by the FLUSH procedure (T.88
/// E.2.9) needs no more than a few of them, two more for each trailing
/// 0xFF 0x7F pair an encoder has removed. Beyond the limit the output no
/// longer depends on the data, so bitmap decoding stops there, which keeps
/// the number of pixels decoded from a segment proportional to its length
/// instead of to the dimensions in its header.
const MAX_OVERRUN_BYTES: u32 = 64;

/// The rows of Table E.1: Qe, NMPS, NLPS and SWITCH.
#[rustfmt::skip]
const RAW_QE_TABLE: [(u16, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0AC1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1C01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1C01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0AC1, 31, 28, false),
    (0x09C1, 32, 29, false),
    (0x08A1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02A1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

/// The context states, indexed by `(I << 1) | MPS` and packed as
/// `Qe | (next state after an MPS << 16) | (next state after an LPS << 24)`.
/// NMPS leaves the MPS unchanged, so bit 16 is the MPS of the state itself.
static QE_TABLE: [u32; 256] = {
    let mut table = [0x5601_u32; 256];
    let mut i = 0;

    while i < RAW_QE_TABLE.len() {
        let (qe, nmps, nlps, switch) = RAW_QE_TABLE[i];
        let mut mps = 0_u8;

        while mps < 2 {
            let state = (i << 1) | (mps as usize);
            let next_mps = (nmps << 1) | mps;
            let next_lps = (nlps << 1) | (mps ^ (switch as u8));
            table[state] = (qe as u32) | ((next_mps as u32) << 16) | ((next_lps as u32) << 24);
            mps += 1;
        }

        i += 1;
    }

    table
};

/// The registers of the decoder, which decode loops keep in local variables
/// (see [`ArithmeticDecoder::split`]).
#[derive(Clone, Copy)]
pub(crate) struct ArithmeticRegisters {
    /// The C register: Chigh in the top 16 bits, followed by `shift_count`
    /// bits read from the data.
    c: u64,
    /// A - `limit`.
    slack: i32,
    /// The smallest A that needs no renormalization and exceeds Chigh.
    limit: u32,
    /// The number of bits of `c` that have been read but not shifted into
    /// Chigh.
    shift_count: u32,
}

/// The encoded data of the decoder.
#[derive(Clone)]
pub(crate) struct ArithmeticStream<'a> {
    data: &'a [u8],
    /// The position of the next byte to read.
    pos: u32,
    /// The number of bytes supplied at a marker or past the end of the data,
    /// where BYTEIN feeds 1-bits instead of encoded data (T.88 E.3.4),
    /// including those still in the lookahead.
    markers_read: u32,
    /// Whether the last byte read is 0xFF, after which 7 bits follow.
    prev_is_ff: bool,
}

#[derive(Clone)]
pub(crate) struct ArithmeticDecoder<'a> {
    regs: ArithmeticRegisters,
    stream: ArithmeticStream<'a>,
}

impl<'a> ArithmeticDecoder<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut decoder = Self {
            regs: ArithmeticRegisters {
                c: 0,
                slack: 0,
                limit: 0x8000,
                shift_count: 0,
            },
            stream: ArithmeticStream {
                data,
                pos: 0,
                markers_read: 0,
                prev_is_ff: false,
            },
        };

        decoder.initialize();

        decoder
    }

    /// A copy of the registers and the stream they read from, for a decode
    /// loop that returns the registers with [`Self::merge`].
    #[inline(always)]
    pub(crate) fn split(&mut self) -> (ArithmeticRegisters, &mut ArithmeticStream<'a>) {
        (self.regs, &mut self.stream)
    }

    /// Store the registers taken by [`Self::split`].
    #[inline(always)]
    pub(crate) fn merge(&mut self, regs: ArithmeticRegisters) {
        self.regs = regs;
    }

    /// See [`ArithmeticRegisters::is_exhausted`].
    #[inline(always)]
    pub(crate) fn is_exhausted(&self) -> bool {
        self.regs.is_exhausted(&self.stream)
    }

    /// Read the next bit using the given context label.
    #[inline(always)]
    pub(crate) fn read_bit(&mut self, context: &mut ArithmeticDecoderContext) -> u32 {
        self.regs.read_bit(&mut self.stream, context)
    }

    /// The INITDEC procedure from E.3.5, in the version of Annex G.
    fn initialize(&mut self) {
        let b0 = self.stream.data.first().copied().unwrap_or(0xFF);
        let c0 = u64::from(b0 ^ 0xFF) << 48;
        self.stream.prev_is_ff = b0 == 0xFF;
        self.stream.pos = u32::from(!self.stream.data.is_empty());

        let (c, shift_count) = self.stream.read_byte(c0);
        (self.regs.c, self.regs.shift_count) = self.stream.refill(c << 7, shift_count - 7);
        self.regs.update_limit_and_slack(0x8000);
    }
}

impl ArithmeticRegisters {
    /// Whether the decoder has consumed more than [`MAX_OVERRUN_BYTES`] bytes
    /// past the end of its data, after which its output no longer depends on
    /// the data.
    ///
    /// Bytes in the lookahead do not count. Once a marker is reached every
    /// later byte is one too, so the whole bytes at the end of the lookahead
    /// are the unconsumed ones.
    #[inline(always)]
    pub(crate) fn is_exhausted(&self, stream: &ArithmeticStream<'_>) -> bool {
        stream.markers_read.saturating_sub(self.shift_count / 8) > MAX_OVERRUN_BYTES
    }

    /// Decodes `count` symbols with `context` if all of them are the more
    /// probable symbol of the context and are decoded without
    /// renormalization, and returns whether it did.
    ///
    /// Such decodes only subtract Qe from A and leave the context unchanged,
    /// so whether all of them stay on that path only depends on the current
    /// state.
    #[inline(always)]
    pub(crate) fn decode_mps_run(&mut self, context: ArithmeticDecoderContext, count: u32) -> bool {
        let total_qe = (context.qe() * count) as i32;

        if self.slack >= total_qe {
            self.slack -= total_qe;
            true
        } else {
            false
        }
    }

    /// Read the next bit using the given context label.
    #[inline(always)]
    pub(crate) fn read_bit(
        &mut self,
        stream: &mut ArithmeticStream<'_>,
        context: &mut ArithmeticDecoderContext,
    ) -> u32 {
        let next_slack = self.slack - context.qe() as i32;

        if next_slack >= 0 {
            self.slack = next_slack;
            return context.mps();
        }

        let (a, d) = self.decode(stream, self.a(), context);
        self.update_limit_and_slack(a);
        d
    }

    /// The A register.
    #[inline(always)]
    fn a(&self) -> u32 {
        (self.slack + self.limit as i32) as u32
    }

    /// The DECODE procedure from E.3.2, with MPS_EXCHANGE, LPS_EXCHANGE and
    /// RENORMD, starting from the value `a` of the A register. Returns the
    /// new A and the decoded bit.
    ///
    /// `slack` and `limit` are left for the caller to update.
    #[inline(always)]
    fn decode(
        &mut self,
        stream: &mut ArithmeticStream<'_>,
        a: u32,
        context: &mut ArithmeticDecoderContext,
    ) -> (u32, u32) {
        let entry = context.0;
        let qe = entry & 0xFFFF;
        let a_sub = a - qe;
        let lps_interval = (self.c >> 48) as u32 >= a_sub;

        if lps_interval {
            self.c -= u64::from(a_sub) << 48;
        }

        let a_new = if lps_interval { qe } else { a_sub };
        // The conditional exchange: the smaller interval is the LPS.
        let is_lps = (a_sub < qe) ^ lps_interval;
        let d = context.mps() ^ u32::from(is_lps);
        let shifts = a_new.leading_zeros() - 16;

        let next_state = if is_lps { entry >> 24 } else { entry >> 16 } as u8;
        let next_entry = QE_TABLE[next_state as usize];
        // The state only changes with a renormalization.
        context.0 = if shifts != 0 { next_entry } else { entry };

        if shifts <= self.shift_count {
            self.c <<= shifts;
            self.shift_count -= shifts;

            if self.shift_count < 16 {
                (self.c, self.shift_count) = stream.refill(self.c, self.shift_count);
            }

            (a_new << shifts, d)
        } else {
            let a;
            (self.c, self.shift_count, a) =
                stream.renormalize_slow(self.c, self.shift_count, a_new);
            (a, d)
        }
    }

    #[inline(always)]
    fn update_limit_and_slack(&mut self, a: u32) {
        self.limit = (((self.c >> 48) as u32) + 1).max(0x8000);
        self.slack = a as i32 - self.limit as i32;
    }
}

impl ArithmeticStream<'_> {
    /// The RENORMD procedure from E.3.3, reading each byte only when no bits
    /// are left.
    #[cold]
    #[inline(never)]
    fn renormalize_slow(
        &mut self,
        mut c: u64,
        mut shift_count: u32,
        mut a: u32,
    ) -> (u64, u32, u32) {
        while a & 0x8000 == 0 {
            if shift_count == 0 {
                (c, shift_count) = self.read_byte(c);
            }

            let shifts_needed = a.leading_zeros() - 16;
            let batch = shifts_needed.min(shift_count);
            a <<= batch;
            c <<= batch;
            shift_count -= batch;
        }

        if shift_count < 16 {
            (c, shift_count) = self.refill(c, shift_count);
        }

        (c, shift_count, a)
    }

    /// The BYTEIN procedure from E.3.4, in the version of Annex G, for a C
    /// register without lookahead. Returns the new C and shift count.
    fn read_byte(&mut self, c: u64) -> (u64, u32) {
        let byte = self.next_byte();

        if !self.prev_is_ff {
            self.advance(byte);
            (c | u64::from(!byte) << 40, 8)
        } else if byte > 0x8F {
            self.markers_read = self.markers_read.saturating_add(1);
            (c, 8)
        } else {
            self.advance(byte);
            // Negative for bytes from 0x80, which borrow from Chigh.
            let delta = 0xFE00_i64 - (i64::from(byte) << 9);
            (c.wrapping_add((delta << 32) as u64), 7)
        }
    }

    /// Read bytes into the lookahead until it holds at least 16 bits.
    #[cold]
    #[inline(never)]
    fn refill(&mut self, mut c: u64, mut shift_count: u32) -> (u64, u32) {
        if !self.prev_is_ff
            && let Some(chunk) = self
                .data
                .get(self.pos as usize..)
                .and_then(|data| data.first_chunk::<4>())
            && !chunk.contains(&0xFF)
        {
            c |= u64::from(!u32::from_be_bytes(*chunk)) << (16 - shift_count);
            self.pos += 4;
            return (c, shift_count + 32);
        }

        while shift_count < 16 {
            let byte = self.next_byte();

            if !self.prev_is_ff {
                self.advance(byte);
                c |= u64::from(!byte) << (40 - shift_count);
                shift_count += 8;
            } else if byte > 0x8F {
                self.markers_read = self.markers_read.saturating_add(1);
                shift_count += 8;
            } else if byte >= 0x80 {
                // Such a byte borrows from Chigh, which must not happen
                // before the decisions that precede it, so it is left to
                // `read_byte`.
                break;
            } else {
                self.advance(byte);
                c |= (0xFE00 - (u64::from(byte) << 9)) << (32 - shift_count);
                shift_count += 7;
            }
        }

        (c, shift_count)
    }

    /// The next byte, where 0xFF bytes extend the data (E.3.4).
    #[inline(always)]
    fn next_byte(&self) -> u8 {
        self.data.get(self.pos as usize).copied().unwrap_or(0xFF)
    }

    /// Move past `byte`, the byte at the current position.
    #[inline(always)]
    fn advance(&mut self, byte: u8) {
        self.pos += u32::from((self.pos as usize) < self.data.len());
        self.prev_is_ff = byte == 0xFF;
    }
}

/// The state of a context label: its entry of [`QE_TABLE`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct ArithmeticDecoderContext(u32);

impl Default for ArithmeticDecoderContext {
    #[inline(always)]
    fn default() -> Self {
        Self(QE_TABLE[0])
    }
}

impl ArithmeticDecoderContext {
    #[inline(always)]
    pub(crate) fn qe(self) -> u32 {
        self.0 & 0xFFFF
    }

    #[inline(always)]
    pub(crate) fn mps(self) -> u32 {
        (self.0 >> 16) & 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// The decoder as the flow charts of Annex G state it, reading each byte
    /// when the shift that needs it is made.
    struct FlowChart<'a> {
        data: &'a [u8],
        c: u32,
        a: u32,
        position: usize,
        shift_count: u32,
        overrun: u32,
    }

    impl<'a> FlowChart<'a> {
        fn new(data: &'a [u8]) -> Self {
            let mut decoder = Self {
                data,
                c: 0,
                a: 0x8000,
                position: 0,
                shift_count: 0,
                overrun: 0,
            };
            decoder.c = u32::from(decoder.byte(0) ^ 0xFF) << 16;
            decoder.byte_in();
            decoder.c <<= 7;
            decoder.shift_count -= 7;
            decoder
        }

        fn byte(&self, offset: usize) -> u8 {
            let byte = self.data.get(self.position + offset);
            byte.copied().unwrap_or(0xFF)
        }

        fn byte_in(&mut self) {
            let (ones, scale, shift_count) = if self.byte(0) != 0xFF {
                (0xFF00, 8, 8)
            } else if self.byte(1) > 0x8F {
                self.shift_count = 8;
                self.overrun += 1;
                return;
            } else {
                (0xFE00, 9, 7)
            };
            self.position += 1;
            self.c = self
                .c
                .wrapping_add(ones)
                .wrapping_sub(u32::from(self.byte(0)) << scale);
            self.shift_count = shift_count;
        }

        /// `state` is the index I and the MPS.
        fn read_bit(&mut self, state: &mut (u8, u32)) -> u32 {
            let (qe, nmps, nlps, switch) = RAW_QE_TABLE[usize::from(state.0)];
            let qe = u32::from(qe);
            self.a -= qe;

            let lps_interval = self.c >> 16 >= self.a;
            if !lps_interval && self.a & 0x8000 != 0 {
                return state.1;
            }

            let is_lps = lps_interval != (self.a < qe);
            if lps_interval {
                self.c -= self.a << 16;
                self.a = qe;
            }

            let mps = state.1;
            if is_lps {
                *state = (nlps, mps ^ u32::from(switch));
            } else {
                state.0 = nmps;
            }

            while self.a & 0x8000 == 0 {
                if self.shift_count == 0 {
                    self.byte_in();
                }
                self.a <<= 1;
                self.c <<= 1;
                self.shift_count -= 1;
            }

            mps ^ u32::from(is_lps)
        }
    }

    /// Pseudo-random bytes, a quarter of them 0xFF and a quarter 0x7F to
    /// 0x90, so that stuffed bytes, borrows and markers all occur.
    fn noise(seed: &mut u32, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let byte = (*seed >> 16) as u8;
                match *seed >> 30 {
                    0 => 0xFF,
                    1 => 0x7F + byte % 18,
                    _ => byte,
                }
            })
            .collect()
    }

    /// Reading ahead changes neither a decision nor the one at which the
    /// decoder counts as exhausted, whatever the data.
    #[test]
    fn decisions_match_the_flow_charts() {
        const CONTEXTS: usize = 16;
        let mut seed = 1;

        for len in 0..600 {
            let data = noise(&mut seed, len % 97);
            let mut expected = FlowChart::new(&data);
            let mut decoder = ArithmeticDecoder::new(&data);
            let mut states = [(0, 0); CONTEXTS];
            let mut contexts = [ArithmeticDecoderContext::default(); CONTEXTS];
            let mut label = 0;

            for i in 0..20_000 {
                assert_eq!(
                    decoder.is_exhausted(),
                    expected.overrun > MAX_OVERRUN_BYTES,
                    "decision {i} of {data:02X?}"
                );
                if decoder.is_exhausted() {
                    break;
                }

                let bit = expected.read_bit(&mut states[label]);
                assert_eq!(
                    decoder.read_bit(&mut contexts[label]),
                    bit,
                    "decision {i} of {data:02X?}"
                );
                label = (label << 1 | bit as usize) % CONTEXTS;
            }
        }
    }
}
