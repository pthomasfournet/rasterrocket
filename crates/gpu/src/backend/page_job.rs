//! The device-independent stages of one page raster: the checks of the
//! page against the caller's buffer, the choice of kernel, the push
//! constants, the input arrays, and, once the device has run, the check
//! of its status words and the copy of its rows.
//!
//! A device page row holds the row's samples packed, little-endian,
//! rounded up to whole 32-bit words ([`device_page_bytes`]), so the
//! read-back carries no pad bytes but a row's last few;
//! [`PageJob::finish`] writes each row's samples at its stride in the
//! caller's buffer, leaving the samples between rows unchanged.
//!
//! A page renders in horizontal [`Band`]s, each a dispatch over the tile
//! rows it spans into a device page of its rows alone: the whole page in
//! one band when its device page fits the device's binding limit
//! ([`PageJob::band_rows`]), else bands of the most whole tile rows that
//! fit, and fewer rows when the band's buffers do not fit the memory left
//! ([`reserve_bands`]).  Every band reads the same inputs, binned once
//! for the whole page, and the raster computes each pixel in page
//! coordinates, so a pixel's value does not depend on the band holding it.
//!
//! [`PageClock`] keeps the mean time page rasters hold a device, and
//! [`Laps`] the host clock of a timed page.

use std::cell::Cell;
use std::mem::DropGuard;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::backend::kernel_status::{self, STATUS_WORDS};
use crate::backend::{BackendError, Result};
use crate::page::{PAGE_TILE, PageCommands, PageSample, TableBases, TileBins, pack_rgb};

/// The bytes of the page raster's push constants: the 16 words of
/// `Params` in `kernels/page_raster.slang`.
pub(crate) const PUSH_BYTES: usize = 64;

/// The words of the push constants before the band's rows.
const PAGE_WORDS: usize = 14;

thread_local! {
    /// The most tile rows of a band the page rasters of this thread take,
    /// 0 for no bound of its own: [`with_page_bands`].
    static BAND_TILE_ROWS: Cell<u32> = const { Cell::new(0) };
    /// The bands the page rasters of this thread have dispatched.
    static BANDS_DISPATCHED: Cell<u64> = const { Cell::new(0) };
}

/// Run `f` with the page rasters of this thread bounded to bands of at
/// most `tile_rows` tile rows, and return its result with the bands they
/// dispatched.  A `tile_rows` of 0 sets no bound.
pub(crate) fn with_page_bands<R>(tile_rows: u32, f: impl FnOnce() -> R) -> (R, u64) {
    let restore = DropGuard::new(
        (
            BAND_TILE_ROWS.replace(tile_rows),
            BANDS_DISPATCHED.replace(0),
        ),
        |(rows, dispatched)| {
            BAND_TILE_ROWS.set(rows);
            BANDS_DISPATCHED.set(dispatched);
        },
    );
    let result = f();
    let bands = BANDS_DISPATCHED.get();
    drop(restore);
    (result, bands)
}

/// Count one band dispatched on this thread.
pub(crate) fn count_band() {
    BANDS_DISPATCHED.set(BANDS_DISPATCHED.get().saturating_add(1));
}

/// The page rows `y0 .. y0 + rows` of a page raster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Band {
    /// The first row, a multiple of [`PAGE_TILE`].
    pub(crate) y0: u32,
    /// The rows, at least one.
    pub(crate) rows: u32,
}

/// A device's bound on the bytes of one storage binding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BindingLimit {
    /// The bound's name, for [`BackendError::DeviceLimit`].
    pub(crate) limit: &'static str,
    /// The most bytes of a binding.
    pub(crate) max: u64,
}

/// The most byte slices one input of the page raster is made of: the
/// parts of the coverage table ([`PageCommands::table_parts`]).
const MAX_PARTS: usize = 8;

/// One input array of the page raster: consecutive byte slices, staged
/// end to end into one device buffer.
#[derive(Clone, Copy)]
pub(crate) struct InputParts<'b> {
    /// The input, for diagnostic context.
    pub(crate) what: &'static str,
    parts: [&'b [u8]; MAX_PARTS],
    n: usize,
}

impl<'b> InputParts<'b> {
    const fn one(what: &'static str, bytes: &'b [u8]) -> Self {
        let mut parts: [&[u8]; MAX_PARTS] = [&[]; MAX_PARTS];
        parts[0] = bytes;
        Self { what, parts, n: 1 }
    }

    /// The slices, in order.
    pub(crate) fn parts(&self) -> &[&'b [u8]] {
        &self.parts[..self.n]
    }

    /// The bytes of the input.
    pub(crate) fn len(&self) -> usize {
        self.parts().iter().map(|p| p.len()).sum()
    }
}

/// One page raster of a [`PageCommands`] list into a caller's buffer of
/// samples, between the checks and binning on the host and the read-back.
pub(crate) struct PageJob<'a> {
    page: &'a PageCommands,
    table: [&'a [u8]; MAX_PARTS],
    /// The page's tiles and the commands binned to each.
    pub(crate) bins: TileBins,
    /// Whether the page has outlines: it runs the raster that rasterises
    /// them and binds the status words.
    pub(crate) kernel_paths: bool,
    /// The kernel a fault in the status words is reported for.
    fault_kernel: &'static str,
    /// The push constants before the band's rows.
    push: [u32; PAGE_WORDS],
    /// The bytes of a device row.
    device_row: usize,
    /// The page's rows.
    height: u32,
    /// The samples of a packed row.
    row: usize,
    /// The caller's stride, in samples.
    stride: usize,
    /// The samples of the caller's buffer the page spans: the last row
    /// ends `row` samples after the start of row `height - 1`.
    pub(crate) span: usize,
}

impl<'a> PageJob<'a> {
    /// Check `page` against a buffer of `out_len` samples of `S` at
    /// `stride`, on a device that rasterises outlines when `paths`, and
    /// bin it; a fault in the status words of its outlines' raster is
    /// reported for the kernel `fault_kernel`.
    ///
    /// # Errors
    ///
    /// When the page has no pixel, its bytes or span exceed the address
    /// space, its depth is not that of `S`, `out_len` or `stride` is too
    /// small for it, it has outlines and `paths` is false, or its binning
    /// fails.
    pub(crate) fn prepare<S: PageSample>(
        page: &'a PageCommands,
        out_len: usize,
        stride: usize,
        paths: bool,
        fault_kernel: &'static str,
    ) -> Result<Self> {
        let (width, height) = (page.width() as usize, page.height() as usize);
        if width == 0 || height == 0 {
            return Err(BackendError::msg("render_page: the page has no pixel"));
        }
        let overflow = || {
            BackendError::msg(format!(
                "render_page: a {width}×{height} page of {}-bit samples at stride {stride} \
                 exceeds the address space",
                S::DEPTH.bits()
            ))
        };
        let row = width.checked_mul(3).ok_or_else(overflow)?;
        let (device_row, _) = device_page_bytes::<S>(width, height).ok_or_else(overflow)?;
        let span = stride
            .checked_mul(height - 1)
            .and_then(|n| n.checked_add(row))
            .ok_or_else(overflow)?;
        if page.depth() != S::DEPTH {
            return Err(BackendError::msg(format!(
                "render_page: a {}-bit page does not render into {}-bit samples",
                page.depth().bits(),
                S::DEPTH.bits()
            )));
        }
        if stride < row || out_len < span {
            return Err(BackendError::msg(format!(
                "render_page: a {width}×{height} page does not fit {out_len} samples at stride \
                 {stride}"
            )));
        }
        let kernel_paths = page.has_paths();
        if kernel_paths && !paths {
            return Err(BackendError::msg(
                "render_page: the page has outlines, which this device does not rasterise",
            ));
        }
        let bins = page.bin().map_err(BackendError::new)?;
        let (table, bases) = page.table_parts();
        let push = push_constants(page, &bins, bases);
        Ok(Self {
            page,
            table,
            bins,
            kernel_paths,
            fault_kernel,
            push,
            device_row,
            height: page.height(),
            row,
            stride,
            span,
        })
    }

    /// The five input arrays, in binding order: the commands, the
    /// coverage table words, the row offsets, the tile offsets and the
    /// tile items.
    pub(crate) fn inputs(&self) -> [InputParts<'_>; 5] {
        [
            InputParts::one(
                "render_page commands",
                bytemuck::cast_slice(self.page.cmds()),
            ),
            InputParts {
                what: "render_page coverage table",
                parts: self.table,
                n: MAX_PARTS,
            },
            InputParts::one(
                "render_page row offsets",
                bytemuck::cast_slice(self.page.row_starts()),
            ),
            InputParts::one(
                "render_page tile offsets",
                bytemuck::cast_slice(&self.bins.offsets),
            ),
            InputParts::one(
                "render_page tile items",
                bytemuck::cast_slice(&self.bins.items),
            ),
        ]
    }

    /// The rows of a band: the whole page when its device page fits
    /// `limit`, else the most whole tile rows whose device rows fit it,
    /// bounded by [`with_page_bands`] on this thread.
    ///
    /// # Errors
    ///
    /// [`BackendError::DeviceLimit`] for the page's pixels when the device
    /// rows of one tile row, or of the whole page if it is shorter, exceed
    /// `limit`.
    pub(crate) fn band_rows(&self, limit: BindingLimit) -> Result<u32> {
        let row = self.device_row as u64;
        let fit = limit.max / row;
        let tile = u64::from(PAGE_TILE);
        let height = u64::from(self.height);
        let bounded = match BAND_TILE_ROWS.get() {
            0 => height,
            tile_rows => u64::from(tile_rows) * tile,
        };
        if height <= fit.min(bounded) {
            return Ok(self.height);
        }
        let rows = (fit / tile * tile).min(bounded);
        if rows == 0 {
            return Err(BackendError::DeviceLimit {
                what: "render_page pixels",
                need: row * tile.min(height),
                limit: limit.limit,
                max: limit.max,
                unit: "bytes",
            });
        }
        Ok(u32::try_from(rows).expect("rows below the page's height fit u32"))
    }

    /// The bands of `rows` rows each, the last of the rows left, that
    /// cover the page, in order.
    pub(crate) fn bands(&self, rows: u32) -> impl Iterator<Item = Band> + use<> {
        let height = self.height;
        let rows = rows.max(1);
        (0..height.div_ceil(rows)).map(move |k| {
            let y0 = k * rows;
            Band {
                y0,
                rows: rows.min(height - y0),
            }
        })
    }

    /// The bytes of the device page of a band of `rows` rows.
    pub(crate) const fn band_len(&self, rows: u32) -> usize {
        self.device_row * rows as usize
    }

    /// The push constants of the raster of `band`.
    pub(crate) fn push(&self, band: Band) -> [u8; PUSH_BYTES] {
        let band_words = [band.y0, band.y0 + band.rows];
        let mut push = [0u8; PUSH_BYTES];
        for (dst, v) in push
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.push.iter().chain(&band_words))
        {
            dst.copy_from_slice(&v.to_ne_bytes());
        }
        push
    }

    /// The workgroups of the raster of `band`: every tile column of the
    /// tile rows the band spans.
    pub(crate) const fn groups(&self, band: Band) -> (u32, u32, u32) {
        (self.bins.tiles_x, band.rows.div_ceil(PAGE_TILE), 1)
    }

    /// Write the device page `pixels` of `band` into `out` at `stride`,
    /// once `status`, the status words of the band of a page with
    /// outlines, records no fault: page row `y` at
    /// `out[y × stride..][..width × 3]`, the samples between rows
    /// unchanged.  `out` is unchanged on an error.
    ///
    /// # Errors
    ///
    /// [`BackendError::KernelFault`] of [`Self::fault_kernel`] when
    /// `status` records a fault; an error when the page has outlines and
    /// `status` is `None`, `band` is not on the page, `pixels` is shorter
    /// than the band's device page, or `out` and `stride` are not those
    /// the job was prepared for.
    pub(crate) fn finish<S: PageSample>(
        &self,
        pixels: &[u8],
        status: Option<&[u32; STATUS_WORDS]>,
        out: &mut [S],
        stride: usize,
        band: Band,
    ) -> Result<()> {
        match status {
            Some(words) => kernel_status::check(self.fault_kernel, words)?,
            None if self.kernel_paths => {
                return Err(BackendError::msg(
                    "render_page: the status words of a page with outlines are missing",
                ));
            }
            None => {}
        }
        let on_page = band
            .y0
            .checked_add(band.rows)
            .is_some_and(|end| band.rows > 0 && end <= self.height);
        if !on_page {
            return Err(BackendError::msg(format!(
                "render_page: {band:?} is not on the page of {} rows",
                self.height
            )));
        }
        let pixels = pixels
            .get(..self.band_len(band.rows))
            .ok_or_else(|| BackendError::msg("render_page: the device page is short"))?;
        if stride != self.stride || out.len() < self.span {
            return Err(BackendError::msg(format!(
                "render_page: {} samples at stride {stride} are not the buffer the page was \
                 prepared for",
                out.len()
            )));
        }
        for (dst, src) in out[band.y0 as usize * stride..]
            .chunks_mut(stride)
            .zip(pixels.chunks_exact(self.device_row))
        {
            S::copy_from_row(&mut dst[..self.row], src);
        }
        Ok(())
    }
}

/// Reserve the buffers of a page raster in bands of at most `rows` rows,
/// by `reserve`, which allocates the buffers of a band of the rows it is
/// given, and return the rows reserved.  When memory runs out, `free_idle`
/// frees the idle buffers of other pages and the reservation is retried
/// once with as many rows; then the rows are halved, in whole tile rows,
/// down to one tile row.
///
/// # Errors
///
/// [`BackendError::OutOfMemory`] when a band of one tile row, or of `rows`
/// if fewer, does not fit; any other error of `reserve` at once.
pub(crate) fn reserve_bands(
    rows: u32,
    mut free_idle: impl FnMut() -> usize,
    mut reserve: impl FnMut(u32) -> Result<()>,
) -> Result<u32> {
    let mut rows = rows;
    let mut freed = false;
    loop {
        match reserve(rows) {
            Ok(()) => return Ok(rows),
            Err(BackendError::OutOfMemory { .. }) if !freed && free_idle() > 0 => {
                freed = true;
            }
            Err(BackendError::OutOfMemory { .. }) if rows > PAGE_TILE => {
                freed = true;
                rows = (rows / 2 / PAGE_TILE).max(1) * PAGE_TILE;
            }
            Err(e) => return Err(e),
        }
    }
}

/// The push constants of the raster of `page` binned as `bins`, its table
/// words laid out as `bases`, in the order of `Params` in
/// `kernels/page_raster.slang`, up to the band's rows.
fn push_constants(page: &PageCommands, bins: &TileBins, bases: TableBases) -> [u32; PAGE_WORDS] {
    let n_cmds = u32::try_from(page.len()).expect("the push limit bounds the commands");
    let [paper_rg, paper_b] = pack_rgb(page.paper());
    [
        n_cmds,
        page.width(),
        page.height(),
        bins.tiles_x,
        bins.tiles_y,
        bases.coverage,
        paper_rg,
        paper_b,
        u32::from(page.depth().bits()),
        bases.segs,
        bases.seg_lists,
        bases.backdrops,
        bases.images,
        bases.mods,
    ]
}

/// The time page rasters hold the device: an exponentially weighted mean
/// of the page rasters that succeeded, the first excluded.
#[derive(Default)]
pub(crate) struct PageClock {
    /// Set by the first page raster that succeeded, which is not counted.
    warm: AtomicBool,
    /// The mean in nanoseconds, at least 1; 0 while none is counted.
    mean_nanos: AtomicU64,
}

impl PageClock {
    /// The weight of the newest run is `1 / WEIGHT`.
    const WEIGHT: u64 = 8;

    /// Count a page raster that held the device for `held`.
    pub(crate) fn record(&self, held: Duration) {
        if !self.warm.swap(true, Ordering::Relaxed) {
            return;
        }
        let new = u64::try_from(held.as_nanos()).unwrap_or(u64::MAX).max(1);
        let _ = self
            .mean_nanos
            .update(Ordering::Relaxed, Ordering::Relaxed, |mean| {
                if mean == 0 {
                    return new;
                }
                let total = u128::from(mean) * u128::from(Self::WEIGHT - 1) + u128::from(new);
                u64::try_from(total / u128::from(Self::WEIGHT))
                    .unwrap_or(u64::MAX)
                    .max(1)
            });
    }

    /// The mean, once a run is counted.
    pub(crate) fn mean(&self) -> Option<Duration> {
        match self.mean_nanos.load(Ordering::Relaxed) {
            0 => None,
            nanos => Some(Duration::from_nanos(nanos)),
        }
    }
}

/// The host clock of a timed page: the time since the previous lap, or
/// nothing for an untimed page, which never reads the clock.
pub(crate) struct Laps(Option<Instant>);

impl Laps {
    pub(crate) fn new(timed: bool) -> Self {
        Self(timed.then(Instant::now))
    }

    /// The time since the previous lap; zero when untimed.
    pub(crate) fn lap(&mut self) -> Duration {
        self.0.as_mut().map_or(Duration::ZERO, |last| {
            let now = Instant::now();
            let lap = now - *last;
            *last = now;
            lap
        })
    }
}

/// The bytes of a device row and of the device page of a `width` × `height`
/// page of `S` samples: a row is its pixels' samples packed, rounded up to
/// whole 32-bit words; `None` when either overflows `usize`.
pub(crate) fn device_page_bytes<S: PageSample>(
    width: usize,
    height: usize,
) -> Option<(usize, usize)> {
    let row = width
        .checked_mul(3 * S::DEPTH.bytes() as usize)?
        .checked_next_multiple_of(4)?;
    Some((row, row.checked_mul(height)?))
}

#[cfg(test)]
mod tests {
    use color::SampleDepth;

    use super::{Band, BindingLimit, PageJob, reserve_bands, with_page_bands};
    use crate::backend::BackendError;
    use crate::page::PageCommands;

    /// The one band of a one-row page.
    const WHOLE: Band = Band { y0: 0, rows: 1 };

    /// A limit of `max` bytes.
    const fn limit(max: u64) -> BindingLimit {
        BindingLimit {
            limit: "test limit",
            max,
        }
    }

    /// A page of `width` x `height` pixels of 8-bit samples prepared for a
    /// tight buffer.
    fn prepared(page: &PageCommands) -> PageJob<'_> {
        let row = page.width() as usize * 3;
        let len = row * page.height() as usize;
        PageJob::prepare::<u8>(page, len, row, true, "page_raster_paths").expect("prepare")
    }

    #[test]
    fn a_set_status_word_fails_the_page_with_a_kernel_fault() {
        let a: i64 = -(1 << 40) + 7;
        let b: i64 = (1 << 31) + 5;
        let (a_bits, b_bits) = (a.cast_unsigned(), b.cast_unsigned());
        let words = [
            1,
            u32::try_from(a_bits & 0xFFFF_FFFF).unwrap(),
            u32::try_from(a_bits >> 32).unwrap(),
            u32::try_from(b_bits & 0xFFFF_FFFF).unwrap(),
            u32::try_from(b_bits >> 32).unwrap(),
        ];
        let page = PageCommands::new(2, 1, SampleDepth::Eight, [7; 3]);
        let job = PageJob::prepare::<u8>(&page, 6, 6, true, "page_raster_paths").expect("prepare");
        assert_eq!(job.fault_kernel, "page_raster_paths");
        let pixels = [0u8; 8];
        let mut out = [0u8; 6];
        let err = job
            .finish(&pixels, Some(&words), &mut out, 6, WHOLE)
            .expect_err("a set fault code");
        assert!(
            matches!(
                err,
                BackendError::KernelFault {
                    kernel: "page_raster_paths",
                    ..
                }
            ),
            "{err:?}"
        );
        let message = err.to_string();
        assert!(message.contains(&format!("a = {a}")), "{message}");
        assert!(message.contains(&format!("b = {b}")), "{message}");
        assert_eq!(out, [0; 6], "a faulting page wrote a sample");
        job.finish(&pixels, Some(&[0; 5]), &mut out, 6, WHOLE)
            .expect("no fault");
    }

    /// A page whose device page fits the limit is one band; past it, the
    /// bands are the most whole tile rows that fit, the last band holding
    /// the rows left; a tile row past the limit is a device limit.
    #[test]
    fn bands_are_the_most_whole_tile_rows_that_fit() {
        let page = PageCommands::new(10, 70, SampleDepth::Eight, [0; 3]);
        let job = prepared(&page);
        // 32 bytes a device row: 30 bytes of samples, rounded up to words.
        assert_eq!(job.band_rows(limit(32 * 70)).expect("fits"), 70);
        assert_eq!(job.band_rows(limit(32 * 69)).expect("in bands"), 64);
        assert_eq!(job.band_rows(limit(32 * 47)).expect("in bands"), 32);
        assert_eq!(job.band_rows(limit(32 * 16)).expect("in bands"), 16);
        let err = job.band_rows(limit(32 * 16 - 1)).expect_err("a tile row");
        assert!(
            matches!(
                err,
                BackendError::DeviceLimit {
                    what: "render_page pixels",
                    need: 512,
                    max: 511,
                    ..
                }
            ),
            "{err:?}"
        );
        let bands: Vec<Band> = job.bands(32).collect();
        assert_eq!(
            bands,
            [
                Band { y0: 0, rows: 32 },
                Band { y0: 32, rows: 32 },
                Band { y0: 64, rows: 6 },
            ]
        );
        assert_eq!(
            job.bands(70).collect::<Vec<_>>(),
            [Band { y0: 0, rows: 70 }]
        );
        assert_eq!(job.groups(bands[2]), (1, 1, 1));
        assert_eq!(job.groups(bands[0]), (1, 2, 1));
        assert_eq!(job.band_len(6), 192);
        // A page shorter than a tile row fits whole or not at all.
        let short = PageCommands::new(10, 5, SampleDepth::Eight, [0; 3]);
        let short = prepared(&short);
        assert_eq!(short.band_rows(limit(160)).expect("fits"), 5);
        let err = short.band_rows(limit(159)).expect_err("past the limit");
        assert!(
            matches!(err, BackendError::DeviceLimit { need: 160, .. }),
            "{err:?}"
        );
    }

    /// The thread's bound caps the band's rows in whole tile rows, never
    /// raises them past the limit, and counts the bands dispatched.
    #[test]
    fn the_thread_bound_caps_the_bands() {
        let page = PageCommands::new(10, 70, SampleDepth::Eight, [0; 3]);
        let job = prepared(&page);
        let (rows, bands) = with_page_bands(1, || {
            super::count_band();
            super::count_band();
            (
                job.band_rows(limit(u64::MAX)).expect("bounded"),
                job.band_rows(limit(32 * 16)).expect("bounded"),
            )
        });
        assert_eq!(rows, (16, 16));
        assert_eq!(bands, 2);
        let (rows, _) = with_page_bands(5, || job.band_rows(limit(32 * 47)).expect("bounded"));
        assert_eq!(rows, 32, "the limit is below the bound");
        let (rows, _) = with_page_bands(5, || job.band_rows(limit(u64::MAX)).expect("bounded"));
        assert_eq!(rows, 70, "the bound is past the page");
        assert_eq!(job.band_rows(limit(u64::MAX)).expect("unbounded"), 70);
    }

    /// Each band writes its own rows of the caller's buffer, at its stride.
    #[test]
    fn a_band_writes_its_rows() {
        let page = PageCommands::new(1, 20, SampleDepth::Eight, [0; 3]);
        let job =
            PageJob::prepare::<u8>(&page, 4 * 20, 4, true, "page_raster_paths").expect("prepare");
        let mut out = vec![0xEEu8; 4 * 20];
        let pixels: Vec<u8> = (0..4u8).flat_map(|k| [k, k + 1, k + 2, 0]).collect();
        job.finish(
            &pixels,
            Some(&[0; 5]),
            &mut out,
            4,
            Band { y0: 16, rows: 4 },
        )
        .expect("the last band");
        assert!(out[..64].iter().all(|&s| s == 0xEE), "rows before the band");
        assert_eq!(&out[64..68], &[0, 1, 2, 0xEE]);
        assert_eq!(&out[76..80], &[3, 4, 5, 0xEE]);
        let err = job
            .finish(
                &pixels,
                Some(&[0; 5]),
                &mut out,
                4,
                Band { y0: 16, rows: 5 },
            )
            .expect_err("past the page");
        assert!(err.to_string().contains("not on the page"), "{err}");
    }

    /// Out of memory frees the idle buffers once, then halves the rows in
    /// whole tile rows down to one tile row; other errors end at once.
    #[test]
    fn out_of_memory_halves_the_band() {
        let oom = || BackendError::OutOfMemory {
            what: "test",
            bytes: 1,
        };
        let mut tried = Vec::new();
        let rows = reserve_bands(
            200,
            || 1,
            |rows| {
                tried.push(rows);
                if rows > 40 { Err(oom()) } else { Ok(()) }
            },
        )
        .expect("a band fits");
        assert_eq!(rows, 16);
        assert_eq!(tried, [200, 200, 96, 48, 16]);
        let mut tried = Vec::new();
        let err = reserve_bands(
            40,
            || 0,
            |rows| {
                tried.push(rows);
                Err(oom())
            },
        )
        .expect_err("nothing fits");
        assert!(matches!(err, BackendError::OutOfMemory { .. }), "{err:?}");
        assert_eq!(tried, [40, 16]);
        let mut tried = Vec::new();
        let err = reserve_bands(
            40,
            || 1,
            |rows| {
                tried.push(rows);
                Err(BackendError::msg("driver"))
            },
        )
        .expect_err("another error");
        assert!(err.to_string().contains("driver"), "{err}");
        assert_eq!(tried, [40]);
        assert_eq!(
            reserve_bands(5, || 0, |_| Err(oom())).map_err(|e| e.to_string()),
            Err(oom().to_string()),
            "a page shorter than a tile row is not halved"
        );
    }

    /// The clock ignores the first page raster, takes the second as its
    /// mean, and weighs each later one by 1/8, so a slow run is forgotten.
    #[test]
    fn the_page_clock_skips_the_first_run_and_forgets_slow_ones() {
        use std::time::Duration;
        let clock = super::PageClock::default();
        clock.record(Duration::from_millis(80));
        assert_eq!(clock.mean(), None);
        clock.record(Duration::from_millis(16));
        assert_eq!(clock.mean(), Some(Duration::from_millis(16)));
        clock.record(Duration::from_millis(80));
        assert_eq!(clock.mean(), Some(Duration::from_millis(24)));
        for _ in 0..64 {
            clock.record(Duration::from_millis(2));
        }
        let mean = clock.mean().expect("a mean");
        assert!(mean < Duration::from_micros(2010), "{mean:?}");
        clock.record(Duration::ZERO);
        assert!(clock.mean().is_some_and(|m| m > Duration::ZERO));
    }
}
