//! The whole-page raster on CUDA ([`PageDevice`] for [`CudaBackend`]):
//! the page kernels of `kernels/page_raster.slang`, compiled through CUDA
//! C++ to PTX, run on the calling thread's stream with the stages of
//! [`crate::backend::page_job`] the Vulkan and Direct3D 12 page rasters
//! run.
//!
//! A kernel reads its parameters from the module constant
//! `SLANG_globalParams`: the device address of its push constants and,
//! for each buffer, its device address and element count, at the offsets
//! of `kernels/cuda_params.rs`.  One module constant serves every launch
//! of the module, so a band writes it, launches and waits under the
//! backend's page lock; the constant's write is queued on the stream
//! ahead of the launch.  Every other stage (staging, read-back) runs
//! outside the lock, with up to [`PAGE_SETS`] buffer sets in use at once.
//!
//! The pixels of a band are bounded by 32-bit element addressing (the
//! kernels index each buffer with 32-bit integers, and a band of
//! `u32::MAX` bytes or fewer keeps every byte index within them) and by
//! the device memory `cuMemGetInfo` reports free beside the inputs.

use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use cudarc::driver::sys::{CUdeviceptr, CUevent_flags};
use cudarc::driver::{CudaEvent, CudaFunction, CudaSlice, DevicePtr, DevicePtrMut};

use super::{CudaBackend, be};
use crate::backend::kernel_status::{STATUS_BYTES, status_words};
use crate::backend::page_device::{PageDevice, PageTimes};
use crate::backend::page_job::{
    BindingLimit, InputParts, Laps, PUSH_BYTES, PageClock, PageJob, count_band, reserve_bands,
};
use crate::backend::select::DeviceSelector;
use crate::backend::staged::{
    Direction, Staged, ensure, host_view, record_download, record_upload, stage_parts,
};
use crate::backend::{BackendError, GpuBackend, Result, ScratchPool, SelectionFailure};
use crate::page::{PageCommands, PageSample};

include!("../../../kernels/cuda_params.rs");

/// The buffer sets of the page raster a backend keeps: one per page
/// between binning and the end of its read-back.
pub(super) const PAGE_SETS: usize = 3;

/// The bytes staged for an empty input: the kernel reads no element of
/// an empty array, and a buffer has at least one byte.
const EMPTY_INPUT: [u8; 4] = [0; 4];

/// The bytes of one `Cmd` of `kernels/page_raster.slang`.
const CMD_BYTES: usize = 60;

/// The most bytes of one buffer a kernel addresses: its byte indices fit
/// 32 bits.
const ADDRESSABLE_BYTES: u64 = u32::MAX as u64;

/// The name of the module constant holding a kernel's parameters.
const PARAMS_SYMBOL: &str = "SLANG_globalParams";

/// The most thread blocks of a launch along x, y and z (`maxGridDim`),
/// the same on every device of compute capability 3.0 or later.
const MAX_GRID: [u32; 3] = [i32::MAX as u32, 65_535, 65_535];

/// The page kernels' PTX, by kernel.
#[cfg(not(ptx_placeholder))]
const fn ptx(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::PageRaster => {
            include_str!(concat!(env!("OUT_DIR"), "/page_raster.cuda.ptx"))
        }
        Kernel::PageRasterPaths => {
            include_str!(concat!(env!("OUT_DIR"), "/page_raster_paths.cuda.ptx"))
        }
        #[cfg(test)]
        Kernel::PageRasterPathsPoisoned => include_str!(concat!(
            env!("OUT_DIR"),
            "/page_raster_paths_poisoned.cuda.ptx"
        )),
        #[cfg(test)]
        Kernel::FloorDivProbe => {
            include_str!(concat!(env!("OUT_DIR"), "/floor_div_probe.cuda.ptx"))
        }
        #[cfg(test)]
        Kernel::FloorDivProbePoisoned => include_str!(concat!(
            env!("OUT_DIR"),
            "/floor_div_probe_poisoned.cuda.ptx"
        )),
    }
}

/// A page kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// The raster of pages without outlines.
    PageRaster,
    /// The raster of pages with outlines.
    PageRasterPaths,
    /// [`Self::PageRasterPaths`] with its floor divisions poisoned.
    #[cfg(test)]
    PageRasterPathsPoisoned,
    /// The floor division over operand pairs.
    #[cfg(test)]
    FloorDivProbe,
    /// [`Self::FloorDivProbe`] with its floor divisions poisoned.
    #[cfg(test)]
    FloorDivProbePoisoned,
}

impl Kernel {
    /// Every kernel, in the order of [`PageKernels::loaded`].
    const ALL: &'static [Self] = &[
        Self::PageRaster,
        Self::PageRasterPaths,
        #[cfg(test)]
        Self::PageRasterPathsPoisoned,
        #[cfg(test)]
        Self::FloorDivProbe,
        #[cfg(test)]
        Self::FloorDivProbePoisoned,
    ];

    /// The kernel's name: its artifact's in `OUT_DIR`, and the one its
    /// faults are reported for.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::PageRaster => "page_raster",
            Self::PageRasterPaths => "page_raster_paths",
            #[cfg(test)]
            Self::PageRasterPathsPoisoned => "page_raster_paths_poisoned",
            #[cfg(test)]
            Self::FloorDivProbe => "floor_div_probe",
            #[cfg(test)]
            Self::FloorDivProbePoisoned => "floor_div_probe_poisoned",
        }
    }

    /// The entry point the kernel's module exports.
    const fn entry(self) -> &'static str {
        match self {
            #[cfg(test)]
            Self::FloorDivProbe | Self::FloorDivProbePoisoned => "floor_div_probe",
            _ => "page_raster",
        }
    }

    /// The kernel's parameters ([`CUDA_PARAMS`]).
    fn params(self) -> &'static [(&'static str, usize)] {
        CUDA_PARAMS
            .iter()
            .find(|(name, _)| *name == self.label())
            .map(|&(_, params)| params)
            .expect("every kernel has an entry in CUDA_PARAMS")
    }
}

/// A loaded page kernel.
struct Loaded {
    /// The kernel, which holds its module and with it the parameter
    /// constant.
    function: CudaFunction,
    /// The device address of the module's parameter constant.
    params: CUdeviceptr,
}

/// The loaded page kernels, in the order of [`Kernel::ALL`].
struct PageKernels {
    loaded: Vec<Loaded>,
}

/// The page raster's state of a [`CudaBackend`]: its kernels, loaded on
/// first use, its buffer sets, the lock of its launches and its clock.
pub(super) struct CudaPages {
    kernels: OnceLock<std::result::Result<PageKernels, String>>,
    scratch: ScratchPool<PageScratch>,
    lock: Mutex<()>,
    clock: PageClock,
}

impl Default for CudaPages {
    fn default() -> Self {
        Self {
            kernels: OnceLock::new(),
            scratch: ScratchPool::bounded(PAGE_SETS),
            lock: Mutex::new(()),
            clock: PageClock::default(),
        }
    }
}

/// The buffers of the page raster, kept between pages.
#[derive(Default)]
struct PageScratch {
    /// Commands, coverage table words, row offsets, tile offsets, tile
    /// commands.
    inputs: [Option<Staged<CudaBackend>>; 5],
    /// The push constants of a band.
    push: Option<Staged<CudaBackend>>,
    /// The band's pixels.
    target: Option<Staged<CudaBackend>>,
    /// The status words of a page with outlines.
    status: Option<Staged<CudaBackend>>,
}

/// A buffer parameter of a launch.
enum Arg<'a> {
    /// A buffer the kernel reads, of elements of `.1` bytes.
    Read(&'a CudaSlice<u8>, usize),
    /// A buffer the kernel writes, of elements of `.1` bytes.
    Write(&'a mut CudaSlice<u8>, usize),
}

/// `len` bytes as a `u64`.
fn bytes_u64(len: usize) -> u64 {
    u64::try_from(len).expect("usize fits u64 on supported targets")
}

impl CudaBackend {
    /// The page kernels, loaded into the backend's context on the first
    /// call.
    fn page_kernels(&self) -> Result<&PageKernels> {
        self.pages
            .kernels
            .get_or_init(|| self.load_page_kernels())
            .as_ref()
            .map_err(|e| BackendError::msg(e.clone()))
    }

    /// Load every page kernel and find its parameter constant, of the
    /// bytes its parameters take.
    fn load_page_kernels(&self) -> std::result::Result<PageKernels, String> {
        #[cfg(ptx_placeholder)]
        return Err(
            "the CUDA page kernels are placeholders: the `gpu` crate was built without \
                    nvcc; rebuild with the CUDA toolkit"
                .to_owned(),
        );
        #[cfg(not(ptx_placeholder))]
        {
            let stream = self.ctx.stream();
            let mut loaded = Vec::with_capacity(Kernel::ALL.len());
            for &kernel in Kernel::ALL {
                let what = |e: &dyn std::fmt::Display| format!("{}: {e}", kernel.label());
                let module = self
                    .ctx
                    .cuda
                    .load_module(cudarc::nvrtc::Ptx::from_src(ptx(kernel)))
                    .map_err(|e| what(&e))?;
                let function = module.load_function(kernel.entry()).map_err(|e| what(&e))?;
                let (params, bytes) = {
                    let global = module
                        .get_global(PARAMS_SYMBOL, &stream)
                        .map_err(|e| what(&e))?;
                    let (ptr, _sync) = global.device_ptr(&stream);
                    (ptr, global.len())
                };
                let want = cuda_params_bytes(kernel.params());
                if bytes != want {
                    return Err(what(&format!(
                        "{PARAMS_SYMBOL} holds {bytes} bytes, not the {want} of \
                         kernels/cuda_params.rs"
                    )));
                }
                loaded.push(Loaded { function, params });
            }
            Ok(PageKernels { loaded })
        }
    }

    /// Queue `kernel` on the calling thread's stream over `groups` thread
    /// blocks of its tile (16 × 16, or 64 for the probe), its push
    /// constants at the device buffer `push` and its buffers `args`, by
    /// name, after writing its parameter constant from `constant`, which
    /// outlives the page.  The caller holds the page lock.
    fn launch_page_kernel(
        &self,
        kernel: Kernel,
        push: &CudaSlice<u8>,
        args: &mut [(&'static str, Arg<'_>)],
        groups: (u32, u32, u32),
        constant: &mut Vec<u8>,
    ) -> Result<()> {
        self.recorder.check_recording(kernel.label())?;
        let kernels = self.page_kernels()?;
        let index = Kernel::ALL
            .iter()
            .position(|&k| k == kernel)
            .expect("every kernel is loaded");
        let loaded = &kernels.loaded[index];
        let params = kernel.params();
        let stream = self.ctx.stream();
        constant.clear();
        constant.resize(cuda_params_bytes(params), 0);
        let offset = |name: &str| {
            params
                .iter()
                .find(|(n, _)| *n == name)
                .map(|&(_, at)| at)
                .ok_or_else(|| {
                    BackendError::msg(format!("{}: no parameter {name}", kernel.label()))
                })
        };
        if params.len() != args.len() + 1 {
            return Err(BackendError::msg(format!(
                "{}: {} buffers given, {} expected",
                kernel.label(),
                args.len(),
                params.len() - 1
            )));
        }
        let mut syncs = Vec::with_capacity(args.len() + 1);
        let (push_ptr, sync) = push.device_ptr(&stream);
        syncs.push(sync);
        let at = offset(CUDA_PUSH_NAME)?;
        constant[at..at + 8].copy_from_slice(&push_ptr.to_ne_bytes());
        for (name, arg) in args.iter_mut() {
            let (ptr, len, elem, sync) = match arg {
                Arg::Read(buf, elem) => {
                    let len = buf.len();
                    let (ptr, sync) = buf.device_ptr(&stream);
                    (ptr, len, *elem, sync)
                }
                Arg::Write(buf, elem) => {
                    let len = buf.len();
                    let (ptr, sync) = buf.device_ptr_mut(&stream);
                    (ptr, len, *elem, sync)
                }
            };
            syncs.push(sync);
            let at = offset(name)?;
            constant[at..at + 8].copy_from_slice(&ptr.to_ne_bytes());
            constant[at + 8..at + 16].copy_from_slice(&bytes_u64(len / elem).to_ne_bytes());
        }
        let block = match kernel {
            #[cfg(test)]
            Kernel::FloorDivProbe | Kernel::FloorDivProbePoisoned => (64, 1, 1),
            _ => (16, 16, 1),
        };
        // SAFETY: `loaded.params` addresses the module's parameter
        // constant of `constant.len()` bytes (checked at load), and
        // `constant` outlives the page, which is waited on before the
        // caller's borrow of it ends; the copy is queued ahead of the
        // launch on the same stream.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(loaded.params, constant, stream.cu_stream())
        }
        .map_err(be)?;
        // SAFETY: the kernel takes no arguments; every buffer its
        // parameters name is alive and ordered on `stream` by `syncs`,
        // dropped after the launch is queued.
        unsafe {
            cudarc::driver::result::launch_kernel(
                loaded.function.cu_function(),
                groups,
                block,
                0,
                stream.cu_stream(),
                &mut [],
            )
        }
        .map_err(be)?;
        drop(syncs);
        Ok(())
    }

    /// [`PageDevice::render_page`], timed into `times` when given, a page
    /// with outlines rasterised by `paths`.
    #[expect(
        clippy::too_many_lines,
        reason = "one page's stages in order: checks, staging, launches, read-back"
    )]
    pub(super) fn render_page_with<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
        times: Option<&mut PageTimes>,
        paths: Kernel,
    ) -> Result<()> {
        let mut laps = Laps::new(times.is_some());
        let job = PageJob::prepare::<S>(page, out.len(), stride, true, paths.label())?;
        let with_status = job.kernel_paths;
        let kernel = if with_status {
            paths
        } else {
            Kernel::PageRaster
        };
        self.page_kernels().map(drop)?;
        let inputs = job.inputs();
        let mut input_bytes = 0u64;
        for input in &inputs {
            let need = bytes_u64(input.len());
            if need > ADDRESSABLE_BYTES {
                return Err(BackendError::DeviceLimit {
                    what: input.what,
                    need,
                    limit: "32-bit element addressing",
                    max: ADDRESSABLE_BYTES,
                    unit: "bytes",
                });
            }
            input_bytes += need;
        }
        let (free, _) = self.ctx.cuda.mem_get_info().map_err(be)?;
        let free = bytes_u64(free).saturating_sub(input_bytes);
        let limit = if free < ADDRESSABLE_BYTES {
            BindingLimit {
                limit: "free device memory",
                max: free,
            }
        } else {
            BindingLimit {
                limit: "32-bit element addressing",
                max: ADDRESSABLE_BYTES,
            }
        };
        let rows = job.band_rows(limit)?;
        crate::backend::check_dispatch_groups(
            paths.label(),
            job.groups(crate::backend::page_job::Band { y0: 0, rows }),
            MAX_GRID,
            "maxGridDim",
        )?;

        self.refuse_lost()?;
        let mut scratch = self.pages.scratch.lend();
        let PageScratch {
            inputs: slots,
            push,
            target,
            status,
        } = &mut *scratch;
        let prepare = laps.lap();
        let staged_len = |input: &InputParts<'_>| input.len().max(EMPTY_INPUT.len());
        let rows = reserve_bands(
            rows,
            || self.pages.scratch.free_idle(),
            |rows| {
                for (slot, input) in slots.iter_mut().zip(&inputs) {
                    ensure(self, slot, staged_len(input), Direction::ToDevice).map(drop)?;
                }
                ensure(self, push, PUSH_BYTES, Direction::ToDevice).map(drop)?;
                ensure(self, target, job.band_len(rows), Direction::ToHost).map(drop)?;
                if with_status {
                    ensure(self, status, STATUS_BYTES, Direction::ToHost).map(drop)?;
                }
                Ok(())
            },
        )?;
        let mut staged = Vec::with_capacity(slots.len());
        for (slot, input) in slots.iter_mut().zip(&inputs) {
            let len = input.len();
            let parts = if len == 0 {
                &[&EMPTY_INPUT[..]]
            } else {
                input.parts()
            };
            staged.push((stage_parts(self, slot, parts)?, len));
        }
        let target = ensure(self, target, job.band_len(rows), Direction::ToHost)?;
        let mut status = if with_status {
            Some(ensure(self, status, STATUS_BYTES, Direction::ToHost)?)
        } else {
            None
        };
        let write = laps.lap();

        let mut times_sum = PageTimes {
            prepare,
            write,
            ..PageTimes::default()
        };
        let stamped = times.is_some();
        let mut held_sum = Duration::ZERO;
        let mut constant = Vec::new();
        for (k, band) in job.bands(rows).enumerate() {
            let band_len = job.band_len(band.rows);
            let push = stage_parts(self, push, &[&job.push(band)])?;
            let mut record = Duration::ZERO;
            let mut stamps: Vec<CudaEvent> = Vec::with_capacity(4);
            // SAFETY (the recorded copies and the reads below): the scratch
            // is lent to this call alone for its whole duration, and
            // `run_page_held` returns only once its page has completed or,
            // on failure, been waited on; nothing touches the buffers in
            // between.
            let (run, held) = crate::backend::run_page_held(self, &self.pages.lock, |backend| {
                let mut stamp = || -> Result<()> {
                    if stamped {
                        let event = backend
                            .ctx
                            .cuda
                            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                            .map_err(be)?;
                        event.record(&backend.ctx.stream()).map_err(be)?;
                        stamps.push(event);
                    }
                    Ok(())
                };
                stamp()?;
                for (input, len) in &mut staged {
                    if k == 0 {
                        // SAFETY: see the comment on `run_page_held` above.
                        unsafe { record_upload(backend, input, *len) }?;
                    }
                }
                // SAFETY: as above.
                unsafe { record_upload(backend, push, PUSH_BYTES) }?;
                if let Some(status) = status.as_deref_mut() {
                    backend.record_zero_buffer(&mut status.device, STATUS_BYTES)?;
                }
                stamp()?;
                let [cmds, table, row_starts, tile_offsets, tile_items] = &staged[..] else {
                    unreachable!("five inputs");
                };
                let mut args = vec![
                    ("cmds", Arg::Read(&cmds.0.device, CMD_BYTES)),
                    ("table", Arg::Read(&table.0.device, 4)),
                    ("row_starts", Arg::Read(&row_starts.0.device, 4)),
                    ("tile_offsets", Arg::Read(&tile_offsets.0.device, 4)),
                    ("tile_items", Arg::Read(&tile_items.0.device, 4)),
                    ("page", Arg::Write(&mut target.device, 4)),
                ];
                if let Some(status) = status.as_deref_mut() {
                    args.push(("status", Arg::Write(&mut status.device, 4)));
                }
                backend.launch_page_kernel(
                    kernel,
                    &push.device,
                    &mut args,
                    job.groups(band),
                    &mut constant,
                )?;
                drop(args);
                stamp()?;
                // SAFETY: as above.
                unsafe { record_download(backend, target, band_len) }?;
                if let Some(status) = status.as_deref_mut() {
                    // SAFETY: as above.
                    unsafe { record_download(backend, status, STATUS_BYTES) }?;
                }
                stamp()?;
                record = laps.lap();
                Ok(())
            });
            run?;
            count_band();
            times_sum.record += record;
            times_sum.submit_wait += laps.lap();

            // A fault means some pixel of the band is wrong: none of its
            // pixels reaches `out`.
            let words = match status.as_deref() {
                Some(status) => Some(status_words(
                    // SAFETY: `run_page_held` returned, so the page that
                    // wrote `status` has completed or been waited on.
                    unsafe { host_view(self, status) }?
                        .first_chunk::<STATUS_BYTES>()
                        .ok_or_else(|| {
                            BackendError::msg("render_page: the status buffer is short")
                        })?,
                )),
                None => None,
            };
            // SAFETY: as for `status` above.
            let pixels = unsafe { host_view(self, target) }?;
            job.finish(pixels, words.as_ref(), out, stride, band)?;
            held_sum += held;
            times_sum.read += laps.lap();
            if let [s0, s1, s2, s3] = &stamps[..] {
                let interval = |a: &CudaEvent, b: &CudaEvent| -> Result<Duration> {
                    let ms = a.elapsed_ms(b).map_err(be)?;
                    Ok(Duration::from_secs_f64(f64::from(ms.max(0.0)) / 1000.0))
                };
                times_sum.device_upload += interval(s0, s1)?;
                times_sum.device_raster += interval(s1, s2)?;
                times_sum.device_download += interval(s2, s3)?;
            }
        }
        self.pages.clock.record(held_sum);
        if let Some(times) = times {
            *times = times_sum;
        }
        drop(scratch);
        Ok(())
    }

    /// `e`, a page's error, with [`crate::backend::DEVICE_LOST_CAUSE`] when the context
    /// is lost: the context is synchronised to find whether it is, unless
    /// `e` concerns the page alone (a limit, the memory left, a kernel
    /// fault reported through the status words).
    fn lost_cause(&self, e: BackendError) -> BackendError {
        if matches!(
            e,
            BackendError::DeviceLimit { .. }
                | BackendError::OutOfMemory { .. }
                | BackendError::KernelFault { .. }
        ) {
            return e;
        }
        self.ctx.lost.probe(&self.ctx.cuda);
        match self.ctx.lost.error() {
            Some(code) => super::context_lost_error(&format!("{e}: {code}")),
            None => e,
        }
    }

    /// The name the driver gives the device.
    fn cuda_device_name(&self) -> String {
        let ordinal = self.ctx.ordinal();
        i32::try_from(ordinal)
            .ok()
            .and_then(|o| cudarc::driver::result::device::get(o).ok())
            .and_then(|d| cudarc::driver::result::device::get_name(d).ok())
            .unwrap_or_else(|| format!("CUDA device {ordinal}"))
    }

    /// Whether at most [`PAGE_SETS`] buffer sets are idle.
    #[cfg(test)]
    pub(crate) fn page_sets_within_bound(&self) -> bool {
        self.pages.scratch.idle_len() <= PAGE_SETS
    }
}

impl PageDevice for CudaBackend {
    /// The CUDA device of the ordinal `selector` names, device 0 without
    /// one, with its kernels and the page kernels loaded.
    fn open(selector: Option<&DeviceSelector>) -> Result<Self> {
        let ordinal = selector
            .map(super::resolve_cuda_device)
            .transpose()?
            .unwrap_or(0);
        let backend = Self::on_device(ordinal)?;
        backend.page_kernels().map(drop)?;
        Ok(backend)
    }

    /// The devices are enumerated; no context is created.
    fn check_selector(selector: &DeviceSelector) -> Result<()> {
        super::resolve_cuda_device(selector).map(drop)
    }

    fn resolve_devices(selectors: &[DeviceSelector]) -> Result<Vec<usize>> {
        super::resolve_cuda_devices(selectors)
    }

    /// Every CUDA device: the driver lists GPUs only.
    fn usable_gpus() -> Result<Vec<usize>> {
        let n = super::cuda_device_names()?.len();
        if n == 0 {
            return Err(BackendError::DeviceSelection {
                failure: SelectionFailure::NoneUsable,
                message: "no CUDA device is present".to_owned(),
            });
        }
        Ok((0..n).collect())
    }

    /// The CUDA device ordinal.
    fn device_index(&self) -> usize {
        self.ctx.ordinal()
    }

    /// The driver's device name (`cuDeviceGetName`).
    fn device_name(&self) -> String {
        self.cuda_device_name()
    }

    /// The backend's first page raster includes the driver's first launch
    /// of the kernel.
    fn page_mean(&self) -> Option<Duration> {
        self.pages.clock.mean()
    }

    /// Every CUDA device has 64-bit integers.
    fn page_paths(&self) -> bool {
        true
    }

    /// Up to three calls stage their inputs and read their pixels at once,
    /// each with a buffer set of its own; their launches run one at a
    /// time.  An input past 32-bit element addressing is a
    /// [`BackendError::DeviceLimit`]; a page whose pixels exceed it, or the
    /// device memory free beside the inputs, renders in bands of the most
    /// whole tile rows within both.  When the buffers do not fit, the idle
    /// buffer sets are freed and the allocation is retried once, then
    /// retried with the band's rows halved down to one tile row before
    /// [`BackendError::OutOfMemory`].
    fn render_page<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
    ) -> Result<()> {
        self.render_page_with(page, out, stride, None, Kernel::PageRasterPaths)
            .map_err(|e| self.lost_cause(e))
    }

    /// Every CUDA stream records events.
    fn page_times(&self) -> bool {
        true
    }

    /// The device stages are timed by CUDA events recorded on the stream
    /// between them.
    fn render_page_timed<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
    ) -> Result<PageTimes> {
        let mut times = PageTimes::default();
        self.render_page_with(page, out, stride, Some(&mut times), Kernel::PageRasterPaths)
            .map_err(|e| self.lost_cause(e))?;
        Ok(times)
    }
}

/// Whether `PDF_RASTER_REQUIRE_CUDA` is `1`: a test that would skip for
/// want of a CUDA device panics instead.
#[cfg(test)]
fn cuda_required() -> bool {
    std::env::var("PDF_RASTER_REQUIRE_CUDA").is_ok_and(|v| v == "1")
}

/// The page device of the CUDA device `PDF_RASTER_CUDA_DEVICE` names, or
/// of device 0 when it is unset or empty; `None` (the calling test is
/// skipped) when none opens.
#[cfg(test)]
pub(crate) fn test_backend() -> Option<CudaBackend> {
    let selector = std::env::var("PDF_RASTER_CUDA_DEVICE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.parse::<DeviceSelector>().expect("a device selector"));
    match CudaBackend::open(selector.as_ref()) {
        Ok(backend) => Some(backend),
        Err(e) => {
            assert!(
                !cuda_required(),
                "PDF_RASTER_REQUIRE_CUDA=1, but no CUDA page device opens: {e}"
            );
            eprintln!("skipping: no CUDA page device ({e})");
            None
        }
    }
}

#[cfg(test)]
mod tests;
