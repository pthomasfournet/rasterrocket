//! CUDA backend implementing `GpuBackend`.
//!
//! Wraps the existing `GpuCtx` and per-kernel `lib_kernels::*` functions.
//! Per-page batching is recorded into a `PageRecorder`; see `page_recorder.rs`.
//! With the `cuda` feature the backend is also a page device (`page.rs`).

#[cfg(feature = "cuda")]
mod page;
mod page_recorder;
mod select;
mod transfer;

#[cfg(all(test, feature = "cuda"))]
pub(crate) use page::test_backend;
#[cfg(feature = "cuda")]
pub use select::resolve_cuda_devices;
pub use select::{cuda_device_names, resolve_cuda_device};

use std::sync::Arc;

use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaContext, CudaSlice, DriverError, PinnedHostSlice};

use crate::GpuCtx;
use crate::backend::{BackendError, GpuBackend, Result, VramBudget, params, reject_zero_size};

/// Convert any `Display` error to a `BackendError`.
///
/// `GpuCtx::init` returns `Box<dyn Error>` (not `Send + Sync`), so we
/// stringify and route through [`BackendError::msg`].  The source chain
/// is lost but the message survives — sufficient for the init paths
/// this is used on (driver missing, device missing, kernel-load failure).
pub(super) fn be(e: impl std::fmt::Display) -> BackendError {
    BackendError::msg(e.to_string())
}

/// The error of a failed allocation of `size` bytes for `what`:
/// [`BackendError::OutOfMemory`] when the driver had no memory left for
/// it, the context staying usable.
fn alloc_error(e: DriverError, what: &'static str, size: usize) -> BackendError {
    if e.0 == CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        BackendError::OutOfMemory {
            what,
            bytes: u64::try_from(size).unwrap_or(u64::MAX),
        }
    } else {
        be(e)
    }
}

/// The error of a page whose context is lost, `detail` naming the failed
/// call and the driver's code, with [`DEVICE_LOST_CAUSE`].
///
/// [`DEVICE_LOST_CAUSE`]: crate::backend::DEVICE_LOST_CAUSE
#[cfg(feature = "cuda")]
#[doc(hidden)]
#[must_use]
pub fn context_lost_error(detail: &str) -> BackendError {
    BackendError::msg(format!("{detail} ({})", crate::backend::DEVICE_LOST_CAUSE))
}

/// `size > 0` bytes of zeroed device memory.  The memset is queued on the
/// calling thread's stream, ahead of that thread's later kernels and copies.
fn alloc_zeroed(ctx: &GpuCtx, size: usize, what: &'static str) -> Result<CudaSlice<u8>> {
    reject_zero_size(size, what)?;
    ctx.stream()
        .alloc_zeros::<u8>(size)
        .map_err(|e| alloc_error(e, what, size))
}

/// `size > 0` bytes of zeroed, page-locked host memory in `ctx`, allocated
/// without `CU_MEMHOSTALLOC_WRITECOMBINED`, so host reads are cached.
fn alloc_pinned(
    ctx: &Arc<CudaContext>,
    size: usize,
    what: &'static str,
) -> Result<PinnedHostSlice<u8>> {
    reject_zero_size(size, what)?;
    if isize::try_from(size).is_err() {
        return Err(BackendError::msg(format!(
            "{what}: {size} bytes exceeds the largest host allocation"
        )));
    }
    // SAFETY: the bytes are zeroed below, before any view of them exists.
    let mut buf = unsafe { ctx.alloc_pinned_with_flags::<u8>(size, 0) }
        .map_err(|e| alloc_error(e, what, size))?;
    let ptr = buf.as_mut_ptr().map_err(be)?;
    // SAFETY: `ptr` addresses the `size` bytes just allocated, which no copy
    // references yet.
    unsafe { ptr.write_bytes(0, size) };
    Ok(buf)
}

/// A CUDA backend that wraps `GpuCtx`.
pub struct CudaBackend {
    ctx: Arc<GpuCtx>,
    recorder: page_recorder::PageRecorder,
    /// The page raster's kernels, buffer sets, launch lock and clock.
    #[cfg(feature = "cuda")]
    pages: page::CudaPages,
}

impl CudaBackend {
    /// Initialise CUDA device 0 and compile the embedded kernels.
    ///
    /// # Errors
    /// Returns `BackendError` if no CUDA device is present or kernel load fails.
    pub fn new() -> Result<Self> {
        Self::on_device(0)
    }

    /// Initialise the CUDA device of ordinal `ordinal` ([`GpuCtx::init_on`])
    /// and compile the embedded kernels.
    ///
    /// # Errors
    /// Returns `BackendError` if the device is absent or kernel load fails.
    pub fn on_device(ordinal: usize) -> Result<Self> {
        Ok(Self::from_ctx(Arc::new(
            GpuCtx::init_on(ordinal).map_err(be)?,
        )))
    }

    /// A backend over an initialised context, sharing its kernels and its
    /// per-thread streams.
    #[must_use]
    pub fn from_ctx(ctx: Arc<GpuCtx>) -> Self {
        Self {
            recorder: page_recorder::PageRecorder::new(Arc::clone(&ctx)),
            #[cfg(feature = "cuda")]
            pages: page::CudaPages::default(),
            ctx,
        }
    }
}

impl crate::backend::sealed::Sealed for CudaBackend {}

impl CudaBackend {
    /// `op` under the context's lost-context check
    /// ([`crate::lost::LostLatch::watch`]): refused once the context is
    /// lost, and a failure synchronises the context to find whether it is.
    fn watch<T>(&self, op: impl FnOnce() -> Result<T>) -> Result<T> {
        self.ctx.lost.watch(&self.ctx.cuda, be, op)
    }
}

impl GpuBackend for CudaBackend {
    const NAME: &'static str = "cuda";
    type DeviceBuffer = CudaSlice<u8>;
    type HostBuffer = PinnedHostSlice<u8>;
    type PageFence = page_recorder::PageFence;

    /// Zeroed, as [`Self::alloc_device_zeroed`].
    fn alloc_device(&self, size: usize) -> Result<Self::DeviceBuffer> {
        alloc_zeroed(&self.ctx, size, "alloc_device")
    }

    fn alloc_device_zeroed(&self, size: usize) -> Result<Self::DeviceBuffer> {
        alloc_zeroed(&self.ctx, size, "alloc_device_zeroed")
    }

    /// The same memory as [`Self::alloc_device`]: CUDA device memory is not
    /// host-mapped, the host reads it only through copies.
    fn alloc_device_readback(&self, size: usize) -> Result<Self::DeviceBuffer> {
        alloc_zeroed(&self.ctx, size, "alloc_device_readback")
    }

    fn device_buffer_len(&self, buf: &Self::DeviceBuffer) -> usize {
        buf.len()
    }

    fn free_device(&self, _buf: Self::DeviceBuffer) {
        // cudarc's `CudaSlice::Drop` calls `cuMemFreeAsync` on the
        // owning stream when the buffer was allocated via a stream
        // (`stream.alloc_zeros` etc.), gating the free on prior stream
        // work.  Nothing to do here — Drop runs as the value moves out
        // of scope.
    }

    /// Host-cached for either direction (`alloc_pinned`).
    fn alloc_host_pinned(&self, size: usize) -> Result<Self::HostBuffer> {
        alloc_pinned(&self.ctx.cuda, size, "alloc_host_pinned")
    }

    /// The same memory as [`Self::alloc_host_pinned`].
    fn alloc_host_readback(&self, size: usize) -> Result<Self::HostBuffer> {
        alloc_pinned(&self.ctx.cuda, size, "alloc_host_readback")
    }

    fn free_host_pinned(&self, _buf: Self::HostBuffer) {
        // `PinnedHostSlice::drop` waits for the last copy recorded against
        // the buffer, then frees it.
    }

    fn begin_page(&self) -> Result<()> {
        self.watch(|| self.recorder.begin_page())
    }

    /// Fails once the context is lost ([`GpuCtx::is_lost`]).
    fn refuse_lost(&self) -> Result<()> {
        self.ctx.lost.refuse().map_err(be)
    }

    fn record_blit_image(&self, params: params::BlitParams<'_, Self>) -> Result<()> {
        self.recorder.check_recording("record_blit_image")?;
        params.validate(self)?;
        self.recorder.record_blit_image(params)
    }

    fn record_icc_clut(&self, params: params::IccClutParams<'_, Self>) -> Result<()> {
        self.recorder.check_recording("record_icc_clut")?;
        let n_nodes = params.validate(self)?;
        self.recorder.record_icc_clut(params, n_nodes)
    }

    fn record_zero_buffer(&self, buf: &mut Self::DeviceBuffer, len: usize) -> Result<()> {
        self.recorder.check_recording("record_zero_buffer")?;
        self.recorder.record_zero_buffer(buf, len)
    }

    /// Host access to `src` and its drop wait for the copy through the
    /// buffer's event, recorded behind the copy on the calling thread's
    /// stream.
    unsafe fn record_copy_to_device(
        &self,
        src: &Self::HostBuffer,
        dst: &mut Self::DeviceBuffer,
        len: usize,
    ) -> Result<()> {
        self.recorder.check_recording("record_copy_to_device")?;
        transfer::queue_htod(&self.ctx, src, len, dst)
    }

    /// As [`Self::record_copy_to_device`], for `dst`.
    unsafe fn record_copy_to_host(
        &self,
        src: &Self::DeviceBuffer,
        dst: &mut Self::HostBuffer,
        len: usize,
    ) -> Result<()> {
        self.recorder.check_recording("record_copy_to_host")?;
        transfer::queue_dtoh(&self.ctx, src, dst, len)
    }

    fn device_memory_is_host_mapped(&self) -> bool {
        false
    }

    unsafe fn device_bytes<'a>(&self, _buf: &'a Self::DeviceBuffer) -> Option<&'a [u8]> {
        None
    }

    unsafe fn device_bytes_mut<'a>(
        &self,
        _buf: &'a mut Self::DeviceBuffer,
    ) -> Option<&'a mut [u8]> {
        None
    }

    fn host_buffer_len(&self, buf: &Self::HostBuffer) -> usize {
        buf.len()
    }

    /// Waits for the last copy recorded against `buf`.
    fn host_bytes<'a>(&self, buf: &'a Self::HostBuffer) -> Result<&'a [u8]> {
        self.watch(|| buf.as_slice().map_err(be))
    }

    /// Waits for the last copy recorded against `buf`.
    fn host_bytes_mut<'a>(&self, buf: &'a mut Self::HostBuffer) -> Result<&'a mut [u8]> {
        self.watch(|| buf.as_mut_slice().map_err(be))
    }

    /// Synchronises the calling thread's stream: copies and kernels a page
    /// queued run until the stream has passed them, whether or not the
    /// page was submitted.
    fn abandon_page(&self) {
        self.recorder.end_page();
        if let Err(e) = self.ctx.stream().synchronize() {
            log::warn!("abandoning a page: synchronising its stream failed: {e}");
        }
    }

    fn submit_page(&self) -> Result<Self::PageFence> {
        self.watch(|| self.recorder.submit_page())
    }

    fn wait_page(&self, fence: Self::PageFence) -> Result<()> {
        self.watch(|| self.recorder.wait_page(fence))
    }

    fn upload(&self, dst: &mut Self::DeviceBuffer, src: &[u8]) -> Result<()> {
        self.watch(|| transfer::upload(&self.ctx, dst, src))
    }

    fn download(&self, src: &Self::DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        self.watch(|| transfer::download(&self.ctx, src, dst))
    }

    /// The pool of the context, shared by every backend over it.
    fn scratch(&self) -> &crate::backend::DeviceScratch<Self> {
        &self.ctx.scratch
    }

    fn detect_vram_budget(&self) -> Result<VramBudget> {
        let cuda_ctx = &self.ctx.cuda;
        let (free, total) = cuda_ctx.mem_get_info().map_err(be)?;
        // free and total are usize (bytes); `free * 3 / 4` keeps arithmetic in
        // integer space — no f64 cast, no precision loss, no sign ambiguity.
        let usable_bytes = (free as u64).saturating_mul(3) / 4;
        // VramBudget::new asserts usable <= total. cuMemGetInfo's free is always
        // <= total, and 3/4 of free is <= free, so the invariant holds.
        Ok(VramBudget::new(total as u64, usable_bytes))
    }
}
