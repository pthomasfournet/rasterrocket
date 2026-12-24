//! Vulkan compute backend implementing `GpuBackend`.
//!
//! Mirrors the CUDA backend's shape: instance → device → queue at init
//! time, then `begin_page → record_* → submit_page → wait_page` for each
//! rendered page.  The image blit and ICC CLUT kernels dispatch through
//! `record_*` into a per-page command buffer; submission uses a timeline semaphore so the host waits exactly
//! once per page.  The whole-page raster (`page`) records its own command
//! buffer from a page's command list.
//!
//! Module split (all private; named here for orientation only):
//! - `barrier` — global memory barriers by stage/access scope.
//! - `device` — loader, physical-device pick, logical device + queue.
//! - `error` — `vk::Result → BackendError` adaptor.
//! - `memory` — slab sub-allocator, host-visible staging pool.
//! - `page` — whole-page raster from a command list.
//! - `pipeline` — descriptor set layouts + pipeline cache (lazy SPIR-V compile).
//! - `select` — physical-device eligibility and ranking.
//! - `recorder` — per-page command buffer + timeline-semaphore fence.
//! - `timestamps` — device timestamps between the stages of a page.
//! - `transfer` — synchronous staged upload and download.

#![warn(clippy::undocumented_unsafe_blocks)]

mod barrier;
mod device;
mod error;
mod host_pages;
mod memory;
mod page;
mod pipeline;
mod recorder;
mod select;
mod timestamps;
mod transfer;

pub use memory::{DeviceBuffer, HostBuffer};
pub use recorder::PageFence;

/// The error a failed call `call` returns when it reports the device lost
/// (`VK_ERROR_DEVICE_LOST`), as the backend builds it.
#[doc(hidden)]
#[must_use]
pub fn device_lost_error(call: &'static str) -> crate::backend::BackendError {
    error::vk_err(call)(ash::vk::Result::ERROR_DEVICE_LOST)
}

use std::sync::Arc;

use crate::backend::page_device::{PageDevice, PageTimes};
use crate::backend::select::DeviceSelector;
use crate::backend::{
    GpuBackend, Result, VramBudget, copy_len, params, recorded_copy_len, reject_zero_size,
};
use crate::page::{PageCommands, PageSample};

/// Vulkan compute backend.
///
/// Wraps an Arc'd device context plus a slab allocator and pipeline cache.
/// The trait surface is identical to the CUDA backend; switching is a
/// one-line change at the renderer's `RasterSession` constructor.
pub struct VulkanBackend {
    // Field order = drop order: children that record into command buffers
    // / hold pool handles must drop before the device they were created on.
    scratch: crate::backend::DeviceScratch<Self>,
    /// Buffers of [`PageDevice::render_page`], kept between pages: one set per
    /// page being staged, rendered or read back.
    page_scratch: crate::backend::ScratchPool<page::PageScratch>,
    /// Whether the ICC grid kernel reproduces the host on this device;
    /// measured on first use ([`Self::icc_clut_is_exact`]).
    icc_clut_exact: std::sync::OnceLock<bool>,
    transfer: transfer::TransferContext,
    recorder: recorder::PageRecorder,
    /// Held for the whole of a [`GpuBackend::run_page`]: the recorder has
    /// one recording state, so pages from several threads run one at a
    /// time.
    page: std::sync::Mutex<()>,
    /// The time page rasters hold the device ([`PageDevice::page_mean`]).
    page_clock: crate::backend::page_job::PageClock,
    #[expect(
        dead_code,
        reason = "kept for explicit drop ordering; readers go via recorder's Arc clone"
    )]
    pipelines: Arc<pipeline::PipelineCache>,
    memory: memory::SlabAllocator,
    /// The lifecycle lock while the fields above drop: set by `Drop`, and
    /// released, as it drops, before `device`, whose own drop takes it.
    teardown: Option<device::Lifecycle>,
    device: Arc<device::DeviceCtx>,
}

impl VulkanBackend {
    /// Open a device, its allocator and its pipeline cache on the
    /// automatically ranked physical device; the process's loader and
    /// instance are made first if no earlier backend made them.
    ///
    /// # Errors
    /// Returns `BackendError` if no suitable Vulkan 1.3+ device is present,
    /// any required feature is missing, kernel SPIR-V fails to load, or any
    /// driver call returns a non-success status.
    pub fn new() -> Result<Self> {
        Self::open(None)
    }

    /// Whether completion of work submitted to the device could not be
    /// confirmed: the backend then refuses every page, transfer and
    /// allocation, and callers should stop offering it work.
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.device.is_lost()
    }

    /// Whether the device is an integrated GPU, whose device buffers are
    /// host memory the host writes and reads directly.
    #[must_use]
    pub fn is_integrated(&self) -> bool {
        self.device.integrated
    }

    /// Whether the ICC grid kernel reproduces
    /// [`color::grid::CmykGrid::convert`] byte for byte on this device.
    ///
    /// The kernel interpolates in 32-bit integers, which every conformant
    /// device evaluates exactly; it reads the pixels and the grid through
    /// 32-bit storage.  The first call runs
    /// [`crate::backend::icc_clut_matches_cpu`], which catches a device
    /// whose storage access, integer arithmetic or shader compilation is
    /// faulty, and logs a mismatch or a device error at `warn`; later calls
    /// return the same answer.
    #[must_use]
    pub fn icc_clut_is_exact(&self) -> bool {
        *self
            .icc_clut_exact
            .get_or_init(|| match crate::backend::icc_clut_matches_cpu(self) {
                Ok(true) => true,
                Ok(false) => {
                    log::warn!(
                        "vulkan: the ICC grid kernel does not reproduce the host on this \
                         device; ICC CMYK images convert on the CPU"
                    );
                    false
                }
                Err(e) => {
                    log::warn!(
                        "vulkan: the ICC grid kernel check failed: {e}; ICC CMYK images \
                         convert on the CPU"
                    );
                    false
                }
            })
    }

    /// Queue submissions this backend has made so far: one per page, one
    /// per synchronous transfer or zero-fill.
    #[must_use]
    pub fn submits(&self) -> u64 {
        self.device.submits()
    }

    /// Copy `src` into `dst[..src.len()]` and zeros into the bytes after it
    /// up to the next multiple of 4
    /// ([`word_padded`](crate::backend::layout::word_padded)), in one copy,
    /// as [`GpuBackend::upload`] copies.
    ///
    /// # Errors
    /// As [`GpuBackend::upload`], with the padded length checked against
    /// `dst`'s capacity.
    #[cfg(any(test, feature = "cache"))]
    pub(crate) fn upload_word_padded(&self, dst: &DeviceBuffer, src: &[u8]) -> Result<()> {
        let zeros = crate::backend::layout::word_padded(src.len()) - src.len();
        self.upload_zero_tail(dst, src, zeros)
    }

    /// Copy `src` into `dst[..src.len()]` and `zeros` zero bytes after it;
    /// returns once the copy has completed.
    ///
    /// The write goes through the shared borrow: a mapped buffer is written
    /// under `PageRecorder::with_quiescent` (see
    /// [`DeviceBuffer::write_mapped`]), any other by a blocking device copy.
    fn upload_zero_tail(&self, dst: &DeviceBuffer, src: &[u8], zeros: usize) -> Result<()> {
        if !dst.is_mapped() {
            return self.transfer.upload(&self.memory, dst, src, zeros);
        }
        if src.is_empty() && zeros == 0 {
            return Ok(());
        }
        self.recorder
            .with_quiescent(|| dst.write_mapped(src, zeros))?
    }
}

impl PageDevice for VulkanBackend {
    /// As [`VulkanBackend::new`], on the device named by `selector` when
    /// given.
    fn open(selector: Option<&DeviceSelector>) -> Result<Self> {
        let lifecycle = device::lifecycle();
        let device = device::init(&lifecycle, selector)?;
        // A failure drops what was made under the lock; the device, whose
        // drop takes the lock, drops after it is released.
        let made = (|| {
            let memory = memory::SlabAllocator::new(device.clone())?;
            let pipelines = pipeline::PipelineCache::new(device.clone())?;
            let recorder = recorder::PageRecorder::new(device.clone(), pipelines.clone())?;
            let transfer = transfer::TransferContext::new(device.clone())?;
            Ok((memory, pipelines, recorder, transfer))
        })();
        drop(lifecycle);
        let (memory, pipelines, recorder, transfer) = made?;
        Ok(Self {
            scratch: crate::backend::DeviceScratch::new(),
            page_scratch: crate::backend::ScratchPool::bounded(page::PAGE_SETS),
            icc_clut_exact: std::sync::OnceLock::new(),
            transfer,
            recorder,
            page: std::sync::Mutex::new(()),
            page_clock: crate::backend::page_job::PageClock::default(),
            pipelines,
            memory,
            teardown: None,
            device,
        })
    }

    /// The devices of the process's instance are enumerated; no logical
    /// device or pipeline is built.
    fn check_selector(selector: &DeviceSelector) -> Result<()> {
        device::check_selector(selector)
    }

    fn resolve_devices(selectors: &[DeviceSelector]) -> Result<Vec<usize>> {
        device::resolve_devices(Some(selectors))
    }

    /// Discrete, integrated or virtual GPUs.
    fn usable_gpus() -> Result<Vec<usize>> {
        device::resolve_devices(None)
    }

    /// The position in `vkEnumeratePhysicalDevices` order.
    fn device_index(&self) -> usize {
        self.device.index
    }

    /// The device's `deviceName`.
    fn device_name(&self) -> String {
        // SAFETY: the instance and the physical device outlive `self`.
        let props = unsafe {
            self.device
                .instance
                .get_physical_device_properties(self.device.phys)
        };
        device::device_name(&props)
    }

    /// The backend's first page raster includes the driver's first
    /// dispatch of the kernel.
    fn page_mean(&self) -> Option<std::time::Duration> {
        self.page_clock.mean()
    }

    /// `shaderInt64`.
    fn page_paths(&self) -> bool {
        self.device.has_int64
    }

    /// Up to three calls stage their inputs and read their pixels at once,
    /// each with a buffer set of its own, the others waiting for one;
    /// other kernels' pages may run on the device between them.  An input,
    /// or one tile row of the page, past the device's
    /// `maxStorageBufferRange` is a [`BackendError::DeviceLimit`]; a page
    /// past it renders in bands of the most whole tile rows within it.
    /// When the page's buffers do not fit, the idle buffer sets of other
    /// pages are freed and the allocation is retried once, then retried
    /// with the band's rows halved down to one tile row before
    /// [`BackendError::OutOfMemory`].
    ///
    /// [`BackendError::DeviceLimit`]: crate::backend::BackendError::DeviceLimit
    /// [`BackendError::OutOfMemory`]: crate::backend::BackendError::OutOfMemory
    fn render_page<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
    ) -> Result<()> {
        self.render_page_with(page, out, stride, None, pipeline::KernelId::PageRasterPaths)
    }

    /// Whether the compute queue writes timestamps (`timestampValidBits`).
    fn page_times(&self) -> bool {
        timestamps::StageClock::valid_bits(&self.device) != 0
    }

    /// The device stages are timed by timestamps of the compute queue;
    /// a queue that writes none fails the page before anything is staged.
    fn render_page_timed<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
    ) -> Result<PageTimes> {
        let mut times = PageTimes::default();
        self.render_page_with(
            page,
            out,
            stride,
            Some(&mut times),
            pipeline::KernelId::PageRasterPaths,
        )?;
        Ok(times)
    }
}

/// The Vulkan devices the process holds open: one for each
/// [`VulkanBackend`] alive, none once every backend has dropped and its
/// device is destroyed.  The process's instance and loader stay.
#[must_use]
pub fn open_devices() -> usize {
    device::open_devices()
}

/// Whether `PDF_RASTER_REQUIRE_VULKAN` is `1`: a test that would skip for
/// want of a Vulkan device panics instead.
#[cfg(test)]
fn vulkan_required() -> bool {
    std::env::var("PDF_RASTER_REQUIRE_VULKAN").is_ok_and(|v| v == "1")
}

/// `None` after reporting that the calling test skips because of
/// `reason`; a panic instead under `PDF_RASTER_REQUIRE_VULKAN=1`.
#[cfg(test)]
fn skip<T>(reason: &str) -> Option<T> {
    assert!(
        !vulkan_required(),
        "PDF_RASTER_REQUIRE_VULKAN=1, but {reason}"
    );
    eprintln!("skipping: {reason}");
    None
}

/// The backend of the device `PDF_RASTER_VULKAN_DEVICE` names, or of the
/// automatically ranked one when it is unset or empty; `None` (the calling
/// test is skipped) when no Vulkan device opens.
#[cfg(test)]
pub(crate) fn test_backend() -> Option<VulkanBackend> {
    let selector = std::env::var("PDF_RASTER_VULKAN_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<DeviceSelector>().expect("device selector"));
    match VulkanBackend::open(selector.as_ref()) {
        Ok(backend) => Some(backend),
        Err(e) => skip(&format!("no Vulkan backend: {e}")),
    }
}

/// [`test_backend`] when its device supports 64-bit integers in kernels
/// (`shaderInt64`); `None` (the calling test is skipped) otherwise.
#[cfg(test)]
pub(crate) fn test_backend_with_int64() -> Option<VulkanBackend> {
    let backend = test_backend()?;
    if backend.device.has_int64 {
        Some(backend)
    } else {
        skip("the Vulkan device lacks shaderInt64")
    }
}

#[cfg(test)]
impl VulkanBackend {
    /// Whether the idle page buffer sets are within their bound.
    pub(crate) fn page_sets_within_bound(&self) -> bool {
        self.page_scratch.idle_len() <= page::PAGE_SETS
    }
}

/// Every submitted page and transfer completes before any handle of the
/// backend is destroyed.  A drain that fails leaves the device lost, and
/// the per-module Drop impls then leak their handles rather than destroy
/// them under running work.
impl Drop for VulkanBackend {
    /// Waits for the device to go idle and holds the lifecycle lock until
    /// every field but the device has dropped.
    fn drop(&mut self) {
        self.teardown = Some(device::lifecycle());
        if let Err(e) = self.device.drain() {
            log::warn!("vulkan: waiting for the device to drain on drop failed: {e}");
        }
    }
}

impl crate::backend::sealed::Sealed for VulkanBackend {}

impl GpuBackend for VulkanBackend {
    const NAME: &'static str = "vulkan";
    type DeviceBuffer = memory::DeviceBuffer;
    type HostBuffer = memory::HostBuffer;
    type PageFence = recorder::PageFence;

    fn alloc_device(&self, size: usize) -> Result<Self::DeviceBuffer> {
        reject_zero_size(size, "alloc_device")?;
        self.memory.alloc_device(size, memory::HostAccess::Write)
    }

    fn alloc_device_readback(&self, size: usize) -> Result<Self::DeviceBuffer> {
        reject_zero_size(size, "alloc_device_readback")?;
        self.memory.alloc_device(size, memory::HostAccess::ReadBack)
    }

    fn alloc_device_zeroed(&self, size: usize) -> Result<Self::DeviceBuffer> {
        reject_zero_size(size, "alloc_device_zeroed")?;
        let mut buf = self.memory.alloc_device(size, memory::HostAccess::Write)?;
        let byte_len = buf.size();
        // A fresh buffer is referenced by no page: a mapped one is zeroed in
        // place, under the same size rule as the device fill so that a size
        // is accepted or refused alike on every device.
        if let Some(bytes) = buf.mapped_mut() {
            memory::validate_fill_size(byte_len).map(drop)?;
            bytes.fill(0);
            return Ok(buf);
        }
        // `vkCmdFillBuffer` requires a 4-byte-aligned size; a misaligned
        // one fails rather than being zeroed through a host staging copy.
        //
        // The fill is a one-shot submission (`TransferContext::run_one_shot`),
        // which holds the transfer command pool until its fence signals:
        // concurrent transfers serialise.
        // [`GpuBackend::record_zero_buffer`] folds the fill into a page's
        // own command buffer instead, with no extra submission.
        self.transfer.fill_zero(&buf)?;
        Ok(buf)
    }

    fn device_buffer_len(&self, buf: &Self::DeviceBuffer) -> usize {
        // Vulkan stores sizes as u64 (vk::DeviceSize); the trait
        // returns usize.  rasterrocket targets 64-bit only, so the
        // conversion is total — failing loudly is correct because
        // a saturating fallback (e.g. usize::MAX) would silently
        // poison cache size accounting.
        usize::try_from(buf.size()).expect("DeviceBuffer size fits usize on 64-bit targets")
    }

    fn free_device(&self, buf: Self::DeviceBuffer) {
        self.memory.free_device(buf);
    }

    fn alloc_host_pinned(&self, size: usize) -> Result<Self::HostBuffer> {
        reject_zero_size(size, "alloc_host_pinned")?;
        self.memory.alloc_host(size)
    }

    fn alloc_host_readback(&self, size: usize) -> Result<Self::HostBuffer> {
        reject_zero_size(size, "alloc_host_readback")?;
        self.memory.alloc_host_readback(size)
    }

    fn free_host_pinned(&self, buf: Self::HostBuffer) {
        self.memory.free_host(buf);
    }

    fn begin_page(&self) -> Result<()> {
        self.recorder.begin_page()
    }

    fn record_blit_image(&self, params: params::BlitParams<'_, Self>) -> Result<()> {
        params.validate(self)?;
        self.recorder.record_blit_image(params)
    }

    fn record_icc_clut(&self, params: params::IccClutParams<'_, Self>) -> Result<()> {
        let n_nodes = params.validate(self)?;
        self.recorder.record_icc_clut(params, n_nodes)
    }

    fn record_zero_buffer(&self, buf: &mut Self::DeviceBuffer, len: usize) -> Result<()> {
        self.recorder.record_zero_buffer(buf, len)
    }

    unsafe fn record_copy_to_device(
        &self,
        src: &Self::HostBuffer,
        dst: &mut Self::DeviceBuffer,
        len: usize,
    ) -> Result<()> {
        recorded_copy_len(len, src.size(), dst.size(), "record_copy_to_device")?
            .map_or(Ok(()), |n| {
                self.recorder.record_copy(src.handle(), dst.handle(), n)
            })
    }

    unsafe fn record_copy_to_host(
        &self,
        src: &Self::DeviceBuffer,
        dst: &mut Self::HostBuffer,
        len: usize,
    ) -> Result<()> {
        recorded_copy_len(len, src.size(), dst.size(), "record_copy_to_host")?.map_or(Ok(()), |n| {
            self.recorder.record_copy(src.handle(), dst.handle(), n)
        })
    }

    fn refuse_lost(&self) -> Result<()> {
        self.device.refuse_lost("staged transfer")
    }

    /// `maxStorageBufferRange`.
    fn max_binding_bytes(&self) -> usize {
        usize::try_from(self.device.max_storage_buffer_range).unwrap_or(usize::MAX)
    }

    fn device_memory_is_host_mapped(&self) -> bool {
        self.device.integrated
    }

    unsafe fn device_bytes<'a>(&self, buf: &'a Self::DeviceBuffer) -> Option<&'a [u8]> {
        buf.mapped()
    }

    unsafe fn device_bytes_mut<'a>(&self, buf: &'a mut Self::DeviceBuffer) -> Option<&'a mut [u8]> {
        buf.mapped_mut()
    }

    fn host_buffer_len(&self, buf: &Self::HostBuffer) -> usize {
        buf.as_slice().len()
    }

    fn host_bytes<'a>(&self, buf: &'a Self::HostBuffer) -> Result<&'a [u8]> {
        Ok(buf.as_slice())
    }

    fn host_bytes_mut<'a>(&self, buf: &'a mut Self::HostBuffer) -> Result<&'a mut [u8]> {
        Ok(buf.as_mut_slice())
    }

    fn submit_page(&self) -> Result<Self::PageFence> {
        self.recorder.submit_page()
    }

    fn wait_page(&self, fence: Self::PageFence) -> Result<()> {
        self.recorder.wait_page(fence)
    }

    fn abandon_page(&self) {
        self.recorder.abort_page();
    }

    /// As the trait's default, under the backend's page lock.
    fn run_page<F>(&self, record: F) -> Result<()>
    where
        F: FnOnce(&Self) -> Result<()>,
    {
        crate::backend::run_page_held(self, &self.page, record).0
    }

    /// A mapped buffer (integrated GPU) is written in place under
    /// `recorder::PageRecorder::with_quiescent`: earlier pages read the old
    /// bytes, later ones the new, as with the staged copy.
    fn upload(&self, dst: &mut Self::DeviceBuffer, src: &[u8]) -> Result<()> {
        self.upload_zero_tail(dst, src, 0)
    }

    /// A mapped buffer in `HOST_CACHED` memory (an integrated GPU's
    /// read-back buffers) is read in place under
    /// `recorder::PageRecorder::with_quiescent`: no page writes it while
    /// the host reads.  Any other buffer, a mapped one in uncached memory
    /// included, is copied by the device into a `HOST_CACHED` staging
    /// buffer and read from there: host reads of uncached memory run at a
    /// small fraction of the bandwidth of the copy and the cached read.
    fn download(&self, src: &Self::DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        if !src.host_reads_cached() {
            return self.transfer.download(&self.memory, src, dst);
        }
        if dst.is_empty() {
            return Ok(());
        }
        let len = copy_len(dst.len(), src.size(), "download", "source")?;
        self.recorder.with_quiescent(|| {
            let bytes = src
                .mapped()
                .and_then(|b| b.get(..dst.len()))
                .ok_or_else(|| memory::not_mapped("download", len))?;
            dst.copy_from_slice(bytes);
            Ok(())
        })?
    }

    fn scratch(&self) -> &crate::backend::DeviceScratch<Self> {
        &self.scratch
    }

    fn detect_vram_budget(&self) -> Result<VramBudget> {
        let (used, budget) = device::query_memory_budget(&self.device)?;
        let usable = budget.saturating_sub(used).saturating_mul(3) / 4;
        let total = self.device.vram_total;
        // `total` and `budget` are sums over the same heaps (those device
        // buffers are placed in, `DeviceCtx::buffer_heaps`), so usable <=
        // total; the clamp covers a driver reporting a budget above the
        // heap size.
        Ok(VramBudget::new(total, usable.min(total)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    /// The default device, or `None` (the test is skipped) when no Vulkan
    /// device is present.
    fn backend() -> Option<VulkanBackend> {
        match VulkanBackend::new() {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("skipping: no Vulkan backend: {e}");
                None
            }
        }
    }

    /// Whether `device` offers a host-visible, host-coherent, host-cached
    /// memory type.
    fn offers_host_cached(device: &device::DeviceCtx) -> bool {
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        device.mem_props.memory_types[..device.mem_props.memory_type_count as usize]
            .iter()
            .any(|t| t.property_flags.contains(wanted))
    }

    /// Buffers that outlive their backend free their memory on a live
    /// device: the device is destroyed only after the
    /// last buffer, and the allocator, are gone.
    #[test]
    fn vulkan_buffers_outlive_their_backend() {
        let Some(backend) = test_backend() else {
            return;
        };
        let device = backend.alloc_device(4096).expect("alloc_device");
        let host = backend.alloc_host_pinned(4096).expect("alloc_host_pinned");
        drop(backend);
        drop(device);
        drop(host);
    }

    /// A backend opened after the last one dropped finds the same device:
    /// the process's instance outlives every device.
    #[test]
    fn a_backend_reopens_on_the_same_device() {
        let Some(first) = test_backend() else {
            return;
        };
        let index = first.device.index;
        drop(first);
        let again = test_backend().expect("the device reopens after its backend dropped");
        assert_eq!(again.device.index, index);
    }

    /// Backends opened and dropped on several threads at once, each thread
    /// exiting after its drop, all open and tear down.
    #[test]
    fn backends_open_and_drop_on_several_threads() {
        if test_backend().is_none() {
            return;
        }
        for _ in 0..10 {
            let threads: Vec<_> = (0..2)
                .map(|_| std::thread::spawn(|| drop(test_backend().expect("a backend opens"))))
                .collect();
            for thread in threads {
                thread
                    .join()
                    .expect("a thread opened and dropped a backend");
            }
        }
    }

    /// A lost device refuses pages, transfers and host accesses, and the
    /// buffers freed meanwhile are leaked; a drain that succeeds at drop
    /// clears the loss, and the backend tears down as usual.
    #[test]
    fn vulkan_lost_device_refuses_work() {
        let Some(backend) = test_backend() else {
            return;
        };
        let buf = backend.alloc_device(4096).expect("alloc_device");
        let freed = backend.alloc_device(4096).expect("alloc_device");
        backend.run_page(|_| Ok(())).expect("an empty page");
        backend.device.mark_lost();
        let err = backend
            .run_page(|_| Ok(()))
            .expect_err("a page on a lost device");
        assert!(err.to_string().contains("could not be confirmed"), "{err}");
        let mut out = [0_u8; 16];
        assert!(backend.download(&buf, &mut out).is_err());
        assert!(backend.upload_word_padded(&buf, &[1; 16]).is_err());
        assert!(backend.alloc_device(4096).is_err());
        assert!(backend.alloc_host_pinned(4096).is_err());
        let mut slot = None;
        assert!(crate::backend::staged::stage(&backend, &mut slot, &[1; 16]).is_err());
        assert!(slot.is_none(), "nothing is staged on a lost device");
        // Nothing leaked yet: a successful drain clears the loss.
        backend.device.drain().expect("drain");
        assert!(!backend.is_lost());
        // A buffer freed while lost is leaked, and the device stays lost
        // (it is then itself left undestroyed at drop).
        backend.device.mark_lost();
        drop(freed);
        backend.device.drain().expect("drain");
        assert!(backend.is_lost());
        drop(backend);
        drop(buf);
    }

    #[test]
    fn vulkan_quiescent_host_access_excludes_submission() {
        let Some(backend) = backend() else { return };
        let blocked = backend
            .recorder
            .with_quiescent(|| backend.recorder.submission_blocked())
            .expect("with_quiescent");
        assert!(blocked, "a page could be submitted during a host access");
        assert!(!backend.recorder.submission_blocked());
    }

    /// The first integrated GPU among the devices named by a driver that
    /// only integrated parts carry, or `None` (the test is skipped) when no
    /// device matches either name or the one matched is ineligible (the
    /// reason is printed); any other failure fails the test.
    fn integrated() -> Option<VulkanBackend> {
        let found = ["radv", "intel"].iter().find_map(|name| {
            let selector = name.parse().expect("non-empty selector");
            match VulkanBackend::open(Some(&selector)) {
                Ok(backend) => backend.is_integrated().then_some(backend),
                Err(crate::backend::BackendError::DeviceSelection {
                    failure: crate::backend::SelectionFailure::NoMatch,
                    ..
                }) => None,
                Err(crate::backend::BackendError::DeviceSelection {
                    failure: crate::backend::SelectionFailure::Ineligible,
                    message,
                }) => {
                    eprintln!("skipping the {name} device: {message}");
                    None
                }
                Err(e) => panic!("selecting the {name} device failed: {e}"),
            }
        });
        if found.is_none() {
            eprintln!("skipping: no integrated GPU");
        }
        found
    }

    #[test]
    fn vulkan_shared_memory_readback_buffers_are_host_cached() {
        let Some(backend) = integrated() else { return };
        let written = backend.alloc_device(4096).expect("alloc_device");
        let read = backend
            .alloc_device_readback(4096)
            .expect("alloc_device_readback");
        assert!(written.is_mapped() && read.is_mapped());
        if offers_host_cached(&backend.device) {
            assert!(
                read.memory_properties()
                    .contains(vk::MemoryPropertyFlags::HOST_CACHED),
                "read-back buffer is in uncached memory: {:?}",
                read.memory_properties()
            );
        }
    }

    #[test]
    fn vulkan_shared_memory_download_of_an_uncached_buffer_is_staged() {
        let Some(backend) = integrated() else { return };
        let mut buf = backend.alloc_device(4096).expect("alloc_device");
        if buf.host_reads_cached() {
            eprintln!("skipping: the written buffer is in host-cached memory");
            return;
        }
        let data: Vec<u8> = (0..=u8::MAX).cycle().take(4096).collect();
        backend.upload(&mut buf, &data).expect("upload");
        let mut out = vec![0; 4096];
        backend.download(&buf, &mut out).expect("download");
        assert_eq!(out, data);
        assert!(
            backend.transfer.download_staging_properties().is_some(),
            "the download read uncached memory in place"
        );
    }

    #[test]
    fn vulkan_padded_upload_zeroes_the_tail() {
        let Some(backend) = backend() else { return };
        let mut buf = backend.alloc_device(8).expect("alloc_device");
        let src = [1_u8, 2, 3, 4, 5];
        let expect = [1_u8, 2, 3, 4, 5, 0, 0, 0];
        let mut out = [0_u8; 8];
        backend.upload(&mut buf, &[0xFF; 8]).expect("fill");
        backend
            .upload_word_padded(&buf, &src)
            .expect("upload_word_padded");
        backend.download(&buf, &mut out).expect("download");
        assert_eq!(out, expect, "mapped: {}", buf.is_mapped());
        // The staged path, whichever path the buffer takes above.
        backend.upload(&mut buf, &[0xFF; 8]).expect("fill");
        backend
            .transfer
            .upload(&backend.memory, &buf, &src, 3)
            .expect("staged upload");
        backend.download(&buf, &mut out).expect("download");
        assert_eq!(out, expect, "staged");
        let err = backend
            .upload_word_padded(&buf, &[0; 9])
            .expect_err("9 bytes pad to 12, past the 8-byte buffer");
        assert!(err.to_string().contains("copy of 12 bytes"), "{err}");
    }

    #[test]
    fn vulkan_staged_download_reads_host_cached_memory() {
        let Some(backend) = backend() else { return };
        let buf = backend
            .alloc_device_zeroed(4096)
            .expect("alloc_device_zeroed");
        if buf.host_reads_cached() || !offers_host_cached(&backend.device) {
            eprintln!("skipping: the download reads the buffer in place or no cached type exists");
            return;
        }
        let mut out = vec![1u8; 4096];
        backend.download(&buf, &mut out).expect("download");
        let flags = backend
            .transfer
            .download_staging_properties()
            .expect("the download allocated its staging buffer");
        assert!(
            flags.contains(vk::MemoryPropertyFlags::HOST_CACHED),
            "download staging is in uncached memory: {flags:?}"
        );
    }
}
