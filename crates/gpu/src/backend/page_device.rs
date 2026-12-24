//! The whole-page raster of a backend: a [`PageCommands`] list rendered
//! on one device, one submission and one wait per page.

use std::time::Duration;

use crate::backend::select::DeviceSelector;
use crate::backend::{BackendError, GpuBackend, Result};
use crate::page::{PageCommands, PageSample};

/// The duration of each stage of one page rendered by
/// [`PageDevice::render_page_timed`].
///
/// The host stages run in order and together span the call; the device
/// stages are measured by timestamps the page's command buffer writes
/// between them, so they lie within `submit_wait`.  A transfer the device
/// does not need (its buffers are host-mapped) takes no device time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageTimes {
    /// Host: binning the commands into tiles and packing the coverage
    /// tables.
    pub prepare: Duration,
    /// Host: writing the inputs into the staging buffers, or into the
    /// device buffers in place.
    pub write: Duration,
    /// Host: beginning and recording the page's command buffer.  A
    /// backend whose device runs work as it is queued (CUDA) runs part of
    /// the page during this time.
    pub record: Duration,
    /// Host: submitting the page and waiting for it to complete.
    pub submit_wait: Duration,
    /// Host: copying the pixels into the caller's samples.
    pub read: Duration,
    /// Device: copying the inputs from the staging buffers, and zeroing
    /// the status words of a page with outlines.
    pub device_upload: Duration,
    /// Device: the raster dispatch.
    pub device_raster: Duration,
    /// Device: copying the page into the read-back buffer.
    pub device_download: Duration,
}

/// A backend that renders whole pages from a [`PageCommands`] list.
///
/// Closed to the backends of this crate, as [`GpuBackend`] is.
pub trait PageDevice: GpuBackend + Sized {
    /// Open the device `selector` names, or the automatically ranked one
    /// without a selector, with its kernels.
    ///
    /// # Errors
    /// [`BackendError::DeviceSelection`] when `selector` matches no device,
    /// several devices, or a device that is not eligible; an error when no
    /// suitable device is present, a required feature is missing, a kernel
    /// fails to load, or a driver call fails.
    fn open(selector: Option<&DeviceSelector>) -> Result<Self>;

    /// Check that `selector` names exactly one device that can host the
    /// backend, without opening it.
    ///
    /// # Errors
    /// [`BackendError::DeviceSelection`] when it does not resolve; the
    /// driver's error when the API is unavailable.
    fn check_selector(selector: &DeviceSelector) -> Result<()>;

    /// The enumeration indices of the devices `selectors` name, in their
    /// order, without opening any: each resolves as in [`Self::open`], and
    /// the index, as a selector, names the same device for the rest of the
    /// process.
    ///
    /// # Errors
    /// [`BackendError::DeviceSelection`] when `selectors` is empty, one
    /// does not resolve, or two name the same device; the driver's error
    /// when the API is unavailable.
    fn resolve_devices(selectors: &[DeviceSelector]) -> Result<Vec<usize>>;

    /// The enumeration index of the device `selector` names: the index
    /// [`Self::resolve_devices`] gives for `selector` alone whenever that
    /// resolves.  A backend whose capability queries open devices may
    /// return an index for a selector that does not resolve, whose
    /// [`Self::open`] then fails; `None` when it names no device.
    #[must_use]
    fn named_index(selector: &DeviceSelector) -> Option<usize> {
        Self::resolve_devices(std::slice::from_ref(selector))
            .ok()?
            .first()
            .copied()
    }

    /// The enumeration indices of every device that can host the backend
    /// and is a GPU, not a CPU implementation, without opening any.
    ///
    /// # Errors
    /// [`BackendError::DeviceSelection`] when there is none; the driver's
    /// error when the API is unavailable.
    fn usable_gpus() -> Result<Vec<usize>>;

    /// The device's position in enumeration order: as a selector, it
    /// names this device.
    #[must_use]
    fn device_index(&self) -> usize;

    /// The device's name.
    #[must_use]
    fn device_name(&self) -> String;

    /// The mean time a page raster ([`Self::render_page`]) holds the
    /// device, from recording its commands to the end of the wait for
    /// them: an exponentially weighted mean over the page rasters that
    /// succeeded, the newest weighing 1/8, the backend's first excluded.
    /// `None` until a page raster after the first has succeeded.
    #[must_use]
    fn page_mean(&self) -> Option<Duration>;

    /// Whether the device rasterises outlines ([`crate::page::AreaPath`]):
    /// it supports 64-bit integers in kernels.  A page with outlines
    /// renders only on such a device.
    #[must_use]
    fn page_paths(&self) -> bool;

    /// Render `page` on the device and write its pixels into `out`, RGB
    /// samples of the page's depth: row `y` at
    /// `out[y × stride..][..width × 3]`, `stride` in samples.  Samples
    /// between rows are left unchanged.
    ///
    /// A page whose device page exceeds a buffer limit of the device, or
    /// whose buffers do not fit the memory left, renders in horizontal
    /// bands of whole tile rows, one submission each, with the pixels of
    /// the page rendered whole.
    ///
    /// Concurrent calls stage their inputs and read their pixels in
    /// parallel, each with buffers of its own, and run on the device one
    /// at a time.
    ///
    /// # Errors
    ///
    /// [`BackendError::DeviceLimit`] when an input, or a band of one tile
    /// row of the page, exceeds a buffer limit of the device, before
    /// anything is allocated; [`BackendError::OutOfMemory`] when the
    /// buffers of a band of one tile row do not fit in the memory left;
    /// [`BackendError::KernelFault`] when the raster of the page's outlines
    /// reports a division it could not complete exactly, the pixels of its
    /// band then being discarded; otherwise an error when the page has no
    /// pixel, its depth is not that of `S`, `out` or `stride` is too small
    /// for it, it has outlines the device does not rasterise, an
    /// allocation fails otherwise, or the device reports an error.  `out`
    /// is unchanged then but for the rows of the bands that completed
    /// before the error, which hold their pixels.
    fn render_page<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
    ) -> Result<()>;

    /// Whether the device measures its stages: [`Self::render_page_timed`]
    /// fails on a device that does not, before anything is staged.
    #[must_use]
    fn page_times(&self) -> bool;

    /// As [`Self::render_page`], and return the duration of each of the
    /// page's stages, summed over its bands.
    ///
    /// # Errors
    ///
    /// As [`Self::render_page`]; also when the device does not measure its
    /// stages ([`Self::page_times`]), before anything is staged.
    fn render_page_timed<S: PageSample>(
        &self,
        page: &PageCommands,
        out: &mut [S],
        stride: usize,
    ) -> Result<PageTimes>;

    /// Whether `error` retires the device: every error but `DeviceLimit`
    /// and `OutOfMemory`, which concern the page alone.
    #[must_use]
    fn retires_device(error: &BackendError) -> bool {
        !matches!(
            error,
            BackendError::DeviceLimit { .. } | BackendError::OutOfMemory { .. }
        )
    }
}

/// Run `f` with the page rasters of this thread ([`PageDevice::render_page`])
/// rendering in bands of at most `tile_rows` rows of
/// [`PAGE_TILE`](crate::page::PAGE_TILE) pixels, and return its result with
/// the bands they dispatched; a `tile_rows` of 0 sets no bound.  A
/// development tool of the workspace's tests, not part of the crate's
/// stable interface.
#[doc(hidden)]
pub fn with_page_bands<R>(tile_rows: u32, f: impl FnOnce() -> R) -> (R, u64) {
    crate::backend::page_job::with_page_bands(tile_rows, f)
}

/// For each `name => body`, a test `name` on every backend this build
/// tests: `body(&backend)` on the backend its `test_backend` opens, the
/// test being skipped when none opens.  The tests of a backend live in a
/// module named after it.
#[cfg(all(test, device_pages))]
macro_rules! on_each_backend {
    ($($name:ident => $body:ident;)*) => {
        #[cfg(feature = "vulkan")]
        mod vulkan {
            $(
                #[test]
                fn $name() {
                    if let Some(backend) = crate::backend::vulkan::test_backend() {
                        super::$body(&backend);
                    }
                }
            )*
        }

        #[cfg(all(windows, feature = "d3d12"))]
        mod d3d12 {
            $(
                #[test]
                fn $name() {
                    if let Some(backend) = crate::backend::d3d12::test_backend() {
                        super::$body(&backend);
                    }
                }
            )*
        }

        #[cfg(feature = "cuda")]
        mod cuda {
            $(
                #[test]
                fn $name() {
                    if let Some(backend) = crate::backend::cuda::test_backend() {
                        super::$body(&backend);
                    }
                }
            )*
        }
    };
}

#[cfg(all(test, device_pages))]
mod band_tests;
#[cfg(all(test, device_pages))]
mod blend_tests;
#[cfg(all(test, device_pages))]
mod group_tests;
#[cfg(all(test, device_pages))]
mod image_tests;
#[cfg(all(test, device_pages))]
mod mask_tests;
#[cfg(all(test, device_pages))]
mod modifier_tests;
#[cfg(all(test, device_pages))]
pub(crate) mod path_tests;
#[cfg(all(test, device_pages))]
mod tests;
