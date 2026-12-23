//! Device-resident page buffer.
//!
//! `DevicePageBuffer` is the GPU-side composition target for one page.
//! The blit kernel writes transformed image pixels into it with
//! `alpha=255`; pixels it does not touch keep their zero initialisation.
//! The renderer downloads the rows a blit touched via
//! [`DevicePageBuffer::download_rows_with`], source-over composites them
//! onto its host bitmap, and clears them again with
//! [`DevicePageBuffer::zero_rows`] so the next blit's alpha channel
//! reflects only its own writes.
//!
//! # Layout
//!
//! Row-major RGBA8 (4 bytes/pixel).  Width and height match the page
//! resolution.  Zero-initialised on creation so any pixel the kernel
//! doesn't write reads back as `(0, 0, 0, 0)` — fully transparent, and
//! skipped by the host-side composite.
//!
//! # Pooling
//!
//! [`GpuCtx::page_buffer`] lends a buffer from its context's
//! [`PageBufferPool`] and zeroes it; the buffer returns to the pool when
//! it drops.  [`DevicePageBuffer::new`] allocates one of its own, freed on
//! drop.

use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::driver::{CudaSlice, CudaStream, DriverError};

use crate::GpuCtx;
use crate::lost::LostLatch;

/// The device allocations of dropped pooled page buffers of one context.
///
/// The pool holds at most as many allocations as page buffers were alive
/// at once: a request that no idle allocation is large enough for frees
/// the largest idle one before it allocates.
#[derive(Default)]
pub(crate) struct PageBufferPool {
    idle: Mutex<Vec<CudaSlice<u8>>>,
}

impl PageBufferPool {
    /// The smallest idle allocation of at least `len` bytes, removed from
    /// the pool; `None` when there is none, after the largest idle
    /// allocation, if any, has been freed.
    fn take(&self, len: usize) -> Option<CudaSlice<u8>> {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        let fit = (0..idle.len())
            .filter(|&i| idle[i].len() >= len)
            .min_by_key(|&i| idle[i].len());
        if let Some(i) = fit {
            return Some(idle.swap_remove(i));
        }
        let largest = (0..idle.len()).max_by_key(|&i| idle[i].len());
        // Freed after the lock is released.
        let freed = largest.map(|i| idle.swap_remove(i));
        drop(idle);
        drop(freed);
        None
    }

    /// Return `buf` to the pool.
    fn put(&self, buf: CudaSlice<u8>) {
        self.idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(buf);
    }

    /// The idle allocations.
    #[cfg(all(test, feature = "gpu-validation"))]
    fn idle_len(&self) -> usize {
        self.idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

/// `width × height × 4`, or `CUDA_ERROR_INVALID_VALUE` when it overflows.
fn rgba_len(width: u32, height: u32) -> Result<usize, DriverError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(crate::RGBA_BPP))
        .ok_or(DriverError(
            cudarc::driver::sys::CUresult::CUDA_ERROR_INVALID_VALUE,
        ))
}

impl GpuCtx {
    /// A zeroed page buffer of `width × height` pixels on the calling
    /// thread's stream ([`GpuCtx::stream`]), whose allocation is lent by
    /// the context's pool and returns to it when the buffer drops.
    ///
    /// The allocation may be larger than the page; its first
    /// [`DevicePageBuffer::byte_len`] bytes are zeroed on the calling
    /// thread's stream, ordered after the last use of the allocation on
    /// any stream.
    ///
    /// The buffer's row download and clear fail once the context is lost
    /// ([`GpuCtx::is_lost`]).
    ///
    /// # Errors
    /// Returns the underlying [`DriverError`] if the dimensions overflow,
    /// the allocation fails (typically VRAM exhaustion) or the zeroing
    /// cannot be queued, and the context's error when it is lost.
    pub fn page_buffer(&self, width: u32, height: u32) -> Result<DevicePageBuffer, DriverError> {
        let len = rgba_len(width, height)?;
        self.lost.watch(
            &self.cuda,
            |e| e,
            || {
                let stream = self.stream();
                let rgba = match self.page_buffers.take(len) {
                    Some(mut rgba) => {
                        stream.memset_zeros(&mut rgba.slice_mut(..len))?;
                        rgba
                    }
                    None => stream.alloc_zeros::<u8>(len)?,
                };
                Ok(DevicePageBuffer {
                    rgba: ManuallyDrop::new(rgba),
                    width,
                    height,
                    stream,
                    pool: Some(Arc::clone(&self.page_buffers)),
                    lost: Some(Arc::clone(&self.lost)),
                })
            },
        )
    }
}

/// Device-side composition target for one rendered page.
///
/// Drop releases the device memory, or returns it to the pool it was lent
/// by ([`GpuCtx::page_buffer`]); the buffer doesn't need to outlive the
/// page render.
///
/// # Backend
///
/// The page buffer is the CUDA blit target.  Its row download and clear are
/// stream-ordered behind the blit kernel on the rendering thread's stream,
/// so a blit costs no host synchronisation beyond the download itself.  A
/// Vulkan page records one blit as one submission instead, into a target
/// the size of the blit's bounding box
/// ([`crate::backend::blit_image_box`]).
pub struct DevicePageBuffer {
    /// Row-major RGBA8 of width × height × 4 bytes, at the start of an
    /// allocation that may be longer.  Taken in `Drop` alone.
    pub(crate) rgba: ManuallyDrop<CudaSlice<u8>>,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// CUDA stream the buffer's allocations and writes are bound to.
    /// Stored so the row download and clear use the same stream and so
    /// a caller can synchronise it before relying on completed writes.
    stream: Arc<CudaStream>,
    /// The pool the allocation returns to on drop; `None` frees it.
    pool: Option<Arc<PageBufferPool>>,
    /// The lost-context latch of the lending context; `None` for a buffer
    /// of [`Self::new`].
    lost: Option<Arc<LostLatch>>,
}

impl Drop for DevicePageBuffer {
    fn drop(&mut self) {
        // SAFETY: `rgba` is not used after this; `Drop` runs once.
        let rgba = unsafe { ManuallyDrop::take(&mut self.rgba) };
        if let Some(pool) = &self.pool {
            pool.put(rgba);
        }
    }
}

impl DevicePageBuffer {
    /// Allocate and zero a fresh page buffer of `width × height` pixels.
    ///
    /// Zero-initialisation matters: the blit kernel doesn't write every
    /// pixel — only the ones that fall inside an image's transformed
    /// extent — and the host-side composite reads alpha from un-written
    /// pixels to leave the CPU-rasterised content alone.
    ///
    /// # Errors
    /// Returns the underlying [`DriverError`] if device allocation fails
    /// (typically VRAM exhaustion).
    pub fn new(stream: Arc<CudaStream>, width: u32, height: u32) -> Result<Self, DriverError> {
        let rgba = stream.alloc_zeros::<u8>(rgba_len(width, height)?)?;
        Ok(Self {
            rgba: ManuallyDrop::new(rgba),
            width,
            height,
            stream,
            pool: None,
            lost: None,
        })
    }

    /// `op`, under the lost-context check of the lending context when
    /// there is one ([`LostLatch::watch`]).
    fn watched<T>(&self, op: impl FnOnce() -> Result<T, DriverError>) -> Result<T, DriverError> {
        match &self.lost {
            Some(lost) => lost.watch(self.stream.context(), |e| e, op),
            None => op(),
        }
    }

    /// Width × height × 4 bytes — the size of the page in the device
    /// allocation and of the host buffer [`Self::download`] writes into.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        (self.width as usize) * (self.height as usize) * crate::RGBA_BPP
    }

    /// Bytes per row: `width × 4`.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width as usize) * crate::RGBA_BPP
    }

    /// The CUDA stream this buffer is bound to.
    ///
    /// [`Self::download_rows_with`] copies on this stream, so it observes
    /// every kernel write queued here before the call.  A kernel on another
    /// stream is ordered before the download only through the write event
    /// it records on [`Self::rgba`], which it records when it takes the
    /// buffer by `&mut`, as the blit does.
    #[must_use]
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Byte range of rows `[y0, y1)`; `Err` if the range is inverted or
    /// runs past the buffer.
    const fn row_range(&self, y0: u32, y1: u32) -> Result<std::ops::Range<usize>, DriverError> {
        if y0 > y1 || y1 > self.height {
            return Err(DriverError(
                cudarc::driver::sys::CUresult::CUDA_ERROR_INVALID_VALUE,
            ));
        }
        let row = self.row_bytes();
        Ok(y0 as usize * row..y1 as usize * row)
    }

    /// Copy rows `[y0, y1)` to the host and pass them to `f` in bands of
    /// whole rows, in row order: `f(first_row, band)`, where `first_row`
    /// is the page row of the band's first row and `band` holds the
    /// band's rows contiguously, [`Self::row_bytes`] each.
    ///
    /// The copy is ordered after all work queued on the buffer's stream
    /// before the call.  Bands are staged through the calling thread's
    /// page-locked buffers, and the copy of the next band runs while `f`
    /// processes the current one.  An empty range calls `f` zero times.
    ///
    /// # Errors
    /// Returns [`DriverError`] for an invalid row range or a failed copy;
    /// bands already passed to `f` stay consumed.
    pub fn download_rows_with<F>(&self, y0: u32, y1: u32, mut f: F) -> Result<(), DriverError>
    where
        F: FnMut(u32, &[u8]),
    {
        let range = self.row_range(y0, y1)?;
        if range.is_empty() {
            return Ok(());
        }
        self.watched(|| {
            let view = self.rgba.slice(range);
            crate::staging::download_banded(&self.stream, &view, self.row_bytes(), |r, band| {
                #[expect(clippy::cast_possible_truncation, reason = "r < y1 - y0, a u32")]
                f(y0 + r as u32, band);
            })
        })
    }

    /// Copy the whole buffer to a host `Vec<u8>` of [`Self::byte_len`] bytes.
    ///
    /// # Errors
    /// Same as [`Self::download_rows_with`].
    pub fn download(&self) -> Result<Vec<u8>, DriverError> {
        let mut host = Vec::with_capacity(self.byte_len());
        self.download_rows_with(0, self.height, |_, band| host.extend_from_slice(band))?;
        Ok(host)
    }

    /// Zero rows `[y0, y1)`.  Stream-ordered: runs after any kernel
    /// already queued on the buffer's stream and before anything queued
    /// later.
    ///
    /// # Errors
    /// Returns [`DriverError`] for an invalid row range or if the memset
    /// fails to enqueue.
    pub fn zero_rows(&mut self, y0: u32, y1: u32) -> Result<(), DriverError> {
        let range = self.row_range(y0, y1)?;
        if range.is_empty() {
            return Ok(());
        }
        let lost = self.lost.clone();
        let op = || {
            let mut view = self.rgba.slice_mut(range);
            self.stream.memset_zeros(&mut view)
        };
        match lost {
            Some(lost) => lost.watch(&Arc::clone(self.stream.context()), |e| e, op),
            None => op(),
        }
    }
}

impl std::fmt::Debug for DevicePageBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevicePageBuffer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("byte_len", &self.byte_len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu-validation")]
    use super::*;

    #[test]
    fn rgba_bpp_is_four() {
        assert_eq!(crate::RGBA_BPP, 4);
    }

    #[cfg(feature = "gpu-validation")]
    #[test]
    fn alloc_and_download_zero_buffer() {
        let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.default_stream();
        let buf = DevicePageBuffer::new(stream, 32, 16).expect("alloc");
        assert_eq!(buf.width, 32);
        assert_eq!(buf.height, 16);
        assert_eq!(buf.byte_len(), 32 * 16 * 4);
        let host = buf.download().expect("download");
        assert_eq!(host.len(), 32 * 16 * 4);
        assert!(host.iter().all(|&b| b == 0), "alloc_zeros must zero-fill");
    }

    #[cfg(feature = "gpu-validation")]
    #[test]
    fn row_ranges_are_validated_and_sized() {
        let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.default_stream();
        let mut buf = DevicePageBuffer::new(stream, 8, 4).expect("alloc");
        let rows_len = |y0, y1| {
            let mut len = 0;
            buf.download_rows_with(y0, y1, |_, band| len += band.len())
                .map(|()| len)
        };
        assert_eq!(rows_len(1, 3).expect("rows"), 2 * 8 * 4);
        assert_eq!(rows_len(2, 2).expect("empty"), 0);
        assert!(rows_len(3, 2).is_err(), "inverted range");
        assert!(rows_len(0, 5).is_err(), "past the buffer");
        assert!(buf.zero_rows(0, 5).is_err(), "past the buffer");
        buf.zero_rows(0, 4).expect("zero");
        assert!(buf.download().expect("download").iter().all(|&b| b == 0));
    }

    #[cfg(feature = "gpu-validation")]
    #[test]
    fn alloc_rejects_overflow_dimensions() {
        let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.default_stream();
        // u32::MAX × u32::MAX × 4 overflows usize.
        let err = DevicePageBuffer::new(stream, u32::MAX, u32::MAX).unwrap_err();
        // Don't lock to a specific CUresult variant; just verify we
        // surfaced an error rather than panicking on overflow.
        let _ = format!("{err:?}");
    }

    /// A pooled buffer returns to its context's pool on drop and is lent
    /// zeroed again, even when the next page is smaller; a page that no
    /// idle allocation fits replaces the largest one instead of adding to
    /// the pool.
    #[cfg(feature = "gpu-validation")]
    #[test]
    fn pooled_buffers_are_reused_zeroed_and_bounded() {
        use cudarc::driver::DevicePtr;

        let gpu = GpuCtx::init().expect("gpu init");
        let stream = gpu.stream();
        let address = |page: &DevicePageBuffer| page.rgba.device_ptr(&stream).0;
        let mut page = gpu.page_buffer(8, 4).expect("lend");
        let ptr = address(&page);
        stream
            .memcpy_htod(&[0xAB_u8; 8 * 4 * 4], &mut *page.rgba)
            .expect("dirty the buffer");
        drop(page);
        assert_eq!(gpu.page_buffers.idle_len(), 1);

        let page = gpu.page_buffer(4, 4).expect("lend again");
        assert_eq!(address(&page), ptr, "the idle allocation is reused");
        assert_eq!(page.byte_len(), 4 * 4 * 4);
        let host = page.download().expect("download");
        assert!(host.iter().all(|&b| b == 0), "a lent buffer reads zero");
        assert_eq!(gpu.page_buffers.idle_len(), 0);
        drop(page);

        let page = gpu.page_buffer(16, 16).expect("larger page");
        assert_eq!(gpu.page_buffers.idle_len(), 0, "the smaller one was freed");
        assert!(page.download().expect("download").iter().all(|&b| b == 0));
        drop(page);
        assert_eq!(gpu.page_buffers.idle_len(), 1);
    }
}
