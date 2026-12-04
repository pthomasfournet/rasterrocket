//! The CUDA driver calls of the components that manage their own primary
//! context (`npp_rotate`, `nvjpeg2k`, `nvjpeg`), and the primary-context
//! init sequence they share.
//!
//! Every driver call goes through `cudarc::driver::sys`, which loads the
//! driver library at run time and resolves each entry point by the name
//! the CUDA headers map it to (`cuStreamDestroy_v2`,
//! `cuDevicePrimaryCtxRelease_v2`, `cuMemAlloc_v2`, ...).  Device memory is
//! allocated and copied with the driver API as well.  The runtime API is
//! declared here for its initialisation alone, by `cudaFree(NULL)`: it must
//! reach the runtime library the process links, the one NPP and nvJPEG2000
//! use, which a run-time load by name need not return.
//!
//! The device buffers and the init sequence serve `npp_rotate` and
//! `nvjpeg2k`; `nvjpeg` runs a sequence of its own.

#![cfg_attr(
    not(any(feature = "gpu-deskew", feature = "nvjpeg2k")),
    expect(dead_code, reason = "nvjpeg uses the driver calls only")
)]
#![warn(clippy::undocumented_unsafe_blocks)]

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use cudarc::driver::sys::{self, CUresult};
pub(crate) use cudarc::driver::sys::{CUcontext, CUstream};

/// The numeric value of the driver status `r`, as the components report it
/// (every `CUresult` is below 2^31).
pub(crate) const fn code(r: CUresult) -> i32 {
    r as i32
}

/// Whether the CUDA driver library can be loaded.  Every driver call panics
/// without it, so each component asks this before its first call.
pub(crate) fn driver_present() -> bool {
    // SAFETY: probes `dlopen` of the candidate library names and closes each
    // handle again; no symbol is called.
    unsafe { sys::is_culib_present() }
}

/// `cuCtxSetCurrent(ctx)`: bind `ctx` to the calling thread.
///
/// # Safety
///
/// `ctx` is null or a context the caller holds a retain of.
pub(crate) unsafe fn set_current(ctx: CUcontext) -> i32 {
    // SAFETY: the caller's contract.
    code(unsafe { sys::cuCtxSetCurrent(ctx) })
}

/// `cuStreamSynchronize(stream)`: block until the work queued on `stream`
/// has completed.
///
/// # Safety
///
/// `stream` is a live stream of the context current on the calling thread.
pub(crate) unsafe fn stream_synchronize(stream: CUstream) -> i32 {
    // SAFETY: the caller's contract.
    code(unsafe { sys::cuStreamSynchronize(stream) })
}

/// `cuStreamDestroy_v2(stream)`.
///
/// # Safety
///
/// `stream` is a live stream the caller owns and does not use afterwards.
pub(crate) unsafe fn stream_destroy(stream: CUstream) -> i32 {
    // SAFETY: the caller's contract.
    code(unsafe { sys::cuStreamDestroy_v2(stream) })
}

/// `cuDevicePrimaryCtxRelease_v2(device)`: release one retain of the
/// device's primary context.
///
/// # Safety
///
/// The caller holds a retain of `device`'s primary context, which it gives
/// up.
pub(crate) unsafe fn release_primary(device: i32) -> i32 {
    // SAFETY: the caller's contract.
    code(unsafe { sys::cuDevicePrimaryCtxRelease_v2(device) })
}

/// The device pointer `dptr` as the untyped pointer the libraries take.
#[expect(
    clippy::cast_possible_truncation,
    reason = "device pointers fit the host's pointer width on the 64-bit targets CUDA supports"
)]
pub(crate) const fn device_ptr(dptr: sys::CUdeviceptr) -> *mut c_void {
    dptr as usize as *mut c_void
}

// ── CUDA runtime API (libcudart), initialisation only ─────────────────────────

unsafe extern "C" {
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
    fn cudaGetLastError() -> i32;
}

/// `cudaErrorInsufficientDriver`.
const CUDA_ERROR_INSUFFICIENT_DRIVER: i32 = 35;

/// How long [`init_runtime`] retries [`CUDA_ERROR_INSUFFICIENT_DRIVER`].
const RUNTIME_INIT_RETRY: Duration = Duration::from_secs(2);

/// Set once the process's CUDA runtime is initialised.
static RUNTIME_READY: OnceLock<()> = OnceLock::new();

/// Initialise the CUDA runtime, with a context current on the calling
/// thread, by `cudaFree(NULL)`, until it succeeds once in the process.
///
/// On Windows, a runtime first used while other threads of the process use
/// the driver can answer every call with [`CUDA_ERROR_INSUFFICIENT_DRIVER`]
/// for tens of milliseconds before it succeeds; that code is retried for
/// [`RUNTIME_INIT_RETRY`].  Any other error, or that one past the deadline,
/// is the outcome of this call alone: a later call tries again, so a
/// transient failure does not disable the runtime's users for the life of
/// a long-running process.  Threads that call at once may each initialise;
/// `cudaFree(NULL)` is idempotent.  The runtime's last-error state is
/// cleared on success.
fn init_runtime() -> Result<(), i32> {
    if RUNTIME_READY.get().is_some() {
        return Ok(());
    }
    let deadline = Instant::now() + RUNTIME_INIT_RETRY;
    loop {
        // SAFETY: cudaFree(NULL) frees nothing; it initialises the runtime.
        let code = unsafe { cudaFree(ptr::null_mut()) };
        if code == 0 {
            // SAFETY: reads and resets the calling thread's runtime error.
            let _ = unsafe { cudaGetLastError() };
            let _ = RUNTIME_READY.set(());
            return Ok(());
        }
        if code != CUDA_ERROR_INSUFFICIENT_DRIVER || Instant::now() >= deadline {
            return Err(code);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

// ── DeviceBuf ─────────────────────────────────────────────────────────────────

/// RAII wrapper for a device allocation of the context current at its
/// construction (`cuMemAlloc_v2`).
///
/// The pointer is always non-null after successful construction (enforced by
/// `alloc`).  Freed on drop (`cuMemFree_v2`); failures are logged via
/// `log::warn!` since they cannot be propagated from `Drop`.
pub(crate) struct DeviceBuf {
    pub dptr: sys::CUdeviceptr,
}

impl DeviceBuf {
    /// Allocate `size` bytes of device memory in the current context.
    ///
    /// # Errors
    ///
    /// Returns the driver error code (non-zero) on failure.  Callers map
    /// this to their own error type.
    pub(crate) fn alloc(size: usize) -> Result<Self, i32> {
        let mut dptr: sys::CUdeviceptr = 0;
        // SAFETY: `dptr` is a valid out-pointer; a context is current.
        let r = code(unsafe { sys::cuMemAlloc_v2(&raw mut dptr, size) });
        if r != 0 {
            return Err(r);
        }
        assert!(
            dptr != 0,
            "cuMemAlloc succeeded but returned a null pointer"
        );
        Ok(Self { dptr })
    }

    /// The allocation as the untyped pointer the libraries take.
    pub(crate) const fn ptr(&self) -> *mut c_void {
        device_ptr(self.dptr)
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: `dptr` was returned by `cuMemAlloc_v2`, is non-null, and is
        // freed only here, once: `DeviceBuf` is its sole owner and is neither
        // `Clone` nor `Copy`.
        let r = code(unsafe { sys::cuMemFree_v2(self.dptr) });
        if r != 0 {
            log::warn!("gpu: cuMemFree failed: code {r}");
        }
    }
}

// SAFETY: a `DeviceBuf` is a device address it owns alone, with no host
// memory behind it; the driver calls on it take the address as a value and
// are callable from any thread; whatever context is current at the free,
// the driver answers with a status, which `Drop` logs.
unsafe impl Send for DeviceBuf {}

// ── Init helper ───────────────────────────────────────────────────────────────

/// CUDA init error: which init step failed and the raw driver or runtime
/// error code.
#[derive(Debug)]
pub(crate) struct CudaInitError {
    /// Name of the CUDA call that returned non-zero.
    ///
    /// Used by `npp_rotate` (`gpu-deskew` feature) to build a human-readable
    /// error string; unused when only `nvjpeg2k` is compiled.
    #[cfg_attr(
        not(feature = "gpu-deskew"),
        expect(dead_code, reason = "read only by the gpu-deskew error message")
    )]
    pub step: &'static str,
    /// Raw CUDA driver error code (non-zero).
    pub code: i32,
}

/// Successful result of [`init_primary_ctx_and_stream`].
pub(crate) struct CudaInit {
    /// Retained primary CUDA context for `device`.
    pub cu_ctx: CUcontext,
    /// CUDA device ordinal (i32 handle as returned by `cuDeviceGet`).
    pub device: i32,
    /// CUDA stream created in `cu_ctx`.
    pub stream: CUstream,
}

/// Run the six-step CUDA primary-context init sequence for `device_ordinal`.
///
/// Steps, in order:
/// 1. `cuInit(0)` — load and initialise the CUDA driver (idempotent).
/// 2. `cuDeviceGet` — resolve the integer ordinal to a driver device handle.
///    Negative values or out-of-range ordinals return `CUDA_ERROR_INVALID_VALUE`.
/// 3. `cuDevicePrimaryCtxRetain` — acquire (ref-count) the primary context.
/// 4. `cuCtxSetCurrent` — bind the primary context to the calling thread.
/// 5. [`init_runtime`] — initialise the CUDA runtime (until it succeeds once in the process).
/// 6. `cuStreamCreate` — create a new stream within that context.
///
/// On failure at step 3, nothing is cleaned up (no retain was taken).
/// On failure at step 4, 5 or 6, the retained primary context is released and the
/// calling thread's context binding is cleared (`cuCtxSetCurrent(null)`) to
/// avoid leaving a dangling context on the thread.
///
/// # Errors
///
/// Returns [`CudaInitError`] with the failing step name and error code if any
/// CUDA call returns non-zero.
///
/// # Panics
///
/// Panics if `cuDevicePrimaryCtxRetain` or `cuStreamCreate` reports success
/// but returns a null handle — this indicates a CUDA driver bug and cannot be
/// triggered by valid input or malformed PDFs.
pub(crate) fn init_primary_ctx_and_stream(device_ordinal: i32) -> Result<CudaInit, CudaInitError> {
    if !driver_present() {
        return Err(CudaInitError {
            step: "loading the CUDA driver library",
            code: code(CUresult::CUDA_ERROR_NOT_FOUND),
        });
    }
    // Step 1 — load the CUDA driver.  cuInit is idempotent: calling it on a
    // thread that already initialised CUDA is a no-op returning CUDA_SUCCESS.
    // SAFETY: the driver library is present (checked above), so the symbol
    // resolves; `cuInit` takes no pointer and 0 is its only defined flag.
    let r = code(unsafe { sys::cuInit(0) });
    if r != 0 {
        return Err(CudaInitError {
            step: "cuInit",
            code: r,
        });
    }

    // Step 2 — resolve the integer ordinal to a device handle.
    // Negative ordinals and out-of-range values return CUDA_ERROR_INVALID_VALUE (1).
    let mut device: i32 = 0;
    // SAFETY: `device` is a live, writable `i32` out-parameter; the driver
    // validates the ordinal itself.
    let r = code(unsafe { sys::cuDeviceGet(&raw mut device, device_ordinal) });
    if r != 0 {
        return Err(CudaInitError {
            step: "cuDeviceGet",
            code: r,
        });
    }

    // Step 3 — retain the primary context (ref-counted; safe to call multiple
    // times from multiple threads on the same device).
    let mut cu_ctx: CUcontext = ptr::null_mut();
    // SAFETY: `cu_ctx` is a live, writable out-parameter and `device` a
    // handle `cuDeviceGet` returned.
    let r = code(unsafe { sys::cuDevicePrimaryCtxRetain(&raw mut cu_ctx, device) });
    if r != 0 {
        return Err(CudaInitError {
            step: "cuDevicePrimaryCtxRetain",
            code: r,
        });
    }
    assert!(
        !cu_ctx.is_null(),
        "cuDevicePrimaryCtxRetain succeeded but returned null context"
    );

    // Step 4 — bind the primary context to the calling thread.
    // SAFETY: `cu_ctx` is non-null and retained above.
    let r = unsafe { set_current(cu_ctx) };
    if r != 0 {
        // Release the retain before returning.  Also clear the thread's context
        // binding: cuCtxSetCurrent may have partially committed before failing,
        // and leaving the thread pointing at a released context causes downstream
        // CUDA_ERROR_INVALID_CONTEXT on subsequent calls from this thread.
        // SAFETY: the retain taken in step 3 is held and given up here, once;
        // null is a valid argument of `cuCtxSetCurrent`.
        unsafe {
            let _ = release_primary(device);
            let _ = set_current(ptr::null_mut());
        }
        return Err(CudaInitError {
            step: "cuCtxSetCurrent",
            code: r,
        });
    }

    // Step 5 — initialise the runtime the callers' cudaMalloc and NPP use.
    if let Err(code) = init_runtime() {
        // SAFETY: the retain taken in step 3 is held and given up here, once;
        // null is a valid argument of `cuCtxSetCurrent`.
        unsafe {
            let _ = release_primary(device);
            let _ = set_current(ptr::null_mut());
        }
        return Err(CudaInitError {
            step: "cudaFree (runtime initialisation)",
            code,
        });
    }

    // Step 6 — create a stream in the now-current context.
    let mut stream: CUstream = ptr::null_mut();
    // SAFETY: `stream` is a live, writable out-parameter, 0 is
    // `CU_STREAM_DEFAULT`, and the retained context is current (step 4).
    let r = code(unsafe { sys::cuStreamCreate(&raw mut stream, 0) });
    if r != 0 {
        // Release retain and clear thread context binding (same rationale as above).
        // SAFETY: the retain taken in step 3 is held and given up here, once;
        // null is a valid argument of `cuCtxSetCurrent`.
        unsafe {
            let _ = release_primary(device);
            let _ = set_current(ptr::null_mut());
        }
        return Err(CudaInitError {
            step: "cuStreamCreate",
            code: r,
        });
    }
    assert!(
        !stream.is_null(),
        "cuStreamCreate succeeded but returned null stream"
    );

    Ok(CudaInit {
        cu_ctx,
        device,
        stream,
    })
}
