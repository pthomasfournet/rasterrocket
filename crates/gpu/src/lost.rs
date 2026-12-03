//! The lost-device latch of a CUDA context.
//!
//! Some driver errors leave the context unusable: a kernel faulted or ran
//! past the watchdog, or memory reported an uncorrectable error, and every
//! later call on the context fails with the same code until it is
//! destroyed.  Such an error surfaces at whichever call next synchronises,
//! so after any failed operation the latch synchronises the context and
//! records the code when it is one of these.  From then on the context's
//! operations fail with that code before they queue work.

use std::sync::atomic::{AtomicU32, Ordering};

use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaContext, DriverError, result};

/// The driver errors that leave their context unusable for the rest of
/// its life.
const STICKY: [CUresult; 10] = [
    CUresult::CUDA_ERROR_ECC_UNCORRECTABLE,
    CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
    CUresult::CUDA_ERROR_LAUNCH_TIMEOUT,
    CUresult::CUDA_ERROR_HARDWARE_STACK_ERROR,
    CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION,
    CUresult::CUDA_ERROR_MISALIGNED_ADDRESS,
    CUresult::CUDA_ERROR_INVALID_ADDRESS_SPACE,
    CUresult::CUDA_ERROR_INVALID_PC,
    CUresult::CUDA_ERROR_LAUNCH_FAILED,
    CUresult::CUDA_ERROR_CONTEXT_IS_DESTROYED,
];

/// The first sticky error of one context, shared by the context and the
/// page buffers it lends.
#[derive(Debug, Default)]
pub(crate) struct LostLatch {
    /// The sticky `CUresult`, or 0 while none was reported.
    code: AtomicU32,
}

impl LostLatch {
    /// The sticky error recorded, if any.
    pub(crate) fn error(&self) -> Option<DriverError> {
        match self.code.load(Ordering::Acquire) {
            0 => None,
            code => Some(DriverError(sticky_code(code))),
        }
    }

    /// Fail with the recorded sticky error, if any.
    ///
    /// # Errors
    /// The sticky error the latch holds.
    pub(crate) fn refuse(&self) -> Result<(), DriverError> {
        self.error().map_or(Ok(()), Err)
    }

    /// Run `op` on `ctx` unless the latch holds an error, which is
    /// returned through `refused` instead; when `op` fails, [`Self::probe`]
    /// `ctx`.  `op`'s result is returned unchanged.
    ///
    /// # Errors
    /// The latch's error through `refused`, or `op`'s.
    pub(crate) fn watch<T, E>(
        &self,
        ctx: &CudaContext,
        refused: impl FnOnce(DriverError) -> E,
        op: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.refuse().map_err(refused)?;
        let result = op();
        if result.is_err() {
            self.probe(ctx);
        }
        result
    }

    /// Synchronise `ctx` and record the error when it is sticky.  Every
    /// stream of the context is waited for.
    pub(crate) fn probe(&self, ctx: &CudaContext) {
        if self.error().is_some() {
            return;
        }
        // SAFETY: `ctx.cu_ctx()` is the live context `ctx` owns; making it
        // current does not release it.
        let synced = unsafe { result::ctx::set_current(ctx.cu_ctx()) }
            .and_then(|()| result::ctx::synchronize());
        if let Err(e) = synced {
            self.note(e);
        }
    }

    /// Record `e` when it is sticky.  The first sticky error is logged at
    /// `error` level.
    pub(crate) fn note(&self, e: DriverError) {
        if !STICKY.contains(&e.0) {
            return;
        }
        if self
            .code
            .compare_exchange(0, e.0 as u32, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            log::error!(
                "gpu: the CUDA context is lost ({e}); it accepts no further work, \
                 and what would have run on it runs on the CPU"
            );
        }
    }
}

/// The sticky `CUresult` whose value `code` is; `code` was stored from one.
fn sticky_code(code: u32) -> CUresult {
    STICKY
        .into_iter()
        .find(|&c| c as u32 == code)
        .unwrap_or(CUresult::CUDA_ERROR_UNKNOWN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_sticky_errors_latch() {
        let latch = LostLatch::default();
        latch.note(DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY));
        assert!(
            latch.refuse().is_ok(),
            "out of memory leaves the context usable"
        );
        latch.note(DriverError(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS));
        latch.note(DriverError(CUresult::CUDA_ERROR_LAUNCH_FAILED));
        assert_eq!(
            latch.refuse().unwrap_err().0,
            CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
            "the first sticky error is kept"
        );
    }

    /// A failure of a healthy context does not latch; a latched one refuses
    /// work without running it.
    #[cfg(feature = "gpu-validation")]
    #[test]
    fn a_healthy_context_is_not_latched_and_a_lost_one_refuses() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let latch = LostLatch::default();
        let failed: Result<(), DriverError> = latch.watch(
            &ctx,
            |e| e,
            || Err(DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY)),
        );
        assert!(failed.is_err());
        assert!(latch.error().is_none(), "the context synchronises cleanly");
        latch.note(DriverError(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS));
        let mut ran = false;
        let refused = latch.watch(
            &ctx,
            |e| e,
            || {
                ran = true;
                Ok(())
            },
        );
        assert_eq!(refused.unwrap_err().0, CUresult::CUDA_ERROR_ILLEGAL_ADDRESS);
        assert!(!ran);
    }

    /// A latched context refuses its ICC conversion, its page buffers and
    /// its backend's work.
    #[cfg(feature = "gpu-validation")]
    #[test]
    fn a_lost_context_refuses_its_operations() {
        use crate::backend::GpuBackend as _;

        let ctx = std::sync::Arc::new(crate::GpuCtx::init().expect("CUDA device 0"));
        let cmyk = [0_u8; 64];
        assert!(ctx.icc_cmyk_to_rgb_gpu(&cmyk, None).is_ok());
        #[cfg(feature = "cache")]
        let page = ctx.page_buffer(4, 4).expect("a page buffer");
        assert!(!ctx.is_lost());

        ctx.lost
            .note(DriverError(CUresult::CUDA_ERROR_LAUNCH_FAILED));
        assert!(ctx.is_lost());
        assert!(ctx.icc_cmyk_to_rgb_gpu(&cmyk, None).is_err());
        #[cfg(feature = "cache")]
        {
            assert!(ctx.page_buffer(4, 4).is_err());
            assert!(page.download().is_err(), "a lent buffer shares the latch");
        }
        let backend = crate::backend::cuda::CudaBackend::from_ctx(std::sync::Arc::clone(&ctx));
        assert!(backend.refuse_lost().is_err());
        assert!(backend.begin_page().is_err());
    }
}
