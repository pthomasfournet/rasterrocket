//! The page-render thread pool.
//!
//! Callers that consume pages in order (comic output, the print spool) run
//! their jobs on it through [`pdf_raster::ordered::run_in_order`], with the
//! pool's [`default_window`](pdf_raster::ordered::default_window), so the
//! outcomes held at once are bounded by the pool's width rather than by
//! the length of the document.

use std::ops::Deref;

/// The page-render thread pool.  Dropping it destroys every worker's GPU
/// thread state (see [`pdf_raster::release_gpu_thread_state`]); the pool is
/// therefore dropped while the session whose device context that state
/// belongs to is alive.  Its threads are not joined on drop, so their
/// thread-local destructors would otherwise reach the driver concurrently
/// with the process's exit handlers.
pub(crate) struct RenderPool(rayon::ThreadPool);

impl RenderPool {
    /// A pool of `num_threads` workers, each with
    /// [`pdf_raster::RENDER_STACK_BYTES`] of stack.  `0` is
    /// `RAYON_NUM_THREADS` when that is set, else one worker per physical
    /// core ([`crate::cores::default_threads`]).
    ///
    /// # Errors
    ///
    /// The pool's threads could not be started.
    pub(crate) fn new(num_threads: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        let num_threads = if num_threads == 0 && std::env::var_os("RAYON_NUM_THREADS").is_none() {
            crate::cores::default_threads()
        } else {
            num_threads
        };
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|i| format!("raster-worker-{i}"))
            .stack_size(pdf_raster::RENDER_STACK_BYTES)
            .build()
            .map(Self)
    }
}

impl Deref for RenderPool {
    type Target = rayon::ThreadPool;

    fn deref(&self) -> &rayon::ThreadPool {
        &self.0
    }
}

impl Drop for RenderPool {
    fn drop(&mut self) {
        let _: Vec<()> = self.0.broadcast(|_| pdf_raster::release_gpu_thread_state());
    }
}
