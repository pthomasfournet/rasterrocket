//! Queue submission and its fence: every command list the backend
//! executes signals the next value of one fence, so a value names one
//! submission and its completion implies every earlier one's.

use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList,
};
use windows::core::Interface as _;

use super::error::device_err;
use crate::backend::{BackendError, DEVICE_LOST_CAUSE, Result};

/// The completion of one submission: the fence and the value the
/// submission signals.
#[derive(Clone)]
pub struct PageFence(Arc<(ID3D12Fence, u64)>);

impl std::fmt::Debug for PageFence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PageFence").field(&self.0.1).finish()
    }
}

impl PageFence {
    /// Whether `self` and `other` are the same submission's fence.
    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The last submission made on a WARP device by any backend of the
/// process.  A WARP submission waits for it before it executes, so the
/// process runs one WARP submission at a time: WARP compiles a pipeline at
/// its first dispatch, and two such compilations at once fault inside
/// `d3d10warp.dll` 10.0.26100.9818.
static WARP_LAST: Mutex<Option<PageFence>> = Mutex::new(None);

/// A failed [`Submitter::submit`].
pub(super) struct SubmitError {
    pub(super) error: BackendError,
    /// Whether the list was executed before the failure: it may then still
    /// run, and nothing it references may be released or reused.
    pub(super) queued: bool,
}

/// The compute queue and the fence its submissions signal.
pub(super) struct Submitter {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The value the last submission signalled; held across each
    /// execute-and-signal so that values rise in queue order.
    last: Mutex<u64>,
    /// Whether the device is the WARP adapter's: its submissions run one
    /// at a time in the process ([`WARP_LAST`]).
    warp: bool,
    /// Makes every wait fail, as on a removed device.
    #[cfg(test)]
    fail_waits: std::sync::atomic::AtomicBool,
}

impl Submitter {
    /// A submitter on `queue` with a fresh fence at 0; `warp` when the
    /// device is the WARP adapter's.
    pub(super) fn new(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        warp: bool,
    ) -> Result<Self> {
        // SAFETY: `device` is live; the fence is returned by value.
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(device_err(device, "CreateFence"))?;
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            fence,
            last: Mutex::new(0),
            warp,
            #[cfg(test)]
            fail_waits: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Execute the closed `list` and signal the next fence value after it.
    ///
    /// # Errors
    /// A [`SubmitError`] whose `queued` says whether the list reached the
    /// queue: when it did and the signal failed, the list may still run and
    /// no fence will report its completion.
    pub(super) fn submit(
        &self,
        list: &ID3D12GraphicsCommandList,
    ) -> std::result::Result<PageFence, SubmitError> {
        let unqueued = |error| SubmitError {
            error,
            queued: false,
        };
        let list: ID3D12CommandList = list
            .cast()
            .map_err(device_err(
                &self.device,
                "QueryInterface(ID3D12CommandList)",
            ))
            .map_err(unqueued)?;
        // Taken before `last` by every WARP submission, and held until this
        // submission is the one the next waits for.
        let mut warp_last = self.warp.then(|| {
            WARP_LAST
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        if let Some(earlier) = warp_last.as_deref().and_then(Option::as_ref) {
            let (fence, value) = &*earlier.0;
            // SAFETY: `fence` is live; a null event makes the call return
            // once the fence reaches `value`, which a removed device's
            // fence does at once.  A failure leaves the submission below
            // unserialised, as it was without the wait.
            let _ = unsafe { fence.SetEventOnCompletion(*value, HANDLE::default()) };
        }
        let mut signalled = self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let value = signalled
            .checked_add(1)
            .ok_or_else(|| unqueued(BackendError::msg("the D3D12 fence value overflowed u64")))?;
        // SAFETY: `list` is closed.  Its commands hold every object the
        // list references until a wait on this submission's fence
        // succeeds; when the signal below fails, or no wait confirms the
        // submission's completion, they are stranded and kept for the life
        // of the process (`SubmitError::queued`, `Commands::strand`).
        unsafe { self.queue.ExecuteCommandLists(&[Some(list)]) };
        // SAFETY: `queue` and `fence` are live.
        unsafe { self.queue.Signal(&self.fence, value) }
            .map_err(device_err(&self.device, "ID3D12CommandQueue::Signal"))
            .map_err(|error| SubmitError {
                error,
                queued: true,
            })?;
        *signalled = value;
        drop(signalled);
        let fence = PageFence(Arc::new((self.fence.clone(), value)));
        if let Some(last) = warp_last.as_deref_mut() {
            *last = Some(fence.clone());
        }
        drop(warp_last);
        Ok(fence)
    }

    /// Make every later wait fail, as on a removed device.
    #[cfg(test)]
    pub(super) fn fail_waits(&self) {
        self.fail_waits
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Block until `fence` has been reached.
    pub(super) fn wait(&self, fence: &PageFence) -> Result<()> {
        self.wait_value(fence.0.1)
    }

    /// Block until every submission made so far has completed.
    pub(super) fn wait_idle(&self) -> Result<()> {
        let last = *self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.wait_value(last)
    }

    /// Block until the fence reaches `value`.  A removed device sets the
    /// fence to `u64::MAX`, which is reported as the loss it is.
    fn wait_value(&self, value: u64) -> Result<()> {
        #[cfg(test)]
        if self.fail_waits.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(BackendError::msg("waiting failed (injected)"));
        }
        // SAFETY: `fence` is live.
        let mut done = unsafe { self.fence.GetCompletedValue() };
        if done < value {
            // SAFETY: a null event makes the call return once the fence
            // reaches `value`.
            unsafe { self.fence.SetEventOnCompletion(value, HANDLE::default()) }
                .map_err(device_err(&self.device, "SetEventOnCompletion"))?;
            // SAFETY: `fence` is live.
            done = unsafe { self.fence.GetCompletedValue() };
        }
        if done == u64::MAX {
            // SAFETY: `device` is live; the call has no preconditions.
            let reason = match unsafe { self.device.GetDeviceRemovedReason() } {
                Ok(()) => "none reported".to_owned(),
                Err(e) => e.code().to_string(),
            };
            return Err(BackendError::msg(format!(
                "waiting for a D3D12 submission failed: the fence reads u64::MAX \
                 (removed reason: {reason}); {DEVICE_LOST_CAUSE}"
            )));
        }
        Ok(())
    }
}
