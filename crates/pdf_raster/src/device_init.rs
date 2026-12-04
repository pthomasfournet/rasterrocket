//! Process-wide compute backends, one per API and device.
//!
//! A backend owns a logical device and its compiled pipelines, so it is
//! built once per device, however a selector names it
//! ([`SessionDevice::session_selector`]: [`SessionConfig::vulkan_device`]
//! for Vulkan, [`SessionConfig::d3d12_device`] for Direct3D 12,
//! [`SessionConfig::cuda_device`] for CUDA, or a device index from
//! [`resolve_page_devices`]), and shared by every
//! session alive at once that names the same device.  The registry of each API ([`SessionDevice::registry`]) holds a
//! backend weakly: it is destroyed, its device and instance with it, when
//! the last session holding it drops, and a later session builds it anew.
//! Failures are retained: repeated sessions do not retry an init that
//! already failed.
//!
//! [`SessionConfig::vulkan_device`]: crate::SessionConfig::vulkan_device
//! [`SessionConfig::d3d12_device`]: crate::SessionConfig::d3d12_device
//! [`SessionConfig::cuda_device`]: crate::SessionConfig::cuda_device

use std::sync::{Arc, Mutex, PoisonError};

use crate::registry::{Registry, shared_by_identity};
use crate::{BackendPolicy, RasterError, SessionConfig};
use gpu::backend::BackendError;
#[cfg(feature = "cuda")]
use gpu::backend::cuda::CudaBackend;
#[cfg(all(windows, feature = "d3d12"))]
use gpu::backend::d3d12::D3d12Backend;
use gpu::backend::page_device::PageDevice;
use gpu::backend::select::DeviceSelector;
#[cfg(feature = "vulkan")]
use gpu::backend::vulkan::VulkanBackend;

/// Why a backend could not be constructed.
#[derive(Debug, Clone)]
pub(crate) enum InitError {
    /// The configured selector did not resolve to one usable device.
    /// Fatal under every policy that initialises the backend.
    Selection(String),
    /// The API is absent or failed to initialise.  Fatal only under the
    /// backend's forcing policy ([`SessionDevice::FORCE`]).
    Unavailable(String),
}

impl From<BackendError> for InitError {
    fn from(e: BackendError) -> Self {
        match e {
            BackendError::DeviceSelection { message, .. } => Self::Selection(message),
            other => Self::Unavailable(other.to_string()),
        }
    }
}

/// The device indices a device list resolves to, or why it does not.
pub(crate) type Resolution = Result<Vec<usize>, InitError>;

/// A page device a session opens: its process-wide state and the words
/// its errors use.
pub(crate) trait SessionDevice: PageDevice + Send + Sync + 'static {
    /// Constructed backends keyed by selector, held weakly, and the
    /// selectors whose construction failed; `None` keys the automatically
    /// ranked device.
    fn registry() -> &'static Registry<Option<String>, Self, InitError>;

    /// Device lists already resolved by [`resolve_page_devices`], with the
    /// outcome.
    fn resolved() -> &'static Mutex<Vec<(Vec<String>, Resolution)>>;

    /// The selector of the session's own device in `config`, or `None`
    /// for the automatically chosen device or when `config`'s policy does
    /// not read it.
    fn session_selector(config: &SessionConfig) -> Option<&str>;

    /// The API's name, as errors and logs give it.
    const API: &'static str;

    /// How to check that a device of the API is present, as the error of
    /// an unavailable API under [`Self::FORCE`] advises.
    const PROBE_HINT: &'static str;

    /// The policy that requires the backend and opens its device with the
    /// session.
    const FORCE: BackendPolicy;

    /// Whether [`BackendPolicy::Auto`] renders GPU pages on the API's
    /// devices.
    const UNDER_AUTO: bool;

    /// Whether the backend serves GPU pages alone, so that a session
    /// without them opens no device of it ([`session_backend`]).
    const PAGES_ONLY: bool;
}

#[cfg(feature = "vulkan")]
impl SessionDevice for VulkanBackend {
    fn registry() -> &'static Registry<Option<String>, Self, InitError> {
        static BACKENDS: Registry<Option<String>, VulkanBackend, InitError> =
            Mutex::new(Vec::new());
        &BACKENDS
    }

    fn resolved() -> &'static Mutex<Vec<(Vec<String>, Resolution)>> {
        static RESOLVED: Mutex<Vec<(Vec<String>, Resolution)>> = Mutex::new(Vec::new());
        &RESOLVED
    }

    /// [`SessionConfig::vulkan_device`], which `Auto` and `ForceVulkan`
    /// read; under every other policy [`init_backend`] opens no Vulkan
    /// device.
    fn session_selector(config: &SessionConfig) -> Option<&str> {
        config.vulkan_device.as_deref()
    }

    const API: &'static str = "Vulkan";
    const PROBE_HINT: &'static str =
        "Verify with `vulkaninfo` that a Vulkan 1.3+ device is present.";
    const FORCE: BackendPolicy = BackendPolicy::ForceVulkan;
    const UNDER_AUTO: bool = true;
    const PAGES_ONLY: bool = false;
}

#[cfg(all(windows, feature = "d3d12"))]
impl SessionDevice for D3d12Backend {
    fn registry() -> &'static Registry<Option<String>, Self, InitError> {
        static BACKENDS: Registry<Option<String>, D3d12Backend, InitError> = Mutex::new(Vec::new());
        &BACKENDS
    }

    fn resolved() -> &'static Mutex<Vec<(Vec<String>, Resolution)>> {
        static RESOLVED: Mutex<Vec<(Vec<String>, Resolution)>> = Mutex::new(Vec::new());
        &RESOLVED
    }

    /// [`SessionConfig::d3d12_device`] under `ForceD3d12`, the one policy
    /// that opens a D3D12 device; `None` under every other, so that `Auto`
    /// does not check it.
    fn session_selector(config: &SessionConfig) -> Option<&str> {
        config
            .d3d12_device
            .as_deref()
            .filter(|_| config.policy == Self::FORCE)
    }

    const API: &'static str = "Direct3D 12";
    const PROBE_HINT: &'static str = "A D3D12 adapter with shader model 6.0 or later is required; \
         `PDF_RASTER_D3D12_DEVICE=warp` selects the WARP software adapter.";
    const FORCE: BackendPolicy = BackendPolicy::ForceD3d12;
    const UNDER_AUTO: bool = false;
    const PAGES_ONLY: bool = false;
}

#[cfg(feature = "cuda")]
impl SessionDevice for CudaBackend {
    fn registry() -> &'static Registry<Option<String>, Self, InitError> {
        static BACKENDS: Registry<Option<String>, CudaBackend, InitError> = Mutex::new(Vec::new());
        &BACKENDS
    }

    fn resolved() -> &'static Mutex<Vec<(Vec<String>, Resolution)>> {
        static RESOLVED: Mutex<Vec<(Vec<String>, Resolution)>> = Mutex::new(Vec::new());
        &RESOLVED
    }

    /// [`SessionConfig::cuda_device`] under `ForceCuda`, the one policy
    /// that opens a CUDA page device; `None` under every other, so that
    /// `Auto` does not check it.
    fn session_selector(config: &SessionConfig) -> Option<&str> {
        config
            .cuda_device
            .as_deref()
            .filter(|_| config.policy == Self::FORCE)
    }

    const API: &'static str = "CUDA";
    const PROBE_HINT: &'static str =
        "Verify with `nvidia-smi` that an NVIDIA GPU and its driver are present.";
    const FORCE: BackendPolicy = BackendPolicy::ForceCuda;
    const UNDER_AUTO: bool = false;
    const PAGES_ONLY: bool = true;
}

/// The error of an unavailable API under [`SessionDevice::FORCE`].
fn unavailable<B: SessionDevice>(e: &str) -> RasterError {
    RasterError::BackendUnavailable(format!(
        "{} backend required but unavailable: {e}. {}",
        B::API,
        B::PROBE_HINT
    ))
}

/// Return the backend `B` for `selector` under `policy`.
///
/// Only [`SessionDevice::FORCE`] opens a device; every other policy returns
/// `Ok(None)` without opening one.  A selector that does not resolve is an
/// error under `FORCE` and `Auto`, since it is a configuration mistake
/// rather than missing hardware; under `Auto` it is resolved against the
/// enumerated devices only.  An unavailable API is an error under `FORCE`.
///
/// # Errors
///
/// [`RasterError::InvalidOptions`] for an unresolvable selector;
/// [`RasterError::BackendUnavailable`] for an unavailable API under
/// `FORCE`.
pub(crate) fn init_backend<B: SessionDevice>(
    policy: BackendPolicy,
    selector: Option<&str>,
) -> Result<Option<Arc<B>>, RasterError> {
    if policy == BackendPolicy::Auto {
        if let Some(selector) = selector
            && let Err(InitError::Selection(msg)) = checked_selector::<B>(selector)
        {
            return Err(RasterError::InvalidOptions(msg));
        }
        return Ok(None);
    }
    if policy != B::FORCE {
        return Ok(None);
    }
    match cached_backend::<B>(selector) {
        Ok(b) => Ok(Some(b)),
        Err(InitError::Selection(msg)) => Err(RasterError::InvalidOptions(msg)),
        Err(InitError::Unavailable(e)) => Err(unavailable::<B>(&e)),
    }
}

/// The session's own backend `B` under `config`: [`init_backend`] of
/// [`SessionDevice::session_selector`], or `None` without opening a
/// device for a backend that serves GPU pages alone
/// ([`SessionDevice::PAGES_ONLY`]) when `config` renders none.
///
/// # Errors
///
/// As [`init_backend`].
pub(crate) fn session_backend<B: SessionDevice>(
    config: &SessionConfig,
) -> Result<Option<Arc<B>>, RasterError> {
    if B::PAGES_ONLY && !config.gpu_pages {
        return Ok(None);
    }
    init_backend::<B>(config.policy, B::session_selector(config))
}

/// Parse `selector` into the form [`PageDevice::open`] takes.
///
/// # Errors
///
/// [`BackendError::DeviceSelection`] for an empty selector.
fn parse_selector(selector: Option<&str>) -> Result<Option<DeviceSelector>, BackendError> {
    selector.map(str::parse).transpose()
}

/// Selectors already checked by [`checked_selector`], keyed by API
/// ([`SessionDevice::API`]) and selector, with the outcome.
type Checked = Vec<((&'static str, String), Result<(), InitError>)>;
static CHECKED: Mutex<Checked> = Mutex::new(Vec::new());

/// Check `selector` against the enumerated devices of `B` without opening
/// one ([`PageDevice::check_selector`]), once per API and selector per
/// process.  An unavailable API is not a selection error: `Auto` falls
/// through then as it does when it opens the backend.
fn checked_selector<B: SessionDevice>(selector: &str) -> Result<(), InitError> {
    memo(&CHECKED, (B::API, selector.to_owned()), || {
        selector
            .parse::<DeviceSelector>()
            .and_then(|parsed| B::check_selector(&parsed))
            .map_err(InitError::from)
    })
}

/// The selectors of the GPU page devices `list` names
/// ([`crate::SessionConfig::gpu_devices`], not empty): each device's
/// enumeration index, which names it for the rest of the process, resolved
/// once per list per process without opening a device.  `all` is every
/// usable GPU of `B`, never a software implementation of the API (a CPU
/// Vulkan device, the WARP adapter), which an entry may still name.  Under `Auto` an unavailable API is not an error: the
/// entries are returned as given (`all` as the automatically ranked
/// device), and their opening fails, logged, when a page asks for them.
///
/// # Errors
///
/// [`RasterError::InvalidOptions`] listing the enumerated devices when an
/// entry does not resolve, two name the same device, or `all` finds no
/// GPU; [`RasterError::BackendUnavailable`] for an unavailable API under
/// [`SessionDevice::FORCE`].
pub(crate) fn resolve_page_devices<B: SessionDevice>(
    policy: BackendPolicy,
    list: &[String],
) -> Result<Vec<Option<String>>, RasterError> {
    let all = list.len() == 1 && crate::config::is_all(&list[0]);
    let outcome = memo(B::resolved(), list.to_vec(), || {
        if all {
            B::usable_gpus()
        } else {
            list.iter()
                .map(|s| s.parse::<DeviceSelector>())
                .collect::<Result<Vec<_>, _>>()
                .and_then(|selectors| B::resolve_devices(&selectors))
        }
        .map_err(InitError::from)
    });
    match outcome {
        Ok(indices) => Ok(indices.into_iter().map(|i| Some(i.to_string())).collect()),
        Err(InitError::Selection(msg)) => Err(RasterError::InvalidOptions(msg)),
        Err(InitError::Unavailable(e)) if policy == B::FORCE => Err(unavailable::<B>(&e)),
        Err(InitError::Unavailable(_)) if all => Ok(vec![None]),
        Err(InitError::Unavailable(_)) => Ok(list.iter().map(|s| Some(s.clone())).collect()),
    }
}

/// The backend `B` for `selector`, opened unless a live session holds it
/// and shared by every session naming the same selector, under any policy.
///
/// # Errors
///
/// Why the device did not open: a selector that does not resolve, or an
/// unavailable API.
pub(crate) fn open_backend<B: SessionDevice>(selector: Option<&str>) -> Result<Arc<B>, String> {
    cached_backend::<B>(selector).map_err(|e| match e {
        InitError::Selection(msg) | InitError::Unavailable(msg) => msg,
    })
}

/// The live backend for `selector`, or the failure of its construction,
/// or else a backend constructed now.  The lock is held across
/// construction so concurrent first sessions build one device.
///
/// Backends are one per device, not per selector: a selector naming the
/// device of a live backend under another selector (an index, a name, the
/// automatically ranked device) shares it.  A selector's device index is
/// resolved first, without opening a device; the automatically ranked
/// device is known only once opened, and a backend opened for it on a
/// device that already has one is dropped for that one.
fn cached_backend<B: SessionDevice>(selector: Option<&str>) -> Result<Arc<B>, InitError> {
    let known = selector.and_then(device_index::<B>);
    shared_by_identity(
        B::registry(),
        selector.map(str::to_owned),
        known,
        PageDevice::device_index,
        || construct::<B>(selector),
    )
}

/// Selectors' device indices already resolved by [`device_index`], keyed
/// by API ([`SessionDevice::API`]) and selector.
type Indices = Vec<((&'static str, String), usize)>;
static INDICES: Mutex<Indices> = Mutex::new(Vec::new());

/// The enumeration index of the device `selector` names
/// ([`PageDevice::named_index`]), resolved without opening a device and
/// retained per API and selector for the process; `None`, retained for no
/// later call, when it names none.  Construction reports a selector that
/// does not resolve.
fn device_index<B: SessionDevice>(selector: &str) -> Option<usize> {
    let key = (B::API, selector.to_owned());
    let lock = || INDICES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(&(_, index)) = lock().iter().find(|(k, _)| *k == key) {
        return Some(index);
    }
    let parsed = selector.parse::<DeviceSelector>().ok()?;
    let index = B::named_index(&parsed)?;
    let mut indices = lock();
    if !indices.iter().any(|(k, _)| *k == key) {
        indices.push((key, index));
    }
    drop(indices);
    Some(index)
}

/// The outcome `cache` holds for `key`, else the one `make` computes,
/// retained unless it is an unavailable API, so an API that becomes
/// available later in the process is tried then; a selector's resolution
/// against the devices present is retained.  The lock is held across
/// `make`, so concurrent first callers compute it once; a poisoned lock is
/// taken over, since every entry is pushed whole.
fn memo<K: PartialEq, T: Clone>(
    cache: &Mutex<Vec<(K, Result<T, InitError>)>>,
    key: K,
    make: impl FnOnce() -> Result<T, InitError>,
) -> Result<T, InitError> {
    let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, outcome)) = cache.iter().find(|(k, _)| *k == key) {
        return outcome.clone();
    }
    let outcome = make();
    if !matches!(outcome, Err(InitError::Unavailable(_))) {
        cache.push((key, outcome.clone()));
    }
    outcome
}

fn construct<B: SessionDevice>(selector: Option<&str>) -> Result<Arc<B>, InitError> {
    let parsed = parse_selector(selector)?;
    Ok(Arc::new(B::open(parsed.as_ref())?))
}

#[cfg(test)]
mod tests {
    use super::{SessionDevice, init_backend};
    use crate::{BackendPolicy, RasterError, SessionConfig};
    #[cfg(feature = "cuda")]
    use gpu::backend::cuda::CudaBackend;
    #[cfg(all(windows, feature = "d3d12"))]
    use gpu::backend::d3d12::D3d12Backend;
    #[cfg(feature = "vulkan")]
    use gpu::backend::vulkan::VulkanBackend;

    /// A config of `policy` naming the selector `selector` for every API.
    fn naming(policy: BackendPolicy, selector: &str) -> SessionConfig {
        let mut config = SessionConfig::with_policy(policy);
        config.vulkan_device = Some(format!("vk-{selector}"));
        config.d3d12_device = Some(format!("dx-{selector}"));
        config.cuda_device = Some(format!("cu-{selector}"));
        config
    }

    /// The CUDA page device is named by `cuda_device` under `ForceCuda`
    /// alone; under every other policy none is opened or checked, and
    /// without `gpu_pages` none is opened under `ForceCuda` either.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_cuda_selector_is_read_under_force_cuda_only() {
        let config = naming(BackendPolicy::ForceCuda, "x");
        assert_eq!(CudaBackend::session_selector(&config), Some("cu-x"));
        assert!(matches!(
            super::session_backend::<CudaBackend>(&config),
            Ok(None)
        ));
        for policy in [
            BackendPolicy::Auto,
            BackendPolicy::CpuOnly,
            BackendPolicy::ForceVulkan,
        ] {
            let config = naming(policy, "x");
            assert_eq!(CudaBackend::session_selector(&config), None, "{policy:?}");
            assert!(
                matches!(
                    init_backend::<CudaBackend>(policy, CudaBackend::session_selector(&config)),
                    Ok(None)
                ),
                "{policy:?}"
            );
        }
    }

    /// Under `ForceCuda` with GPU pages a selector naming no device is a
    /// configuration error, which lists the devices.
    #[cfg(feature = "cuda")]
    #[test]
    fn force_cuda_rejects_an_unresolvable_selector() {
        if gpu::backend::cuda::cuda_device_names().is_err() {
            eprintln!("skipping: no CUDA driver to resolve against");
            return;
        }
        let mut config = naming(BackendPolicy::ForceCuda, "no-such-gpu-7f3c");
        config.gpu_pages = true;
        match super::session_backend::<CudaBackend>(&config) {
            Err(RasterError::InvalidOptions(msg)) => {
                assert!(msg.contains("available CUDA devices"), "{msg}");
            }
            other => panic!(
                "expected InvalidOptions, got {:?}",
                other.map(|b| b.is_some())
            ),
        }
    }

    /// The Vulkan session device is named by `vulkan_device`, never by
    /// `d3d12_device`.
    #[cfg(feature = "vulkan")]
    #[test]
    fn the_vulkan_session_selector_is_vulkan_device() {
        for policy in [BackendPolicy::Auto, BackendPolicy::ForceVulkan] {
            let config = naming(policy, "x");
            assert_eq!(
                VulkanBackend::session_selector(&config),
                Some("vk-x"),
                "{policy:?}"
            );
        }
    }

    /// The D3D12 session device is named by `d3d12_device` under
    /// `ForceD3d12` alone; under `Auto` an unresolvable one is not
    /// checked, since `Auto` opens no D3D12 device.
    #[cfg(all(windows, feature = "d3d12"))]
    #[test]
    fn the_d3d12_selector_is_read_under_force_d3d12_only() {
        let config = naming(BackendPolicy::ForceD3d12, "x");
        assert_eq!(D3d12Backend::session_selector(&config), Some("dx-x"));
        for policy in [
            BackendPolicy::Auto,
            BackendPolicy::CpuOnly,
            BackendPolicy::ForceVulkan,
        ] {
            let config = naming(policy, "no-such-gpu-7f3c");
            assert_eq!(D3d12Backend::session_selector(&config), None, "{policy:?}");
            assert!(
                matches!(
                    init_backend::<D3d12Backend>(policy, D3d12Backend::session_selector(&config)),
                    Ok(None)
                ),
                "{policy:?}"
            );
        }
    }

    /// Under `ForceD3d12` a selector naming no adapter is a configuration
    /// error naming the selector.
    #[cfg(all(windows, feature = "d3d12"))]
    #[test]
    fn force_d3d12_rejects_an_unresolvable_selector() {
        const SELECTOR: &str = "no-such-gpu-7f3c";
        match init_backend::<D3d12Backend>(BackendPolicy::ForceD3d12, Some(SELECTOR)) {
            Err(RasterError::InvalidOptions(msg)) => assert!(msg.contains(SELECTOR), "{msg}"),
            Ok(backend) => panic!(
                "expected InvalidOptions, got Ok (backend opened: {})",
                backend.is_some()
            ),
            Err(other) => panic!("expected InvalidOptions, got {other:?}"),
        }
    }

    /// The automatically ranked device and its index name one backend,
    /// whichever is opened first.
    #[cfg(feature = "vulkan")]
    #[test]
    fn one_device_named_two_ways_is_one_backend() {
        use super::cached_backend;
        use gpu::backend::page_device::PageDevice;
        let auto = match cached_backend::<VulkanBackend>(None) {
            Ok(backend) => backend,
            Err(e) if std::env::var_os("PDF_RASTER_REQUIRE_VULKAN").is_some() => {
                panic!("no Vulkan device: {e:?}")
            }
            Err(_) => {
                eprintln!("skipping: no Vulkan device");
                return;
            }
        };
        let index = auto.device_index().to_string();
        let named = cached_backend::<VulkanBackend>(Some(&index)).expect("the same device");
        assert!(std::sync::Arc::ptr_eq(&auto, &named));
        drop((auto, named));
        let named = cached_backend::<VulkanBackend>(Some(&index)).expect("the device");
        let auto = cached_backend::<VulkanBackend>(None).expect("the same device");
        assert!(std::sync::Arc::ptr_eq(&auto, &named));
    }

    /// A selector naming no device is a configuration error under `Auto`,
    /// which opens no device.
    #[cfg(feature = "vulkan")]
    #[test]
    fn auto_rejects_an_unresolvable_selector_while_vulkan_is_idle() {
        const SELECTOR: &str = "no-such-gpu-7f3c";
        match init_backend::<VulkanBackend>(BackendPolicy::Auto, Some(SELECTOR)) {
            Err(RasterError::InvalidOptions(msg)) => {
                assert!(
                    msg.contains(SELECTOR),
                    "message does not name the selector: {msg}"
                );
            }
            Ok(None) if VulkanBackend::new().is_err() => {
                eprintln!("skipping: no Vulkan device to resolve against");
            }
            Ok(backend) => panic!(
                "expected InvalidOptions, got Ok (backend opened: {})",
                backend.is_some()
            ),
            Err(other) => panic!("expected InvalidOptions, got {other:?}"),
        }
    }
}
