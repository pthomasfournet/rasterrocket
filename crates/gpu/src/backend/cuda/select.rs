//! The CUDA device a context opens, named by a [`DeviceSelector`].
//!
//! Positions are CUDA device ordinals, in the order the driver lists the
//! devices (which `CUDA_DEVICE_ORDER` and `CUDA_VISIBLE_DEVICES` set);
//! names are the driver's device names (`cuDeviceGetName`).

use std::fmt::Write as _;

use cudarc::driver::{CudaContext, result};

use crate::backend::select::{DeviceSelector, match_selector};
use crate::backend::{BackendError, SelectionFailure};

/// The names of the CUDA devices, by ordinal.
///
/// # Errors
///
/// [`BackendError::Other`] when the driver library is absent or the
/// driver cannot enumerate its devices.
pub fn cuda_device_names() -> Result<Vec<String>, BackendError> {
    if !crate::cuda_diag::driver_library_present() {
        return Err(BackendError::msg(crate::cuda_diag::NO_DRIVER_LIBRARY));
    }
    let count = CudaContext::device_count().map_err(super::be)?;
    (0..count)
        .map(|i| {
            result::device::get(i)
                .and_then(result::device::get_name)
                .map_err(super::be)
        })
        .collect()
}

/// The ordinal of the CUDA device `selector` names, by the rules of
/// [`DeviceSelector`].
///
/// # Errors
///
/// [`BackendError::DeviceSelection`] when the selector matches no device
/// or several, its message listing every device;
/// [`BackendError::Other`] when the devices cannot be enumerated.
pub fn resolve_cuda_device(selector: &DeviceSelector) -> Result<usize, BackendError> {
    let names = cuda_device_names()?;
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    resolve(&refs, selector)
}

/// The ordinals of the CUDA devices `selectors` name, in their order.
///
/// # Errors
///
/// [`BackendError::DeviceSelection`] when the list is empty, a selector
/// matches no device or several, or two name the same device, its message
/// listing every device; [`BackendError::Other`] when the devices cannot
/// be enumerated.
#[cfg(feature = "cuda")]
pub fn resolve_cuda_devices(selectors: &[DeviceSelector]) -> Result<Vec<usize>, BackendError> {
    let names = cuda_device_names()?;
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    crate::backend::select::resolve_each(
        selectors,
        "CUDA device",
        |selector| match_selector(&refs, selector),
        |i| refs[i],
    )
    .map_err(|(failure, reason)| BackendError::DeviceSelection {
        failure: if refs.is_empty() {
            SelectionFailure::NoneUsable
        } else {
            failure
        },
        message: format!("{reason}\navailable CUDA devices:\n{}", describe(&refs)),
    })
}

/// [`resolve_cuda_device`] among the devices `names`.
fn resolve(names: &[&str], selector: &DeviceSelector) -> Result<usize, BackendError> {
    match_selector(names, selector).map_err(|(failure, reason)| {
        let failure = if names.is_empty() {
            SelectionFailure::NoneUsable
        } else {
            failure
        };
        BackendError::DeviceSelection {
            failure,
            message: format!(
                "CUDA device selector {selector}: {reason}\navailable CUDA devices:\n{}",
                describe(names)
            ),
        }
    })
}

/// One line per device: `  <ordinal>: <name>`, or a line saying there is
/// none.
fn describe(names: &[&str]) -> String {
    if names.is_empty() {
        return "  (none)".to_owned();
    }
    let mut out = String::new();
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let _ = write!(out, "  {i}: {name}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selector(s: &str) -> DeviceSelector {
        s.parse().expect("selector")
    }

    #[test]
    fn a_selector_names_a_device_by_ordinal_or_name() {
        let names = ["NVIDIA GeForce RTX 5070", "NVIDIA GeForce RTX 2080 SUPER"];
        assert_eq!(resolve(&names, &selector("1")).ok(), Some(1));
        assert_eq!(resolve(&names, &selector("5070")).ok(), Some(0));
        assert_eq!(resolve(&names, &selector("2080 super")).ok(), Some(1));
    }

    #[test]
    fn an_unmatched_selector_lists_the_devices() {
        let names = ["NVIDIA GeForce RTX 5070", "NVIDIA GeForce RTX 2080 SUPER"];
        for (sel, want) in [
            ("h100", SelectionFailure::NoMatch),
            ("nvidia", SelectionFailure::Ambiguous),
        ] {
            match resolve(&names, &selector(sel)) {
                Err(BackendError::DeviceSelection { failure, message }) => {
                    assert_eq!(failure, want, "{sel}");
                    assert!(message.contains("0: NVIDIA GeForce RTX 5070"), "{message}");
                    assert!(message.contains("1: NVIDIA GeForce RTX 2080 SUPER"));
                }
                other => panic!("{sel}: expected a selection error, got {other:?}"),
            }
        }
        match resolve(&[], &selector("0")) {
            Err(BackendError::DeviceSelection { failure, message }) => {
                assert_eq!(failure, SelectionFailure::NoneUsable);
                assert!(message.contains("(none)"), "{message}");
            }
            other => panic!("expected a selection error, got {other:?}"),
        }
    }
}
