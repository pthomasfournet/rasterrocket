//! Build script.
//!
//! Emits two cfgs, each declared to `check-cfg` and applied to every target
//! of the package (library, tests, examples):
//!
//! - `device_pages`: set when the crate is built with a GPU backend that
//!   renders whole pages on the device, i.e. when
//!   `any(feature = "vulkan", feature = "cuda", all(windows, feature =
//!   "d3d12"))` holds;
//! - `gpu_devices`: set when the crate is built with any GPU decoder, compute
//!   backend or device image cache a renderer can hold (`nvjpeg`,
//!   `nvjpeg2k`, `vaapi`, `gpu-icc`, `cache`, `vulkan`, or `d3d12` on
//!   Windows).
//!
//! The `d3d12` feature compiles to nothing off Windows, so it counts only on
//! a Windows target.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(device_pages)");
    println!("cargo::rustc-check-cfg=cfg(gpu_devices)");
    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let windows = std::env::var_os("CARGO_CFG_WINDOWS").is_some();
    let d3d12 = windows && feature("D3D12");
    if feature("VULKAN") || feature("CUDA") || d3d12 {
        println!("cargo::rustc-cfg=device_pages");
    }
    if d3d12
        || ["NVJPEG", "NVJPEG2K", "VAAPI", "GPU_ICC", "CACHE", "VULKAN"]
            .into_iter()
            .any(feature)
    {
        println!("cargo::rustc-cfg=gpu_devices");
    }
}
