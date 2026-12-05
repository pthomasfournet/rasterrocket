//! SIMD-accelerated hot paths for the rasterizer.
//!
//! All SIMD code is gated behind `#[cfg(target_arch = "x86_64")]` and uses
//! runtime feature detection (`is_x86_feature_detected!`) so the binary runs
//! correctly on machines that lack the required extensions.
//!
//! # Sub-modules
//!
//! - [`blend`]         — solid-colour fill (`blend_solid_rgb8`, `blend_solid_gray8`)
//! - [`composite`]     — AA per-pixel blend (`SolidRgb8Over`, `composite_aa_rgb8_opaque`)
//! - `composite_gray`  — the same blend on gray pixels (`SolidGray8Over`)
//! - `expand`          — gray to RGB expansion (`expand_gray8_to_rgb8`)
//! - [`glyph_unpack`]  — 1-bit-per-pixel mono glyph expansion (`unpack_mono_row`)
//! - `vectorised`      — run a loop compiled for x86-64-v3 when the host has it ([`vectorised`])

// SIMD functions are inherently unsafe; unsafe_code is required throughout this module tree.
#![expect(
    unsafe_code,
    reason = "SIMD intrinsics require unsafe throughout this module tree"
)]

pub(crate) mod blend;
pub(crate) mod composite;
mod composite_gray;
mod expand;
pub(crate) mod glyph_unpack;
#[cfg(all(test, target_arch = "x86_64"))]
#[path = "../../../../tests/support/simd_tier.rs"]
mod simd_tier;
mod vectorised;

pub use blend::{CanvasInFlight, blend_solid_gray8, blend_solid_rgb8};
pub(crate) use composite::SolidRgb8Over;
pub use composite::composite_aa_rgb8_opaque;
pub(crate) use composite_gray::SolidGray8Over;
pub use expand::expand_gray8_to_rgb8;
pub use glyph_unpack::unpack_mono_row;
pub use vectorised::{Kernel, vectorised};
