//! Pixel types and the [`Pixel`] trait.
//!
//! # Design overview
//!
//! Each concrete type is a `#[repr(C)]` struct that also implements
//! [`bytemuck::Pod`] and [`bytemuck::Zeroable`], allowing zero-copy casts
//! between `&[u8]` row buffers and typed pixel slices via
//! `bytemuck::cast_slice`.
//!
//! ## The `Pixel` trait
//!
//! [`Pixel`] is the generic bound used by `Bitmap<P>` and the rasterizer
//! pipeline. It requires `Copy + Pod + Zeroable + Send + Sync + 'static` so
//! that pixel buffers can be shared across threads without additional
//! synchronisation. Every implementation must keep `BYTES` equal to
//! `std::mem::size_of::<Self>()` — the module-level compile-time assertions
//! enforce this.
//!
//! ## Monomorphization
//!
//! The `Pixel` bound is used as a generic parameter on `Bitmap<P>` and the hot
//! rasterizer loops. The compiler generates one specialised code path per pixel
//! format, eliminating runtime mode dispatch in the inner loop.

use bytemuck::{Pod, Zeroable};

use crate::mode::PixelMode;
use crate::sample::Sample;

// ── Compile-time size assertions ──────────────────────────────────────────────
//
// Each assertion fires at compile time if `BYTES` disagrees with the actual
// struct size. This catches padding surprises that the runtime test would only
// catch after the binary is built.

const _: () = assert!(std::mem::size_of::<Rgb8>() == Rgb8::BYTES);
const _: () = assert!(std::mem::size_of::<Gray8>() == Gray8::BYTES);
const _: () = assert!(std::mem::size_of::<Cmyk8>() == Cmyk8::BYTES);
const _: () = assert!(std::mem::size_of::<Cmyk16>() == Cmyk16::BYTES);
const _: () = assert!(std::mem::size_of::<DeviceN8>() == DeviceN8::BYTES);
const _: () = assert!(std::mem::size_of::<DeviceN16>() == DeviceN16::BYTES);
const _: () = assert!(std::mem::size_of::<Rgb16>() == Rgb16::BYTES);
const _: () = assert!(std::mem::size_of::<Gray16>() == Gray16::BYTES);

// ── Pixel trait ───────────────────────────────────────────────────────────────

/// A typed pixel value that can be stored in a `Bitmap<P>` row buffer.
///
/// All implementations are `Copy + Pod`, enabling zero-copy row access via
/// `bytemuck::cast_slice`.  A pixel is [`Self::NCOMPS`] channels of type
/// [`Self::Sample`], with no padding: `BYTES` equals `NCOMPS` times the
/// sample's size and `std::mem::size_of::<Self>()`; compile-time
/// assertions in this module enforce the invariant.
pub trait Pixel: Copy + Pod + Zeroable + Send + Sync + 'static {
    /// The [`PixelMode`] variant that identifies this pixel format at runtime.
    const MODE: PixelMode;
    /// The channel type.
    type Sample: Sample;
    /// Channels per pixel.
    const NCOMPS: usize;
    /// Byte width of one pixel. Must equal `std::mem::size_of::<Self>()`.
    const BYTES: usize = Self::NCOMPS * std::mem::size_of::<Self::Sample>();
}

// ── Concrete pixel types ──────────────────────────────────────────────────────

/// 8-bit RGB, 3 bytes/pixel, wire layout `[R, G, B]`.
///
/// The rasterizer's default output format.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Rgb8 {
    /// Red channel, `0` = minimum, `255` = full intensity.
    pub r: u8,
    /// Green channel, `0` = minimum, `255` = full intensity.
    pub g: u8,
    /// Blue channel, `0` = minimum, `255` = full intensity.
    pub b: u8,
}

impl Pixel for Rgb8 {
    const MODE: PixelMode = PixelMode::Rgb8;
    type Sample = u8;
    const NCOMPS: usize = 3;
}

/// 8-bit grayscale, 1 byte/pixel, wire layout `[Y]`.
///
/// Used for grayscale output. RGB→luminance uses the PDF `DeviceRGB` → `DeviceGray` weights.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Gray8 {
    /// Luminance, `0` = black, `255` = white.
    pub v: u8,
}

impl Pixel for Gray8 {
    const MODE: PixelMode = PixelMode::Mono8;
    type Sample = u8;
    const NCOMPS: usize = 1;
}

/// 8-bit CMYK, 4 bytes/pixel, wire layout `[C, M, Y, K]`.
///
/// Used for CMYK output.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Cmyk8 {
    /// Cyan ink, `0` = no ink, `255` = full coverage.
    pub c: u8,
    /// Magenta ink, `0` = no ink, `255` = full coverage.
    pub m: u8,
    /// Yellow ink, `0` = no ink, `255` = full coverage.
    pub y: u8,
    /// Black (key) ink, `0` = no ink, `255` = full coverage.
    pub k: u8,
}

impl Pixel for Cmyk8 {
    const MODE: PixelMode = PixelMode::Cmyk8;
    type Sample = u8;
    const NCOMPS: usize = 4;
}

/// 16-bit CMYK, 8 bytes/pixel, wire layout `[C, M, Y, K]` of
/// native-endian `u16`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Cmyk16 {
    /// Cyan ink, `0` = no ink, `65535` = full coverage.
    pub c: u16,
    /// Magenta ink, `0` = no ink, `65535` = full coverage.
    pub m: u16,
    /// Yellow ink, `0` = no ink, `65535` = full coverage.
    pub y: u16,
    /// Black (key) ink, `0` = no ink, `65535` = full coverage.
    pub k: u16,
}

impl Pixel for Cmyk16 {
    const MODE: PixelMode = PixelMode::Cmyk16;
    type Sample = u16;
    const NCOMPS: usize = 4;
}

/// CMYK + 4 spot channels, 8 bytes/pixel, wire layout `[C, M, Y, K, S0, S1, S2, S3]`.
///
/// The spot channel count, `SPOT_NCOMPS = 4`, is fixed at compile time.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct DeviceN8 {
    /// Process CMYK channels.
    pub cmyk: Cmyk8,
    /// Spot channels `S0`–`S3`, `0` = no ink, `255` = full coverage.
    pub spots: [u8; 4],
}

impl Pixel for DeviceN8 {
    const MODE: PixelMode = PixelMode::DeviceN8;
    type Sample = u8;
    const NCOMPS: usize = 8;
}

/// CMYK + 4 spot channels of 16-bit samples, 16 bytes/pixel, wire layout
/// `[C, M, Y, K, S0, S1, S2, S3]` of native-endian `u16`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct DeviceN16 {
    /// Process channels C, M, Y and K, `0` = no ink, `65535` = full
    /// coverage.
    pub cmyk: [u16; 4],
    /// Spot channels `S0`–`S3`, `0` = no ink, `65535` = full coverage.
    pub spots: [u16; 4],
}

impl Pixel for DeviceN16 {
    const MODE: PixelMode = PixelMode::DeviceN16;
    type Sample = u16;
    const NCOMPS: usize = 8;
}

/// 16-bit RGB, 6 bytes/pixel, wire layout `[R, G, B]` of native-endian
/// `u16`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Rgb16 {
    /// Red channel, `0` = minimum, `65535` = full intensity.
    pub r: u16,
    /// Green channel, `0` = minimum, `65535` = full intensity.
    pub g: u16,
    /// Blue channel, `0` = minimum, `65535` = full intensity.
    pub b: u16,
}

impl Pixel for Rgb16 {
    const MODE: PixelMode = PixelMode::Rgb16;
    type Sample = u16;
    const NCOMPS: usize = 3;
}

/// 16-bit grayscale, 2 bytes/pixel, one native-endian `u16`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct Gray16 {
    /// Luminance, `0` = black, `65535` = white.
    pub v: u16,
}

impl Pixel for Gray16 {
    const MODE: PixelMode = PixelMode::Mono16;
    type Sample = u16;
    const NCOMPS: usize = 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    // The compile-time assertions at the top of the module already enforce
    // BYTES == size_of, but the runtime test provides a readable failure message
    // during `cargo test` in case someone adds a new type and forgets the const.
    #[test]
    fn sizes_match_bytes_const() {
        assert_eq!(std::mem::size_of::<Rgb8>(), Rgb8::BYTES);
        assert_eq!(std::mem::size_of::<Gray8>(), Gray8::BYTES);
        assert_eq!(std::mem::size_of::<Cmyk8>(), Cmyk8::BYTES);
        assert_eq!(std::mem::size_of::<Cmyk16>(), Cmyk16::BYTES);
        assert_eq!(std::mem::size_of::<DeviceN8>(), DeviceN8::BYTES);
        assert_eq!(std::mem::size_of::<DeviceN16>(), DeviceN16::BYTES);
        assert_eq!(std::mem::size_of::<Rgb16>(), Rgb16::BYTES);
        assert_eq!(std::mem::size_of::<Gray16>(), Gray16::BYTES);
    }

    #[test]
    fn cmyk8_black() {
        let px = Cmyk8 {
            c: 0,
            m: 0,
            y: 0,
            k: 255,
        };
        assert_eq!(
            crate::cmyk::cmyk_to_rgb(px.c, px.m, px.y, px.k),
            crate::cmyk::CORNERS[8]
        );
    }
}
