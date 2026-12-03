// The layout of the `nvjpeg2k.h` types the decoder passes across the FFI
// boundary, and the values of the enumerators it uses; shared by
// `build.rs` and `src/nvjpeg2k/ffi.rs` through `include!`.  The build
// passes each constant to `shim/nvjpeg2k_shim.cpp` as the macro
// `RR_<name>`, where a `static_assert` compares it with the header; the
// Rust declarations assert the same constants at compile time.  A header
// whose layout differs from these values fails the build of the shim.

/// `sizeof(nvjpeg2kImageInfo_t)`: seven `uint32_t` fields.
pub(crate) const NVJPEG2K_IMAGE_INFO_SIZE: usize = 28;
/// `offsetof(nvjpeg2kImageInfo_t, image_width)`.
pub(crate) const NVJPEG2K_IMAGE_INFO_IMAGE_WIDTH: usize = 0;
/// `offsetof(nvjpeg2kImageInfo_t, image_height)`.
pub(crate) const NVJPEG2K_IMAGE_INFO_IMAGE_HEIGHT: usize = 4;
/// `offsetof(nvjpeg2kImageInfo_t, num_components)`.
pub(crate) const NVJPEG2K_IMAGE_INFO_NUM_COMPONENTS: usize = 24;

/// `sizeof(nvjpeg2kImageComponentInfo_t)`: two `uint32_t` and two
/// `uint8_t` fields, padded to the alignment of `uint32_t`.
pub(crate) const NVJPEG2K_COMPONENT_INFO_SIZE: usize = 12;
/// `offsetof(nvjpeg2kImageComponentInfo_t, component_width)`.
pub(crate) const NVJPEG2K_COMPONENT_INFO_WIDTH: usize = 0;
/// `offsetof(nvjpeg2kImageComponentInfo_t, component_height)`.
pub(crate) const NVJPEG2K_COMPONENT_INFO_HEIGHT: usize = 4;
/// `offsetof(nvjpeg2kImageComponentInfo_t, precision)`.
pub(crate) const NVJPEG2K_COMPONENT_INFO_PRECISION: usize = 8;
/// `offsetof(nvjpeg2kImageComponentInfo_t, sgn)`.
pub(crate) const NVJPEG2K_COMPONENT_INFO_SGN: usize = 9;

/// `sizeof(nvjpeg2kImage_t)` on a 64-bit target: two pointers, the
/// `nvjpeg2kImageType_t` enumeration and a `uint32_t`.
pub(crate) const NVJPEG2K_IMAGE_SIZE: usize = 24;
/// `offsetof(nvjpeg2kImage_t, pixel_data)`.
pub(crate) const NVJPEG2K_IMAGE_PIXEL_DATA: usize = 0;
/// `offsetof(nvjpeg2kImage_t, pitch_in_bytes)`.
pub(crate) const NVJPEG2K_IMAGE_PITCH_IN_BYTES: usize = 8;
/// `offsetof(nvjpeg2kImage_t, pixel_type)`.
pub(crate) const NVJPEG2K_IMAGE_PIXEL_TYPE: usize = 16;
/// `offsetof(nvjpeg2kImage_t, num_components)`.
pub(crate) const NVJPEG2K_IMAGE_NUM_COMPONENTS: usize = 20;
/// `sizeof(nvjpeg2kImageType_t)`: the enumeration is passed as an `int`.
pub(crate) const NVJPEG2K_IMAGE_TYPE_SIZE: usize = 4;
/// `sizeof(nvjpeg2kStatus_t)`: the enumeration is returned as an `int`.
pub(crate) const NVJPEG2K_STATUS_SIZE: usize = 4;

/// `NVJPEG2K_UINT8`: one unsigned byte per sample.
pub(crate) const NVJPEG2K_UINT8: i32 = 0;
/// `NVJPEG2K_UINT16`: one unsigned 16-bit integer per sample.
pub(crate) const NVJPEG2K_UINT16: i32 = 1;
/// `NVJPEG2K_STATUS_SUCCESS`.
pub(crate) const NVJPEG2K_STATUS_SUCCESS: i32 = 0;
/// `NVJPEG2K_STATUS_BAD_JPEG`: the library returns it for a malformed or
/// truncated codestream.
pub(crate) const NVJPEG2K_STATUS_BAD_JPEG: i32 = 3;
/// `NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED`: the library returns it
/// for a feature it does not support, and the shims for a caught C++
/// exception, so a caller cannot tell the two apart.
pub(crate) const NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED: i32 = 9;
