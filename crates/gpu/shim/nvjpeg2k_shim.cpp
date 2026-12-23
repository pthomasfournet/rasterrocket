// C++ shim: wraps all nvjpeg2k entry points that may throw in try/catch so
// that C++ exceptions cannot propagate through Rust FFI (undefined behaviour).
// Any exception is caught and converted to NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED,
// causing the Rust caller to fall back to the CPU JPEG 2000 decoder.
//
// NOTE: catch (...) catches C++ exceptions only.  On Linux with GCC/Clang this
// covers std::exception and its subclasses (including nvjpeg2k::ExceptionJPEG).
// POSIX signals and hardware faults are not catchable here.

#include <cstddef>
#include <nvjpeg2k.h>

// The layout and enumerator values the Rust declarations assume
// (`shim/nvjpeg2k_layout.rs`), passed by the build as `RR_<name>` macros.
#define RR_CHECK_SIZE(type, name) \
    static_assert(sizeof(type) == RR_##name, "sizeof(" #type ") differs from " #name)
#define RR_CHECK_OFFSET(type, field, name) \
    static_assert(offsetof(type, field) == RR_##name, \
                  "offsetof(" #type ", " #field ") differs from " #name)
#define RR_CHECK_VALUE(value, name) \
    static_assert(static_cast<long long>(value) == RR_##name, #value " differs from " #name)

RR_CHECK_SIZE(nvjpeg2kImageInfo_t, NVJPEG2K_IMAGE_INFO_SIZE);
RR_CHECK_OFFSET(nvjpeg2kImageInfo_t, image_width, NVJPEG2K_IMAGE_INFO_IMAGE_WIDTH);
RR_CHECK_OFFSET(nvjpeg2kImageInfo_t, image_height, NVJPEG2K_IMAGE_INFO_IMAGE_HEIGHT);
RR_CHECK_OFFSET(nvjpeg2kImageInfo_t, num_components, NVJPEG2K_IMAGE_INFO_NUM_COMPONENTS);

RR_CHECK_SIZE(nvjpeg2kImageComponentInfo_t, NVJPEG2K_COMPONENT_INFO_SIZE);
RR_CHECK_OFFSET(nvjpeg2kImageComponentInfo_t, component_width, NVJPEG2K_COMPONENT_INFO_WIDTH);
RR_CHECK_OFFSET(nvjpeg2kImageComponentInfo_t, component_height, NVJPEG2K_COMPONENT_INFO_HEIGHT);
RR_CHECK_OFFSET(nvjpeg2kImageComponentInfo_t, precision, NVJPEG2K_COMPONENT_INFO_PRECISION);
RR_CHECK_OFFSET(nvjpeg2kImageComponentInfo_t, sgn, NVJPEG2K_COMPONENT_INFO_SGN);

RR_CHECK_SIZE(nvjpeg2kImage_t, NVJPEG2K_IMAGE_SIZE);
RR_CHECK_OFFSET(nvjpeg2kImage_t, pixel_data, NVJPEG2K_IMAGE_PIXEL_DATA);
RR_CHECK_OFFSET(nvjpeg2kImage_t, pitch_in_bytes, NVJPEG2K_IMAGE_PITCH_IN_BYTES);
RR_CHECK_OFFSET(nvjpeg2kImage_t, pixel_type, NVJPEG2K_IMAGE_PIXEL_TYPE);
RR_CHECK_OFFSET(nvjpeg2kImage_t, num_components, NVJPEG2K_IMAGE_NUM_COMPONENTS);
RR_CHECK_SIZE(nvjpeg2kImageType_t, NVJPEG2K_IMAGE_TYPE_SIZE);
RR_CHECK_SIZE(nvjpeg2kStatus_t, NVJPEG2K_STATUS_SIZE);

RR_CHECK_VALUE(NVJPEG2K_UINT8, NVJPEG2K_UINT8);
RR_CHECK_VALUE(NVJPEG2K_UINT16, NVJPEG2K_UINT16);
RR_CHECK_VALUE(NVJPEG2K_STATUS_SUCCESS, NVJPEG2K_STATUS_SUCCESS);
RR_CHECK_VALUE(NVJPEG2K_STATUS_BAD_JPEG, NVJPEG2K_STATUS_BAD_JPEG);
RR_CHECK_VALUE(NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED,
               NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED);

extern "C" {

nvjpeg2kStatus_t
nvjpeg2k_shim_stream_parse(nvjpeg2kHandle_t      handle,
                            const unsigned char  *data,
                            size_t                length,
                            int                   save_metadata,
                            int                   save_stream,
                            nvjpeg2kStream_t      stream)
{
    try {
        return nvjpeg2kStreamParse(handle, data, length,
                                   save_metadata, save_stream, stream);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

// Decode the parsed image into one interleaved buffer: `output` holds the
// buffer in `pixel_data[0]` and its row pitch in `pitch_in_bytes[0]`.  The
// parameters live for the call only; the decode is enqueued on `cuda_stream`
// and reads none of them afterwards.
nvjpeg2kStatus_t
nvjpeg2k_shim_decode_interleaved(nvjpeg2kHandle_t       handle,
                                 nvjpeg2kDecodeState_t  decode_state,
                                 nvjpeg2kStream_t       j2k_stream,
                                 nvjpeg2kImage_t       *output,
                                 cudaStream_t           cuda_stream)
{
    nvjpeg2kDecodeParams_t params = nullptr;
    try {
        nvjpeg2kStatus_t status = nvjpeg2kDecodeParamsCreate(&params);
        if (status != NVJPEG2K_STATUS_SUCCESS) {
            return status;
        }
        status = nvjpeg2kDecodeParamsSetOutputFormat(params, NVJPEG2K_FORMAT_INTERLEAVED);
        if (status == NVJPEG2K_STATUS_SUCCESS) {
            status = nvjpeg2kDecodeImage(handle, decode_state, j2k_stream,
                                         params, output, cuda_stream);
        }
        nvjpeg2kDecodeParamsDestroy(params);
        return status;
    } catch (...) {
        if (params != nullptr) {
            try {
                nvjpeg2kDecodeParamsDestroy(params);
            } catch (...) {
            }
        }
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_create_simple(nvjpeg2kHandle_t *handle)
{
    try {
        return nvjpeg2kCreateSimple(handle);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_decode_state_create(nvjpeg2kHandle_t handle,
                                   nvjpeg2kDecodeState_t *decode_state)
{
    try {
        return nvjpeg2kDecodeStateCreate(handle, decode_state);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_stream_create(nvjpeg2kStream_t *stream)
{
    try {
        return nvjpeg2kStreamCreate(stream);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_stream_get_image_info(nvjpeg2kStream_t stream,
                                     nvjpeg2kImageInfo_t *image_info)
{
    try {
        return nvjpeg2kStreamGetImageInfo(stream, image_info);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_stream_get_image_component_info(nvjpeg2kStream_t stream,
                                               nvjpeg2kImageComponentInfo_t *comp_info,
                                               uint32_t component_id)
{
    try {
        return nvjpeg2kStreamGetImageComponentInfo(stream, comp_info, component_id);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

// Destroy functions are not documented to throw, but are shimmed for
// defence-in-depth: they are called from Drop (which must not unwind).
nvjpeg2kStatus_t
nvjpeg2k_shim_destroy(nvjpeg2kHandle_t handle)
{
    try {
        return nvjpeg2kDestroy(handle);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_decode_state_destroy(nvjpeg2kDecodeState_t decode_state)
{
    try {
        return nvjpeg2kDecodeStateDestroy(decode_state);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

nvjpeg2kStatus_t
nvjpeg2k_shim_stream_destroy(nvjpeg2kStream_t stream)
{
    try {
        return nvjpeg2kStreamDestroy(stream);
    } catch (...) {
        return NVJPEG2K_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
    }
}

} // extern "C"
