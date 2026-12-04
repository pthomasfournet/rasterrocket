// The layout of the module constant `SLANG_globalParams` through which
// every Slang kernel compiled for CUDA (`feature = "cuda"`) reads its
// parameters.  `build.rs` checks it against slangc's reflection of the
// CUDA source; the CUDA page device writes the constant from it.

/// The bytes of the parameter `pc`: the device address of the push
/// constants' block.
pub(crate) const CUDA_PUSH_BYTES: usize = 8;

/// The bytes of a buffer parameter: the device address of its first
/// element and its element count, each 64 bits.
pub(crate) const CUDA_BUFFER_BYTES: usize = 16;

/// The name of the push-constant parameter of every kernel.
pub(crate) const CUDA_PUSH_NAME: &str = "pc";

/// For each kernel, the byte offset of each parameter in the constant, by
/// name: the push constants (`pc`) first, then the buffers in the order of
/// their Vulkan bindings, from binding 0.  The constant's bytes are the
/// end of the last-placed parameter.
pub(crate) const CUDA_PARAMS: &[(&str, &[(&str, usize)])] = &[
    ("page_raster", PAGE_RASTER),
    ("page_raster_paths", PAGE_RASTER_PATHS),
    ("page_raster_paths_poisoned", PAGE_RASTER_PATHS),
    ("floor_div_probe", FLOOR_DIV_PROBE),
    ("floor_div_probe_poisoned", FLOOR_DIV_PROBE),
];

const PAGE_RASTER: &[(&str, usize)] = &[
    ("pc", 0),
    ("cmds", 8),
    ("table", 24),
    ("row_starts", 40),
    ("tile_offsets", 56),
    ("tile_items", 72),
    ("page", 88),
];

const PAGE_RASTER_PATHS: &[(&str, usize)] = &[
    ("pc", 0),
    ("cmds", 8),
    ("table", 24),
    ("row_starts", 40),
    ("tile_offsets", 56),
    ("tile_items", 72),
    ("page", 88),
    ("status", 104),
];

// `floor_div.slang`, which declares `status`, is included before the
// probe's own declarations.
const FLOOR_DIV_PROBE: &[(&str, usize)] = &[
    ("pc", 16),
    ("pairs", 24),
    ("quotients", 40),
    ("status", 0),
];

/// The bytes of a parameter named `name`.
pub(crate) fn cuda_param_bytes(name: &str) -> usize {
    if name == CUDA_PUSH_NAME {
        CUDA_PUSH_BYTES
    } else {
        CUDA_BUFFER_BYTES
    }
}

/// The bytes of the constant of a kernel of parameters `params`.
pub(crate) fn cuda_params_bytes(params: &[(&str, usize)]) -> usize {
    params
        .iter()
        .map(|&(name, offset)| offset + cuda_param_bytes(name))
        .max()
        .unwrap_or(0)
}
