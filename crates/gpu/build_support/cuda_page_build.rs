//! Compilation of the Slang-only kernels to PTX for the CUDA page device
//! (`cuda` feature), in two steps: slangc writes CUDA C++ and its
//! reflection, nvcc compiles the CUDA C++ to PTX.  The reflected layout of
//! each kernel's parameters is checked against `kernels/cuda_params.rs`
//! before nvcc runs.
//!
//! nvcc compiles with `-fmad=false` and `-prec-div=true`: no multiply and
//! add is contracted and every division is correctly rounded, the
//! arithmetic the `precise` floating-point operations of
//! `kernels/floor_div.slang` require (slangc does not carry `precise` into
//! CUDA C++).

use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

use super::{
    HostCompiler, SLANG_ONLY_KERNELS, find_slangc, run_nvcc, run_tool, slang_args, slang_source,
};

include!("../kernels/cuda_params.rs");

/// nvcc diagnostics the generated sources raise and that do not apply:
/// 20044, the module constant `SLANG_globalParams` declared `extern`,
/// which whole-program compilation defines in the module (where
/// `cuModuleGetGlobal` finds it); 1444, a deprecated vector type the
/// slangc prelude names in a function no kernel calls.
const NVCC_SUPPRESSED: &str = "20044,1444";

/// Compile every Slang-only kernel to `OUT_DIR/{kernel}.cuda.ptx` for the
/// CUDA architecture `arch`; the intermediate CUDA C++ and reflection are
/// `{kernel}.cu` and `{kernel}.cuda.json`.
pub(super) fn compile_cuda_page_kernels(
    kernels_dir: &Path,
    out_dir: &Path,
    nvcc: &OsStr,
    host: &HostCompiler,
    arch: &str,
) {
    let slangc = find_slangc();
    for &kernel in SLANG_ONLY_KERNELS {
        let out = |ext: &str| out_dir.join(format!("{kernel}.{ext}"));
        let (cu, json, ptx) = (out("cu"), out("cuda.json"), out("cuda.ptx"));
        let source = slang_source(kernel);
        run_tool(
            slang_args(&mut Command::new(&slangc), kernels_dir, kernel, source)
                .args(["-target", "cuda", "-o"])
                .arg(&cu)
                .arg("-reflection-json")
                .arg(&json),
            &format!("{kernel} ({}.slang, CUDA)", source.0),
            "; the cuda feature compiles the page kernels with slangc: install the LunarG \
             Vulkan SDK (it sets VULKAN_SDK), `apt install slang`, or name slangc in SLANGC",
        );
        let text = std::fs::read_to_string(&json)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", json.display()));
        let reflection: Value = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("{}: not JSON: {e}", json.display()));
        check_params(kernel, &reflected_params(kernel, &reflection));
        run_nvcc(
            host.apply(&mut Command::new(nvcc))
                .args([
                    "--ptx",
                    &format!("-arch={arch}"),
                    "-O3",
                    "-fmad=false",
                    "-prec-div=true",
                    "-diag-suppress",
                    NVCC_SUPPRESSED,
                ])
                .arg("-o")
                .arg(&ptx)
                .arg(&cu),
            &format!("{kernel}.cu (arch={arch})"),
            &cu,
        );
    }
}

/// Write empty placeholders for the PTX [`compile_cuda_page_kernels`]
/// writes, for a build without nvcc (`ptx_placeholder`), whose CUDA page
/// device fails to open.
pub(super) fn write_placeholder_page_ptx(out_dir: &Path) {
    for kernel in SLANG_ONLY_KERNELS {
        let ptx = out_dir.join(format!("{kernel}.cuda.ptx"));
        std::fs::write(&ptx, "")
            .unwrap_or_else(|e| panic!("failed to write placeholder {}: {e}", ptx.display()));
    }
}

/// The global parameters of `kernel` in slangc's reflection of its CUDA
/// source, `parameters[i]`, each with its `binding` of kind `uniform`: its
/// name, byte offset and size in `SLANG_globalParams`.
fn reflected_params(kernel: &str, reflection: &Value) -> Vec<(String, usize, usize)> {
    let field = |binding: &Value, key: &str, name: &str| -> usize {
        binding
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or_else(|| panic!("{kernel}: parameter {name} has no {key} in the reflection"))
    };
    reflection["parameters"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .map(|param| {
            let name = param["name"].as_str().unwrap_or("?");
            let binding = &param["binding"];
            assert!(
                binding["kind"] == "uniform",
                "{kernel}: parameter {name} is not a uniform of the module constant: {binding}"
            );
            (
                name.to_owned(),
                field(binding, "offset", name),
                field(binding, "size", name),
            )
        })
        .collect()
}

/// Panic unless `found`, the reflected parameters of `kernel`, are its
/// [`CUDA_PARAMS`] entry: the same names at the same offsets, each of the
/// size its kind takes.
fn check_params(kernel: &str, found: &[(String, usize, usize)]) {
    let expected = CUDA_PARAMS
        .iter()
        .find(|(name, _)| *name == kernel)
        .map_or_else(
            || panic!("{kernel} has no entry in CUDA_PARAMS"),
            |&(_, params)| params,
        );
    assert!(
        expected.iter().any(|&(name, _)| name == CUDA_PUSH_NAME),
        "{kernel}: CUDA_PARAMS lists no {CUDA_PUSH_NAME}"
    );
    let mut want: Vec<(String, usize, usize)> = expected
        .iter()
        .map(|&(name, offset)| (name.to_owned(), offset, cuda_param_bytes(name)))
        .collect();
    let mut got = found.to_vec();
    want.sort();
    got.sort();
    assert!(
        want == got,
        "{kernel}: kernels/cuda_params.rs has {want:?}; slangc's reflection of the CUDA source \
         has {got:?} (name, offset, bytes)"
    );
    assert!(
        cuda_params_bytes(expected) == got.iter().map(|(_, o, s)| o + s).max().unwrap_or(0),
        "{kernel}: the parameters' bytes differ from the reflection's"
    );
}
