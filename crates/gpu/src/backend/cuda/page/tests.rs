//! The CUDA page kernels' floor division and fault reporting, against the
//! host model.

use color::SampleDepth;

use super::{Arg, Kernel, test_backend};
use crate::backend::cuda::CudaBackend;
use crate::backend::kernel_status::{
    FAULT_FLOOR_DIV, FAULT_FLOOR_DIV_WRAP, FLOOR_DIV_STEPS, STATUS_BYTES, STATUS_WORDS,
    floor_div_cases, floor_div_fault, join, status_words,
};
use crate::backend::page_device::PageDevice;
use crate::backend::page_device::path_tests::random_page;
use crate::backend::staged::{
    Direction, ensure, host_view, record_download, record_upload, stage_parts,
};
use crate::backend::{BackendError, GpuBackend, Result};
use crate::page::PageCommands;
use crate::page::test_support::Rng;

/// The quotients of a floor division probe, and the operands `(a, b)` of
/// the first division it recorded as a fault.
type FloorDivProbe = (Vec<i64>, Option<(i64, i64)>);

impl CudaBackend {
    /// The device's floor division of each pair `(a, b)` of `pairs` by the
    /// probe kernel `kernel`, with `max_steps` correction steps in each
    /// direction, and the status words of the page.
    fn floor_div_probe_on(
        &self,
        kernel: Kernel,
        pairs: &[(i64, i64)],
        max_steps: u32,
    ) -> Result<(Vec<i64>, [u32; STATUS_WORDS])> {
        /// The low and high words of `v`.
        fn words(v: i64) -> [u32; 2] {
            let v = v.cast_unsigned();
            [
                u32::try_from(v & 0xFFFF_FFFF).expect("32 bits"),
                u32::try_from(v >> 32).expect("32 bits"),
            ]
        }
        let n = u32::try_from(pairs.len()).map_err(BackendError::new)?;
        let operands: Vec<u32> = pairs
            .iter()
            .flat_map(|&(a, b)| words(a).into_iter().chain(words(b)))
            .collect();
        let operands = bytemuck::cast_slice::<u32, u8>(&operands);
        let quotients_len = pairs.len() * 8;
        let mut push = [0u8; 8];
        push[..4].copy_from_slice(&n.to_ne_bytes());
        push[4..].copy_from_slice(&max_steps.to_ne_bytes());
        let (mut input, mut push_slot, mut output, mut status) = (None, None, None, None);
        let input = stage_parts(self, &mut input, &[operands])?;
        let push_buf = stage_parts(self, &mut push_slot, &[&push[..]])?;
        let output = ensure(self, &mut output, quotients_len, Direction::ToHost)?;
        let status = ensure(self, &mut status, STATUS_BYTES, Direction::ToHost)?;
        let mut constant = Vec::new();
        // SAFETY (the recorded copies): the buffers are this call's own, and
        // `run_page` returns only once the page has completed or been
        // waited on.
        self.run_page(|backend| {
            // SAFETY: see the comment on `run_page` above.
            unsafe { record_upload(backend, input, operands.len()) }?;
            // SAFETY: as above.
            unsafe { record_upload(backend, push_buf, push.len()) }?;
            backend.record_zero_buffer(&mut status.device, STATUS_BYTES)?;
            let mut args = [
                ("pairs", Arg::Read(&input.device, 4)),
                ("quotients", Arg::Write(&mut output.device, 4)),
                ("status", Arg::Write(&mut status.device, 4)),
            ];
            backend.launch_page_kernel(
                kernel,
                &push_buf.device,
                &mut args,
                (n.div_ceil(64), 1, 1),
                &mut constant,
            )?;
            // SAFETY: as above.
            unsafe { record_download(backend, output, quotients_len) }?;
            // SAFETY: as above.
            unsafe { record_download(backend, status, STATUS_BYTES) }
        })?;
        // SAFETY: `run_page` returned, so the page that wrote `output` has
        // completed or been waited on.
        let quotients = unsafe { host_view(self, output) }?[..quotients_len]
            .as_chunks::<4>()
            .0
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| join(u32::from_ne_bytes(lo), u32::from_ne_bytes(hi)))
            .collect();
        // SAFETY: as for `output` above.
        let status = unsafe { host_view(self, status) }?
            .first_chunk::<STATUS_BYTES>()
            .ok_or_else(|| BackendError::msg("floor_div_probe: the status buffer is short"))?;
        Ok((quotients, status_words(status)))
    }

    /// [`Self::floor_div_probe_on`] by the probe kernel, with the operands
    /// of the first division it records as a fault.
    fn floor_div_probe(&self, pairs: &[(i64, i64)], max_steps: u32) -> Result<FloorDivProbe> {
        let (quotients, status) =
            self.floor_div_probe_on(Kernel::FloorDivProbe, pairs, max_steps)?;
        Ok((quotients, floor_div_fault(&status)))
    }

    /// [`PageDevice::render_page`] with the floor divisions of its
    /// outlines' raster poisoned as by [`Kernel::PageRasterPathsPoisoned`].
    fn render_page_poisoned(
        &self,
        page: &PageCommands,
        out: &mut [u8],
        stride: usize,
    ) -> Result<()> {
        self.render_page_with(page, out, stride, None, Kernel::PageRasterPathsPoisoned)
    }
}

#[test]
fn cuda_floor_div_matches_the_host_model() {
    let Some(b) = test_backend() else {
        return;
    };
    let cases = floor_div_cases(&mut Rng(0x5eed));
    let (q, fault) = b.floor_div_probe(&cases, FLOOR_DIV_STEPS).unwrap();
    assert_eq!(fault, None);
    for (&(a, d), q) in cases.iter().zip(q) {
        assert_eq!(q, crate::page::path::floor_div(a, d), "{a} / {d}");
    }
}

#[test]
fn cuda_floor_div_reports_an_exhausted_bound() {
    let Some(b) = test_backend() else {
        return;
    };
    // Truncation toward zero leaves r = -1: one correction step is needed.
    let (_, fault) = b.floor_div_probe(&[(-1, 3)], 0).unwrap();
    assert_eq!(fault, Some((-1, 3)));
}

#[test]
fn cuda_floor_div_reports_an_exhausted_upward_bound() {
    let Some(b) = test_backend() else {
        return;
    };
    // Outside the domain: with |a / b| near 2^61 the second estimate
    // divides a remainder of about 2^37, whose float rounding leaves
    // r = 3 123 above the quotient after it, past 16 upward steps.
    let pair = (2_404_050_171_065_969_715, 1);
    let (_, status) = b
        .floor_div_probe_on(Kernel::FloorDivProbe, &[pair], FLOOR_DIV_STEPS)
        .unwrap();
    assert_eq!(status[0], FAULT_FLOOR_DIV);
    assert_eq!(floor_div_fault(&status), Some(pair));
}

#[test]
fn cuda_the_first_faulting_division_writes_the_operands() {
    let Some(b) = test_backend() else {
        return;
    };
    // Every pair leaves r = -1 after the estimates: all fault at once.
    let pairs: Vec<(i64, i64)> = (0..4096)
        .map(|k: i64| {
            let d = 3 + k % 1000;
            (-(k * d + 1), d)
        })
        .collect();
    let (_, fault) = b.floor_div_probe(&pairs, 0).unwrap();
    let fault = fault.expect("a fault");
    assert!(pairs.contains(&fault), "{fault:?} is no single pair");
}

#[test]
fn cuda_a_wrapped_estimate_is_a_fault() {
    let Some(b) = test_backend() else {
        return;
    };
    let poisoned = |pairs: &[(i64, i64)]| {
        b.floor_div_probe_on(Kernel::FloorDivProbePoisoned, pairs, FLOOR_DIV_STEPS)
            .unwrap()
    };
    // The poisoned first estimate makes q * b wrap; the remainder
    // correction then leaves r in [0, b), and only the wrap guard sees the
    // wrong quotient.  Each pair runs alone, so its own fault is the one
    // recorded.
    let mut cases = vec![
        (0, 2),
        (-5, 3),
        (12_345 * (1 << 31) + 7, 1 << 31),
        (1 << 62, (1 << 32) - 1),
    ];
    let drawn = floor_div_cases(&mut Rng(0x0bad));
    cases.extend(drawn.iter().filter(|&&(_, d)| d >= 2).step_by(997).take(64));
    for pair in cases {
        let (q, status) = poisoned(&[pair]);
        assert_ne!(
            q[0],
            crate::page::path::floor_div(pair.0, pair.1),
            "{pair:?}"
        );
        assert_eq!(status[0], FAULT_FLOOR_DIV_WRAP, "{pair:?}");
        assert_eq!(floor_div_fault(&status), Some(pair));
    }
    // Over the whole sweep the poison wrongs every quotient, and the
    // division recorded is one of the batch's.
    let batch: Vec<(i64, i64)> = drawn.into_iter().filter(|&(_, d)| d >= 2).collect();
    let (q, status) = poisoned(&batch);
    for (&(a, d), q) in batch.iter().zip(q) {
        assert_ne!(q, crate::page::path::floor_div(a, d), "{a} / {d}");
    }
    assert_eq!(status[0], FAULT_FLOOR_DIV_WRAP);
    assert!(batch.contains(&floor_div_fault(&status).expect("a fault")));
}

/// A raster whose status words report a fault fails the page with a
/// kernel fault, which retires the device, before any sample reaches
/// `out`; the context stays usable for the unpoisoned raster.
#[test]
fn cuda_a_faulting_raster_leaves_the_page_untouched() {
    let Some(backend) = test_backend() else {
        return;
    };
    let page = random_page(&mut Rng(0xFA17), 37, 21, 30, SampleDepth::Eight);
    let stride = 37 * 3 + 5;
    let mut out = vec![0xA5u8; stride * 21];
    let err = backend
        .render_page_poisoned(&page, &mut out, stride)
        .expect_err("a poisoned raster faults");
    assert!(
        matches!(
            err,
            BackendError::KernelFault {
                kernel: "page_raster_paths_poisoned",
                ..
            }
        ),
        "{err:?}"
    );
    assert!(err.to_string().contains("wrapped"), "{err}");
    assert!(CudaBackend::retires_device(&err));
    assert!(
        out.iter().all(|&s| s == 0xA5),
        "a faulting page wrote a sample"
    );
    backend
        .render_page(&page, &mut out, stride)
        .expect("the unpoisoned raster renders");
}
