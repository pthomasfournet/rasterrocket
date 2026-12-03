//! The colour conversions against Little CMS's `transicc`, sample by
//! sample: every conversion of an ICC source to a working space, of a
//! working space to an RGB or gray output profile, of a press's ink to a
//! proof's display, and of a working space to and from a table-based
//! group space, measured in output levels against `transicc`'s
//! floating-point result on a chart of device values, and reported as the
//! largest and mean difference per profile.  A conversion of matrix/TRC
//! profiles alone, whose model both evaluate exactly, is held within
//! [`MAX_LEVELS_8`] at 8 bits and [`MAX_LEVELS_16`] at 16 bits, but for the
//! perceptual and saturation intents without compensation from a version
//! 4 source, which Little CMS compensates regardless ([`Case::exempt`]).
//! A group-space conversion whose composite matrix the renderer scales by
//! more than `1e-4` to keep neutrals neutral is reported only.  A conversion through a
//! device ↔ PCS table is reported only: two CMMs
//! interpolate a table in different simplices and clip in different
//! places, so they differ between its nodes by more than the bounds.
//!
//! The test profiles are those of `tests/fixtures/icc`, matrix/TRC
//! profiles built here (sRGB, Adobe RGB, a gamma 2.2 gray, ones whose
//! curves lift their black and ones whose paper white is tinted), and the
//! profiles of the directory named by `RR_ACCURACY_ICC_DIR`, if set.
//! `RR_ACCURACY_VERBOSE` prints every case, `RR_ACCURACY_SAMPLES` every
//! sample of an output conversion beyond the bound.
//!
//! An output or group-space conversion between matrix/TRC profiles is also
//! evaluated exactly in `f64` ([`exact_to_device`]); a sample beyond the
//! bound at which the conversion is within it of the exact value and
//! `transicc` is farther is counted as reference-limited, not as a
//! failure: `transicc` inverts tone curves through sampled reverse curves,
//! and reads the working space from a file holding its colorants in
//! s15Fixed16, so it departs from the exact value where a destination
//! curve is steep or flat, mostly near black.
//!
//! Needs `transicc` (Debian/Ubuntu `liblcms2-utils`):
//! `cargo test -p rasterrocket-interp --lib -- pcs::accuracy --include-ignored --nocapture`.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use moxcms::{ColorProfile, DataColorSpace, ToneReprCurve, Xyzd};

use crate::pcs::model::MatrixModel;
use crate::resources::icc_shaper::{eval_trc, mat_inverse};
use crate::{ColourIntent, ColourTarget, RenderingIntent, WorkingSpace};

/// The largest difference accepted at 8 bits, in levels of 255.
const MAX_LEVELS_8: f64 = 1.0;

/// The largest difference accepted at 16 bits, in levels of 65 535.
const MAX_LEVELS_16: f64 = 64.0;

/// `transicc` with `args` on the lines of `input`, its output values.
fn transicc(args: &[&str], input: &str) -> Vec<Vec<f64>> {
    let mut child = Command::new("transicc")
        .arg("-n")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("transicc runs: install liblcms2-utils");
    let mut stdin = child.stdin.take().expect("stdin");
    let out = std::thread::scope(|s| {
        let writer = s.spawn(move || match stdin.write_all(input.as_bytes()) {
            Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => panic!("writes: {e}"),
            _ => {}
        });
        let out = child.wait_with_output().expect("runs");
        writer.join().expect("joins");
        out
    });
    assert!(
        out.status.success(),
        "transicc {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("text")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse().expect("a number"))
                .collect()
        })
        .collect()
}

/// A directory of this run's and test's own under the build's target
/// directory: the tests run in parallel and write profiles of equal names.
fn scratch(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/accuracy")
        .join(format!("{}-{test}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

/// `profile` encoded as version 2, so that Little CMS applies no
/// version 4 perceptual black-point scaling to a conversion into it.
fn v2_bytes(profile: &ColorProfile) -> Vec<u8> {
    let mut bytes = profile.encode().expect("encodes");
    bytes[8] = 2;
    bytes[9] = 0x40;
    bytes
}

/// The working space `space` as a version 2 profile file.
fn working_file(dir: &Path, space: WorkingSpace) -> PathBuf {
    let path = dir.join(format!("working-{space:?}.icc"));
    std::fs::write(&path, v2_bytes(&space.profile())).expect("writes");
    path
}

/// A running maximum and mean of differences.
#[derive(Default, Clone, Copy)]
struct Stats {
    max: f64,
    sum: f64,
    n: usize,
    /// Differences beyond the bound.
    over: usize,
    /// Differences beyond the bound at which the reference is beyond it
    /// of an exact evaluation, and the conversion within it.
    limited: usize,
}

impl Stats {
    fn add(&mut self, d: f64, bound: f64) {
        self.max = self.max.max(d);
        self.sum += d;
        self.n += 1;
        if d > bound {
            self.over += 1;
        }
    }

    /// The sample whose conversion is `ours` and reference `theirs`, in
    /// levels, the exact value `exact` when known.  Where the reference is
    /// farther from the exact value than the conversion and the conversion
    /// is within `bound` of it, a difference beyond the bound is counted as
    /// reference-limited: `transicc` inverts tone curves through sampled
    /// reverse curves and reads the working space from a file holding its
    /// colorants in s15Fixed16.
    fn sample(&mut self, ours: f64, theirs: f64, exact: Option<f64>, bound: f64) {
        let d = (ours - theirs).abs();
        let limited = d > bound
            && exact.is_some_and(|e| {
                (ours - e).abs() <= bound && (theirs - e).abs() > (ours - e).abs()
            });
        if limited {
            self.max = self.max.max(d);
            self.sum += d;
            self.n += 1;
            self.limited += 1;
        } else {
            self.add(d, bound);
        }
    }

    fn merge(&mut self, o: Self) {
        self.max = self.max.max(o.max);
        self.sum += o.sum;
        self.n += o.n;
        self.over += o.over;
        self.limited += o.limited;
    }

    #[expect(clippy::cast_precision_loss, reason = "a sample count")]
    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }
}

/// One conversion case: an intent and compensation.
#[derive(Clone, Copy)]
struct Case {
    intent: RenderingIntent,
    bpc: bool,
}

impl Case {
    const ALL: [Self; 7] = [
        Self::new(RenderingIntent::Perceptual, true),
        Self::new(RenderingIntent::RelativeColorimetric, true),
        Self::new(RenderingIntent::Saturation, true),
        Self::new(RenderingIntent::AbsoluteColorimetric, false),
        Self::new(RenderingIntent::Perceptual, false),
        Self::new(RenderingIntent::RelativeColorimetric, false),
        Self::new(RenderingIntent::Saturation, false),
    ];

    const fn new(intent: RenderingIntent, bpc: bool) -> Self {
        Self { intent, bpc }
    }

    /// The `transicc` arguments of the case.
    fn args(self) -> Vec<String> {
        let code = match self.intent {
            RenderingIntent::Perceptual => 0,
            RenderingIntent::RelativeColorimetric => 1,
            RenderingIntent::Saturation => 2,
            RenderingIntent::AbsoluteColorimetric => 3,
        };
        let mut args = vec![format!("-t{code}")];
        if self.bpc {
            args.push("-b".to_owned());
        }
        args
    }

    /// Perceptual and saturation without compensation from a version 4
    /// source: Little CMS compensates them regardless.
    fn exempt(self, source_v4: bool) -> bool {
        source_v4
            && !self.bpc
            && matches!(
                self.intent,
                RenderingIntent::Perceptual | RenderingIntent::Saturation
            )
    }

    fn label(self) -> String {
        format!(
            "{}{}",
            self.intent.pdf_name(),
            if self.bpc { "+bpc" } else { "" }
        )
    }
}

/// A profile under test: its name, bytes and parsed form.
struct Profile {
    name: String,
    bytes: Vec<u8>,
    parsed: ColorProfile,
}

impl Profile {
    fn new(name: &str, bytes: Vec<u8>) -> Self {
        let parsed = crate::pcs::guard::parse(&bytes).expect("parses");
        Self {
            name: name.to_owned(),
            bytes,
            parsed,
        }
    }

    fn of(name: &str, profile: &ColorProfile) -> Self {
        Self::new(name, profile.encode().expect("encodes"))
    }

    const fn channels(&self) -> usize {
        match self.parsed.color_space {
            DataColorSpace::Gray => 1,
            DataColorSpace::Cmyk => 4,
            _ => 3,
        }
    }

    /// Whether the profile has no device ↔ PCS table.
    const fn is_matrix(&self) -> bool {
        let p = &self.parsed;
        p.lut_a_to_b_perceptual.is_none()
            && p.lut_a_to_b_colorimetric.is_none()
            && p.lut_a_to_b_saturation.is_none()
            && p.lut_b_to_a_perceptual.is_none()
            && p.lut_b_to_a_colorimetric.is_none()
            && p.lut_b_to_a_saturation.is_none()
    }

    fn is_v4(&self) -> bool {
        crate::pcs::black::is_v4(&self.parsed)
    }

    fn file(&self, dir: &Path) -> PathBuf {
        let path = dir.join(format!("{}.icc", self.name));
        std::fs::write(&path, &self.bytes).expect("writes");
        path
    }
}

/// The sRGB curve lifted to `(1 − k) · lin + k`, as a table.
fn lifted_table(k: f64, gamma: f64) -> ToneReprCurve {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a value of [0, 1] scaled to the u16 range"
    )]
    let table = (0..256)
        .map(|i| {
            ((1.0 - k).mul_add((f64::from(i) / 255.0).powf(gamma), k) * 65535.0).round() as u16
        })
        .collect();
    ToneReprCurve::Lut(table)
}

/// The profiles under test.
fn profiles() -> Vec<Profile> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut out: Vec<Profile> = [
        "printer-rgb-v2",
        "printer-rgb-v4",
        "printer-gray-v4",
        "printer-cmyk-v2",
        "printer-cmyk-v4",
    ]
    .iter()
    .map(|n| {
        Profile::new(
            n,
            std::fs::read(root.join(format!("tests/fixtures/icc/{n}.icc"))).expect("reads"),
        )
    })
    .collect();
    for n in ["ProPhoto-v2-micro", "CGATS001Compat-v2-micro"] {
        out.push(Profile::new(
            n,
            std::fs::read(root.join(format!("crates/jpeg2000/assets/{n}.icc"))).expect("reads"),
        ));
    }
    let mut srgb = ColorProfile::new_srgb();
    srgb.cicp = None;
    out.push(Profile::of("srgb", &srgb));
    let mut adobe = ColorProfile::new_adobe_rgb();
    adobe.cicp = None;
    out.push(Profile::of("adobe-rgb", &adobe));
    out.push(Profile::of(
        "gray-2.2",
        &ColorProfile::new_gray_with_gamma(2.2),
    ));
    let mut lifted = adobe.clone();
    lifted.red_trc = Some(lifted_table(0.02, 2.2));
    lifted.green_trc = Some(lifted_table(0.03, 2.2));
    lifted.blue_trc = Some(lifted_table(0.01, 2.2));
    out.push(Profile::of("lifted-rgb", &lifted));
    let mut lifted_gray = ColorProfile::new_gray_with_gamma(1.8);
    lifted_gray.gray_trc = Some(lifted_table(0.04, 1.8));
    out.push(Profile::of("lifted-gray", &lifted_gray));
    let paper = Xyzd {
        x: 0.93,
        y: 0.97,
        z: 0.78,
    };
    let mut paper_rgb = adobe;
    paper_rgb.profile_class = moxcms::ProfileClass::OutputDevice;
    paper_rgb.media_white_point = Some(paper);
    out.push(Profile::of("paper-rgb", &paper_rgb));
    let mut paper_gray = ColorProfile::new_gray_with_gamma(1.8);
    paper_gray.profile_class = moxcms::ProfileClass::OutputDevice;
    paper_gray.media_white_point = Some(paper);
    out.push(Profile::of("paper-gray", &paper_gray));
    if let Ok(dir) = std::env::var("RR_ACCURACY_ICC_DIR") {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .expect("the profile directory")
            .map(|e| e.expect("an entry").path())
            .collect();
        paths.sort();
        for path in paths {
            let bytes = std::fs::read(&path).expect("reads");
            let name = path.file_stem().expect("a name").to_string_lossy();
            out.push(Profile::new(&name, bytes));
        }
    }
    out
}

/// The lattice of `levels` levels along each of `n` components.
fn lattice(n: usize, levels: u32) -> Vec<Vec<f64>> {
    let mut out = vec![Vec::new()];
    for _ in 0..n {
        out = out
            .into_iter()
            .flat_map(|p| {
                (0..levels).map(move |i| {
                    let mut q = p.clone();
                    q.push(f64::from(i) / f64::from(levels - 1));
                    q
                })
            })
            .collect();
    }
    out
}

/// The chart of an `n`-component space: every gray level, a lattice of 17
/// levels of RGB or 7 of CMYK, and a neutral (or K) ramp of 256 steps.
fn chart(n: usize) -> Vec<Vec<f64>> {
    match n {
        1 => lattice(1, 256),
        3 => {
            let mut c = lattice(3, 17);
            c.extend((0..256).map(|i| vec![f64::from(i) / 255.0; 3]));
            c
        }
        _ => {
            let mut c = lattice(4, 7);
            c.extend((0..256).map(|i| vec![0.0, 0.0, 0.0, f64::from(i) / 255.0]));
            c
        }
    }
}

/// The chart quantised to `full` (255 or 65 535).
fn quantised(chart: &[Vec<f64>], full: f64) -> Vec<Vec<f64>> {
    chart
        .iter()
        .map(|p| p.iter().map(|v| (v * full).round() / full).collect())
        .collect()
}

/// `transicc`'s input lines of `chart` for a space of `n` components.
fn input_lines(chart: &[Vec<f64>], n: usize) -> String {
    let scale = if n == 4 { 100.0 } else { 255.0 };
    let mut s = String::new();
    for p in chart {
        let line: Vec<String> = p.iter().map(|v| format!("{:.6}", v * scale)).collect();
        let _ = writeln!(s, "{}", line.join(" "));
    }
    s
}

/// The values of `px` converted from the matrix/TRC `from` to the
/// matrix/TRC `to`, exactly in `f64`: `from`'s model to the PCS, the
/// inverse of `to`'s colorant matrix, and each of its tone curves inverted
/// by bisection.  `None` when either is not a matrix/TRC model.
pub(crate) fn exact_matrix(from: &ColorProfile, to: &ColorProfile, px: &[f64]) -> Option<Vec<f64>> {
    let (from, to) = (MatrixModel::new(from)?, MatrixModel::new(to)?);
    exact_to_device(&to, from.to_pcs(px))
}

/// The device values of the PCS XYZ `xyz` in the matrix/TRC model `to`,
/// exactly in `f64`: the inverse of its colorant matrix (the luminance of
/// a gray model), each tone curve inverted by bisection to the least input
/// reaching the value, clipped to `[0, 1]`.
pub(crate) fn exact_to_device(to: &MatrixModel, xyz: [f64; 3]) -> Option<Vec<f64>> {
    let target: Vec<f64> = match to.colorants() {
        Some(d) => mat_inverse(d)?
            .map(|row| row[2].mul_add(xyz[2], row[0].mul_add(xyz[0], row[1] * xyz[1])))
            .to_vec(),
        None => vec![xyz[1]],
    };
    to.curves()
        .iter()
        .zip(target)
        .map(|(curve, y)| {
            let f = |x: f64| eval_trc(curve, x);
            if y <= f(0.0)? {
                return Some(0.0);
            }
            if y >= f(1.0)? {
                return Some(1.0);
            }
            let (mut lo, mut hi) = (0.0f64, 1.0f64);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                if f(mid)? < y {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            Some(hi)
        })
        .collect()
}

/// The rows of a report, and the asserted cases beyond their bound.
#[derive(Default)]
struct Report {
    rows: Vec<String>,
    failures: Vec<String>,
}

impl Report {
    fn record(&mut self, what: &str, depth: u8, stats: Stats, reported: bool) {
        let row = format!(
            "| {what} | {depth} | {:.3} | {:.4} | {} | {}{} |",
            stats.max,
            stats.mean(),
            stats.over,
            stats.limited,
            if reported { " (reported)" } else { "" }
        );
        if std::env::var_os("RR_ACCURACY_VERBOSE").is_some() {
            eprintln!("{row}");
        }
        if !reported && stats.over > 0 {
            self.failures.push(row.clone());
        }
        self.rows.push(row);
    }

    fn finish(self, title: &str, summary: &[(String, Stats, Stats)]) {
        eprintln!("\n{title}: max / mean difference in levels (8-bit of 255, 16-bit of 65 535)");
        eprintln!("| profile | max 8 | mean 8 | max 16 | mean 16 | reference-limited 8 / 16 |");
        eprintln!("|---|---|---|---|---|---|");
        for (name, s8, s16) in summary {
            eprintln!(
                "| {name} | {:.3} | {:.4} | {:.2} | {:.3} | {} / {} |",
                s8.max,
                s8.mean(),
                s16.max,
                s16.mean(),
                s8.limited,
                s16.limited
            );
        }
        assert!(
            self.failures.is_empty(),
            "{title}: beyond the bound:\n{}",
            self.failures.join("\n")
        );
    }
}

/// The ICC source conversions: each profile's device values to each
/// working space under every case, at both depths.
#[test]
#[ignore = "needs transicc (liblcms2-utils)"]
fn source_conversions_agree_with_little_cms() {
    let dir = scratch("source");
    let doc = crate::test_helpers::make_doc_with_stream(b"", "");
    let mut report = Report::default();
    let mut summary = Vec::new();
    for profile in profiles() {
        let n = profile.channels();
        let path = profile.file(&dir);
        let (mut all8, mut all16) = (Stats::default(), Stats::default());
        for space in WorkingSpace::ALL {
            let dest = working_file(&dir, space);
            for case in Case::ALL {
                let target = ColourTarget::new(ColourIntent::new(case.intent, case.bpc), space);
                let n8 = u8::try_from(n).expect("n");
                let Some(conv) = crate::resources::colorspace::icc::IccConversion::compile(
                    &profile.bytes,
                    n8,
                    target,
                ) else {
                    report.failures.push(format!(
                        "{} {space:?} {}: no conversion",
                        profile.name,
                        case.label()
                    ));
                    continue;
                };
                let exempt = case.exempt(profile.is_v4());
                // The identity of a profile equal to the working space at 8
                // bits is the device space's conversion, not the profile's.
                let reported = exempt || !profile.is_matrix() || conv.is_device_equivalent();
                for depth in [8u8, 16] {
                    let full = if depth == 8 { 255.0 } else { 65535.0 };
                    let chart = quantised(&chart(n), full);
                    let mut args = vec![
                        format!("-i{}", path.display()),
                        format!("-o{}", dest.display()),
                    ];
                    args.extend(case.args());
                    let args: Vec<&str> = args.iter().map(String::as_str).collect();
                    let theirs = transicc(&args, &input_lines(&chart, n));
                    let mut stats = Stats::default();
                    let bound = if depth == 8 {
                        MAX_LEVELS_8
                    } else {
                        MAX_LEVELS_16
                    };
                    for (p, t) in chart.iter().zip(&theirs) {
                        let ours: [f64; 3] = if depth == 8 {
                            conv.convert::<u8>(&doc, p)
                                .expect("converts")
                                .map(f64::from)
                        } else {
                            conv.convert::<u16>(&doc, p)
                                .expect("converts")
                                .map(f64::from)
                        };
                        for (o, t) in ours.iter().zip(t) {
                            let t = (t / 255.0).clamp(0.0, 1.0) * full;
                            stats.add((o - t).abs(), bound);
                        }
                    }
                    let what = format!("{} {space:?} {}", profile.name, case.label());
                    report.record(&what, depth, stats, reported);
                    if !exempt {
                        if depth == 8 {
                            all8.merge(stats);
                        } else {
                            all16.merge(stats);
                        }
                    }
                }
            }
        }
        summary.push((profile.name, all8, all16));
    }
    report.finish("ICC sources to the working spaces", &summary);
}

/// The 16-bit values of a chart.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a value of [0, 1] scaled to the u16 range"
)]
fn levels16(chart: &[Vec<f64>]) -> Vec<u16> {
    chart
        .iter()
        .flat_map(|p| p.iter().map(|v| (v * 65535.0).round() as u16))
        .collect()
}

/// The conversions of each working space to each RGB or gray output
/// profile under every case, at both depths.
#[test]
#[ignore = "needs transicc (liblcms2-utils)"]
fn output_conversions_agree_with_little_cms() {
    let dir = scratch("output");
    let mut report = Report::default();
    let mut summary = Vec::new();
    for profile in profiles().into_iter().filter(|p| p.channels() != 4) {
        let Ok(output) = crate::OutputProfile::from_bytes(profile.bytes.clone()) else {
            continue;
        };
        let channels = profile.channels();
        let path = profile.file(&dir);
        let (mut all8, mut all16) = (Stats::default(), Stats::default());
        for space in WorkingSpace::ALL {
            let source = working_file(&dir, space);
            for case in Case::ALL {
                for depth in [8u8, 16] {
                    let full = if depth == 8 { 255.0 } else { 65535.0 };
                    let chart = quantised(&chart(3), full);
                    let src = levels16(&chart);
                    let mut dst = vec![0u16; chart.len() * channels];
                    if let Err(e) = output.convert16(space, (case.intent, case.bpc), &src, &mut dst)
                    {
                        report.failures.push(format!(
                            "{} {space:?} {}: {e}",
                            profile.name,
                            case.label()
                        ));
                        break;
                    }
                    let mut args = vec![
                        format!("-i{}", source.display()),
                        format!("-o{}", path.display()),
                    ];
                    args.extend(case.args());
                    let args: Vec<&str> = args.iter().map(String::as_str).collect();
                    let theirs = transicc(&args, &input_lines(&chart, 3));
                    let mut stats = Stats::default();
                    let bound = if depth == 8 {
                        MAX_LEVELS_8
                    } else {
                        MAX_LEVELS_16
                    };
                    for ((ours, t), px) in dst.chunks_exact(channels).zip(&theirs).zip(&chart) {
                        let exact =
                            output.reference(space, (case.intent, case.bpc), [px[0], px[1], px[2]]);
                        for (c, (&o, t)) in ours.iter().zip(t).enumerate() {
                            let o = if depth == 8 {
                                (f64::from(o) / 257.0).round()
                            } else {
                                f64::from(o)
                            };
                            let t = (t / 255.0).clamp(0.0, 1.0) * full;
                            let d = (o - t).abs();
                            if d > bound && std::env::var_os("RR_ACCURACY_SAMPLES").is_some() {
                                eprintln!(
                                    "{} {space:?} {} {depth}: {px:?} -> {ours:?}, transicc {t}, \
                                     exact {exact:?}",
                                    profile.name,
                                    case.label()
                                );
                            }
                            stats.sample(o, t, exact.as_ref().map(|e| e[c] * full), bound);
                        }
                    }
                    let what = format!("{} {space:?} {}", profile.name, case.label());
                    report.record(&what, depth, stats, !profile.is_matrix());
                    if depth == 8 {
                        all8.merge(stats);
                    } else {
                        all16.merge(stats);
                    }
                }
            }
        }
        summary.push((profile.name, all8, all16));
    }
    report.finish("working spaces to output profiles", &summary);
}

/// The soft proof of each CMYK press on the working space and on each RGB
/// or gray display, relative and absolute: the proof's table at 16 bits,
/// and narrowed to 8, against `transicc` from the press to the display
/// without compensation.
#[test]
#[ignore = "needs transicc (liblcms2-utils)"]
fn proofs_agree_with_little_cms() {
    use crate::ProofIntent;
    let dir = scratch("proof");
    let mut report = Report::default();
    let mut summary = Vec::new();
    let all = profiles();
    let mut srgb = ColorProfile::new_srgb();
    srgb.cicp = None;
    let working = Profile::new("working-srgb", v2_bytes(&srgb));
    let mut displays: Vec<&Profile> = all.iter().filter(|p| p.channels() != 4).collect();
    displays.push(&working);
    let chart = quantised(&chart(4), 65535.0);
    let ink = levels16(&chart);
    for press in all.iter().filter(|p| p.channels() == 4) {
        let press_path = press.file(&dir);
        let Ok(press_profile) = crate::OutputProfile::from_bytes(press.bytes.clone()) else {
            continue;
        };
        let press_profile = std::sync::Arc::new(press_profile);
        for display in &displays {
            let display_profile = if display.name == "working-srgb" {
                None
            } else {
                match crate::OutputProfile::from_bytes(display.bytes.clone()) {
                    Ok(p) => Some(std::sync::Arc::new(p)),
                    Err(_) => continue,
                }
            };
            let channels = display.channels();
            let proof =
                crate::SoftProof::new(std::sync::Arc::clone(&press_profile), display_profile)
                    .expect("a proof");
            let display_path = display.file(&dir);
            let (mut s8, mut s16) = (Stats::default(), Stats::default());
            for (intent, code) in [
                (ProofIntent::RelativeColorimetric, "-t1"),
                (ProofIntent::AbsoluteColorimetric, "-t3"),
            ] {
                let mut dst = vec![0u16; chart.len() * channels];
                if let Err(e) = proof.convert16(intent, &ink, &mut dst) {
                    report.failures.push(format!(
                        "{} on {} {intent:?}: {e}",
                        press.name, display.name
                    ));
                    continue;
                }
                let args = [
                    format!("-i{}", press_path.display()),
                    format!("-o{}", display_path.display()),
                    code.to_owned(),
                ];
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                let theirs = transicc(&args, &input_lines(&chart, 4));
                let (mut case8, mut case16) = (Stats::default(), Stats::default());
                for (ours, t) in dst.chunks_exact(channels).zip(&theirs) {
                    for (&o, t) in ours.iter().zip(t) {
                        let t = t.clamp(0.0, 255.0);
                        case16.add(t.mul_add(-257.0, f64::from(o)).abs(), MAX_LEVELS_16);
                        case8.add(((f64::from(o) / 257.0).round() - t).abs(), MAX_LEVELS_8);
                    }
                }
                let what = format!("{} on {} {intent:?}", press.name, display.name);
                // The press converts through its tables.
                report.record(&what, 8, case8, true);
                report.record(&what, 16, case16, true);
                s8.merge(case8);
                s16.merge(case16);
            }
            summary.push((format!("{} on {}", press.name, display.name), s8, s16));
        }
    }
    report.finish("soft proofs", &summary);
}

/// The conversions of each RGB profile as a transparency group's space:
/// into it from each working space and out of it, under relative
/// colorimetry, at 16 bits and narrowed to 8.
#[test]
#[ignore = "needs transicc (liblcms2-utils)"]
fn group_spaces_agree_with_little_cms() {
    let dir = scratch("group");
    let mut report = Report::default();
    let mut summary = Vec::new();
    let chart = quantised(&chart(3), 65535.0);
    let px: Vec<[u16; 3]> = levels16(&chart).as_chunks::<3>().0.to_vec();
    for profile in profiles().into_iter().filter(|p| p.channels() == 3) {
        let path = profile.file(&dir);
        let (mut s8, mut s16) = (Stats::default(), Stats::default());
        for space in WorkingSpace::ALL {
            let working = working_file(&dir, space);
            let maps = crate::separation::group_rgb::profile_maps(&profile.parsed, space);
            let Ok((into, out)) = maps else {
                report
                    .failures
                    .push(format!("{} {space:?}: no group conversion", profile.name));
                continue;
            };
            let space_profile = space.profile();
            let directions = [
                (
                    "into",
                    &into,
                    &working,
                    &path,
                    &space_profile,
                    &profile.parsed,
                ),
                (
                    "out of",
                    &out,
                    &path,
                    &working,
                    &profile.parsed,
                    &space_profile,
                ),
            ];
            for (name, f, from, to, from_profile, to_profile) in directions {
                let args = [
                    format!("-i{}", from.display()),
                    format!("-o{}", to.display()),
                    "-t1".to_owned(),
                ];
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                let theirs = transicc(&args, &input_lines(&chart, 3));
                let (mut case8, mut case16) = (Stats::default(), Stats::default());
                for ((p, t), unit) in px.iter().zip(&theirs).zip(&chart) {
                    let exact = exact_matrix(from_profile, to_profile, unit);
                    for (c, (&o, t)) in f(*p).iter().zip(t).enumerate() {
                        let t = t.clamp(0.0, 255.0);
                        let e = exact.as_ref().map(|e| e[c]);
                        if (t.mul_add(-257.0, f64::from(o))).abs() > MAX_LEVELS_16
                            && std::env::var_os("RR_ACCURACY_SAMPLES").is_some()
                        {
                            eprintln!(
                                "{} {name} {space:?}: {unit:?} -> {o}, transicc {}, exact {e:?}",
                                profile.name,
                                t * 257.0
                            );
                        }
                        case16.sample(
                            f64::from(o),
                            t * 257.0,
                            e.map(|e| e * 65535.0),
                            MAX_LEVELS_16,
                        );
                        case8.sample(
                            (f64::from(o) / 257.0).round(),
                            t,
                            e.map(|e| e * 255.0),
                            MAX_LEVELS_8,
                        );
                    }
                }
                let what = format!("{} {name} {space:?}", profile.name);
                // A composite whose rows sum to 1 within tolerance is scaled
                // to sum to 1 exactly, keeping neutrals neutral: a departure
                // from the profile's colorants by design, reported only where
                // it exceeds the s15Fixed16 rounding of the colorants.
                let colorants = crate::pcs::model::colorant_matrix(&profile.parsed);
                let raw = crate::resources::icc_shaper::mat_mul(&space.pcs_to_linear(), &colorants);
                let normalised = crate::working_space::composite(space, &colorants)
                    .iter()
                    .flatten()
                    .zip(raw.iter().flatten())
                    .any(|(a, b)| (a - b).abs() > 1e-4);
                let reported = !profile.is_matrix() || normalised;
                report.record(&what, 8, case8, reported);
                report.record(&what, 16, case16, reported);
                s8.merge(case8);
                s16.merge(case16);
            }
        }
        summary.push((profile.name, s8, s16));
    }
    report.finish("group spaces", &summary);
}
