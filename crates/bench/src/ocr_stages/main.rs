//! Per-stage timing of the OCR output path: one page rendered for gray
//! output, reduced to gray when it was rendered as RGB, and encoded as PGM
//! and as gray PNG, each stage timed on its own, on the calling thread.
//!
//! Usage: `ocr_stages [--dpi D] [--reps N] [--case text|scan|all]
//! [--until open|render|gray|pgm|png]` (defaults 300, 15, `all`, `png`).
//!
//! The pages are synthetic and built in memory, so the benchmark needs no
//! corpus:
//!
//! - `text`: a US-Letter page set like a court opinion: a caption, 44 lines
//!   of 12 pt Times-Roman body text and eight lines of 10 pt footnotes, on
//!   one-inch margins.
//! - `scan`: the `text` page rendered at 300 dpi, reduced to gray, given a
//!   deterministic grain and stored as one 2550 × 3300 baseline gray JPEG
//!   that fills the page, so that at 300 dpi each image sample lands on one
//!   device pixel.
//!
//! Each line of output is `case<TAB>stage<TAB>median_ms<TAB>min_ms`; the
//! first rep of every case is a warm-up and is not counted.  Run under
//! `taskset -c N` for a single pinned core.  `--until S` ends each rep
//! after stage `S` (`open` after the document is opened), so that with
//! `--reps 1` the instructions `perf stat -e instructions:u` counts for
//! successive stages differ by the instructions of each stage.

use std::fmt::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use pdf_raster::{
    BackendPolicy, FinishedCanvas, RENDER_STACK_BYTES, RenderParams, SessionConfig,
    open_session_from_bytes, render_page_canvas, render_page_rgb, rgb_into_gray,
};

/// Parsed command line.
struct Args {
    dpi: f64,
    reps: usize,
    cases: Vec<Case>,
    /// The stages each rep runs: 0 opens the document only, 1 renders, 2
    /// reduces to gray, 3 writes PGM, 4 writes PNG.
    until: u8,
}

/// The names of `--until`, by the number of stages they run.
const UNTIL: [&str; 5] = ["open", "render", "gray", "pgm", "png"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Text,
    Scan,
}

impl Case {
    const fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Scan => "scan",
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        dpi: 300.0,
        reps: 15,
        cases: vec![Case::Text, Case::Scan],
        until: 4,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag}: missing value"));
        match flag.as_str() {
            "--dpi" => {
                args.dpi = value()?
                    .parse()
                    .ok()
                    .filter(|d: &f64| d.is_finite() && *d > 0.0)
                    .ok_or("--dpi: a positive number")?;
            }
            "--reps" => {
                args.reps = value()?
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--reps: a positive integer")?;
            }
            "--case" => {
                args.cases = match value()?.as_str() {
                    "text" => vec![Case::Text],
                    "scan" => vec![Case::Scan],
                    "all" => vec![Case::Text, Case::Scan],
                    other => return Err(format!("--case: unknown case {other:?}")),
                };
            }
            "--until" => {
                let v = value()?;
                args.until = UNTIL
                    .iter()
                    .position(|&s| s == v)
                    .and_then(|i| u8::try_from(i).ok())
                    .ok_or_else(|| format!("--until: unknown stage {v:?}"))?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(args)
}

/// A one-page PDF of `content` on a US-Letter media box with the resources
/// `resources`; `extra` objects are numbered from 5.
fn one_page(content: &[u8], resources: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << {resources} >> /Contents 4 0 R >>"
        )
        .into_bytes(),
        stream("", content),
    ];
    objects.extend(extra.iter().cloned());
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n", i + 1).bytes());
        out.extend(body);
        out.extend(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .bytes(),
    );
    out
}

/// A stream object with the dictionary entries `dict` and the data `data`.
fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend(data);
    out.extend(b"\nendstream");
    out
}

/// Words the body text is drawn from.
const WORDS: &[&str] = &[
    "the",
    "court",
    "of",
    "appeals",
    "held",
    "that",
    "petitioner",
    "respondent",
    "statute",
    "district",
    "judgment",
    "reversed",
    "and",
    "remanded",
    "for",
    "further",
    "proceedings",
    "consistent",
    "with",
    "this",
    "opinion",
    "under",
    "section",
    "amendment",
    "jurisdiction",
    "federal",
    "claim",
    "review",
    "question",
    "whether",
    "evidence",
    "a",
    "in",
    "is",
    "not",
    "Congress",
    "intended",
    "plain",
    "text",
    "precedent",
    "see",
    "id.",
    "at",
    "U.S.",
    "v.",
];

/// A line of about `chars` characters of words chosen by the generator `seed`.
fn line(seed: &mut u32, chars: usize) -> String {
    let mut out = String::new();
    while out.len() < chars {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(WORDS[*seed as usize % WORDS.len()]);
    }
    out
}

/// The `text` case: a caption, 44 lines of 12 pt body and eight lines of
/// 10 pt footnotes in Times-Roman.
fn text_pdf() -> Vec<u8> {
    let mut seed = 0x2545_f491;
    let mut ops =
        String::from("BT /F2 12 Tf 200 740 Td (SUPREME COURT OF THE UNITED STATES) Tj ET\n");
    for i in 0..44 {
        let y = 712 - i * 14;
        let _ = writeln!(
            ops,
            "BT /F1 12 Tf 72 {y} Td ({}) Tj ET",
            line(&mut seed, 88)
        );
    }
    for i in 0..8 {
        let y = 90 - i * 11;
        let _ = writeln!(
            ops,
            "BT /F1 10 Tf 72 {y} Td ({}) Tj ET",
            line(&mut seed, 108)
        );
    }
    one_page(
        ops.as_bytes(),
        "/Font << /F1 5 0 R /F2 6 0 R >>",
        &[
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>".to_vec(),
        ],
    )
}

/// The `scan` case: the `text` page at 300 dpi with grain, as one gray JPEG
/// filling the page.
fn scan_pdf(session_config: &SessionConfig) -> Result<Vec<u8>, String> {
    let session =
        open_session_from_bytes(text_pdf(), session_config).map_err(|e| format!("text: {e}"))?;
    let rgb = render_page_rgb(&session, 1, 300.0 / 72.0).map_err(|e| format!("text: {e}"))?;
    let mut gray = rgb_into_gray(rgb);
    let mut seed = 0x9e37_79b9_u32;
    for px in gray.data_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let grain = i16::from(seed.to_le_bytes()[0] % 17) - 8;
        *px = u8::try_from((i16::from(*px) + grain).clamp(0, 255)).unwrap_or(0);
    }
    let (w, h) = (gray.width, gray.height);
    let jpeg = encode::jpeg_gray(&gray, 75).map_err(|e| format!("jpeg: {e}"))?;
    Ok(one_page(
        b"q 612 0 0 792 0 0 cm /Im1 Do Q",
        "/XObject << /Im1 5 0 R >>",
        &[stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {w} /Height {h} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode"
            ),
            &jpeg,
        )],
    ))
}

/// Milliseconds since `start`.
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// The stages of one rep, in milliseconds.
#[derive(Default, Clone, Copy)]
struct Times {
    render: f64,
    gray: f64,
    pgm: f64,
    png: f64,
}

fn rep(pdf: &[u8], dpi: f64, config: &SessionConfig, until: u8) -> Result<Times, String> {
    let session =
        open_session_from_bytes(pdf.to_vec(), config).map_err(|e| format!("open: {e}"))?;
    let mut times = Times::default();
    if until < 1 {
        return Ok(times);
    }
    let t = Instant::now();
    let params = RenderParams::new(dpi / 72.0).with_gray();
    let page = render_page_canvas(&session, 1, &params).map_err(|e| format!("render: {e}"))?;
    times.render = ms(t);
    if until < 2 {
        return Ok(times);
    }
    let t = Instant::now();
    let gray = match page {
        FinishedCanvas::Gray8(gray) => gray,
        FinishedCanvas::Rgb8(rgb) => rgb_into_gray(rgb),
        _ => return Err("render: a page of 8-bit gray or RGB".to_owned()),
    };
    times.gray = ms(t);
    if until < 3 {
        return Ok(times);
    }
    let mut out = Vec::with_capacity(gray.data().len() + 64);
    let t = Instant::now();
    encode::write_pgm(&gray, &mut out).map_err(|e| format!("pgm: {e}"))?;
    times.pgm = ms(t);
    if until < 4 {
        return Ok(times);
    }
    out.clear();
    let t = Instant::now();
    encode::write_png(&gray, Some((dpi, dpi)), &mut out, None).map_err(|e| format!("png: {e}"))?;
    times.png = ms(t);
    std::hint::black_box(&out);
    Ok(times)
}

/// A stage's name and its time in a rep.
type Stage = (&'static str, fn(&Times) -> f64);

/// The median and the minimum of `values`.
fn summary(mut values: Vec<f64>) -> (f64, f64) {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let median = if n % 2 == 1 {
        values[n / 2]
    } else {
        f64::midpoint(values[n / 2 - 1], values[n / 2])
    };
    (median, values[0])
}

fn run(args: &Args) -> Result<(), String> {
    let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    for &case in &args.cases {
        let pdf = match case {
            Case::Text => text_pdf(),
            Case::Scan => scan_pdf(&config)?,
        };
        // A warm-up rep, not counted, unless a single rep is asked for.
        if args.reps > 1 {
            rep(&pdf, args.dpi, &config, args.until)?;
        }
        let reps = (0..args.reps)
            .map(|_| rep(&pdf, args.dpi, &config, args.until))
            .collect::<Result<Vec<_>, _>>()?;
        let stages: [Stage; 5] = [
            ("render", |t| t.render),
            ("gray", |t| t.gray),
            ("pgm", |t| t.pgm),
            ("png_gray", |t| t.png),
            ("total_pgm", |t| t.render + t.gray + t.pgm),
        ];
        for (stage, get) in stages {
            let (median, min) = summary(reps.iter().map(get).collect());
            println!("{}\t{stage}\t{median:.3}\t{min:.3}", case.name());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("ocr_stages: {e}");
            return ExitCode::from(2);
        }
    };
    let worker = std::thread::Builder::new()
        .stack_size(RENDER_STACK_BYTES)
        .spawn(move || run(&args));
    match worker.map(std::thread::JoinHandle::join) {
        Ok(Ok(Ok(()))) => ExitCode::SUCCESS,
        Ok(Ok(Err(e))) => {
            eprintln!("ocr_stages: {e}");
            ExitCode::FAILURE
        }
        Ok(Err(_)) | Err(_) => {
            eprintln!("ocr_stages: the render thread failed");
            ExitCode::FAILURE
        }
    }
}
