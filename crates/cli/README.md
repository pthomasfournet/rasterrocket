# rasterrocket-cli (`rrocket`)

The command-line renderer: PDF pages, and comic archives (`.cbz`, `.cb7`,
`.cbt`, `.cbr`), to PPM, PGM, PBM, PNG, JPEG or TIFF files, to one PDF of page
images with the document's outline (`--pdf`, Flate or `--pdf-jpeg` pages,
`--pdf-title`, `--pdf-producer`, `--no-outline`; the same bytes from run to run
at any thread count), to one fax document
(`--fax`, sent with `--fax-to`), or to a printer (`--print`: CUPS on Linux and macOS, GDI on Windows), with
flags for resolution, page range, scaling and output format. Pages render at 8 or 16 bits per sample (`--depth`),
as CMYK TIFF or JPEG (`--cmyk`, `--jpegcmyk`), and through an output ICC
profile (`--output-profile`, `--intent`, `--bpc`) that is embedded in the
files. A page larger than memory renders and is written in bands
(`--band-mib`), within a page budget (`--max-page-mib`).

```bash
cargo build --release -p rasterrocket-cli            # CPU only
target/release/rrocket -r 300 --gray --png document.pdf ./out
```

A bare output prefix such as `out` writes to a temporary RAM directory (under
`/dev/shm`, where the system has one) that is removed when `rrocket` exits or
is interrupted, and spills to disk when memory or the RAM file system runs
low; use a path (`./out`) or `--no-ram` to keep the
files; a `--fax` document and a `--pdf` file are always written to disk, where
they are named, and `--print` writes no files.

GPU features are passed by name and forwarded to the library
(`--features "nvjpeg2k,gpu-icc,cache"`, `--features vulkan`, and on Windows `--features d3d12`). The default
`av1-asm` feature builds the AV1 decoder's assembly kernels for AVIF comic
pages, which on x86 needs `nasm` on `PATH`. The default
`bundled-fonts` feature compiles in Noto fallback faces for Greek, Cyrillic,
Hebrew, Arabic, Devanagari, Thai, Bengali, Tamil, Armenian, Georgian,
Ethiopic and symbols (~0.75 MB). `--no-default-features` omits both;
`--no-default-features --features bundled-fonts` drops the assembly kernels
alone. Every flag, the
size limits and the exit codes are in the
[CLI reference](../../docs/cli-reference.md). Build from this repository;
the crates.io release (1.0.1) is abandoned.
