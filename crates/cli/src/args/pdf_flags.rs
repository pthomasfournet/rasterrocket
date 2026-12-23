//! The `--pdf` flags: what they exclude, and what they resolve to.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use encode::{PdfCompression, PdfInfo};

use super::{Args, DepthArg, DitherArg};

/// Why `--pdf` refuses a flag or an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PdfRefusal {
    /// Another destination of the pages.
    Exclusive,
    /// A comic archive, whose pages have no page size.
    Comic,
    /// Bilevel pages, which the document does not hold.
    Bilevel,
    /// A property of page files, or of pages that are not opaque RGB or
    /// gray images measured by their resolution.
    Output,
}

impl Args {
    /// Whether the pages are written as one PDF of page images: `--pdf`.
    pub(crate) const fn pdf_output(&self) -> bool {
        self.pdf
    }

    /// Whether the pages are appended in page order to one document, a
    /// print job or the `--pdf` file, and no page is a file of its own.
    pub(crate) const fn spooling(&self) -> bool {
        self.printing() || self.pdf
    }

    /// How the page images of the `--pdf` file are compressed: JPEG under
    /// `--pdf-jpeg`, else Flate.
    pub(crate) fn pdf_compression(&self) -> PdfCompression {
        self.pdf_jpeg
            .map_or(PdfCompression::Flate, |quality| PdfCompression::Jpeg {
                quality,
            })
    }

    /// The information of the `--pdf` file: `--pdf-title` and
    /// `--pdf-producer`, each absent unless given.
    pub(crate) fn pdf_info(&self) -> PdfInfo {
        PdfInfo {
            title: self.pdf_title.clone(),
            producer: self.pdf_producer.clone(),
        }
    }

    /// Whether the `--pdf` file takes the document's outline.
    pub(crate) const fn pdf_outline(&self) -> bool {
        !self.no_outline
    }

    /// Whether every page of the `--pdf` file is a whole page of the
    /// source, and so takes its size: no page area and no stage that
    /// reshapes a page.
    pub(crate) const fn pdf_whole_pages(&self) -> bool {
        self.pdf && !self.reshapes_pages() && !self.dewarp
    }

    /// The path of the `--pdf` file: the output name, with `.pdf` appended
    /// unless its extension is `pdf` in either case.
    pub(crate) fn pdf_path(&self) -> PathBuf {
        let given = Path::new(self.prefix());
        if given
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
        {
            return given.to_path_buf();
        }
        let mut path = OsString::from(self.prefix());
        path.push(".pdf");
        PathBuf::from(path)
    }

    /// Whether the output name ends in a file name: not in a path
    /// separator, nor in `.` or `..`.
    fn pdf_output_names_a_file(&self) -> bool {
        let bytes = self.prefix().as_encoded_bytes();
        // A separator is an ASCII byte, and no byte of a longer character
        // equals one.
        let last = bytes
            .rsplit(|&b| std::path::is_separator(char::from(b)))
            .next()
            .unwrap_or_default();
        !matches!(last, b"" | b"." | b"..")
    }

    /// What `--pdf` refuses, in the order checked: whether each is given,
    /// its name as the refusal and the help of `--pdf` word it, and the
    /// refusal it gets.
    pub(super) fn pdf_refusals(&self) -> [(bool, &'static str, PdfRefusal); 18] {
        use PdfRefusal::{Bilevel, Comic, Exclusive, Output};
        [
            (self.printing(), "--print", Exclusive),
            (self.faxing(), "--fax", Exclusive),
            (self.is_comic_input(), "comic input", Comic),
            (self.mono, "--mono", Bilevel),
            (self.dither != DitherArg::None, "--dither", Bilevel),
            (self.png, "--png", Output),
            (self.jpeg, "--jpeg", Output),
            (self.jpegcmyk, "--jpegcmyk", Output),
            (self.tiff, "--tiff", Output),
            (self.cmyk, "--cmyk", Output),
            (self.transparent, "--transparent", Output),
            (self.single_file, "--singlefile", Output),
            (
                self.ram || self.ram_path.is_some(),
                "--ram / --ram-path",
                Output,
            ),
            (self.separator != '-', "--sep", Output),
            (self.force_num_digits.is_some(), "--forcenum", Output),
            (self.scale_to.is_some(), "--scale-to", Output),
            (self.scale_to_x.is_some(), "--scale-to-x", Output),
            (self.scale_to_y.is_some(), "--scale-to-y", Output),
        ]
    }

    /// Refuse the flags and input `--pdf` excludes, and the flags that
    /// apply to its file without it.
    pub(super) fn validate_pdf_flags(&self) -> Result<(), String> {
        if !self.pdf {
            let own = [
                (self.pdf_jpeg.is_some(), "--pdf-jpeg"),
                (self.pdf_title.is_some(), "--pdf-title"),
                (self.pdf_producer.is_some(), "--pdf-producer"),
                (self.no_outline, "--no-outline"),
            ];
            return match own.iter().find(|(set, _)| *set) {
                Some((_, flag)) => Err(format!("{flag} applies to --pdf output only")),
                None => Ok(()),
            };
        }
        match self.pdf_refusals().iter().find(|(set, ..)| *set) {
            Some((_, flag, PdfRefusal::Exclusive)) => {
                return Err(format!("--pdf and {flag} are mutually exclusive"));
            }
            Some((_, _, PdfRefusal::Comic)) => {
                return Err(
                    "--pdf renders PDF input; a comic archive's pages have no page size".to_owned(),
                );
            }
            Some((_, flag, PdfRefusal::Bilevel)) => {
                return Err(format!(
                    "--pdf holds colour or gray page images; drop {flag} (--gray writes gray \
                     pages)"
                ));
            }
            Some((_, flag, PdfRefusal::Output)) => {
                return Err(format!(
                    "--pdf writes one file of opaque RGB or gray page images measured by their \
                     resolution; drop {flag}"
                ));
            }
            None => {}
        }
        if !self.pdf_output_names_a_file() {
            return Err(format!(
                "--pdf needs a file name: the output {} names a directory; add the name of the \
                 PDF to it",
                Path::new(self.prefix()).display()
            ));
        }
        if self.pdf_jpeg.is_some() && self.depth == DepthArg::Sixteen {
            return Err(
                "--depth 16 is refused with --pdf-jpeg: a JPEG page image is 8-bit; drop \
                 --pdf-jpeg for 16-bit pages"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser as _;
    use encode::{PdfCompression, PdfInfo};

    use crate::args::{Args, Config, args_with};

    /// What `flags` before `in.pdf out` are refused with.
    fn refusal(flags: &[&str]) -> String {
        args_with(flags)
            .validate_format_flags()
            .expect_err("the flags are refused")
    }

    #[test]
    fn pdf_refuses_the_outputs_and_flags_it_excludes_naming_them() {
        for (flags, named) in [
            (&["--png"][..], "--png"),
            (&["--jpeg"], "--jpeg"),
            (&["--jpegcmyk"], "--jpegcmyk"),
            (&["--tiff"], "--tiff"),
            (&["--mono"], "--mono"),
            (&["--mono", "--dither", "halftone"], "--mono"),
            (&["--dither", "halftone"], "--dither"),
            (&["--fax"], "--fax"),
            (&["--fax-to", "5550100"], "--fax"),
            (&["--scale-to", "500"], "--scale-to"),
            (&["--scale-to-x", "500"], "--scale-to-x"),
            (&["--scale-to-y", "500"], "--scale-to-y"),
            (&["--singlefile"], "--singlefile"),
            (&["--cmyk"], "--cmyk"),
            (&["--transparent"], "--transparent"),
            (&["--ram"], "--ram"),
            (&["--ram-path", "/ram/x"], "--ram-path"),
            (&["--sep", "_"], "--sep"),
            (&["--forcenum", "3"], "--forcenum"),
        ] {
            let mut argv = vec!["--pdf"];
            argv.extend_from_slice(flags);
            let error = refusal(&argv);
            assert!(error.contains(named), "{flags:?}: {error}");
            assert!(error.contains("--pdf"), "{flags:?}: {error}");
        }
    }

    /// The help of `--pdf` names everything the validation refuses with
    /// it, in the order the validation checks.
    #[test]
    fn the_help_of_pdf_names_every_refusal_in_order() {
        use clap::CommandFactory as _;

        let command = Args::command();
        let help = command
            .get_arguments()
            .find(|a| a.get_id() == "pdf")
            .and_then(|a| a.get_long_help().or_else(|| a.get_help()))
            .expect("--pdf has a help text")
            .to_string();
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        let (_, list) = help.split_once("Not with ").expect("the help lists them");
        let mut from = 0;
        for (_, named, _) in args_with(&["--pdf"]).pdf_refusals() {
            let at = list[from..]
                .find(named)
                .unwrap_or_else(|| panic!("{named} is missing or out of order in: {list}"));
            from += at + named.len();
        }
    }

    /// An output that names no file, a directory or a name ending in a
    /// separator, is refused: the PDF would be a hidden `.pdf` in it.
    #[test]
    fn pdf_refuses_an_output_without_a_file_name() {
        for output in ["outdir/", "outdir//", ".", "..", "dir/.", "dir/..", "/"] {
            let error = Args::parse_from(["rrocket", "--pdf", "in.pdf", output])
                .validate_format_flags()
                .expect_err("an output with no file name");
            assert!(
                error.contains("--pdf") && error.contains("file name") && error.contains(output),
                "{output}: {error}"
            );
        }
        for output in ["out", "outdir/out", "./out", "../out", ".hidden", "a.b/c"] {
            assert!(
                Args::parse_from(["rrocket", "--pdf", "in.pdf", output])
                    .validate_format_flags()
                    .is_ok(),
                "{output}"
            );
        }
    }

    /// A CMYK output profile is refused under `--pdf` for what the PDF
    /// holds, not with advice `--pdf` refuses in turn.
    #[test]
    fn pdf_refuses_a_cmyk_output_profile_asking_for_rgb_or_gray() {
        let profile = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/icc/printer-cmyk-v4.icc"
        );
        let error = Config::resolve(args_with(&["--pdf", "--output-profile", profile]))
            .err()
            .expect("a CMYK profile is refused");
        assert!(
            error.contains("CMYK profile")
                && error.contains("--pdf holds RGB or gray pages")
                && error.contains("an RGB or gray output profile"),
            "{error}"
        );
        assert!(!error.contains("--cmyk"), "{error}");
    }

    /// `--print` and the flags that imply it are refused with `--pdf`,
    /// with or without an output name.
    #[test]
    fn pdf_refuses_print() {
        for argv in [
            &["rrocket", "--pdf", "--print", "in.pdf", "out"][..],
            &["rrocket", "--pdf", "--print", "in.pdf"],
            &["rrocket", "--pdf", "--printer", "Office", "in.pdf"],
        ] {
            let error = Args::parse_from(argv)
                .validate_format_flags()
                .expect_err("--pdf with --print is refused");
            assert_eq!(error, "--pdf and --print are mutually exclusive");
        }
        // Without --print the output name is required.
        assert!(Args::try_parse_from(["rrocket", "--pdf", "in.pdf"]).is_err());
    }

    #[test]
    fn pdf_refuses_comic_input() {
        for input in ["in.cbz", "IN.CB7", "in.cbt", "in.cbr"] {
            let comic = Args::parse_from(["rrocket", "--pdf", input, "out"]);
            let error = comic.validate_format_flags().expect_err("comic input");
            assert!(
                error.contains("--pdf") && error.contains("comic archive"),
                "{error}"
            );
        }
    }

    #[test]
    fn pdf_jpeg_takes_a_quality_and_refuses_16_bit_pages() {
        let quality = |flags: &[&str]| args_with(flags).pdf_compression();
        assert_eq!(quality(&["--pdf"]), PdfCompression::Flate);
        assert_eq!(
            quality(&["--pdf", "--pdf-jpeg"]),
            PdfCompression::Jpeg { quality: 75 }
        );
        for (given, want) in [("--pdf-jpeg=1", 1), ("--pdf-jpeg=100", 100)] {
            assert_eq!(
                quality(&["--pdf", given]),
                PdfCompression::Jpeg { quality: want }
            );
        }
        for bad in ["--pdf-jpeg=0", "--pdf-jpeg=101", "--pdf-jpeg=x"] {
            assert!(
                Args::try_parse_from(["rrocket", "--pdf", bad, "in.pdf", "out"]).is_err(),
                "{bad}"
            );
        }
        // The quality is given with `=`: a word after the flag is the input.
        let spaced = Args::parse_from(["rrocket", "--pdf", "--pdf-jpeg", "90", "out"]);
        assert_eq!(spaced.input(), Path::new("90"));

        let error = refusal(&["--pdf", "--pdf-jpeg", "--depth", "16"]);
        assert!(
            error.contains("--depth 16") && error.contains("--pdf-jpeg"),
            "{error}"
        );
        assert!(
            args_with(&["--pdf", "--pdf-jpeg", "--gray"])
                .validate_format_flags()
                .is_ok()
        );
    }

    #[test]
    fn the_flags_of_the_pdf_file_need_pdf() {
        for (flags, named) in [
            (&["--pdf-jpeg"][..], "--pdf-jpeg"),
            (&["--pdf-jpeg=80"], "--pdf-jpeg"),
            (&["--pdf-title", "T"], "--pdf-title"),
            (&["--pdf-producer", "P"], "--pdf-producer"),
            (&["--no-outline"], "--no-outline"),
            (&["--print", "--no-outline"], "--no-outline"),
        ] {
            assert_eq!(
                refusal(flags),
                format!("{named} applies to --pdf output only"),
                "{flags:?}"
            );
        }
    }

    /// The PDF holds 16-bit pages and an output profile on every platform:
    /// the refusals of the Windows print route do not apply.
    #[test]
    fn pdf_takes_16_bit_pages_and_an_output_profile_on_every_platform() {
        let profile = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/icc/printer-gray-v4.icc"
        );
        let args = args_with(&["--pdf", "--depth", "16", "--output-profile", profile]);
        let (config, session) = Config::resolve(args).expect("the flags resolve");
        assert!(config.output_icc().is_some());
        assert!(config.luma_output(), "a gray profile writes gray pages");
        assert!(session.output_profile.is_some());
        assert!(config.untagged_output_warning().is_none());
    }

    /// `--pdf` renders at the ordinary resolution, for viewing, into a
    /// spool that is not a print job; the cleanup flags and `--no-ram`
    /// combine with it.
    #[test]
    fn pdf_renders_as_page_files_do_and_spools_as_a_print_job_does() {
        let (config, session) = Config::resolve(args_with(&["--pdf"])).expect("--pdf resolves");
        assert_eq!(config.dpi(), (150.0, 150.0));
        assert!(!config.print_dpi_per_page());
        assert_eq!(session.purpose, pdf_raster::RenderPurpose::View);
        assert!(config.flags.pdf_output() && config.flags.spooling());
        assert!(!config.flags.printing());
        assert!(config.flags.pdf_outline());
        assert_eq!(config.flags.pdf_info(), PdfInfo::default());

        let plain = args_with(&[]);
        assert!(!plain.pdf_output() && !plain.spooling());
        let print = Args::parse_from(["rrocket", "--print", "in.pdf"]);
        assert!(print.spooling() && !print.pdf_output());

        let (config, _) = Config::resolve(args_with(&[
            "--pdf",
            "--gray",
            "--deskew",
            "--crop",
            "--split-spreads",
            "--no-ram",
            "--no-outline",
            "--pdf-title",
            "Été",
            "--pdf-producer",
            "p 1",
            "--rx",
            "300",
            "--ry",
            "600",
        ]))
        .expect("the cleanup flags combine with --pdf");
        assert_eq!(config.dpi(), (300.0, 600.0));
        assert!(!config.flags.pdf_outline());
        assert_eq!(
            config.flags.pdf_info(),
            PdfInfo {
                title: Some("Été".to_owned()),
                producer: Some("p 1".to_owned()),
            }
        );
    }

    #[test]
    fn the_pdf_is_named_by_the_output_with_its_extension() {
        let path =
            |output: &str| Args::parse_from(["rrocket", "--pdf", "in.pdf", output]).pdf_path();
        for (output, want) in [
            ("out", "out.pdf"),
            ("out.pdf", "out.pdf"),
            ("OUT.PDF", "OUT.PDF"),
            ("dir/book.v2", "dir/book.v2.pdf"),
            ("./a.pdf.d/out", "./a.pdf.d/out.pdf"),
            ("pdf", "pdf.pdf"),
            (".pdf", ".pdf.pdf"),
        ] {
            assert_eq!(path(output), Path::new(want), "{output}");
        }
    }

    /// A page of the PDF takes the source page's size unless a flag
    /// selects an area of the page or reshapes it.
    #[test]
    fn whole_pages_are_those_no_flag_reshapes() {
        assert!(args_with(&["--pdf"]).pdf_whole_pages());
        assert!(args_with(&["--pdf", "--rx", "100", "--ry", "50"]).pdf_whole_pages());
        assert!(args_with(&["--pdf", "--gray", "--deskew"]).pdf_whole_pages());
        for flags in [
            &["-x", "1"][..],
            &["-y", "1"],
            &["-W", "9"],
            &["-H", "9"],
            &["--crop"],
            &["--rectify"],
            &["--split-spreads"],
            &["--dewarp"],
        ] {
            let mut argv = vec!["--pdf"];
            argv.extend_from_slice(flags);
            assert!(!args_with(&argv).pdf_whole_pages(), "{flags:?}");
        }
        assert!(!args_with(&[]).pdf_whole_pages(), "page files have no size");
        let print = Args::parse_from(["rrocket", "--print", "in.pdf"]);
        assert!(!print.pdf_whole_pages(), "a print job's pages keep theirs");
    }
}
