//! The run's configuration, resolved once from the parsed arguments.
//!
//! [`Config::resolve`] validates the flags, expands the presets `--fax` and
//! `--print` imply, reads `--output-profile`, and builds the session's
//! [`SessionConfig`].  Nothing changes a [`Config`] afterwards: what the
//! presets settle (the output format, the page resolution, inversion) is
//! read from its methods, never from the flags as given.

use pdf_raster::{RenderParams, SessionConfig};

use super::{Args, DitherArg, FaxResolution, InvertWhen, OutputFormat, TiffMethod};
use crate::print::Sheet;

/// The flags as given and the values resolved from them.
pub(crate) struct Config {
    /// The flags as given on the command line.
    pub(crate) flags: Args,
    /// Bilevel output: `--mono`, or the fax document.
    mono: bool,
    /// TIFF output: `--tiff`, or the fax document.
    tiff: bool,
    /// The TIFF coding: `--tiffcompression`, Group 3 one-dimensional for
    /// a fax document that names none.
    tiff_method: TiffMethod,
    /// Which pages are inverted: `--invert`, `auto` for a fax document
    /// that names none.
    invert: InvertWhen,
    /// The resolution `(x, y)` of the run: the fax resolution, the print
    /// resolution, or the resolution flags.
    dpi: (f64, f64),
    /// Whether the resolution of a printed page depends on its size
    /// ([`crate::print::default_dpi`]): `--print` without a resolution flag.
    print_dpi_per_page: bool,
    /// The ICC profile the output is tagged with: `--output-profile`'s.
    output_icc: Option<encode::IccProfile>,
}

impl Config {
    /// Validate `flags`, resolve what they imply, and build the session
    /// configuration they ask for.  The password and the decryption
    /// authorisation are left for the caller to set.
    ///
    /// # Errors
    ///
    /// A message naming the flags in conflict, or the output profile that
    /// cannot be read or embedded.
    pub(crate) fn resolve(flags: Args) -> Result<(Self, SessionConfig), String> {
        if flags.odd_only && flags.even_only {
            return Err("--odd and --even are mutually exclusive".to_owned());
        }
        flags.validate_format_flags()?;
        flags.validate_backend_env()?;
        let mut config = Self::new(flags);

        #[cfg_attr(
            not(feature = "cache"),
            expect(unused_mut, reason = "only the prefetch scale is set after the build")
        )]
        let mut session = config.flags.session_config()?;
        #[cfg(feature = "cache")]
        {
            session.prefetch_scale = config.uniform_scales();
        }
        if let Some(profile) = &session.output_profile {
            let icc = encode::IccProfile::new(std::sync::Arc::clone(profile.bytes()))
                .map_err(|e| format!("--output-profile cannot be embedded: {e}"))?;
            config.output_icc = Some(icc);
        }
        config.validate_transparent_flags()?;
        config.validate_deskew_flags()?;
        Ok((config, session))
    }

    /// The values the presets `--fax` and `--print` settle for `flags`,
    /// before the output profile is read.  The flags are not validated.
    pub(super) fn new(flags: Args) -> Self {
        let faxing = flags.faxing();
        let resolution_given = flags.resolution.is_some()
            || flags.resolution_x.is_some()
            || flags.resolution_y.is_some();
        let print_dpi_per_page = flags.printing() && !resolution_given;
        let dpi = if faxing {
            (
                crate::fax::FAX_X_DPI,
                flags.fax_resolution.unwrap_or(FaxResolution::Fine).y_dpi(),
            )
        } else if print_dpi_per_page {
            (crate::print::PRINT_DPI, crate::print::PRINT_DPI)
        } else {
            (
                flags.resolution_x.or(flags.resolution).unwrap_or(150.0),
                flags.resolution_y.or(flags.resolution).unwrap_or(150.0),
            )
        };
        Self {
            mono: flags.mono || faxing,
            tiff: flags.tiff || faxing,
            tiff_method: flags.tiffcompression.unwrap_or(if faxing {
                TiffMethod::G3
            } else {
                TiffMethod::None
            }),
            invert: flags.invert.unwrap_or(if faxing {
                InvertWhen::Auto
            } else {
                InvertWhen::Never
            }),
            dpi,
            print_dpi_per_page,
            output_icc: None,
            flags,
        }
    }

    /// The ICC profile the output is tagged with: `--output-profile`'s.
    pub(crate) const fn output_icc(&self) -> Option<&encode::IccProfile> {
        self.output_icc.as_ref()
    }

    /// Whether the pages are bilevel: `--mono`, or a fax document.
    pub(crate) const fn mono(&self) -> bool {
        self.mono
    }

    /// Whether pages are written in luma: `--gray`, bilevel pages, or a
    /// gray output profile.
    pub(crate) fn luma_output(&self) -> bool {
        self.flags.gray
            || self.mono
            || self
                .output_icc
                .as_ref()
                .is_some_and(|icc| icc.channels() == 1)
    }

    /// Which pages are inverted.
    pub(crate) const fn invert_when(&self) -> InvertWhen {
        self.invert
    }

    /// The horizontal resolution of the run.
    pub(crate) const fn x_dpi(&self) -> f64 {
        self.dpi.0
    }

    /// The vertical resolution of the run.
    pub(crate) const fn y_dpi(&self) -> f64 {
        self.dpi.1
    }

    /// The resolution `(x, y)` recorded in output files that carry one:
    /// the resolution of the run, also under the `--scale-to` flags.
    pub(crate) const fn dpi(&self) -> (f64, f64) {
        self.dpi
    }

    /// The halftone screen of `--dither halftone` at the output
    /// resolution, or `None` for thresholding.
    pub(crate) fn screen(&self) -> Option<raster::ScreenParams> {
        (self.flags.dither == DitherArg::Halftone).then(|| {
            if self.x_dpi().min(self.y_dpi()) < 300.0 {
                raster::ScreenParams {
                    kind: raster::ScreenType::Dispersed,
                    size: 4,
                    dot_radius: 2,
                }
            } else {
                raster::ScreenParams {
                    kind: raster::ScreenType::StochasticClustered,
                    size: 64,
                    dot_radius: 2,
                }
            }
        })
    }

    /// Device pixels per point `(x, y)` for a page of `width_pts × height_pts`
    /// (after `/Rotate`) whose resolution is `dpi`: from `--scale-to` when
    /// given, else from `--scale-to-x` / `--scale-to-y`, an axis given
    /// neither taking the other's scale when only one is set, and otherwise
    /// from `dpi`.  A fax page takes its scales from [`crate::fax::layout`].
    pub(crate) fn scales(
        &self,
        (width_pts, height_pts): (f64, f64),
        (x_dpi, y_dpi): (f64, f64),
    ) -> (f64, f64) {
        let flags = &self.flags;
        if let Some(n) = flags.scale_to {
            let s = f64::from(n) / width_pts.max(height_pts);
            return (s, s);
        }
        let x = flags.scale_to_x.map(|n| f64::from(n) / width_pts);
        let y = flags.scale_to_y.map(|n| f64::from(n) / height_pts);
        match (x, y) {
            (Some(x), Some(y)) => (x, y),
            (Some(x), None) => (x, x),
            (None, Some(y)) => (y, y),
            (None, None) => (x_dpi / 72.0, y_dpi / 72.0),
        }
    }

    /// The scales [`Self::scales`] gives every page, when they do not
    /// depend on the page: `None` under the `--scale-to` flags, a fax
    /// layout, or a per-page print resolution.
    #[cfg(feature = "cache")]
    fn uniform_scales(&self) -> Option<(f64, f64)> {
        let flags = &self.flags;
        let per_page = flags.faxing()
            || self.print_dpi_per_page
            || flags.scale_to.is_some()
            || flags.scale_to_x.is_some()
            || flags.scale_to_y.is_some();
        (!per_page).then(|| (self.x_dpi() / 72.0, self.y_dpi() / 72.0))
    }

    /// The parameters of a page render under `policy`, at a scale of 1
    /// until the page's resolution sets it.
    pub(crate) fn render_params(&self, policy: pdf_raster::BackendPolicy) -> RenderParams {
        let flags = &self.flags;
        let mut params = RenderParams::new(1.0)
            .with_policy(policy)
            .with_depth(flags.depth());
        if let Some(intent) = flags.intent {
            params = params.with_intent(intent.into());
        }
        if flags.bpc {
            params = params.with_black_point_compensation();
        }
        if let Some(mode) = flags.preserve_black {
            params = params.with_preserve_black(mode.into());
        }
        if flags.transparent {
            params = params.with_transparent_background();
        }
        if flags.cmyk() {
            params = params.with_cmyk();
        }
        if flags.draft_jpeg {
            params = params.with_jpeg_draft(pdf_raster::JpegDraft::Scaled);
        }
        if flags.gray {
            params = params.with_gray();
        }
        params
    }

    /// Whether a printed page's resolution depends on the page
    /// ([`Self::print_page_dpi`]): `--print` without a resolution flag.
    pub(crate) const fn print_dpi_per_page(&self) -> bool {
        self.print_dpi_per_page
    }

    /// The print resolution `(x, y)` of a page of `page_pts` painted on a
    /// canvas of `layout` and printed on `sheet`: the print default for its
    /// size and pixel bytes ([`crate::print::default_dpi`]) fitted to the
    /// sheet ([`Sheet::fit_dpi`]).
    pub(crate) fn print_page_dpi(
        &self,
        page_pts: (f64, f64),
        sheet: Sheet,
        layout: pdf_raster::CanvasLayout,
    ) -> (f64, f64) {
        let dpi = crate::print::default_dpi(page_pts, layout.bytes_per_px());
        let dpi = sheet.fit_dpi(page_pts, dpi, self.flags.reshapes_pages());
        (dpi, dpi)
    }

    /// The resolution, in dots per inch, that sizes the OCR-preparation
    /// windows of a `width × height` page: the smaller of the output
    /// resolutions, or for comic input, whose pages carry none, the long
    /// side over 11 inches.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is clamped to [1, u32::MAX] before the cast"
    )]
    pub(crate) fn ocr_dpi(&self, width: u32, height: u32) -> u32 {
        if self.flags.is_comic_input() {
            return (width.max(height) / 11).max(1);
        }
        self.x_dpi()
            .min(self.y_dpi())
            .round()
            .clamp(1.0, f64::from(u32::MAX)) as u32
    }

    /// The TIFF compression of the TIFF coding at the vertical resolution.
    pub(crate) fn tiff_compression(&self) -> encode::TiffCompression {
        self.tiff_method.compression(self.y_dpi())
    }

    /// The format of the page files.
    pub(crate) fn output_format(&self) -> OutputFormat {
        if self.flags.png {
            OutputFormat::Png
        } else if self.flags.jpeg_output() {
            OutputFormat::Jpeg(self.flags.jpegopt.unwrap_or_default())
        } else if self.tiff {
            OutputFormat::Tiff(self.tiff_compression())
        } else {
            OutputFormat::Ppm
        }
    }

    /// The warning of an output that cannot carry the output profile:
    /// PPM and PGM files, whose pixels are still converted.
    pub(crate) fn untagged_output_warning(&self) -> Option<String> {
        let flags = &self.flags;
        let netpbm = !(flags.png || flags.jpeg_output() || self.tiff || flags.printing());
        (flags.output_profile.is_some() && netpbm).then(|| {
            "PPM and PGM files cannot carry an ICC profile: the pages hold --output-profile's \
             device values untagged; add --png or --tiff to embed the profile"
                .to_owned()
        })
    }

    /// Refuse `--transparent` with an output that carries no alpha channel
    /// and with the flags that work on opaque pages.
    fn validate_transparent_flags(&self) -> Result<(), String> {
        let flags = &self.flags;
        if !flags.transparent {
            return Ok(());
        }
        let opaque = [
            (flags.mono, "--mono"),
            (flags.invert.is_some(), "--invert"),
            (flags.crop, "--crop"),
            (flags.rectify, "--rectify"),
            (flags.dewarp, "--dewarp"),
            (flags.split_spreads, "--split-spreads"),
            (flags.deskew, "--deskew"),
            (flags.clean_borders, "--clean-borders"),
            (flags.clean_background, "--clean-background"),
            (flags.faxing(), "--fax"),
            (flags.printing(), "--print"),
        ];
        if let Some((_, flag)) = opaque.iter().find(|(set, _)| *set) {
            return Err(format!(
                "--transparent writes pages with an alpha channel; drop {flag}"
            ));
        }
        if flags.is_comic_input() {
            return Err(
                "--transparent renders PDF input; a comic archive's pages are opaque images"
                    .to_owned(),
            );
        }
        if flags.png || flags.tiff {
            return Ok(());
        }
        let format = if flags.jpeg_output() {
            "JPEG"
        } else if self.luma_output() {
            "PGM"
        } else {
            "PPM"
        };
        Err(format!(
            "--transparent needs an output with an alpha channel: {format} has none; \
             add --png or --tiff"
        ))
    }

    /// Refuse `--deskew` with colour output: deskew straightens gray pages.
    fn validate_deskew_flags(&self) -> Result<(), String> {
        if self.flags.deskew && !self.luma_output() {
            return Err(
                "--deskew applies to gray pages only: add --gray, --mono or --fax, \
                        or drop --deskew"
                    .to_owned(),
            );
        }
        Ok(())
    }
}
