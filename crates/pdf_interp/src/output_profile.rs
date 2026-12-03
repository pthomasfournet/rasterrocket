//! Conversion of a finished page from the working space to an output ICC
//! profile.
//!
//! An [`OutputProfile`] is an RGB, gray or CMYK profile of the output,
//! display or colour-space class whose PCS is XYZ or Lab.  A conversion
//! evaluates a matrix/TRC destination's model exactly and tabulates a
//! table (`BToA`) destination on a grid (see `convert`); it is compiled
//! once per rendering intent and black-point compensation, on first use,
//! and shared by every page of the profile.  It runs on 16-bit samples at
//! both depths: an 8-bit sample is widened exactly (`257 · v`) and the
//! result rounded back to 8 bits, which keeps the 8-bit result within
//! rounding of the 16-bit one.  The source of
//! every conversion is the working space the page was composited in
//! ([`WorkingSpace`]), with the intent's adjustments folded in (see
//! `source`); a conversion is compiled per working space.
//!
//! [`OutputProfile::convert`] converts a [`FinishedCanvas`] in place for an
//! RGB profile and into a gray bitmap for a gray one, row by row, the
//! alpha plane carried unchanged; colour beside alpha is unassociated, so
//! a pixel converts independently of its alpha.  A pixel of alpha 0
//! keeps colour 0.
//!
//! A CMYK profile does not convert finished pages: a page rendered as CMYK
//! paints its process colours as they are, a CMYK device's values, and
//! separates every other colour as it is painted, through the profile's
//! conversion of the page's working space under the paint's intent,
//! tabulated by [`OutputProfile::separation_table`].

mod convert;
mod link;
mod preserve;
mod proof;
mod separate;
mod source;

pub use proof::{PROOF_GRID, SoftProof};

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use color::{Gray8, Gray16, Pixel, Rgb8, Rgb16, Sample};
use moxcms::{ColorProfile, DataColorSpace, ProfileClass};
use raster::Bitmap;

use crate::pcs::grid::GridTable;
use crate::renderer::{CanvasBuffers, FinishedCanvas};
use crate::separation::{PressSeparation, ProfileSeparation, Separation};
use crate::{PreserveBlack, RenderingIntent, WorkingSpace};
use convert::Conversion;

/// The colour space of an output profile's device values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputSpace {
    /// Three channels, red, green and blue.
    Rgb,
    /// One channel, 0 black.
    Gray,
    /// Four channels, cyan, magenta, yellow and black ink, 0 no ink.
    Cmyk,
}

impl OutputSpace {
    /// The channels of a pixel.
    #[must_use]
    pub const fn channels(self) -> u8 {
        match self {
            Self::Rgb => 3,
            Self::Gray => 1,
            Self::Cmyk => 4,
        }
    }
}

/// Why a profile cannot be an output profile, or a conversion to it was
/// not built.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputProfileError {
    /// The bytes are not an ICC profile the parser reads.
    Unreadable(String),
    /// A profile class that does not describe an output: device link,
    /// abstract, named colour or input.
    Class(&'static str),
    /// A data colour space other than RGB, gray and CMYK, named.
    ColorSpace(String),
    /// A profile connection space other than XYZ and Lab.
    Pcs,
    /// The conversion for `intent` could not be built.
    Transform {
        /// The intent of the conversion.
        intent: RenderingIntent,
        /// The reason the converter gave.
        reason: String,
    },
    /// A conversion failed on a page's pixels.
    Conversion(String),
    /// The profile's colour space is not that of the page: a CMYK profile
    /// for an sRGB page, an RGB or gray one for a page rendered as CMYK.
    Mismatch(OutputSpace),
}

impl std::fmt::Display for OutputProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreadable(e) => write!(f, "not an ICC profile: {e}"),
            Self::Class(class) => write!(
                f,
                "a {class} profile; an output profile is of the output, display \
                 or colour-space class"
            ),
            Self::ColorSpace(space) => write!(
                f,
                "a profile of {space} device values; an output profile is RGB, gray or CMYK"
            ),
            Self::Pcs => f.write_str("a profile connection space other than XYZ and Lab"),
            Self::Transform { intent, reason } => {
                write!(f, "no {} conversion: {reason}", intent.pdf_name())
            }
            Self::Conversion(e) => write!(f, "the conversion failed: {e}"),
            Self::Mismatch(OutputSpace::Cmyk) => f.write_str(
                "a CMYK profile separates pages rendered as CMYK; it converts no sRGB page",
            ),
            Self::Mismatch(_) => f.write_str(
                "an RGB or gray profile converts sRGB pages; a page rendered as CMYK takes a \
                 CMYK profile",
            ),
        }
    }
}

impl std::error::Error for OutputProfileError {}

/// A compiled conversion of 16-bit samples.
type Executor = Arc<Conversion>;

/// The conversions of one intent, compensation and working space, in the
/// order of [`slot`].
const SLOTS: usize = RenderingIntent::ALL.len() * 2 * WorkingSpace::ALL.len();

/// A compiled conversion, or why it could not be compiled.
type Compiled = Result<Executor, OutputProfileError>;

/// A tabulated separation, or why it could not be built.
type Tabulated = Result<Arc<ProfileSeparation>, OutputProfileError>;

/// The conversion of the ink of one source profile under one intent and
/// compensation, tabulated on first use; `None` when it cannot be built.
type Link = Arc<OnceLock<Option<Arc<GridTable<4>>>>>;

/// The key of a [`Link`]: the source's fingerprint, the intent,
/// compensation and black preservation.
type LinkKey = (u64, RenderingIntent, bool, Option<PreserveBlack>);

/// An ICC profile pages are converted to and tagged with.
pub struct OutputProfile {
    bytes: Arc<[u8]>,
    profile: ColorProfile,
    space: OutputSpace,
    conversions: [OnceLock<Compiled>; SLOTS],
    separations: [OnceLock<Tabulated>; SLOTS],
    /// The profile's [`crate::pcs::tag_fingerprint`].
    fingerprint: u64,
    /// The conversions to the profile's ink of the ink of other CMYK
    /// profiles, by [`LinkKey`].
    links: Mutex<HashMap<LinkKey, Link>>,
}

impl std::fmt::Debug for OutputProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputProfile")
            .field("space", &self.space)
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

/// The index of the conversion of `intent`, with compensation when `bpc`,
/// from `space`.
fn slot(intent: RenderingIntent, bpc: bool, space: WorkingSpace) -> usize {
    (space.index() * RenderingIntent::ALL.len() + intent.index()) * 2 + usize::from(bpc)
}

impl OutputProfile {
    /// Bytes the profile holds on the heap: its bytes, parsed tables, and
    /// the conversions, separations and links compiled so far.
    pub(crate) fn heap_bytes(&self) -> usize {
        let conversions = self
            .conversions
            .iter()
            .filter_map(|c| c.get()?.as_ref().ok())
            .map(|c| c.heap_bytes())
            .sum::<usize>();
        let separations = self
            .separations
            .iter()
            .filter_map(|s| s.get()?.as_ref().ok())
            .map(|s| s.heap_bytes())
            .sum::<usize>();
        let links = self
            .links
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter_map(|l| l.get().cloned().flatten())
            .map(|g| g.heap_bytes())
            .sum::<usize>();
        self.bytes.len()
            + crate::pcs::profile_heap_bytes(&self.profile)
            + conversions
            + separations
            + links
    }

    /// The output profile of `bytes`.
    ///
    /// # Errors
    ///
    /// [`OutputProfileError`] for bytes that are not a profile, or a
    /// profile not of RGB, gray or CMYK device values, not of the output,
    /// display or colour-space class, or whose PCS is neither XYZ nor Lab,
    /// checked in that order.
    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>) -> Result<Self, OutputProfileError> {
        let bytes = bytes.into();
        let profile = crate::pcs::guard::parse(&bytes).map_err(OutputProfileError::Unreadable)?;
        let space = match profile.color_space {
            DataColorSpace::Rgb => OutputSpace::Rgb,
            DataColorSpace::Gray => OutputSpace::Gray,
            DataColorSpace::Cmyk => OutputSpace::Cmyk,
            other => return Err(OutputProfileError::ColorSpace(format!("{other:?}"))),
        };
        match profile.profile_class {
            ProfileClass::OutputDevice | ProfileClass::DisplayDevice | ProfileClass::ColorSpace => {
            }
            ProfileClass::InputDevice => return Err(OutputProfileError::Class("input")),
            ProfileClass::DeviceLink => return Err(OutputProfileError::Class("device link")),
            ProfileClass::Abstract => return Err(OutputProfileError::Class("abstract")),
            ProfileClass::Named => return Err(OutputProfileError::Class("named colour")),
        }
        if !matches!(profile.pcs, DataColorSpace::Xyz | DataColorSpace::Lab) {
            return Err(OutputProfileError::Pcs);
        }
        Ok(Self {
            fingerprint: crate::pcs::tag_fingerprint(&bytes),
            bytes,
            profile,
            space,
            conversions: std::array::from_fn(|_| OnceLock::new()),
            separations: std::array::from_fn(|_| OnceLock::new()),
            links: Mutex::new(HashMap::new()),
        })
    }

    /// The profile's bytes.
    #[must_use]
    pub const fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }

    /// The colour space of the profile's device values.
    #[must_use]
    pub const fn space(&self) -> OutputSpace {
        self.space
    }

    /// Compile the conversion from `space` under `intent`, with black-point
    /// compensation when `bpc`, unless already compiled.
    ///
    /// # Errors
    ///
    /// [`OutputProfileError::Transform`] when the profile admits no such
    /// conversion; the error is kept and returned again on every later
    /// call.
    pub fn prepare(
        &self,
        space: WorkingSpace,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<(), OutputProfileError> {
        self.executor(space, intent, bpc).map(drop)
    }

    /// The conversion from `space` of `intent` and `bpc`, compiled on first
    /// use.
    fn executor(&self, space: WorkingSpace, intent: RenderingIntent, bpc: bool) -> Compiled {
        self.conversions[slot(intent, bpc, space)]
            .get_or_init(|| {
                self.compile(space, intent, bpc)
                    .map(Arc::new)
                    .map_err(|reason| OutputProfileError::Transform { intent, reason })
            })
            .clone()
    }

    /// Build the conversion from `space` of `intent` and `bpc`.
    fn compile(
        &self,
        space: WorkingSpace,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<Conversion, String> {
        let intent = intent.cms();
        let black = source::black_lift(&self.profile, intent, bpc)?;
        let source = source::source_profile(space, &self.profile, intent, black);
        Conversion::new(
            &source,
            &self.profile,
            intent,
            usize::from(self.space.channels()),
        )
    }

    /// The separation of colours from the working space `space` to the CMYK
    /// of `profile`, under `intent` for every paint when given, else under
    /// each paint's own intent (see [`PressSeparation`]), with black-point
    /// compensation when `bpc`; a colour given as the ink of another CMYK
    /// profile converts to this one's preserving black by `preserve`.  The
    /// table of `intent`, else of relative colorimetry, is tabulated now.
    ///
    /// # Errors
    ///
    /// As [`Self::separation_table`].
    pub fn separation(
        profile: &Arc<Self>,
        space: WorkingSpace,
        (intent, bpc): (Option<RenderingIntent>, bool),
        preserve: Option<PreserveBlack>,
    ) -> Result<Separation, OutputProfileError> {
        PressSeparation::new(Arc::clone(profile), space, intent, bpc, preserve)
            .map(|press| Separation::Profile(Arc::new(press)))
    }

    /// The separation of colours from the working space `space` to the CMYK
    /// of the profile under `intent`, with black-point compensation when
    /// `bpc`, tabulated on first use: `PROFILE_GRID`³ nodes, each the
    /// profile's PCS → CMYK table evaluated in floating point at the node's
    /// PCS value (see `separate`).
    ///
    /// # Errors
    ///
    /// [`OutputProfileError::Mismatch`] for a profile that is not CMYK;
    /// [`OutputProfileError::Transform`] when the profile has no black
    /// point or PCS → CMYK table of the intent that evaluates, kept and
    /// returned again on every later call.
    pub fn separation_table(
        &self,
        space: WorkingSpace,
        intent: RenderingIntent,
        bpc: bool,
    ) -> Result<Arc<ProfileSeparation>, OutputProfileError> {
        if self.space != OutputSpace::Cmyk {
            return Err(OutputProfileError::Mismatch(self.space));
        }
        self.separations[slot(intent, bpc, space)]
            .get_or_init(|| {
                let cms = intent.cms();
                let black = source::black_lift(&self.profile, cms, bpc)
                    .map_err(|reason| OutputProfileError::Transform { intent, reason })?;
                let source = source::source_profile(space, &self.profile, cms, black);
                separate::tabulate(&source, &self.profile, cms, space)
                    .map(Arc::new)
                    .ok_or_else(|| OutputProfileError::Transform {
                        intent,
                        reason: "the profile has no PCS-to-CMYK table of the intent it reads"
                            .to_owned(),
                    })
            })
            .clone()
    }

    /// The conversion of the ink of the CMYK profile `source`, of
    /// fingerprint `fingerprint` ([`crate::pcs::tag_fingerprint`]), to
    /// this CMYK profile's ink under `intent`, with black-point
    /// compensation when `bpc` and black preserved by `preserve` (see
    /// [`link`]), tabulated on first use and kept; `None` for a source of
    /// this profile's tags, whose ink is this profile's already, for a
    /// profile that is not CMYK, and when the conversion cannot be built,
    /// which is logged once.
    pub(crate) fn cmyk_link(
        &self,
        source: &ColorProfile,
        fingerprint: u64,
        (intent, bpc): (RenderingIntent, bool),
        preserve: Option<PreserveBlack>,
    ) -> Option<Arc<GridTable<4>>> {
        if self.space != OutputSpace::Cmyk
            || source.color_space != DataColorSpace::Cmyk
            || fingerprint == self.fingerprint
        {
            return None;
        }
        let cell = {
            let mut links = self
                .links
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(
                links
                    .entry((fingerprint, intent, bpc, preserve))
                    .or_default(),
            )
        };
        cell.get_or_init(|| {
            let table = link::tabulate(source, &self.profile, intent.cms(), bpc, preserve);
            if table.is_none() {
                log::warn!(
                    "rasterrocket-interp: no {intent} conversion of a CMYK profile's ink to the \
                     output profile; its colours keep their values"
                );
            }
            table.map(Arc::new)
        })
        .clone()
    }

    /// The 16-bit working-space pixels `src` of `space` converted to the
    /// profile's device values in `dst` under `intent` and `bpc`.
    #[cfg(test)]
    pub(crate) fn convert16(
        &self,
        space: WorkingSpace,
        (intent, bpc): (RenderingIntent, bool),
        src: &[u16],
        dst: &mut [u16],
    ) -> Result<(), OutputProfileError> {
        self.executor(space, intent, bpc)?
            .convert(src, dst)
            .map_err(OutputProfileError::Conversion)
    }

    /// The device values of the working-space value `px` of `space` under
    /// `intent` and `bpc`, each in `[0, 1]`, evaluated exactly in `f64` for
    /// a matrix/TRC profile: the source's PCS value, the destination's
    /// inverse colorant matrix, and each tone curve inverted by bisection
    /// to the least input reaching the value.  `None` for a profile with
    /// tables.
    #[cfg(test)]
    pub(crate) fn reference(
        &self,
        space: WorkingSpace,
        (intent, bpc): (RenderingIntent, bool),
        px: [f64; 3],
    ) -> Option<Vec<f64>> {
        use crate::resources::icc_shaper::{eval_trc, mat_inverse};
        if self.profile.lut_b_to_a_perceptual.is_some()
            || self.profile.lut_b_to_a_colorimetric.is_some()
            || self.profile.lut_b_to_a_saturation.is_some()
        {
            return None;
        }
        let cms = intent.cms();
        let black = source::black_lift(&self.profile, cms, bpc).ok()?;
        let source = source::source_profile(space, &self.profile, cms, black);
        let trcs = [&source.red_trc, &source.green_trc, &source.blue_trc];
        let mut lin = [0.0; 3];
        for ((l, trc), v) in lin.iter_mut().zip(trcs).zip(px) {
            *l = eval_trc(trc.as_ref()?, v)?;
        }
        let m = crate::pcs::model::colorant_matrix(&source);
        let xyz = m.map(|row| row[2].mul_add(lin[2], row[0].mul_add(lin[0], row[1] * lin[1])));
        let model = crate::pcs::model::MatrixModel::new(&self.profile)?;
        let target: Vec<f64> = match model.colorants() {
            Some(d) => mat_inverse(d)?
                .map(|row| row[2].mul_add(xyz[2], row[0].mul_add(xyz[0], row[1] * xyz[1])))
                .to_vec(),
            None => vec![xyz[1]],
        };
        model
            .curves()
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

    /// `canvas`, a canvas of the working space `space`, converted to the
    /// profile's device values under `intent`, with black-point compensation when `bpc`: in
    /// place for an RGB profile, into a gray canvas built in `buffers` for
    /// a gray one, the working-space storage then reclaimed into
    /// `buffers`.  A canvas already in a gray space is returned as it is.
    /// A CMYK canvas holds device values, separated as it was painted, and
    /// is returned as it is under a CMYK profile.
    ///
    /// # Errors
    ///
    /// The conversion could not be built ([`OutputProfileError::Transform`]),
    /// or failed, or a gray canvas could not be allocated
    /// ([`OutputProfileError::Conversion`]); the canvas and the profile are
    /// not both CMYK or both not ([`OutputProfileError::Mismatch`]).
    pub fn convert(
        &self,
        canvas: FinishedCanvas,
        space: WorkingSpace,
        (intent, bpc): (RenderingIntent, bool),
        buffers: &mut CanvasBuffers,
    ) -> Result<FinishedCanvas, OutputProfileError> {
        if canvas.is_cmyk() && self.space != OutputSpace::Cmyk {
            return Err(OutputProfileError::Mismatch(self.space));
        }
        if matches!(
            canvas,
            FinishedCanvas::Gray8(_)
                | FinishedCanvas::Gray16(_)
                | FinishedCanvas::Cmyk8(_)
                | FinishedCanvas::Cmyk16(_)
        ) {
            return Ok(canvas);
        }
        let xform = self.executor(space, intent, bpc)?;
        let xform = &*xform;
        Ok(match (canvas, self.space) {
            (FinishedCanvas::Rgb8(mut rgb), OutputSpace::Rgb) => {
                convert_in_place(xform, &mut rgb)?;
                FinishedCanvas::Rgb8(rgb)
            }
            (FinishedCanvas::Rgb16(mut rgb), OutputSpace::Rgb) => {
                convert_in_place(xform, &mut rgb)?;
                FinishedCanvas::Rgb16(rgb)
            }
            (FinishedCanvas::Rgb8(rgb), OutputSpace::Gray) => {
                let storage = buffers.gray.take_for(rgb.has_alpha());
                let gray = convert_to::<Rgb8, Gray8>(xform, &rgb, storage)?;
                buffers.rgb.reclaim(rgb);
                FinishedCanvas::Gray8(gray)
            }
            (FinishedCanvas::Rgb16(rgb), OutputSpace::Gray) => {
                let storage = buffers.gray16.take_for(rgb.has_alpha());
                let gray = convert_to::<Rgb16, Gray16>(xform, &rgb, storage)?;
                buffers.rgb16.reclaim(rgb);
                FinishedCanvas::Gray16(gray)
            }
            (
                canvas @ (FinishedCanvas::Gray8(_)
                | FinishedCanvas::Gray16(_)
                | FinishedCanvas::Cmyk8(_)
                | FinishedCanvas::Cmyk16(_)),
                _,
            ) => canvas,
            (FinishedCanvas::Rgb8(_) | FinishedCanvas::Rgb16(_), OutputSpace::Cmyk) => {
                return Err(OutputProfileError::Mismatch(OutputSpace::Cmyk));
            }
        })
    }
}

/// A conversion of a run of 16-bit pixels.
trait RowConversion {
    /// Convert the pixels of `src` into `dst`.
    fn convert_row(&self, src: &[u16], dst: &mut [u16]) -> Result<(), String>;
}

impl RowConversion for Conversion {
    fn convert_row(&self, src: &[u16], dst: &mut [u16]) -> Result<(), String> {
        self.convert(src, dst)
    }
}

impl<const N: usize> RowConversion for GridTable<N> {
    fn convert_row(&self, src: &[u16], dst: &mut [u16]) -> Result<(), String> {
        moxcms::TransformExecutor::<u16>::transform(self, src, dst).map_err(|e| e.to_string())
    }
}

/// A row converter: the 16-bit working rows of a conversion.
#[derive(Default)]
struct Rows {
    src: Vec<u16>,
    dst: Vec<u16>,
}

impl Rows {
    /// Convert `src` through `xform` into `dst`, samples of any depth,
    /// through 16-bit samples.
    fn convert<T: Sample>(
        &mut self,
        xform: &impl RowConversion,
        src: &[T],
        dst: &mut [T],
    ) -> Result<(), OutputProfileError> {
        self.src.clear();
        self.src.extend(src.iter().map(|&v| u16::from_sample(v)));
        self.dst.clear();
        self.dst.resize(dst.len(), 0);
        xform
            .convert_row(&self.src, &mut self.dst)
            .map_err(OutputProfileError::Conversion)?;
        for (d, &v) in dst.iter_mut().zip(&self.dst) {
            *d = T::from_sample(v);
        }
        Ok(())
    }
}

/// Convert every row of `bitmap` in place through `xform`, of equal source
/// and destination channels; a pixel of alpha 0 is left 0.
fn convert_in_place<P: Pixel>(
    xform: &impl RowConversion,
    bitmap: &mut Bitmap<P>,
) -> Result<(), OutputProfileError> {
    let live = bitmap.width as usize * P::NCOMPS;
    let mut rows = Rows::default();
    let mut row_in = Vec::with_capacity(live);
    for y in 0..bitmap.height {
        let (row, alpha) = bitmap.row_and_alpha_mut(y);
        let row = &mut row[..live];
        row_in.clear();
        row_in.extend_from_slice(row);
        rows.convert(xform, &row_in, row)?;
        if let Some(alpha) = alpha {
            clear_transparent::<P>(row, alpha);
        }
    }
    Ok(())
}

/// `src` converted through `xform` into a bitmap of pixels `D` built in
/// `storage`, `src`'s alpha plane copied; a pixel of alpha 0 is 0.
fn convert_to<S: Pixel, D: Pixel<Sample = S::Sample>>(
    xform: &impl RowConversion,
    src: &Bitmap<S>,
    storage: raster::BitmapBuffers<S::Sample>,
) -> Result<Bitmap<D>, OutputProfileError> {
    let mut dst = Bitmap::<D>::try_new_filled_in(
        storage,
        src.width,
        src.height,
        1,
        src.has_alpha(),
        S::Sample::default(),
    )
    .map_err(|e| OutputProfileError::Conversion(e.to_string()))?;
    if let (Some(from), Some(to)) = (src.alpha_plane(), dst.alpha_plane_mut()) {
        to.copy_from_slice(from);
    }
    let (s_live, d_live) = (
        src.width as usize * S::NCOMPS,
        src.width as usize * D::NCOMPS,
    );
    let mut rows = Rows::default();
    for y in 0..src.height {
        let (row, alpha) = dst.row_and_alpha_mut(y);
        let row = &mut row[..d_live];
        rows.convert(xform, &src.row_samples(y)[..s_live], row)?;
        if let Some(alpha) = alpha {
            clear_transparent::<D>(row, alpha);
        }
    }
    Ok(dst)
}

/// Set the colour of every pixel of `row` whose `alpha` is 0 to 0.
fn clear_transparent<P: Pixel>(row: &mut [P::Sample], alpha: &[P::Sample]) {
    for (px, &a) in row.chunks_exact_mut(P::NCOMPS).zip(alpha) {
        if a == P::Sample::default() {
            px.fill(P::Sample::default());
        }
    }
}

#[cfg(test)]
mod tests;
