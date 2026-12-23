//! Colour-value conversion through an ICC profile stream (PDF §8.6.5.5).
//!
//! A profile stream's content is parsed once per document into an
//! [`IccProfile`], shared by every stream of equal content and component
//! count, which compiles an [`IccConversion`] per device-to-PCS model its
//! rendering intents select (ISO 32000-1 §8.6.5.8): the `AToB0`, `AToB1`
//! or `AToB2` table of the intent (ICC.1:2022 §8.10.2, `AToB0` standing in
//! for a table the profile lacks), or, in a profile without such tables,
//! its matrix/TRC model.  Each model compiles, per working space, at most
//! once media-relative and once ICC-absolute, and once black-point
//! compensated per source black its intents detect; intents that select
//! the same model, and under compensation the same black, share one
//! conversion.  Perceptual and saturation conversions are compensated
//! whether or not compensation is on, the working space being a version 4
//! profile ([`crate::pcs::black::compensates`]).
//!
//! A gray or RGB matrix/TRC model compiles into the shared shaper tables of
//! `super::super::icc_shaper` for sRGB; for the wide space an RGB one
//! compiles into a 16-bit [`LinearRgb`] through the composite of
//! [`crate::working_space::wide_composite`], and a gray one, whose colours
//! are neutral, into the sRGB shaper, a neutral having the same value in
//! both spaces.  Every form stays within the model: ICC-absolute
//! colorimetry scales the PCS by the source's media white (see
//! [`crate::pcs`]), which folds into an RGB profile's colorants (a gray
//! one's into the colorants of an RGB shaper, its tint not neutral), and
//! black-point compensation maps the PCS by the affine map taking the
//! source black to the PCS origin, which, the colorant matrix being
//! linear, is an affine map of each channel's linear value
//! ([`compensation_maps`]).  The device → PCS table of a one-, three- or
//! four-channel profile (the three of an RGB, Lab, XYZ or other
//! three-component space) compiles into a grid over the device cube
//! evaluated in floating point and interpolated in the simplices of its
//! cells (see [`table`]), which serves both depths.  A profile whose model
//! does not evaluate compiles to its `/Alternate` space when that space
//! takes the same number of components (§8.6.5.5, Table 66), a conversion
//! held per stream ([`IccStream`]), since streams of one content may name
//! different alternates.  Converting a colour value is then a table
//! lookup, a grid interpolation, or a conversion in the alternate space.

use std::sync::{Arc, OnceLock};

use color::Sample;
#[cfg(feature = "gpu-icc")]
use color::grid::CmykGrid;
use moxcms::{ColorProfile, Transform8BitExecutor, Transform16BitExecutor};
use pdf::{ContentKey, Derived, Document, ObjectId};

use super::ColorSpace;
use crate::pcs::model::colorant_matrix;
use crate::resources::icc_shaper::{
    ChannelMap, IDENTITY_MAPS, ProfileConversion, fetch_profile_bytes, mapped_trc, mat_inverse,
};
use crate::working_space::{LinearRgb, wide_composite};
use crate::{ColourIntent, ColourTarget, RenderingIntent, WorkingSpace};

mod table;

use table::PcsAdjustment;

/// The device-to-PCS model of a profile: its matrix/TRC model, or one of
/// its `AToB` tables.  The discriminant indexes the slots of a [`Form`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Model {
    /// The matrix/TRC model of a profile without `AToB` tables.
    Matrix = 0,
    /// `AToB0`, the perceptual table.
    AToB0 = 1,
    /// `AToB1`, the colorimetric table.
    AToB1 = 2,
    /// `AToB2`, the saturation table.
    AToB2 = 3,
}

impl Model {
    /// Every model, by discriminant.
    const ALL: [Self; 4] = [Self::Matrix, Self::AToB0, Self::AToB1, Self::AToB2];

    /// The model `intent` selects in `profile`: the table of the intent
    /// (`AToB1` for both colorimetric intents), `AToB0` when the profile
    /// lacks it, the matrix/TRC model when the profile has no table.
    const fn of(profile: &ColorProfile, intent: RenderingIntent) -> Self {
        let (own, model) = match intent {
            RenderingIntent::Perceptual => (&profile.lut_a_to_b_perceptual, Self::AToB0),
            RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric => {
                (&profile.lut_a_to_b_colorimetric, Self::AToB1)
            }
            RenderingIntent::Saturation => (&profile.lut_a_to_b_saturation, Self::AToB2),
        };
        if own.is_some() {
            model
        } else if profile.lut_a_to_b_perceptual.is_some() {
            Self::AToB0
        } else if profile.lut_a_to_b_colorimetric.is_some()
            || profile.lut_a_to_b_saturation.is_some()
        {
            // No table of the intent nor `AToB0`: the converter reads the
            // model it selects for the intent's own tag.
            model
        } else {
            Self::Matrix
        }
    }

    /// The rendering intent whose table the model is.  The matrix/TRC
    /// model, of every intent, is taken as media-relative.
    const fn intent(self) -> moxcms::RenderingIntent {
        match self {
            Self::Matrix | Self::AToB1 => moxcms::RenderingIntent::RelativeColorimetric,
            Self::AToB0 => moxcms::RenderingIntent::Perceptual,
            Self::AToB2 => moxcms::RenderingIntent::Saturation,
        }
    }
}

/// The forms in which an [`IccProfile`] compiles each [`Model`]: plain,
/// ICC-absolute, and with black-point compensation.  The conversion of
/// model `m` in a plain or ICC-absolute form `f` to working space `w` is
/// held in slot `(w · FORMS + f) · MODELS + m`; the compensated conversion
/// of the model and source black of intent `i`, in slot
/// `(w · FORMS + f) · MODELS + i.index()`, `i` the first intent of equal
/// model and black.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// Media-relative, the model's PCS converted as it is.
    Plain = 0,
    /// ICC-absolute: the PCS scaled by the media white.
    Absolute = 1,
    /// Media-relative with the source black of the intent mapped to the
    /// working space's black, the PCS origin.
    Compensated = 2,
}

/// Number of models, equal to the number of rendering intents, which
/// index the compensated slots.
const MODELS: usize = 4;

const _: () = assert!(MODELS == RenderingIntent::ALL.len());

/// Whether the working spaces are version 4 profiles, whose perceptual and
/// saturation conversions into them compensate the source black
/// ([`crate::pcs::black::compensates`]).
const WORKING_SPACE_V4: bool = true;

/// Number of forms.
const FORMS: usize = 3;

/// Number of conversions an [`IccProfile`] holds: every [`Model`] in
/// every [`Form`] to every working space.
const SLOTS: usize = WorkingSpace::ALL.len() * FORMS * MODELS;

/// The largest black-point luminance compensation leaves alone, that of
/// `L* = 0.1`: the resolution at which a black point is found, so a black
/// within it is the PCS origin and the compensated conversion the plain
/// one.
const BLACK_EPSILON: f64 = 0.1 / 903.3;

/// One ICC profile stream, parsed, and the conversions of its colour
/// values compiled for the rendering intents that use it.
pub(crate) struct IccProfile {
    /// The component count of the colour values converted.
    n: u8,
    /// The parsed profile; `None` when the stream is missing or is not a
    /// profile.
    profile: Option<Arc<ColorProfile>>,
    /// The profile's [`crate::pcs::tag_fingerprint`].
    fingerprint: u64,
    /// The PCS scale of ICC-absolute colorimetry (see
    /// [`crate::pcs::scale_from_white`]); `None` when the media white is
    /// D50, under which ICC-absolute is media-relative colorimetry.
    absolute: Option<[f64; 3]>,
    /// The model each intent selects, by [`RenderingIntent::index`].
    models: [Model; 4],
    /// Whether the profile defines a source black under each intent (see
    /// [`crate::pcs::black::defines_source_black`]), by
    /// [`RenderingIntent::index`]; an intent without one is not
    /// compensated.
    blacks_defined: [bool; 4],
    /// The black-point luminance of the profile as a conversion source
    /// under each intent (see [`crate::pcs::black::source_black`]), by
    /// [`RenderingIntent::index`], detected on first use.
    blacks: [OnceLock<f64>; 4],
    /// The conversion of each slot, compiled from the profile on first
    /// use; `None` when the profile does not convert.
    conversions: [OnceLock<Option<Arc<IccConversion>>>; SLOTS],
}

impl Derived for IccProfile {
    fn heap_bytes(&self) -> usize {
        self.profile.as_deref().map_or(0, |p| {
            size_of::<ColorProfile>() + crate::pcs::profile_heap_bytes(p)
        }) + self
            .conversions
            .iter()
            .filter_map(|c| c.get().cloned().flatten())
            .map(|c| size_of::<IccConversion>() + c.heap_bytes())
            .sum::<usize>()
    }
}

/// One profile stream: the key of its content and of the component count
/// it is read for, by which its [`IccProfile`] is shared, and the
/// conversion through its `/Alternate` space to each working space, made
/// on first use.
struct IccStream {
    key: ContentKey,
    /// The component count the stream is read for: the first asked.
    n: u8,
    /// By [`WorkingSpace::index`]; `None` when the alternate is unusable.
    alternates: [OnceLock<Option<Arc<IccConversion>>>; WorkingSpace::ALL.len()],
}

impl Derived for IccStream {
    fn heap_bytes(&self) -> usize {
        self.alternates
            .iter()
            .filter(|a| a.get().is_some_and(Option::is_some))
            .count()
            * size_of::<IccConversion>()
    }
}

impl IccStream {
    /// The conversion of stream `id` of `doc` through its `/Alternate`
    /// space to `space`, made on first use.
    fn alternate(
        &self,
        doc: &Document,
        id: ObjectId,
        space: WorkingSpace,
    ) -> Option<Arc<IccConversion>> {
        self.alternates[space.index()]
            .get_or_init(|| {
                IccConversion::alternate(doc, id, self.n)
                    .map(|alt| Arc::new(IccConversion::Alternate(alt, space)))
            })
            .clone()
    }
}

impl IccProfile {
    /// The profile of `bytes` for `n`-component values; a profile that
    /// does not parse compiles no conversion of its own.
    fn new(bytes: Option<&[u8]>, n: u8) -> Self {
        let profile = bytes.and_then(|bytes| {
            crate::pcs::guard::parse(bytes)
                .map_err(|e| {
                    log::warn!(
                        "colorspace: ICC profile unreadable ({e}); its alternate space is used"
                    );
                })
                .ok()
        });
        let absolute = profile
            .as_ref()
            .and_then(|p| crate::pcs::scale_from_white(crate::pcs::media_white(p)));
        let models = RenderingIntent::ALL.map(|intent| {
            profile
                .as_ref()
                .map_or(Model::Matrix, |p| Model::of(p, intent))
        });
        let blacks_defined = RenderingIntent::ALL.map(|intent| {
            profile
                .as_ref()
                .is_some_and(|p| crate::pcs::black::defines_source_black(p, intent.cms()))
        });
        Self {
            n,
            profile: profile.map(Arc::new),
            fingerprint: bytes.map_or(0, crate::pcs::tag_fingerprint),
            absolute,
            models,
            blacks_defined,
            blacks: Default::default(),
            conversions: Default::default(),
        }
    }

    /// The slot of the conversion to `target`: the model the rendering
    /// intent selects, ICC-absolute when the intent is and the media white
    /// is not D50; compensated when the conversion into the working space
    /// compensates ([`crate::pcs::black::compensates_into`]: perceptual
    /// and saturation always, relative colorimetry when compensation is
    /// on), the profile defines a black under the intent and that black is
    /// not the PCS origin, held under the first intent of the same model
    /// and black; else plain, into the target's working space.
    fn slot(&self, target: ColourTarget) -> usize {
        let intent = target.intent.intent;
        let model = self.models[intent.index()];
        let (form, index) = match intent {
            RenderingIntent::AbsoluteColorimetric if self.absolute.is_some() => {
                (Form::Absolute, model as usize)
            }
            RenderingIntent::AbsoluteColorimetric => (Form::Plain, model as usize),
            _ if crate::pcs::black::compensates_into(
                WORKING_SPACE_V4,
                intent.cms(),
                target.intent.bpc,
            ) && self.blacks_defined[intent.index()]
                && self.black(intent) > BLACK_EPSILON =>
            {
                let black = self.black(intent).to_bits();
                let first = RenderingIntent::ALL
                    .into_iter()
                    .filter(|&i| {
                        i != RenderingIntent::AbsoluteColorimetric && self.blacks_defined[i.index()]
                    })
                    .find(|&i| self.models[i.index()] == model && self.black(i).to_bits() == black)
                    .unwrap_or(intent);
                (Form::Compensated, first.index())
            }
            _ => (Form::Plain, model as usize),
        };
        (target.space.index() * FORMS + form as usize) * MODELS + index
    }

    /// The black-point luminance of the profile as a conversion source
    /// under `intent`, detected on first use; 0 without a profile, or when
    /// detection fails, which is logged.
    fn black(&self, intent: RenderingIntent) -> f64 {
        *self.blacks[intent.index()].get_or_init(|| {
            let Some(profile) = &self.profile else {
                return 0.0;
            };
            crate::pcs::black::source_black(profile, intent.cms())
                .map_err(|e| {
                    log::warn!(
                        "colorspace: ICC black point not found, converting without \
                         black-point compensation: {e}"
                    );
                })
                .unwrap_or(0.0)
        })
    }

    /// The conversion of the profile's colour values to `target`,
    /// compiled on first use, after which `grew` runs; `alternate`
    /// supplies the conversion of a profile without one of its own.
    fn conversion(
        &self,
        target: ColourTarget,
        alternate: impl FnOnce() -> Option<Arc<IccConversion>>,
        grew: impl FnOnce(),
    ) -> Option<Arc<IccConversion>> {
        let slot = self.slot(target);
        let mut compiled = false;
        let conversion = self.conversions[slot]
            .get_or_init(|| {
                compiled = true;
                self.compile(slot).map(Arc::new)
            })
            .clone();
        if compiled {
            grew();
        }
        conversion.or_else(alternate)
    }

    /// Compile the conversion of `slot` from the profile.  `None` when
    /// there is no profile, or its model does not evaluate for `n`
    /// components, which is logged.
    fn compile(&self, slot: usize) -> Option<IccConversion> {
        let profile = self.profile.as_ref()?;
        let form = [Form::Plain, Form::Absolute, Form::Compensated][slot / MODELS % FORMS];
        let (model, black) = if form == Form::Compensated {
            let intent = RenderingIntent::ALL[slot % MODELS];
            (self.models[intent.index()], self.black(intent))
        } else {
            (Model::ALL[slot % MODELS], 0.0)
        };
        let space = WorkingSpace::ALL[slot / (MODELS * FORMS)];
        let conversion = if model == Model::Matrix {
            match form {
                Form::Plain => matrix_conversion(profile, self.n, space, IDENTITY_MAPS),
                Form::Absolute => {
                    let scale = self.absolute?;
                    if self.n == 1 {
                        absolute_gray(profile, scale, space)
                    } else {
                        let mut scaled = ColorProfile::clone(profile);
                        crate::pcs::scale_colorants(&mut scaled, scale.map(f64::recip));
                        matrix_conversion(&scaled, self.n, space, IDENTITY_MAPS)
                    }
                }
                Form::Compensated => compensation_maps(profile, black)
                    .and_then(|maps| matrix_conversion(profile, self.n, space, maps)),
            }
        } else {
            let adjustment = match form {
                Form::Plain => PcsAdjustment::None,
                Form::Absolute => PcsAdjustment::Absolute(self.absolute?),
                Form::Compensated => PcsAdjustment::Compensated(black),
            };
            match self.n {
                1 => tabulated::<1>(profile, model.intent(), adjustment, space),
                3 => tabulated::<3>(profile, model.intent(), adjustment, space),
                4 => tabulated::<4>(profile, model.intent(), adjustment, space),
                _ => None,
            }
        };
        if conversion.is_none() {
            log::debug!(
                "colorspace: the ICC profile's {model:?} model does not convert {} components",
                self.n
            );
        }
        conversion
    }

    /// Whether the profile's colour values convert as those of the device
    /// space of the same component count under every intent: one
    /// conversion serves every intent, with compensation on or off, and it
    /// is device-equivalent (see [`IccConversion::is_device_equivalent`]).
    fn is_device_equivalent(
        &self,
        alternate: impl FnOnce() -> Option<Arc<IccConversion>>,
        grew: impl FnOnce(),
    ) -> bool {
        let first = ColourIntent::INITIAL;
        let first = ColourTarget::new(first, WorkingSpace::Srgb);
        let one = RenderingIntent::ALL.iter().all(|&intent| {
            [false, true].iter().all(|&bpc| {
                self.slot(ColourTarget::new(
                    ColourIntent::new(intent, bpc),
                    WorkingSpace::Srgb,
                )) == self.slot(first)
            })
        });
        one && self
            .conversion(first, alternate, grew)
            .is_some_and(|conv| conv.is_device_equivalent())
    }
}

/// The conversion of `profile`'s `N`-channel device → PCS table to
/// `space`, tabulated ([`table::tabulate`]), as a transform whose 8- and
/// 16-bit executors are the one grid.
fn tabulated<const N: usize>(
    profile: &ColorProfile,
    intent: moxcms::RenderingIntent,
    adjustment: PcsAdjustment,
    space: WorkingSpace,
) -> Option<IccConversion> {
    let grid = Arc::new(table::tabulate::<N>(profile, intent, adjustment, space)?);
    let bytes = grid.heap_bytes();
    let xform16: Arc<Transform16BitExecutor> = grid.clone();
    #[cfg(feature = "gpu-icc")]
    let device = DeviceGrid {
        table: (Arc::clone(&grid) as Arc<dyn std::any::Any + Send + Sync>)
            .downcast()
            .ok(),
        grid: OnceLock::new(),
    };
    Some(IccConversion::Transform {
        n: u8::try_from(N).ok()?,
        xform: grid,
        bytes,
        xform16,
        #[cfg(feature = "gpu-icc")]
        device,
    })
}

/// The conversion of the gray (`n = 1`) or RGB (`n = 3`) matrix/TRC
/// `profile` to `space`, each channel's linear value mapped by its entry
/// of `maps`: a shaper, or for an RGB profile to the wide space a
/// [`LinearRgb`].  `None` for a profile of another component count, or
/// one whose tags do not evaluate.
fn matrix_conversion(
    profile: &ColorProfile,
    n: u8,
    space: WorkingSpace,
    maps: [ChannelMap; 3],
) -> Option<IccConversion> {
    let shaper = ProfileConversion::from_profile_mapped(profile, maps);
    match (&shaper, n, space) {
        (ProfileConversion::Gray(_), 1, _) | (ProfileConversion::Rgb(_), 3, WorkingSpace::Srgb) => {
            Some(IccConversion::Shaper(shaper))
        }
        (ProfileConversion::Rgb(_), 3, WorkingSpace::Wide) => {
            wide_rgb(profile, maps).map(IccConversion::Wide)
        }
        _ => None,
    }
}

/// The channel maps of black-point compensation of the matrix/TRC
/// `profile` whose black is the neutral `k · D50`, which realise the PCS
/// map `X ↦ (X − k · D50) / (1 − k)` of [`table::PcsAdjustment`].  A gray
/// profile's PCS is `TRC(v) · D50`, so its linear value maps by
/// `l ↦ (l − k) / (1 − k)`; an RGB profile's is `M · l`, `M` its colorant
/// matrix, so channel `c` maps by `l ↦ (l − k · o_c) / (1 − k)` with
/// `o = M⁻¹ · D50`.  `None` for an RGB profile whose colorant matrix is
/// singular.
fn compensation_maps(profile: &ColorProfile, k: f64) -> Option<[ChannelMap; 3]> {
    let scale = 1.0 / (1.0 - k);
    if profile.color_space == moxcms::DataColorSpace::Gray {
        return Some([[scale, -k * scale]; 3]);
    }
    let inverse = mat_inverse(&colorant_matrix(profile))?;
    let d50 = crate::pcs::D50;
    Some(inverse.map(|row| {
        let o = row[2].mul_add(d50[2], row[0].mul_add(d50[0], row[1] * d50[1]));
        [scale, -k * o * scale]
    }))
}

/// The ICC-absolute conversion to `space` of the gray matrix/TRC
/// `profile`, whose PCS scale is `scale` (`D50 / w`): the RGB matrix/TRC
/// profile with the gray tone curve on every channel and the colorants of
/// the sRGB working space scaled by `w / D50`, which maps the gray `v` on every channel to
/// the absolute PCS `w · TRC(v)` of `v`.  `None` for a profile that is not
/// a gray TRC one.
fn absolute_gray(
    profile: &ColorProfile,
    scale: [f64; 3],
    space: WorkingSpace,
) -> Option<IccConversion> {
    let trc = profile
        .gray_trc
        .as_ref()
        .filter(|_| profile.pcs == moxcms::DataColorSpace::Xyz)?;
    let mut rgb = WorkingSpace::Srgb.profile();
    rgb.red_trc = Some(trc.clone());
    rgb.green_trc = Some(trc.clone());
    rgb.blue_trc = Some(trc.clone());
    crate::pcs::scale_colorants(&mut rgb, scale.map(f64::recip));
    match space {
        WorkingSpace::Srgb => {
            let conversion = ProfileConversion::from_profile(&rgb);
            matches!(conversion, ProfileConversion::Rgb(_))
                .then_some(IccConversion::GrayAbsolute(conversion))
        }
        WorkingSpace::Wide => wide_rgb(&rgb, IDENTITY_MAPS).map(IccConversion::WideGray),
    }
}

/// The 16-bit conversion to the wide space of the RGB matrix/TRC
/// `profile`: each tone curve tabulated at every 16-bit level, its linear
/// value mapped by its entry of `maps`, then the composite of
/// [`wide_composite`].  `None` when a tag is missing, the colorant matrix
/// is singular or a curve does not evaluate.
fn wide_rgb(profile: &ColorProfile, maps: [ChannelMap; 3]) -> Option<Arc<LinearRgb>> {
    let trcs = [&profile.red_trc, &profile.green_trc, &profile.blue_trc];
    let colorants = colorant_matrix(profile);
    // A singular colorant matrix covers the all-zero default of absent tags.
    mat_inverse(&colorants).map(drop)?;
    let mut tables: Vec<Arc<[f32]>> = Vec::with_capacity(3);
    for (i, trc) in trcs.iter().enumerate() {
        let trc = trc.as_ref()?;
        let shared = (0..i).find(|&j| {
            trcs[j].as_ref() == Some(trc) && maps[j].map(f64::to_bits) == maps[i].map(f64::to_bits)
        });
        let table = match shared {
            Some(j) => Arc::clone(&tables[j]),
            None => LinearRgb::table(|x| mapped_trc(trc, maps[i], x))?,
        };
        tables.push(table);
    }
    let linear: [Arc<[f32]>; 3] = tables.try_into().ok()?;
    Some(Arc::new(LinearRgb::new(
        linear,
        &wide_composite(&colorants),
    )))
}

/// The grid of a tabulated four-channel conversion and its [`CmykGrid`],
/// made on first use.
#[cfg(feature = "gpu-icc")]
#[derive(Default)]
pub(crate) struct DeviceGrid {
    /// The conversion's table; `None` for a conversion not tabulated on
    /// four inputs.
    table: Option<Arc<crate::pcs::grid::GridTable<4>>>,
    grid: OnceLock<Option<Arc<CmykGrid>>>,
}

/// The compiled conversion to a working space of one ICC profile stream
/// for colour values of its declared component count under one
/// device-to-PCS model.
pub(crate) enum IccConversion {
    /// A gray (`n = 1`) or RGB (`n = 3`) matrix/TRC profile, to sRGB; a
    /// gray one to either space.
    Shaper(ProfileConversion),
    /// An RGB matrix/TRC profile, to the wide space.
    Wide(Arc<LinearRgb>),
    /// A gray matrix/TRC profile under ICC-absolute colorimetry, to the
    /// wide space: as [`Self::GrayAbsolute`].
    WideGray(Arc<LinearRgb>),
    /// A gray matrix/TRC profile under ICC-absolute colorimetry: an RGB
    /// shaper evaluated at the gray value on every channel (see
    /// [`absolute_gray`]).  The converter maps a gray source to a neutral,
    /// whatever the media white, so the tint of that white is carried by
    /// the colorants of this shaper instead.
    GrayAbsolute(ProfileConversion),
    /// A tabulated device → PCS table of `n` channels (1, 3 or 4): the
    /// grid, as an 8-bit executor whose source pixel holds `n` channels
    /// and as its 16-bit counterpart.
    Transform {
        n: u8,
        xform: Arc<Transform8BitExecutor>,
        /// Bytes the grid holds on the heap.
        bytes: usize,
        /// The grid as the 16-bit executor.
        xform16: Arc<Transform16BitExecutor>,
        /// The grid of a tabulated four-channel conversion, for the
        /// device conversion (see [`Self::cmyk_grid`]).
        #[cfg(feature = "gpu-icc")]
        device: DeviceGrid,
    },
    /// A profile with no conversion of its own: the `/Alternate` space of
    /// the stream, a device or CIE-based space of the same component count,
    /// converting to the working space given.
    Alternate(ColorSpace, WorkingSpace),
}

impl IccConversion {
    /// The conversion of profile stream `id` for `n`-component values to
    /// `target`, compiled on first use and shared for the lifetime of
    /// `doc`.  `None` when neither the profile nor the `/Alternate` space
    /// converts `n` components.
    pub(crate) fn load(
        doc: &Document,
        id: ObjectId,
        n: u8,
        target: ColourTarget,
    ) -> Option<Arc<Self>> {
        let (stream, profile) = Self::profile(doc, id, n)?;
        profile.conversion(
            target,
            || stream.alternate(doc, id, target.space),
            || doc.reweigh_from_content(stream.key, &profile),
        )
    }

    /// Whether profile stream `id` converts `n`-component values as the
    /// device space of `n` components does under every intent.
    pub(super) fn is_device_equivalent_stream(doc: &Document, id: ObjectId, n: u8) -> bool {
        Self::profile(doc, id, n).is_some_and(|(stream, profile)| {
            profile.is_device_equivalent(
                || stream.alternate(doc, id, WorkingSpace::Srgb),
                || doc.reweigh_from_content(stream.key, &profile),
            )
        })
    }

    /// Whether profile stream `id` converts `n`-component values through
    /// the same conversion under the intents `a` and `b`: both select the
    /// same model, media-relative or ICC-absolute alike.
    pub(super) fn converts_alike(
        doc: &Document,
        id: ObjectId,
        n: u8,
        a: ColourIntent,
        b: ColourIntent,
    ) -> bool {
        let srgb = |intent| ColourTarget::new(intent, WorkingSpace::Srgb);
        Self::profile(doc, id, n).is_none_or(|(_, p)| p.slot(srgb(a)) == p.slot(srgb(b)))
    }

    /// The profile of stream `id` for `n`-component values, parsed, and its
    /// [`crate::pcs::tag_fingerprint`]; `None` when the stream is not a
    /// profile.
    pub(crate) fn source_profile(
        doc: &Document,
        id: ObjectId,
        n: u8,
    ) -> Option<(Arc<ColorProfile>, u64)> {
        let (_, profile) = Self::profile(doc, id, n)?;
        Some((Arc::clone(profile.profile.as_ref()?), profile.fingerprint))
    }

    /// Profile stream `id` of `doc` and its parsed content, shared by every
    /// stream of equal content read for the same component count: `n`,
    /// or the count the stream was first read for.
    fn profile(doc: &Document, id: ObjectId, n: u8) -> Option<(Arc<IccStream>, Arc<IccProfile>)> {
        let mut fetched = None;
        let stream = doc.derived(id, || {
            let bytes = fetch_profile_bytes(doc, id);
            let key = bytes.as_deref().map_or_else(
                || ContentKey::of(&[&[n]]),
                |bytes| ContentKey::of(&[&[n], bytes]),
            );
            fetched = Some(bytes);
            Some(IccStream {
                key,
                n,
                alternates: Default::default(),
            })
        })?;
        let profile = doc.derived_from_content(stream.key, || {
            let bytes = fetched
                .take()
                .unwrap_or_else(|| fetch_profile_bytes(doc, id));
            Some(IccProfile::new(bytes.as_deref(), stream.n))
        })?;
        Some((stream, profile))
    }

    /// The `/Alternate` space of profile stream `id` when it is a device,
    /// `CalGray`, `CalRGB` or Lab space of `n` components.  Spaces that
    /// convert through another space (ICC-based, Indexed, Separation,
    /// `DeviceN`) are excluded, so an alternate cannot lead back to this
    /// profile.
    fn alternate(doc: &Document, id: ObjectId, n: u8) -> Option<ColorSpace> {
        let obj = doc.get_object(id).ok()?;
        let alt = obj.as_ref().as_stream()?.dict.get(b"Alternate")?;
        let space = super::resolve(doc, alt);
        let usable = space.ncomponents() == usize::from(n)
            && matches!(
                space,
                ColorSpace::DeviceGray
                    | ColorSpace::DeviceRgb
                    | ColorSpace::DeviceCmyk
                    | ColorSpace::Cal(_)
                    | ColorSpace::Lab(_)
            );
        if !usable {
            log::debug!("colorspace: ICCBased /Alternate {space:?} unusable for /N {n}");
        }
        usable.then_some(space)
    }

    /// Compile profile `bytes` for `n`-component values to `target`
    /// without consulting a cache.
    pub(crate) fn compile(bytes: &[u8], n: u8, target: ColourTarget) -> Option<Arc<Self>> {
        IccProfile::new(Some(bytes), n).conversion(target, || None, || ())
    }

    /// The [`CmykGrid`] of a tabulated four-channel conversion, made on
    /// first use and shared: the conversion of 8-bit samples of every
    /// evaluator of the grid is this conversion's.  `None` for any other
    /// conversion.
    #[cfg(feature = "gpu-icc")]
    pub(crate) fn cmyk_grid(&self) -> Option<Arc<CmykGrid>> {
        let Self::Transform {
            n: 4,
            device:
                DeviceGrid {
                    table: Some(table),
                    grid,
                },
            ..
        } = self
        else {
            return None;
        };
        grid.get_or_init(|| table.cmyk_grid().map(Arc::new)).clone()
    }

    /// Bytes the conversion holds on the heap, beside the parsed profile
    /// of a converter transform's recipe, which the profile counts.
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Shaper(c) | Self::GrayAbsolute(c) => c.heap_bytes(),
            Self::Wide(l) | Self::WideGray(l) => size_of::<LinearRgb>() + l.heap_bytes(),
            Self::Transform {
                bytes,
                #[cfg(feature = "gpu-icc")]
                device,
                ..
            } => {
                #[cfg(feature = "gpu-icc")]
                let device = device
                    .grid
                    .get()
                    .and_then(Option::as_deref)
                    .map_or(0, CmykGrid::heap_bytes);
                #[cfg(not(feature = "gpu-icc"))]
                let device = 0;
                bytes + device
            }
            Self::Alternate(..) => 0,
        }
    }

    /// Whether this conversion yields the device conversion of the same
    /// component count: a shaper profile equal to sRGB at 8 bits, or a
    /// device `/Alternate` space.
    pub(crate) const fn is_device_equivalent(&self) -> bool {
        matches!(
            self,
            Self::Shaper(ProfileConversion::Gray(None) | ProfileConversion::Rgb(None))
                | Self::Alternate(
                    ColorSpace::DeviceGray | ColorSpace::DeviceRgb | ColorSpace::DeviceCmyk,
                    _
                )
        )
    }

    /// Convert interleaved 8-bit pixels of `n` channels in `src` to the
    /// sRGB bytes of `dst`, which holds three bytes per pixel.  `None` for
    /// a conversion that is not a transform, a length mismatch, or a
    /// transform failure.
    pub(crate) fn transform_pixels(&self, src: &[u8], dst: &mut [u8]) -> Option<()> {
        let Self::Transform { n, xform, .. } = self else {
            return None;
        };
        let n = usize::from(*n);
        if !src.len().is_multiple_of(n) || dst.len() != src.len() / n * 3 {
            return None;
        }
        xform
            .transform(src, dst)
            .map_err(|e| log::debug!("colorspace: ICC transform execution failed: {e}"))
            .ok()
    }

    /// Convert normalised components to the working space at the depth of
    /// `S`.
    /// Components are quantised to that depth for the transform, which is
    /// the 8-bit or the 16-bit one; the shaper evaluates at that depth (see
    /// `ProfileConversion::convert_components_at`).  `None` when `comps`
    /// does not hold the compiled component count or the transform fails.
    pub(crate) fn convert<S: Sample>(&self, doc: &Document, comps: &[f64]) -> Option<[S; 3]> {
        match self {
            Self::Alternate(space, working) => {
                // An alternate is a device or CIE-based space, whose conversion
                // is independent of the intent.
                (comps.len() == space.ncomponents()).then(|| {
                    space.convert(
                        doc,
                        ColourTarget::new(ColourIntent::INITIAL, *working),
                        comps,
                    )
                })
            }
            Self::Shaper(shaper) => shaper.convert_components_at(comps),
            Self::GrayAbsolute(shaper) => match *comps {
                [v] => shaper.convert_components_at(&[v, v, v]),
                _ => None,
            },
            Self::Wide(wide) => match *comps {
                [r, g, b] => Some(
                    wide.convert([r, g, b].map(u16::from_unit))
                        .map(S::from_sample),
                ),
                _ => None,
            },
            Self::WideGray(wide) => match *comps {
                [v] => Some(wide.convert([u16::from_unit(v); 3]).map(S::from_sample)),
                _ => None,
            },
            Self::Transform {
                n, xform, xform16, ..
            } => {
                if comps.len() != usize::from(*n) {
                    return None;
                }
                if S::DEPTH == color::SampleDepth::Eight {
                    return run(&**xform, comps).map(|rgb| rgb.map(S::from_u8));
                }
                run(&**xform16, comps).map(|rgb| rgb.map(|v| S::from_unit(v.to_unit())))
            }
        }
    }

    /// [`Self::transform_pixels`] at 16 bits, through the 16-bit executor.
    /// `None` for a conversion that is not a transform, a length mismatch,
    /// or a transform that fails.
    pub(crate) fn transform_pixels16(&self, src: &[u16], dst: &mut [u16]) -> Option<()> {
        let Self::Transform { n, xform16, .. } = self else {
            return None;
        };
        let n = usize::from(*n);
        if !src.len().is_multiple_of(n) || dst.len() != src.len() / n * 3 {
            return None;
        }
        xform16
            .transform(src, dst)
            .map_err(|e| log::debug!("colorspace: ICC transform execution failed: {e}"))
            .ok()
    }
}

/// Run `xform` on the normalised components `comps`, quantised to its
/// sample type: one pixel of `comps.len()` channels to one sRGB pixel.
/// `None` when the transform fails.
fn run<S: Sample>(
    xform: &(dyn moxcms::TransformExecutor<S> + Send + Sync),
    comps: &[f64],
) -> Option<[S; 3]> {
    let mut src = [S::default(); 4];
    for (dst, &c) in src.iter_mut().zip(comps) {
        *dst = S::from_unit(c);
    }
    let mut rgb = [S::default(); 3];
    xform
        .transform(&src[..comps.len()], &mut rgb)
        .map_err(|e| log::debug!("colorspace: ICC transform execution failed: {e}"))
        .ok()?;
    Some(rgb)
}

#[cfg(test)]
mod tests;
