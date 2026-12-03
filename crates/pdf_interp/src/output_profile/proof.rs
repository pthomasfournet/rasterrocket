//! Soft proofing: a page painted as the process ink of a press, converted
//! to a display space through the press's profile.
//!
//! A [`SoftProof`] pairs a CMYK press profile, the output intent a
//! document was prepared for, with the display space the proof is shown
//! in: the working space, or an RGB or gray output profile.  The page is
//! painted on an ink canvas whose colours not given as ink are separated
//! by the press profile ([`OutputProfile::separation`]), so the finished
//! CMYK canvas holds the ink the press would print.  The proof converts
//! that ink to the display: the press's device → PCS conversion under
//! relative colorimetry, then the display's PCS → device conversion under
//! relative colorimetry, without black-point compensation.  Under
//! [`ProofIntent::AbsoluteColorimetric`] the relative PCS is scaled
//! between the two by the ratio of the press's media white to the
//! display's ([`crate::pcs::absolute_scale`]), which reproduces the paper
//! white and the press's black as measured.
//!
//! Each leg is the profile's table for relative colorimetry, else its
//! matrix/TRC model ([`DeviceModel`]), the working space being the sRGB
//! matrix/TRC model.  The conversion is evaluated in floating point at the
//! nodes of a grid over the ink cube of at most [`PROOF_GRID`] nodes along
//! each axis, its cells subdividing those of the press's CLUT ([`spans`]),
//! once per proof intent, and interpolated in the 4-simplex of each pixel.

use std::sync::{Arc, OnceLock};

use color::{Cmyk8, Cmyk16, Gray8, Gray16, Rgb8, Rgb16};
use moxcms::ColorProfile;

use super::{OutputProfile, OutputProfileError, OutputSpace, convert_to};
use crate::intent::ProofIntent;
use crate::pcs::black::layout_of;
use crate::pcs::grid::{GridTable, NodeRange};
use crate::pcs::lut::Direction;
use crate::pcs::model::DeviceModel;
use crate::renderer::{CanvasBuffers, FinishedCanvas};

/// The most cells along each ink axis of a proof's table.
const SPAN: u32 = 32;

/// The most nodes along each ink axis of a proof's table.
pub const PROOF_GRID: usize = SPAN as usize + 1;

/// The cells of a proof's table along each ink axis of a press whose CLUT
/// has `grid[i]` nodes along input `i`: the largest multiple of the CLUT's
/// cells of at most [`SPAN`], so that no cell of the table straddles a
/// node of the CLUT, along which the press's table has kinks; [`SPAN`]
/// for a CLUT of more cells or none.
fn spans(grid: Option<&[usize]>) -> [u32; 4] {
    std::array::from_fn(|i| {
        grid.and_then(|g| g.get(i))
            .and_then(|&g| u32::try_from(g.checked_sub(1)?).ok())
            .filter(|&cells| (1..=SPAN).contains(&cells))
            .map_or(SPAN, |cells| SPAN / cells * cells)
    })
}

/// A tabulated proof conversion, or why it could not be built.
type Tabulated = Result<Arc<GridTable<4>>, OutputProfileError>;

/// The conversion of a press's process ink to a display space.
pub struct SoftProof {
    press: Arc<OutputProfile>,
    display: Option<Arc<OutputProfile>>,
    tables: [OnceLock<Tabulated>; ProofIntent::ALL.len()],
}

impl std::fmt::Debug for SoftProof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SoftProof")
            .field("press", &self.press)
            .field("display", &self.display)
            .finish_non_exhaustive()
    }
}

impl SoftProof {
    /// The proof of the CMYK `press` on `display`, an RGB or gray output
    /// profile, or the working space when `None`.
    ///
    /// # Errors
    ///
    /// [`OutputProfileError::Mismatch`] when `press` is not CMYK or
    /// `display` is.
    pub fn new(
        press: Arc<OutputProfile>,
        display: Option<Arc<OutputProfile>>,
    ) -> Result<Self, OutputProfileError> {
        if press.space() != OutputSpace::Cmyk {
            return Err(OutputProfileError::Mismatch(press.space()));
        }
        if let Some(display) = &display
            && display.space() == OutputSpace::Cmyk
        {
            return Err(OutputProfileError::Mismatch(OutputSpace::Cmyk));
        }
        Ok(Self {
            press,
            display,
            tables: std::array::from_fn(|_| OnceLock::new()),
        })
    }

    /// The press profile.
    #[must_use]
    pub const fn press(&self) -> &Arc<OutputProfile> {
        &self.press
    }

    /// The display's output profile; `None` for the working space.
    #[must_use]
    pub const fn display(&self) -> Option<&Arc<OutputProfile>> {
        self.display.as_ref()
    }

    /// Tabulate the conversion of `intent`, unless already tabulated.
    ///
    /// # Errors
    ///
    /// [`OutputProfileError::Transform`] when a conversion of the chain
    /// cannot be built, or [`OutputProfileError::Conversion`] when it
    /// fails; the error is kept and returned again on every later call.
    pub fn prepare(&self, intent: ProofIntent) -> Result<(), OutputProfileError> {
        self.table(intent).map(drop)
    }

    /// The table of `intent`, tabulated on first use.
    fn table(&self, intent: ProofIntent) -> Tabulated {
        self.tables[intent.index()]
            .get_or_init(|| self.tabulate(intent).map(Arc::new))
            .clone()
    }

    /// The display profile and its media white.
    fn display_profile(&self) -> (ColorProfile, moxcms::Xyzd) {
        self.display.as_ref().map_or_else(
            || {
                let mut srgb = ColorProfile::new_srgb();
                srgb.cicp = None;
                (srgb, crate::pcs::d50())
            },
            |p| (p.profile.clone(), crate::pcs::media_white(&p.profile)),
        )
    }

    /// Evaluate the conversion of `intent` at every node of the grid: the
    /// press's ink to the relative PCS, scaled to the display's media white
    /// under absolute colorimetry, to the display's values.
    fn tabulate(&self, intent: ProofIntent) -> Result<GridTable<4>, OutputProfileError> {
        let error = |reason: &str| OutputProfileError::Transform {
            intent: intent.rendering_intent(),
            reason: reason.to_owned(),
        };
        let press = &self.press.profile;
        let (display, display_white) = self.display_profile();
        let scale = intent
            .simulates_paper()
            .then(|| crate::pcs::absolute_scale(crate::pcs::media_white(press), display_white))
            .flatten()
            .unwrap_or([1.0; 3]);
        let relative = moxcms::RenderingIntent::RelativeColorimetric;
        let to_pcs = DeviceModel::new(press, relative, Direction::ToPcs, 4)
            .ok_or_else(|| error("the press profile has no device-to-PCS model it reads"))?;
        let spans = spans(match &to_pcs {
            DeviceModel::Table(lut) => lut.clut_grid(),
            DeviceModel::Matrix(_) => None,
        });
        let channels = layout_of(&display).1;
        let to_display = DeviceModel::new(&display, relative, Direction::ToDevice, channels)
            .ok_or_else(|| error("the display profile has no PCS-to-device model it reads"))?;
        GridTable::tabulate_shaped(spans, None, NodeRange::Unit, channels, |ink, out| {
            for (px, o) in ink
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out.chunks_exact_mut(channels))
            {
                let xyz = to_pcs.to_pcs(px);
                let xyz = std::array::from_fn(|i| xyz[i] * scale[i]);
                if !to_display.to_device(xyz, o) {
                    return Err(error("a display tone curve does not invert"));
                }
            }
            Ok(())
        })
    }

    /// The 16-bit ink pixels `src` converted to the display's values in
    /// `dst` under `intent`.
    #[cfg(test)]
    pub(crate) fn convert16(
        &self,
        intent: ProofIntent,
        src: &[u16],
        dst: &mut [u16],
    ) -> Result<(), OutputProfileError> {
        let table = self.table(intent)?;
        moxcms::TransformExecutor::<u16>::transform(&*table, src, dst)
            .map_err(|e| OutputProfileError::Conversion(e.to_string()))
    }

    /// `canvas`, a page painted as the press's ink, converted to the
    /// display under `intent` at the ink's depth: into an RGB canvas for
    /// the working space or an RGB display profile, a gray one for a gray
    /// profile, built in `buffers`, into which the ink canvas's storage is
    /// then reclaimed.
    ///
    /// # Errors
    ///
    /// [`OutputProfileError::Mismatch`] for a canvas that is not CMYK; the
    /// errors of [`Self::prepare`]; [`OutputProfileError::Conversion`]
    /// when the display canvas cannot be allocated.
    pub fn convert(
        &self,
        canvas: FinishedCanvas,
        intent: ProofIntent,
        buffers: &mut CanvasBuffers,
    ) -> Result<FinishedCanvas, OutputProfileError> {
        let table = self.table(intent)?;
        let table = &*table;
        let gray = table.channels() == 1;
        Ok(match canvas {
            FinishedCanvas::Cmyk8(cmyk) if gray => {
                let storage = buffers.gray.take_for(cmyk.has_alpha());
                let out = convert_to::<Cmyk8, Gray8>(table, &cmyk, storage)?;
                buffers.cmyk.reclaim(cmyk);
                FinishedCanvas::Gray8(out)
            }
            FinishedCanvas::Cmyk8(cmyk) => {
                let storage = buffers.rgb.take_for(cmyk.has_alpha());
                let out = convert_to::<Cmyk8, Rgb8>(table, &cmyk, storage)?;
                buffers.cmyk.reclaim(cmyk);
                FinishedCanvas::Rgb8(out)
            }
            FinishedCanvas::Cmyk16(cmyk) if gray => {
                let storage = buffers.gray16.take_for(cmyk.has_alpha());
                let out = convert_to::<Cmyk16, Gray16>(table, &cmyk, storage)?;
                buffers.cmyk16.reclaim(cmyk);
                FinishedCanvas::Gray16(out)
            }
            FinishedCanvas::Cmyk16(cmyk) => {
                let storage = buffers.rgb16.take_for(cmyk.has_alpha());
                let out = convert_to::<Cmyk16, Rgb16>(table, &cmyk, storage)?;
                buffers.cmyk16.reclaim(cmyk);
                FinishedCanvas::Rgb16(out)
            }
            _ => return Err(OutputProfileError::Mismatch(OutputSpace::Cmyk)),
        })
    }
}

#[cfg(test)]
mod tests;
