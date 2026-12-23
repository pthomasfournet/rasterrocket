//! The conversion of working-space values to the device values of an RGB
//! or gray output profile.
//!
//! The source is the working space with the intent's adjustments folded
//! in (see [`super::source`]): a matrix/TRC profile whose 16-bit value `v`
//! maps to the PCS as `M · lin(v)`.  The destination converts by the
//! PCS → device model of the intent ([`DeviceModel`]):
//!
//! - an RGB matrix/TRC destination of colorant matrix `D` through a
//!   [`LinearRgb`]: `lin(v)` looked up per component, the composite
//!   `D⁻¹ · M` in `f32`, and each destination curve inverted at 16-bit
//!   precision;
//! - a gray matrix/TRC destination through the luminance row of `M` and
//!   the inverse of its gray curve;
//! - a destination converting through a PCS → device table tabulated on a
//!   grid of [`GRID_SPAN`] cells along each working-space axis, each node
//!   the table evaluated in floating point at the node's exact PCS value,
//!   interpolated in the simplices of its cells ([`GridTable`]).

use std::sync::Arc;

use moxcms::{ColorProfile, RenderingIntent, TransformExecutor};

use crate::pcs::grid::GridTable;
use crate::pcs::lut::Direction;
use crate::pcs::model::{DeviceModel, MatrixModel, colorant_matrix};
use crate::resources::icc_shaper::{eval_trc, mat_inverse, mat_mul};
use crate::working_space::{LinearRgb, invert16};

/// The number of cells along each working-space axis of a tabulated
/// conversion.
const GRID_SPAN: u32 = 64;

/// A compiled conversion of 16-bit working-space values to device values.
pub(super) enum Conversion {
    /// To an RGB matrix/TRC destination.
    Rgb(LinearRgb),
    /// To a gray matrix/TRC destination.
    Gray(GrayConversion),
    /// Through a PCS → device table.
    Grid(GridTable<3>),
}

/// The conversion of 16-bit working-space values to a gray matrix/TRC
/// destination: the luminance of the linear components, then the level at
/// which the destination's curve reaches it.
pub(super) struct GrayConversion {
    /// The linear value of every 16-bit level of the source.
    linear: Arc<[f32]>,
    /// The luminance row of the source's colorant matrix.
    row: [f32; 3],
    /// The destination's gray curve at every 16-bit level.
    curve: Arc<[f32]>,
}

impl Conversion {
    /// The conversion from `source`, the working space as a matrix/TRC
    /// profile, to the RGB or gray `dest` of `channels` channels under
    /// `intent`.
    ///
    /// # Errors
    ///
    /// The source is not a matrix/TRC profile, or the destination's model
    /// of the intent is malformed, does not invert, or has another number
    /// of channels.
    pub(super) fn new(
        source: &ColorProfile,
        dest: &ColorProfile,
        intent: RenderingIntent,
        channels: usize,
    ) -> Result<Self, String> {
        let trc = source
            .red_trc
            .as_ref()
            .ok_or("the working space lacks a tone curve")?;
        let colorants = colorant_matrix(source);
        let model = DeviceModel::new(dest, intent, Direction::ToDevice, channels)
            .ok_or("the profile has no PCS-to-device model of the intent it reads")?;
        let linear =
            || LinearRgb::table(|x| eval_trc(trc, x)).ok_or("a tone curve does not evaluate");
        match model {
            DeviceModel::Matrix(m) => Self::matrix(&m, linear()?, &colorants),
            DeviceModel::Table(_) => {
                let xyz_of = |node: &[f64]| -> Result<[f64; 3], String> {
                    let lin: Vec<f64> = node
                        .iter()
                        .map(|&v| eval_trc(trc, v).ok_or("a tone curve does not evaluate"))
                        .collect::<Result<_, _>>()?;
                    Ok(colorants
                        .map(|row| row[2].mul_add(lin[2], row[0].mul_add(lin[0], row[1] * lin[1]))))
                };
                GridTable::tabulate(GRID_SPAN, channels, |nodes, out| {
                    for (node, o) in nodes
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(out.chunks_exact_mut(channels))
                    {
                        if !model.to_device(xyz_of(node)?, o) {
                            return Err("a tone curve does not invert".to_owned());
                        }
                    }
                    Ok(())
                })
                .map(Self::Grid)
            }
        }
    }

    /// The conversion to the matrix/TRC destination `dest` from linear
    /// source components `linear` of colorant matrix `colorants`.
    fn matrix(
        dest: &MatrixModel,
        linear: Arc<[f32]>,
        colorants: &[[f64; 3]; 3],
    ) -> Result<Self, String> {
        let curves = dest
            .curves()
            .iter()
            .map(|c| LinearRgb::table(|x| eval_trc(c, x)).ok_or("a tone curve does not evaluate"))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(d) = dest.colorants() {
            let to_dest = mat_mul(
                &mat_inverse(d).ok_or("a singular colorant matrix")?,
                colorants,
            );
            let curves: [Arc<[f32]>; 3] = curves.try_into().map_err(|_| "three curves")?;
            return LinearRgb::into_curves(
                [Arc::clone(&linear), Arc::clone(&linear), linear],
                &to_dest,
                curves,
            )
            .map(Self::Rgb)
            .ok_or_else(|| "a tone curve decreases".to_owned());
        }
        let curve = curves.into_iter().next().ok_or("a gray curve")?;
        if !curve.is_sorted() {
            return Err("a tone curve decreases".to_owned());
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "matrix coefficients need no more than f32 precision"
        )]
        let row = colorants[1].map(|v| v as f32);
        Ok(Self::Gray(GrayConversion { linear, row, curve }))
    }

    /// Bytes the conversion holds on the heap.
    pub(super) fn heap_bytes(&self) -> usize {
        match self {
            Self::Rgb(l) => l.heap_bytes(),
            Self::Gray(g) => size_of_val(&*g.linear) + size_of_val(&*g.curve),
            Self::Grid(g) => g.heap_bytes(),
        }
    }

    /// The device channels of a converted pixel.
    pub(super) const fn channels(&self) -> usize {
        match self {
            Self::Gray(_) => 1,
            Self::Rgb(_) => 3,
            Self::Grid(g) => g.channels(),
        }
    }

    /// Convert the 16-bit working-space pixels of `src` into the device
    /// pixels of `dst`.
    ///
    /// # Errors
    ///
    /// The lengths do not match.
    pub(super) fn convert(&self, src: &[u16], dst: &mut [u16]) -> Result<(), String> {
        let channels = self.channels();
        if !src.len().is_multiple_of(3) || dst.len() != src.len() / 3 * channels {
            return Err("a row of another length".to_owned());
        }
        let pixels = src.as_chunks::<3>().0;
        match self {
            Self::Rgb(l) => {
                for (px, out) in pixels.iter().zip(dst.as_chunks_mut::<3>().0) {
                    *out = l.convert(*px);
                }
            }
            Self::Gray(g) => {
                for (px, out) in pixels.iter().zip(dst.iter_mut()) {
                    let [r, gr, b] = px.map(|v| g.linear[usize::from(v)]);
                    let y = g.row[2].mul_add(b, g.row[0].mul_add(r, g.row[1] * gr));
                    *out = invert16(&g.curve, y);
                }
            }
            Self::Grid(grid) => {
                TransformExecutor::<u16>::transform(grid, src, dst).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }
}
