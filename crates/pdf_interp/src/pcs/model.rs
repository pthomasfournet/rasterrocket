//! A profile's conversion between device values and the PCS in one
//! direction, evaluated in floating point: its table for the intent
//! ([`ProfileLut`]), else its matrix/TRC model ([`MatrixModel`]).
//!
//! The matrix/TRC model of a gray profile maps a device value `v` to the
//! PCS `TRC(v) · D50` (ICC.1:2022 §F.2), that of an RGB profile to
//! `M · (TRC_r(r), TRC_g(g), TRC_b(b))`, `M` the matrix whose columns are
//! the colorants (§F.3).  The inverse takes the PCS luminance `Y` of a gray
//! destination, or `M⁻¹ · X` of an RGB one, clipped to `[0, 1]`, through the
//! inverse of each tone curve ([`InverseCurve`]).

use std::sync::OnceLock;

use moxcms::{ColorProfile, DataColorSpace, RenderingIntent, ToneReprCurve};

use super::D50;
use super::lut::{Direction, ProfileLut, table_of};
use crate::resources::icc_shaper::{Mat3, eval_trc, mat_inverse};

/// The number of intervals over which [`InverseCurve`] tabulates a curve:
/// one per 16-bit level.
const INVERSE_STEPS: usize = 1 << 16;

/// The inverse of a non-decreasing tone curve: the curve tabulated at
/// `INVERSE_STEPS + 1` evenly spaced inputs, made non-decreasing by a
/// running maximum, and a value inverted by linear interpolation between
/// the two inputs whose values enclose it.  A curve whose last value is
/// below its first is inverted as the mirror of a non-decreasing one.
#[derive(Debug)]
pub(crate) struct InverseCurve {
    values: Box<[f64]>,
    decreasing: bool,
}

impl InverseCurve {
    /// The inverse of `curve`; `None` when it does not evaluate.
    pub(crate) fn new(curve: &ToneReprCurve) -> Option<Self> {
        #[expect(clippy::cast_precision_loss, reason = "i ≤ 2^16")]
        let at = |i: usize| eval_trc(curve, i as f64 / INVERSE_STEPS as f64);
        let (first, last) = (at(0)?, at(INVERSE_STEPS)?);
        let decreasing = last < first;
        let mut values = Vec::with_capacity(INVERSE_STEPS + 1);
        let mut top = f64::NEG_INFINITY;
        for i in 0..=INVERSE_STEPS {
            let v = at(if decreasing { INVERSE_STEPS - i } else { i })?;
            top = top.max(v);
            values.push(top);
        }
        Some(Self {
            values: values.into_boxed_slice(),
            decreasing,
        })
    }

    /// The input in `[0, 1]` at which the curve reaches `y`: the first of
    /// equal values, and the ends of the domain beyond the curve's range.
    pub(crate) fn eval(&self, y: f64) -> f64 {
        let t = &self.values;
        let above = t.partition_point(|&v| v < y);
        #[expect(clippy::cast_precision_loss, reason = "an index ≤ 2^16")]
        let x = if above == 0 {
            0.0
        } else if above >= t.len() {
            1.0
        } else {
            let (lo, hi) = (t[above - 1], t[above]);
            let f = if hi > lo { (y - lo) / (hi - lo) } else { 1.0 };
            ((above - 1) as f64 + f) / INVERSE_STEPS as f64
        };
        if self.decreasing { 1.0 - x } else { x }
    }
}

/// The matrix/TRC model of a gray or RGB profile whose PCS is XYZ, with
/// the inverses of its curves made on first use.
#[derive(Debug)]
pub(crate) struct MatrixModel {
    /// The tone curve of each channel: one for gray, three for RGB.
    curves: Vec<ToneReprCurve>,
    /// The inverses of `curves`, made on first use.
    inverses: OnceLock<Option<Vec<InverseCurve>>>,
    /// The colorant matrix of an RGB model and its inverse.
    matrix: Option<(Mat3, Mat3)>,
}

impl MatrixModel {
    /// The model of `profile`; `None` for a profile whose PCS is not XYZ,
    /// whose device space is neither gray nor RGB, which lacks a tone
    /// curve, or whose colorant matrix is singular.
    pub(crate) fn new(profile: &ColorProfile) -> Option<Self> {
        if profile.pcs != DataColorSpace::Xyz {
            return None;
        }
        let (curves, matrix) = match profile.color_space {
            DataColorSpace::Gray => (vec![profile.gray_trc.clone()?], None),
            DataColorSpace::Rgb => {
                let m = colorant_matrix(profile);
                (
                    vec![
                        profile.red_trc.clone()?,
                        profile.green_trc.clone()?,
                        profile.blue_trc.clone()?,
                    ],
                    Some((m, mat_inverse(&m)?)),
                )
            }
            _ => return None,
        };
        Some(Self {
            curves,
            inverses: OnceLock::new(),
            matrix,
        })
    }

    /// The number of device channels.
    pub(crate) const fn channels(&self) -> usize {
        self.curves.len()
    }

    /// The PCS XYZ of the device values `device`, one per channel.
    pub(crate) fn to_pcs(&self, device: &[f64]) -> [f64; 3] {
        let lin: Vec<f64> = self
            .curves
            .iter()
            .zip(device)
            .map(|(c, &v)| eval_trc(c, v).unwrap_or(v))
            .collect();
        match (&self.matrix, lin.as_slice()) {
            (Some((m, _)), &[r, g, b]) => {
                m.map(|row| row[2].mul_add(b, row[0].mul_add(r, row[1] * g)))
            }
            (_, &[y, ..]) => D50.map(|w| w * y),
            _ => [0.0; 3],
        }
    }

    /// The device values of the PCS XYZ `xyz` into `out`, one per
    /// channel, each in `[0, 1]`; `false` when a curve does not invert.
    pub(crate) fn to_device(&self, xyz: [f64; 3], out: &mut [f64]) -> bool {
        let Some(inverses) = self
            .inverses
            .get_or_init(|| self.curves.iter().map(InverseCurve::new).collect())
        else {
            return false;
        };
        let lin = match &self.matrix {
            Some((_, inv)) => {
                inv.map(|row| row[2].mul_add(xyz[2], row[0].mul_add(xyz[0], row[1] * xyz[1])))
            }
            None => [xyz[1]; 3],
        };
        for ((o, inverse), l) in out.iter_mut().zip(inverses).zip(lin) {
            *o = inverse.eval(l.clamp(0.0, 1.0));
        }
        true
    }

    /// The colorant matrix of an RGB model.
    pub(crate) fn colorants(&self) -> Option<&Mat3> {
        self.matrix.as_ref().map(|(m, _)| m)
    }

    /// The tone curves, one per channel.
    pub(crate) fn curves(&self) -> &[ToneReprCurve] {
        &self.curves
    }
}

/// The colorant matrix of the RGB matrix/TRC `profile`, its colorants as
/// columns.
pub(crate) fn colorant_matrix(profile: &ColorProfile) -> Mat3 {
    let column = |c: &moxcms::Xyzd| [c.x, c.y, c.z];
    let cols = [
        column(&profile.red_colorant),
        column(&profile.green_colorant),
        column(&profile.blue_colorant),
    ];
    [0, 1, 2].map(|r| [cols[0][r], cols[1][r], cols[2][r]])
}

/// One direction of a profile's device ↔ PCS conversion.
#[derive(Debug)]
pub(crate) enum DeviceModel {
    /// The table of the intent.
    Table(ProfileLut),
    /// The matrix/TRC model, the profile having no table in the direction.
    Matrix(MatrixModel),
}

impl DeviceModel {
    /// The conversion of `profile`'s `channels` device channels in
    /// `direction` under `intent`: the table [`table_of`] selects, else the
    /// matrix/TRC model.  `None` when the table is malformed, or there is
    /// none and the model does not evaluate or has another channel count.
    pub(crate) fn new(
        profile: &ColorProfile,
        intent: RenderingIntent,
        direction: Direction,
        channels: usize,
    ) -> Option<Self> {
        if table_of(profile, intent, direction).is_some() {
            return ProfileLut::new(profile, intent, direction, channels).map(Self::Table);
        }
        MatrixModel::new(profile)
            .filter(|m| m.channels() == channels)
            .map(Self::Matrix)
    }

    /// The media-relative D50 XYZ of the device values `device`.
    ///
    /// # Panics
    ///
    /// For a table to the device.
    pub(crate) fn to_pcs(&self, device: &[f64]) -> [f64; 3] {
        match self {
            Self::Table(lut) => lut.to_pcs(device),
            Self::Matrix(m) => m.to_pcs(device),
        }
    }

    /// The device values of the media-relative D50 XYZ `xyz` into `out`;
    /// `false` when a tone curve does not invert.
    ///
    /// # Panics
    ///
    /// For a table to the PCS.
    pub(crate) fn to_device(&self, xyz: [f64; 3], out: &mut [f64]) -> bool {
        match self {
            Self::Table(lut) => {
                lut.to_device(xyz, out);
                true
            }
            Self::Matrix(m) => m.to_device(xyz, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_curve_inverts_to_its_input() {
        for curve in [
            ToneReprCurve::Parametric(vec![2.2]),
            ToneReprCurve::Lut(vec![0, 1000, 30_000, 65_535]),
            ToneReprCurve::Lut(vec![461]),
        ] {
            let inverse = InverseCurve::new(&curve).expect("inverts");
            for i in 0..=100 {
                let x = f64::from(i) / 100.0;
                let y = eval_trc(&curve, x).unwrap();
                assert!((inverse.eval(y) - x).abs() < 2e-5, "{curve:?} at {x}");
            }
        }
        let falling = ToneReprCurve::Lut(vec![65_535, 0]);
        let inverse = InverseCurve::new(&falling).expect("inverts");
        assert!((inverse.eval(0.25) - 0.75).abs() < 1e-9);
    }

    #[test]
    fn the_matrix_model_round_trips() {
        let mut adobe = ColorProfile::new_adobe_rgb();
        adobe.cicp = None;
        let model = MatrixModel::new(&adobe).expect("a matrix profile");
        let mut out = [0.0; 3];
        for px in [[0.2, 0.5, 0.9], [1.0, 1.0, 1.0], [0.01, 0.0, 0.3]] {
            assert!(model.to_device(model.to_pcs(&px), &mut out));
            for (a, b) in out.iter().zip(px) {
                assert!((a - b).abs() < 1e-4, "{px:?}: {out:?}");
            }
        }
        let gray = MatrixModel::new(&ColorProfile::new_gray_with_gamma(2.2)).expect("gray");
        let mut v = [0.0];
        assert!(gray.to_device(gray.to_pcs(&[0.4]), &mut v));
        assert!((v[0] - 0.4).abs() < 1e-4);
    }
}
