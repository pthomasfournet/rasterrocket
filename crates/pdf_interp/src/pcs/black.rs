//! Black points in the profile connection space: the black a profile's
//! device values reach, found as ISO 18619 finds it, and the sRGB tone
//! curve lifted to map one black onto another.
//!
//! Lightness and luminance are relative to the D50 white of the PCS; a
//! black is neutral, `k · D50`, and given by its luminance `k`.  A profile
//! is evaluated through its device ↔ PCS table for the intent, else its
//! matrix/TRC model ([`DeviceModel`]); a profile with neither has no black
//! point.

use moxcms::{
    ColorProfile, DataColorSpace, Layout, ProfileClass, ProfileVersion, RenderingIntent,
    ToneReprCurve,
};

use super::D50;
use super::lut::Direction;
use super::model::DeviceModel;

/// The luminance `Y` of the perceptual reference medium's black
/// (ICC.1:2022 §6.3.4.4), the black of a version 4 profile's perceptual
/// and saturation tables.
pub(crate) const PERCEPTUAL_BLACK_Y: f64 = 0.003_479;

/// The largest luminance accepted as a black point: `L* = 50`.
pub(crate) const MAX_BLACK_Y: f64 = 0.184_186;

/// The sRGB tone curve as an ICC parametric curve of type 3,
/// `(g, a, b, c, d)` (ICC.1:2022 Table 68).
pub(crate) const SRGB_CURVE: [f64; 5] = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.040_45];

/// The sRGB tone curve lifted to `(1 − k) · lin + k`: the parametric curve
/// of type 4, `(g, a', b', c', d, e, f)` with `a' = a · (1 − k)^(1/g)`,
/// `b' = b · (1 − k)^(1/g)`, `c' = (1 − k) · c` and `e = f = k`.
#[expect(
    clippy::many_single_char_names,
    reason = "g, a … d are the parameter names of ICC.1:2022 Table 68, k the lift"
)]
pub(crate) fn lifted_srgb_curve(k: f64) -> ToneReprCurve {
    let [g, a, b, c, d] = SRGB_CURVE;
    let s = (1.0 - k).powf(1.0 / g);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an ICC parametric curve stores s15Fixed16 numbers, which f32 holds"
    )]
    let params = [g, a * s, b * s, (1.0 - k) * c, d, k, k].map(|p| p as f32);
    ToneReprCurve::Parametric(params.to_vec())
}

/// Whether `profile` is a version 4 profile.
pub(crate) fn is_v4(profile: &ColorProfile) -> bool {
    profile.version() >= ProfileVersion::V4_0 && profile.version() != ProfileVersion::Unknown
}

/// Whether a conversion to `dest` under `intent` compensates the black
/// point (ISO 18619): never under absolute colorimetry; under perceptual
/// and saturation when `bpc` asks for it or `dest` is a version 4 profile
/// (the black of that profile's perceptual and saturation connection being
/// defined, [`PERCEPTUAL_BLACK_Y`] or its matrix/TRC model's); under
/// relative colorimetry when `bpc` asks for it.  The version of the source
/// does not enter.
pub(crate) fn compensates(dest: &ColorProfile, intent: RenderingIntent, bpc: bool) -> bool {
    compensates_into(is_v4(dest), intent, bpc)
}

/// [`compensates`] for a destination of version 4 when `v4`.
pub(crate) const fn compensates_into(v4: bool, intent: RenderingIntent, bpc: bool) -> bool {
    match intent {
        RenderingIntent::AbsoluteColorimetric => false,
        RenderingIntent::Perceptual | RenderingIntent::Saturation => bpc || v4,
        RenderingIntent::RelativeColorimetric => bpc,
    }
}

/// The neutral `L*` ramp of 256 steps from 0 to 100 through `dest` under
/// `intent` and back under relative colorimetry: `(L* in, L* out)`, the
/// outputs made non-increasing towards the dark end.
pub(crate) fn round_trip_ramp(
    dest: &ColorProfile,
    intent: RenderingIntent,
) -> Result<Vec<(f64, f64)>, String> {
    let l_in: Vec<f64> = (0..256).map(|i| f64::from(i) * 100.0 / 255.0).collect();
    let mut l_out = round_trip(dest, intent, &l_in)?;
    for i in (1..l_out.len() - 1).rev() {
        l_out[i] = l_out[i].min(l_out[i + 1]);
    }
    Ok(l_in.into_iter().zip(l_out).collect())
}

/// The `L*` of each neutral PCS lightness of `l_in` on its round trip
/// through `profile`'s device values: into the device under `intent`, back
/// under relative colorimetry.
fn round_trip(
    profile: &ColorProfile,
    intent: RenderingIntent,
    l_in: &[f64],
) -> Result<Vec<f64>, String> {
    let channels = layout_of(profile).1;
    let to_device = DeviceModel::new(profile, intent, Direction::ToDevice, channels)
        .ok_or("the profile has no PCS-to-device model of the intent")?;
    let to_pcs = DeviceModel::new(
        profile,
        RenderingIntent::RelativeColorimetric,
        Direction::ToPcs,
        channels,
    )
    .ok_or("the profile has no device-to-PCS model")?;
    let mut device = [0.0; 4];
    let device = &mut device[..channels];
    l_in.iter()
        .map(|&l| {
            let y = lab_l_to_y(l);
            if !to_device.to_device([D50[0] * y, y, D50[2] * y], device) {
                return Err("a tone curve does not invert".to_owned());
            }
            Ok(y_to_lab_l(to_pcs.to_pcs(device)[1]))
        })
        .collect()
}

/// The layout and channel count of `profile`'s device values.
pub(crate) const fn layout_of(profile: &ColorProfile) -> (Layout, usize) {
    match profile.color_space {
        DataColorSpace::Gray => (Layout::Gray, 1),
        DataColorSpace::Cmyk => (Layout::Rgba, 4),
        _ => (Layout::Rgb, 3),
    }
}

/// The PCS luminance `Y`, relative to the D50 white, of the device value
/// `device` of `profile` under `intent`: through its device → PCS table
/// for the intent, else its matrix/TRC model, whose luminance is `TRC(v)`
/// for a gray profile and `Σ Yᵢ · TRCᵢ(vᵢ)` over the channels of an RGB
/// one, `Yᵢ` the `Y` of colorant `i`.
fn device_y(
    profile: &ColorProfile,
    intent: RenderingIntent,
    device: &[f64],
) -> Result<f64, String> {
    DeviceModel::new(profile, intent, Direction::ToPcs, device.len())
        .map(|model| model.to_pcs(device)[1])
        .ok_or_else(|| "the profile has no device-to-PCS model".to_owned())
}

/// The relative luminance of CIE lightness `l` (CIE 15:2004 §8.2.1).
pub(crate) fn lab_l_to_y(l: f64) -> f64 {
    let f = (l + 16.0) / 116.0;
    if f > 6.0 / 29.0 {
        f.powi(3)
    } else {
        3.0 * (6.0f64 / 29.0).powi(2) * (f - 4.0 / 29.0)
    }
}

/// The CIE lightness of relative luminance `y`.
pub(crate) fn y_to_lab_l(y: f64) -> f64 {
    let f = if y > (6.0f64 / 29.0).powi(3) {
        y.cbrt()
    } else {
        y / (3.0 * (6.0f64 / 29.0).powi(2)) + 4.0 / 29.0
    };
    116.0f64.mul_add(f, -16.0)
}

/// Whether `profile` defines a black point as the source of a conversion
/// under `intent`, the black [`source_black`] detects:
///
/// - perceptual or saturation of a version 4 profile: always, the black of
///   the perceptual reference medium or of its matrix/TRC model;
/// - relative colorimetry from a CMYK output profile: when it has the
///   perceptual table, through which that black is found;
/// - otherwise when the profile has a device-to-PCS model of the intent:
///   its own `AToB` table (`AToB1` for both colorimetric intents), or a
///   matrix/TRC model.
///
/// An intent whose model is borrowed, the perceptual table standing in for
/// an absent one, defines none: its black is the PCS origin, which
/// compensation maps onto itself.
pub(crate) fn defines_source_black(profile: &ColorProfile, intent: RenderingIntent) -> bool {
    let matrix = match profile.color_space {
        DataColorSpace::Gray => profile.gray_trc.is_some(),
        DataColorSpace::Rgb => profile.is_matrix_shaper(),
        _ => false,
    };
    match intent {
        RenderingIntent::Perceptual | RenderingIntent::Saturation if is_v4(profile) => true,
        RenderingIntent::RelativeColorimetric
            if profile.color_space == DataColorSpace::Cmyk
                && profile.profile_class == ProfileClass::OutputDevice =>
        {
            profile.lut_a_to_b_perceptual.is_some()
        }
        RenderingIntent::Perceptual => matrix || profile.lut_a_to_b_perceptual.is_some(),
        RenderingIntent::Saturation => matrix || profile.lut_a_to_b_saturation.is_some(),
        RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric => {
            matrix || profile.lut_a_to_b_colorimetric.is_some()
        }
    }
}

/// The PCS luminance `Y` of `dest`'s darkest colorant under `intent`,
/// relative to the D50 white: device 0 of an
/// additive space; for CMYK, whose darkest ink the profile's separation
/// limits, the PCS black's round trip through the device
/// ([`round_trip_ramp`]).
pub(crate) fn darkest_colorant_y(
    dest: &ColorProfile,
    intent: RenderingIntent,
) -> Result<f64, String> {
    match dest.color_space {
        DataColorSpace::Cmyk => Ok(lab_l_to_y(round_trip_ramp(dest, intent)?[0].1)),
        DataColorSpace::Gray => device_y(dest, intent, &[0.0]),
        _ => device_y(dest, intent, &[0.0; 3]),
    }
}

/// The luminance of `profile`'s black point as the source of a conversion
/// under `intent` (ISO 18619 §6), at most [`MAX_BLACK_Y`], else 0:
///
/// - an intent for which the profile defines no black
///   ([`defines_source_black`]): 0;
/// - perceptual or saturation tables of a version 4 profile: the black of
///   the perceptual reference medium, [`PERCEPTUAL_BLACK_Y`], also when the
///   profile has a matrix/TRC model besides, the tables being the model its
///   conversions evaluate; the matrix/TRC model of a version 4 profile
///   without tables: its darkest colorant under relative colorimetry;
/// - relative colorimetry from a CMYK output profile: the round trip
///   through the device of the PCS black under perceptual, which discounts
///   the ink limit, back through the colorimetric table or, absent, the
///   perceptual one; for a version 4 profile, whose perceptual PCS black is
///   the reference medium's, of that black;
/// - otherwise the darkest device value under `intent`: no colorant of an
///   additive space, every ink of a subtractive one.
///
/// # Errors
///
/// The profile's conversions could not be built or run.
pub(crate) fn source_black(profile: &ColorProfile, intent: RenderingIntent) -> Result<f64, String> {
    if !defines_source_black(profile, intent) {
        return Ok(0.0);
    }
    let tables = profile.lut_a_to_b_perceptual.is_some()
        || profile.lut_a_to_b_colorimetric.is_some()
        || profile.lut_a_to_b_saturation.is_some();
    let y = match intent {
        RenderingIntent::Perceptual | RenderingIntent::Saturation if is_v4(profile) => {
            if tables {
                PERCEPTUAL_BLACK_Y
            } else {
                darkest_colorant_y(profile, RenderingIntent::RelativeColorimetric)?
            }
        }
        RenderingIntent::RelativeColorimetric
            if profile.color_space == DataColorSpace::Cmyk
                && profile.profile_class == ProfileClass::OutputDevice =>
        {
            let black = if is_v4(profile) {
                y_to_lab_l(PERCEPTUAL_BLACK_Y)
            } else {
                0.0
            };
            lab_l_to_y(round_trip(profile, RenderingIntent::Perceptual, &[black])?[0])
        }
        _ => match profile.color_space {
            DataColorSpace::Cmyk => device_y(profile, intent, &[1.0; 4])?,
            DataColorSpace::Gray => device_y(profile, intent, &[0.0])?,
            _ => device_y(profile, intent, &[0.0; 3])?,
        },
    };
    Ok(if (0.0..=MAX_BLACK_Y).contains(&y) {
        y
    } else {
        0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sRGB decoding of `x`.
    #[expect(
        clippy::many_single_char_names,
        reason = "the parameter names of Table 68"
    )]
    fn srgb(x: f64) -> f64 {
        let [g, a, b, c, d] = SRGB_CURVE;
        if x >= d {
            a.mul_add(x, b).powf(g)
        } else {
            c * x
        }
    }

    /// A parametric curve of type 4 at `x` (ICC.1:2022 Table 68).
    #[expect(
        clippy::many_single_char_names,
        reason = "the parameter names of Table 68"
    )]
    fn type4(curve: &ToneReprCurve, x: f64) -> f64 {
        let ToneReprCurve::Parametric(p) = curve else {
            panic!("a parametric curve")
        };
        let [g, a, b, c, d, e, f] = <[f32; 7]>::try_from(p.as_slice())
            .expect("type 4")
            .map(f64::from);
        if x >= d {
            a.mul_add(x, b).powf(g) + e
        } else {
            c.mul_add(x, f)
        }
    }

    #[test]
    fn the_lifted_curve_is_the_affine_lift_of_srgb() {
        for k in [0.0, 0.003_479, 0.02, 0.1] {
            let lifted = lifted_srgb_curve(k);
            for i in 0..=20 {
                let x = f64::from(i) / 20.0;
                let want = (1.0 - k).mul_add(srgb(x), k);
                let got = type4(&lifted, x);
                assert!((got - want).abs() < 1e-5, "k {k}, x {x}: {got} vs {want}");
            }
        }
    }

    /// The perceptual tables of a version 4 profile end at the black of
    /// the perceptual reference medium.
    #[test]
    fn v4_perceptual_tables_have_the_reference_medium_black() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/icc/printer-cmyk-v4.icc"
        );
        let profile = ColorProfile::new_from_slice(&std::fs::read(path).unwrap()).unwrap();
        let y = source_black(&profile, RenderingIntent::Perceptual).unwrap();
        assert!((y - PERCEPTUAL_BLACK_Y).abs() < 1e-12);
        // Relative colorimetry: the reference medium black, L* = 3.14,
        // through the perceptual table, which scales lightness onto the
        // printer's range from L* = 8, and back: L* = 8 + 0.92 · 3.14.
        let y = source_black(&profile, RenderingIntent::RelativeColorimetric).unwrap();
        let l = y_to_lab_l(y);
        assert!((l - 10.9).abs() < 0.5, "L* {l}");
    }

    /// Unasked, perceptual and saturation are compensated into a version 4
    /// destination only, whatever the source's version: `transicc -n -c0
    /// -i printer-gray-v4.icc -t0` (Little CMS 2.17, version 4 source)
    /// gives 0 at black to its own sRGB, a version 4 profile, and 23.47 to
    /// a version 2 sRGB profile, where `-t1` gives 23.50.
    #[test]
    fn the_destination_version_decides_unasked_compensation() {
        use RenderingIntent::{AbsoluteColorimetric, Perceptual, RelativeColorimetric, Saturation};
        let fixture = |name: &str| {
            let path = format!(
                "{}/../../tests/fixtures/icc/{name}.icc",
                env!("CARGO_MANIFEST_DIR")
            );
            ColorProfile::new_from_slice(&std::fs::read(path).unwrap()).unwrap()
        };
        let (v2, v4) = (fixture("printer-cmyk-v2"), fixture("printer-cmyk-v4"));
        for intent in [Perceptual, Saturation] {
            assert!(compensates(&v4, intent, false));
            assert!(!compensates(&v2, intent, false));
            assert!(compensates(&v2, intent, true));
        }
        assert!(!compensates(&v4, RelativeColorimetric, false));
        assert!(compensates(&v2, RelativeColorimetric, true));
        assert!(!compensates(&v4, AbsoluteColorimetric, true));
    }

    #[test]
    fn a_matrix_profile_has_a_black_origin() {
        let srgb = ColorProfile::new_srgb();
        for intent in [
            RenderingIntent::RelativeColorimetric,
            RenderingIntent::Perceptual,
        ] {
            let y = source_black(&srgb, intent).unwrap();
            assert!(y.abs() < 1e-12, "{intent:?}: {y}");
        }
    }

    /// The luminance of a matrix/TRC profile's device value is the sum of
    /// its colorants' luminances weighed by the channels' tone curves: a
    /// curve lifted to `k` puts the black at `Σ Yᵢ · kᵢ`, a gray one at `k`.
    #[test]
    fn a_lifted_matrix_profile_s_black_is_its_lift() {
        let mut lifted = ColorProfile::new_srgb();
        lifted.cicp = None;
        let lifts = [0.02, 0.03, 0.01];
        for (trc, k) in [
            &mut lifted.red_trc,
            &mut lifted.green_trc,
            &mut lifted.blue_trc,
        ]
        .into_iter()
        .zip(lifts)
        {
            *trc = Some(lifted_srgb_curve(k));
        }
        let want = lifted.red_colorant.y.mul_add(
            lifts[0],
            lifted
                .green_colorant
                .y
                .mul_add(lifts[1], lifted.blue_colorant.y * lifts[2]),
        );
        let intent = RenderingIntent::RelativeColorimetric;
        let y = device_y(&lifted, intent, &[0.0; 3]).unwrap();
        assert!((y - want).abs() < 1e-6, "{y} against {want}");
        let white = device_y(&lifted, intent, &[1.0; 3]).unwrap();
        assert!((white - 1.0).abs() < 1e-4, "white {white}");
        let mut gray = ColorProfile::new_gray_with_gamma(2.2);
        gray.gray_trc = Some(lifted_srgb_curve(0.05));
        let y = device_y(&gray, intent, &[0.0]).unwrap();
        assert!((y - 0.05).abs() < 1e-6, "gray {y}");
        assert_eq!(source_black(&gray, intent).unwrap(), y);
    }

    /// A darkest colorant lighter than `L* = 50` is no black point: the
    /// detected black is 0, not the colorant clamped to `L* = 50`.
    #[test]
    fn a_light_darkest_colorant_has_no_black_point() {
        let mut gray = ColorProfile::new_gray_with_gamma(2.2);
        for (l, black) in [(49.0, true), (51.0, false), (70.0, false), (97.0, false)] {
            let k = lab_l_to_y(l);
            gray.gray_trc = Some(lifted_srgb_curve(k));
            for intent in [
                RenderingIntent::RelativeColorimetric,
                RenderingIntent::Perceptual,
            ] {
                let y = source_black(&gray, intent).unwrap();
                let want = if black { k } else { 0.0 };
                assert!((y - want).abs() < 1e-6, "L* {l} {intent:?}: {y}");
            }
        }
    }
}
