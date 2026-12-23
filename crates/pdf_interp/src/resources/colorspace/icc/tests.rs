//! Tests of the ICC profile-stream conversions.

use super::*;

/// The conversion under `intent` into sRGB.
const fn srgb(intent: ColourIntent) -> ColourTarget {
    ColourTarget::new(intent, WorkingSpace::Srgb)
}
use crate::resources::colorspace::ColorSpace;
use crate::test_helpers::make_doc_with_stream;

fn srgb_doc() -> Document {
    let bytes = ColorProfile::new_srgb()
        .encode()
        .expect("moxcms encodes its own sRGB profile");
    make_doc_with_stream(&bytes, " /N 3")
}

/// An sRGB `/DefaultRGB` converts exactly as `DeviceRGB` does, so the
/// device space stays selected.
#[test]
fn srgb_default_space_keeps_the_device_space() {
    let doc = srgb_doc();
    let conv =
        IccConversion::load(&doc, (2, 0), 3, ColourTarget::SRGB).expect("sRGB profile compiles");
    assert!(conv.is_device_equivalent());
    let mut dict = pdf::Dictionary::new();
    dict.set(
        "DefaultRGB",
        pdf::Object::Array(vec![
            pdf::Object::Name(b"ICCBased".to_vec()),
            pdf::Object::Reference((2, 0)),
        ]),
    );
    assert_eq!(
        super::super::default_space(&doc, &dict, &ColorSpace::DeviceRgb),
        None
    );
}

#[test]
fn profile_stream_is_compiled_once_per_document() {
    let doc = srgb_doc();
    let first =
        IccConversion::load(&doc, (2, 0), 3, ColourTarget::SRGB).expect("sRGB profile compiles");
    let second =
        IccConversion::load(&doc, (2, 0), 3, ColourTarget::SRGB).expect("sRGB profile compiles");
    assert!(Arc::ptr_eq(&first, &second));
}

#[test]
fn matrix_trc_profile_compiles_to_the_shaper() {
    let doc = srgb_doc();
    let conv =
        IccConversion::load(&doc, (2, 0), 3, ColourTarget::SRGB).expect("sRGB profile compiles");
    assert!(matches!(*conv, IccConversion::Shaper(_)));
    assert_eq!(
        conv.convert::<u8>(&doc, &[1.0, 0.0, 0.0]),
        Some([255, 0, 0])
    );
    assert_eq!(conv.convert::<u8>(&doc, &[1.0, 0.0]), None);
}

#[test]
fn unusable_profiles_do_not_compile() {
    let bytes = ColorProfile::new_srgb().encode().expect("encodes");
    let intent = ColourTarget::SRGB;
    assert!(IccConversion::compile(&bytes, 1, intent).is_none());
    assert!(IccConversion::compile(b"not a profile", 3, intent).is_none());
}

/// The bytes of the test profile `name` of `tests/fixtures/icc`, a
/// synthetic printer whose `AToB0`, `AToB1` and `AToB2` tables differ
/// and whose paper white is tinted.
fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/../../tests/fixtures/icc/{name}.icc",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// `[/ICCBased <printer-cmyk-v4>]` and the conversion of every intent.
fn cmyk_printer() -> (Document, [Arc<IccConversion>; 4]) {
    let doc = make_doc_with_stream(&fixture("printer-cmyk-v4"), " /N 4");
    let conv = RenderingIntent::ALL.map(|intent| {
        IccConversion::load(&doc, (2, 0), 4, srgb(ColourIntent::new(intent, false)))
            .expect("compiles")
    });
    (doc, conv)
}

#[test]
fn each_intent_converts_through_its_own_table() {
    use RenderingIntent::{AbsoluteColorimetric, Perceptual, RelativeColorimetric, Saturation};
    let (doc, conv) = cmyk_printer();
    let at = |intent: RenderingIntent| &conv[intent.index()];
    for (a, b) in [
        (RelativeColorimetric, Perceptual),
        (RelativeColorimetric, Saturation),
        (Perceptual, Saturation),
        (RelativeColorimetric, AbsoluteColorimetric),
    ] {
        assert!(!Arc::ptr_eq(at(a), at(b)), "{a} and {b} share a conversion");
    }
    // A saturated ink: the perceptual table maps it back out of the
    // compressed gamut, so the two differ.
    let ink = [0.0, 1.0, 1.0, 0.0];
    let relative = at(RelativeColorimetric).convert::<u8>(&doc, &ink).unwrap();
    let perceptual = at(Perceptual).convert::<u8>(&doc, &ink).unwrap();
    assert_ne!(relative, perceptual);
    // Repeated loads return the compiled conversion.
    let again = IccConversion::load(
        &doc,
        (2, 0),
        4,
        srgb(ColourIntent::new(RelativeColorimetric, false)),
    )
    .unwrap();
    assert!(Arc::ptr_eq(&again, at(RelativeColorimetric)));
}

#[test]
fn absolute_colorimetry_reproduces_the_paper_white() {
    use RenderingIntent::{AbsoluteColorimetric, RelativeColorimetric};
    let (doc, conv) = cmyk_printer();
    let paper = [0.0; 4];
    let relative = conv[RelativeColorimetric.index()].convert::<u8>(&doc, &paper);
    assert!(
        relative.unwrap().iter().all(|&c| c >= 254),
        "relative paper {relative:?}"
    );
    // The paper white (0.93, 0.965, 0.76) relative to D50: darker, and
    // yellow, its blue the lowest channel; an independent converter
    // gives (252.9, 250.9, 245.2).
    let [r, g, b] = conv[AbsoluteColorimetric.index()]
        .convert::<u8>(&doc, &paper)
        .unwrap();
    assert!(
        r < 254 && g < 254 && b + 5 < r.min(g),
        "absolute paper {:?}",
        [r, g, b]
    );
    let wide = conv[AbsoluteColorimetric.index()]
        .convert::<u16>(&doc, &paper)
        .unwrap();
    assert_eq!(wide.map(|v| u8::from_unit(v.to_unit())), [r, g, b]);
}

/// Black-point compensation maps the printer's black, `L* = 8` under
/// relative colorimetry, to sRGB black, as an independent converter
/// does (`-t1` gives 23.5, `-t1 -b` 0), and keeps white.
#[test]
fn compensation_maps_the_source_black_to_srgb_black() {
    let doc = make_doc_with_stream(&fixture("printer-cmyk-v4"), " /N 4");
    let at = |bpc, ink: &[f64]| {
        let intent = ColourIntent::new(RenderingIntent::RelativeColorimetric, bpc);
        let conv = IccConversion::load(&doc, (2, 0), 4, srgb(intent)).expect("compiles");
        conv.convert::<u8>(&doc, ink).expect("converts")
    };
    let black = [0.0, 0.0, 0.0, 1.0];
    assert!(at(false, &black).iter().all(|&c| c.abs_diff(24) <= 1));
    assert!(
        at(true, &black).iter().all(|&c| c <= 1),
        "{:?}",
        at(true, &black)
    );
    assert!(at(true, &[0.0; 4]).iter().all(|&c| c >= 254));
    // Compensation selects another conversion; absolute never compensates.
    let alike = |a, b| IccConversion::converts_alike(&doc, (2, 0), 4, a, b);
    let relative = |bpc| ColourIntent::new(RenderingIntent::RelativeColorimetric, bpc);
    let absolute = |bpc| ColourIntent::new(RenderingIntent::AbsoluteColorimetric, bpc);
    assert!(!alike(relative(true), relative(false)));
    assert!(alike(absolute(true), absolute(false)));
}

/// A matrix profile whose black is the PCS origin compiles one
/// conversion with compensation on or off.
#[test]
fn compensation_of_a_black_origin_is_the_plain_conversion() {
    let doc = srgb_doc();
    let relative = |bpc| ColourIntent::new(RenderingIntent::RelativeColorimetric, bpc);
    assert!(IccConversion::converts_alike(
        &doc,
        (2, 0),
        3,
        relative(true),
        relative(false)
    ));
}

/// A gray TRC profile under absolute colorimetry reproduces its tinted
/// paper white, which an independent converter gives as
/// (252.9, 250.9, 245.1); under relative colorimetry the paper is white.
#[test]
fn absolute_gray_reproduces_the_paper_white() {
    let doc = make_doc_with_stream(&fixture("printer-gray-v4"), " /N 1");
    let at = |intent| {
        let conv = IccConversion::load(&doc, (2, 0), 1, srgb(ColourIntent::new(intent, false)))
            .expect("compiles");
        conv.convert::<u8>(&doc, &[1.0]).expect("converts")
    };
    assert_eq!(at(RenderingIntent::RelativeColorimetric), [255; 3]);
    let [r, g, b] = at(RenderingIntent::AbsoluteColorimetric);
    assert!(
        r.abs_diff(253) <= 1 && g.abs_diff(251) <= 1 && b.abs_diff(245) <= 1,
        "absolute paper {:?}",
        [r, g, b]
    );
}

/// A matrix/TRC profile has one model: every intent but an
/// ICC-absolute one off a D50 media white shares its conversion.
#[test]
fn a_matrix_profile_shares_one_conversion() {
    let doc = srgb_doc();
    let conv = RenderingIntent::ALL.map(|intent| {
        IccConversion::load(&doc, (2, 0), 3, srgb(ColourIntent::new(intent, true)))
            .expect("compiles")
    });
    assert!(conv.iter().all(|c| Arc::ptr_eq(c, &conv[0])));
    assert!(matches!(*conv[0], IccConversion::Shaper(_)));
}

/// A profile with both a matrix/TRC model and an `AToB0` table converts
/// through the table.
#[test]
fn a_device_to_pcs_table_takes_precedence_over_the_matrix() {
    let printer = ColorProfile::new_from_slice(&fixture("printer-rgb-v4")).expect("parses");
    let mut both = ColorProfile::new_srgb();
    both.lut_a_to_b_perceptual = printer.lut_a_to_b_perceptual;
    let bytes = both.encode().expect("encodes");
    let doc = make_doc_with_stream(&bytes, " /N 3");
    let conv = IccConversion::load(&doc, (2, 0), 3, ColourTarget::SRGB).unwrap();
    assert!(matches!(*conv, IccConversion::Transform { .. }));
}

/// Every form of a CMYK printer's tables, to either working space,
/// compiles to the tabulated grid.
#[test]
fn cmyk_tables_compile_to_the_grid() {
    let doc = make_doc_with_stream(&fixture("printer-cmyk-v4"), " /N 4");
    for space in WorkingSpace::ALL {
        for intent in RenderingIntent::ALL {
            for bpc in [false, true] {
                let target = ColourTarget::new(ColourIntent::new(intent, bpc), space);
                let conv = IccConversion::load(&doc, (2, 0), 4, target).expect("compiles");
                assert!(
                    matches!(*conv, IccConversion::Transform { n: 4, .. }),
                    "{intent} bpc {bpc} {space:?}: not the grid"
                );
            }
        }
    }
}

/// The matrix/TRC forms the shaper evaluates: an RGB profile whose curves
/// lift its black compensates to the working black, at both depths and
/// in both working spaces, and keeps its white; under absolute
/// colorimetry an RGB profile of a tinted media white reproduces that
/// white.
#[test]
fn matrix_forms_compensate_and_scale_within_the_model() {
    let mut lifted = ColorProfile::new_adobe_rgb();
    lifted.cicp = None;
    let curve = crate::pcs::black::lifted_srgb_curve(0.02);
    lifted.red_trc = Some(curve.clone());
    lifted.green_trc = Some(curve.clone());
    lifted.blue_trc = Some(curve);
    let bytes = lifted.encode().expect("encodes");
    for space in WorkingSpace::ALL {
        let target = |bpc| {
            ColourTarget::new(
                ColourIntent::new(RenderingIntent::RelativeColorimetric, bpc),
                space,
            )
        };
        let plain = IccConversion::compile(&bytes, 3, target(false)).expect("compiles");
        let compensated = IccConversion::compile(&bytes, 3, target(true)).expect("compiles");
        let doc = srgb_doc();
        let black = [0.0; 3];
        assert!(plain.convert::<u8>(&doc, &black).unwrap()[1] > 20);
        assert!(
            compensated
                .convert::<u8>(&doc, &black)
                .unwrap()
                .iter()
                .all(|&v| v <= 1),
            "{space:?}"
        );
        assert!(
            compensated
                .convert::<u16>(&doc, &black)
                .unwrap()
                .iter()
                .all(|&v| v <= 257),
            "{space:?}"
        );
        let white = compensated.convert::<u8>(&doc, &[1.0; 3]).unwrap();
        assert!(white.iter().all(|&v| v >= 254), "{space:?} {white:?}");
    }
    let mut paper = ColorProfile::new_adobe_rgb();
    paper.cicp = None;
    paper.profile_class = moxcms::ProfileClass::OutputDevice;
    paper.media_white_point = Some(moxcms::Xyzd {
        x: 0.93,
        y: 0.965,
        z: 0.76,
    });
    let bytes = paper.encode().expect("encodes");
    let absolute = ColourTarget::new(
        ColourIntent::new(RenderingIntent::AbsoluteColorimetric, false),
        WorkingSpace::Srgb,
    );
    let conv = IccConversion::compile(&bytes, 3, absolute).expect("compiles");
    assert!(matches!(*conv, IccConversion::Shaper(_)));
    let [r, g, b] = conv.convert::<u8>(&srgb_doc(), &[1.0; 3]).unwrap();
    assert!(r < 254 && g < 254 && b + 5 < r.min(g), "{:?}", [r, g, b]);
}

/// A tabulated CMYK conversion's grid is made once and shared, and
/// converts 8-bit samples as the conversion does; a three-channel
/// conversion has none.
#[cfg(feature = "gpu-icc")]
#[test]
fn the_cmyk_grid_is_made_once_and_converts_as_the_transform() {
    let doc = make_doc_with_stream(&fixture("printer-cmyk-v2"), " /N 4");
    let conv = IccConversion::load(&doc, (2, 0), 4, ColourTarget::SRGB).expect("compiles");
    let first = conv.cmyk_grid().expect("a grid");
    assert!(Arc::ptr_eq(&first, &conv.cmyk_grid().expect("a grid")));
    let cmyk: Vec<u8> = (0..=u8::MAX)
        .flat_map(|v| [v, v / 2, 255 - v, v / 3])
        .collect();
    let mut want = vec![0u8; cmyk.len() / 4 * 3];
    conv.transform_pixels(&cmyk, &mut want).expect("converts");
    assert_eq!(first.convert(&cmyk), want);
    let rgb = IccConversion::load(&srgb_doc(), (2, 0), 3, ColourTarget::SRGB).expect("compiles");
    assert!(rgb.cmyk_grid().is_none());
}

/// `[/ICCBased <unparseable profile, /N n, /Alternate alt>]`.
fn garbage_doc(n: u8, alternate: &str) -> Document {
    make_doc_with_stream(b"not a profile", &format!(" /N {n} /Alternate {alternate}"))
}

fn icc(n: u8) -> ColorSpace {
    ColorSpace::IccBased {
        n,
        stream_id: Some((2, 0)),
    }
}

#[test]
fn unusable_profile_converts_through_its_alternate() {
    let doc = garbage_doc(3, "[/Lab << /WhitePoint [0.9505 1 1.089] >>]");
    let gray = icc(3).convert_to_rgb(&doc, crate::ColourTarget::SRGB, &[50.0, 0.0, 0.0]);
    assert!(gray.iter().all(|&c| c.abs_diff(119) <= 1), "got {gray:?}");
}

#[test]
fn alternate_with_another_component_count_is_ignored() {
    let doc = garbage_doc(3, "/DeviceGray");
    assert_eq!(
        icc(3).convert_to_rgb(&doc, crate::ColourTarget::SRGB, &[1.0, 0.0, 0.0]),
        [255, 0, 0]
    );
}

#[test]
fn derived_alternates_are_ignored() {
    let doc = garbage_doc(3, "[/ICCBased 2 0 R]");
    assert_eq!(
        icc(3).convert_to_rgb(&doc, crate::ColourTarget::SRGB, &[1.0, 0.0, 0.0]),
        [255, 0, 0]
    );
    // A Separation alternate whose own alternate is this profile.
    let doc = garbage_doc(
        1,
        "[/Separation /Spot [/ICCBased 2 0 R] << /FunctionType 2 /Domain [0 1] /N 1 >>]",
    );
    assert_eq!(
        icc(1).convert_to_rgb(&doc, crate::ColourTarget::SRGB, &[1.0]),
        [255; 3]
    );
}

#[test]
fn cal_alternate_converts_through_its_parameters() {
    // CalGray with the default Gamma 1: 0.5 is linear light, sRGB 188.
    let doc = garbage_doc(1, "[/CalGray << /WhitePoint [0.9505 1 1.089] >>]");
    let gray = icc(1).convert_to_rgb(&doc, crate::ColourTarget::SRGB, &[0.5]);
    assert!(gray.iter().all(|&c| c.abs_diff(188) <= 1), "got {gray:?}");
}

/// A version 2 gray printer profile whose device → PCS model is a pair of
/// `lut16Type` tables to Lab alone, with no `kTRC`: `AToB0` from `L* = 6`
/// to 97 and `AToB1` from 9 to 100, each through the input curve `x^0.8`
/// and a CLUT of nine nodes whose `a*` falls from 2 to 0 and `b*` rises
/// from −6 to 2; media white `(0.93, 0.965, 0.76)`.
fn gray_table_profile() -> Vec<u8> {
    use moxcms::{DataColorSpace, LutDataType, LutStore, LutType, LutWarehouse, Matrix3d, Xyzd};
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values in [0, 65 535]"
    )]
    let level = |v: f64| v.round() as u16;
    let table = |l0: f64, l1: f64| {
        let clut: Vec<u16> = (0..9)
            .flat_map(|i| {
                let t = f64::from(i) / 8.0;
                let l = (l1 - l0).mul_add(t, l0);
                let a = 2.0 * (1.0 - t);
                let b = 8.0f64.mul_add(t, -6.0);
                // The legacy Lab encoding of `lut16Type`.
                [
                    l / 100.0 * 65_280.0,
                    (a + 128.0) * 256.0,
                    (b + 128.0) * 256.0,
                ]
                .map(level)
            })
            .collect();
        let input = (0..256)
            .map(|i| level((f64::from(i) / 255.0).powf(0.8) * 65_535.0))
            .collect();
        LutWarehouse::Lut(LutDataType {
            num_input_channels: 1,
            num_output_channels: 3,
            num_clut_grid_points: 9,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 256,
            num_output_table_entries: 2,
            input_table: LutStore::Store16(input),
            clut_table: LutStore::Store16(clut),
            output_table: LutStore::Store16(vec![0, 65_535, 0, 65_535, 0, 65_535]),
            lut_type: LutType::Lut16,
        })
    };
    let mut profile = ColorProfile::default();
    profile.pcs = DataColorSpace::Lab;
    profile.color_space = DataColorSpace::Gray;
    profile.profile_class = moxcms::ProfileClass::OutputDevice;
    profile.white_point = Xyzd {
        x: 0.9642,
        y: 1.0,
        z: 0.8249,
    };
    profile.media_white_point = Some(Xyzd {
        x: 0.93,
        y: 0.965,
        z: 0.76,
    });
    profile.lut_a_to_b_perceptual = Some(table(6.0, 97.0));
    profile.lut_a_to_b_colorimetric = Some(table(9.0, 100.0));
    let mut bytes = profile.encode().expect("encodes");
    bytes[8] = 2;
    bytes[9] = 0x40;
    bytes
}

/// A gray profile whose device → PCS model is a table alone converts
/// through that table, as Little CMS 2.17 does: `transicc -n -i <profile>
/// -o '*sRGB'` with `-t0 -b`, `-t1`, `-t1 -b` and `-t3` gives the values
/// below (clipped to `[0, 255]` here), which the 8-bit conversion meets
/// within one level and the 16-bit one within a tenth of an 8-bit level,
/// at 8-bit values and at the 16-bit values 3 213 and 51 464 between them.
#[test]
fn a_gray_device_to_pcs_table_converts_as_little_cms() {
    use RenderingIntent::{AbsoluteColorimetric, Perceptual, RelativeColorimetric};
    let doc = make_doc_with_stream(&gray_table_profile(), " /N 1");
    // The 16-bit input levels, the 8-bit ones `257 · v`.
    let inputs: [u16; 7] = [0, 257, 3213, 64 * 257, 128 * 257, 51_464, 65_535];
    let cases: [(RenderingIntent, bool, [[f64; 3]; 7]); 4] = [
        (
            Perceptual,
            true,
            [
                [-0.1620, -1.2459, 14.6854],
                [3.5599, 2.7507, 17.9274],
                [26.8441, 26.1888, 36.3632],
                [82.4214, 81.5043, 87.7433],
                [139.9604, 138.8278, 141.7648],
                [201.7468, 200.4293, 199.5699],
                [247.6168, 246.1820, 242.3716],
            ],
        ),
        (
            RelativeColorimetric,
            false,
            [
                [25.1102, 24.8069, 33.5041],
                [27.2892, 26.9511, 35.6069],
                [42.0556, 41.5295, 49.7753],
                [92.4044, 91.5142, 97.5651],
                [148.9820, 147.8578, 150.7728],
                [210.5224, 209.2071, 208.3492],
                [256.3429, 254.9082, 251.0998],
            ],
        ),
        (
            RelativeColorimetric,
            true,
            [
                [-0.7411, -1.3436, 17.1012],
                [3.7823, 3.0578, 20.7575],
                [30.4894, 29.7514, 40.6498],
                [88.6069, 87.6602, 94.0739],
                [147.3720, 146.2204, 149.2058],
                [210.0079, 208.6750, 207.8055],
                [256.3564, 254.9072, 251.0600],
            ],
        ),
        (
            AbsoluteColorimetric,
            false,
            [
                [24.9496, 24.2121, 31.8174],
                [27.1090, 26.3241, 33.8432],
                [41.7433, 40.6839, 47.4915],
                [91.6482, 89.9188, 93.5179],
                [147.7269, 145.4173, 144.7547],
                [208.7230, 205.8466, 200.1945],
                [254.1373, 250.8623, 241.3571],
            ],
        ),
    ];
    for (intent, bpc, want) in cases {
        let conv = IccConversion::load(&doc, (2, 0), 1, srgb(ColourIntent::new(intent, bpc)))
            .expect("compiles");
        assert!(matches!(*conv, IccConversion::Transform { n: 1, .. }));
        for (&level, want) in inputs.iter().zip(want) {
            let want = want.map(|v| v.clamp(0.0, 255.0));
            let unit = f64::from(level) / 65_535.0;
            let wide = conv.convert::<u16>(&doc, &[unit]).expect("converts");
            for (got, w) in wide.iter().zip(want) {
                let got = f64::from(*got) / 257.0;
                assert!(
                    (got - w).abs() <= 0.1,
                    "{intent:?} bpc {bpc} at {level}: {wide:?} for {want:?}"
                );
            }
            if level % 257 == 0 {
                let narrow = conv.convert::<u8>(&doc, &[unit]).expect("converts");
                for (got, w) in narrow.iter().zip(want) {
                    assert!(
                        (f64::from(*got) - w).abs() <= 1.0,
                        "{intent:?} bpc {bpc} at {level}: {narrow:?} for {want:?}"
                    );
                }
            }
        }
        // A run of image samples converts as each value does.
        let samples: Vec<u8> = (0..=u8::MAX).collect();
        let mut run = vec![0u8; 256 * 3];
        conv.transform_pixels(&samples, &mut run).expect("converts");
        for (&v, px) in samples.iter().zip(run.as_chunks::<3>().0) {
            let one = conv.convert::<u8>(&doc, &[f64::from(v) / 255.0]);
            assert_eq!(Some(*px), one, "{intent:?} bpc {bpc} at {v}");
        }
    }
}

/// A version 2 printer profile of `N` channels whose device → PCS model is
/// a pair of `lut16Type` tables to Lab, with no `AToB2`: neutral, through
/// a CLUT of two nodes a side, its `L*` linear in the mean colorant (RGB)
/// or falling linearly with the mean ink (CMYK), from 6 to 97 (`AToB0`)
/// and from 9 to 100 (`AToB1`); media white D50.
fn table_profile<const N: usize>() -> Vec<u8> {
    use moxcms::{DataColorSpace, LutDataType, LutStore, LutType, LutWarehouse, Matrix3d, Xyzd};
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values in [0, 65 535]"
    )]
    let level = |v: f64| v.round() as u16;
    let ink = N == 4;
    let table = |l0: f64, l1: f64| {
        let clut: Vec<u16> = (0..1u32 << N)
            .flat_map(|node| {
                let mean = f64::from(node.count_ones()) / f64::from(u8::try_from(N).unwrap());
                let t = if ink { 1.0 - mean } else { mean };
                let l = (l1 - l0).mul_add(t, l0);
                // The legacy Lab encoding of `lut16Type`.
                [l / 100.0 * 65_280.0, 128.0 * 256.0, 128.0 * 256.0].map(level)
            })
            .collect();
        LutWarehouse::Lut(LutDataType {
            num_input_channels: u8::try_from(N).unwrap(),
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 2,
            num_output_table_entries: 2,
            input_table: LutStore::Store16([0, 65_535].repeat(N)),
            clut_table: LutStore::Store16(clut),
            output_table: LutStore::Store16([0, 65_535].repeat(3)),
            lut_type: LutType::Lut16,
        })
    };
    let mut profile = ColorProfile::default();
    profile.pcs = DataColorSpace::Lab;
    profile.color_space = if ink {
        DataColorSpace::Cmyk
    } else {
        DataColorSpace::Rgb
    };
    profile.profile_class = moxcms::ProfileClass::OutputDevice;
    let d50 = Xyzd {
        x: 0.9642,
        y: 1.0,
        z: 0.8249,
    };
    profile.white_point = d50;
    profile.media_white_point = Some(d50);
    profile.lut_a_to_b_perceptual = Some(table(6.0, 97.0));
    profile.lut_a_to_b_colorimetric = Some(table(9.0, 100.0));
    let mut bytes = profile.encode().expect("encodes");
    bytes[8] = 2;
    bytes[9] = 0x40;
    bytes
}

/// A version 4 RGB display profile with both device → PCS models: the sRGB
/// matrix/TRC model and `lut16Type` tables to XYZ, neutral, through a CLUT
/// of two nodes a side, `Y` linear in the mean colorant from the black of
/// the perceptual reference medium (`AToB0`, `AToB2`) and from `L* = 8`
/// (`AToB1`) to 1.
fn matrix_and_tables_profile() -> Vec<u8> {
    use crate::pcs::black::{PERCEPTUAL_BLACK_Y, lab_l_to_y};
    use moxcms::{LutDataType, LutStore, LutType, LutWarehouse, Matrix3d};
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values in [0, 65 535]"
    )]
    let level = |v: f64| v.round() as u16;
    let table = |y0: f64| {
        let clut: Vec<u16> = (0..8u32)
            .flat_map(|node| {
                let y = (1.0 - y0).mul_add(f64::from(node.count_ones()) / 3.0, y0);
                // The XYZ encoding of `lut16Type`: 1.0 is 32 768.
                crate::pcs::D50.map(|w| level(w * y * 32_768.0))
            })
            .collect();
        LutWarehouse::Lut(LutDataType {
            num_input_channels: 3,
            num_output_channels: 3,
            num_clut_grid_points: 2,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 2,
            num_output_table_entries: 2,
            input_table: LutStore::Store16([0, 65_535].repeat(3)),
            clut_table: LutStore::Store16(clut),
            output_table: LutStore::Store16([0, 65_535].repeat(3)),
            lut_type: LutType::Lut16,
        })
    };
    let mut profile = ColorProfile::new_srgb();
    profile.cicp = None;
    profile.lut_a_to_b_perceptual = Some(table(PERCEPTUAL_BLACK_Y));
    profile.lut_a_to_b_colorimetric = Some(table(lab_l_to_y(8.0)));
    profile.lut_a_to_b_saturation = Some(table(PERCEPTUAL_BLACK_Y));
    profile.encode().expect("encodes")
}

/// Saturation from a profile without a saturation table converts through
/// the perceptual table and, with compensation on, is not compensated: the
/// profile defines no black under the intent, so its black is the PCS
/// origin.  `transicc -n -i <profile> -o '*sRGB' -t2 -b` (Little CMS
/// 2.17) gives the values below for black, a midtone and white, which the
/// 16-bit conversion meets within a quarter of an 8-bit level; with `-t0`,
/// `-b` given or not, the perceptual black maps to 0.
#[test]
fn saturation_without_its_table_is_perceptual_uncompensated() {
    /// A colour value and the sRGB value expected of it.
    type Sample = (Vec<f64>, [f64; 3]);
    let plain = |intent| ColourIntent::new(intent, false);
    let compensated = |intent| ColourIntent::new(intent, true);
    let cases: [(u8, Vec<u8>, [Sample; 3]); 3] = [
        (
            1,
            gray_table_profile(),
            [
                (vec![0.0], [19.1721, 18.4763, 27.4723]),
                (vec![0.5], [140.7258, 139.6145, 142.5283]),
                (vec![1.0], [247.6668, 246.2419, 242.4584]),
            ],
        ),
        (
            3,
            table_profile::<3>(),
            [
                (vec![0.0; 3], [19.2743, 19.2743, 19.2744]),
                (vec![0.5; 3], [122.7076, 122.7076, 122.7076]),
                (vec![1.0; 3], [246.3331, 246.3332, 246.3332]),
            ],
        ),
        (
            4,
            table_profile::<4>(),
            [
                (vec![1.0; 4], [19.2743, 19.2743, 19.2744]),
                (vec![0.5; 4], [122.6959, 122.6960, 122.6960]),
                (vec![0.0; 4], [246.3331, 246.3332, 246.3332]),
            ],
        ),
    ];
    for (n, bytes, want) in cases {
        let doc = make_doc_with_stream(&bytes, &format!(" /N {n}"));
        let alike = |a, b| IccConversion::converts_alike(&doc, (2, 0), n, a, b);
        assert!(
            alike(
                compensated(RenderingIntent::Saturation),
                plain(RenderingIntent::Saturation)
            ),
            "{n} components"
        );
        // The perceptual intent, whose table it is, is compensated, asked
        // or not.
        assert!(
            !alike(
                compensated(RenderingIntent::Saturation),
                plain(RenderingIntent::Perceptual)
            ),
            "{n} components"
        );
        assert!(
            alike(
                compensated(RenderingIntent::Perceptual),
                plain(RenderingIntent::Perceptual)
            ),
            "{n} components"
        );
        let conv = IccConversion::load(
            &doc,
            (2, 0),
            n,
            srgb(compensated(RenderingIntent::Saturation)),
        )
        .expect("compiles");
        for (comps, want) in want {
            let wide = conv.convert::<u16>(&doc, &comps).expect("converts");
            for (got, w) in wide.iter().zip(want) {
                let got = f64::from(*got) / 257.0;
                assert!(
                    (got - w).abs() <= 0.25,
                    "{n} components at {comps:?}: {wide:?} for {want:?}"
                );
            }
        }
    }
}

/// A document whose objects 4 and 5 are profile streams of `bytes`, of the
/// dictionary entries `entries[0]` and `entries[1]`.
fn twin_streams(bytes: &[u8], entries: [&str; 2]) -> Document {
    let stream = |entries: &str| {
        let mut body = format!("<< {entries} /Length {} >>\nstream\n", bytes.len()).into_bytes();
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\nendstream");
        body
    };
    crate::test_helpers::make_doc_with_objects(&[(4, stream(entries[0])), (5, stream(entries[1]))])
}

/// Two profile streams of one content share one compiled conversion: the
/// second adds no conversion to what the document holds.
#[test]
fn equal_profile_streams_share_one_conversion() {
    let doc = twin_streams(&fixture("printer-cmyk-v4"), ["/N 4", "/N 4"]);
    let first = IccConversion::load(&doc, (4, 0), 4, ColourTarget::SRGB).expect("compiles");
    let held = doc.derived_bytes();
    assert!(held > 1 << 20, "the grid is counted: {held} bytes");
    let second = IccConversion::load(&doc, (5, 0), 4, ColourTarget::SRGB).expect("compiles");
    assert!(Arc::ptr_eq(&first, &second));
    assert!(
        doc.derived_bytes() - held < 1024,
        "the second stream adds {} bytes",
        doc.derived_bytes() - held
    );
}

/// Streams of one content read for different component counts are not
/// shared.
#[test]
fn a_profile_read_for_another_component_count_is_another_entry() {
    let doc = twin_streams(&fixture("printer-cmyk-v4"), ["/N 4", "/N 3"]);
    assert!(IccConversion::load(&doc, (4, 0), 4, ColourTarget::SRGB).is_some());
    // A CMYK profile read for three components converts through nothing.
    assert!(IccConversion::load(&doc, (5, 0), 3, ColourTarget::SRGB).is_none());
}

/// Unusable profile streams of one content each convert through their own
/// `/Alternate` space.
#[test]
fn equal_unusable_streams_keep_their_own_alternates() {
    let doc = twin_streams(
        b"not a profile",
        [
            "/N 3 /Alternate /DeviceRGB",
            "/N 3 /Alternate [/Lab << /WhitePoint [0.9505 1 1.089] >>]",
        ],
    );
    let rgb = IccConversion::load(&doc, (4, 0), 3, ColourTarget::SRGB).expect("alternate");
    let lab = IccConversion::load(&doc, (5, 0), 3, ColourTarget::SRGB).expect("alternate");
    assert!(matches!(
        *rgb,
        IccConversion::Alternate(ColorSpace::DeviceRgb, _)
    ));
    assert!(matches!(
        *lab,
        IccConversion::Alternate(ColorSpace::Lab(_), _)
    ));
}

/// Assert that `conv` converts each colour value of `want` at 16 bits to
/// its sRGB value, clipped to `[0, 255]`, within `tol` of an 8-bit level.
fn assert_converts(
    doc: &Document,
    conv: &IccConversion,
    want: &[(Vec<f64>, [f64; 3])],
    tol: f64,
    what: &str,
) {
    for (comps, want) in want {
        let want = want.map(|v| v.clamp(0.0, 255.0));
        let wide = conv.convert::<u16>(doc, comps).expect("converts");
        for (got, w) in wide.iter().zip(want) {
            let got = f64::from(*got) / 257.0;
            assert!(
                (got - w).abs() <= tol,
                "{what} at {comps:?}: {wide:?} for {want:?}"
            );
        }
    }
}

/// The colour values `levels` of `n` equal components, as 8-bit levels,
/// paired with the sRGB values `rows`.
fn neutral_values<const K: usize>(
    n: usize,
    levels: [f64; K],
    rows: [[f64; 3]; K],
) -> Vec<(Vec<f64>, [f64; 3])> {
    levels
        .map(|v| vec![v / 255.0; n])
        .into_iter()
        .zip(rows)
        .collect()
}

/// The working spaces are version 4 profiles, into which a perceptual or
/// saturation conversion compensates the source black.
#[test]
fn the_working_spaces_are_version_4_destinations() {
    for space in WorkingSpace::ALL {
        assert_eq!(
            crate::pcs::black::is_v4(&space.profile()),
            WORKING_SPACE_V4,
            "{space:?}"
        );
    }
}

/// A perceptual or saturation conversion into the working space, a
/// version 4 profile, compensates the source black without being asked;
/// relative colorimetry does not.  Little CMS 2.17, whose sRGB is a
/// version 4 profile, gives the values below with `transicc -n -c0 -i
/// <profile> -o '*sRGB'` and `-t0`, `-t2` or `-t1`, no `-b`, at the gray
/// levels 0, 128 and 255 (with `-t0` to a version 2 sRGB profile the
/// version 4 gray printer's black is 23.5): the version 4 gray printer,
/// whose tone curve lifts its black to `L* = 8`, and the version 2 gray
/// table profile, whose perceptual black is `L* = 6` and which has no
/// saturation table, so defines no saturation black.  The 16-bit
/// conversion meets them within a quarter of an 8-bit level.
#[test]
fn perceptual_and_saturation_compensate_unasked() {
    use RenderingIntent::{Perceptual, RelativeColorimetric, Saturation};
    let levels = [0.0, 128.0, 255.0];
    let printer = neutral_values(1, levels, [0.0, 146.4074, 255.0].map(|v| [v; 3]));
    let printer_relative = neutral_values(1, levels, [23.5031, 147.8523, 255.0].map(|v| [v; 3]));
    let table_perceptual = neutral_values(
        1,
        levels,
        [
            [-0.1620, -1.2459, 14.6854],
            [139.9604, 138.8278, 141.7648],
            [247.6168, 246.1820, 242.3716],
        ],
    );
    let table_saturation = neutral_values(
        1,
        levels,
        [
            [19.1721, 18.4763, 27.4723],
            [141.1539, 140.0410, 142.9274],
            [247.6668, 246.2419, 242.4584],
        ],
    );
    let cases = [
        (fixture("printer-gray-v4"), Perceptual, &printer),
        (fixture("printer-gray-v4"), Saturation, &printer),
        (
            fixture("printer-gray-v4"),
            RelativeColorimetric,
            &printer_relative,
        ),
        (gray_table_profile(), Perceptual, &table_perceptual),
        (gray_table_profile(), Saturation, &table_saturation),
    ];
    for (bytes, intent, want) in cases {
        let doc = make_doc_with_stream(&bytes, " /N 1");
        let unasked = ColourIntent::new(intent, false);
        let conv = IccConversion::load(&doc, (2, 0), 1, srgb(unasked)).expect("compiles");
        assert_converts(&doc, &conv, want, 0.25, &format!("{intent:?}"));
        let asked = ColourIntent::new(intent, true);
        let alike = IccConversion::converts_alike(&doc, (2, 0), 1, asked, unasked);
        let compensated_alike = intent != RelativeColorimetric;
        assert_eq!(alike, compensated_alike, "{intent:?}");
    }
}

/// A version 4 profile with both a matrix/TRC model and tables converts
/// through its tables, whose perceptual black is that of the perceptual
/// reference medium: that black is the one compensated.  `transicc -n -c0
/// -i <profile> -o '*sRGB' -t0` (Little CMS 2.17) takes the black of the
/// matrix/TRC model instead, the darkest colorant under relative
/// colorimetry, `L* = 8` through `AToB1`, and gives −17.83, 97.47, 136.18
/// and 187.40 at the gray levels 0, 32, 64 and 128; with the colorant tags
/// removed (the `rXYZ` tag signature renamed), so with the tables' own
/// black, it gives the values below, which the 16-bit conversion meets
/// within a quarter of an 8-bit level.
#[test]
fn a_v4_profile_with_both_models_has_its_tables_black() {
    let bytes = matrix_and_tables_profile();
    let profile = ColorProfile::new_from_slice(&bytes).expect("parses");
    for intent in [
        moxcms::RenderingIntent::Perceptual,
        moxcms::RenderingIntent::Saturation,
    ] {
        let y = crate::pcs::black::source_black(&profile, intent).unwrap();
        assert!(
            (y - crate::pcs::black::PERCEPTUAL_BLACK_Y).abs() < 1e-12,
            "{intent:?}: {y}"
        );
    }
    let doc = make_doc_with_stream(&bytes, " /N 3");
    let perceptual = ColourIntent::new(RenderingIntent::Perceptual, false);
    let conv = IccConversion::load(&doc, (2, 0), 3, srgb(perceptual)).expect("compiles");
    assert!(matches!(*conv, IccConversion::Transform { n: 3, .. }));
    let want = neutral_values(
        3,
        [0.0, 32.0, 64.0, 128.0, 255.0],
        [
            [-0.0612, 0.0472, -0.0115],
            [99.2597, 99.2812, 99.2649],
            [137.1966, 137.2170, 137.1998],
            [187.8484, 187.8516, 187.8440],
            [255.0016, 254.9997, 254.9984],
        ],
    );
    assert_converts(&doc, &conv, &want, 0.25, "perceptual");
}

/// `bytes` with the signature of tag `tag` in its tag table renamed to
/// `zzzz`, a tag no reader knows: the profile without that tag.
fn without_tag(mut bytes: Vec<u8>, tag: [u8; 4]) -> Vec<u8> {
    let count = u32::from_be_bytes(bytes[128..132].try_into().unwrap());
    for entry in 0..usize::try_from(count).unwrap() {
        let at = 132 + 12 * entry;
        if bytes[at..at + 4] == tag {
            bytes[at..at + 4].copy_from_slice(b"zzzz");
        }
    }
    bytes
}

/// A CMYK printer profile without `AToB1` converts under relative
/// colorimetry through `AToB0`, and its black there is the round trip of
/// the PCS black through the device, into it under perceptual and back,
/// not the darkest ink through `AToB0`.  `transicc -n -c0 -i <profile>
/// -t1 -b` (Little CMS 2.17, to its sRGB) on the test printers with the
/// `A2B1` tag signature renamed gives the values below at full ink, 80 %
/// black, 50 % of every ink and no ink; the 16-bit conversion meets them
/// within a quarter of an 8-bit level.  The blacks are `L* = 0.43`
/// (version 2) and 2.93 (version 4; 2.94 here, whose round trip starts at
/// the reference medium's black, `L* = 3.14`, not at 0); without `-b` the
/// version 2 printer's full ink gives 1.71, 0, 0.
#[test]
fn relative_colorimetry_without_its_table_has_the_round_trip_black() {
    let inks = |rows: [[f64; 3]; 4]| -> Vec<(Vec<f64>, [f64; 3])> {
        [[1.0; 4], [0.0, 0.0, 0.0, 0.8], [0.5; 4], [0.0; 4]]
            .map(|ink| ink.to_vec())
            .into_iter()
            .zip(rows)
            .collect()
    };
    let cases = [
        (
            "printer-cmyk-v2",
            0.000_480,
            inks([
                [0.1256, -2.0106, -2.7797],
                [40.6910, 39.4571, 39.0202],
                [53.7030, 52.4206, 51.9669],
                [257.4740, 255.7908, 255.2419],
            ]),
        ),
        (
            "printer-cmyk-v4",
            0.003_245,
            inks([
                [-10.7260, -10.7260, -10.7260],
                [36.5371, 36.5417, 36.5535],
                [50.3144, 50.3189, 50.3308],
                [254.9867, 254.9990, 255.0611],
            ]),
        ),
    ];
    for (name, black, want) in cases {
        let bytes = without_tag(fixture(name), *b"A2B1");
        let profile = ColorProfile::new_from_slice(&bytes).expect("parses");
        assert!(profile.lut_a_to_b_colorimetric.is_none());
        let relative = moxcms::RenderingIntent::RelativeColorimetric;
        let y = crate::pcs::black::source_black(&profile, relative).unwrap();
        assert!((y - black).abs() < 2.5e-5, "{name}: Y {y}");
        let doc = make_doc_with_stream(&bytes, " /N 4");
        let intent = ColourIntent::new(RenderingIntent::RelativeColorimetric, true);
        let conv = IccConversion::load(&doc, (2, 0), 4, srgb(intent)).expect("compiles");
        assert_converts(&doc, &conv, &want, 0.25, name);
    }
}
