use crate::{G3_1D, G3_2D, G4, check};
use hayro_ccitt::{DecodeSettings, Decoder, DecoderContext, decode};

#[test]
fn width_1_g4() {
    check("width_1_g4", "width_1", |_| {});
}

#[test]
fn width_1_g3_1d() {
    check("width_1_g3_1d", "width_1", |s| s.encoding = G3_1D);
}

#[test]
fn width_1_g3_2d() {
    check("width_1_g3_2d", "width_1", |s| s.encoding = G3_2D);
}

#[test]
fn height_1_g4() {
    check("height_1_g4", "height_1", |_| {});
}

#[test]
fn height_1_g3_1d() {
    check("height_1_g3_1d", "height_1", |s| s.encoding = G3_1D);
}

#[test]
fn height_1_g3_2d() {
    check("height_1_g3_2d", "height_1", |s| s.encoding = G3_2D);
}

#[test]
fn max_columns_g4() {
    struct Discard;

    impl Decoder for Discard {
        fn push_row(&mut self, _: &[u32]) {}
    }

    let mut settings = DecodeSettings::new(u32::MAX, 1);
    settings.end_of_block = false;
    settings.encoding = G4;

    // One vertical-mode code ends the row at its last column.
    let decoded = decode(
        &[0x80, 0x00],
        &mut Discard,
        &mut DecoderContext::new(settings),
    );
    assert!(decoded.is_ok());
}
