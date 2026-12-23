//! Features the renderer ignores are reported as typed data: the
//! document-level ones by the session, a page's in its diagnostics from
//! both a render and a prescan.

#[expect(
    dead_code,
    reason = "each test binary compiles all shared helpers and uses a subset"
)]
mod common;

use common::{assemble_pdf, stream_object};
use rasterrocket::{
    BackendPolicy, MediaKind, RasterOptions, RenderParams, ScriptLocation, SessionConfig,
    UnsupportedFeature, open_session_from_bytes, prescan_session, raster_pdf_from_bytes,
    render_page_rgb_with_diagnostics,
};

/// A one-page document whose catalog carries `catalog_extra` and whose page
/// has `/AA` `page_aa` and three annotations: a 3D annotation with a black
/// poster appearance, a link with a JavaScript action and a widget with a
/// JavaScript calculate action.
fn document(catalog_extra: &str, page_aa: &str) -> Vec<u8> {
    assemble_pdf(&[
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Annots [5 0 R 6 0 R 7 0 R] {page_aa} >>"
        )
        .into_bytes(),
        stream_object("", b""),
        b"<< /Type /Annot /Subtype /3D /Rect [20 20 80 80] /F 4 /AP << /N 8 0 R >> >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /JavaScript /JS (app.alert(1)) >> >>"
            .to_vec(),
        b"<< /Type /Annot /Subtype /Widget /Rect [0 90 10 100] /AA << /C << /S /JavaScript /JS (1) >> >> >>"
            .to_vec(),
        stream_object("/Type /XObject /Subtype /Form /BBox [0 0 1 1]", b"0 g 0 0 1 1 re f"),
    ])
}

/// No features.
const NONE: [UnsupportedFeature; 0] = [];

fn page_features() -> Vec<UnsupportedFeature> {
    vec![
        UnsupportedFeature::JavaScript(ScriptLocation::PageActions),
        UnsupportedFeature::MediaAnnotation {
            kind: MediaKind::ThreeD,
            index: 0,
            has_appearance: true,
        },
        UnsupportedFeature::JavaScript(ScriptLocation::AnnotationAction { index: 1 }),
        UnsupportedFeature::JavaScript(ScriptLocation::AnnotationActions { index: 2 }),
    ]
}

#[test]
fn the_session_reports_the_document_level_features() {
    let pdf = document(
        "/OpenAction << /S /JavaScript /JS (1) >> /Collection << /View /D >> \
         /AcroForm << /Fields [] /XFA [] >>",
        "",
    );
    let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    let session = open_session_from_bytes(pdf, &config).expect("open session");
    assert_eq!(
        session.unsupported_features(),
        [
            UnsupportedFeature::JavaScript(ScriptLocation::OpenAction),
            UnsupportedFeature::Xfa { dynamic: false },
            UnsupportedFeature::Portfolio,
        ]
    );
}

#[test]
fn a_page_reports_its_features_from_render_and_prescan() {
    let pdf = document("", "/AA << /O << /S /JavaScript /JS (1) >> >>");
    let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    let session = open_session_from_bytes(pdf.clone(), &config).expect("open session");
    assert_eq!(session.unsupported_features(), NONE);

    let (bitmap, diag) = render_page_rgb_with_diagnostics(&session, 1, &RenderParams::new(1.0))
        .expect("page renders");
    assert_eq!(diag.unsupported_features, page_features());
    // The 3D annotation's poster appearance is drawn in its place.
    let centre = (50 * bitmap.width as usize + 50) * 3;
    assert_eq!(&bitmap.data()[centre..centre + 3], [0, 0, 0]);

    let prescanned = prescan_session(&session, 1).expect("prescan");
    assert_eq!(prescanned.unsupported_features, page_features());

    let (_, page) = raster_pdf_from_bytes(pdf, &RasterOptions::new(72.0))
        .next()
        .expect("one page");
    assert_eq!(
        page.expect("page renders").diagnostics.unsupported_features,
        page_features()
    );
}

#[test]
fn a_page_without_features_reports_none() {
    let pdf = assemble_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        stream_object("", b"0 g 10 10 80 80 re f"),
    ]);
    let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    let session = open_session_from_bytes(pdf, &config).expect("open session");
    let (_, diag) = render_page_rgb_with_diagnostics(&session, 1, &RenderParams::new(1.0))
        .expect("page renders");
    assert_eq!(session.unsupported_features(), NONE);
    assert_eq!(diag.unsupported_features, NONE);
}

/// A page with one annotation of each interactive media type, each in
/// the structure ISO 32000-2 gives it rather than a bare `/Subtype`: a
/// `/Screen` annotation whose activation is a rendition action playing an
/// embedded clip (§13.2.3, §12.6.4.14) and carrying a script (`/JS`); a
/// `/3D` annotation with a U3D stream, a default view and an activation
/// dictionary (§13.6.2); a `/RichMedia` annotation with its content (an
/// assets name tree, configurations, instances) and settings (§13.7); a
/// `/Movie` annotation with its movie and activation dictionaries
/// (§13.4); a `/Sound` annotation with its sound stream (§13.3).  The
/// annotations sit in an indirect `/Annots` array and point back to the
/// page (`/P`); the screen, 3D and rich media annotations have a gray
/// poster appearance, the movie and sound annotations none.
fn media_document() -> Vec<u8> {
    let poster = || {
        stream_object(
            "/Type /XObject /Subtype /Form /BBox [0 0 20 20]",
            b"0.5 g 0 0 20 20 re f",
        )
    };
    assemble_pdf(&[
        // 1, 2: catalog and page tree.
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        // 3: the page, its contents (4) and its annotations (5).
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R /Annots 5 0 R >>"
            .to_vec(),
        stream_object("", b""),
        b"[6 0 R 10 0 R 14 0 R 20 0 R 22 0 R]".to_vec(),
        // 6..9: the screen annotation, its rendition action, the media
        // clip's embedded file specification and the poster.
        b"<< /Type /Annot /Subtype /Screen /Rect [10 10 30 30] /P 3 0 R /F 4 /T (Clip) \
          /MK << /BG [0.9] >> /AP << /N 9 0 R >> /A 7 0 R >>"
            .to_vec(),
        b"<< /Type /Action /S /Rendition /OP 0 /AN 6 0 R /JS (this.media.getPlayers();) \
          /R << /Type /Rendition /S /MR /N (Clip) \
          /C << /Type /MediaClip /S /MCD /CT (video/mp4) /D 8 0 R /P << /TF (TEMPACCESS) >> >> \
          /P << /Type /MediaPlayParams /BE << /C true >> >> \
          /SP << /Type /MediaScreenParams /BE << /W 3 >> >> >> >>"
            .to_vec(),
        b"<< /Type /Filespec /F (clip.mp4) /UF (clip.mp4) /EF << /F 23 0 R >> >>".to_vec(),
        poster(),
        // 10..13: the 3D annotation, its U3D stream, view and poster.
        b"<< /Type /Annot /Subtype /3D /Rect [40 10 60 30] /P 3 0 R /F 4 /Contents (Model) \
          /3DD 11 0 R /3DV 12 0 R /3DA << /A /PO /D /PC /TB true >> /3DI true \
          /AP << /N 13 0 R >> >>"
            .to_vec(),
        stream_object("/Type /3D /Subtype /U3D /VA [12 0 R] /DV 0", b"U3D\0"),
        b"<< /Type /3DView /XN (Default) /MS /M /C2W [1 0 0 0 0 -1 0 1 0 0 -10 0] /CO 10 \
          /P << /Subtype /P /FOV 30 /PS /Min >> >>"
            .to_vec(),
        poster(),
        // 14..19: the rich media annotation, its content, settings, asset
        // file specification, configuration and poster.
        b"<< /Type /Annot /Subtype /RichMedia /Rect [70 10 90 30] /P 3 0 R /F 4 \
          /RichMediaContent 15 0 R /RichMediaSettings 16 0 R /AP << /N 19 0 R >> >>"
            .to_vec(),
        b"<< /Type /RichMediaContent /Assets << /Names [(player.swf) 17 0 R] >> \
          /Configurations [18 0 R] >>"
            .to_vec(),
        b"<< /Type /RichMediaSettings /Activation << /Type /RichMediaActivation /Condition /XA \
          /Configuration 18 0 R >> /Deactivation << /Type /RichMediaDeactivation /Condition /XD >> >>"
            .to_vec(),
        b"<< /Type /Filespec /F (player.swf) /UF (player.swf) /EF << /F 23 0 R >> >>".to_vec(),
        b"<< /Type /RichMediaConfiguration /Subtype /Flash \
          /Instances [<< /Type /RichMediaInstance /Subtype /Flash /Asset 17 0 R \
          /Params << /Type /RichMediaParams /Binding /Foreground >> >>] >>"
            .to_vec(),
        poster(),
        // 20, 21: the movie annotation and its movie file specification.
        b"<< /Type /Annot /Subtype /Movie /Rect [100 10 120 30] /P 3 0 R /T (Movie) \
          /Movie << /F 21 0 R /Aspect [320 240] /Rotate 0 /Poster false >> \
          /A << /ShowControls true /Mode /Once /Synchronous false >> >>"
            .to_vec(),
        b"<< /Type /Filespec /F (movie.mov) >>".to_vec(),
        // 22: the sound annotation; 23: the embedded file; 24: the sound.
        b"<< /Type /Annot /Subtype /Sound /Rect [130 10 150 30] /P 3 0 R /Name /Speaker \
          /Sound 24 0 R >>"
            .to_vec(),
        stream_object(
            "/Type /EmbeddedFile /Subtype /video#2Fmp4",
            b"\0\0\0\x18ftypmp42",
        ),
        stream_object("/Type /Sound /R 8000 /C 1 /B 8 /E /Signed", &[0u8; 16]),
    ])
}

/// Each media annotation of [`media_document`] is reported once, by its
/// position in `/Annots` and with whether it has a poster, and the screen
/// annotation's rendition script as its activation's JavaScript; the
/// posters are drawn in the annotations' place, and nothing is reported
/// for the document.
#[test]
fn media_annotations_in_their_full_structure_are_reported() {
    let media = |kind, index, has_appearance| UnsupportedFeature::MediaAnnotation {
        kind,
        index,
        has_appearance,
    };
    let want = [
        media(MediaKind::Screen, 0, true),
        UnsupportedFeature::JavaScript(ScriptLocation::AnnotationAction { index: 0 }),
        media(MediaKind::ThreeD, 1, true),
        media(MediaKind::RichMedia, 2, true),
        media(MediaKind::Movie, 3, false),
        media(MediaKind::Sound, 4, false),
    ];
    let config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
    let session = open_session_from_bytes(media_document(), &config).expect("open session");
    assert_eq!(session.unsupported_features(), NONE);
    let (bitmap, diag) = render_page_rgb_with_diagnostics(&session, 1, &RenderParams::new(1.0))
        .expect("page renders");
    assert_eq!(diag.unsupported_features, want);
    assert_eq!(
        prescan_session(&session, 1)
            .expect("prescan")
            .unsupported_features,
        want
    );
    let at = |x: usize, y: usize| {
        let i = (y * bitmap.width as usize + x) * 3;
        [bitmap.data()[i], bitmap.data()[i + 1], bitmap.data()[i + 2]]
    };
    for x in [20, 50, 80] {
        let [r, g, b] = at(x, 80);
        assert!(
            r == g && g == b && (127..=128).contains(&r),
            "a poster at x = {x}: {:?}",
            [r, g, b]
        );
    }
    for x in [110, 140] {
        assert_eq!(at(x, 80), [255, 255, 255], "no appearance at x = {x}");
    }
}
