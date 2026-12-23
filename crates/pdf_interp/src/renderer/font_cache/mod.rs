//! Per-page font cache.
//!
//! [`FontCache`] maps a PDF font resource name (e.g. `b"F1"`) to a loaded
//! [`FontFace`].  Faces are loaded on first use during rendering, then reused
//! for all subsequent glyphs in the same page.
//!
//! When a font has no embedded program, or its embedded program cannot be
//! parsed, the cache draws it with a substitute of the same family class
//! and variant (sans-serif, serif or monospaced; regular, bold, italic or
//! bold italic), located by [`super::substitutes`].
//!
//! # Threading
//!
//! One instance is created per page renderer (one per thread when pages are
//! rendered in parallel) and owns that page's [`FontEngine`].  What depends
//! only on an indirect font dictionary — its descriptor (which holds the
//! parsed program), its code → glyph table, its fallback resolver and the
//! identifier of its face at each matrix — is
//! kept in a [`DocumentFonts`] shared by every page of the document, with the
//! glyph bitmaps of those faces.  The store holds fonts up to
//! [`DOCUMENT_FONT_BUDGET`] bytes, dropping those least recently selected
//! past it; a font dropped is resolved again from its dictionary on its
//! next selection, under new face identifiers.

use std::collections::HashMap;
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use font::{
    cache::GlyphCache,
    engine::{FaceParams, FontEngine},
    face::FontFace,
    key::{FaceId, FaceIds},
    program::FontProgram,
};
use pdf::{BudgetCache, ObjectId};

use super::document_binding::DocumentBinding;
use super::fallback::FallbackResolver;
use super::substitutes::substitute_program;
use super::system_fonts::FontLibrary;
use crate::resources::font::{CidEncoding, FontDescriptor, fallback_font};
use crate::resources::{PageResources, ResourceKey};

mod code_to_gid;
mod fallback_glyphs;
#[cfg(test)]
mod test_fonts;
mod vertical;

use code_to_gid::{ResolvedTable, resolved_code_to_gid};
use fallback_glyphs::FallbackGlyphs;
use vertical::{VerticalFallback, glyph_transform};

// ── Cache ─────────────────────────────────────────────────────────────────────

/// Stroked-face identifiers a document holds at most.
const MAX_STROKED_FACES: usize = 4096;

/// Bytes of resolved fonts a [`DocumentFonts`] holds: past this, the fonts
/// least recently selected are dropped.
pub const DOCUMENT_FONT_BUDGET: usize = 128 << 20;

/// Key of a face slot: the font dictionary's identity paired with the 2×2
/// Trm matrix bit pattern.
type FaceKey = (ResourceKey, [u64; 4]);

/// The font selected by `Tf`: the identity of its dictionary and the
/// descriptor resolved from it.
#[derive(Clone, Debug)]
pub(crate) struct ActiveFont {
    /// Identity of the font dictionary.
    pub key: ResourceKey,
    /// Descriptor resolved from the dictionary, shared by every selection of
    /// the same dictionary on the page.
    pub descriptor: Arc<FontDescriptor>,
}

/// A face loaded for a page.
///
/// It holds the [`FontFace`] the font draws with, whether that face is a
/// substitute program rather than one the document embeds, and, for a
/// substitute, the installed faces that draw the characters it lacks.
pub(crate) struct PageFace {
    face: FontFace,
    /// `true` when the face draws a substitute: the font has no embedded
    /// program, or its embedded program could not be parsed.
    pub substitute: bool,
    /// Resolver of the characters a substitute lacks; `None` for an
    /// embedded program.
    fallback: Option<Arc<FallbackResolver>>,
    /// Fallback faces at this face's matrix, by resolver slot, loaded as
    /// shown codes need them.
    fallback_faces: Vec<Option<FontFace>>,
    /// The fallback glyph of each (code, CID) shown with this face.
    fallback_glyphs: FallbackGlyphs,
    /// The vertical-form CIDs this face draws by a horizontal glyph, with
    /// the mapping that stands in for the vertical form.
    vertical_fallbacks: Arc<HashMap<u32, VerticalFallback>>,
    /// The face drawing each such CID shown with this face, with its
    /// glyph's selector there; `None` inside when the mapped glyph cannot
    /// be made and the glyph is drawn as it is.  Holds only keys of
    /// `vertical_fallbacks`.
    vertical_faces: HashMap<u32, Option<(FontFace, u32)>>,
}

impl PageFace {
    /// The fallback face and its selector there that draw the shown `code`
    /// (CID `cid` of a composite font; the code itself for a simple font)
    /// in place of this face, as prepared by [`FontCache::get_or_load_showing`].
    /// `None` when this face draws the code itself.
    #[must_use]
    pub(crate) fn fallback_glyph(&self, code: u32, cid: u32) -> Option<(&FontFace, u32)> {
        let (slot, selector) = self.fallback_glyphs.get(code, cid)??;
        Some((self.fallback_faces.get(slot)?.as_ref()?, selector))
    }
}

impl PageFace {
    /// The text the shown `code` (CID `cid` of a composite font) stands
    /// for, one character or two (see [`FallbackResolver::text`]), when the
    /// face is a substitute and the font says.
    #[must_use]
    pub(crate) fn text(&self, code: u32, cid: u32) -> Option<(char, Option<char>)> {
        let (first, second) = self.fallback.as_ref()?.text(code, cid)?;
        Some((char::from_u32(first)?, second.and_then(char::from_u32)))
    }

    /// The glyph that draws the shown `code` (CID `cid` of a composite font
    /// encoded by `enc`): the face that draws it, its selector there and
    /// whether the selector is a glyph index (`true`) or a code resolved
    /// through the face's own tables (`false`).
    ///
    /// A code a fallback draws takes the fallback's glyph.  A composite
    /// font's glyph is selected through `CIDToGIDMap` or the program's
    /// charset when the face has no code table, in its vertical form in
    /// vertical writing; a simple font's code resolves through the face.
    /// `None` when a substitute would draw `.notdef`, which is never the
    /// document's glyph.
    #[must_use]
    pub(crate) fn glyph_for(
        &self,
        enc: Option<&CidEncoding>,
        code: u32,
        cid: u32,
    ) -> Option<(&FontFace, u32, bool)> {
        if let Some((fallback, selector)) = self.fallback_glyph(code, cid) {
            return Some((fallback, selector, true));
        }
        if enc.is_some()
            && let Some(Some((face, selector))) = self.vertical_faces.get(&cid)
        {
            return Some((face, *selector, true));
        }
        let (selector, by_gid, notdef) = match enc {
            Some(enc) if self.code_to_gid.is_empty() => {
                let mut gid = enc.gid_for_cid(cid);
                if enc.vertical {
                    gid = self.program().vertical_selector(gid);
                }
                (gid, true, gid == 0)
            }
            Some(_) => (cid, false, self.glyph_index(cid) == 0),
            None => (code, false, self.glyph_index(code) == 0),
        };
        (!(self.substitute && notdef)).then_some((&self.face, selector, by_gid))
    }
}

impl Deref for PageFace {
    type Target = FontFace;

    fn deref(&self) -> &FontFace {
        &self.face
    }
}

/// The program a descriptor draws with and whether it is a substitute.
type ResolvedProgram = (Arc<FontProgram>, bool);

/// The fonts of one document, resolved once and shared by every page
/// rendered from it.
///
/// Entries are keyed by the object number of an indirect font dictionary,
/// so a store serves one document only: the first document whose renderer
/// it is given to (see
/// [`PageRenderer::set_document_fonts`](crate::renderer::PageRenderer::set_document_fonts)).
/// They are held up to [`DOCUMENT_FONT_BUDGET`] bytes.
pub struct DocumentFonts {
    fonts: BudgetCache<ObjectId, SharedFont>,
    /// The document the store serves.
    document: DocumentBinding,
    /// The installed fonts substitutes and fallbacks are drawn from.
    library: Arc<FontLibrary>,
    /// Source of the identifier of every face made for the document.
    face_ids: Arc<FaceIds>,
    /// Glyph bitmaps of every face made for the document.
    glyphs: GlyphCache,
    /// The identifier under which the stroked glyphs of a face are cached,
    /// by face, selector kind and stroke.
    stroked: Mutex<HashMap<StrokedFace, FaceId>>,
}

/// A face's glyphs under one stroke: the face, whether its glyphs are
/// selected by glyph index (`true`) or by code, and the bit patterns of the
/// stroke's parameters.
type StrokedFace = (FaceId, bool, [u64; 9]);

impl Default for DocumentFonts {
    /// A store drawing substitutes from the standard font directories.
    fn default() -> Self {
        Self::new(&[], true)
    }
}

impl DocumentFonts {
    /// A store drawing substitutes and fallbacks from the fonts in
    /// `font_dirs` (searched in order) and then, when `system_fonts` is
    /// set, the standard font directories.
    #[must_use]
    pub fn new(font_dirs: &[PathBuf], system_fonts: bool) -> Self {
        Self::with_budget(font_dirs, system_fonts, DOCUMENT_FONT_BUDGET)
    }

    /// [`Self::new`] holding fonts up to `budget` bytes.
    fn with_budget(font_dirs: &[PathBuf], system_fonts: bool, budget: usize) -> Self {
        Self {
            fonts: BudgetCache::new(budget),
            document: DocumentBinding::default(),
            library: FontLibrary::shared(font_dirs, system_fonts),
            face_ids: Arc::default(),
            glyphs: GlyphCache::default(),
            stroked: Mutex::default(),
        }
    }

    /// Bind the store to `doc` if it serves no document yet; whether it
    /// serves `doc`.
    pub(crate) fn bind(&self, doc: &pdf::Document) -> bool {
        self.document.bind(doc)
    }

    /// The identifier under which the coverage of the glyphs of the face
    /// `face`, selected by glyph index when `by_gid` and by code otherwise,
    /// stroked with the parameters whose bit patterns are `stroke`, is
    /// cached in the document's glyph cache; one per document, face,
    /// selector kind and stroke.
    #[must_use]
    pub(crate) fn stroked_face_id(&self, face: FaceId, by_gid: bool, stroke: [u64; 9]) -> FaceId {
        let mut stroked = self.stroked.lock().unwrap_or_else(PoisonError::into_inner);
        // The identifiers only name cache entries: past the bound they are
        // dealt afresh, and the glyphs cached under the old ones age out of
        // the byte-bounded glyph cache.
        if stroked.len() >= MAX_STROKED_FACES {
            stroked.clear();
        }
        *stroked
            .entry((face, by_gid, stroke))
            .or_insert_with(|| self.face_ids.next())
    }

    /// The entry of the font dictionary `id`, created empty on first use
    /// and after it was dropped.  Its fields are filled outside the store's
    /// lock; [`Self::weigh`] counts them.
    fn font(&self, id: ObjectId) -> Arc<SharedFont> {
        let font = self.fonts.get(id);
        self.weigh(id, &font);
        font
    }

    /// Count the entry `font` of the font dictionary `id` at its present
    /// size, dropping the fonts least recently selected past the budget.
    fn weigh(&self, id: ObjectId, font: &Arc<SharedFont>) {
        self.fonts.weigh(id, font, font.bytes());
    }

    /// Bytes of the resolved fonts the store holds, as last weighed.
    #[must_use]
    pub fn font_bytes(&self) -> usize {
        self.fonts.bytes()
    }

    /// The entry of the font `key` selects: that of its dictionary when it
    /// is indirect; `None` for a direct dictionary, which has no
    /// document-wide identity.
    fn entry(&self, key: &ResourceKey) -> Option<Arc<SharedFont>> {
        match key {
            ResourceKey::Object(id) => Some(self.font(*id)),
            ResourceKey::Direct { .. } => None,
        }
    }
}

/// What one indirect font dictionary resolves to, independent of the page
/// and of the size it is drawn at.  `None` inside a cell records a failure.
#[derive(Default)]
struct SharedFont {
    descriptor: OnceLock<Arc<FontDescriptor>>,
    /// The `code_to_gid` table computed from the program, `None` when the
    /// descriptor's own table (or the program's charmap) applies.
    code_to_gid: OnceLock<Option<ResolvedTable>>,
    /// Fallback resolver of a font drawn by a substitute.
    fallback: OnceLock<Option<Arc<FallbackResolver>>>,
    /// Face identifier per Trm bit pattern and face slot, so every page
    /// draws the font at one matrix from the same cached bitmaps.
    face_ids: Mutex<HashMap<([u64; 4], FaceSlot), FaceId>>,
}

/// Which of the faces of one font at one matrix a face identifier names.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum FaceSlot {
    /// The font's own face.
    Own,
    /// The face of fallback program `k`.
    Fallback(usize),
    /// The face drawing the vertical form of a CID from its horizontal
    /// glyph.
    Vertical(u32),
}

impl SharedFont {
    /// Bytes the entry holds: the font program, the per-code tables of the
    /// descriptor and the resolved code table, which dominate it.
    fn bytes(&self) -> usize {
        let descriptor = self.descriptor.get().map_or(0, |d| {
            size_of::<FontDescriptor>()
                + d.program.as_ref().map_or(0, |p| p.data().len())
                + size_of_val(d.widths.as_slice())
                + size_of_val(&*d.differences)
                + d.differences
                    .iter()
                    .flatten()
                    .map(|n| n.len())
                    .sum::<usize>()
        });
        let table = self
            .code_to_gid
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |t| size_of_val(t.code_to_gid.as_slice()));
        let face_ids = self
            .face_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
            * size_of::<(([u64; 4], FaceSlot), FaceId)>();
        size_of::<Self>() + descriptor + table + face_ids
    }

    /// The identifier of face `slot` at the matrix `trm`, drawn from `ids`
    /// on first use.
    fn face_id(&self, trm: [u64; 4], slot: FaceSlot, ids: &FaceIds) -> FaceId {
        let mut face_ids = self.face_ids.lock().unwrap_or_else(PoisonError::into_inner);
        *face_ids.entry((trm, slot)).or_insert_with(|| ids.next())
    }
}

/// Per-page cache of resolved font descriptors and loaded font faces.
pub(crate) struct FontCache {
    engine: FontEngine,
    /// Document-wide store for indirect font dictionaries and the glyph
    /// bitmaps of the document.
    shared: Arc<DocumentFonts>,
    /// Descriptor of each font selected on this page.
    descriptors: HashMap<ResourceKey, Arc<FontDescriptor>>,
    /// The faces loaded for the page, `None` for one that failed to load.
    faces: Vec<Option<PageFace>>,
    /// Index into `faces` of the face of each (font dictionary, four
    /// f64-as-u64 bits of the Trm 2×2 matrix).  The full matrix is the key
    /// because the same font can appear at different sizes and skew angles
    /// within a single page.
    face_slots: HashMap<FaceKey, usize>,
    /// The key and index of the face looked up last, which consecutive
    /// text-showing operators mostly share.
    last_face: Option<(FaceKey, usize)>,
}

impl FontCache {
    /// Create a new cache resolving through the document store `shared`,
    /// rasterising glyphs with 8-bit coverage when `antialias` is set and
    /// bilevel otherwise.
    #[must_use]
    pub(crate) fn new(shared: Arc<DocumentFonts>, antialias: bool) -> Self {
        Self {
            engine: FontEngine::with_face_ids(antialias, Arc::clone(&shared.face_ids)),
            shared,
            descriptors: HashMap::new(),
            faces: Vec::new(),
            face_slots: HashMap::new(),
            last_face: None,
        }
    }

    /// The font the resource `name` of `resources` selects, resolving its
    /// descriptor on the first selection of its dictionary.
    ///
    /// A name absent from the `/Font` resources, or whose entry is not a
    /// font dictionary, selects [`fallback_font`] under a key private to
    /// the resource context, so the text it shows is drawn rather than
    /// dropped.
    pub(crate) fn select(&mut self, resources: &PageResources<'_>, name: &[u8]) -> ActiveFont {
        let (key, entry) = resources.font_entry(name).unwrap_or_else(|| {
            let key = ResourceKey::Direct {
                context: resources.resource_context_id(),
                name: name.into(),
            };
            (key, &pdf::Object::Null)
        });
        let shared = &self.shared;
        let descriptor = self
            .descriptors
            .entry(key.clone())
            .or_insert_with(|| {
                let resolve = || {
                    Arc::new(
                        resources
                            .resolve_font_entry(entry)
                            .unwrap_or_else(|| fallback_font(resources.doc())),
                    )
                };
                match &key {
                    ResourceKey::Object(id) => {
                        let font = shared.font(*id);
                        let descriptor = Arc::clone(font.descriptor.get_or_init(resolve));
                        shared.weigh(*id, &font);
                        descriptor
                    }
                    ResourceKey::Direct { .. } => resolve(),
                }
            })
            .clone();
        ActiveFont { key, descriptor }
    }

    /// The document store this cache resolves indirect fonts through.
    #[must_use]
    pub(crate) const fn document_fonts(&self) -> &Arc<DocumentFonts> {
        &self.shared
    }

    /// The face identifier under which the coverage of the Type 3 font
    /// dictionary `id`, drawn with the glyph-to-device matrix `matrix`
    /// (2×2 part), is cached; one per document, font and matrix.
    #[must_use]
    pub(crate) fn type3_face_id(&self, id: ObjectId, matrix: [f64; 4]) -> FaceId {
        self.shared.font(id).face_id(
            matrix.map(f64::to_bits),
            FaceSlot::Own,
            &self.shared.face_ids,
        )
    }

    /// Return the glyph bitmap cache shared by every face of the document.
    #[must_use]
    pub(crate) fn glyph_cache(&self) -> &GlyphCache {
        &self.shared.glyphs
    }

    /// Return a reference to the [`PageFace`] for `font`, loading it on first
    /// use.  `name` is the resource name `font` was selected by, for
    /// diagnostics.
    ///
    /// `trm` is the 2×2 submatrix of the **text rendering matrix** in device
    /// pixels: `font_size × Tm[2×2] × CTM[2×2]`.  It determines both the
    /// rendered pixel size and any shear/rotation.
    ///
    /// `None` (logged once per font and matrix) when the face cannot be
    /// loaded: the matrix is degenerate, or no program, embedded or
    /// substitute, is usable.
    pub(crate) fn get_or_load(
        &mut self,
        font: &ActiveFont,
        name: &[u8],
        trm: [f64; 4],
    ) -> Option<&PageFace> {
        self.get_or_load_showing(font, name, trm, &[])
    }

    /// [`Self::get_or_load`] for showing the string `bytes`: the fallback
    /// glyph of every code of `bytes` a substitute lacks is resolved, and
    /// its fallback face loaded, so that [`PageFace::fallback_glyph`]
    /// answers for each.
    pub(crate) fn get_or_load_showing(
        &mut self,
        font: &ActiveFont,
        name: &[u8],
        trm: [f64; 4],
        bytes: &[u8],
    ) -> Option<&PageFace> {
        // The full 2×2 Trm matrix, as bit patterns, is part of the key: the
        // same font at different sizes or skews needs distinct faces.  Failed
        // loads are stored as `None`, so a font that cannot load is tried once.
        let trm_bits = trm.map(f64::to_bits);
        let slot = match &self.last_face {
            Some(((key, bits), slot)) if *bits == trm_bits && *key == font.key => *slot,
            _ => {
                let key: FaceKey = (font.key.clone(), trm_bits);
                let slot = if let Some(&slot) = self.face_slots.get(&key) {
                    slot
                } else {
                    let face = self.load_face(&font.key, &font.descriptor, trm);
                    if face.is_none() {
                        log::warn!(
                            "font_cache: could not load face for /{} trm={trm:?}",
                            String::from_utf8_lossy(name)
                        );
                    }
                    self.faces.push(face);
                    let slot = self.faces.len() - 1;
                    let _ = self.face_slots.insert(key.clone(), slot);
                    slot
                };
                self.last_face = Some((key, slot));
                slot
            }
        };
        let face = self.faces.get_mut(slot)?.as_mut()?;
        let fallback = face.fallback.is_some();
        let vertical = !face.vertical_fallbacks.is_empty();
        if !bytes.is_empty() && (fallback || vertical) {
            let shared = self.shared.entry(&font.key);
            let loader = FallbackLoader {
                engine: &self.engine,
                ids: &self.shared.face_ids,
                shared: shared.as_deref(),
                trm,
            };
            if fallback {
                loader.prepare(face, &font.descriptor, bytes);
            }
            if vertical && let Some(enc) = &font.descriptor.cid_encoding {
                loader.prepare_vertical(face, enc, bytes);
            }
        }
        Some(face)
    }

    fn load_face(
        &self,
        key: &ResourceKey,
        desc: &FontDescriptor,
        trm: [f64; 4],
    ) -> Option<PageFace> {
        // Pre-flight: reject degenerate matrices before parsing the program.
        // The y-column magnitude (hypot of indices 2 & 3) is the pixel size used by
        // FontFace::new; a value < 1.0 or non-finite produces an unusable face.
        if !trm_pixel_size_valid(trm) {
            log::debug!(
                "font_cache: degenerate trm (size={:.1}), skipping face load",
                f64::hypot(trm[2], trm[3])
            );
            return None;
        }

        let params = FaceParams {
            code_to_gid: Vec::new(),
            mat: trm,
        };
        let shared = self.shared.entry(key);

        let (program, substitute) = resolve_program(desc, &self.shared.library)?;
        let mut face = match &shared {
            Some(shared) => {
                let id =
                    shared.face_id(trm.map(f64::to_bits), FaceSlot::Own, &self.shared.face_ids);
                self.engine
                    .load_program_face_as(id, Arc::clone(&program), params)
            }
            None => self.engine.load_program_face(Arc::clone(&program), params),
        }
        .inspect_err(|e| log::debug!("font_cache: {e}"))
        .ok()?;

        // A substitute resolves codes as the program of a non-embedded font.
        let embedded = !substitute;
        let table = shared.as_ref().map_or_else(
            || resolved_code_to_gid(&face, desc, embedded),
            |shared| {
                shared
                    .code_to_gid
                    .get_or_init(|| resolved_code_to_gid(&face, desc, embedded))
                    .clone()
            },
        );
        let vertical_fallbacks = table.map_or_else(Arc::default, |table| {
            face.code_to_gid = table.code_to_gid;
            table.vertical_fallbacks
        });
        let resolve = || {
            (!embedded)
                .then(|| {
                    FallbackResolver::new(desc, program, Arc::clone(&self.shared.library))
                        .map(Arc::new)
                })
                .flatten()
        };
        let fallback = match &shared {
            Some(shared) => shared.fallback.get_or_init(resolve).clone(),
            None => resolve(),
        };
        if let (ResourceKey::Object(id), Some(shared)) = (key, &shared) {
            self.shared.weigh(*id, shared);
        }
        Some(PageFace {
            face,
            substitute,
            fallback,
            fallback_faces: Vec::new(),
            fallback_glyphs: FallbackGlyphs::new(desc.cid_encoding.is_none()),
            vertical_fallbacks,
            vertical_faces: HashMap::new(),
        })
    }
}

/// What loading the fallback faces of a [`PageFace`] needs from its
/// [`FontCache`].
struct FallbackLoader<'a> {
    engine: &'a FontEngine,
    ids: &'a FaceIds,
    /// Document store entry of an indirect font, for stable face IDs.
    shared: Option<&'a SharedFont>,
    trm: [f64; 4],
}

impl FallbackLoader<'_> {
    /// Resolve the fallback glyph of every code of `bytes` not yet seen by
    /// `face`, loading the fallback faces they select.  A code of a simple
    /// font is looked up only when the substitute maps it to `.notdef`; a
    /// CID of a composite font whenever its character is known, since the
    /// substitute's table keeps a glyph-order reading for a character it
    /// lacks.
    fn prepare(&self, face: &mut PageFace, desc: &FontDescriptor, bytes: &[u8]) {
        let Some(resolver) = face.fallback.clone() else {
            return;
        };
        let simple = desc.cid_encoding.is_none();
        let mut visit = |code: u32, cid: u32| {
            if face.fallback_glyphs.get(code, cid).is_some() {
                return;
            }
            let glyph = (!simple || face.face.glyph_index(code) == 0)
                .then(|| resolver.glyph(code, cid))
                .flatten()
                .filter(|&(slot, _)| self.ensure_face(face, &resolver, slot));
            face.fallback_glyphs.insert(code, cid, glyph);
        };
        CidEncoding::shown_codes(desc.cid_encoding.as_ref(), bytes)
            .for_each(|d| visit(d.code, d.value));
    }

    /// Make the face drawing each vertical-form CID of `bytes` (shown in a
    /// font encoded by `enc`) that `face` draws by a horizontal glyph, not
    /// yet seen: `face` with the glyph mapped in em space to stand in for
    /// its vertical form ([`glyph_transform`]).
    fn prepare_vertical(&self, face: &mut PageFace, enc: &CidEncoding, bytes: &[u8]) {
        for decoded in enc.codes(bytes) {
            let cid = decoded.value;
            let Some(&fallback) = face.vertical_fallbacks.get(&cid) else {
                continue;
            };
            if face.vertical_faces.contains_key(&cid) {
                continue;
            }
            let made = self.vertical_face(&face.face, enc, cid, fallback);
            let _ = face.vertical_faces.insert(cid, made);
        }
    }

    /// `face` with glyph `cid` mapped in em space by `fallback` to stand in
    /// for its vertical form, with the glyph's selector there; `None` when
    /// the mapping is degenerate or the glyph has no selector.
    fn vertical_face(
        &self,
        face: &FontFace,
        enc: &CidEncoding,
        cid: u32,
        fallback: VerticalFallback,
    ) -> Option<(FontFace, u32)> {
        let gid = face.glyph_index(cid);
        let program = face.program();
        let bounds = program.bounds(gid);
        let transform = glyph_transform(fallback, enc.vertical_metrics_for_cid(cid), bounds)?;
        let selector = program.gid_to_selector(gid)?;
        let id = self.shared.map_or_else(
            || self.ids.next(),
            |shared| {
                shared.face_id(
                    self.trm.map(f64::to_bits),
                    FaceSlot::Vertical(cid),
                    self.ids,
                )
            },
        );
        Some((face.transformed(id, transform)?, selector))
    }

    /// Load the face of fallback program `slot` at this matrix into
    /// `face`, once; `false` when it cannot be loaded.
    fn ensure_face(&self, face: &mut PageFace, resolver: &FallbackResolver, slot: usize) -> bool {
        if face.fallback_faces.len() <= slot {
            face.fallback_faces.resize_with(slot + 1, || None);
        }
        if face.fallback_faces[slot].is_some() {
            return true;
        }
        let Some(program) = resolver.program(slot) else {
            return false;
        };
        let params = FaceParams {
            code_to_gid: Vec::new(),
            mat: self.trm,
        };
        let loaded = match self.shared {
            Some(shared) => {
                let id = shared.face_id(
                    self.trm.map(f64::to_bits),
                    FaceSlot::Fallback(slot),
                    self.ids,
                );
                self.engine.load_program_face_as(id, program, params)
            }
            None => self.engine.load_program_face(program, params),
        }
        .inspect_err(|e| log::debug!("font_cache: fallback face: {e}"))
        .ok();
        let loaded_ok = loaded.is_some();
        face.fallback_faces[slot] = loaded;
        loaded_ok
    }
}

/// The program a descriptor draws with: its embedded program, else the
/// substitute of its style from `library`, for a font without a usable
/// program.  `None` when no substitute is available either.
fn resolve_program(desc: &FontDescriptor, library: &FontLibrary) -> Option<ResolvedProgram> {
    desc.program.clone().map_or_else(
        || {
            substitute_program(desc.substitute, desc.face_name.as_ref(), library)
                .map(|program| (program, true))
        },
        |program| Some((program, false)),
    )
}

// ── Shared size-validation ────────────────────────────────────────────────────

/// Return `true` if the y-column magnitude of `trm` (the face's nominal
/// pixel size) is a finite value ≥ 1.0.
///
/// This mirrors the validation the font engine applies and rejects
/// obviously degenerate matrices before the font program is parsed.
pub(crate) fn trm_pixel_size_valid(trm: [f64; 4]) -> bool {
    let size = f64::hypot(trm[2], trm[3]);
    size.is_finite() && size >= 1.0
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::test_fonts::{ahem, cache, composite_substitute, diffs, face_showing, simple};
    use super::*;
    use crate::resources::cmap::parse_cmap;
    use crate::resources::font::{BaseEncoding, PdfFontKind};
    use crate::resources::font_substitute::SubstituteStyle;

    /// Whether an installed face maps U+0915 (Devanagari KA), the probe of
    /// the fallback tests; they are skipped on a host without one.
    fn devanagari_installed() -> bool {
        let found = FontLibrary::shared(&[], true)
            .fallback_program(SubstituteStyle::default(), 0x0915)
            .is_some();
        if !found {
            eprintln!("no installed face maps U+0915; skipping");
        }
        found
    }

    /// Lookups alternating between fonts and matrices each get the face
    /// of their own font at their own matrix, loaded once.
    #[test]
    fn alternating_lookups_get_their_own_faces() {
        let mut cache = cache();
        let embedded = |id: u32| ActiveFont {
            key: ResourceKey::Object((id, 0)),
            descriptor: Arc::new(simple(
                PdfFontKind::TrueType,
                Some(ahem()),
                diffs(&[]),
                BaseEncoding::Standard,
            )),
        };
        let (one, two) = (embedded(1), embedded(2));
        let (small, large) = ([20.0, 0.0, 0.0, 20.0], [40.0, 0.0, 0.0, 40.0]);
        let mut face = |font: &ActiveFont, trm: [f64; 4]| {
            let face = cache
                .get_or_load_showing(font, b"F", trm, b"A")
                .expect("face loads");
            (face.id, face.size_px)
        };
        let first = face(&one, small);
        assert_eq!(first.1, 20);
        let large_one = face(&one, large);
        assert_eq!(large_one.1, 40);
        let small_two = face(&two, small);
        assert_ne!(small_two.0, first.0, "another font has another face");
        assert_eq!(face(&two, small), small_two, "a repeated lookup");
        assert_eq!(face(&one, small), first, "the face is not reloaded");
        assert_eq!(face(&one, large), large_one);
        assert_eq!(face(&two, small), small_two);
        assert_eq!(cache.faces.len(), 3);
    }

    /// A non-embedded simple font naming a Devanagari glyph draws it from
    /// an installed face that maps it, at the code's position in the
    /// shown string; codes the substitute draws stay with it.
    #[test]
    fn substitute_lacking_a_glyph_draws_it_from_a_fallback_face() {
        if !devanagari_installed() {
            return;
        }
        let desc = simple(
            PdfFontKind::TrueType,
            None,
            diffs(&[(65, "uni0915")]),
            BaseEncoding::WinAnsi,
        );
        let mut cache = cache();
        let face = face_showing(&mut cache, desc, b"AB");
        assert_eq!(face.code_to_gid[65], 0, "the substitute lacks U+0915");
        let (fallback, gid) = face
            .fallback_glyph(65, 65)
            .expect("a fallback draws U+0915");
        assert!(!std::ptr::eq(fallback.program(), face.program()));
        assert_eq!(gid, fallback.program().char_index(0x0915));
        assert!(
            fallback
                .make_glyph_by_gid(gid, 0)
                .is_some_and(|g| g.data.iter().any(|&c| c != 0))
        );
        assert!(
            face.fallback_glyph(66, 66).is_none(),
            "B stays with the substitute"
        );
        assert!(face.fallback_glyph(67, 67).is_none(), "C was not shown");
    }

    /// A composite font without a program, through its `ToUnicode` map,
    /// draws a character its substitute lacks from a fallback face, in
    /// place of the glyph-order reading its table keeps for that CID.
    #[test]
    fn non_embedded_cid_font_draws_missing_characters_from_a_fallback() {
        if !devanagari_installed() {
            return;
        }
        let to_unicode = parse_cmap(
            b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
              2 beginbfchar\n<0003> <0915>\n<0004> <0048>\nendbfchar\n",
        )
        .expect("parses");
        let desc = composite_substitute(Some(to_unicode), SubstituteStyle::default());
        let mut cache = cache();
        let face = face_showing(&mut cache, desc, b"\x00\x03\x00\x04");
        assert_eq!(face.code_to_gid[3], 3, "glyph-order reading in the table");
        assert!(
            face.fallback_glyph(3, 3).is_some(),
            "a fallback draws U+0915"
        );
        assert!(
            face.fallback_glyph(4, 4).is_none(),
            "H stays with the substitute"
        );
    }

    /// A `ToUnicode` map spanning the whole code space resolves only the
    /// codes shown: one shown code costs one lookup, however many the map
    /// covers.
    #[test]
    fn full_range_to_unicode_resolves_only_shown_codes() {
        let to_unicode = parse_cmap(
            b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
              1 beginbfrange\n<0000> <FFFF> <0000>\nendbfrange\n",
        )
        .expect("parses");
        let desc = composite_substitute(Some(to_unicode), SubstituteStyle::default());
        let mut cache = cache();
        let face = face_showing(&mut cache, desc, b"\x00\x48\x09\x15");
        assert_eq!(face.fallback_glyphs.len(), 2);
        assert!(
            face.fallback_glyph(0x48, 0x48).is_none(),
            "H is the substitute's"
        );
    }

    /// Past the budget, the store drops the font least recently selected,
    /// which is resolved afresh on its next selection; the fonts held are
    /// counted at their program's size.
    #[test]
    fn fonts_past_the_budget_are_dropped_least_recent_first() {
        let mut padded = ahem();
        padded.resize(padded.len() + (1 << 20), 0);
        let size = padded.len();
        let desc = Arc::new(simple(
            PdfFontKind::TrueType,
            Some(padded),
            diffs(&[]),
            BaseEncoding::Standard,
        ));
        let store = DocumentFonts::with_budget(&[], false, 3 * size);
        let select = |n: u32| {
            let font = store.font((n, 0));
            let _ = font.descriptor.get_or_init(|| Arc::clone(&desc));
            store.weigh((n, 0), &font);
            font
        };
        let first = select(1);
        assert!(store.font_bytes() >= size, "the program is counted");
        let _ = select(2);
        assert!(Arc::ptr_eq(&first, &select(1)), "1 is held");
        let _ = select(3);
        assert_eq!(store.fonts.len(), 2, "2, the oldest, is dropped");
        assert!(store.font_bytes() < 3 * size);
        assert!(Arc::ptr_eq(&first, &select(1)), "1 was selected after 2");
        assert!(
            store.font((2, 0)).descriptor.get().is_none(),
            "2 is made afresh"
        );
    }

    /// An embedded program draws its own glyphs only: it has no resolver.
    #[test]
    fn embedded_font_has_no_fallbacks() {
        let desc = simple(
            PdfFontKind::TrueType,
            Some(ahem()),
            diffs(&[(65, "uni0915")]),
            BaseEncoding::WinAnsi,
        );
        let mut cache = cache();
        let face = face_showing(&mut cache, desc, b"A");
        assert!(face.fallback.is_none());
        assert!(face.fallback_glyph(65, 65).is_none());
    }
}
