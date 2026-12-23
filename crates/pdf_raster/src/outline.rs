//! The document outline (ISO 32000-2 §12.3.3): its entries in document
//! order, each with the page its destination (§12.3.2) names.
//!
//! Every structure read here is the document's and may be malformed or
//! cyclic.  No function recurses on it; each loop is bounded by a set of
//! the objects already visited, by [`MAX_OUTLINE_ITEMS`], by
//! [`MAX_NAME_TREE_DEPTH`] or by [`MAX_NAME_TREE_WORK`], and what a call
//! allocates is bounded by [`MAX_OUTLINE_ITEMS`], [`MAX_TITLE_BYTES`] and
//! the size of the document.
//!
//! The set of visited name-tree nodes holds the nodes, not the `/Names`
//! and `/Kids` arrays they refer to, and one array may be the value of
//! many nodes; the walk of the name tree therefore scans at most
//! [`MAX_NAME_TREE_WORK`] pairs and kids, 4 194 304, whatever the tree
//! holds.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Bound;
use std::sync::Arc;

use pdf::{Dictionary, Document, Object, Resolved};

use crate::RasterSession;

/// The greatest number of entries [`RasterSession::outline`] returns.
const MAX_OUTLINE_ITEMS: usize = 100_000;

/// The greatest number of `/Kids` levels descended below the root of a
/// name tree.
const MAX_NAME_TREE_DEPTH: usize = 64;

/// The greatest number of `/Names` pairs plus `/Kids` entries one walk of
/// a name tree scans.  An array referenced from several nodes is scanned
/// once per node, so a tree of nodes sharing one array describes a
/// product of pairs in linear space; the walk ends at this bound instead.
const MAX_NAME_TREE_WORK: usize = 1 << 22;

/// The greatest number of title bytes, as the document holds them, that
/// one call decodes.  A title string shared by many entries counts once
/// for each.
const MAX_TITLE_BYTES: usize = 16 << 20;

/// One entry of a document's outline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineItem {
    /// The entry's title; empty when it has none or one that is not a string.
    pub title: String,
    /// The page it opens, from 1 and numbered as the session numbers its
    /// pages; `None` when the entry has no destination or one that names
    /// no page the session numbers.
    pub page: Option<u32>,
    /// The number of ancestors of the entry: 0 for a top-level entry.
    pub level: u32,
}

impl RasterSession {
    /// The document's outline in document order; empty when it has none.
    ///
    /// An entry follows its parent and precedes its parent's next sibling.
    /// The page of an entry is that of its `/Dest`, or without one of its
    /// `/GoTo` action: an explicit destination, or a named one looked up
    /// in the catalogue's `/Dests` dictionary and its `/Names /Dests` name
    /// tree.
    ///
    /// A malformed outline is a shorter one, never an error: an entry that
    /// is not a dictionary, or one reached a second time, ends its chain
    /// of siblings there; at most 100 000 entries are read, and at most
    /// 16 MiB of title strings, past which titles are empty; a name tree
    /// is descended at most 64 levels, and at most 4 194 304 of its pairs
    /// and kids are scanned, past which a name not yet found has no page.
    /// Each kind of cut is logged once per call at `warn`.
    #[must_use]
    pub fn outline(&self) -> Vec<OutlineItem> {
        read(&self.doc, self.total_pages)
    }
}

/// A kind of cut of the outline or of the name tree.
#[derive(Clone, Copy)]
enum Cut {
    Malformed,
    Cycle,
    Limit,
    Titles,
    TreeMalformed,
    TreeCycle,
    TreeDepth,
    TreeWork,
}

/// The kinds of cut already logged by one call, one bit each.
#[derive(Default)]
struct Cuts(u8);

impl Cuts {
    /// Log `message` at `warn` when it is the first of its kind.
    fn warn(&mut self, cut: Cut, message: &str) {
        let bit = 1 << cut as u8;
        if self.0 & bit == 0 {
            self.0 |= bit;
            log::warn!("outline: {message}");
        }
    }
}

/// The destination of an entry, as far as it is known without the name
/// tree.
enum Target {
    /// The page, or none.
    Page(Option<u32>),
    /// The key to look up in the `/Names /Dests` name tree.
    Named(Arc<[u8]>),
}

/// A link of an outline dictionary to another entry.
enum Link {
    Absent,
    To(u32),
    Malformed,
}

/// The link under `key` of `dict`: an indirect reference, by object number.
fn link(dict: &Dictionary, key: &[u8]) -> Link {
    match dict.get(key) {
        None | Some(Object::Null) => Link::Absent,
        Some(Object::Reference(id)) => Link::To(id.0),
        Some(_) => Link::Malformed,
    }
}

/// The value under `key` of `dict` with references followed; `None` when
/// it is absent or cannot be read.
fn entry<'a>(doc: &Document, dict: &'a Dictionary, key: &[u8]) -> Option<Resolved<'a>> {
    doc.resolve(dict.get(key)?).ok()
}

/// The pages of a session by object number, from 1 and numbered as the
/// session numbers them: object `o` has page `n` exactly when `n` is the
/// least page of `1..=count` that [`Document::get_page`] resolves to `o`.
struct Pages {
    by_object: HashMap<u32, u32>,
    /// The session's page count.
    count: u32,
}

impl Pages {
    /// The pages of `doc` in a session of `count` pages.
    ///
    /// The session numbers pages by descent through the `/Count` entries
    /// of the page tree, which on a tree whose counts describe it is the
    /// order of a walk of the tree.  A walk that yields `count` pages
    /// numbers them; otherwise the counts and the tree disagree, and each
    /// page is resolved as the session resolves it.
    fn of(doc: &Document, count: u32) -> Self {
        let mut by_object = HashMap::new();
        let walked: Vec<u32> = doc.get_pages().map(|(_, id)| id.0).collect();
        if u32::try_from(walked.len()) == Ok(count) {
            for (number, object) in (1..=count).zip(walked) {
                let _ = by_object.entry(object).or_insert(number);
            }
        } else {
            for index in 0..count {
                if let Ok(id) = doc.get_page(index) {
                    let _ = by_object.entry(id.0).or_insert(index + 1);
                }
            }
        }
        Self { by_object, count }
    }

    /// The page an explicit destination array names: its first element is
    /// a reference to a page object or a page index from 0, below the
    /// session's page count.
    fn of_array(&self, dest: &[Object]) -> Option<u32> {
        match dest.first()? {
            Object::Reference(id) => self.by_object.get(&id.0).copied(),
            Object::Integer(index) => u32::try_from(*index)
                .ok()
                .filter(|&index| index < self.count)
                .map(|index| index + 1),
            _ => None,
        }
    }

    /// The page of the value a named destination resolves to: an explicit
    /// destination array, or a dictionary holding one under `/D`.
    fn of_value(&self, doc: &Document, value: &Object) -> Option<u32> {
        let value = doc.resolve(value).ok()?;
        match &*value {
            Object::Array(dest) => self.of_array(dest),
            Object::Dictionary(dict) => self.of_array(entry(doc, dict, b"D")?.as_array()?),
            _ => None,
        }
    }
}

/// The keys to look up in the name tree, each held once however many
/// entries name it.
type Keys = BTreeSet<Arc<[u8]>>;

/// The target of the outline entry `item`: that of its `/Dest`, or
/// without one of the `/D` of its action when that is a `/GoTo`.  A
/// `/Dest` that is null, directly or through references, is no `/Dest`.
fn target(
    doc: &Document,
    pages: &Pages,
    named: Option<&Dictionary>,
    wanted: &mut Keys,
    item: &Dictionary,
) -> Target {
    let mut of = |dest: Option<Resolved<'_>>| {
        dest.map_or(Target::Page(None), |dest| {
            explicit_or_named(doc, pages, named, wanted, &dest)
        })
    };
    if let Some(dest) = item.get(b"Dest") {
        match doc.resolve(dest) {
            Ok(dest) if matches!(*dest, Object::Null) => {}
            dest => return of(dest.ok()),
        }
    }
    let Some(action) = entry(doc, item, b"A") else {
        return Target::Page(None);
    };
    let Some(action) = action.as_dict() else {
        return Target::Page(None);
    };
    let is_goto = entry(doc, action, b"S").is_some_and(|s| s.as_name() == Some(b"GoTo"));
    if is_goto {
        of(entry(doc, action, b"D"))
    } else {
        Target::Page(None)
    }
}

/// The target of the destination `dest`: an array is an explicit
/// destination; a name is looked up in `named`, the catalogue's `/Dests`
/// dictionary, and is left to the name tree when it is not there; a string
/// is left to the name tree.  A key left to the name tree is added to
/// `wanted`.
fn explicit_or_named(
    doc: &Document,
    pages: &Pages,
    named: Option<&Dictionary>,
    wanted: &mut Keys,
    dest: &Object,
) -> Target {
    let key = match dest {
        Object::Array(dest) => return Target::Page(pages.of_array(dest)),
        Object::Name(name) => match named.and_then(|named| named.get(name)) {
            Some(value) => return Target::Page(pages.of_value(doc, value)),
            None => name,
        },
        Object::String(key, _) => key,
        _ => return Target::Page(None),
    };
    let key = wanted.get(key.as_slice()).cloned().unwrap_or_else(|| {
        let key: Arc<[u8]> = Arc::from(key.as_slice());
        let _ = wanted.insert(Arc::clone(&key));
        key
    });
    Target::Named(key)
}

/// The title of the outline entry `item`: its `/Title` text string, or
/// the empty string when it has none, it is not a string, or it is longer
/// than `budget`, the title bytes this call may still decode.
fn title(doc: &Document, item: &Dictionary, budget: &mut usize, cuts: &mut Cuts) -> String {
    let Some(title) = entry(doc, item, b"Title") else {
        return String::new();
    };
    let Some(title) = title.as_str() else {
        return String::new();
    };
    let Some(rest) = budget.checked_sub(title.len()) else {
        cuts.warn(
            Cut::Titles,
            "more than 16 MiB of titles; the titles that do not fit are left empty",
        );
        return String::new();
    };
    *budget = rest;
    pdf::text_string::decode(title)
}

/// The outline of `doc` in a session of `total_pages` pages.
fn read(doc: &Document, total_pages: u32) -> Vec<OutlineItem> {
    let Ok(catalog) = doc.catalog() else {
        return Vec::new();
    };
    let Some(root) = catalog.get(b"Outlines") else {
        return Vec::new();
    };
    let mut cuts = Cuts::default();
    let Ok(root) = doc.resolve(root) else {
        cuts.warn(Cut::Malformed, "/Outlines cannot be read");
        return Vec::new();
    };
    let Some(root_dict) = root.as_dict() else {
        if !matches!(*root, Object::Null) {
            cuts.warn(Cut::Malformed, "/Outlines is not a dictionary");
        }
        return Vec::new();
    };
    let first = match link(root_dict, b"First") {
        Link::Absent => return Vec::new(),
        Link::To(first) => first,
        Link::Malformed => {
            cuts.warn(Cut::Malformed, "/First of /Outlines is not a reference");
            return Vec::new();
        }
    };

    let pages = Pages::of(doc, total_pages);
    let named = entry(doc, &catalog, b"Dests");
    let named = named.as_ref().and_then(|named| named.as_dict());

    let mut items = Vec::new();
    let mut targets = Vec::new();
    let mut wanted = Keys::new();
    let mut title_budget = MAX_TITLE_BYTES;
    // Object numbers of the entries read, and of the outline root.
    let mut visited = HashSet::new();
    if let Some(Object::Reference(id)) = catalog.get(b"Outlines") {
        let _ = visited.insert(id.0);
    }
    // Entries still to read, the next one last.  Each entry read pushes at
    // most its next sibling and then its first child, so the child's
    // subtree is read before the sibling.
    let mut pending = vec![(first, 0_u32)];
    while let Some((number, level)) = pending.pop() {
        if items.len() >= MAX_OUTLINE_ITEMS {
            cuts.warn(
                Cut::Limit,
                "more than 100000 entries; the rest are not read",
            );
            break;
        }
        if !visited.insert(number) {
            cuts.warn(
                Cut::Cycle,
                "an entry is linked a second time; its chain ends there",
            );
            continue;
        }
        let object = doc.get_object((number, 0));
        let Some(item) = object.as_deref().ok().and_then(|object| match object {
            Object::Dictionary(item) => Some(item),
            _ => None,
        }) else {
            cuts.warn(
                Cut::Malformed,
                "an entry is not a dictionary; its chain ends there",
            );
            continue;
        };
        items.push(OutlineItem {
            title: title(doc, item, &mut title_budget, &mut cuts),
            page: None,
            level,
        });
        targets.push(target(doc, &pages, named, &mut wanted, item));
        for (key, level) in [(&b"Next"[..], level), (b"First", level.saturating_add(1))] {
            match link(item, key) {
                Link::Absent => {}
                Link::To(number) => pending.push((number, level)),
                Link::Malformed => cuts.warn(
                    Cut::Malformed,
                    "a link of an entry is not a reference; its chain ends there",
                ),
            }
        }
    }

    let values = if wanted.is_empty() {
        HashMap::new()
    } else {
        name_tree_values(doc, &catalog, &wanted, &mut cuts)
    };
    for (item, target) in items.iter_mut().zip(targets) {
        item.page = match target {
            Target::Page(page) => page,
            Target::Named(key) => values
                .get(&*key)
                .and_then(|value| pages.of_value(doc, value)),
        };
    }
    items
}

/// The values of the keys `wanted` in the `/Names /Dests` name tree of
/// `catalog` (§7.9.6), the first in document order where a key is
/// repeated; a key the tree lacks has no entry.
///
/// One walk of the tree serves every key.  A node is visited once, by
/// object number, nodes more than [`MAX_NAME_TREE_DEPTH`] levels below
/// the root are not read, and the walk ends once it has scanned
/// [`MAX_NAME_TREE_WORK`] pairs and kids.
fn name_tree_values(
    doc: &Document,
    catalog: &Dictionary,
    wanted: &Keys,
    cuts: &mut Cuts,
) -> HashMap<Arc<[u8]>, Object> {
    let mut walk = NameTreeWalk {
        doc,
        wanted,
        found: HashMap::new(),
        visited: HashSet::new(),
        pending: Vec::new(),
        budget: MAX_NAME_TREE_WORK,
        cuts,
    };
    let Some(names) = entry(doc, catalog, b"Names") else {
        return walk.found;
    };
    let Some(names) = names.as_dict() else {
        return walk.found;
    };
    if let Some(Object::Reference(id)) = names.get(b"Dests") {
        let _ = walk.visited.insert(id.0);
    }
    let Some(root) = entry(doc, names, b"Dests") else {
        return walk.found;
    };
    let Some(root) = root.as_dict() else {
        if !matches!(*root, Object::Null) {
            walk.cuts
                .warn(Cut::TreeMalformed, "the name tree is not a dictionary");
        }
        return walk.found;
    };
    walk.node(root, 0);
    while let Some((number, depth)) = walk.pending.pop() {
        if walk.found.len() == wanted.len() {
            break;
        }
        let object = doc.get_object((number, 0));
        let Some(node) = object.as_deref().ok().and_then(|object| match object {
            Object::Dictionary(node) => Some(node),
            _ => None,
        }) else {
            walk.cuts
                .warn(Cut::TreeMalformed, "a name tree node is not a dictionary");
            continue;
        };
        if !walk.excluded_by_limits(node) {
            walk.node(node, depth);
        }
    }
    walk.found
}

/// The state of one walk of a name tree.
struct NameTreeWalk<'a> {
    doc: &'a Document,
    wanted: &'a Keys,
    found: HashMap<Arc<[u8]>, Object>,
    /// Object numbers of the nodes pushed to `pending`, and of the root.
    visited: HashSet<u32>,
    /// Nodes still to read with their depth, the next one last.
    pending: Vec<(u32, usize)>,
    /// Work left of [`MAX_NAME_TREE_WORK`].
    budget: usize,
    cuts: &'a mut Cuts,
}

impl NameTreeWalk<'_> {
    /// Take one unit from the budget, for a pair or a kid scanned; on
    /// exhaustion the walk ends: no node is left pending.
    fn charge(&mut self) -> bool {
        if let Some(left) = self.budget.checked_sub(1) {
            self.budget = left;
            return true;
        }
        self.cuts.warn(
            Cut::TreeWork,
            "the name tree repeats its arrays past 4194304 pairs and kids; \
             the names not found by then have no page",
        );
        self.pending.clear();
        false
    }

    /// `true` when the `/Limits` of `node` are two strings, the first not
    /// greater than the second, and no wanted key lies between them.
    /// `/Limits` of any other shape exclude nothing.
    fn excluded_by_limits(&self, node: &Dictionary) -> bool {
        let Some(limits) = entry(self.doc, node, b"Limits") else {
            return false;
        };
        let Some([least, greatest]) = limits.as_array() else {
            return false;
        };
        let (Ok(least), Ok(greatest)) = (self.doc.resolve(least), self.doc.resolve(greatest))
        else {
            return false;
        };
        let (Some(least), Some(greatest)) = (least.as_str(), greatest.as_str()) else {
            return false;
        };
        least <= greatest
            && self
                .wanted
                .range::<[u8], _>((Bound::Included(least), Bound::Included(greatest)))
                .next()
                .is_none()
    }

    /// Record the wanted keys among the `/Names` pairs of `node`, at
    /// `depth` levels below the root, and queue its `/Kids`; each pair
    /// and each kid is charged to the budget.
    fn node(&mut self, node: &Dictionary, depth: usize) {
        if let Some(names) = entry(self.doc, node, b"Names")
            && let Some(names) = names.as_array()
        {
            for [key, value] in names.as_chunks::<2>().0 {
                if !self.charge() {
                    return;
                }
                let Ok(key) = self.doc.resolve(key) else {
                    continue;
                };
                if let Some(key) = key.as_str()
                    && let Some(key) = self.wanted.get(key)
                    && !self.found.contains_key(key)
                {
                    let _ = self.found.insert(Arc::clone(key), value.clone());
                }
            }
        }
        let Some(kids) = entry(self.doc, node, b"Kids") else {
            return;
        };
        let Some(kids) = kids.as_array() else {
            return;
        };
        if depth >= MAX_NAME_TREE_DEPTH {
            self.cuts.warn(
                Cut::TreeDepth,
                "the name tree is deeper than 64 levels; deeper nodes are not read",
            );
            return;
        }
        // Pushed in reverse, so that the first kid is read first.
        for kid in kids.iter().rev() {
            if !self.charge() {
                return;
            }
            let Object::Reference(id) = kid else {
                self.cuts
                    .warn(Cut::TreeMalformed, "a name tree kid is not a reference");
                continue;
            };
            if self.visited.insert(id.0) {
                self.pending.push((id.0, depth + 1));
            } else {
                self.cuts
                    .warn(Cut::TreeCycle, "a name tree node is linked a second time");
            }
        }
    }
}
