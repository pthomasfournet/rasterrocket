//! `RasterSession::outline` reads a document's outline: titles, levels and
//! the pages of destinations, and ends on every malformed or cyclic
//! structure with the entries read before it.

#[expect(
    dead_code,
    reason = "each test binary compiles all shared helpers and uses a subset"
)]
mod common;

use std::fmt::Write as _;
use std::process::Command;

use common::assemble_pdf;
use rasterrocket::{BackendPolicy, OutlineItem, Password, SessionConfig, open_session_from_bytes};

/// The greatest number of entries `outline` returns.
const MAX_OUTLINE_ITEMS: usize = 100_000;

/// A three-page document: catalogue 1 with the entries `catalogue`, page
/// tree 2, pages 3, 4 and 5 (pages 1, 2 and 3), then `rest` from object 6.
fn document(catalogue: &str, rest: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalogue} >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_vec(),
    ];
    for _ in 0..3 {
        objects.push(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec());
    }
    objects.extend(rest.iter().map(|body| body.clone().into_bytes()));
    assemble_pdf(&objects)
}

/// [`document`] with `/Outlines 6 0 R` and `catalogue` in its catalogue.
fn outlined(catalogue: &str, rest: &[&str]) -> Vec<u8> {
    let rest: Vec<String> = rest.iter().map(|&body| body.to_owned()).collect();
    document(&format!("/Outlines 6 0 R {catalogue}"), &rest)
}

fn outline_of(pdf: Vec<u8>) -> Vec<OutlineItem> {
    open_session_from_bytes(pdf, &SessionConfig::with_policy(BackendPolicy::CpuOnly))
        .expect("open")
        .outline()
}

fn item(title: &str, page: Option<u32>, level: u32) -> OutlineItem {
    OutlineItem {
        title: title.to_owned(),
        page,
        level,
    }
}

#[test]
fn a_nested_outline_reads_in_document_order() {
    let pdf = outlined(
        "",
        &[
            "<< /Type /Outlines /First 7 0 R /Last 10 0 R /Count 4 >>",
            "<< /Title (A) /Parent 6 0 R /Next 10 0 R /First 8 0 R /Last 9 0 R /Count 2 \
              /Dest [3 0 R /Fit] >>",
            "<< /Title (B) /Parent 7 0 R /Next 9 0 R /Dest [4 0 R /Fit] >>",
            "<< /Title (C) /Parent 7 0 R /Prev 8 0 R /Dest [4 0 R /Fit] >>",
            "<< /Title (D) /Parent 6 0 R /Prev 7 0 R /Dest [5 0 R /Fit] >>",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("A", Some(1), 0),
            item("B", Some(2), 1),
            item("C", Some(2), 1),
            item("D", Some(3), 0),
        ]
    );
}

#[test]
fn titles_decode_from_pdfdoc_and_utf16() {
    let pdf = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (Plain) /Next 8 0 R >>",
            "<< /Title <FEFF00C9007400E9> /Next 9 0 R >>",
            "<< /Title 10 0 R >>",
            "(pr\\351 \\200)",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("Plain", None, 0),
            item("\u{c9}t\u{e9}", None, 0),
            item("pr\u{e9} \u{2022}", None, 0),
        ]
    );
}

#[test]
fn a_goto_action_gives_the_page() {
    let pdf = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (direct) /Next 8 0 R /A << /S /GoTo /D [4 0 R /XYZ 0 0 0] >> >>",
            "<< /Title (indirect) /Next 10 0 R /A 9 0 R >>",
            "<< /Type /Action /S /GoTo /D 11 0 R >>",
            "<< /Title (both) /Dest [3 0 R /Fit] /A << /S /GoTo /D [5 0 R /Fit] >> >>",
            "[5 0 R /Fit]",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("direct", Some(2), 0),
            item("indirect", Some(3), 0),
            item("both", Some(1), 0),
        ]
    );
}

#[test]
fn a_named_destination_resolves_through_the_catalogue_dictionary() {
    let pdf = outlined(
        "/Dests << /ch1 [4 0 R /Fit] /ch2 << /D [5 0 R /Fit] >> /ch3 9 0 R >>",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (one) /Dest /ch1 /Next 8 0 R >>",
            "<< /Title (two) /A << /S /GoTo /D /ch2 >> /Next 10 0 R >>",
            "[3 0 R /Fit]",
            "<< /Title (three) /Dest /ch3 /Next 11 0 R >>",
            "<< /Title (absent) /Dest /ch4 >>",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("one", Some(2), 0),
            item("two", Some(3), 0),
            item("three", Some(1), 0),
            item("absent", None, 0),
        ]
    );
}

/// Objects 8 to 11: a name tree with one `/Kids` level, whose second leaf
/// holds `ch1` (page 1), `ch2` (a dictionary with `/D`, page 2) and `ch3`
/// (page 3), with `limits` as that leaf's `/Limits` entry.
fn name_tree(limits: &str) -> [String; 4] {
    [
        "<< /Kids [9 0 R 10 0 R] >>".to_owned(),
        "<< /Limits [(a) (b)] /Names [(a) [5 0 R /Fit] (b) [5 0 R /Fit]] >>".to_owned(),
        format!("<< {limits} /Names [(ch1) [3 0 R /Fit] (ch2) 11 0 R (ch3) [5 0 R /Fit]] >>"),
        "<< /D [4 0 R /Fit] >>".to_owned(),
    ]
}

/// A document whose outline is one entry `(entry)` with destination
/// `dest`, and whose `/Names /Dests` is [`name_tree`] with `limits`.
fn with_name_tree(dest: &str, limits: &str) -> Vec<u8> {
    let mut rest = vec![
        "<< /First 7 0 R >>".to_owned(),
        format!("<< /Title (entry) {dest} >>"),
    ];
    rest.extend(name_tree(limits));
    document("/Outlines 6 0 R /Names << /Dests 8 0 R >>", &rest)
}

#[test]
fn a_string_destination_resolves_through_the_name_tree() {
    let limits = "/Limits [(ch1) (ch3)]";
    for (dest, page) in [
        ("/Dest (ch2)", Some(2)),
        ("/Dest (ch3)", Some(3)),
        ("/Dest (a)", Some(3)),
        ("/A << /S /GoTo /D (ch1) >>", Some(1)),
        ("/Dest /ch2", Some(2)),
        ("/Dest <636832>", Some(2)),
        ("/Dest (ch4)", None),
        ("/Dest ()", None),
    ] {
        assert_eq!(
            outline_of(with_name_tree(dest, limits)),
            [item("entry", page, 0)],
            "{dest}"
        );
    }
}

#[test]
fn limits_prune_a_node_only_when_they_are_a_pair_of_ordered_strings() {
    for (limits, page) in [
        ("", Some(2)),
        ("/Limits [(ch1)]", Some(2)),
        ("/Limits [(x) (y) (z)]", Some(2)),
        ("/Limits [(z) (x)]", Some(2)),
        ("/Limits [1 2]", Some(2)),
        ("/Limits (x)", Some(2)),
        ("/Limits [(x) /y]", Some(2)),
        ("/Limits [(ch2) (ch2)]", Some(2)),
        ("/Limits [(x) (z)]", None),
        ("/Limits [(ch3) (ch9)]", None),
    ] {
        assert_eq!(
            outline_of(with_name_tree("/Dest (ch2)", limits)),
            [item("entry", page, 0)],
            "{limits}"
        );
    }
}

#[test]
fn several_names_resolve_in_one_document() {
    let mut rest = vec![
        "<< /First 7 0 R >>".to_owned(),
        "<< /Title (first) /Dest (ch3) /Next 12 0 R >>".to_owned(),
    ];
    rest.extend(name_tree("/Limits [(ch1) (ch3)]"));
    rest.extend([
        "<< /Title (second) /Dest (b) /Next 13 0 R >>".to_owned(),
        "<< /Title (third) /Dest (ch2) /Next 14 0 R >>".to_owned(),
        "<< /Title (fourth) /Dest (ch2) >>".to_owned(),
    ]);
    let pdf = document("/Outlines 6 0 R /Names << /Dests 8 0 R >>", &rest);
    assert_eq!(
        outline_of(pdf),
        [
            item("first", Some(3), 0),
            item("second", Some(3), 0),
            item("third", Some(2), 0),
            item("fourth", Some(2), 0),
        ]
    );
}

#[test]
fn an_integer_page_index_is_taken_from_zero() {
    let pdf = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (second) /Dest [1 /Fit] /Next 8 0 R >>",
            "<< /Title (first) /Dest [0 /Fit] /Next 9 0 R >>",
            "<< /Title (past the end) /Dest [3 /Fit] /Next 10 0 R >>",
            "<< /Title (negative) /Dest [-1 /Fit] /Next 11 0 R >>",
            "<< /Title (huge) /Dest [99999999999999999999 /Fit] >>",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("second", Some(2), 0),
            item("first", Some(1), 0),
            item("past the end", None, 0),
            item("negative", None, 0),
            item("huge", None, 0),
        ]
    );
}

#[test]
fn pages_are_numbered_as_the_session_numbers_them() {
    // The root counts two pages and has two kids, the first an interior
    // node of three pages: the session's pages are the first page of that
    // node (object 4) and the root's second kid (object 7).
    let objects: Vec<Vec<u8>> = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 8 0 R >>",
        "<< /Type /Pages /Count 2 /Kids [3 0 R 7 0 R] >>",
        "<< /Type /Pages /Parent 2 0 R /Count 3 /Kids [4 0 R 5 0 R 6 0 R] >>",
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "<< /First 9 0 R >>",
        "<< /Title (4) /Dest [4 0 R /Fit] /Next 10 0 R >>",
        "<< /Title (5) /Dest [5 0 R /Fit] /Next 11 0 R >>",
        "<< /Title (6) /Dest [6 0 R /Fit] /Next 12 0 R >>",
        "<< /Title (7) /Dest [7 0 R /Fit] /Next 13 0 R >>",
        "<< /Title (index 1) /Dest [1 /Fit] /Next 14 0 R >>",
        "<< /Title (index 2) /Dest [2 /Fit] >>",
    ]
    .iter()
    .map(|body| body.as_bytes().to_vec())
    .collect();
    let session = open_session_from_bytes(
        assemble_pdf(&objects),
        &SessionConfig::with_policy(BackendPolicy::CpuOnly),
    )
    .expect("open");
    assert_eq!(session.total_pages(), 2);
    let outline = session.outline();
    assert_eq!(
        outline,
        [
            item("4", Some(1), 0),
            item("5", None, 0),
            item("6", None, 0),
            item("7", Some(2), 0),
            item("index 1", Some(2), 0),
            item("index 2", None, 0),
        ]
    );
    // The entries titled by an object number name that object.
    for entry in &outline {
        if let (Some(page), Ok(object)) = (entry.page, entry.title.parse::<u32>()) {
            assert_eq!(
                session.resolve_page(page).expect("page").0,
                object,
                "{}",
                entry.title
            );
        }
    }
}

#[test]
fn a_null_destination_falls_back_to_the_action() {
    let pdf = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (direct) /Dest null /A << /S /GoTo /D [4 0 R /Fit] >> /Next 8 0 R >>",
            "<< /Title (referenced) /Dest 9 0 R /A << /S /GoTo /D [5 0 R /Fit] >> /Next 10 0 R >>",
            "null",
            "<< /Title (unreadable) /Dest 99 0 R /A << /S /GoTo /D [3 0 R /Fit] >> >>",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("direct", Some(2), 0),
            item("referenced", Some(3), 0),
            // A `/Dest` that cannot be read is a destination without a page.
            item("unreadable", None, 0),
        ]
    );
}

#[test]
fn other_actions_and_missing_destinations_have_no_page() {
    let pdf = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (uri) /A << /S /URI /URI (http://example.invalid/) >> /Next 8 0 R >>",
            "<< /Title (none) /Next 9 0 R >>",
            "<< /Title (not a page) /Dest [6 0 R /Fit] /Next 10 0 R >>",
            "<< /Title (remote) /A << /S /GoToR /F (other.pdf) /D [0 /Fit] >> /Next 11 0 R >>",
            "<< /Title (missing object) /Dest [99 0 R /Fit] /Next 12 0 R >>",
            "<< /Title (empty array) /Dest [] /Next 13 0 R >>",
            "<< /Title (a number) /Dest 7 /Next 14 0 R >>",
            "<< /Title (action without a type) /A << /D [3 0 R /Fit] >> /Next 15 0 R >>",
            "<< /Title (action that is a number) /A 12 /Next 16 0 R >>",
            "<< /Title (dictionary) /Dest << /D [3 0 R /Fit] >> >>",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("uri", None, 0),
            item("none", None, 0),
            item("not a page", None, 0),
            item("remote", None, 0),
            item("missing object", None, 0),
            item("empty array", None, 0),
            item("a number", None, 0),
            item("action without a type", None, 0),
            item("action that is a number", None, 0),
            item("dictionary", None, 0),
        ]
    );
}

#[test]
fn a_sibling_cycle_ends_the_chain() {
    let to_itself = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (A) /Next 8 0 R >>",
            "<< /Title (B) /Next 8 0 R >>",
        ],
    );
    assert_eq!(
        outline_of(to_itself),
        [item("A", None, 0), item("B", None, 0)]
    );
    let to_an_earlier_one = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (A) /Next 8 0 R >>",
            "<< /Title (B) /Next 9 0 R >>",
            "<< /Title (C) /Next 7 0 R >>",
        ],
    );
    assert_eq!(
        outline_of(to_an_earlier_one),
        [item("A", None, 0), item("B", None, 0), item("C", None, 0)]
    );
}

#[test]
fn a_child_cycle_ends_the_chain() {
    let to_an_ancestor = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Title (A) /First 8 0 R /Next 10 0 R >>",
            "<< /Title (B) /First 9 0 R >>",
            "<< /Title (C) /First 7 0 R >>",
            "<< /Title (D) >>",
        ],
    );
    assert_eq!(
        outline_of(to_an_ancestor),
        [
            item("A", None, 0),
            item("B", None, 1),
            item("C", None, 2),
            item("D", None, 0),
        ]
    );
    let to_itself = outlined("", &["<< /First 7 0 R >>", "<< /Title (A) /First 7 0 R >>"]);
    assert_eq!(outline_of(to_itself), [item("A", None, 0)]);
    let to_the_root = outlined("", &["<< /First 7 0 R >>", "<< /Title (A) /First 6 0 R >>"]);
    assert_eq!(outline_of(to_the_root), [item("A", None, 0)]);
}

#[test]
fn a_name_tree_cycle_gives_no_page() {
    let rest = [
        "<< /First 7 0 R >>",
        "<< /Title (lost) /Dest (ch9) /Next 11 0 R >>",
        "<< /Kids [9 0 R 8 0 R 10 0 R] >>",
        "<< /Kids [8 0 R 9 0 R] >>",
        "<< /Names [(ch1) [4 0 R /Fit]] /Kids [10 0 R 8 0 R] >>",
        "<< /Title (found) /Dest (ch1) >>",
    ];
    let pdf = outlined("/Names << /Dests 8 0 R >>", &rest);
    assert_eq!(
        outline_of(pdf),
        [item("lost", None, 0), item("found", Some(2), 0)]
    );
}

#[test]
fn a_name_tree_deeper_than_the_limit_is_cut() {
    // Objects 8.. form a chain of name-tree nodes, each the one kid of the
    // one before; `(shallow)` is in the node at depth 64, `(deep)` at 65.
    const FIRST_NODE: usize = 8;
    let mut rest = vec![
        "<< /First 7 0 R >>".to_owned(),
        format!(
            "<< /Title (entry) /Dest (shallow) /Next {} 0 R >>",
            FIRST_NODE + 66
        ),
    ];
    for depth in 0..=65 {
        let names = match depth {
            64 => "/Names [(shallow) [4 0 R /Fit]]",
            65 => "/Names [(deep) [5 0 R /Fit]]",
            _ => "",
        };
        let kids = if depth < 65 {
            format!("/Kids [{} 0 R]", FIRST_NODE + depth + 1)
        } else {
            String::new()
        };
        rest.push(format!("<< {names} {kids} >>"));
    }
    rest.push("<< /Title (entry) /Dest (deep) >>".to_owned());
    let pdf = document("/Outlines 6 0 R /Names << /Dests 8 0 R >>", &rest);
    assert_eq!(
        outline_of(pdf),
        [item("entry", Some(2), 0), item("entry", None, 0)]
    );
}

#[test]
fn a_missing_or_non_string_title_is_empty() {
    let pdf = outlined(
        "",
        &[
            "<< /First 7 0 R >>",
            "<< /Next 8 0 R /Dest [3 0 R /Fit] >>",
            "<< /Title 12 /Next 9 0 R >>",
            "<< /Title /Name /Next 10 0 R >>",
            "<< /Title [(a)] /Next 11 0 R >>",
            "<< /Title 99 0 R /Next 12 0 R >>",
            "<< /Title () >>",
        ],
    );
    assert_eq!(
        outline_of(pdf),
        [
            item("", Some(1), 0),
            item("", None, 0),
            item("", None, 0),
            item("", None, 0),
            item("", None, 0),
            item("", None, 0),
        ]
    );
}

#[test]
fn a_document_without_an_outline_gives_none() {
    assert_eq!(outline_of(document("", &[])), []);
    let without_entries = outlined("", &["<< /Type /Outlines /Count 0 >>"]);
    assert_eq!(outline_of(without_entries), []);
    assert_eq!(outline_of(document("/Outlines 99 0 R", &[])), []);
}

#[test]
fn an_outline_that_is_not_a_dictionary_gives_none() {
    for root in ["[7 0 R]", "12", "(text)", "/Name", "null"] {
        let pdf = outlined("", &[root, "<< /Title (A) >>"]);
        assert_eq!(outline_of(pdf), [], "{root}");
    }
    let direct_number = document("/Outlines 12", &[]);
    assert_eq!(outline_of(direct_number), []);
}

#[test]
fn a_direct_outline_dictionary_is_read() {
    let pdf = document(
        "/Outlines << /First 6 0 R >>",
        &["<< /Title (A) /Dest [4 0 R /Fit] >>".to_owned()],
    );
    assert_eq!(outline_of(pdf), [item("A", Some(2), 0)]);
}

#[test]
fn an_entry_of_the_wrong_type_ends_its_chain() {
    for (first, what) in [
        ("[7 0 R]", "/First an array"),
        ("12", "/First a number"),
        ("<< /Title (direct) >>", "/First a direct dictionary"),
        ("99 0 R", "/First a missing object"),
        ("9 0 R", "/First a reference to a number"),
    ] {
        let pdf = outlined(
            "",
            &[
                &format!("<< /First {first} >>"),
                "<< /Title (A) >>",
                "<< /Title (B) >>",
                "12",
            ],
        );
        assert_eq!(outline_of(pdf), [], "{what}");
    }
    for (next, what) in [
        ("[8 0 R]", "/Next an array"),
        ("-3", "/Next a number"),
        ("99 0 R", "/Next a missing object"),
        ("9 0 R", "/Next a reference to a number"),
        ("10 0 R", "/Next a reference to an array"),
    ] {
        let pdf = outlined(
            "",
            &[
                "<< /First 7 0 R >>",
                &format!("<< /Title (A) /First 8 0 R /Next {next} >>"),
                "<< /Title (B) /First (text) /Next << >> >>",
                "12",
                "[7 0 R]",
            ],
        );
        assert_eq!(
            outline_of(pdf),
            [item("A", None, 0), item("B", None, 1)],
            "{what}"
        );
    }
}

#[test]
fn name_tree_entries_of_the_wrong_type_are_passed_over() {
    let rest = [
        "<< /First 7 0 R >>",
        "<< /Title (found) /Dest (ch1) /Next 11 0 R >>",
        "<< /Names 12 /Kids [1 (x) /y 99 0 R 9 0 R 3 0 R << /Names [(ch1) [5 0 R /Fit]] >> \
          10 0 R] >>",
        "[(ch1) [5 0 R /Fit]]",
        "<< /Limits [(ch0) (ch2) (ch3)] /Names [12 [5 0 R /Fit] (odd) (ch1) (ch5) 7 \
          (ch1) [4 0 R /Fit] (trailing)] >>",
        "<< /Title (not a destination) /Dest (odd) >>",
    ];
    let pdf = outlined("/Names << /Dests 8 0 R >>", &rest);
    assert_eq!(
        outline_of(pdf),
        [
            item("found", Some(2), 0),
            item("not a destination", None, 0)
        ]
    );
    for names in [
        "12",
        "[8 0 R]",
        "<< /Dests 12 >>",
        "<< /Dests [(ch1) [4 0 R /Fit]] >>",
    ] {
        let pdf = outlined(
            &format!("/Names {names} /Dests 12"),
            &[
                "<< /First 7 0 R >>",
                "<< /Title (A) /Dest (ch1) /Next 8 0 R >>",
                "<< /Title (B) /Dest /ch1 >>",
            ],
        );
        assert_eq!(
            outline_of(pdf),
            [item("A", None, 0), item("B", None, 0)],
            "{names}"
        );
    }
}

/// A document whose outline has the entries `(early)`, `(late)` and
/// `(absent)`, each with the string destination of its title, and whose
/// name tree root (object 10) has the kids: object 12, holding `(early)`;
/// `nodes` nodes from object 14 on, each with the entries `shared`, a
/// reference to object 11, whose body is `array`; and object 13, holding
/// `(late)`.
fn with_shared_name_tree_array(nodes: usize, shared: &str, array: String) -> Vec<u8> {
    const FIRST_NODE: usize = 14;
    let mut kids = String::from("12 0 R ");
    for node in 0..nodes {
        let _ = write!(kids, "{} 0 R ", FIRST_NODE + node);
    }
    kids.push_str("13 0 R");
    let mut rest = vec![
        "<< /First 7 0 R >>".to_owned(),
        "<< /Title (early) /Dest (early) /Next 8 0 R >>".to_owned(),
        "<< /Title (late) /Dest (late) /Next 9 0 R >>".to_owned(),
        "<< /Title (absent) /Dest (absent) >>".to_owned(),
        format!("<< /Kids [{kids}] >>"),
        array,
        "<< /Names [(early) [4 0 R /Fit]] >>".to_owned(),
        "<< /Names [(late) [5 0 R /Fit]] >>".to_owned(),
    ];
    rest.resize(rest.len() + nodes, format!("<< {shared} >>"));
    document("/Outlines 6 0 R /Names << /Dests 10 0 R >>", &rest)
}

/// What a name-tree walk that ends at its work budget returns for
/// [`with_shared_name_tree_array`]: the name before the shared nodes has
/// its page and the one after them has none.
fn cut_at_the_work_budget() -> [OutlineItem; 3] {
    [
        item("early", Some(2), 0),
        item("late", None, 0),
        item("absent", None, 0),
    ]
}

#[test]
fn a_names_array_shared_by_many_nodes_ends_the_walk_at_the_work_budget() {
    // 20 000 nodes of 200 000 pairs each: 4 × 10^9 pairs for a walk that
    // scans the array once per node.
    const NODES: usize = 20_000;
    const PAIRS: usize = 200_000;
    let mut array = String::from("[");
    for pair in 0..PAIRS {
        let _ = write!(array, "(k{pair}) 0 ");
    }
    array.push(']');
    let pdf = with_shared_name_tree_array(NODES, "/Names 11 0 R", array);
    assert_eq!(outline_of(pdf), cut_at_the_work_budget());
}

#[test]
fn a_kids_array_shared_by_many_nodes_ends_the_walk_at_the_work_budget() {
    // 60 000 nodes whose `/Kids` is one array of 60 000 references to
    // them: 3.6 × 10^9 kids for a walk that scans the array once per node.
    const NODES: usize = 60_000;
    let mut array = String::from("[");
    for node in 0..NODES {
        let _ = write!(array, "{} 0 R ", 14 + node);
    }
    array.push(']');
    let pdf = with_shared_name_tree_array(NODES, "/Kids 11 0 R", array);
    assert_eq!(outline_of(pdf), cut_at_the_work_budget());
}

#[test]
fn a_name_tree_of_tens_of_thousands_of_names_resolves_whole() {
    // 50 000 names in leaves of 50, under one root; the outline names the
    // last of them and one the tree lacks, so every leaf is scanned.
    const LEAVES: usize = 1_000;
    const PER_LEAF: usize = 50;
    const FIRST_LEAF: usize = 10;
    let mut kids = String::new();
    let mut leaves = Vec::with_capacity(LEAVES);
    for leaf in 0..LEAVES {
        let _ = write!(kids, "{} 0 R ", FIRST_LEAF + leaf);
        let mut names = String::new();
        for name in 0..PER_LEAF {
            let _ = write!(names, "(n{}) [5 0 R /Fit] ", leaf * PER_LEAF + name);
        }
        leaves.push(format!("<< /Names [{names}] >>"));
    }
    let mut rest = vec![
        "<< /First 7 0 R >>".to_owned(),
        format!(
            "<< /Title (last) /Dest (n{}) /Next 8 0 R >>",
            LEAVES * PER_LEAF - 1
        ),
        "<< /Title (absent) /Dest (absent) >>".to_owned(),
        format!("<< /Kids [{kids}] >>"),
    ];
    rest.extend(leaves);
    let pdf = document("/Outlines 6 0 R /Names << /Dests 9 0 R >>", &rest);
    assert_eq!(
        outline_of(pdf),
        [item("last", Some(3), 0), item("absent", None, 0)]
    );
}

/// A chain of `count` entries from object 7 on, entry `i` titled `i`, each
/// linked from the one before through `link`.
fn chain(count: usize, link: &str) -> Vec<u8> {
    let mut rest = Vec::with_capacity(count + 1);
    rest.push("<< /First 7 0 R >>".to_owned());
    for i in 0..count {
        if i + 1 < count {
            rest.push(format!("<< /Title ({i}) /{link} {} 0 R >>", i + 8));
        } else {
            rest.push(format!("<< /Title ({i}) >>"));
        }
    }
    document("/Outlines 6 0 R", &rest)
}

#[test]
fn the_item_limit_cuts_the_outline() {
    let items = outline_of(chain(MAX_OUTLINE_ITEMS + 5, "Next"));
    let expected: Vec<OutlineItem> = (0..MAX_OUTLINE_ITEMS)
        .map(|i| item(&i.to_string(), None, 0))
        .collect();
    assert_eq!(items, expected);
}

#[test]
fn a_chain_of_children_as_long_as_the_limit_is_read_whole() {
    let items = outline_of(chain(MAX_OUTLINE_ITEMS, "First"));
    let expected: Vec<OutlineItem> = (0..MAX_OUTLINE_ITEMS)
        .map(|i| item(&i.to_string(), None, u32::try_from(i).expect("fits")))
        .collect();
    assert_eq!(items, expected);
}

#[test]
fn titles_past_the_byte_budget_are_empty() {
    // One 1 MiB title string shared by 18 entries: 16 fit in 16 MiB.
    const SHARED: usize = 18;
    let long = "t".repeat(1 << 20);
    let mut rest = vec!["<< /First 7 0 R >>".to_owned()];
    for i in 0..SHARED {
        rest.push(format!(
            "<< /Title {} 0 R /Next {} 0 R >>",
            7 + SHARED + 1,
            i + 8
        ));
    }
    rest.push("<< /Title (short) >>".to_owned());
    rest.push(format!("({long})"));
    let items = outline_of(document("/Outlines 6 0 R", &rest));
    // Compared by length, then by content, so that a failure prints no
    // megabyte of title.
    let lengths: Vec<(usize, Option<u32>, u32)> = items
        .iter()
        .map(|item| (item.title.len(), item.page, item.level))
        .collect();
    let mut expected = vec![(long.len(), None, 0); 16];
    expected.extend([(0, None, 0); SHARED - 16 + 1]);
    assert_eq!(lengths, expected);
    assert!(
        items
            .iter()
            .all(|item| item.title.is_empty() || item.title == long)
    );
}

/// `true` when `qpdf` runs; otherwise prints why the test is skipped.
fn qpdf_available() -> bool {
    match Command::new("qpdf").arg("--version").output() {
        Ok(out) if out.status.success() => true,
        _ => {
            eprintln!("skipping: qpdf is not installed");
            false
        }
    }
}

#[test]
fn an_encrypted_document_s_titles_are_decrypted() {
    if !qpdf_available() {
        return;
    }
    let mut rest = vec![
        "<< /First 7 0 R >>".to_owned(),
        "<< /Title (Secret chapter) /Dest (ch2) /Next 12 0 R >>".to_owned(),
    ];
    rest.extend(name_tree("/Limits [(ch1) (ch3)]"));
    rest.push("<< /Title <FEFF00C9007400E9> /Dest [5 0 R /Fit] >>".to_owned());
    let plain = document("/Outlines 6 0 R /Names << /Dests 8 0 R >>", &rest);
    let expected = [
        item("Secret chapter", Some(2), 0),
        item("\u{c9}t\u{e9}", Some(3), 0),
    ];
    assert_eq!(outline_of(plain.clone()), expected);

    let dir = tempfile::tempdir().expect("tempdir");
    let plain_path = dir.path().join("plain.pdf");
    std::fs::write(&plain_path, &plain).expect("write plaintext");
    for (name, args) in [
        ("rc4-128", &["--bits=128"][..]),
        ("aes-128", &["--bits=128", "--use-aes=y"]),
        ("aes-256", &["--bits=256"]),
    ] {
        let enc_path = dir.path().join(format!("{name}.pdf"));
        let status = Command::new("qpdf")
            .arg("--allow-weak-crypto")
            .arg("--encrypt")
            .arg("--user-password=user")
            .arg("--owner-password=owner")
            .args(args)
            .arg("--")
            .arg("--object-streams=disable")
            .arg(&plain_path)
            .arg(&enc_path)
            .status()
            .expect("run qpdf --encrypt");
        assert!(status.success(), "{name}: qpdf --encrypt failed");
        let encrypted = std::fs::read(&enc_path).expect("read encrypted");
        for needle in [&b"Secret chapter"[..], b"(ch2)"] {
            assert!(
                !encrypted.windows(needle.len()).any(|w| w == needle),
                "{name}: the file holds a string in the clear"
            );
        }
        let mut config = SessionConfig::with_policy(BackendPolicy::CpuOnly);
        config.decrypt_authorized = true;
        config.password = Some(Password::from("user"));
        let session = open_session_from_bytes(encrypted, &config).expect("open encrypted");
        assert_eq!(session.outline(), expected, "{name}");
    }
}

/// A page tree whose every `/Count` is the pages below its node, over a
/// root that holds a node of two pages, a page and a node of none: the
/// session takes the root's kids as its pages, so its page 2 is object 6
/// and object 5 is no page of it.  An entry gives the session's number.
#[test]
fn an_entry_names_the_page_the_session_renders_on_an_unevenly_counted_tree() {
    let objects: Vec<Vec<u8>> = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 8 0 R >>",
        "<< /Type /Pages /Kids [3 0 R 6 0 R 7 0 R] /Count 3 >>",
        "<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 2 >>",
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Pages /Parent 2 0 R /Kids [] /Count 0 >>",
        "<< /Type /Outlines /First 9 0 R /Last 11 0 R /Count 3 >>",
        "<< /Title (A) /Parent 8 0 R /Next 10 0 R /Dest [4 0 R /Fit] >>",
        "<< /Title (B) /Parent 8 0 R /Prev 9 0 R /Next 11 0 R /Dest [5 0 R /Fit] >>",
        "<< /Title (C) /Parent 8 0 R /Prev 10 0 R /Dest [6 0 R /Fit] >>",
    ]
    .iter()
    .map(|body| body.as_bytes().to_vec())
    .collect();
    assert_eq!(
        outline_of(assemble_pdf(&objects)),
        [
            item("A", Some(1), 0),
            item("B", None, 0),
            item("C", Some(2), 0),
        ]
    );
}
