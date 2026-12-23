//! The `--pdf` output: the pages as one PDF of page images, in the file
//! the output names.
//!
//! The pages go through the print spool ([`crate::print::Spool`]) into a
//! temporary file beside the output, which takes the output's name once
//! the document is complete.  A run that fails or is interrupted removes
//! the temporary file, so no incomplete document ever bears the output's
//! name and an earlier file of that name is left as it was.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use pdf_raster::RasterSession;
use tempfile::TempPath;

use crate::args::Config;
use crate::print::Spool;
use crate::print::pdf_doc::{self, Document};

/// The `--pdf` document being written.  Its fields drop in order: the
/// document's file is closed before the temporary file is removed.
pub(crate) struct PdfOut {
    spool: Spool<Document>,
    /// The temporary file the document is written to, removed when
    /// dropped.
    part: TempPath,
    /// The name the complete document takes.
    path: PathBuf,
}

/// Begin the document `config` asks for in a temporary file beside its
/// output path ([`crate::args::Args::pdf_path`]): its page images hold
/// samples of the run's depth, each tagged with the output profile when
/// given.
///
/// # Errors
///
/// The output path is the input, names something that cannot be written,
/// or the temporary file could not be created or begun.
pub(crate) fn begin(config: &Config) -> Result<PdfOut, String> {
    let path = config.flags.pdf_path();
    let input = config.flags.input();
    if !config.flags.reads_stdin() && same_file(input, &path) {
        return Err(format!(
            "the output {} is the input; name another output",
            path.display()
        ));
    }
    let cannot_create = |e: io::Error| format!("cannot create {}: {e}", path.display());
    // An existing file that cannot be opened for writing is not replaced.
    match fs::OpenOptions::new().write(true).open(&path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(cannot_create(e)),
        _ => {}
    }
    let (file, part) = temporary_sibling(&path)
        .map_err(cannot_create)?
        .into_parts();
    let document = pdf_doc::begin(file, config.flags.depth(), config.output_icc())
        .map_err(|e| cannot_write(&part, e))?;
    Ok(PdfOut {
        spool: Spool::new(document),
        part,
        path,
    })
}

/// Whether `a` and `b` name the same existing file.
fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// A new file in the directory of `path`, named `path`'s file name, a
/// unique infix and `.part`, with the permissions of a file the user
/// creates.
fn temporary_sibling(path: &Path) -> io::Result<tempfile::NamedTempFile> {
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let mut prefix = OsString::from(path.file_name().unwrap_or_default());
    prefix.push(".");
    let mut builder = tempfile::Builder::new();
    let named = builder.prefix(&prefix).suffix(".part");
    // The process's file-creation mask applies, as to any new file.
    #[cfg(unix)]
    let named = named.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
    named.tempfile_in(dir)
}

/// The index, from 0, of the first page appended for each document page
/// number of `appended`, the numbers of the pages appended in order: a
/// function from a page number, from 1, to that index, `None` for a page
/// none was appended for.  A split spread appends its page number twice.
fn first_appended(appended: &[i32]) -> impl Fn(u32) -> Option<usize> {
    let mut firsts: Vec<(u32, usize)> = Vec::new();
    for (index, &page) in appended.iter().enumerate() {
        let Ok(page) = u32::try_from(page) else {
            continue;
        };
        // Pages are appended in page order, so a page's entries are
        // adjacent and `firsts` is sorted by page.
        if firsts.last().is_none_or(|&(last, _)| last != page) {
            firsts.push((page, index));
        }
    }
    move |page| {
        firsts
            .binary_search_by_key(&page, |&(page, _)| page)
            .ok()
            .map(|at| firsts[at].1)
    }
}

/// The message for the document of `path` whose bytes could not be
/// written, for `error`.
pub(crate) fn cannot_write(path: &Path, error: impl std::fmt::Display) -> String {
    format!("cannot write {}: {error}", path.display())
}

/// The message for the document of `path` an interrupt left incomplete.
pub(crate) fn interrupted(path: &Path) -> String {
    format!("interrupted before {} was complete", path.display())
}

impl PdfOut {
    /// The name the complete document takes.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The spool the pages are appended to.
    pub(crate) const fn spool(&mut self) -> &mut Spool<Document> {
        &mut self.spool
    }

    /// Complete the document, every page appended: set its information
    /// (`--pdf-title`, `--pdf-producer`) and, unless `--no-outline`, the
    /// outline of `session`'s document, each entry opening the first page
    /// appended for the page it opens there
    /// ([`pdf_raster::outline_entries`]); then give the file the output's
    /// name.
    ///
    /// # Errors
    ///
    /// No page was appended, the file could not be completed or renamed,
    /// or the run was interrupted; the temporary file is then removed.
    pub(crate) fn complete(self, session: &RasterSession, config: &Config) -> Result<(), String> {
        let Self { spool, part, path } = self;
        let (mut document, appended) = spool.into_parts();
        document.set_info(config.flags.pdf_info());
        if config.flags.pdf_outline() {
            let (entries, _) =
                pdf_raster::outline_entries(&session.outline(), first_appended(&appended));
            document.set_outline(entries);
        }
        // The file is closed before it is renamed.
        drop(pdf_doc::finish(document).map_err(|e| cannot_write(&path, e))?);
        if crate::interrupt::interrupted() {
            return Err(interrupted(&path));
        }
        part.persist(&path).map_err(|e| {
            format!(
                "cannot rename {} to {}: {}",
                e.path.display(),
                path.display(),
                e.error
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{first_appended, same_file, temporary_sibling};

    /// Output pages are counted as appended: a page range leaves the
    /// pages outside it without an index, and a split spread's page opens
    /// at its left half.
    #[test]
    fn a_source_page_maps_to_the_first_page_appended_for_it() {
        let index = first_appended(&[2, 3, 3, 5, 6, 6, 9]);
        let got: Vec<Option<usize>> = (0..=10).map(&index).collect();
        assert_eq!(
            got,
            [
                None,
                None,
                Some(0),
                Some(1),
                None,
                Some(3),
                Some(4),
                None,
                None,
                Some(6),
                None
            ]
        );
        let none = first_appended(&[]);
        assert_eq!(none(1), None);
    }

    /// The outline of a document whose pages 2 to 4 are written, page 3 a
    /// split spread: entries open the output pages made from their pages,
    /// an entry of an unwritten page the page of its first entry below
    /// that was written, and one with none is left out.
    #[test]
    fn outline_entries_count_output_pages() {
        let item = |title: &str, page, level| pdf_raster::OutlineItem {
            title: title.to_owned(),
            page,
            level,
        };
        let items = [
            item("Front", Some(1), 0),
            item("Part", None, 0),
            item("Two", Some(2), 1),
            item("Three", Some(3), 1),
            item("Four", Some(4), 0),
            item("Five", Some(5), 0),
        ];
        let (entries, dropped) = pdf_raster::outline_entries(&items, first_appended(&[2, 3, 3, 4]));
        let got: Vec<(&str, usize, u32)> = entries
            .iter()
            .map(|e| (e.title.as_str(), e.page, e.level))
            .collect();
        assert_eq!(
            got,
            [
                ("Part", 0, 0),
                ("Two", 0, 1),
                ("Three", 1, 1),
                ("Four", 3, 0)
            ]
        );
        assert_eq!(dropped, 2);
    }

    /// The temporary file is a sibling named after the output, removed
    /// when dropped; only an existing file is the same file as another.
    #[test]
    fn the_temporary_file_is_a_sibling_named_after_the_output() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("book.pdf");
        let part = temporary_sibling(&path).unwrap();
        let name = part
            .path()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let infix = name
            .strip_prefix("book.pdf.")
            .and_then(|rest| rest.strip_suffix(".part"));
        assert!(infix.is_some_and(|infix| !infix.is_empty()), "{name}");
        assert_eq!(part.path().parent(), Some(dir.path()));
        assert!(!same_file(&path, part.path()), "book.pdf does not exist");
        assert!(same_file(part.path(), &dir.path().join(".").join(&name)));
        let kept = part.path().to_path_buf();
        drop(part);
        assert!(!fs::exists(kept).unwrap());
    }

    /// The temporary file has the permissions of a file the user creates,
    /// not those of a private temporary file.
    #[cfg(unix)]
    #[test]
    fn the_temporary_file_has_the_permissions_of_a_created_file() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let created = dir.path().join("created");
        fs::write(&created, b"").unwrap();
        let part = temporary_sibling(&dir.path().join("book.pdf")).unwrap();
        let mode = |path: &std::path::Path| fs::metadata(path).unwrap().permissions().mode();
        assert_eq!(mode(part.path()), mode(&created));
    }
}
