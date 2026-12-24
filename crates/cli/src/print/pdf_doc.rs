//! The PDF a spool writes: each page a single image at the render
//! resolution (see [`encode::PdfWriter`]), in a file.  The print job of
//! the CUPS route, that of the Windows route that passes a PDF through to
//! the queue, and the `--pdf` output are all this document; a print job's
//! is in an anonymous temporary file ([`begin_temporary`]).

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};

use color::SampleDepth;
use encode::{EncodeError, IccProfile, PdfPage, PdfWriter};

use super::PageOut;
use crate::render::{OUTPUT_BUFFER_BYTES, RenderError};

/// A PDF of page images written to a file.
pub(crate) type Document = PdfWriter<BufWriter<File>>;

impl PageOut for Document {
    fn write_page(&mut self, page: &PdfPage) -> Result<(), RenderError> {
        Ok(Self::write_page(self, page)?)
    }
}

/// Begin the document in `file`, an empty file: its page images hold
/// samples of `depth`, each tagged with `icc` when given.
///
/// # Errors
///
/// The first bytes could not be written.
pub(crate) fn begin(
    file: File,
    depth: SampleDepth,
    icc: Option<&IccProfile>,
) -> Result<Document, RenderError> {
    Ok(PdfWriter::new(
        BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, file),
        depth,
        icc,
    )?)
}

/// The directory of the spool: `$TMPDIR` when set, else `/var/tmp` where it
/// exists (a disk, where `/tmp` may be memory), else the system's temporary
/// directory.
pub(crate) fn spool_dir() -> PathBuf {
    let var_tmp = Path::new("/var/tmp");
    if std::env::var_os("TMPDIR").is_none() && var_tmp.is_dir() {
        var_tmp.to_path_buf()
    } else {
        std::env::temp_dir()
    }
}

/// [`begin`] in an anonymous temporary file in [`spool_dir`]: the document
/// of a print job, private to the process and freed however it ends.
///
/// # Errors
///
/// The file could not be created or its first bytes written.
pub(crate) fn begin_temporary(
    depth: SampleDepth,
    icc: Option<&IccProfile>,
) -> Result<Document, RenderError> {
    let dir = spool_dir();
    let file = tempfile::tempfile_in(&dir).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("cannot create a spool file in {}: {e}", dir.display()),
        )
    })?;
    begin(file, depth, icc)
}

/// Why a document could not be completed, worded as the failure alone:
/// the caller names the document.
#[derive(Debug)]
pub(crate) enum FinishError {
    /// The writer refused to complete the document.
    Encode(EncodeError),
    /// The bytes still buffered could not be written to the file.
    Io(io::Error),
}

impl fmt::Display for FinishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
        }
    }
}

/// Complete `document` and return its file, every byte handed to it.
///
/// # Errors
///
/// No page was written, an outline entry opens a page that was not, or
/// the file could not be written.
pub(crate) fn finish(document: Document) -> Result<File, FinishError> {
    document
        .finish()
        .map_err(FinishError::Encode)?
        .into_inner()
        .map_err(|e| FinishError::Io(e.into_error()))
}
