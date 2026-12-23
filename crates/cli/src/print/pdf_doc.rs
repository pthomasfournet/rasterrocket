//! The PDF a spool writes: each page a single image at the render
//! resolution (see [`encode::PdfWriter`]), in a file.  The print job of
//! the CUPS route and the `--pdf` output are both this document.

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter};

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
