//! Error type returned by every fallible parser operation.

use std::fmt;

/// Failure to open, parse or decode a PDF document.
#[derive(Debug)]
pub enum PdfError {
    /// Reading the input file failed.
    Io(std::io::Error),
    /// xref table or stream could not be found or parsed.
    BadXref(String),
    /// The input file is zero bytes (failed download, sync-conflict
    /// placeholder, interrupted scan-to-disk).  Distinct from a generic
    /// xref failure so the operator is told the real problem.
    EmptyInput,
    /// No `%PDF` signature was found near the start of the file, so the
    /// input is not a PDF at all (wrong file, HTML error page saved as
    /// `.pdf`, random binary).
    NotPdf,
    /// A `%PDF` header is present but no usable cross-reference table or
    /// trailer could be found or reconstructed — the file is truncated or
    /// corrupt.  The string carries the underlying low-level reason.
    MissingXref(String),
    /// An indirect object could not be parsed at its declared offset.
    BadObject {
        /// Object number of the object that failed.
        id: u32,
        /// Description of the failure.
        detail: String,
    },
    /// A required dictionary key was missing or had the wrong type.
    MissingKey(&'static str),
    /// A stream's /Filter could not be decoded.
    DecodeFailed(String),
    /// The document has no pages or the page tree is malformed.
    NoPages,
    /// Requested page number is out of range.
    PageOutOfRange {
        /// The requested page.
        page: u32,
        /// Number of pages in the document.
        total: u32,
    },
    /// The document is encrypted and cannot be opened; the
    /// [`EncryptionError`] says why.
    EncryptedDocument(EncryptionError),
}

/// Why an encrypted document cannot be opened.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncryptionError {
    /// The caller did not authorise decryption
    /// ([`OpenOptions`](crate::OpenOptions)).
    NotAuthorised,
    /// The trailer's `/Encrypt` entry cannot be read or is not a
    /// dictionary; the string states which.
    UnreadableDictionary(String),
    /// The security handler, or one of its parameters, is unsupported or
    /// malformed; the string names it.
    Unsupported(String),
    /// The document has a user password and none was given.
    PasswordRequired,
    /// The password given is neither the document's user nor its owner
    /// password.
    WrongPassword,
}

impl fmt::Display for EncryptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAuthorised => f.write_str(
                "document is encrypted (PDF Standard Security Handler); decryption was not \
                 authorised",
            ),
            Self::UnreadableDictionary(detail) => write!(
                f,
                "document is encrypted but its /Encrypt dictionary cannot be read: {detail}"
            ),
            Self::Unsupported(detail) => {
                write!(f, "document is encrypted and cannot be decrypted: {detail}")
            }
            Self::PasswordRequired => {
                f.write_str("document is encrypted and requires a password (none was given)")
            }
            Self::WrongPassword => f.write_str(
                "document is encrypted and the supplied password is neither its user nor its \
                 owner password",
            ),
        }
    }
}

impl std::error::Error for EncryptionError {}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadXref(msg) => write!(f, "xref error: {msg}"),
            Self::EmptyInput => write!(f, "input file is empty (0 bytes)"),
            Self::NotPdf => write!(f, "not a PDF file (missing %PDF header)"),
            Self::MissingXref(msg) => write!(
                f,
                "truncated or corrupt PDF (no cross-reference table found: {msg})"
            ),
            Self::BadObject { id, detail } => write!(f, "object {id}: {detail}"),
            Self::MissingKey(k) => write!(f, "missing required key /{k}"),
            Self::DecodeFailed(msg) => write!(f, "stream decode failed: {msg}"),
            Self::NoPages => write!(f, "document has no pages"),
            Self::PageOutOfRange { page, total } => {
                write!(f, "page {page} out of range (document has {total} pages)")
            }
            Self::EncryptedDocument(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PdfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::EncryptedDocument(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PdfError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
