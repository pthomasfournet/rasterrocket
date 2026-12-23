//! Lazy, zero-copy PDF file parser for the rasterrocket render pipeline.
//!
//! # Design
//!
//! * [`Document::open`] parses only the xref table — no objects are loaded.
//! * Objects are resolved on first access and cached (`Arc`-wrapped) for reuse.
//! * All byte scanning uses hand-rolled primitives in the private `lexer`
//!   submodule.

mod budget;
mod crypt;
mod derived;
mod dictionary;
mod direct_nodes;
mod document;
mod error;
mod lexer;
mod linearization;
mod madvise;
mod object;
mod object_cache;
mod objstm;
mod page_tree;
#[cfg(test)]
mod proptests;
mod repair;
mod stream;
pub mod text_string;
mod xref;

pub use budget::BudgetCache;
pub use crypt::{OpenOptions, Password};
pub use derived::{ContentKey, DERIVED_BUDGET, Derived};
pub use dictionary::{DictRef, Dictionary};
pub use document::{
    ContentFailure, Document, PageContent, Resolved, is_encrypted, is_encrypted_bytes,
};
pub use error::{EncryptionError, PdfError};
pub use lexer::{decode_hex_digits, decode_literal_string, decode_name, parse_number};
pub use linearization::LinearizationHints;
pub use object::{MAX_OBJECT_NUMBER, Object, ObjectId, Stream, StringFormat, parse_object};
pub use page_tree::descend_to_page_index;
pub use stream::{filter_full_name, inflate, is_decoded_filter};
