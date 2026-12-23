//! Why an image stream yields no samples.
//!
//! Every decode path returns a [`DecodeError`] in place of samples; the
//! caller that refuses the image reports it, once, with the image's name.

use std::fmt;

/// The image codec a [`DecodeError::Codec`] comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    /// `CCITTFaxDecode` (PDF §7.4.6).
    Ccitt,
    /// `JBIG2Decode` (PDF §7.4.7).
    Jbig2,
    /// `DCTDecode` (PDF §7.4.8).
    Dct,
    /// `JPXDecode` (PDF §7.4.9).
    Jpx,
}

impl Codec {
    /// The filter name of the codec.
    pub(crate) const fn filter(self) -> &'static str {
        match self {
            Self::Ccitt => "CCITTFaxDecode",
            Self::Jbig2 => "JBIG2Decode",
            Self::Dct => "DCTDecode",
            Self::Jpx => "JPXDecode",
        }
    }
}

/// What the samples of an unfiltered or transport-filtered stream are,
/// for a `/BitsPerComponent` that kind of sample does not admit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleKind {
    /// Colour components.
    Colour,
    /// Palette indices of an `Indexed` space.
    Index,
    /// Stencil bits of an `/ImageMask`.
    Stencil,
}

/// Why an image stream yields no samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DecodeError {
    /// A transport filter before the codec failed: the filter, or the
    /// chain when there are several, and the parser's error.
    Transport {
        /// The filter name, or `chained filter`.
        stage: String,
        /// The parser's error.
        cause: String,
    },
    /// The terminal filter names no image codec.
    UnsupportedFilter(String),
    /// A `/BitsPerComponent` the kind of sample does not admit.
    UnsupportedDepth {
        /// The declared depth.
        bpc: i64,
        /// What the samples are.
        kind: SampleKind,
    },
    /// More colour components per pixel than a sample layout holds.
    TooManyComponents(usize),
    /// The samples exceed the decode budget: the budget's account.
    OverBudget(String),
    /// A buffer size that overflows `usize`, or an allocation refused.
    Allocation,
    /// The codec refused the stream: what failed.
    Codec {
        /// The codec.
        codec: Codec,
        /// What failed.
        cause: String,
    },
    /// The decoded samples could not be converted to the canvas colour.
    Conversion,
}

impl DecodeError {
    /// A [`Self::Codec`] failure of `codec` for `cause`.
    pub(crate) fn codec(codec: Codec, cause: impl Into<String>) -> Self {
        Self::Codec {
            codec,
            cause: cause.into(),
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport { stage, cause } => write!(f, "{stage}: {cause}"),
            Self::UnsupportedFilter(name) => write!(f, "unsupported filter {name:?}"),
            Self::UnsupportedDepth { bpc, kind } => {
                let what = match kind {
                    SampleKind::Colour => "colour samples",
                    SampleKind::Index => "Indexed samples",
                    SampleKind::Stencil => "a stencil mask",
                };
                write!(f, "{bpc} bits per component not supported for {what}")
            }
            Self::TooManyComponents(n) => write!(f, "{n} colour components per pixel"),
            Self::OverBudget(why) => f.write_str(why),
            Self::Allocation => f.write_str("sample buffer size overflows or allocation failed"),
            Self::Codec { codec, cause } => write!(f, "{}: {cause}", codec.filter()),
            Self::Conversion => f.write_str("colour conversion failed"),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<DecodeError> for String {
    fn from(e: DecodeError) -> Self {
        e.to_string()
    }
}
