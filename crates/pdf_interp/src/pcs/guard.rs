//! The ICC profile bytes handed to the profile parser.
//!
//! The parser reads every entry of a profile's tag table and copies the
//! data of each tag it knows, once per entry, before any of it is used.
//! An entry repeated many times, or many signatures naming one large
//! table, therefore costs time and memory in proportion to the entries,
//! not to the profile's size, and a damaged tag the conversions never read
//! fails the whole profile.  [`parse`] gives the parser a profile rebuilt
//! from the original's header and the tags the conversions read, each
//! signature once (its first entry), so the parser's work is bounded by
//! [`TAGS`] copies of data no larger than the profile.

use moxcms::{CmsError, ColorProfile};

/// Header length (ICC.1:2022 §7.2).
const HEADER: usize = 128;

/// Length of one tag table entry: signature, offset, size.
const ENTRY: usize = 12;

/// The most tag table entries read.  Profiles in use hold a few dozen; a
/// table longer than this is refused as malformed.
pub(crate) const MAX_ENTRIES: usize = 1024;

/// The tags the conversions read: colorant and tone curves of matrix/TRC
/// profiles, media white, chromatic adaptation, black point, the
/// device-to-PCS and PCS-to-device tables of the three intents, and the
/// coding-independent code points.
const TAGS: [&[u8; 4]; 17] = [
    b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC", b"kTRC", b"wtpt", b"chad", b"bkpt",
    b"A2B0", b"A2B1", b"A2B2", b"B2A0", b"B2A1", b"B2A2", b"cicp",
];

/// Why [`sanitized`] refuses a profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Shorter than its header and tag count.
    Truncated,
    /// A tag table of more than [`MAX_ENTRIES`] entries.
    TooManyEntries(u32),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => f.write_str("shorter than an ICC header"),
            Self::TooManyEntries(n) => {
                write!(f, "{n} tag table entries, more than {MAX_ENTRIES}")
            }
        }
    }
}

/// The profile `bytes` parsed from its header and the tags the
/// conversions read ([`sanitized`]).
///
/// # Errors
///
/// The refusal of [`sanitized`], or the parser's error, as text.
pub(crate) fn parse(bytes: &[u8]) -> Result<ColorProfile, String> {
    let rebuilt = sanitized(bytes).map_err(|e| e.to_string())?;
    ColorProfile::new_from_slice(&rebuilt).map_err(|e: CmsError| e.to_string())
}

/// `bytes` rebuilt from its header and, of the tags the conversions read,
/// the first entry of each signature whose data lies within `bytes`; the
/// profile size field gives the new length and the profile ID is zeroed
/// (not computed).  Other tags, repeated entries and entries whose data
/// lies outside the profile are dropped.
///
/// # Errors
///
/// [`Refusal`] for bytes shorter than a header and tag count, or a tag
/// table longer than [`MAX_ENTRIES`].
pub(crate) fn sanitized(bytes: &[u8]) -> Result<Vec<u8>, Refusal> {
    let count_bytes = bytes.get(HEADER..HEADER + 4).ok_or(Refusal::Truncated)?;
    let count = u32::from_be_bytes(count_bytes.try_into().map_err(|_| Refusal::Truncated)?);
    let entries = usize::try_from(count).map_err(|_| Refusal::TooManyEntries(count))?;
    if entries > MAX_ENTRIES {
        return Err(Refusal::TooManyEntries(count));
    }
    let table = bytes.get(HEADER + 4..).unwrap_or_default();
    let mut kept: Vec<(&[u8; 4], &[u8])> = Vec::with_capacity(TAGS.len());
    for entry in table.as_chunks::<ENTRY>().0.iter().take(entries) {
        let signature: &[u8; 4] = entry[..4].try_into().map_err(|_| Refusal::Truncated)?;
        let Some(&wanted) = TAGS.iter().find(|&&tag| tag == signature) else {
            continue;
        };
        if kept.iter().any(|(tag, _)| *tag == wanted) {
            continue;
        }
        let field = |at: usize| {
            u32::from_be_bytes([entry[at], entry[at + 1], entry[at + 2], entry[at + 3]])
        };
        let (offset, size) = (field(4) as usize, field(8) as usize);
        if let Some(data) = offset
            .checked_add(size)
            .and_then(|end| bytes.get(offset..end))
        {
            kept.push((wanted, data));
        }
    }

    let table_end = HEADER + 4 + kept.len() * ENTRY;
    let mut out =
        Vec::with_capacity(table_end + kept.iter().map(|(_, d)| d.len() + 3).sum::<usize>());
    out.extend_from_slice(&bytes[..HEADER]);
    out.extend_from_slice(&u32::try_from(kept.len()).unwrap_or(0).to_be_bytes());
    out.resize(table_end, 0);
    for (n, (tag, data)) in kept.iter().enumerate() {
        out.resize(out.len().next_multiple_of(4), 0);
        let offset = out.len();
        out.extend_from_slice(data);
        let at = HEADER + 4 + n * ENTRY;
        out[at..at + 4].copy_from_slice(&tag[..]);
        out[at + 4..at + 8]
            .copy_from_slice(&u32::try_from(offset).unwrap_or(u32::MAX).to_be_bytes());
        out[at + 8..at + 12]
            .copy_from_slice(&u32::try_from(data.len()).unwrap_or(u32::MAX).to_be_bytes());
    }
    out.resize(out.len().next_multiple_of(4), 0);
    let size = u32::try_from(out.len()).unwrap_or(u32::MAX);
    out[..4].copy_from_slice(&size.to_be_bytes());
    out[84..100].fill(0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use moxcms::{ColorProfile, Layout, TransformOptions};

    use super::{MAX_ENTRIES, Refusal, parse, sanitized};

    /// The profiles of the repository's tests.
    fn profiles() -> Vec<(String, Vec<u8>)> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        [
            "tests/fixtures/icc/printer-rgb-v2.icc",
            "tests/fixtures/icc/printer-rgb-v4.icc",
            "tests/fixtures/icc/printer-gray-v4.icc",
            "tests/fixtures/icc/printer-cmyk-v2.icc",
            "tests/fixtures/icc/printer-cmyk-v4.icc",
            "crates/jpeg2000/assets/LAB.icc",
            "crates/jpeg2000/assets/ProPhoto-v2-micro.icc",
            "crates/jpeg2000/assets/CGATS001Compat-v2-micro.icc",
        ]
        .into_iter()
        .map(|path| {
            (
                path.to_owned(),
                std::fs::read(root.join(path)).expect("profile read"),
            )
        })
        .collect()
    }

    /// The 8-bit sRGB values `profile` converts a ramp of its device
    /// values to, or `None` when it is not a device profile of 1, 3 or 4
    /// components.
    fn converted(profile: &ColorProfile) -> Option<Vec<u8>> {
        let (layout, n) = match profile.color_space {
            moxcms::DataColorSpace::Gray => (Layout::Gray, 1),
            moxcms::DataColorSpace::Rgb => (Layout::Rgb, 3),
            moxcms::DataColorSpace::Cmyk => (Layout::Rgba, 4),
            _ => return None,
        };
        let srgb = ColorProfile::new_srgb();
        let transform = profile
            .create_transform_8bit(layout, &srgb, Layout::Rgb, TransformOptions::default())
            .ok()?;
        let source: Vec<u8> = (0..=255u8).flat_map(|v| vec![v; n]).collect();
        let mut out = vec![0; 256 * 3];
        transform.transform(&source, &mut out).ok()?;
        Some(out)
    }

    /// Every test profile converts as it did before it was rebuilt.
    #[test]
    fn rebuilt_profiles_convert_alike() {
        for (name, bytes) in profiles() {
            let original = ColorProfile::new_from_slice(&bytes).expect("parses");
            let rebuilt = parse(&bytes).expect("rebuilt parses");
            assert_eq!(converted(&rebuilt), converted(&original), "{name}");
            assert_eq!(rebuilt.color_space, original.color_space, "{name}");
            assert_eq!(rebuilt.pcs, original.pcs, "{name}");
        }
    }

    /// `bytes` with `extra` entries appended to its tag table, each a copy
    /// of `signature`'s entry, and the tag count raised to match.
    fn with_repeated(bytes: &[u8], signature: [u8; 4], extra: usize) -> Vec<u8> {
        let count = u32::from_be_bytes(bytes[128..132].try_into().unwrap()) as usize;
        let table = &bytes[132..132 + count * 12];
        let entry = table
            .chunks(12)
            .find(|e| e[..4] == signature)
            .expect("the tag is present")
            .to_vec();
        // Entries keep their offsets: shift every data offset by the
        // inserted table bytes.
        let shift = u32::try_from(extra * 12).unwrap();
        let shifted = |e: &[u8]| {
            let mut e = e.to_vec();
            let offset = u32::from_be_bytes(e[4..8].try_into().unwrap()) + shift;
            e[4..8].copy_from_slice(&offset.to_be_bytes());
            e
        };
        let mut out = bytes[..128].to_vec();
        out.extend_from_slice(&u32::try_from(count + extra).unwrap().to_be_bytes());
        for e in table.chunks(12) {
            out.extend(shifted(e));
        }
        for _ in 0..extra {
            out.extend(shifted(&entry));
        }
        out.extend_from_slice(&bytes[132 + count * 12..]);
        out
    }

    /// A tag listed many times is read once: the rebuilt profile holds it
    /// once and converts as the original.
    #[test]
    fn a_repeated_tag_is_read_once() {
        let (_, bytes) = profiles().swap_remove(1);
        let repeated = with_repeated(&bytes, *b"A2B0", MAX_ENTRIES - 20);
        let rebuilt = sanitized(&repeated).expect("within the entry cap");
        let count = u32::from_be_bytes(rebuilt[128..132].try_into().unwrap());
        assert!(count <= 17, "{count} entries kept");
        let original = ColorProfile::new_from_slice(&bytes).unwrap();
        assert_eq!(converted(&parse(&repeated).unwrap()), converted(&original));
    }

    /// A tag table longer than the cap is refused before the parser sees
    /// it.
    #[test]
    fn a_table_past_the_cap_is_refused() {
        let (_, bytes) = profiles().swap_remove(1);
        let repeated = with_repeated(&bytes, *b"A2B0", MAX_ENTRIES);
        assert!(matches!(
            sanitized(&repeated),
            Err(Refusal::TooManyEntries(_))
        ));
    }

    /// A damaged tag the conversions do not read leaves the profile
    /// usable.
    #[test]
    fn a_damaged_unread_tag_is_dropped() {
        let (_, mut bytes) = profiles().swap_remove(1);
        let count = u32::from_be_bytes(bytes[128..132].try_into().unwrap()) as usize;
        let desc = (0..count)
            .map(|n| 132 + n * 12)
            .find(|&at| &bytes[at..at + 4] == b"desc")
            .expect("the profile has a description");
        let offset = u32::from_be_bytes(bytes[desc + 4..desc + 8].try_into().unwrap()) as usize;
        bytes[offset..offset + 4].copy_from_slice(b"zzzz");
        let original = ColorProfile::new_from_slice(&profiles()[1].1).unwrap();
        assert_eq!(converted(&parse(&bytes).unwrap()), converted(&original));
    }

    /// Bytes shorter than a header are refused.
    #[test]
    fn short_bytes_are_refused() {
        assert_eq!(sanitized(&[0; 100]), Err(Refusal::Truncated));
    }
}
