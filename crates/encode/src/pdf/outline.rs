//! The document outline of a PDF of raster pages: entries in document
//! order with a depth each, written as the linked tree of outline items a
//! PDF holds.

use std::io::Write;

use super::text::write_text_string;
use super::{PdfWriter, fmt_num};
use crate::EncodeError;

/// One outline entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineEntry {
    /// The entry's title.
    pub title: String,
    /// Index of the page it opens, from 0, in the order pages were written.
    pub page: usize,
    /// Depth from 0 (top level).
    pub level: u32,
}

/// The depth of each entry of an outline whose entries, in document order,
/// ask for `levels`: the first is 0, and each other is its level or one
/// below the entry before it, whichever is less.
fn depths(levels: &[u32]) -> Vec<u32> {
    let mut previous = None;
    levels
        .iter()
        .map(|&level| {
            let depth = previous.map_or(0, |p: u32| level.min(p.saturating_add(1)));
            previous = Some(depth);
            depth
        })
        .collect()
}

/// The neighbours of an outline item, as indices of entries; of the root,
/// its first and last child and their number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Links {
    /// The item above; `None` for a top-level entry, whose parent is the
    /// root.
    parent: Option<usize>,
    prev: Option<usize>,
    next: Option<usize>,
    first: Option<usize>,
    last: Option<usize>,
    /// The number of items directly below.
    children: usize,
}

/// The links of the root and of each entry of an outline of `depths`, as
/// [`depths`] gives them: a depth is at most one more than the one before.
fn links(depths: &[u32]) -> (Links, Vec<Links>) {
    let mut root = Links::default();
    let mut items = vec![Links::default(); depths.len()];
    // The entries still open: the last entry of each depth above the
    // current one, outermost first.
    let mut open: Vec<usize> = Vec::new();
    for (i, &depth) in depths.iter().enumerate() {
        open.truncate(usize::try_from(depth).unwrap_or(usize::MAX));
        let parent = open.last().copied();
        let above = parent.map_or(&mut root, |p| &mut items[p]);
        let prev = above.last;
        if above.first.is_none() {
            above.first = Some(i);
        }
        above.last = Some(i);
        above.children += 1;
        if let Some(prev) = prev {
            items[prev].next = Some(i);
        }
        items[i].parent = parent;
        items[i].prev = prev;
        open.push(i);
    }
    (root, items)
}

impl<W: Write> PdfWriter<W> {
    /// Write the outline as the next objects, its root first and an object
    /// per entry after it in order, and return the root's number; nothing
    /// for an empty outline.  The root counts its top-level entries, which
    /// are shown; an entry with children counts them negated, which
    /// closes it.  An entry's destination is the top left corner of its
    /// page, the zoom unchanged.
    ///
    /// # Errors
    ///
    /// [`EncodeError::OutlinePage`] for an entry whose page was not
    /// written, before anything is written; [`EncodeError::Io`] on a write
    /// failure.
    pub(super) fn write_outline(&mut self) -> Result<Option<usize>, EncodeError> {
        let entries = std::mem::take(&mut self.outline);
        if entries.is_empty() {
            return Ok(None);
        }
        if let Some((entry, e)) = entries
            .iter()
            .enumerate()
            .find(|(_, e)| e.page >= self.pages.len())
        {
            return Err(EncodeError::OutlinePage {
                entry,
                page: e.page,
                pages: self.pages.len(),
            });
        }
        let levels: Vec<u32> = entries.iter().map(|e| e.level).collect();
        let (root, items) = links(&depths(&levels));
        let root_id = self.offsets.len() + 1;
        // Entry `i` is the object `i + 1` after the root.
        let id = |i: usize| root_id + 1 + i;

        self.begin(root_id)?;
        self.out.write_all(b"<</Type/Outlines")?;
        if let (Some(first), Some(last)) = (root.first, root.last) {
            write!(self.out, "/First {} 0 R/Last {} 0 R", id(first), id(last))?;
        }
        write!(self.out, "/Count {}>>\nendobj\n", root.children)?;

        for (i, (entry, item)) in entries.iter().zip(&items).enumerate() {
            self.begin(id(i))?;
            self.out.write_all(b"<</Title")?;
            write_text_string(&mut self.out, &entry.title)?;
            write!(self.out, "/Parent {} 0 R", item.parent.map_or(root_id, id))?;
            if let Some(prev) = item.prev {
                write!(self.out, "/Prev {} 0 R", id(prev))?;
            }
            if let Some(next) = item.next {
                write!(self.out, "/Next {} 0 R", id(next))?;
            }
            if let (Some(first), Some(last)) = (item.first, item.last) {
                write!(
                    self.out,
                    "/First {} 0 R/Last {} 0 R/Count -{}",
                    id(first),
                    id(last),
                    item.children
                )?;
            }
            let page = &self.pages[entry.page];
            write!(
                self.out,
                "/Dest[{} 0 R/XYZ 0 {} null]>>\nendobj\n",
                page.object,
                fmt_num(page.height_pts)
            )?;
        }
        Ok(Some(root_id))
    }
}

#[cfg(test)]
mod tests {
    use super::{Links, depths, links};

    #[test]
    fn levels_clamp_to_one_below_the_previous_entry() {
        assert_eq!(depths(&[3, 0, 2, 5, 1]), [0, 0, 1, 2, 1]);
        assert_eq!(depths(&[]), [0u32; 0]);
        assert_eq!(depths(&[0, 1, 2, 0]), [0, 1, 2, 0]);
        assert_eq!(depths(&[u32::MAX, u32::MAX, u32::MAX]), [0, 1, 2]);
    }

    #[test]
    fn links_join_each_entry_to_its_neighbours() {
        // A { B { C }, D }, E
        let (root, items) = links(&[0, 1, 2, 1, 0]);
        assert_eq!(
            root,
            Links {
                first: Some(0),
                last: Some(4),
                children: 2,
                ..Links::default()
            }
        );
        assert_eq!(
            items[0],
            Links {
                next: Some(4),
                first: Some(1),
                last: Some(3),
                children: 2,
                ..Links::default()
            }
        );
        assert_eq!(
            items[1],
            Links {
                parent: Some(0),
                next: Some(3),
                first: Some(2),
                last: Some(2),
                children: 1,
                ..Links::default()
            }
        );
        assert_eq!(
            items[2],
            Links {
                parent: Some(1),
                ..Links::default()
            }
        );
        assert_eq!(
            items[3],
            Links {
                parent: Some(0),
                prev: Some(1),
                ..Links::default()
            }
        );
        assert_eq!(
            items[4],
            Links {
                prev: Some(0),
                ..Links::default()
            }
        );
    }
}
