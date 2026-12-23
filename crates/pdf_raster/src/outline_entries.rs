//! A document's outline as the entries of an image PDF made from its
//! pages.

use encode::OutlineEntry;

use crate::OutlineItem;

/// The outline entries of a document made from pages of the document
/// `items` was read from, and the number of items left out.
///
/// `written` gives, for a page number of the source (from 1), the index
/// (from 0) of the first page made from it, or `None` when no page was.
/// An item whose page was written opens that page.  Any other item opens
/// the page of the first item below it, in document order, whose page was
/// written; with none, it is left out.  Levels are kept as read.
pub fn outline_entries(
    items: &[OutlineItem],
    written: impl Fn(u32) -> Option<usize>,
) -> (Vec<OutlineEntry>, u32) {
    let mut pages: Vec<Option<usize>> = vec![None; items.len()];
    // The items without a page yet whose descendants are still being
    // read, outermost first: their levels strictly increase.
    let mut pending: Vec<usize> = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let open = pending.partition_point(|&p| items[p].level < item.level);
        pending.truncate(open);
        match item.page.and_then(&written) {
            Some(page) => {
                pages[i] = Some(page);
                for p in std::mem::take(&mut pending) {
                    pages[p] = Some(page);
                }
            }
            None => pending.push(i),
        }
    }
    let entries: Vec<OutlineEntry> = items
        .iter()
        .zip(&pages)
        .filter_map(|(item, page)| {
            page.map(|page| OutlineEntry {
                title: item.title.clone(),
                page,
                level: item.level,
            })
        })
        .collect();
    let dropped = u32::try_from(items.len() - entries.len()).unwrap_or(u32::MAX);
    (entries, dropped)
}

#[cfg(test)]
mod tests {
    use super::outline_entries;
    use crate::OutlineItem;

    fn item(title: &str, page: Option<u32>, level: u32) -> OutlineItem {
        OutlineItem {
            title: title.to_owned(),
            page,
            level,
        }
    }

    /// `(title, page, level)` of each entry.
    fn summary(
        items: &[OutlineItem],
        written: impl Fn(u32) -> Option<usize>,
    ) -> (Vec<(String, usize, u32)>, u32) {
        let (entries, dropped) = outline_entries(items, written);
        (
            entries
                .into_iter()
                .map(|e| (e.title, e.page, e.level))
                .collect(),
            dropped,
        )
    }

    /// Every page written, in order.
    const ALL: fn(u32) -> Option<usize> = |page| Some(page as usize - 1);

    #[test]
    fn an_item_opens_its_page_from_zero() {
        let items = [item("A", Some(1), 0), item("B", Some(3), 1)];
        assert_eq!(
            summary(&items, ALL),
            (vec![("A".to_owned(), 0, 0), ("B".to_owned(), 2, 1)], 0)
        );
    }

    #[test]
    fn outline_entries_inherit_the_first_descendant_s_page() {
        // Part { Sub { Ch1 → 4 }, Ch2 → 5 }, End → 6: Part and Sub open
        // Ch1's page.
        let items = [
            item("Part", None, 0),
            item("Sub", None, 1),
            item("Ch1", Some(4), 2),
            item("Ch2", Some(5), 1),
            item("End", Some(6), 0),
        ];
        let (entries, dropped) = summary(&items, ALL);
        let pages: Vec<usize> = entries.iter().map(|e| e.1).collect();
        assert_eq!(pages, [3, 3, 3, 4, 5]);
        assert_eq!(dropped, 0);
    }

    #[test]
    fn an_item_without_a_page_below_it_is_left_out() {
        // Web has no descendant; Empty's only descendant has no page; the
        // sibling after them does not lend its page.
        let items = [
            item("Web", None, 0),
            item("Empty", None, 0),
            item("Leaf", None, 1),
            item("Next", Some(2), 0),
        ];
        assert_eq!(summary(&items, ALL), (vec![("Next".to_owned(), 1, 0)], 3));
    }

    #[test]
    fn pages_not_written_count_as_no_page() {
        // Pages 2 and 3 are written, as indices 0 and 1.
        let written = |page: u32| (2..=3).contains(&page).then(|| page as usize - 2);
        let items = [
            item("One", Some(1), 0),
            item("Two", Some(2), 0),
            item("Part", Some(1), 0),
            item("Three", Some(3), 1),
            item("Four", Some(4), 0),
        ];
        assert_eq!(
            summary(&items, written),
            (
                vec![
                    ("Two".to_owned(), 0, 0),
                    ("Part".to_owned(), 1, 0),
                    ("Three".to_owned(), 1, 1)
                ],
                2
            )
        );
    }

    #[test]
    fn a_long_chain_without_pages_is_linear() {
        let items: Vec<OutlineItem> = (0..100_000).map(|i| item("x", None, i)).collect();
        assert_eq!(summary(&items, ALL), (Vec::new(), 100_000));
    }
}
