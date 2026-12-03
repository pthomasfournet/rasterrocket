//! Output filename generation — page-numbered files with configurable separator and zero-padding.

use crate::cleanup::SpreadHalf;

use crate::args::{Config, OutputFormat};

/// Compute the output filename for a given page using `config.flags.output_prefix`.
///
/// Kept as a thin wrapper around [`output_path_with_prefix`] so existing tests
/// (and any future callers that don't need to override the prefix) stay simple.
#[cfg(test)]
pub(crate) fn output_path(
    config: &Config,
    page_num: i32,
    total_pages: i32,
    format: OutputFormat,
) -> String {
    output_path_with_prefix(
        config.flags.prefix(),
        config,
        page_num,
        total_pages,
        format,
        None,
    )
}

/// Compute the output filename for a given page with an explicit prefix
/// override. Used by `--ram` mode to redirect individual pages to disk when
/// the [`SpillPolicy`](crate::ram::SpillPolicy) finds RAM tight.
///
/// `half` names one page of a split spread: the page number takes an `a`
/// (left) or `b` (right) suffix, which sorts the halves after an unsplit
/// page of the same number and before the next page.
///
/// Under `--singlefile` the page number is omitted, so the one page written
/// is `{prefix}.{ext}`; a split spread's halves are then `{prefix}{sep}a` and
/// `{prefix}{sep}b`.
///
/// Examples (prefix = "out", sep = '-', format = Ppm):
/// - page 1, total 10 → `"out-01.ppm"`
/// - page 1, total 100, `force_num_digits` = Some(3) → `"out-001.ppm"`
/// - page 7, total 10, left half → `"out-07a.ppm"`
/// - `--singlefile` → `"out.ppm"`
pub(crate) fn output_path_with_prefix(
    prefix: &str,
    config: &Config,
    page_num: i32,
    total_pages: i32,
    format: OutputFormat,
    half: Option<SpreadHalf>,
) -> String {
    let sep = config.flags.separator;
    let ext = format.extension_with_mode(config.luma_output(), config.mono());
    let suffix = match half {
        None => "",
        Some(SpreadHalf::Left) => "a",
        Some(SpreadHalf::Right) => "b",
    };
    if config.flags.single_file {
        return if suffix.is_empty() {
            format!("{prefix}.{ext}")
        } else {
            format!("{prefix}{sep}{suffix}.{ext}")
        };
    }
    let digits = config
        .flags
        .force_num_digits
        .map_or_else(|| digit_width(total_pages), usize::from);
    format!("{prefix}{sep}{page_num:0digits$}{suffix}.{ext}")
}

/// Minimum number of digits needed to represent `n`.
const fn digit_width(n: i32) -> usize {
    if n <= 0 {
        return 1;
    }
    n.ilog10() as usize + 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    use crate::args::{Args, Config};

    fn make_args(prefix: &str, sep: char, force: Option<u8>) -> Config {
        let sep = sep.to_string();
        let digits = force.map(|n| n.to_string());
        let mut argv = vec!["rrocket", "--sep", &sep];
        if let Some(digits) = &digits {
            argv.extend(["--forcenum", digits]);
        }
        argv.extend(["in.pdf", prefix]);
        Config::resolve(Args::parse_from(argv)).unwrap().0
    }

    #[test]
    fn single_digit_total() {
        let a = make_args("out", '-', None);
        assert_eq!(output_path(&a, 1, 9, OutputFormat::Ppm), "out-1.ppm");
    }

    #[test]
    fn two_digit_total_pads() {
        let a = make_args("out", '-', None);
        assert_eq!(output_path(&a, 1, 10, OutputFormat::Ppm), "out-01.ppm");
        assert_eq!(output_path(&a, 10, 10, OutputFormat::Ppm), "out-10.ppm");
    }

    #[test]
    fn force_num_overrides_auto() {
        let a = make_args("doc", '-', Some(3));
        assert_eq!(output_path(&a, 1, 5, OutputFormat::Png), "doc-001.png");
        assert_eq!(output_path(&a, 42, 5, OutputFormat::Png), "doc-042.png");
    }

    #[test]
    fn force_num_takes_one_to_ten_digits() {
        let parse =
            |digits: &str| Args::try_parse_from(["rrocket", "--forcenum", digits, "in.pdf", "out"]);
        assert_eq!(parse("1").unwrap().force_num_digits, Some(1));
        assert_eq!(parse("10").unwrap().force_num_digits, Some(10));
        for bad in ["0", "11", "70000", "1000000000000"] {
            assert!(parse(bad).is_err(), "--forcenum {bad}");
        }
        let a = make_args("p", '-', Some(10));
        assert_eq!(
            output_path(&a, i32::MAX, i32::MAX, OutputFormat::Ppm),
            "p-2147483647.ppm"
        );
    }

    #[test]
    fn custom_separator() {
        let a = make_args("file", '_', None);
        assert_eq!(output_path(&a, 2, 9, OutputFormat::Png), "file_2.png");
    }

    #[test]
    fn spread_halves_take_a_and_b_suffixes() {
        let a = make_args("out", '-', None);
        let path = |half| output_path_with_prefix("out", &a, 7, 10, OutputFormat::Png, half);
        assert_eq!(path(None), "out-07.png");
        assert_eq!(path(Some(SpreadHalf::Left)), "out-07a.png");
        assert_eq!(path(Some(SpreadHalf::Right)), "out-07b.png");
    }

    #[test]
    fn single_file_drops_the_page_number() {
        let mut a = make_args("cover", '-', Some(3));
        a.flags.single_file = true;
        let path = |half| output_path_with_prefix("cover", &a, 4, 10, OutputFormat::Png, half);
        assert_eq!(path(None), "cover.png");
        assert_eq!(path(Some(SpreadHalf::Left)), "cover-a.png");
        assert_eq!(path(Some(SpreadHalf::Right)), "cover-b.png");
    }

    #[test]
    fn three_digit_total() {
        let a = make_args("p", '-', None);
        assert_eq!(output_path(&a, 99, 100, OutputFormat::Ppm), "p-099.ppm");
    }
}
