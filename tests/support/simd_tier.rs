//! Whether a SIMD kernel test runs on this CPU, included into each crate
//! with such tests through `#[path]`.
//!
//! A kernel test whose CPU features are missing returns early and passes.
//! [`tier_present`] makes that skip visible, as a line on stderr, and makes
//! it fail under `RR_REQUIRE_SIMD=1` when `/proc/cpuinfo` lists a feature
//! that run-time detection reports missing: on a CPU that has a tier, its
//! tests cannot pass without running.

/// Whether every feature of `features` is present, each given as its
/// `/proc/cpuinfo` flag name and whether run-time detection reports it.
/// When one is missing, a skip line naming `test` and the missing features
/// goes to stderr.
///
/// # Panics
///
/// Under `RR_REQUIRE_SIMD=1`, when a missing feature is listed in the
/// `flags` line of `/proc/cpuinfo`, or that file cannot be read.
pub(crate) fn tier_present(test: &str, features: &[(&str, bool)]) -> bool {
    let missing: Vec<&str> = features
        .iter()
        .filter(|&&(_, detected)| !detected)
        .map(|&(name, _)| name)
        .collect();
    if missing.is_empty() {
        return true;
    }
    if std::env::var("RR_REQUIRE_SIMD").is_ok_and(|v| v.trim() == "1") {
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo")
            .unwrap_or_else(|e| panic!("RR_REQUIRE_SIMD=1, but /proc/cpuinfo is unreadable: {e}"));
        let flags: Vec<&str> = cpuinfo
            .lines()
            .find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == "flags").then_some(value)
            })
            .map_or_else(Vec::new, |value| value.split_whitespace().collect());
        let listed: Vec<&str> = missing
            .iter()
            .copied()
            .filter(|name| flags.contains(name))
            .collect();
        assert!(
            listed.is_empty(),
            "RR_REQUIRE_SIMD=1: {test} would skip, but /proc/cpuinfo lists {}",
            listed.join(", ")
        );
    }
    eprintln!("skipped: {test}: the CPU lacks {}", missing.join(", "));
    false
}
