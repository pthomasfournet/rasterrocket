//! The default width of the render pool: one thread per physical core the
//! process may run on.
//!
//! Two threads on one core share its caches and its share of the memory
//! bandwidth, and a page's area-proportional passes (clearing, colour
//! conversion, encoding) are bound by that bandwidth at print and OCR
//! resolutions, so a second thread per core adds cycles rather than pages.
//! Where the physical cores cannot be counted, the pool takes one thread
//! per logical CPU.

use std::num::NonZeroUsize;

/// The number of render threads `--threads 0` stands for: the physical
/// cores among the CPUs the process may use, at most the parallelism the
/// standard library reports (which honours the affinity mask and a cgroup
/// CPU quota), and at least one.
pub(crate) fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    physical_cores().map_or(logical, |physical| physical.clamp(1, logical))
}

/// The physical cores of the CPUs in this process's affinity mask: the
/// distinct (package, core) pairs of their topology.
#[cfg(target_os = "linux")]
fn physical_cores() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let read = |cpu: usize, field: &str| -> Option<i64> {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{field}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    let mut cores = Vec::new();
    for cpu in parse_cpu_list(allowed.trim())? {
        cores.push((read(cpu, "physical_package_id")?, read(cpu, "core_id")?));
    }
    cores.sort_unstable();
    cores.dedup();
    (!cores.is_empty()).then_some(cores.len())
}

/// The physical cores of the machine (`hw.physicalcpu`).
#[cfg(target_os = "macos")]
#[expect(
    unsafe_code,
    reason = "sysctlbyname is the only interface to the physical core count"
)]
fn physical_cores() -> Option<usize> {
    let mut cores: libc::c_int = 0;
    let mut len = size_of::<libc::c_int>();
    // SAFETY: the name is a NUL-terminated string, `cores` is a writable
    // `c_int` whose size `len` holds, and no new value is passed.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.physicalcpu".as_ptr(),
            (&raw mut cores).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && len == size_of::<libc::c_int>())
        .then(|| usize::try_from(cores).ok())
        .flatten()
        .filter(|&n| n > 0)
}

/// Not counted here: the pool takes one thread per logical CPU.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const fn physical_cores() -> Option<usize> {
    None
}

/// The CPUs of a kernel CPU list such as `0-3,8,10-11`; `None` when it is
/// malformed.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for item in list.split(',').filter(|item| !item.is_empty()) {
        if let Some((low, high)) = item.split_once('-') {
            let low: usize = low.parse().ok()?;
            let high: usize = high.parse().ok()?;
            if low > high {
                return None;
            }
            cpus.extend(low..=high);
        } else {
            cpus.push(item.parse().ok()?);
        }
    }
    Some(cpus)
}

#[cfg(test)]
mod tests {
    use super::{default_threads, parse_cpu_list};

    #[test]
    fn cpu_lists_expand_ranges_and_singles() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("0-x"), None);
    }

    /// The default lies between one thread and one per logical CPU.
    #[test]
    fn the_default_is_at_most_the_logical_cpus() {
        let logical = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let threads = default_threads();
        assert!((1..=logical).contains(&threads), "{threads} of {logical}");
    }

    /// macOS reports at least one physical core, at most the logical CPUs.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_reads_the_physical_cores() {
        let cores = super::physical_cores().expect("hw.physicalcpu is readable");
        let logical = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        assert!(
            (1..=logical).contains(&cores),
            "{cores} cores, {logical} logical"
        );
    }

    /// On Linux the allowed CPUs of a machine with two threads per core map
    /// to half as many cores; every CPU maps to some core.
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_counts_cores_of_the_allowed_cpus() {
        let cores = super::physical_cores().expect("the topology is readable");
        let logical = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        assert!(
            cores >= 1 && cores <= logical.max(cores),
            "{cores} cores, {logical} logical"
        );
    }
}
