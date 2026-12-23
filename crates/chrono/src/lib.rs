//! The local time zone's UTC offset on Windows, under the names the `chrono`
//! crate gives it.
//!
//! The one caller is `rars`, which resolves the zoneless timestamps of
//! RAR 1.3 to 4.x archives:
//!
//! ```ignore
//! DateTime::from_timestamp(unix_seconds, 0).map_or(0, |utc| {
//!     Local
//!         .offset_from_utc_datetime(&utc.naive_utc())
//!         .fix()
//!         .local_minus_utc()
//! })
//! ```
//!
//! Anything else of `chrono`'s API is absent, so a new use of it fails to
//! compile.  On other platforms the crate is empty.

#![cfg(windows)]

use std::ptr;

use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
use windows_sys::Win32::System::Time::{
    DYNAMIC_TIME_ZONE_INFORMATION, FileTimeToSystemTime, SystemTimeToFileTime,
    SystemTimeToTzSpecificLocalTimeEx,
};

/// Seconds from 1601-01-01, where `FILETIME` starts, to 1970-01-01.
const FILETIME_TO_UNIX_SECONDS: i64 = 11_644_473_600;

/// `FILETIME` counts units of 100 ns.
const FILETIME_UNITS_PER_SECOND: i64 = 10_000_000;

/// An instant.
#[derive(Debug, Clone, Copy)]
pub struct DateTime {
    unix_seconds: i64,
}

impl DateTime {
    /// The instant `unix_seconds` after 1970-01-01 00:00 UTC, or `None`
    /// outside the years 1601 to 30827 that Windows converts.  An offset has
    /// whole seconds, so the nanoseconds have no effect on it.
    #[must_use]
    pub fn from_timestamp(unix_seconds: i64, _nanoseconds: u32) -> Option<Self> {
        system_time(unix_seconds).map(|_| Self { unix_seconds })
    }

    /// The instant's reading in UTC.
    #[must_use]
    pub const fn naive_utc(&self) -> NaiveDateTime {
        NaiveDateTime {
            unix_seconds: self.unix_seconds,
        }
    }
}

/// A date and time in UTC.
#[derive(Debug, Clone, Copy)]
pub struct NaiveDateTime {
    unix_seconds: i64,
}

/// A time zone.
pub trait TimeZone {
    /// The zone's offset at an instant given in UTC.
    fn offset_from_utc_datetime(&self, utc: &NaiveDateTime) -> FixedOffset;
}

/// The time zone Windows is set to.
#[derive(Debug, Clone, Copy)]
pub struct Local;

impl TimeZone for Local {
    /// Zero if Windows cannot convert the instant.
    fn offset_from_utc_datetime(&self, utc: &NaiveDateTime) -> FixedOffset {
        FixedOffset {
            seconds_east: offset_at(None, utc.unix_seconds).unwrap_or(0),
        }
    }
}

/// An offset from UTC.
pub trait Offset {
    /// The offset as a fixed number of seconds.
    fn fix(&self) -> FixedOffset;
}

/// A fixed offset from UTC.
#[derive(Debug, Clone, Copy)]
pub struct FixedOffset {
    seconds_east: i32,
}

impl Offset for FixedOffset {
    fn fix(&self) -> FixedOffset {
        *self
    }
}

impl FixedOffset {
    /// Seconds to add to UTC to get local time: positive east of Greenwich.
    #[must_use]
    pub const fn local_minus_utc(&self) -> i32 {
        self.seconds_east
    }
}

/// The offset of `zone`, or of the system's zone, in seconds east of UTC at
/// an instant, under the daylight saving rules Windows has for its year.
fn offset_at(zone: Option<&DYNAMIC_TIME_ZONE_INFORMATION>, unix_seconds: i64) -> Option<i32> {
    let utc = system_time(unix_seconds)?;
    let mut local = SYSTEMTIME::default();
    #[expect(unsafe_code, reason = "Win32 call")]
    // SAFETY: `zone` is null, which selects the system's zone, or a live
    // reference; `utc` and `local` are live and distinct.
    let converted = unsafe {
        SystemTimeToTzSpecificLocalTimeEx(
            zone.map_or(ptr::null(), ptr::from_ref),
            &raw const utc,
            &raw mut local,
        )
    };
    if converted == 0 {
        return None;
    }
    i32::try_from(unix_time(&local)? - unix_seconds).ok()
}

/// The UTC calendar reading of a Unix time.
fn system_time(unix_seconds: i64) -> Option<SYSTEMTIME> {
    let units = unix_seconds
        .checked_add(FILETIME_TO_UNIX_SECONDS)?
        .checked_mul(FILETIME_UNITS_PER_SECOND)?;
    let units = u64::try_from(units).ok()?;
    let file_time = FILETIME {
        dwLowDateTime: (units & 0xFFFF_FFFF) as u32,
        dwHighDateTime: (units >> 32) as u32,
    };
    let mut time = SYSTEMTIME::default();
    #[expect(unsafe_code, reason = "Win32 call")]
    // SAFETY: both pointers are to live values of their types.
    let converted = unsafe { FileTimeToSystemTime(&raw const file_time, &raw mut time) };
    (converted != 0).then_some(time)
}

/// The Unix time at which UTC reads `time`.
fn unix_time(time: &SYSTEMTIME) -> Option<i64> {
    let mut file_time = FILETIME::default();
    #[expect(unsafe_code, reason = "Win32 call")]
    // SAFETY: both pointers are to live values of their types.
    let converted = unsafe { SystemTimeToFileTime(ptr::from_ref(time), &raw mut file_time) };
    if converted == 0 {
        return None;
    }
    let units = (u64::from(file_time.dwHighDateTime) << 32) | u64::from(file_time.dwLowDateTime);
    Some(i64::try_from(units).ok()? / FILETIME_UNITS_PER_SECOND - FILETIME_TO_UNIX_SECONDS)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: i32 = 3_600;

    /// A zone of the Windows zone database, by the name of its key.
    fn zone(key: &str) -> DYNAMIC_TIME_ZONE_INFORMATION {
        let mut zone = DYNAMIC_TIME_ZONE_INFORMATION::default();
        for (to, from) in zone.TimeZoneKeyName.iter_mut().zip(key.encode_utf16()) {
            *to = from;
        }
        zone
    }

    fn offset(key: &str, unix_seconds: i64) -> i32 {
        offset_at(Some(&zone(key)), unix_seconds).expect("Windows converts the instant")
    }

    #[test]
    fn offsets_follow_daylight_saving_time() {
        let (january, july) = (1_768_478_400, 1_784_109_600);
        assert_eq!(offset("Pacific Standard Time", january), -8 * HOUR);
        assert_eq!(offset("Pacific Standard Time", july), -7 * HOUR);
        assert_eq!(offset("Romance Standard Time", january), HOUR);
        assert_eq!(offset("Romance Standard Time", july), 2 * HOUR);
        assert_eq!(offset("India Standard Time", july), 5 * HOUR + HOUR / 2);
        assert_eq!(offset("UTC", july), 0);
    }

    /// 2026-03-08 10:00 UTC, 02:00 PST, is when the Pacific zone switches.
    #[test]
    fn the_offset_changes_at_the_second_of_the_switch() {
        let switch = 1_772_964_000;
        assert_eq!(offset("Pacific Standard Time", switch - 1), -8 * HOUR);
        assert_eq!(offset("Pacific Standard Time", switch), -7 * HOUR);
    }

    /// Daylight saving time started on 2 April in 2006 and on 11 March in
    /// 2007 in the United States.
    #[test]
    fn each_year_has_its_own_rule() {
        let (march_2006, march_2007) = (1_142_856_000, 1_174_392_000);
        assert_eq!(offset("Pacific Standard Time", march_2006), -8 * HOUR);
        assert_eq!(offset("Pacific Standard Time", march_2007), -7 * HOUR);
    }

    /// Every instant a DOS timestamp can name, 1980 to 2107, has an offset in
    /// the system's zone, through the API the caller uses.
    #[test]
    fn the_system_zone_covers_dos_timestamps() {
        for unix_seconds in (315_532_800..4_354_819_200_i64).step_by(7 * 86_400) {
            let utc = DateTime::from_timestamp(unix_seconds, 0).expect("in range");
            let seconds = Local
                .offset_from_utc_datetime(&utc.naive_utc())
                .fix()
                .local_minus_utc();
            assert_eq!(offset_at(None, unix_seconds), Some(seconds));
            assert!(seconds.abs() <= 14 * HOUR, "{seconds} at {unix_seconds}");
        }
    }

    #[test]
    fn instants_outside_the_range_of_windows_are_refused() {
        assert!(DateTime::from_timestamp(-FILETIME_TO_UNIX_SECONDS - 1, 0).is_none());
        assert!(DateTime::from_timestamp(i64::MAX, 0).is_none());
        assert!(DateTime::from_timestamp(i64::MIN, 0).is_none());
    }
}
