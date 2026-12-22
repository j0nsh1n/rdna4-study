//! Small shared helpers: the monotonic clock, key=value lines, file reads.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

const CLOCK_MONOTONIC: i32 = 1;

/// CLOCK_MONOTONIC in ns: the clock behind r9_lat's t0_ns / t1_ns and r9_sampler's mono_ns. std has no way to
/// read it as a number, so this calls libc, which std already links.
pub fn mono_ns() -> i64 {
    let mut t = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid, writable Timespec with the layout of struct timespec on 64-bit Linux.
    let rc = unsafe { clock_gettime(CLOCK_MONOTONIC, &mut t) };
    assert_eq!(rc, 0, "clock_gettime(CLOCK_MONOTONIC) failed");
    t.tv_sec * 1_000_000_000 + t.tv_nsec
}

/// key=value tokens of a result line.
pub fn kvs(line: &str) -> HashMap<String, String> {
    line.split_whitespace()
        .filter_map(|t| t.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

pub fn read_trim(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

pub fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    Some(if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    })
}

/// The MHz of the line of a pp_dpm_* file that carries '*' ("1: 456Mhz *").
pub fn star_mhz(text: &str) -> Option<i64> {
    text.lines().find(|l| l.contains('*')).and_then(|l| {
        let (_, rest) = l.split_once(':')?;
        let digits: String = rest
            .trim_start()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn star_line_is_found() {
        assert_eq!(star_mhz("0: 96Mhz *\n1: 456Mhz\n"), Some(96));
        assert_eq!(star_mhz("0: 96Mhz\n1: 1124Mhz *\n"), Some(1124));
        assert_eq!(star_mhz("0: 96Mhz\n"), None);
    }

    #[test]
    fn median_even_and_odd() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }
}
