//! The Round 9 labelling rule (scripts/round9/analyse_hier.py, parse_job, and r9lib.window_label), ported unchanged.
//!
//! A point is clean only if its uclk before and after agree and its own window [t0_ns, t1_ns] holds at least
//! MIN_ROWS sampler rows, at least SHARE_PCT percent of them at that clock. The other four states are kept apart.

pub const MIN_ROWS: usize = 3;
pub const SHARE_PCT: usize = 90;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Label {
    Clean(i64),
    TooShort,
    EndpointsDiffer,
    Mixed,
    /// No sampler rows at all, or no window for the point: the endpoint label alone is never taken as clean.
    Unchecked,
}

impl Label {
    pub fn state(self) -> &'static str {
        match self {
            Label::Clean(_) => "clean",
            Label::TooShort => "too short",
            Label::EndpointsDiffer => "endpoints differ",
            Label::Mixed => "mixed",
            Label::Unchecked => "unchecked",
        }
    }
}

/// Sampler rows (mono_ns, uclk MHz) inside [t0, t1] with a positive reading.
pub fn rows_in(samp: &[(i64, i64)], t0: i64, t1: i64) -> Vec<i64> {
    samp.iter()
        .filter(|(t, u)| *t >= t0 && *t <= t1 && *u > 0)
        .map(|(_, u)| *u)
        .collect()
}

enum Window {
    Level(i64),
    TooShort,
    Mixed,
}

fn window_label(samp: &[(i64, i64)], t0: i64, t1: i64) -> Window {
    let rows = rows_in(samp, t0, t1);
    let n = rows.len();
    if n < MIN_ROWS {
        return Window::TooShort;
    }
    let mut hist: Vec<(i64, usize)> = Vec::new();
    for u in rows {
        match hist.iter_mut().find(|(l, _)| *l == u) {
            Some(e) => e.1 += 1,
            None => hist.push((u, 1)),
        }
    }
    // Ties go to the lower clock, which only matters below a 50 % share.
    hist.sort_by_key(|(l, c)| (std::cmp::Reverse(*c), *l));
    let (lev, cnt) = hist[0];
    if cnt * 100 >= n * SHARE_PCT {
        Window::Level(lev)
    } else {
        Window::Mixed
    }
}

pub fn classify(before: i64, after: i64, window: Option<(i64, i64)>, samp: &[(i64, i64)]) -> Label {
    if before != after || before <= 0 {
        return Label::EndpointsDiffer;
    }
    let Some((t0, t1)) = window else {
        return Label::Unchecked;
    };
    if samp.is_empty() {
        return Label::Unchecked;
    }
    match window_label(samp, t0, t1) {
        Window::Level(l) if l == before => Label::Clean(l),
        Window::TooShort => Label::TooShort,
        _ => Label::Mixed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10 ms rows from 0 to 10 s; 96 MHz before 5.000 s, 456 from then on.
    pub fn rows() -> Vec<(i64, i64)> {
        (0..=1000)
            .map(|i| (i * 10_000_000, if i < 500 { 96 } else { 456 }))
            .collect()
    }

    const MS: i64 = 1_000_000;

    #[test]
    fn hand_worked_cases() {
        let s = rows();
        // 11 rows, all 96
        assert_eq!(
            classify(96, 96, Some((1000 * MS, 1100 * MS)), &s),
            Label::Clean(96)
        );
        // one row (1010 ms)
        assert_eq!(
            classify(96, 96, Some((1001 * MS, 1019 * MS)), &s),
            Label::TooShort
        );
        assert_eq!(
            classify(96, 456, Some((1000 * MS, 1100 * MS)), &s),
            Label::EndpointsDiffer
        );
        // 7 of 11 rows at 96
        assert_eq!(
            classify(96, 96, Some((4930 * MS, 5030 * MS)), &s),
            Label::Mixed
        );
        // exactly 9 of 10 at 96 is clean (the rule is at least 90 %)
        assert_eq!(
            classify(96, 96, Some((4910 * MS, 5000 * MS)), &s),
            Label::Clean(96)
        );
        // 8 of 10
        assert_eq!(
            classify(96, 96, Some((4920 * MS, 5010 * MS)), &s),
            Label::Mixed
        );
        assert_eq!(
            classify(96, 96, Some((1000 * MS, 1100 * MS)), &[]),
            Label::Unchecked
        );
        assert_eq!(classify(96, 96, None, &s), Label::Unchecked);
    }
}
