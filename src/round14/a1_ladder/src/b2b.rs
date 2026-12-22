//! Follow-up F (`measurements/round14-a1-expectations.md`, amendment 2): Part A's multi-size command (FA) and the
//! ladder's single-size 32 MiB chase (FS), back to back in one slot under one sampler. Only the 32 MiB random walk is
//! compared; each point is labelled by the Round 9 rule (`label.rs`).

use crate::analyse::{read_jobs, read_plan, read_sampler};
use crate::label::{classify, rows_in, Label};
use crate::util::{kvs, median};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const MS: i64 = 1_000_000;
/// The control: FS must read inside this band of core cycles. A1's clean R2 points read 448 to 463 (MEASURED, run
/// 20261202T083011Z-a1); `memory-system.md` gives 420 to 500 for Infinity Cache random hits (READ).
pub const CONTROL_CYC: (f64, f64) = (420.0, 500.0);
/// F1 "invocation": FA's median at least this many times FS's (A1 against Part A's auto row: 752.8 / 455 = 1.65).
pub const INVOCATION_RATIO: f64 = 1.30;
/// F1 "same": FA's median within this fraction of FS's.
pub const SAME_FRACTION: f64 = 0.10;
/// Slack on every band edge: a ratio such as 378.9 / 421.0 is 0.90 in decimals but just below it in floating point.
const EDGE: f64 = 1e-9;
/// C2's gap: Part A's 32 MiB random figure against the ladder's R2 (1110.9 / 455 cycles, MEASURED).
pub const C2_GAP: f64 = 1110.9 / 455.0;
/// F1 needs at least this many clean points of each rung at its level.
pub const MIN_POINTS: usize = 2;
const KIB: f64 = 32768.0;
/// The sizes an FA job must print a random result for, to count as Part A's command run to the end.
const FA_SIZES: [f64; 4] = [16.0, 1024.0, 32768.0, 1_048_576.0];

#[derive(Debug, Clone)]
pub struct FPoint {
    pub job: String,
    pub rung: String,
    pub cycles: f64,
    pub ns: f64,
    pub before: i64,
    pub after: i64,
    pub label: Label,
    pub rows: usize,
    pub fails: Vec<String>,
}

pub struct B2b {
    pub points: Vec<FPoint>,
    pub control: &'static str,
    pub f1: &'static str,
    pub ratio: Option<f64>,
    pub lines: Vec<String>,
    pub check_failures: usize,
}

fn f(d: &std::collections::HashMap<String, String>, k: &str) -> Option<f64> {
    d.get(k)?.parse().ok()
}

/// A latency figure: finite and above zero, or nothing.
fn pos(d: &std::collections::HashMap<String, String>, k: &str) -> Option<f64> {
    f(d, k).filter(|v| v.is_finite() && *v > 0.0)
}

fn points(dir: &Path, samp: &[(i64, i64)]) -> Result<Vec<FPoint>, String> {
    let plan = read_plan(dir)?;
    let jobs = read_jobs(dir);
    let mut out = Vec::new();
    for p in &plan {
        if p.rung != "FA" && p.rung != "FS" {
            return Err(format!(
                "plan job {} has rung {}, not FA or FS: not a b2b run",
                p.job, p.rung
            ));
        }
        let mut q = FPoint {
            job: p.job.clone(),
            rung: p.rung.clone(),
            cycles: f64::NAN,
            ns: f64::NAN,
            before: -1,
            after: -1,
            label: Label::Unchecked,
            rows: 0,
            fails: Vec::new(),
        };
        let text = fs::read_to_string(dir.join(format!("{}.out", p.job))).unwrap_or_default();
        let mut found = 0;
        let mut random_sizes = Vec::new();
        for line in text.lines().filter(|l| l.starts_with("RESULT r9_lat ")) {
            let d = kvs(line);
            if d.get("pointer").map(String::as_str) != Some("ok") {
                q.fails.push(format!(
                    "pointer={} in: {line}",
                    d.get("pointer").map_or("missing", String::as_str)
                ));
            }
            if pos(&d, "cycles").is_none() || pos(&d, "ns").is_none() {
                q.fails.push(format!(
                    "cycles or ns not a finite number above zero in: {line}"
                ));
            }
            let (Some(kib), Some(walk)) = (f(&d, "KiB"), d.get("walk")) else {
                q.fails.push(format!("unparseable: {line}"));
                continue;
            };
            if walk == "random" {
                random_sizes.push(kib);
            }
            if walk != "random" || (kib - KIB).abs() > 0.5 {
                continue;
            }
            found += 1;
            match (
                pos(&d, "cycles"),
                pos(&d, "ns"),
                f(&d, "uclk_before"),
                f(&d, "uclk_after"),
                f(&d, "t0_ns"),
                f(&d, "t1_ns"),
            ) {
                (Some(c), Some(n), Some(b), Some(a), Some(t0), Some(t1)) => {
                    q.cycles = c;
                    q.ns = n;
                    q.before = b as i64;
                    q.after = a as i64;
                    let w = (t0 as i64, t1 as i64);
                    q.rows = rows_in(samp, w.0, w.1).len();
                    q.label = classify(q.before, q.after, Some(w), samp);
                }
                _ => q.fails.push(format!("unparseable: {line}")),
            }
        }
        if found != 1 {
            q.fails
                .push(format!("{found} random 32 MiB results, want 1"));
        }
        if p.rung == "FA" {
            for s in FA_SIZES {
                if !random_sizes.iter().any(|k| (k - s).abs() < 0.5) {
                    q.fails.push(format!(
                        "no random result at {s} KiB: Part A's command did not run to the end"
                    ));
                }
            }
        }
        match jobs.get(&p.job) {
            Some(r) => {
                if r.rc != 0 {
                    q.fails.push(format!("job exit {}", r.rc));
                }
                if r.guard_rc != 0 {
                    q.fails.push(format!("guard exit {}", r.guard_rc));
                }
            }
            None => q.fails.push("no jobs.tsv record".into()),
        }
        out.push(q);
    }
    Ok(out)
}

/// Clean, check-passing cycles per clock level, for one rung.
fn clean_by_level(pts: &[FPoint], rung: &str) -> BTreeMap<i64, Vec<f64>> {
    let mut m: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    for p in pts.iter().filter(|p| p.rung == rung && p.fails.is_empty()) {
        if let Label::Clean(l) = p.label {
            m.entry(l).or_default().push(p.cycles);
        }
    }
    m
}

/// The level with the largest count (ties to the lower clock), from (level, count) pairs.
fn busiest(levels: impl Iterator<Item = (i64, usize)>) -> Option<i64> {
    levels
        .filter(|(_, n)| *n > 0)
        .max_by_key(|(l, n)| (*n, std::cmp::Reverse(*l)))
        .map(|(l, _)| l)
}

pub fn verdicts(pts: Vec<FPoint>) -> B2b {
    let fa = clean_by_level(&pts, "FA");
    let fs = clean_by_level(&pts, "FS");
    let mut lines = vec![
        "| job | rung | cycles | ns | core GHz | uclk before/after | label | rows | checks |"
            .to_string(),
        "|---|---|---:|---:|---:|---|---|---:|---|".to_string(),
    ];
    for p in &pts {
        let lab = match p.label {
            Label::Clean(l) => format!("clean {l}"),
            o => o.state().to_string(),
        };
        lines.push(format!(
            "| {} | {} | {:.1} | {:.2} | {:.2} | {}/{} | {lab} | {} | {} |",
            p.job,
            p.rung,
            p.cycles,
            p.ns,
            p.cycles / p.ns,
            p.before,
            p.after,
            p.rows,
            if p.fails.is_empty() {
                "ok".to_string()
            } else {
                p.fails.join("; ")
            }
        ));
    }
    let check_failures = pts.iter().filter(|p| !p.fails.is_empty()).count();
    let shared = busiest(
        fa.iter()
            .filter_map(|(l, v)| fs.get(l).map(|w| (*l, v.len().min(w.len())))),
    );
    // The control is read at F1's own level, so the FS figure F1 divides by is the one the control checked. With no
    // shared level it is read at FS's busiest level, for the record.
    let control = match shared.or_else(|| busiest(fs.iter().map(|(l, v)| (*l, v.len())))) {
        None => "NOT-ENOUGH-DATA",
        Some(l) => {
            let m = median(&fs[&l]).unwrap_or(f64::NAN);
            lines.push(format!(
                "CONTROL FS median {m:.1} cycles at clean {l} MHz (band {:.0} to {:.0})",
                CONTROL_CYC.0, CONTROL_CYC.1
            ));
            if m >= CONTROL_CYC.0 && m <= CONTROL_CYC.1 {
                "PASS"
            } else {
                "FAIL"
            }
        }
    };
    let mut ratio = None;
    if let Some(l) = shared {
        let (a, s) = (
            median(&fa[&l]).unwrap_or(f64::NAN),
            median(&fs[&l]).unwrap_or(f64::NAN),
        );
        ratio = Some(a / s);
        lines.push(format!(
            "F1 at clean {l} MHz: FA median {a:.1} cycles ({} points), FS median {s:.1} ({} points), ratio {:.3}",
            fa[&l].len(),
            fs[&l].len(),
            a / s
        ));
        lines.push(format!(
            "F1 share of C2's {C2_GAP:.2}x gap on a log scale (informational): {:.0} %",
            100.0 * (a / s).ln() / C2_GAP.ln()
        ));
        // Informational: the same ratio in nanoseconds, for a core clock that differed between the rungs.
        let ns = |r: &str| {
            let v: Vec<f64> = pts
                .iter()
                .filter(|p| p.rung == r && p.fails.is_empty() && p.label == Label::Clean(l))
                .map(|p| p.ns)
                .collect();
            median(&v).unwrap_or(f64::NAN)
        };
        lines.push(format!(
            "F1 in ns (informational): FA median {:.2}, FS median {:.2}, ratio {:.3}",
            ns("FA"),
            ns("FS"),
            ns("FA") / ns("FS")
        ));
    }
    let f1 = match (control, shared, ratio) {
        ("FAIL", _, _) => "NOT-INTERPRETED",
        (_, Some(l), Some(r)) if fa[&l].len() >= MIN_POINTS && fs[&l].len() >= MIN_POINTS => {
            if control != "PASS" {
                "NOT-INTERPRETED"
            } else if r >= INVOCATION_RATIO - EDGE {
                "INVOCATION"
            } else if (1.0 - SAME_FRACTION - EDGE..=1.0 + SAME_FRACTION + EDGE).contains(&r) {
                "SAME"
            } else {
                "BETWEEN"
            }
        }
        _ => "NOT-ENOUGH-DATA",
    };
    lines.push(format!("VERDICT CONTROL {control}"));
    lines.push(format!("VERDICT F1 {f1}"));
    lines.push(format!(
        "CHECKS {check_failures} of {} jobs failed a check",
        pts.len()
    ));
    B2b {
        points: pts,
        control,
        f1,
        ratio,
        lines,
        check_failures,
    }
}

pub fn analyse_b2b(dir: &Path, shift_ms: i64) -> Result<B2b, String> {
    let base = read_sampler(dir);
    let mut samp = base.clone();
    for s in &mut samp {
        s.0 += shift_ms * MS;
    }
    let mut r = verdicts(points(dir, &samp)?);
    if dir.join("STOPPED").exists() {
        r.lines.insert(
            0,
            format!(
                "NOTE {} exists: the guard stopped this slot; the stopped job's points are not used",
                dir.join("STOPPED").display()
            ),
        );
    }
    if shift_ms != 0 {
        let b = points(dir, &base)?;
        let changed = b
            .iter()
            .zip(&r.points)
            .filter(|(x, y)| x.label != y.label)
            .count();
        r.lines.push(format!(
            "BREAK sampler shifted by {shift_ms} ms: {changed} of {} labels changed (informational: points that all sit at one clock need not move)",
            b.len()
        ));
    }
    Ok(r)
}
