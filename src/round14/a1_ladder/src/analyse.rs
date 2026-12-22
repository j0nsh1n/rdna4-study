//! `a1_ladder analyse`: reads a run folder, labels every point by the Round 9 rule, runs the footprint and pointer
//! checks, and prints the per-rung tables and the E1 to E5 / contradiction / break verdicts of
//! measurements/round14-a1-expectations.md.

use crate::label::{classify, rows_in, Label};
use crate::util::{kvs, median};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const MS: i64 = 1_000_000;
const RUNG_ORDER: [&str; 9] = ["R0", "R1", "R2", "R4c", "R3", "R4", "P2W", "P2", "BRK1"];
const MALL_96_FLOOR_NS: f64 = 345.1;
const MALL_96_CONTRADICTION_NS: f64 = 260.0;
const L2_CYCLE_TOL: f64 = 0.03;
const E2_WINDOW_MS: f64 = 50.0;
const HIGH_MHZ: i64 = 1124;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    Pass,
    Fail,
    NotEnough,
}

impl Verdict {
    fn name(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::NotEnough => "NOT-ENOUGH-DATA",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Point {
    pub job: String,
    pub rung: String,
    pub bw: bool,
    pub mode: String,
    pub gap_ms: u64,
    pub kib: f64,
    pub ns: Option<f64>,
    pub cycles: Option<f64>,
    pub gbps: Option<f64>,
    pub before: i64,
    pub after: i64,
    pub window: Option<(i64, i64)>,
    pub label: Label,
    pub rows: usize,
    pub fails: Vec<String>,
}

impl Point {
    pub fn ok(&self) -> bool {
        self.fails.is_empty()
    }
}

pub struct Analysis {
    pub points: Vec<Point>,
    pub verdicts: Vec<(String, Verdict, String)>,
    pub lines: Vec<String>,
    /// Points that failed a check, not counting Break 1's, which is meant to.
    pub check_failures: usize,
    pub break1_caught: Option<bool>,
    pub break2_changed: Option<(usize, usize)>,
}

pub(crate) struct Plan {
    pub job: String,
    pub rung: String,
    declared_kib: f64,
    gap_ms: u64,
}

pub(crate) fn read_plan(dir: &Path) -> Result<Vec<Plan>, String> {
    let text = fs::read_to_string(dir.join("plan.tsv"))
        .map_err(|e| format!("cannot read plan.tsv: {e}"))?;
    let mut v = Vec::new();
    for (n, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            return Err(format!(
                "plan.tsv line {}: want 5 tab-separated fields",
                n + 1
            ));
        }
        v.push(Plan {
            job: f[0].into(),
            rung: f[1].into(),
            declared_kib: f[2]
                .parse()
                .map_err(|_| format!("plan.tsv line {}: bad KiB", n + 1))?,
            gap_ms: f[3]
                .parse()
                .map_err(|_| format!("plan.tsv line {}: bad gap", n + 1))?,
        });
    }
    Ok(v)
}

pub(crate) struct JobRec {
    start: i64,
    end: i64,
    pub rc: i64,
    pub guard_rc: i64,
}

pub(crate) fn read_jobs(dir: &Path) -> BTreeMap<String, JobRec> {
    let mut m = BTreeMap::new();
    for line in fs::read_to_string(dir.join("jobs.tsv"))
        .unwrap_or_default()
        .lines()
    {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() >= 5 {
            let n = |i: usize| f[i].parse::<i64>().unwrap_or(-1);
            m.insert(
                f[0].to_string(),
                JobRec {
                    start: n(1),
                    end: n(2),
                    rc: n(3),
                    guard_rc: n(4),
                },
            );
        }
    }
    m
}

pub(crate) fn read_sampler(dir: &Path) -> Vec<(i64, i64)> {
    let text = fs::read_to_string(dir.join("sampler/samples.csv")).unwrap_or_default();
    let mut cols: Option<(usize, usize)> = None;
    let mut rows = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<&str> = line.split(',').collect();
        match cols {
            None => {
                let t = f.iter().position(|c| *c == "mono_ns");
                let u = f.iter().position(|c| *c == "uclk_cur_MHz");
                cols = t.zip(u);
            }
            Some((t, u)) => {
                if let (Some(a), Some(b)) = (f.get(t), f.get(u)) {
                    if let (Ok(a), Ok(b)) = (a.parse::<i64>(), b.parse::<i64>()) {
                        rows.push((a, b));
                    }
                }
            }
        }
    }
    rows
}

fn read_mclk(dir: &Path) -> Vec<(i64, i64)> {
    let text = fs::read_to_string(dir.join("mclk.csv")).unwrap_or_default();
    text.lines()
        .skip(1)
        .filter_map(|l| {
            let (a, b) = l.split_once(',')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect()
}

fn placeholder(p: &Plan, why: String) -> Point {
    Point {
        job: p.job.clone(),
        rung: p.rung.clone(),
        bw: p.rung == "R3" || p.rung == "R4",
        mode: String::new(),
        gap_ms: p.gap_ms,
        kib: f64::NAN,
        ns: None,
        cycles: None,
        gbps: None,
        before: -1,
        after: -1,
        window: None,
        label: Label::Unchecked,
        rows: 0,
        fails: vec![why],
    }
}

fn num(d: &std::collections::HashMap<String, String>, k: &str) -> Option<f64> {
    d.get(k)?.parse().ok()
}

fn token_after(line: &str, key: &str) -> Option<f64> {
    let mut it = line.split_whitespace();
    it.find(|t| *t == key)?;
    it.next()?.parse().ok()
}

fn parse_job(p: &Plan, text: &str, rec: Option<&JobRec>, samp: &[(i64, i64)]) -> Vec<Point> {
    let mut pts = Vec::new();
    let mut last_bw: Option<(f64, f64, f64)> = None;
    let mut bad = Vec::new();
    for line in text.lines() {
        let mut pt = None;
        if line.starts_with("RESULT r9_lat ") {
            let d = kvs(line);
            let (Some(kib), Some(ns), Some(cyc), Some(b), Some(a), Some(t0), Some(t1)) = (
                num(&d, "KiB"),
                num(&d, "ns"),
                num(&d, "cycles"),
                num(&d, "uclk_before"),
                num(&d, "uclk_after"),
                num(&d, "t0_ns"),
                num(&d, "t1_ns"),
            ) else {
                bad.push("unparseable RESULT r9_lat line".to_string());
                continue;
            };
            if d.get("walk").map(String::as_str) == Some("random_fresh") {
                // `r9_lat lat` adds a short "fresh" walk for buffers of 64 MiB or more (its pass loop). It re-walks
                // the same 12,288 nodes in every trial, so it is most likely served from cache, measures no one
                // memory level, and is not a point.
                if kib < 65536.0 {
                    bad.push(format!("a random_fresh result at {kib} KiB (r9_lat prints one only at 64 MiB or more)"));
                }
                continue;
            }
            let mut q = placeholder(p, String::new());
            q.fails.clear();
            q.bw = false;
            q.mode = d.get("mode").cloned().unwrap_or_default();
            q.kib = kib;
            q.ns = Some(ns);
            q.cycles = Some(cyc);
            q.before = b as i64;
            q.after = a as i64;
            q.window = Some((t0 as i64, t1 as i64));
            if d.get("pointer").map(String::as_str) != Some("ok") {
                q.fails.push(format!(
                    "pointer={} (want ok)",
                    d.get("pointer").map_or("missing", String::as_str)
                ));
            }
            pt = Some(q);
        } else if line.starts_with("RESULT mem_stream size split") {
            last_bw = match (
                token_after(line, "S_KiB"),
                token_after(line, "footprint_KiB"),
                token_after(line, "GBps"),
            ) {
                (Some(s), Some(f), Some(g)) => Some((s, f, g)),
                _ => None,
            };
        } else if line.starts_with("RESULT r9_bw ") {
            let d = kvs(line);
            let (Some(kib), Some(b), Some(a), Some(t0), Some(t1)) = (
                num(&d, "KiB"),
                num(&d, "uclk_before"),
                num(&d, "uclk_after"),
                num(&d, "t0_ns"),
                num(&d, "t1_ns"),
            ) else {
                bad.push("unparseable RESULT r9_bw line".to_string());
                continue;
            };
            let mut q = placeholder(p, String::new());
            q.fails.clear();
            q.bw = true;
            q.kib = kib;
            q.before = b as i64;
            q.after = a as i64;
            q.window = Some((t0 as i64, t1 as i64));
            match last_bw.take() {
                Some((s, f, g)) => {
                    q.gbps = Some(g);
                    if (s - kib).abs() > 0.5 || (f - kib).abs() > 0.5 {
                        q.fails.push(format!("bandwidth footprint S_KiB {s} / footprint_KiB {f} differ from KiB {kib}"));
                    }
                }
                None => q
                    .fails
                    .push("no RESULT mem_stream line before the r9_bw line".into()),
            }
            pt = Some(q);
        }
        if let Some(mut q) = pt {
            if (q.kib - p.declared_kib).abs() > 0.5 {
                q.fails.push(format!(
                    "footprint {} KiB differs from the plan's declared {} KiB",
                    q.kib, p.declared_kib
                ));
            }
            q.rows = q.window.map_or(0, |(a, b)| rows_in(samp, a, b).len());
            q.label = classify(q.before, q.after, q.window, samp);
            pts.push(q);
        }
    }
    let mut job_fail = bad;
    if pts.len() != 1 {
        job_fail.push(format!("{} RESULT points, want 1", pts.len()));
    }
    match rec {
        Some(r) => {
            if r.rc != 0 {
                job_fail.push(format!("job exit {}", r.rc));
            }
            if r.guard_rc != 0 {
                job_fail.push(format!("guard exit {}", r.guard_rc));
            }
        }
        None => job_fail.push("no jobs.tsv record".into()),
    }
    if pts.is_empty() {
        pts.push(placeholder(p, job_fail.join("; ")));
    } else {
        for q in &mut pts {
            q.fails.extend(job_fail.iter().cloned());
        }
    }
    pts
}

fn fmt_opt(v: Option<f64>, prec: usize) -> String {
    v.map_or("-".into(), |x| format!("{x:.prec$}"))
}

fn rung_title(r: &str) -> &'static str {
    match r {
        "R0" => "idle 3 s, sampler only",
        "R1" => "chase 1 MiB (L2)",
        "R2" => "chase 32 MiB (MALL)",
        "R4c" => "chase 1 GiB (GDDR6)",
        "R3" => "bandwidth 32 MiB (MALL)",
        "R4" => "bandwidth 1 GiB (GDDR6)",
        "P2W" => "warm 32 MiB chase, no gap",
        "P2" => "cold 32 MiB chase after a host gap",
        "BRK1" => "Break 1: 128 MiB chase labelled as the 32 MiB cell",
        _ => "?",
    }
}

fn clean_levels<'a>(pts: &[&'a Point]) -> BTreeMap<i64, Vec<&'a Point>> {
    let mut m: BTreeMap<i64, Vec<&'a Point>> = BTreeMap::new();
    for p in pts {
        if let Label::Clean(l) = p.label {
            m.entry(l).or_default().push(p);
        }
    }
    m
}

fn vals(pts: &[&Point], f: impl Fn(&Point) -> Option<f64>) -> Vec<f64> {
    pts.iter().filter_map(|p| f(p)).collect()
}

fn valid<'a>(a: &'a [Point], rung: &str) -> Vec<&'a Point> {
    a.iter().filter(|p| p.rung == rung && p.ok()).collect()
}

/// Share of rows at 96 or 456 MHz, the highest reading, and the row count, over the windows of some points.
fn window_stats(pts: &[&Point], samp: &[(i64, i64)]) -> (usize, usize, i64, usize) {
    let (mut n, mut low, mut max, mut high) = (0, 0, 0, 0);
    for p in pts {
        if let Some((a, b)) = p.window {
            for u in rows_in(samp, a, b) {
                n += 1;
                low += usize::from(u == 96 || u == 456);
                high += usize::from(u >= 875);
                max = max.max(u);
            }
        }
    }
    (n, low, max, high)
}

fn mclk_stats(pts: &[&Point], mclk: &[(i64, i64)]) -> String {
    let (mut n, mut low, mut max) = (0usize, 0usize, 0i64);
    for p in pts {
        if let Some((a, b)) = p.window {
            for (_, m) in mclk.iter().filter(|(t, _)| *t >= a && *t <= b) {
                n += 1;
                low += usize::from(*m == 96 || *m == 456);
                max = max.max(*m);
            }
        }
    }
    if n == 0 {
        "mclk.csv: no rows".into()
    } else {
        format!(
            "mclk.csv {n} rows, {:.0} % at 96 or 456, max {max}",
            100.0 * low as f64 / n as f64
        )
    }
}

fn labels_of(a: &Analysis) -> Vec<Label> {
    a.points.iter().map(|p| p.label).collect()
}

pub fn analyse(dir: &Path, shift_ms: i64) -> Result<Analysis, String> {
    let plan = read_plan(dir)?;
    let jobs = read_jobs(dir);
    let mut samp = read_sampler(dir);
    let mclk = read_mclk(dir);
    let unshifted = samp.clone();
    for s in &mut samp {
        s.0 += shift_ms * MS;
    }
    let mut a = build(dir, &plan, &jobs, &samp, &mclk)?;
    if shift_ms != 0 {
        let base = build(dir, &plan, &jobs, &unshifted, &mclk)?;
        let (b, s) = (labels_of(&base), labels_of(&a));
        let changed = b.iter().zip(&s).filter(|(x, y)| x != y).count();
        a.break2_changed = Some((changed, b.len()));
        a.lines.push(format!(
            "BREAK2 sampler shifted by {shift_ms} ms: {changed} of {} point labels changed: {}",
            b.len(),
            if changed > 0 {
                "PASS (the labelling reads the window it claims)"
            } else {
                "FAIL (labels did not move)"
            }
        ));
    }
    Ok(a)
}

fn build(
    dir: &Path,
    plan: &[Plan],
    jobs: &BTreeMap<String, JobRec>,
    samp: &[(i64, i64)],
    mclk: &[(i64, i64)],
) -> Result<Analysis, String> {
    let mut points = Vec::new();
    for p in plan.iter().filter(|p| p.rung != "R0") {
        let text = fs::read_to_string(dir.join(format!("{}.out", p.job))).unwrap_or_default();
        points.extend(parse_job(p, &text, jobs.get(&p.job), samp));
    }
    let mut a = Analysis {
        points,
        verdicts: Vec::new(),
        lines: Vec::new(),
        check_failures: 0,
        break1_caught: None,
        break2_changed: None,
    };
    tables(&mut a, plan, jobs, samp, mclk);
    verdicts(&mut a, samp, mclk);
    Ok(a)
}

fn tables(
    a: &mut Analysis,
    plan: &[Plan],
    jobs: &BTreeMap<String, JobRec>,
    samp: &[(i64, i64)],
    mclk: &[(i64, i64)],
) {
    let mut out = Vec::new();
    for rung in RUNG_ORDER {
        if rung == "R0" {
            for p in plan.iter().filter(|p| p.rung == "R0") {
                let Some(r) = jobs.get(&p.job) else { continue };
                let mut hist: BTreeMap<i64, usize> = BTreeMap::new();
                for u in rows_in(samp, r.start, r.end) {
                    *hist.entry(u).or_default() += 1;
                }
                out.push(format!(
                    "== R0 {}: {} sampler rows in the window {:?} (uclk MHz: rows)",
                    p.job,
                    hist.values().sum::<usize>(),
                    hist
                ));
            }
            continue;
        }
        let pts: Vec<&Point> = a.points.iter().filter(|p| p.rung == rung).collect();
        if pts.is_empty() {
            continue;
        }
        let nfail = pts.iter().filter(|p| !p.ok()).count();
        out.push(format!(
            "== {rung} {}: {} points, {nfail} failed a check",
            rung_title(rung),
            pts.len()
        ));
        out.push("   job            gap   KiB      before after rows  state             ns       cycles   GB/s     checks".into());
        for p in &pts {
            let kib = if p.kib.is_nan() {
                "-".to_string()
            } else {
                format!("{}", p.kib)
            };
            let chk = if p.ok() {
                "ok".to_string()
            } else {
                format!("FAIL: {}", p.fails.join("; "))
            };
            let state = match p.label {
                Label::Clean(l) => format!("clean {l}"),
                x => x.state().to_string(),
            };
            out.push(format!(
                "   {:<14} {:<5} {:<8} {:<6} {:<5} {:<5} {:<17} {:<8} {:<8} {:<8} {}",
                p.job,
                p.gap_ms,
                kib,
                p.before,
                p.after,
                p.rows,
                state,
                fmt_opt(p.ns, 1),
                fmt_opt(p.cycles, 1),
                fmt_opt(p.gbps, 1),
                chk
            ));
        }
        let good: Vec<&Point> = pts.iter().copied().filter(|p| p.ok()).collect();
        let count = |f: fn(&Label) -> bool| good.iter().filter(|p| f(&p.label)).count();
        out.push(format!(
            "   states of the {} points that passed their checks: clean {}, too short {}, endpoints differ {}, mixed {}, unchecked {}",
            good.len(),
            count(|l| matches!(l, Label::Clean(_))),
            count(|l| *l == Label::TooShort),
            count(|l| *l == Label::EndpointsDiffer),
            count(|l| *l == Label::Mixed),
            count(|l| *l == Label::Unchecked)
        ));
        for (lev, c) in clean_levels(&good) {
            out.push(format!(
                "   clean at {lev} MHz: {} points, median ns {}, cycles {}, GB/s {}",
                c.len(),
                fmt_opt(median(&vals(&c, |p| p.ns)), 1),
                fmt_opt(median(&vals(&c, |p| p.cycles)), 1),
                fmt_opt(median(&vals(&c, |p| p.gbps)), 1)
            ));
        }
        out.push(format!("   {}", mclk_stats(&good, mclk)));
    }
    a.check_failures = a
        .points
        .iter()
        .filter(|p| p.rung != "BRK1" && !p.ok())
        .count();
    a.lines.extend(out);
}

fn push(a: &mut Analysis, id: &str, v: Verdict, text: String) {
    a.lines.push(format!("VERDICT {id} {}: {text}", v.name()));
    a.verdicts.push((id.to_string(), v, text));
}

fn combine(parts: &[Verdict]) -> Verdict {
    if parts.contains(&Verdict::Fail) {
        Verdict::Fail
    } else if parts.contains(&Verdict::NotEnough) {
        Verdict::NotEnough
    } else {
        Verdict::Pass
    }
}

fn verdicts(a: &mut Analysis, samp: &[(i64, i64)], mclk: &[(i64, i64)]) {
    let pts = a.points.clone();
    let mut w = String::new();
    // E1 and C1: the memory clock under R1, R2 and R3.
    let mut e1 = Vec::new();
    for rung in ["R1", "R2", "R3"] {
        let v = valid(&pts, rung);
        let (n, low, max, _) = window_stats(&v, samp);
        let verdict = if n < 3 {
            Verdict::NotEnough
        } else if low * 100 >= n * 90 && max < HIGH_MHZ {
            Verdict::Pass
        } else {
            Verdict::Fail
        };
        let _ = write!(w, "{rung}: {low}/{n} rows at 96 or 456, max {max}; ");
        e1.push(verdict);
    }
    push(a, "E1", combine(&e1), format!("R1, R2, R3 at 96 or 456 MHz on at least 90 % of sampler rows and never {HIGH_MHZ} or more. {w}"));
    let r3 = valid(&pts, "R3");
    let (n, _, max, high) = window_stats(&r3, samp);
    let c1 = if n < 3 {
        Verdict::NotEnough
    } else if high * 100 > n * 10 {
        Verdict::Fail
    } else {
        Verdict::Pass
    };
    push(a, "C1", c1, format!("contradiction 'R3 pulls the clock to 875 MHz or more' (occurs if over 10 % of R3 rows): {high}/{n} rows at 875 or more, max {max}"));

    // E2: R4 reaches 1124 MHz or more within 50 ms of its load start (the sweep's t0_ns).
    let mut times = Vec::new();
    let mut already = 0;
    let mut never = 0;
    let r4 = valid(&pts, "R4");
    for p in &r4 {
        let Some((t0, t1)) = p.window else { continue };
        if p.before >= HIGH_MHZ {
            already += 1;
            continue;
        }
        match samp
            .iter()
            .filter(|(t, u)| *t >= t0 && *t <= t1 && *u >= HIGH_MHZ)
            .map(|(t, _)| *t)
            .min()
        {
            Some(t) => times.push((t - t0) as f64 / 1e6),
            None => never += 1,
        }
    }
    let worst = times.iter().copied().fold(f64::NAN, f64::max);
    let e2 = if times.is_empty() && never == 0 {
        Verdict::NotEnough
    } else if never == 0 && worst <= E2_WINDOW_MS {
        Verdict::Pass
    } else {
        Verdict::Fail
    };
    push(a, "E2", e2, format!(
        "R4 reaches {HIGH_MHZ} MHz or more within {E2_WINDOW_MS} ms of the sweep start (10 ms sampler): {} jobs reached it (worst {} ms), {never} never, {already} already high at the start and not counted; {}",
        times.len(), fmt_opt(Some(worst).filter(|x| !x.is_nan()), 1), mclk_stats(&r4, mclk)));

    // E3 and C2: R2 clean at 96 MHz.
    let r2 = valid(&pts, "R2");
    let lv = clean_levels(&r2);
    let at96 = lv.get(&96).map(|c| vals(c, |p| p.ns)).unwrap_or_default();
    let (e3, c2) = if at96.is_empty() {
        (Verdict::NotEnough, Verdict::NotEnough)
    } else {
        let lo = at96.iter().copied().fold(f64::INFINITY, f64::min);
        (
            if lo > MALL_96_FLOOR_NS {
                Verdict::Pass
            } else {
                Verdict::Fail
            },
            if lo <= MALL_96_CONTRADICTION_NS {
                Verdict::Fail
            } else {
                Verdict::Pass
            },
        )
    };
    let at456 = lv.get(&456).map_or(0, Vec::len);
    let summary = format!(
        "{} clean R2 points at 96 MHz (ns {:?}), {at456} at 456",
        at96.len(),
        at96
    );
    push(
        a,
        "E3",
        e3,
        format!(
            "clean 96 MHz R2 points read above {MALL_96_FLOOR_NS} ns (the 456 MHz pin): {summary}"
        ),
    );
    push(a, "C2", c2, format!("contradiction 'R2 at a clean 96 MHz reads {MALL_96_CONTRADICTION_NS} ns or less': {summary}"));

    // E4 and C3: R1 cycles across the memory-clock labels it gets.
    let r1 = valid(&pts, "R1");
    let med: Vec<(i64, f64)> = clean_levels(&r1)
        .iter()
        .filter_map(|(l, c)| median(&vals(c, |p| p.cycles)).map(|m| (*l, m)))
        .collect();
    let (e4, text) = if med.len() < 2 {
        (
            Verdict::NotEnough,
            format!("fewer than 2 memory-clock labels with clean R1 points ({med:?})"),
        )
    } else {
        let lo = med.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let hi = med.iter().map(|x| x.1).fold(0.0, f64::max);
        let spread = (hi - lo) / lo;
        (
            if spread <= L2_CYCLE_TOL {
                Verdict::Pass
            } else {
                Verdict::Fail
            },
            format!(
                "median cycles per label {med:?}, spread {:.2} % (limit {:.0} %)",
                spread * 100.0,
                L2_CYCLE_TOL * 100.0
            ),
        )
    };
    push(
        a,
        "E4",
        e4,
        format!("R1 (L2) cycles equal within 3 % at every clean memory-clock label: {text}"),
    );
    push(a, "C3", e4, format!("contradiction 'R1 cycles move with the memory clock' (occurs when E4's spread exceeds 3 %): {text}"));

    // E5: cold chases after long gaps read higher than gap 0. Every ok point counts whatever its label.
    let p2 = valid(&pts, "P2");
    let g0 = vals(
        &p2.iter()
            .copied()
            .filter(|p| p.gap_ms == 0)
            .collect::<Vec<_>>(),
        |p| p.ns,
    );
    let gl = vals(
        &p2.iter()
            .copied()
            .filter(|p| p.gap_ms >= 100)
            .collect::<Vec<_>>(),
        |p| p.ns,
    );
    let up = |f: fn(u64) -> bool| {
        median(
            &p2.iter()
                .filter(|p| f(p.gap_ms))
                .map(|p| p.before as f64)
                .collect::<Vec<_>>(),
        )
    };
    let warm = median(&vals(&valid(&pts, "P2W"), |p| p.ns));
    let (e5, text) = match (median(&g0), median(&gl)) {
        (Some(m0), Some(ml)) => (
            if ml > m0 { Verdict::Pass } else { Verdict::Fail },
            format!("median ns gap 0 {m0:.1} (n={}), gap 100 ms or more {ml:.1} (n={}); median uclk at start {} vs {}; warm chase {} ns", g0.len(), gl.len(), fmt_opt(up(|g| g == 0), 0), fmt_opt(up(|g| g >= 100), 0), fmt_opt(warm, 1)),
        ),
        _ => (Verdict::NotEnough, "no points for gap 0 or for gaps of 100 ms or more".into()),
    };
    push(a, "E5", e5, format!("chases after gaps of 100 ms or more read higher than gap 0 (the 'tracks the uclk at start' part is the pair of start readings shown, not tested): {text}"));

    // Break 1.
    let brk: Vec<&Point> = pts.iter().filter(|p| p.rung == "BRK1").collect();
    if brk.is_empty() {
        push(
            a,
            "BREAK1-footprint",
            Verdict::NotEnough,
            "no Break 1 job in the plan".into(),
        );
    } else {
        let caught = brk
            .iter()
            .all(|p| p.fails.iter().any(|f| f.contains("footprint")));
        a.break1_caught = Some(caught);
        push(
            a,
            "BREAK1-footprint",
            if caught { Verdict::Pass } else { Verdict::Fail },
            format!(
                "the 128 MiB chase labelled 32768 must fail its footprint check: {}",
                if caught { "caught" } else { "NOT caught" }
            ),
        );
        let b = median(&vals(&brk, |p| p.ns));
        let m2 = median(&vals(&valid(&pts, "R2"), |p| p.ns));
        let m4 = median(&vals(&valid(&pts, "R4c"), |p| p.ns));
        let v = match (b, m2, m4) {
            (Some(b), Some(m2), Some(m4)) => (
                if (b - m4).abs() < (b - m2).abs() {
                    Verdict::Pass
                } else {
                    Verdict::Fail
                },
                format!("break {b:.1} ns, R2 {m2:.1} ns, R4c {m4:.1} ns"),
            ),
            _ => (
                Verdict::NotEnough,
                "needs ok points in R2 and R4c and the break".into(),
            ),
        };
        push(
            a,
            "BREAK1-latency",
            v.0,
            format!("the break's latency moves toward the GDDR6 value: {}", v.1),
        );
    }
    a.lines.push(format!(
        "CHECKS {} points failed a check (Break 1's own failure not counted)",
        a.check_failures
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_after_reads_the_next_token() {
        assert_eq!(token_after("a S_KiB 5.0 b", "S_KiB"), Some(5.0));
        assert_eq!(token_after("a S_KiB", "S_KiB"), None);
    }
}
