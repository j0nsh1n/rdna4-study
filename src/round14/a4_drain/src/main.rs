//! a4_drain: Round 14 A4-p2 analysis (measurements/round14-a4-expectations.md).
//!
//!   a4_drain analyse RUN [--relabel FROM=TO]   tables and the X1 to X4 verdicts from RUN/*.log
//!   a4_drain selftest                          synthetic logs with hand-worked answers, and the break
//!
//! Reads vkgame's `DIST <cond> drain_us(last_exit_minus_first_exit) ...` and `DIST <cond> clock_MHz(...)` lines, the
//! background reader's `RESULT r9_bgread ... gbps=` line from RUN/<job>/bg.out, and the ACO listings under
//! RUN/<job>/asm/. Exit 0 when the run could be read (verdicts may still say FAIL); 1 on a run-level failure (VERDICT
//! SAMPLE, VKGAME or STOPPED FAIL); 2 on usage or unreadable input.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

/// X4: a poke body counts as long enough at this fraction of the shortest late quiet body's time.
const TIME_TOLERANCE: f64 = 0.99;
const DRAIN: &str = "drain_us(last_exit_minus_first_exit)";
const CLOCK: &str = "clock_MHz(cycles/REALTIME_per_group)";
// The late-group bands from the expectations: no late group below 3 us, the known answer 17 to 19 us.
const LOW_MAX: f64 = 3.0;
const HIGH: (f64, f64) = (17.0, 19.0);
/// Samples per condition: vkgame's DIST lines count dispatches, n = 20 per list x 200 lists (READ, `vkgame_chain.c`,
/// `nd = done * n`; `dist` counts finite samples). A full condition is 4,000; fewer than MIN_N means vkgame stopped
/// early or lost samples, and the condition is left out (amendment 3 of the expectations).
const PLANNED_N: u64 = 4000;
const MIN_N: u64 = PLANNED_N * 95 / 100;
/// Largest share of unreadable memory-clock samples inside a chain window before its clock counts as unknown.
const MAX_UNREAD: f64 = 0.10;
/// The poll runs every 20 ms; a longer hole than this (or at either end of the chain) means the clock went unrecorded.
const MAX_POLL_GAP_NS: u64 = 200_000_000;
/// Arm A's bodies; X2 needs every one.
const QUIET_BODIES: [u64; 7] = [30000, 34000, 38000, 43000, 49000, 54000, 60000];
/// Least reader rate per arm-B job (GB/s): half of what each block count reached in round 9 (`20261124T223006Z-r9E2`:
/// 2 groups 30, 8 groups 140, 32 groups 550) and half of the about 600 GB/s expected at 512 groups. Below it the
/// reader was starved or time-sliced and the arm is invalid (amendment 2 of the expectations).
const MIN_GBPS: [(u32, f64); 4] = [(2, 15.0), (8, 70.0), (32, 275.0), (512, 300.0)];

#[derive(Debug, Clone, Copy, PartialEq)]
struct Dist {
    n: u64,
    p50: f64,
    p95: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Class {
    Low,
    High,
    Other,
}

fn classify(drain_p50: f64) -> Class {
    if drain_p50 < LOW_MAX {
        Class::Low
    } else if (HIGH.0..=HIGH.1).contains(&drain_p50) {
        Class::High
    } else {
        Class::Other
    }
}

#[derive(Default, Debug)]
struct Run {
    drain: BTreeMap<String, Dist>,
    clock: BTreeMap<String, Dist>,
    bg_gbps: BTreeMap<String, f64>,
    /// Arm D's listing check: (gchain's listing, the poke shader's listing).
    listings: Option<(Listing, Listing)>,
    /// Per job: did the background reader still run when the chain ended (window.txt bg_alive_at_end).
    bg_alive: BTreeMap<String, bool>,
    /// Per job: the most common memory clock (MHz) in mclk.txt, the runner's 20 ms gpu_metrics poll.
    mclk_mode: BTreeMap<String, u64>,
    /// Jobs the thermal guard stopped (RUN/<job>/STOP); their logs are left out.
    stopped: Vec<String>,
    /// vkgame's own `VERDICT ... FAIL` lines, any job. A log with one is left out whole.
    vkg_fail: Vec<String>,
    /// Conditions left out because their sample is outside MIN_N..=PLANNED_N dispatches.
    short: Vec<String>,
}

fn field(line: &str, key: &str) -> Option<f64> {
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
        .and_then(|v| v.parse().ok())
}

fn parse_dist_line(line: &str) -> Option<(String, String, Dist)> {
    let mut it = line.split_whitespace();
    if it.next()? != "DIST" {
        return None;
    }
    let cond = it.next()?.to_string();
    let what = it.next()?.to_string();
    let n = field(line, "n")? as u64;
    Some((
        cond,
        what,
        Dist {
            n,
            // A line with no finite sample has no percentiles; n=0 still reaches the sample check. Any other line
            // without them is cut off and is dropped.
            p50: if n == 0 {
                f64::NAN
            } else {
                field(line, "p50")?
            },
            p95: if n == 0 {
                f64::NAN
            } else {
                field(line, "p95")?
            },
        },
    ))
}

fn parse_log(text: &str, run: &mut Run) {
    let fails: Vec<String> = text
        .lines()
        .filter(|l| l.starts_with("VERDICT ") && l.contains(" FAIL"))
        .map(String::from)
        .collect();
    if !fails.is_empty() {
        run.vkg_fail.extend(fails);
        return;
    }
    for line in text.lines() {
        if let Some((cond, what, d)) = parse_dist_line(line) {
            // Only the drain and clock lines count every dispatch; vkgame's per-list lines have n=200 by design.
            if what != DRAIN && what != CLOCK {
                continue;
            }
            if d.n < MIN_N || d.n > PLANNED_N {
                let tag = format!("{cond}(n={})", d.n);
                if !run.short.contains(&tag) {
                    run.short.push(tag);
                }
                continue;
            }
            match what.as_str() {
                DRAIN => {
                    run.drain.insert(cond, d);
                }
                CLOCK => {
                    run.clock.insert(cond, d);
                }
                _ => {}
            }
        }
    }
}

/// What arm D's check reads from an ACO listing.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Listing {
    /// Vector memory loads, in all and inside a loop (the poke shader's loop must add some).
    vector_loads: usize,
    vec_in_loop: usize,
    /// Loops: a branch back to a label defined above it.
    loops: usize,
    /// Scalar loads of the check buffer's descriptor (binding 1, offset 0x10 in the set), in all, inside a loop, and
    /// after the last loop. Group 0's post-spin load is one of those after the loop, so the poke shader must keep
    /// gchain's counts and add none inside the loop.
    chk_desc: usize,
    chk_in_loop: usize,
    chk_after_loop: usize,
    /// Scalar loads of the poke buffer's descriptor (binding 3, offset 0x30) inside a loop.
    pk_in_loop: usize,
}

/// The offset operand of an `s_load_b128 sdst, sbase, offset [modifiers]` line, comments stripped.
fn desc_offset(line: &str) -> Option<&str> {
    let l = line.split(';').next()?.trim();
    l.strip_prefix("s_load_b128")?
        .split(',')
        .nth(2)?
        .split_whitespace()
        .next()
}

/// Line ranges (label, backward branch) of the listing's loops.
fn loops(lines: &[&str]) -> Vec<(usize, usize)> {
    let mut labels = BTreeMap::new();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.split(';').next().unwrap_or("").trim();
        if let Some(name) = t.strip_suffix(':') {
            labels.insert(name, i);
            continue;
        }
        let mut it = t.split_whitespace();
        if let (Some(op), Some(target)) = (it.next(), it.next()) {
            if op == "s_branch" || op.starts_with("s_cbranch") {
                if let Some(&start) = labels.get(target) {
                    out.push((start, i));
                }
            }
        }
    }
    out
}

fn listing_counts(asm: &str) -> Listing {
    let lines: Vec<&str> = asm.lines().collect();
    let lp = loops(&lines);
    let last_end = lp.iter().map(|r| r.1).max();
    let in_loop = |i: usize| lp.iter().any(|&(a, b)| i >= a && i <= b);
    let mut c = Listing {
        vector_loads: lines
            .iter()
            .map(|l| l.trim_start())
            .filter(|l| l.starts_with("buffer_load") || l.starts_with("global_load"))
            .count(),
        loops: lp.len(),
        vec_in_loop: lines
            .iter()
            .enumerate()
            .filter(|(i, l)| {
                let t = l.trim_start();
                in_loop(*i) && (t.starts_with("buffer_load") || t.starts_with("global_load"))
            })
            .count(),
        chk_desc: 0,
        chk_in_loop: 0,
        chk_after_loop: 0,
        pk_in_loop: 0,
    };
    for (i, l) in lines.iter().enumerate() {
        match desc_offset(l) {
            Some("0x10") => {
                c.chk_desc += 1;
                if in_loop(i) {
                    c.chk_in_loop += 1;
                } else if last_end.is_some_and(|e| i > e) {
                    c.chk_after_loop += 1;
                }
            }
            Some("0x30") if in_loop(i) => c.pk_in_loop += 1,
            _ => {}
        }
    }
    c
}

fn first_listing(dir: &Path, needle: &str) -> Option<String> {
    let mut files: Vec<_> = fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    files.sort();
    files
        .into_iter()
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(needle) && n.ends_with(".s"))
        })
        .and_then(|p| fs::read_to_string(p).ok())
}

/// The most common value in an mclk.txt poll ("<ns> <MHz>" per line).
/// Only samples inside the chain's own window (window.txt) count: start-up of vkgame or the reader is left out.
/// A sample whose clock field is missing, not a number ("none"), 0 or 65535 counts as unreadable. More than
/// MAX_UNREAD of them inside the window, no samples at all, or a hole longer than MAX_POLL_GAP_NS (a poller that
/// died, or a stall) at either end of the window or between two samples leave the clock unknown.
fn mode_of(text: &str, window: (u64, u64)) -> Option<u64> {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    let (mut total, mut unread) = (0usize, 0usize);
    let mut last = window.0;
    for l in text.lines() {
        let mut f = l.split_whitespace();
        let Some(t) = f.next().and_then(|t| t.parse::<u64>().ok()) else {
            continue;
        };
        if !(window.0..=window.1).contains(&t) {
            continue;
        }
        if t.saturating_sub(last) > MAX_POLL_GAP_NS {
            return None;
        }
        last = t;
        total += 1;
        // 0 and 0xffff are gpu_metrics' "not available" values, not clocks.
        match f.next().and_then(|v| v.parse::<u64>().ok()) {
            Some(v) if v > 0 && v < u64::from(u16::MAX) => *counts.entry(v).or_default() += 1,
            _ => unread += 1,
        }
    }
    if total == 0
        || window.1.saturating_sub(last) > MAX_POLL_GAP_NS
        || unread as f64 > MAX_UNREAD * total as f64
    {
        return None;
    }
    counts.into_iter().max_by_key(|&(_, c)| c).map(|(v, _)| v)
}

/// 1 when the analysis found a run-level failure (a short sample, a vkgame FAIL, a thermal stop); 0 otherwise.
/// Verdicts such as X1 FAIL are results and do not change it.
fn exit_code(out: &str) -> u8 {
    let bad = [
        "VERDICT SAMPLE FAIL",
        "VERDICT VKGAME FAIL",
        "VERDICT STOPPED FAIL",
    ];
    u8::from(out.lines().any(|l| bad.iter().any(|b| l.starts_with(b))))
}

fn read_run(dir: &Path) -> Result<Run, String> {
    let mut run = Run::default();
    let mut logs = 0;
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries
        .iter()
        .filter(|p| p.is_dir() && p.join("STOP").exists())
    {
        if let Some(n) = p.file_name().and_then(|n| n.to_str()) {
            run.stopped.push(n.to_string());
        }
    }
    for p in entries {
        let stem = p
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        if run.stopped.contains(&stem) {
            continue;
        }
        if p.extension().and_then(|x| x.to_str()) == Some("log")
            && p.file_name().and_then(|n| n.to_str()) != Some("kern_full.log")
        {
            parse_log(
                &fs::read_to_string(&p).map_err(|e| e.to_string())?,
                &mut run,
            );
            logs += 1;
        }
        if p.is_dir() {
            let job = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            if let Ok(bg) = fs::read_to_string(p.join("bg.out")) {
                if let Some(g) = bg
                    .lines()
                    .filter(|l| l.starts_with("RESULT r9_bgread"))
                    .find_map(|l| field(l, "gbps"))
                {
                    run.bg_gbps.insert(job.clone(), g);
                }
            }
            let w = fs::read_to_string(p.join("window.txt")).unwrap_or_default();
            let key = |k: &str| {
                w.lines()
                    .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
                    .map(str::trim)
            };
            if let Some(v) = key("bg_alive_at_end") {
                run.bg_alive.insert(job.clone(), v == "1");
            }
            let win = key("chain_start_ns")
                .and_then(|a| a.parse().ok())
                .zip(key("chain_end_ns").and_then(|b| b.parse().ok()));
            if let Some(m) = win.and_then(|win| {
                fs::read_to_string(p.join("mclk.txt"))
                    .ok()
                    .and_then(|t| mode_of(&t, win))
            }) {
                run.mclk_mode.insert(job, m);
            }
        }
    }
    if logs == 0 {
        return Err(format!("no job logs in {}", dir.display()));
    }
    let base = first_listing(&dir.join("A/asm"), "gchain").map(|s| listing_counts(&s));
    let poke = first_listing(&dir.join("D/asm"), "poke").map(|s| listing_counts(&s));
    if let (Some(b), Some(p)) = (base, poke) {
        run.listings = Some((b, p));
    }
    Ok(run)
}

fn relabel(run: &mut Run, from: &str, to: &str) -> Result<(), String> {
    let d = *run
        .drain
        .get(from)
        .ok_or_else(|| format!("--relabel: no condition {from}"))?;
    run.drain.insert(to.to_string(), d);
    if let Some(c) = run.clock.get(from).copied() {
        run.clock.insert(to.to_string(), c);
    }
    Ok(())
}

/// Bodies (cycles) of the conditions named <prefix>_<body>, sorted.
fn bodies(run: &Run, prefix: &str) -> Vec<u64> {
    let mut v: Vec<u64> = run
        .drain
        .keys()
        .filter_map(|k| {
            k.strip_prefix(prefix)
                .and_then(|r| r.strip_prefix('_'))
                .and_then(|b| b.parse().ok())
        })
        .collect();
    v.sort_unstable();
    v
}

fn cls(run: &Run, prefix: &str, body: u64) -> Option<Class> {
    run.drain
        .get(&format!("{prefix}_{body}"))
        .map(|d| classify(d.p50))
}

fn body_us(run: &Run, prefix: &str, body: u64) -> Option<f64> {
    run.clock
        .get(&format!("{prefix}_{body}"))
        .filter(|c| c.p50 > 0.0)
        .map(|c| body as f64 / c.p50)
}

/// The verdict lines. Each starts with "VERDICT <id> <PASS|FAIL|NOT-ENOUGH-DATA|...>".
fn verdicts(run: &Run) -> Vec<String> {
    let mut out = Vec::new();
    let q60 = run.drain.get("quiet_60000");
    let q30 = run.drain.get("quiet_30000");
    let x1_pass = matches!((q60, q30), (Some(a), Some(b)) if classify(a.p50) == Class::High && classify(b.p50) == Class::Low);
    out.push(match (q60, q30) {
        (Some(a), Some(b)) => {
            let ok = x1_pass;
            format!("VERDICT X1 {} known answer: body 60,000 drain p50 {:.2} us (want 17-19), body 30,000 {:.2} us (want < 3)", if ok { "PASS" } else { "FAIL" }, a.p50, b.p50)
        }
        _ => "VERDICT X1 NOT-ENOUGH-DATA quiet_60000 or quiet_30000 missing".into(),
    });
    let qb = bodies(run, "quiet");
    let classes: Vec<Class> = qb.iter().filter_map(|&b| cls(run, "quiet", b)).collect();
    let missing_q: Vec<String> = QUIET_BODIES
        .iter()
        .filter(|b| !qb.contains(b))
        .map(u64::to_string)
        .collect();
    if !missing_q.is_empty() {
        out.push(format!(
            "VERDICT X2 NOT-ENOUGH-DATA quiet bodies missing [{}]",
            missing_q.join(" ")
        ));
    } else {
        let all_banded = classes.iter().all(|c| *c != Class::Other);
        let first_high = classes.iter().position(|c| *c == Class::High);
        // A late group already at the shortest body is no step inside the swept range (a contradiction, not a pass).
        let monotone = first_high.is_some_and(|i| {
            i > 0
                && classes[i..].iter().all(|c| *c == Class::High)
                && classes[..i].iter().all(|c| *c == Class::Low)
        });
        let text: Vec<String> = qb
            .iter()
            .zip(&classes)
            .map(|(b, c)| format!("{b}:{c:?}"))
            .collect();
        if all_banded && monotone {
            let i = first_high.unwrap();
            let lo = if i > 0 {
                body_us(run, "quiet", qb[i - 1])
            } else {
                None
            };
            let hi = body_us(run, "quiet", qb[i]);
            let fmt = |x: Option<f64>| x.map_or("?".to_string(), |v| format!("{v:.1}"));
            out.push(format!("VERDICT X2 PASS step: no late group up to {} cycles ({} us), late group from {} cycles ({} us) [{}]", if i > 0 { qb[i - 1].to_string() } else { "-".into() }, fmt(lo), qb[i], fmt(hi), text.join(" ")));
        } else {
            out.push(format!(
                "VERDICT X2 FAIL not a clean step between the bands [{}]",
                text.join(" ")
            ));
        }
    }
    let mclk_a = run.mclk_mode.get("A").copied();
    for blocks in [2, 8, 32, 512] {
        let p = format!("bg{blocks}");
        let job = format!("B{blocks}");
        let b = bodies(run, &p);
        if b.is_empty() {
            out.push(format!(
                "VERDICT X3-{blocks} NOT-ENOUGH-DATA no {p} conditions"
            ));
            continue;
        }
        if !x1_pass {
            out.push(format!(
                "VERDICT X3-{blocks} NOT-INTERPRETED X1 did not pass"
            ));
            continue;
        }
        let want = [30000u64, 43000, 60000];
        let missing: Vec<String> = want
            .iter()
            .filter(|w| !b.contains(w))
            .map(u64::to_string)
            .collect();
        let min = MIN_GBPS
            .iter()
            .find(|(b, _)| *b == blocks)
            .map_or(f64::INFINITY, |m| m.1);
        let gb = run.bg_gbps.get(&job).copied().filter(|g| *g >= min);
        let alive = run.bg_alive.get(&job).copied() == Some(true);
        if !missing.is_empty() || gb.is_none() || !alive {
            out.push(format!(
                "VERDICT X3-{blocks} INVALID bodies missing [{}], reader rate {} (least {min} GB/s), reader alive at chain end {}",
                missing.join(" "),
                run.bg_gbps
                    .get(&job)
                    .map_or("none".into(), |g| format!("{g:.1} GB/s")),
                run.bg_alive.get(&job).map_or("unknown".into(), |a| a.to_string())
            ));
            continue;
        }
        let text: Vec<String> = b
            .iter()
            .map(|&x| {
                format!(
                    "{x}:{:?}({:.2})",
                    cls(run, &p, x).unwrap(),
                    run.drain[&format!("{p}_{x}")].p50
                )
            })
            .collect();
        let gbps = run
            .bg_gbps
            .get(&format!("B{blocks}"))
            .map_or("?".into(), |g| format!("{g:.1}"));
        let gone = b.iter().all(|&x| cls(run, &p, x) == Some(Class::Low));
        // The reader may raise the memory clock as well as keep the path busy. A different clock than arm A's
        // means a vanished late group cannot be put down to traffic alone.
        let mj = run.mclk_mode.get(&job).copied();
        let same_clock = mclk_a.is_some() && mj == mclk_a;
        let word = match (blocks, gone, same_clock) {
            (32 | 512, _, false) => "CONFOUNDED",
            (32 | 512, true, true) => "PASS",
            (32 | 512, false, true) => "FAIL",
            (_, true, _) => "INFO-gone",
            (_, false, _) => "INFO-stays",
        };
        let clk = |m: Option<u64>| m.map_or("?".to_string(), |v| v.to_string());
        out.push(format!(
            "VERDICT X3-{blocks} {word} background {gbps} GB/s, mclk mode {} MHz (arm A {} MHz) [{}]",
            clk(mj),
            clk(mclk_a),
            text.join(" ")
        ));
    }
    let pb = bodies(run, "poke");
    let listing = match run.listings {
        Some((b, p)) => {
            let counts = format!(
                "{} vector loads against {} in gchain ({} in a loop against {}); check-buffer descriptor loads {} against {} ({} in a loop, {} after it, against {} after); poke-buffer descriptor loads in a loop {}",
                p.vector_loads,
                b.vector_loads,
                p.vec_in_loop,
                b.vec_in_loop,
                p.chk_desc,
                b.chk_desc,
                p.chk_in_loop,
                p.chk_after_loop,
                b.chk_after_loop,
                p.pk_in_loop
            );
            let mut why = Vec::new();
            if p.loops == 0 {
                why.push("no loop found");
            }
            if p.vec_in_loop <= b.vec_in_loop {
                why.push("no load added in the loop");
            }
            if p.chk_desc != b.chk_desc {
                why.push("the check buffer's descriptor loads moved");
            }
            if p.chk_in_loop > 0 {
                why.push("the check buffer's descriptor is loaded in the loop");
            }
            if p.chk_after_loop == 0 || p.chk_after_loop != b.chk_after_loop {
                why.push("group 0's post-spin load is not after the loop");
            }
            if p.pk_in_loop == 0 {
                why.push("no load of the poke buffer in the loop");
            }
            if why.is_empty() {
                format!("listing ok ({counts})")
            } else {
                format!("listing VOID ({counts}: {})", why.join(", "))
            }
        }
        None => "listing not found".into(),
    };
    let missing_p: Vec<String> = [43000u64, 60000]
        .iter()
        .filter(|b| !pb.contains(b))
        .map(u64::to_string)
        .collect();
    if !missing_p.is_empty() {
        out.push(format!(
            "VERDICT X4 NOT-ENOUGH-DATA poke bodies missing [{}]",
            missing_p.join(" ")
        ));
    } else if !x1_pass {
        out.push("VERDICT X4 NOT-INTERPRETED X1 did not pass".into());
    } else {
        // A poke body informs only if the same body without pokes showed a late group, and it is at least as long, in
        // time, as the shortest quiet body that did: a shorter one has no late group to lose, pokes or not. Shortest
        // in time, not in cycles: the core clock can change across the sweep (1890 to 3220 MHz between 38,000 and
        // 43,000 in the first run). The 1 % tolerance keeps clock jitter between jobs (3213 to 3224 MHz in jobs A, B2,
        // B8 and B32 of the first run) from deciding it when both are the same body in cycles.
        let late_us = qb
            .iter()
            .filter(|&&b| cls(run, "quiet", b) == Some(Class::High))
            .filter_map(|&b| body_us(run, "quiet", b))
            .reduce(f64::min);
        let informs: Vec<u64> = pb
            .iter()
            .copied()
            .filter(|&x| cls(run, "quiet", x) == Some(Class::High))
            .filter(|&x| matches!((body_us(run, "poke", x), late_us), (Some(u), Some(t)) if u >= TIME_TOLERANCE * t))
            .collect();
        let fmt = |x: Option<f64>| x.map_or("?".to_string(), |v| format!("{v:.1}"));
        let text: Vec<String> = pb
            .iter()
            .map(|&x| {
                format!(
                    "{x}:{:.2}({} us)",
                    run.drain[&format!("poke_{x}")].p50,
                    fmt(body_us(run, "poke", x))
                )
            })
            .collect();
        let md = run.mclk_mode.get("D").copied();
        let same_clock = mclk_a.is_some() && md == mclk_a;
        let word = if !listing.starts_with("listing ok") {
            "VOID"
        } else if !same_clock {
            "CONFOUNDED"
        } else if informs.is_empty() {
            "NOT-ENOUGH-DATA"
        } else if informs
            .iter()
            .all(|&x| cls(run, "poke", x) == Some(Class::Low))
        {
            "INFO-gone"
        } else {
            "INFO-stays"
        };
        let clk = |m: Option<u64>| m.map_or("?".to_string(), |v| v.to_string());
        let inf: Vec<String> = informs.iter().map(u64::to_string).collect();
        out.push(format!(
            "VERDICT X4 {word} mclk mode {} MHz (arm A {} MHz), late group from {} us, informing [{}] [{}] {listing}",
            clk(md),
            clk(mclk_a),
            fmt(late_us),
            inf.join(" "),
            text.join(" ")
        ));
    }
    out.push(if run.stopped.is_empty() {
        "VERDICT STOPPED none".into()
    } else {
        format!(
            "VERDICT STOPPED FAIL thermal stop in {} (left out)",
            run.stopped.join(" ")
        )
    });
    out.push(if run.short.is_empty() {
        "VERDICT SAMPLE PASS every condition has the planned n".into()
    } else {
        format!(
            "VERDICT SAMPLE FAIL left out, short sample: {}",
            run.short.join(" ")
        )
    });
    out.push(if run.vkg_fail.is_empty() {
        "VERDICT VKGAME PASS no vkgame FAIL lines".into()
    } else {
        format!(
            "VERDICT VKGAME FAIL (those logs left out) {} line(s): {}",
            run.vkg_fail.len(),
            run.vkg_fail.join(" | ")
        )
    });
    out
}

fn table(run: &Run) -> String {
    let mut s = String::from("| condition | drain p50 us | drain p95 us | n | clock p50 MHz | body us | class |\n|---|---:|---:|---:|---:|---:|---|\n");
    for (k, d) in &run.drain {
        let c = run.clock.get(k);
        let body: Option<u64> = k.rsplit_once('_').and_then(|(_, b)| b.parse().ok());
        let us = match (body, c) {
            (Some(b), Some(c)) if c.p50 > 0.0 => format!("{:.1}", b as f64 / c.p50),
            _ => "-".into(),
        };
        s += &format!(
            "| {k} | {:.2} | {:.2} | {} | {} | {us} | {:?} |\n",
            d.p50,
            d.p95,
            d.n,
            c.map_or("-".into(), |c| format!("{:.0}", c.p50)),
            classify(d.p50)
        );
    }
    s
}

fn analyse(dir: &Path, rel: Option<(&str, &str)>) -> Result<String, String> {
    let mut run = read_run(dir)?;
    if let Some((f, t)) = rel {
        relabel(&mut run, f, t)?;
    }
    let mut s = table(&run);
    for (job, g) in &run.bg_gbps {
        s += &format!("background {job}: {g:.1} GB/s\n");
    }
    for v in verdicts(&run) {
        s += &v;
        s.push('\n');
    }
    Ok(s)
}

fn dist_line(cond: &str, what: &str, p50: f64) -> String {
    format!(
        "DIST {cond} {what} n=4000 min={:.3} p50={p50:.3} p95={:.3} p99={:.3} max={:.3} max_at=3\n",
        p50 * 0.9,
        p50 * 1.05,
        p50 * 1.1,
        p50 * 1.2
    )
}

/// Listings reduced to what arm D's check reads: the spin loop, the poke loads in it and group 0's post-spin load.
const GCHAIN_ASM: &str = "  s_load_b128 s[0:3], s[0:1], 0x0\nBB20:\n  s_sleep 1\n  s_cbranch_vccnz BB20 ; bfa4\n  s_load_b128 s[4:7], s[0:1], 0x10 ; f4004501\n  global_store_b32 v0, v1, s[4:5]\n";
const POKE_ASM: &str = "  s_load_b128 s[0:3], s[0:1], 0x0\nBB20:\n  s_load_b128 s[8:11], s[0:1], 0x30\n  buffer_load_b32 v2, v3, s[8:11], null offen\n  s_branch BB20\n  s_load_b128 s[4:7], s[0:1], 0x10\n  global_store_b32 v0, v1, s[4:5]\n";

/// Every file under `dir`, for copying a synthetic run.
fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

fn selftest() -> u8 {
    let mut fails = 0;
    let mut check = |ok: bool, what: &str| {
        println!("{} {what}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            fails += 1;
        }
    };
    let root = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| Path::new(".").to_path_buf())
        .join(format!("a4_drain_selftest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mk = |name: &str, drains: &[(&str, f64)]| {
        let dir = root.join(name);
        fs::create_dir_all(dir.join("A/asm")).unwrap();
        fs::create_dir_all(dir.join("D/asm")).unwrap();
        fs::create_dir_all(dir.join("B512")).unwrap();
        let mut log = String::from("COND ignored line\nDIST quiet_1 first_gap_us(k0_to_k1) n=0\n");
        for (c, p50) in drains {
            log += &dist_line(c, DRAIN, *p50);
            log += &dist_line(c, CLOCK, 1800.0);
        }
        fs::write(dir.join("A.log"), log).unwrap();
        fs::write(dir.join("B512/bg.out"), "RESULT r9_bgread blocks=512 MiB=1024 iters=2048 launches=90 seconds=1.00 gbps=612.5 hotspot_C=60\n").unwrap();
        fs::write(
            dir.join("B512/window.txt"),
            "chain_start_ns=1\nchain_end_ns=3\nbg_alive_at_end=1\n",
        )
        .unwrap();
        fs::write(
            dir.join("A/window.txt"),
            "chain_start_ns=1\nchain_end_ns=3\n",
        )
        .unwrap();
        // Arm A and B512 at the same clock (mode 96 MHz, one 456 sample each) unless a test changes it.
        fs::write(dir.join("A/mclk.txt"), "1 96\n2 96\n3 456\n").unwrap();
        fs::write(dir.join("B512/mclk.txt"), "1 456\n2 96\n3 96\n").unwrap();
        fs::write(
            dir.join("D/window.txt"),
            "chain_start_ns=1\nchain_end_ns=3\n",
        )
        .unwrap();
        fs::write(dir.join("D/mclk.txt"), "1 96\n2 96\n3 96\n").unwrap();
        fs::write(dir.join("A/asm/gchain_l64.s"), GCHAIN_ASM).unwrap();
        fs::write(dir.join("D/asm/gchain_poke_l64.s"), POKE_ASM).unwrap();
        dir
    };
    // Hand-worked case: the step sits between 38,000 and 43,000 cycles; at 1800 MHz that is 21.1 and 23.9 us.
    let good = mk(
        "good",
        &[
            ("quiet_30000", 1.2),
            ("quiet_34000", 1.1),
            ("quiet_38000", 1.3),
            ("quiet_43000", 18.0),
            ("quiet_49000", 17.9),
            ("quiet_54000", 18.1),
            ("quiet_60000", 18.0),
            ("bg512_30000", 1.0),
            ("bg512_43000", 1.2),
            ("bg512_60000", 1.1),
            ("poke_43000", 1.0),
            ("poke_60000", 1.4),
        ],
    );
    let out = analyse(&good, None).unwrap();
    check(
        out.contains("VERDICT X1 PASS"),
        "X1 passes on the known answer",
    );
    check(out.contains("VERDICT X2 PASS step: no late group up to 38000 cycles (21.1 us), late group from 43000 cycles (23.9 us)"), "X2 finds the step and converts it to us");
    check(
        out.contains("VERDICT X3-512 PASS background 612.5 GB/s, mclk mode 96 MHz (arm A 96 MHz)"),
        "X3 512 groups: late group gone, reader rate and clocks read",
    );
    check(
        out.contains("VERDICT STOPPED none") && out.contains("VERDICT VKGAME PASS"),
        "a clean run reports no stops and no vkgame FAIL lines",
    );
    check(
        out.contains("VERDICT X3-32 NOT-ENOUGH-DATA"),
        "a missing arm says so instead of passing",
    );
    check(
        out.contains("VERDICT X4 INFO-gone mclk mode 96 MHz (arm A 96 MHz), late group from 23.9 us, informing [43000 60000]")
            && out.contains("listing ok (1 vector loads against 0 in gchain (1 in a loop against 0); check-buffer descriptor loads 1 against 1 (0 in a loop, 1 after it, against 1 after); poke-buffer descriptor loads in a loop 1)"),
        "X4 reads the outcome, the clocks and the listing",
    );
    // X4's clock rules, each on a copy of the good run.
    let x4 = |name: &str, edit: &dyn Fn(&Path)| {
        let d = root.join(name);
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        for e in walk(&good) {
            let to = d.join(e.strip_prefix(&good).unwrap());
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            fs::copy(&e, &to).unwrap();
        }
        edit(&d);
        analyse(&d, None).unwrap()
    };
    let o = x4("x4_mclk", &|d| {
        fs::write(d.join("D/mclk.txt"), "1 1408\n2 1408\n3 96\n").unwrap()
    });
    check(
        o.contains("VERDICT X4 CONFOUNDED mclk mode 1408 MHz (arm A 96 MHz)"),
        "arm D at another memory clock than arm A is confounded",
    );
    let o = x4("x4_fast", &|d| {
        let mut l = fs::read_to_string(d.join("A.log")).unwrap();
        l += &dist_line("poke_43000", CLOCK, 3600.0);
        l += &dist_line("poke_60000", CLOCK, 3600.0);
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("VERDICT X4 NOT-ENOUGH-DATA mclk mode 96 MHz (arm A 96 MHz), late group from 23.9 us, informing []"),
        "poke bodies shorter in time than the first late quiet body (core clock 3600 MHz) do not inform",
    );
    let o = x4("x4_one_short", &|d| {
        let mut l = fs::read_to_string(d.join("A.log")).unwrap();
        l += &dist_line("poke_43000", CLOCK, 3600.0);
        l += &dist_line("poke_60000", DRAIN, 18.0);
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("VERDICT X4 INFO-stays") && o.contains("informing [60000]"),
        "only the poke body long enough in time decides (60,000 stays, 43,000 at 3600 MHz left out)",
    );
    let o = x4("x4_no60", &|d| {
        let l = fs::read_to_string(d.join("A.log")).unwrap();
        let l: String = l
            .lines()
            .filter(|x| !x.contains("poke_60000"))
            .map(|x| format!("{x}\n"))
            .collect();
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("VERDICT X4 NOT-ENOUGH-DATA poke bodies missing [60000]"),
        "a missing poke body gives no X4 reading",
    );
    let o = x4("x4_no43", &|d| {
        let l = fs::read_to_string(d.join("A.log")).unwrap();
        let l: String = l
            .lines()
            .filter(|x| !x.contains("poke_43000"))
            .map(|x| format!("{x}\n"))
            .collect();
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("VERDICT X4 NOT-ENOUGH-DATA poke bodies missing [43000]"),
        "both poke bodies are required",
    );
    // First late quiet body at 60,000 and every clock near 3220 MHz: poke_60000 is the same body, so the time test
    // must not turn on 1 MHz of jitter, and must still refuse a much faster poke clock.
    let late60 = |name: &str, poke_mhz: f64, poke60: f64| {
        x4(name, &|d| {
            let mut l = String::new();
            for (c, p50) in [
                ("quiet_30000", 1.0),
                ("quiet_34000", 1.0),
                ("quiet_38000", 1.0),
                ("quiet_43000", 1.0),
                ("quiet_49000", 1.0),
                ("quiet_54000", 1.0),
                ("quiet_60000", 18.0),
                ("bg512_30000", 1.0),
                ("bg512_43000", 1.2),
                ("bg512_60000", 1.1),
            ] {
                l += &dist_line(c, DRAIN, p50);
                l += &dist_line(c, CLOCK, 3220.0);
            }
            for (c, p50) in [("poke_43000", 1.0), ("poke_60000", poke60)] {
                l += &dist_line(c, DRAIN, p50);
                l += &dist_line(c, CLOCK, poke_mhz);
            }
            fs::write(d.join("A.log"), l).unwrap();
        })
    };
    // The clock jumps inside the sweep: 38,000 is late at 1890 MHz (20.1 us), 60,000 late at 3224 MHz (18.6 us). The
    // threshold is the shorter time, so poke_60000 at 3224 MHz informs.
    let o = x4("x4_jump", &|d| {
        let mut l = String::new();
        for (c, p50, mhz) in [
            ("quiet_30000", 1.0, 1890.0),
            ("quiet_34000", 1.0, 1890.0),
            ("quiet_38000", 18.0, 1890.0),
            ("quiet_43000", 1.0, 3220.0),
            ("quiet_49000", 1.0, 3220.0),
            ("quiet_54000", 1.0, 3223.0),
            ("quiet_60000", 18.0, 3224.0),
            ("poke_43000", 1.0, 3224.0),
            ("poke_60000", 1.0, 3224.0),
        ] {
            l += &dist_line(c, DRAIN, p50);
            l += &dist_line(c, CLOCK, mhz);
        }
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("late group from 18.6 us, informing [60000]"),
        "a clock jump in the sweep: the threshold is the shortest late body in time",
    );
    // A sweep that is not a step (38,000 late, 43,000 to 54,000 not, 60,000 late): poke_43000 does not inform, since
    // quiet_43000 had no late group to lose.
    let o = x4("x4_nonmono", &|d| {
        let mut l = String::new();
        for (c, p50) in [
            ("quiet_30000", 1.0),
            ("quiet_34000", 1.0),
            ("quiet_38000", 18.0),
            ("quiet_43000", 1.0),
            ("quiet_49000", 1.0),
            ("quiet_54000", 1.0),
            ("quiet_60000", 18.0),
            ("poke_43000", 1.0),
            ("poke_60000", 1.0),
        ] {
            l += &dist_line(c, DRAIN, p50);
            l += &dist_line(c, CLOCK, 3220.0);
        }
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("informing [60000]"),
        "a poke body informs only where the quiet body of the same length showed a late group",
    );
    let o = late60("x4_jitter", 3221.0, 1.0);
    check(
        o.contains("VERDICT X4 INFO-gone") && o.contains("informing [60000]"),
        "poke clock 1 MHz above the quiet clock: 60,000 still informs",
    );
    let o = late60("x4_jitter_stays", 3221.0, 18.0);
    check(
        o.contains("VERDICT X4 INFO-stays") && o.contains("informing [60000]"),
        "the same, with the late group still there: INFO-stays",
    );
    // Just outside the tolerance: 3260 MHz against 3220 is 1.2 % shorter in time.
    let o = late60("x4_edge60", 3260.0, 1.0);
    check(
        o.contains("VERDICT X4 NOT-ENOUGH-DATA") && o.contains("informing []"),
        "poke clock 3260 MHz against 3220: just outside the 1 % tolerance, 60,000 does not inform",
    );
    let o = late60("x4_fast60", 3600.0, 1.0);
    check(
        o.contains("VERDICT X4 NOT-ENOUGH-DATA") && o.contains("informing []"),
        "poke clock 3600 MHz against 3220: 60,000 is too short in time",
    );
    // Informing bodies that disagree: not gone.
    let o = x4("x4_mixed", &|d| {
        let mut l = fs::read_to_string(d.join("A.log")).unwrap();
        l += &dist_line("poke_60000", DRAIN, 18.0);
        fs::write(d.join("A.log"), l).unwrap();
    });
    check(
        o.contains("VERDICT X4 INFO-stays") && o.contains("informing [43000 60000]"),
        "43,000 gone and 60,000 late: INFO-stays",
    );
    // Neither memory clock known: not the same clock.
    let o = x4("x4_noclk", &|d| {
        fs::remove_file(d.join("A/mclk.txt")).unwrap();
        fs::remove_file(d.join("D/mclk.txt")).unwrap();
    });
    check(
        o.contains("VERDICT X4 CONFOUNDED mclk mode ? MHz (arm A ? MHz)"),
        "both memory clocks unknown is confounded",
    );
    // The analysis break: the 30,000 cell relabelled as 60,000 must fail X1.
    let brk = analyse(&good, Some(("quiet_30000", "quiet_60000"))).unwrap();
    check(
        brk.contains("VERDICT X1 FAIL"),
        "break: relabelled 30,000 cell fails X1",
    );
    check(
        brk.contains("VERDICT X3-512 NOT-INTERPRETED")
            && brk.contains("VERDICT X4 NOT-INTERPRETED"),
        "arms B and D are not interpreted when X1 fails",
    );
    // The reader raised the memory clock: a vanished late group cannot be put down to traffic.
    fs::write(good.join("B512/mclk.txt"), "1 1258\n2 1258\n3 96\n").unwrap();
    check(
        analyse(&good, None).unwrap().contains(
            "VERDICT X3-512 CONFOUNDED background 612.5 GB/s, mclk mode 1258 MHz (arm A 96 MHz)",
        ),
        "X3 at a different memory clock than arm A is confounded, not a pass",
    );
    fs::write(good.join("B512/mclk.txt"), "1 96\n").unwrap();
    // The reader died before the chain ended.
    fs::write(good.join("B512/window.txt"), "bg_alive_at_end=0\n").unwrap();
    check(
        analyse(&good, None).unwrap().contains("VERDICT X3-512 INVALID bodies missing [], reader rate 612.5 GB/s (least 300 GB/s), reader alive at chain end false"),
        "X3 is invalid when the reader was not running at the chain's end",
    );
    fs::write(good.join("B512/window.txt"), "bg_alive_at_end=1\n").unwrap();
    fs::write(good.join("B512/bg.out"), "reader crashed\n").unwrap();
    check(
        analyse(&good, None)
            .unwrap()
            .contains("VERDICT X3-512 INVALID bodies missing [], reader rate none"),
        "X3 is invalid without a reader rate",
    );
    // A thermally stopped job is left out and reported; a vkgame FAIL line is reported.
    fs::create_dir_all(good.join("D")).unwrap();
    fs::write(good.join("D/STOP"), "hotspot 96 C\n").unwrap();
    fs::write(
        good.join("D.log"),
        dist_line("stopcheck_60000", DRAIN, 1.0)
            + "VERDICT vkgame stopcheck_60000: FAIL wrong sum\n",
    )
    .unwrap();
    let out = analyse(&good, None).unwrap();
    check(
        out.contains("VERDICT STOPPED FAIL thermal stop in D") && !out.contains("stopcheck_60000"),
        "a stopped job's log is left out and the stop reported",
    );
    fs::remove_file(good.join("D/STOP")).unwrap();
    let out = analyse(&good, None).unwrap();
    check(
        out.contains(
            "VERDICT VKGAME FAIL (those logs left out) 1 line(s): VERDICT vkgame stopcheck_60000: FAIL wrong sum",
        ) && !out.contains("| stopcheck_60000 |"),
        "a vkgame FAIL line is reported and its log left out of the table",
    );
    // A ramp instead of a step, and a late group that does not go away under load.
    let ramp = mk(
        "ramp",
        &[
            ("quiet_30000", 1.0),
            ("quiet_34000", 1.0),
            ("quiet_38000", 1.0),
            ("quiet_43000", 9.0),
            ("quiet_49000", 18.0),
            ("quiet_54000", 18.0),
            ("quiet_60000", 18.0),
            ("bg512_30000", 1.1),
            ("bg512_43000", 17.8),
            ("bg512_60000", 18.2),
        ],
    );
    let out = analyse(&ramp, None).unwrap();
    check(
        out.contains("VERDICT X2 FAIL"),
        "a 9 us middle value is not a clean step",
    );
    check(
        out.contains("VERDICT X3-512 FAIL"),
        "a late group under 512 groups fails X3",
    );
    // A late group already at the shortest body: no step inside the range.
    let early = mk(
        "early",
        &[
            ("quiet_30000", 18.0),
            ("quiet_34000", 18.0),
            ("quiet_38000", 18.0),
            ("quiet_43000", 18.0),
            ("quiet_49000", 18.0),
            ("quiet_54000", 18.0),
            ("quiet_60000", 18.0),
        ],
    );
    check(
        analyse(&early, None).unwrap().contains("VERDICT X2 FAIL"),
        "a late group at 30,000 cycles is no step and fails X2",
    );
    // Review round 2: windowed clock, full samples, all bodies, least reader rate.
    let w = mk(
        "window",
        &[
            ("quiet_30000", 1.0),
            ("quiet_34000", 1.0),
            ("quiet_38000", 1.0),
            ("quiet_43000", 18.0),
            ("quiet_54000", 18.0),
            ("quiet_60000", 18.0),
            ("bg512_30000", 1.0),
            ("bg512_43000", 1.0),
            ("bg512_60000", 1.0),
        ],
    );
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X2 NOT-ENOUGH-DATA quiet bodies missing [49000]"),
        "X2 needs every planned quiet body",
    );
    // Start-up samples at 1258 outside the chain window must not count; inside it the clock is 96, as in arm A.
    fs::write(
        w.join("B512/mclk.txt"),
        "0 1258\n1 96\n2 96\n9 1258\n9 1258\n9 1258\n",
    )
    .unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 PASS background 612.5 GB/s, mclk mode 96 MHz (arm A 96 MHz)"),
        "the clock mode counts only samples inside the chain window",
    );
    fs::write(
        w.join("A/window.txt"),
        "chain_start_ns=100\nchain_end_ns=200\n",
    )
    .unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "no clock samples inside arm A's window: confounded, not a pass",
    );
    fs::write(w.join("A/window.txt"), "chain_start_ns=1\nchain_end_ns=3\n").unwrap();
    fs::write(
        w.join("B512/bg.out"),
        "RESULT r9_bgread blocks=512 gbps=5.0\n",
    )
    .unwrap();
    check(
        analyse(&w, None).unwrap().contains(
            "VERDICT X3-512 INVALID bodies missing [], reader rate 5.0 GB/s (least 300 GB/s)",
        ),
        "a starved reader makes X3 invalid",
    );
    let mut log = fs::read_to_string(w.join("A.log")).unwrap();
    log += &dist_line("quiet_49000", DRAIN, 18.0).replace("n=4000", "n=37");
    fs::write(w.join("A.log"), log).unwrap();
    let out = analyse(&w, None).unwrap();
    check(
        out.contains("VERDICT SAMPLE FAIL left out, short sample: quiet_49000(n=37)")
            && out.contains("quiet bodies missing [49000]"),
        "a short sample is left out and reported",
    );
    check(exit_code(&out) == 1, "a short sample makes analyse exit 1");
    // One line exactly as vkgame's dist() prints it (vkgame.c), with a full sample: parsed and kept.
    let real = "DIST quiet_49000 drain_us(last_exit_minus_first_exit) n=4000 min=16.912 p50=17.951 p95=18.214 p99=18.390 max=19.022 max_at=1733\n";
    let mut log: String = fs::read_to_string(w.join("A.log"))
        .unwrap()
        .lines()
        .filter(|l| !l.contains("n=37"))
        .map(|l| format!("{l}\n"))
        .collect();
    log += real;
    log += &dist_line("quiet_49000", CLOCK, 1800.0);
    fs::write(w.join("A.log"), log).unwrap();
    let out = analyse(&w, None).unwrap();
    check(
        out.contains("| quiet_49000 | 17.95 | 18.21 | 4000 |")
            && out.contains("VERDICT SAMPLE PASS")
            && out.contains("VERDICT X2 PASS")
            && exit_code(&out) == 0,
        "a real vkgame DIST line with n=4000 is kept; X2 then has all seven bodies",
    );
    // 3,799 of 4,000 is below the 95 % floor.
    let mut log = fs::read_to_string(w.join("A.log")).unwrap();
    log = log.replace(real, &real.replace("n=4000", "n=3799"));
    fs::write(w.join("A.log"), log).unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("short sample: quiet_49000(n=3799)"),
        "3,799 samples is below the floor",
    );
    // Review round 4: a drain line with no finite sample is short, not silently missing. vkgame prints it bare, with
    // no percentiles (vkgame.c, dist()).
    let bare = format!("DIST quiet_49000 {DRAIN} n=0\n");
    let mut log = fs::read_to_string(w.join("A.log")).unwrap();
    log = log.replace(&real.replace("n=4000", "n=3799"), &bare);
    fs::write(w.join("A.log"), log).unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("short sample: quiet_49000(n=0)"),
        "a drain line with n=0 is reported as a short sample",
    );
    // The rest of a full vkgame block for one condition (vkgame_chain.c): the per-list lines count lists (n=200) and
    // the gap lines n-1 per list (3,800). Only drain and clock lines are held to 4,000; the block is a healthy run.
    let mut log = fs::read_to_string(w.join("A.log")).unwrap();
    log = log.replace(&bare, real);
    for (what, n) in [
        ("dispatch_dur_us(first_entry_to_last_exit)", 4000),
        ("gap_to_next_us(next_first_entry_minus_last_exit)", 3800),
        ("start_spread_us(last_entry_minus_first_entry)", 4000),
        ("ts_top_to_bottom_us", 4000),
        ("ts_bottom_to_next_top_us", 3800),
        ("top_ts_to_first_entry_us", 4000),
        ("last_exit_to_bottom_ts_us", 4000),
        ("group_cycles(entry_to_exit)", 4000),
        ("list_ts_per_dispatch_us", 200),
        ("list_first_entry_to_last_exit_us", 200),
        ("list_wall_submit_to_fence_us", 200),
        ("submit_to_first_entry_us(calibrated)", 200),
        ("submit_to_list_top_ts_us(calibrated)", 200),
        ("first_dispatch_dur_us", 200),
        ("first_gap_us(k0_to_k1)", 200),
        ("first_dispatch_clock_MHz", 200),
    ] {
        log += &format!("DIST quiet_49000 {what} n={n} min=1.000 p50=2.000 p95=3.000 p99=3.500 max=4.000 max_at=7\n");
    }
    fs::write(w.join("A.log"), log).unwrap();
    let out = analyse(&w, None).unwrap();
    check(
        out.contains("VERDICT SAMPLE PASS") && exit_code(&out) == 0,
        "a full vkgame block, with its n=200 per-list and n=3800 gap lines, passes the sample check",
    );
    // A hole in the clock poll (a poller that died, then the clock moved unrecorded) leaves the clock unknown, at the
    // end of the window and in its middle.
    fs::write(
        w.join("B512/bg.out"),
        "RESULT r9_bgread blocks=512 gbps=612.5\n",
    )
    .unwrap();
    fs::write(
        w.join("A/window.txt"),
        "chain_start_ns=0\nchain_end_ns=1000000000\n",
    )
    .unwrap();
    fs::write(
        w.join("B512/window.txt"),
        "chain_start_ns=0\nchain_end_ns=1000000000\nbg_alive_at_end=1\n",
    )
    .unwrap();
    let poll = |from: u64, to: u64| -> String {
        (from..to)
            .step_by(20_000_000)
            .map(|t| format!("{t} 96\n"))
            .collect()
    };
    fs::write(w.join("A/mclk.txt"), poll(0, 1_000_000_001)).unwrap();
    fs::write(w.join("B512/mclk.txt"), poll(0, 1_000_000_001)).unwrap();
    check(
        analyse(&w, None).unwrap().contains("VERDICT X3-512 PASS"),
        "a full 20 ms poll over the window gives a clock (control for the hole checks)",
    );
    fs::write(w.join("B512/mclk.txt"), poll(0, 300_000_000)).unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "a poll that stops 700 ms before the chain ends leaves the clock unknown",
    );
    fs::write(
        w.join("B512/mclk.txt"),
        poll(0, 300_000_000) + &poll(700_000_000, 1_000_000_001),
    )
    .unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "a 400 ms hole inside the window leaves the clock unknown",
    );
    fs::write(w.join("B512/mclk.txt"), poll(500_000_000, 1_000_000_001)).unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "a poll that starts 500 ms after the chain does leaves the clock unknown",
    );
    fs::write(w.join("B512/mclk.txt"), poll(0, 1_000_000_001)).unwrap();
    // A drain line cut off after "p50=1" (an 18 us value) must not be read as a 1 us drain (review round 5).
    let good = fs::read_to_string(w.join("A.log")).unwrap();
    let cut = good.replace(
        &dist_line("bg512_60000", DRAIN, 1.0),
        "DIST bg512_60000 drain_us(last_exit_minus_first_exit) n=4000 min=16.912 p50=1\n",
    );
    assert_ne!(
        cut, good,
        "selftest setup: the bg512_60000 drain line was not found"
    );
    fs::write(w.join("A.log"), &cut).unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 INVALID bodies missing [60000]"),
        "a cut-off drain line is dropped, not read",
    );
    fs::write(w.join("A.log"), good).unwrap();
    fs::write(w.join("A/window.txt"), "chain_start_ns=1\nchain_end_ns=3\n").unwrap();
    fs::write(
        w.join("B512/window.txt"),
        "chain_start_ns=1\nchain_end_ns=3\nbg_alive_at_end=1\n",
    )
    .unwrap();
    // gpu_metrics' "not available" values in both arms must not make the clocks look equal (review round 4, Neon).
    fs::write(w.join("A/mclk.txt"), "1 65535\n2 65535\n3 65535\n").unwrap();
    fs::write(w.join("B512/mclk.txt"), "1 65535\n2 65535\n3 65535\n").unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "65535 (not available) in both arms is an unknown clock, not a match",
    );
    fs::write(w.join("A/mclk.txt"), "1 0\n2 0\n3 0\n").unwrap();
    fs::write(w.join("B512/mclk.txt"), "1 0\n2 0\n3 0\n").unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "0 (not available) in both arms is an unknown clock, not a match",
    );
    fs::write(w.join("A/mclk.txt"), "1 96\n2 96\n3 456\n").unwrap();
    // Unreadable clock samples (the poller writes "none"): over 10 % of the window leaves the clock unknown.
    fs::write(
        w.join("B512/bg.out"),
        "RESULT r9_bgread blocks=512 gbps=612.5\n",
    )
    .unwrap();
    fs::write(w.join("B512/mclk.txt"), "1 96\n2 none\n3 96\n").unwrap();
    check(
        analyse(&w, None)
            .unwrap()
            .contains("VERDICT X3-512 CONFOUNDED"),
        "a third of the clock samples unreadable: the clock is unknown, X3 confounded",
    );
    // The least rate at 32 groups (275 GB/s): 140 GB/s, an 8-group rate, is invalid there.
    for (b, x) in [(30000, 1.0), (43000, 1.0), (60000, 1.0)] {
        let mut l = fs::read_to_string(w.join("A.log")).unwrap();
        l += &dist_line(&format!("bg32_{b}"), DRAIN, x);
        fs::write(w.join("A.log"), l).unwrap();
    }
    fs::create_dir_all(w.join("B32")).unwrap();
    fs::write(
        w.join("B32/bg.out"),
        "RESULT r9_bgread blocks=32 gbps=140.0\n",
    )
    .unwrap();
    fs::write(
        w.join("B32/window.txt"),
        "chain_start_ns=1\nchain_end_ns=3\nbg_alive_at_end=1\n",
    )
    .unwrap();
    check(
        analyse(&w, None).unwrap().contains(
            "VERDICT X3-32 INVALID bodies missing [], reader rate 140.0 GB/s (least 275 GB/s)",
        ),
        "a 32-group reader at 140 GB/s is invalid",
    );
    // A listing without the added load voids arm D.
    let void = mk(
        "void",
        &[
            ("quiet_30000", 1.0),
            ("quiet_60000", 18.0),
            ("poke_43000", 1.0),
            ("poke_60000", 1.0),
        ],
    );
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM.replace("  buffer_load_b32 v2, v3, s[8:11], null offen\n", ""),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID")
            && out.contains("poke-buffer descriptor loads in a loop 1: no load added in the loop)"),
        "arm D without a vector load is void",
    );
    // The first poke shader read the check buffer in its loop: an extra load of its descriptor and none of the poke
    // buffer's (the listing compiled from it, reduced to its loads). That voids arm D.
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM
            .replace("0x30", "0x10")
            .replace("s[8:11]", "s[4:7]"),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID")
            && out.contains("the check buffer's descriptor loads moved, the check buffer's descriptor is loaded in the loop, no load of the poke buffer in the loop"),
        "arm D whose loop loads the check buffer's descriptor is void",
    );
    // Group 0's post-spin load moved into the loop: the count stays 1, its place does not.
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM
            .replace("  s_load_b128 s[4:7], s[0:1], 0x10\n", "")
            .replace(
                "  s_branch BB20\n",
                "  s_load_b128 s[4:7], s[0:1], 0x10\n  s_branch BB20\n",
            ),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID")
            && out.contains("the check buffer's descriptor is loaded in the loop, group 0's post-spin load is not after the loop"),
        "arm D whose post-spin load sits in the loop is void although the count matches",
    );
    // An empty gchain listing gives nothing to compare with.
    fs::write(void.join("D/asm/gchain_poke_l64.s"), POKE_ASM).unwrap();
    fs::write(void.join("A/asm/gchain_l64.s"), "").unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID")
            && out.contains("the check buffer's descriptor loads moved"),
        "an empty gchain listing voids arm D",
    );
    // No loop in the poke listing.
    fs::write(void.join("A/asm/gchain_l64.s"), GCHAIN_ASM).unwrap();
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM.replace("  s_branch BB20\n", ""),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID") && out.contains("no loop found"),
        "a poke listing without a loop is void",
    );
    // Trailing modifiers on the scalar loads are read through.
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM
            .replace(", 0x30\n", ", 0x30 scope:SCOPE_SYS\n")
            .replace(", 0x10\n", ", 0x10 glc\n"),
    )
    .unwrap();
    check(
        analyse(&void, None).unwrap().contains("listing ok"),
        "trailing modifiers after the offset still count",
    );
    // The poke buffer's descriptor loaded before the loop instead of in it.
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM
            .replace("  s_load_b128 s[8:11], s[0:1], 0x30\n", "")
            .replace("BB20:\n", "  s_load_b128 s[8:11], s[0:1], 0x30\nBB20:\n"),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID") && out.contains("no load of the poke buffer in the loop"),
        "a poke-buffer descriptor load outside the loop does not count",
    );
    // A global_load in the loop counts like a buffer_load.
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM.replace(
            "buffer_load_b32 v2, v3, s[8:11], null offen",
            "global_load_b32 v2, v3, s[8:9]",
        ),
    )
    .unwrap();
    check(
        analyse(&void, None).unwrap().contains("listing ok"),
        "a global_load in the loop counts as the added load",
    );
    // The poke's vector load after the loop instead of in it.
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        POKE_ASM
            .replace("  buffer_load_b32 v2, v3, s[8:11], null offen\n", "")
            .replace(
                "  global_store_b32",
                "  buffer_load_b32 v2, v3, s[8:11], null offen\n  global_store_b32",
            ),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID") && out.contains("no load added in the loop"),
        "a poke vector load outside the loop does not count",
    );
    // Neither listing has a check-buffer load after its loop: nothing shows group 0's post-spin load.
    let before = |asm: &str| {
        asm.replace("  s_load_b128 s[4:7], s[0:1], 0x10 ; f4004501\n", "")
            .replace("  s_load_b128 s[4:7], s[0:1], 0x10\n", "")
            .replace("BB20:\n", "  s_load_b128 s[4:7], s[0:1], 0x10\nBB20:\n")
    };
    fs::write(void.join("A/asm/gchain_l64.s"), before(GCHAIN_ASM)).unwrap();
    fs::write(void.join("D/asm/gchain_poke_l64.s"), before(POKE_ASM)).unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID")
            && out.contains("group 0's post-spin load is not after the loop"),
        "no post-spin load after the loop in either listing is void",
    );
    // Two post-spin loads in gchain (as in the real listing); the poke shader hoists one above the loop, total equal.
    let two = |asm: &str| {
        asm.replace(
            "  global_store_b32",
            "  s_load_b128 s[4:7], s[2:3], 0x10\n  global_store_b32",
        )
    };
    fs::write(void.join("A/asm/gchain_l64.s"), two(GCHAIN_ASM)).unwrap();
    fs::write(
        void.join("D/asm/gchain_poke_l64.s"),
        two(POKE_ASM)
            .replacen("  s_load_b128 s[4:7], s[0:1], 0x10\n", "", 1)
            .replace("BB20:\n", "  s_load_b128 s[4:7], s[0:1], 0x10\nBB20:\n"),
    )
    .unwrap();
    let out = analyse(&void, None).unwrap();
    check(
        out.contains("VERDICT X4 VOID")
            && out.contains("check-buffer descriptor loads 2 against 2 (0 in a loop, 1 after it, against 2 after)"),
        "one of two post-spin loads hoisted above the loop is void although the total matches",
    );
    fs::write(void.join("A/asm/gchain_l64.s"), two(GCHAIN_ASM)).unwrap();
    fs::write(void.join("D/asm/gchain_poke_l64.s"), two(POKE_ASM)).unwrap();
    check(
        analyse(&void, None).unwrap().contains("listing ok"),
        "two post-spin loads after the loop in both listings is ok",
    );
    check(
        analyse(&root.join("missing"), None).is_err(),
        "a missing run folder is an error",
    );
    let _ = fs::remove_dir_all(&root);
    println!(
        "VERDICT a4_drain selftest {} ({fails} failed)",
        if fails == 0 { "PASS" } else { "FAIL" }
    );
    u8::from(fails != 0)
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let usage = || {
        eprintln!("usage: a4_drain analyse RUN [--relabel FROM=TO] | a4_drain selftest");
        ExitCode::from(2)
    };
    match a.first().map(String::as_str) {
        Some("selftest") if a.len() == 1 => ExitCode::from(selftest()),
        Some("analyse") if a.len() == 2 || a.len() == 4 => {
            let rel = if a.len() == 4 {
                if a[2] != "--relabel" {
                    return usage();
                }
                match a[3].split_once('=') {
                    Some(p) => Some(p),
                    None => return usage(),
                }
            } else {
                None
            };
            match analyse(Path::new(&a[1]), rel) {
                Ok(s) => {
                    print!("{s}");
                    ExitCode::from(exit_code(&s))
                }
                Err(e) => {
                    eprintln!("a4_drain: {e}");
                    ExitCode::from(2)
                }
            }
        }
        _ => usage(),
    }
}
