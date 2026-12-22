//! a1_ladder: Round 14 A1 (memory-side cache under the automatic memory clock).
//!
//!   a1_ladder run --bin DIR --guard PATH --out RUNDIR [--repeats 3] [--plan ladder|b2b] [--dry-run] [--sysfs-root DIR]
//!       Runs the rungs of measurements/round14-a1-expectations.md under the thermal guard, with r9_sampler and a
//!       50 ms pp_dpm_mclk reader beside them. Exit 0 done, 1 a job failed, 4 the guard stopped the ladder, 2 setup.
//!       --dry-run swaps in bash stubs and a fake sysfs tree: no GPU is touched.
//!   a1_ladder analyse RUNDIR [--shift-sampler-ms N]
//!       Labels every point by the Round 9 rule, runs the checks and prints the E1 to E5 verdicts. Exit 0, or 3 when
//!       a point failed a check or Break 1 was not caught.
//!   a1_ladder analyse-b2b RUNDIR [--shift-sampler-ms N]
//!       Follow-up F (`--plan b2b` runs): compares the 32 MiB random chase of Part A's command with the single-size
//!       one at the same clean clock label, and prints the control and F1 verdicts. Exit 0, or 3 when a point failed
//!       a check.
//!   a1_ladder selftest
//!       CPU only. Exit 0 only if every check passes.

mod analyse;
mod b2b;
mod label;
mod run;
mod selftest;
mod util;

use std::path::PathBuf;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: a1_ladder run --bin DIR --guard PATH --out RUNDIR [--repeats N] [--plan ladder|b2b] [--dry-run] [--sysfs-root DIR]\n       a1_ladder analyse RUNDIR [--shift-sampler-ms N]\n       a1_ladder analyse-b2b RUNDIR [--shift-sampler-ms N]\n       a1_ladder selftest");
    ExitCode::from(2)
}

fn cmd_run(args: &[String]) -> Result<i32, String> {
    let (mut bin, mut guard, mut out) = (None, None, None);
    let (mut repeats, mut dry_run, mut sysfs_root) = (3u32, false, None);
    let mut plan = run::PlanKind::Ladder;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--bin" => bin = Some(PathBuf::from(val()?)),
            "--guard" => guard = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--repeats" => repeats = val()?.parse().map_err(|_| "--repeats wants a number")?,
            "--sysfs-root" => sysfs_root = Some(PathBuf::from(val()?)),
            "--plan" => {
                plan = match val()?.as_str() {
                    "ladder" => run::PlanKind::Ladder,
                    "b2b" => run::PlanKind::B2b,
                    other => return Err(format!("unknown plan {other} (ladder or b2b)")),
                }
            }
            "--dry-run" => dry_run = true,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if repeats == 0 {
        return Err("--repeats must be at least 1".into());
    }
    let opts = run::RunOpts {
        plan,
        bin: bin.ok_or("run needs --bin")?,
        guard: guard.ok_or("run needs --guard")?,
        out: out.ok_or("run needs --out")?,
        repeats,
        dry_run,
        sysfs_root,
        guard_interval_ms: dry_run.then_some(50),
    };
    run::run(&opts)
}

fn cmd_analyse(args: &[String], b2b: bool) -> Result<i32, String> {
    let mut dir = None;
    let mut shift = 0i64;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--shift-sampler-ms" => {
                shift = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--shift-sampler-ms wants a number")?
            }
            _ if dir.is_none() && !a.starts_with("--") => dir = Some(PathBuf::from(a)),
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    let dir = dir.ok_or("analyse needs RUNDIR")?;
    if b2b {
        // analyse_b2b prints the STOPPED note itself.
        let r = b2b::analyse_b2b(&dir, shift)?;
        for l in &r.lines {
            println!("{l}");
        }
        return Ok(if r.check_failures > 0 { 3 } else { 0 });
    }
    if dir.join("STOPPED").exists() {
        println!(
            "NOTE {} exists: the guard stopped this ladder; the stopped job's points are not used",
            dir.join("STOPPED").display()
        );
    }
    let a = analyse::analyse(&dir, shift)?;
    for l in &a.lines {
        println!("{l}");
    }
    Ok(if a.check_failures > 0 || a.break1_caught == Some(false) {
        3
    } else {
        0
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("analyse") => cmd_analyse(&args[1..], false),
        Some("analyse-b2b") => cmd_analyse(&args[1..], true),
        Some("selftest") => Ok(selftest::selftest()),
        Some("now") => {
            println!("{}", util::mono_ns());
            Ok(0)
        }
        _ => return usage(),
    };
    match res {
        Ok(c) => ExitCode::from(u8::try_from(c).unwrap_or(1)),
        Err(e) => {
            eprintln!("a1_ladder: {e}");
            ExitCode::from(2)
        }
    }
}
