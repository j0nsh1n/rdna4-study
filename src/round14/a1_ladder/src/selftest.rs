//! `a1_ladder selftest`: CPU only. Builds synthetic run folders with hand-worked expected labels, then breaks the
//! footprint, the pointer check and the sampler timing on purpose, and runs the whole driver in dry-run mode.

use crate::analyse::{analyse, Analysis, Verdict};
use crate::b2b::{analyse_b2b, B2b};
use crate::label::Label;
use crate::run::{run, PlanKind, RunOpts};
use std::fs;
use std::path::{Path, PathBuf};

const MS: i64 = 1_000_000;

struct Checks {
    failed: usize,
    total: usize,
}

impl Checks {
    fn check(&mut self, name: &str, good: bool) {
        self.total += 1;
        if !good {
            self.failed += 1;
        }
        println!("{} {name}", if good { "PASS" } else { "FAIL" });
    }
}

/// One synthetic job. `kib` is what the RESULT line says; `declared` what the plan says.
struct Syn {
    job: &'static str,
    rung: &'static str,
    declared: u64,
    gap: u64,
    kib: u64,
    ns: f64,
    cycles: f64,
    pointer: Option<&'static str>,
    ends: (i64, i64),
    window_ms: (i64, i64),
    rc: i32,
}

fn syn(
    job: &'static str,
    rung: &'static str,
    kib: u64,
    ends: (i64, i64),
    window_ms: (i64, i64),
) -> Syn {
    Syn {
        job,
        rung,
        declared: kib,
        gap: 0,
        kib,
        ns: 400.0,
        cycles: 250.0,
        pointer: Some("ok"),
        ends,
        window_ms,
        rc: 0,
    }
}

/// 10 ms sampler rows from 0 to 10 s: 96 MHz before 5.000 s and 456 from then on.
fn sampler_rows() -> Vec<(i64, i64)> {
    (0..=1000)
        .map(|i| (i * 10 * MS, if i < 500 { 96 } else { 456 }))
        .collect()
}

fn write_run(dir: &Path, jobs: &[Syn], rows: &[(i64, i64)]) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("sampler")).unwrap();
    let (mut plan, mut tsv) = (String::new(), String::new());
    for j in jobs {
        plan += &format!("{}\t{}\t{}\t{}\tcmd\n", j.job, j.rung, j.declared, j.gap);
        tsv += &format!("{}\t0\t1\t{}\t0\n", j.job, j.rc);
        let (t0, t1) = (j.window_ms.0 * MS, j.window_ms.1 * MS);
        let ptr = j.pointer.map_or(String::new(), |p| format!("pointer={p} "));
        let line = format!(
            "RESULT r9_lat mode=lat walk=random KiB={} cycles={} ns={} {ptr}uclk_before={} uclk_after={} uclk_process_start=96 trials=5 t0_ns={t0} t1_ns={t1}\n",
            j.kib, j.cycles, j.ns, j.ends.0, j.ends.1
        );
        fs::write(dir.join(format!("{}.out", j.job)), line).unwrap();
    }
    fs::write(dir.join("plan.tsv"), plan).unwrap();
    fs::write(dir.join("jobs.tsv"), tsv).unwrap();
    let mut csv =
        String::from("# r9_sampler period_ms=10\nmono_ns,read_us,uclk_cur_MHz,gfxclk_cur_MHz\n");
    for (t, u) in rows {
        csv += &format!("{t},5,{u},500\n");
    }
    fs::write(dir.join("sampler/samples.csv"), csv).unwrap();
    fs::write(dir.join("mclk.csv"), "t_ns,mclk_MHz\n").unwrap();
}

fn labels(a: &Analysis) -> Vec<Label> {
    a.points.iter().map(|p| p.label).collect()
}

fn verdict(a: &Analysis, id: &str) -> Option<Verdict> {
    a.verdicts.iter().find(|v| v.0 == id).map(|v| v.1)
}

fn guard_stub(dir: &Path, stop: bool) -> PathBuf {
    let p = dir.join(if stop { "guard_stop.sh" } else { "guard_ok.sh" });
    let tail = if stop {
        "echo stub >\"$rundir/STOP\"; kill -TERM \"$pid\"; exit 4"
    } else {
        "while kill -0 \"$pid\" 2>/dev/null; do sleep 0.05; done"
    };
    let text = format!(
        "#!/usr/bin/env bash\nwhile [[ $# -gt 0 ]]; do case $1 in --pid) pid=$2; shift 2;; --run-dir) rundir=$2; shift 2;; *) shift;; esac; done\n{tail}\n"
    );
    fs::write(&p, text).unwrap();
    fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    p
}

/// A guard that ends at once with 0 while its job still runs: the job is left unwatched.
fn guard_lost_stub(dir: &Path) -> PathBuf {
    let p = dir.join("guard_lost.sh");
    fs::write(&p, "#!/usr/bin/env bash\nexit 0\n").unwrap();
    fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    p
}

fn labelling(c: &mut Checks, scratch: &Path) {
    let rows = sampler_rows();
    let dir = scratch.join("labels");
    let jobs = vec![
        syn("j1", "R2", 32768, (96, 96), (1000, 1100)), // 11 rows, all 96: clean
        syn("j2", "R2", 32768, (96, 96), (1001, 1019)), // 1 row: too short
        syn("j3", "R2", 32768, (96, 456), (1000, 1100)), // endpoints differ
        syn("j4", "R2", 32768, (96, 96), (4930, 5030)), // 7 of 11 rows at 96: mixed
        syn("j5", "R2", 32768, (96, 96), (4910, 5000)), // 9 of 10 at 96: exactly 90 %, clean
        syn("j6", "R2", 32768, (96, 96), (4920, 5010)), // 8 of 10: mixed
    ];
    write_run(&dir, &jobs, &rows);
    let a = analyse(&dir, 0).unwrap();
    let want = [
        Label::Clean(96),
        Label::TooShort,
        Label::EndpointsDiffer,
        Label::Mixed,
        Label::Clean(96),
        Label::Mixed,
    ];
    c.check(&format!("labels clean / too short / endpoints differ / mixed / 9-of-10 clean / 8-of-10 mixed: {:?}", labels(&a)), labels(&a) == want);
    let s = analyse(&dir, 2000).unwrap();
    c.check(
        &format!(
            "Break 2: shifting the sampler by 2000 ms changes labels ({:?})",
            s.break2_changed
        ),
        s.break2_changed.is_some_and(|(n, _)| n > 0) && labels(&s)[0] == Label::TooShort,
    );
    c.check(
        "Break 2 control: no shift reports no comparison",
        a.break2_changed.is_none(),
    );
}

fn checks(c: &mut Checks, scratch: &Path) {
    let rows = sampler_rows();
    let dir = scratch.join("checks");
    let mut wrong = syn("j2", "R1", 1024, (96, 96), (1000, 1100));
    wrong.pointer = Some("WRONG");
    let mut missing = syn("j3", "R1", 1024, (96, 96), (1000, 1100));
    missing.pointer = None;
    let mut dead = syn("j4", "R1", 1024, (96, 96), (1000, 1100));
    dead.rc = 1;
    let brk = Syn {
        declared: 32768,
        ..syn("j6", "BRK1", 131072, (96, 96), (1000, 1100))
    };
    let brk_same = Syn {
        declared: 32768,
        ..syn("j7", "BRK1", 32768, (96, 96), (1000, 1100))
    };
    let jobs = vec![
        syn("j1", "R1", 1024, (96, 96), (1000, 1100)),
        wrong,
        missing,
        dead,
        syn("j5", "R2", 32768, (96, 96), (1000, 1100)),
        brk,
    ];
    write_run(&dir, &jobs, &rows);
    let a = analyse(&dir, 0).unwrap();
    let ok = |i: usize| a.points[i].ok();
    c.check(
        "a chase with pointer=ok and the declared footprint passes its checks",
        ok(0) && ok(4),
    );
    c.check(
        "pointer=WRONG fails the point",
        !ok(1) && a.points[1].fails[0].contains("pointer"),
    );
    c.check(
        "a missing pointer key fails the point",
        !ok(2) && a.points[2].fails[0].contains("missing"),
    );
    c.check("a nonzero job exit fails the point", !ok(3));
    // r9_lat's second "fresh" walk at 64 MiB or more is not a point; one below 64 MiB is a fault.
    let fdir = scratch.join("fresh");
    write_run(
        &fdir,
        &[
            syn("j1", "R4c", 1048576, (96, 96), (1000, 1100)),
            syn("j2", "R1", 1024, (96, 96), (1000, 1100)),
        ],
        &rows,
    );
    for (j, kib) in [("j1", 1048576), ("j2", 1024)] {
        let f = fdir.join(format!("{j}.out"));
        let mut t = fs::read_to_string(&f).unwrap();
        t += &format!("RESULT r9_lat mode=lat walk=random_fresh KiB={kib} cycles=500 ns=140 pointer=ok uclk_before=96 uclk_after=96 uclk_process_start=96 trials=5 t0_ns={} t1_ns={}\n", 1200 * MS, 1300 * MS);
        fs::write(f, t).unwrap();
    }
    let fa = analyse(&fdir, 0).unwrap();
    c.check(
        "a 1 GiB chase with r9_lat's extra fresh walk is one point and passes its checks",
        fa.points.iter().filter(|p| p.job == "j1").count() == 1
            && fa.points.iter().filter(|p| p.job == "j1").all(|p| p.ok()),
    );
    c.check(
        "a fresh walk on a 1 MiB chase fails the job",
        fa.points.iter().filter(|p| p.job == "j2").any(|p| !p.ok()),
    );
    c.check(
        "Break 1: a 131072 KiB chase declared as 32768 fails its footprint check and is reported as caught",
        !ok(5) && a.points[5].fails.iter().any(|f| f.contains("footprint")) && a.break1_caught == Some(true),
    );
    c.check(
        "Break 1's own failure is not counted among the check failures (3 others are)",
        a.check_failures == 3,
    );
    let mut jobs2 = jobs_without_break();
    jobs2.push(brk_same);
    write_run(&dir, &jobs2, &rows);
    let b = analyse(&dir, 0).unwrap();
    c.check(
        "Break 1 control: a break run at the declared size is NOT caught",
        b.break1_caught == Some(false),
    );
}

fn jobs_without_break() -> Vec<Syn> {
    vec![syn("j1", "R1", 1024, (96, 96), (1000, 1100))]
}

fn verdict_cases(c: &mut Checks, scratch: &Path) {
    let rows = sampler_rows();
    let dir = scratch.join("verdicts");
    let mk = |ns: f64, cyc_456: f64| {
        let mut r2 = syn("j1", "R2", 32768, (96, 96), (1000, 1100));
        r2.ns = ns;
        let r1a = syn("j2", "R1", 1024, (96, 96), (1000, 1100));
        let mut r1b = syn("j3", "R1", 1024, (456, 456), (5100, 5200));
        r1b.cycles = cyc_456;
        vec![r2, r1a, r1b]
    };
    write_run(&dir, &mk(400.0, 252.0), &rows);
    let a = analyse(&dir, 0).unwrap();
    c.check(
        "E3 PASS and C2 PASS for a clean 96 MHz R2 point at 400 ns",
        verdict(&a, "E3") == Some(Verdict::Pass) && verdict(&a, "C2") == Some(Verdict::Pass),
    );
    c.check(
        "E4 PASS when R1 cycles at 96 and 456 MHz differ by 0.8 %",
        verdict(&a, "E4") == Some(Verdict::Pass),
    );
    c.check(
        "E1 is NOT-ENOUGH-DATA when R3 has no points (R1 and R2 alone pass)",
        verdict(&a, "E1") == Some(Verdict::NotEnough),
    );
    c.check(
        "E5 is NOT-ENOUGH-DATA without gap points",
        verdict(&a, "E5") == Some(Verdict::NotEnough),
    );
    write_run(&dir, &mk(250.0, 270.0), &rows);
    let b = analyse(&dir, 0).unwrap();
    c.check(
        "E3 FAIL and C2 FAIL for a clean 96 MHz R2 point at 250 ns",
        verdict(&b, "E3") == Some(Verdict::Fail) && verdict(&b, "C2") == Some(Verdict::Fail),
    );
    c.check(
        "E4 FAIL and C3 FAIL when R1 cycles differ by 8 %",
        verdict(&b, "E4") == Some(Verdict::Fail) && verdict(&b, "C3") == Some(Verdict::Fail),
    );
}

fn dry_run(c: &mut Checks, scratch: &Path) {
    let guard = std::env::var_os("A1_GUARD")
        .map(PathBuf::from)
        .unwrap_or_else(|| guard_stub(scratch, false));
    let out = scratch.join("dry");
    let _ = fs::remove_dir_all(&out);
    let opts = RunOpts {
        plan: PlanKind::Ladder,
        bin: PathBuf::from("/nonexistent"),
        guard: guard.clone(),
        out: out.clone(),
        repeats: 2,
        dry_run: true,
        sysfs_root: None,
        guard_interval_ms: Some(50),
    };
    let rc = run(&opts);
    c.check(
        &format!("dry-run of `run` (repeats 2) completes with exit 0: {rc:?}"),
        matches!(rc, Ok(0)),
    );
    let plan = fs::read_to_string(out.join("plan.tsv")).unwrap_or_default();
    let jobs = fs::read_to_string(out.join("jobs.tsv")).unwrap_or_default();
    c.check(
        "plan.tsv has 27 jobs and jobs.tsv one record each",
        plan.lines().count() == 27 && jobs.lines().count() == 27,
    );
    let state = fs::read_to_string(out.join("state.txt")).unwrap_or_default();
    c.check(
        "state.txt holds start and end snapshots of pp_dpm_mclk and the performance level",
        state.matches("[start]").count() == 1
            && state.matches("[end]").count() == 1
            && state
                .matches("power_dpm_force_performance_level: auto")
                .count()
                == 2,
    );
    let mclk_rows = fs::read_to_string(out.join("mclk.csv"))
        .map(|s| s.lines().count())
        .unwrap_or(0);
    c.check(&format!("mclk.csv has rows ({mclk_rows})"), mclk_rows > 10);
    match analyse(&out, 0) {
        Ok(a) => {
            c.check(
                &format!(
                    "analyse of the dry-run completes, {} check failures",
                    a.check_failures
                ),
                a.check_failures == 0,
            );
            c.check(
                "analyse of the dry-run catches Break 1",
                a.break1_caught == Some(true),
            );
            let clean = a
                .points
                .iter()
                .filter(|p| matches!(p.label, Label::Clean(96)))
                .count();
            c.check(
                &format!(
                    "dry-run points are labelled clean at 96 MHz ({clean} of {})",
                    a.points.len()
                ),
                clean >= 20,
            );
        }
        Err(e) => c.check(&format!("analyse of the dry-run completes: {e}"), false),
    }
    let out2 = scratch.join("dry_stop");
    let _ = fs::remove_dir_all(&out2);
    let stopper = RunOpts {
        guard: guard_stub(scratch, true),
        out: out2.clone(),
        repeats: 1,
        ..opts
    };
    let rc = run(&stopper);
    c.check(
        &format!("a guard exit of 4 ends the ladder with 4 and writes STOPPED: {rc:?}"),
        matches!(rc, Ok(4)) && out2.join("STOPPED").exists(),
    );
    c.check(
        "the stopped ladder ran only its first GPU job",
        fs::read_to_string(out2.join("jobs.tsv"))
            .map(|s| s.lines().count())
            .unwrap_or(0)
            == 2,
    );
    // A guard that ends at once with 0 leaves its job unwatched: the job is killed and the ladder ends.
    let out3 = scratch.join("dry_lost");
    let _ = fs::remove_dir_all(&out3);
    let lost = RunOpts {
        plan: PlanKind::Ladder,
        bin: PathBuf::from("/nonexistent"),
        guard: guard_lost_stub(scratch),
        out: out3.clone(),
        repeats: 1,
        dry_run: true,
        sysfs_root: None,
        guard_interval_ms: Some(50),
    };
    let rc = run(&lost);
    let tsv = fs::read_to_string(out3.join("jobs.tsv")).unwrap_or_default();
    let second: Vec<&str> = tsv.lines().nth(1).unwrap_or("").split('\t').collect();
    c.check(
        &format!("a guard that ends early ends the ladder with 4 and kills its job: {rc:?}, job line {second:?}"),
        matches!(rc, Ok(4))
            && out3.join("STOPPED").exists()
            && tsv.lines().count() == 2
            && second.get(3) == Some(&"-1")
            && second.get(4) == Some(&"9"),
    );
}

/// One synthetic follow-up F job: its 32 MiB random cycles and window; FA jobs print every size and both walks.
struct FJob {
    job: &'static str,
    rung: &'static str,
    cyc: f64,
    window_ms: (i64, i64),
    ends: i64,
    drop_kib: Option<u64>,
    bad_pointer_kib: Option<u64>,
    rc: i32,
    guard_rc: i32,
    record: bool,
    dup32: bool,
    ns_nan: bool,
    other_zero_cyc: bool,
    other_nan_ns: bool,
}

fn fj(job: &'static str, rung: &'static str, cyc: f64, window_ms: (i64, i64)) -> FJob {
    FJob {
        job,
        rung,
        cyc,
        window_ms,
        ends: 96,
        drop_kib: None,
        bad_pointer_kib: None,
        rc: 0,
        guard_rc: 0,
        record: true,
        dup32: false,
        ns_nan: false,
        other_zero_cyc: false,
        other_nan_ns: false,
    }
}

fn write_b2b(dir: &Path, jobs: &[FJob], rows: &[(i64, i64)]) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("sampler")).unwrap();
    let (mut plan, mut tsv) = (String::new(), String::new());
    for j in jobs {
        plan += &format!("{}\t{}\t32768\t0\tcmd\n", j.job, j.rung);
        if j.record {
            tsv += &format!("{}\t0\t1\t{}\t{}\n", j.job, j.rc, j.guard_rc);
        }
        let sizes: &[u64] = if j.rung == "FA" {
            &[16, 1024, 32768, 1_048_576]
        } else {
            &[32768]
        };
        let walks: &[&str] = if j.rung == "FA" {
            &["random", "page"]
        } else {
            &["random"]
        };
        let mut text = String::new();
        for &k in sizes.iter().filter(|k| Some(**k) != j.drop_kib) {
            for w in walks {
                let main = k == 32768 && *w == "random";
                let (t0, t1, cyc) = if main {
                    (j.window_ms.0 * MS, j.window_ms.1 * MS, j.cyc)
                } else {
                    (0, 1, if j.other_zero_cyc { 0.0 } else { 100.0 })
                };
                // Other rows keep a good ns when only their cycles are spoiled, and the reverse.
                let ns = if main {
                    if j.ns_nan {
                        f64::NAN
                    } else {
                        cyc / 3.2
                    }
                } else if j.other_nan_ns {
                    f64::NAN
                } else {
                    100.0 / 3.2
                };
                let ptr = if Some(k) == j.bad_pointer_kib {
                    "WRONG"
                } else {
                    "ok"
                };
                let line = format!(
                    "RESULT r9_lat mode=lat walk={w} KiB={k} cycles={cyc} ns={} pointer={ptr} uclk_before={e} uclk_after={e} uclk_process_start=96 trials=5 t0_ns={t0} t1_ns={t1}\n",
                    ns,
                    e = j.ends
                );
                if j.dup32 && k == 32768 && *w == "random" {
                    text += &line;
                }
                text += &line;
            }
        }
        fs::write(dir.join(format!("{}.out", j.job)), text).unwrap();
    }
    fs::write(dir.join("plan.tsv"), plan).unwrap();
    fs::write(dir.join("jobs.tsv"), tsv).unwrap();
    let mut csv =
        String::from("# r9_sampler period_ms=10\nmono_ns,read_us,uclk_cur_MHz,gfxclk_cur_MHz\n");
    for (t, u) in rows {
        csv += &format!("{t},5,{u},500\n");
    }
    fs::write(dir.join("sampler/samples.csv"), csv).unwrap();
}

fn b2b_case(scratch: &Path, name: &str, jobs: &[FJob], shift: i64) -> Result<B2b, String> {
    let d = scratch.join(name);
    write_b2b(&d, jobs, &sampler_rows());
    analyse_b2b(&d, shift)
}

/// Follow-up F: hand-worked verdicts. Sampler rows read 96 MHz before 5 s and 456 after.
fn b2b_cases(c: &mut Checks, scratch: &Path) {
    let pair = |fa: f64, fs: f64| {
        vec![
            fj("j001-FA", "FA", fa, (1000, 1200)),
            fj("j002-FS", "FS", fs, (1300, 1500)),
            fj("j003-FS", "FS", fs + 4.0, (1600, 1800)),
            fj("j004-FA", "FA", fa + 4.0, (1900, 2100)),
        ]
    };
    let ok = |r: &Result<B2b, String>, control: &str, f1: &str| matches!(r, Ok(b) if b.control == control && b.f1 == f1 && b.check_failures == 0);
    // 752 / 457 = 1.65, Part A's auto row against A1's R2.
    let r = b2b_case(scratch, "b2b_inv", &pair(750.0, 455.0), 0);
    c.check(
        "b2b: FA 750, FS 455 cycles at clean 96 gives CONTROL PASS and F1 INVOCATION",
        ok(&r, "PASS", "INVOCATION"),
    );
    // ln(752 / 457) / ln(1110.9 / 455) = 0.4981 / 0.8926: 56 % of C2's gap.
    c.check(
        "b2b: the share of C2's gap is printed (56 % for 752 against 457)",
        matches!(&r, Ok(b) if b.lines.iter().any(|l| l.starts_with("F1 share of C2's 2.44x gap") && l.ends_with(": 56 %"))),
    );
    let r = b2b_case(scratch, "b2b_same", &pair(470.0, 455.0), 0);
    c.check(
        "b2b: FA 470, FS 455 (ratio 1.03) gives F1 SAME",
        ok(&r, "PASS", "SAME"),
    );
    let r = b2b_case(scratch, "b2b_between", &pair(560.0, 455.0), 0);
    c.check(
        "b2b: FA 560, FS 455 (ratio 1.23) gives F1 BETWEEN",
        ok(&r, "PASS", "BETWEEN"),
    );
    let r = b2b_case(scratch, "b2b_edge", &pair(648.0, 498.0), 0);
    c.check(
        &format!(
            "b2b: ratio exactly 1.30 (650 / 500, FS at the band edge) counts as INVOCATION: {:?}",
            r.as_ref().map(|b| b.ratio)
        ),
        ok(&r, "PASS", "INVOCATION"),
    );
    let r = b2b_case(scratch, "b2b_ctlfail", &pair(750.0, 700.0), 0);
    c.check(
        "b2b: FS at 700 cycles fails the control and F1 is not interpreted",
        ok(&r, "FAIL", "NOT-INTERPRETED"),
    );
    // FA only at 456 MHz, FS only at 96: no shared clean level.
    let mut j = pair(750.0, 455.0);
    j[0].window_ms = (6000, 6200);
    j[0].ends = 456;
    j[3].window_ms = (6300, 6500);
    j[3].ends = 456;
    let r = b2b_case(scratch, "b2b_nolevel", &j, 0);
    c.check(
        "b2b: FA and FS clean at different clocks gives F1 NOT-ENOUGH-DATA",
        ok(&r, "PASS", "NOT-ENOUGH-DATA"),
    );
    // A window across the 5 s step: mixed, not clean.
    let mut j = pair(750.0, 455.0);
    j[0].window_ms = (4900, 5100);
    j.push(fj("j005-FA", "FA", 752.0, (2200, 2400)));
    let r = b2b_case(scratch, "b2b_mixed", &j, 0);
    c.check(
        "b2b: an FA window across the clock step is not clean and is left out (two FA points remain)",
        matches!(&r, Ok(b) if b.points[0].label != Label::Clean(96) && b.f1 == "INVOCATION"),
    );
    // Breaks: a cut-off FA job and a wrong pointer on another size must fail their checks.
    let mut j = pair(750.0, 455.0);
    j[0].drop_kib = Some(1_048_576);
    j[3].bad_pointer_kib = Some(1024);
    let r = b2b_case(scratch, "b2b_checks", &j, 0);
    c.check(
        "b2b: an FA job without its 1 GiB result and one with pointer=WRONG at 1 MiB both fail, and F1 has no FA points",
        matches!(&r, Ok(b) if b.check_failures == 2 && b.f1 == "NOT-ENOUGH-DATA"),
    );
    let mut j = pair(750.0, 455.0);
    j[1].drop_kib = Some(32768);
    let r = b2b_case(scratch, "b2b_missing", &j, 0);
    c.check(
        "b2b: an FS job with no 32 MiB result fails its check, leaving one FS point",
        matches!(&r, Ok(b) if b.check_failures == 1 && b.f1 == "NOT-ENOUGH-DATA"),
    );
    let r = b2b_case(scratch, "b2b_shift", &pair(750.0, 455.0), 4000);
    c.check(
        "b2b: the sampler shifted by 4 s changes labels and the BREAK line says so",
        matches!(&r, Ok(b) if b.lines.iter().any(|l| l.starts_with("BREAK") && !l.contains(": 0 of"))),
    );
    // Edges of SAME, and a ratio below one.
    let r = b2b_case(scratch, "b2b_same_hi", &pair(548.0, 498.0), 0);
    c.check(
        &format!(
            "b2b: ratio exactly 1.10 (550 / 500) counts as SAME: {:?}",
            r.as_ref().map(|b| b.ratio)
        ),
        ok(&r, "PASS", "SAME"),
    );
    let r = b2b_case(scratch, "b2b_same_lo", &pair(403.0, 448.0), 0);
    c.check(
        &format!(
            "b2b: ratio exactly 0.90 (405 / 450) counts as SAME: {:?}",
            r.as_ref().map(|b| b.ratio)
        ),
        ok(&r, "PASS", "SAME"),
    );
    // Edges that are exact in decimals but not in floating point (378.9 / 421.0 is just below 0.90; 547.3 / 421.0
    // just below 1.30). Two equal points per rung, so each median is the value itself.
    let same2 = |fa: f64, fs: f64| {
        vec![
            fj("j001-FA", "FA", fa, (1000, 1200)),
            fj("j002-FS", "FS", fs, (1300, 1500)),
            fj("j003-FS", "FS", fs, (1600, 1800)),
            fj("j004-FA", "FA", fa, (1900, 2100)),
        ]
    };
    let r = b2b_case(scratch, "b2b_edge090", &same2(378.9, 421.0), 0);
    c.check(
        "b2b: 378.9 / 421.0 (0.90 in decimals) counts as SAME",
        ok(&r, "PASS", "SAME"),
    );
    let r = b2b_case(scratch, "b2b_edge130", &same2(547.3, 421.0), 0);
    c.check(
        "b2b: 547.3 / 421.0 (1.30 in decimals) counts as INVOCATION",
        ok(&r, "PASS", "INVOCATION"),
    );
    // The shared level is chosen by pairs, not by points: 96 MHz has 2 FA and 2 FS, 456 MHz 4 FA and 1 FS.
    let mut j = same2(470.0, 455.0);
    for i in 0..5 {
        let t = 6000 + 300 * i as i64;
        let mut x = if i < 4 {
            fj(
                ["j005-FA", "j006-FA", "j007-FA", "j008-FA"][i as usize],
                "FA",
                900.0,
                (t, t + 200),
            )
        } else {
            fj("j009-FS", "FS", 455.0, (t, t + 200))
        };
        x.ends = 456;
        j.push(x);
    }
    let r = b2b_case(scratch, "b2b_pairs", &j, 0);
    c.check(
        "b2b: the level with more pairs wins over the one with more points (F1 at 96 MHz, SAME)",
        matches!(&r, Ok(b) if b.f1 == "SAME" && b.lines.iter().any(|l| l.starts_with("F1 at clean 96 "))),
    );
    // One FS point at F1's level is not enough.
    let mut j = pair(750.0, 455.0);
    j[2].window_ms = (6000, 6200);
    j[2].ends = 456;
    let r = b2b_case(scratch, "b2b_onefs", &j, 0);
    c.check(
        "b2b: one clean FS point at F1's level gives NOT-ENOUGH-DATA",
        matches!(&r, Ok(b) if b.f1 == "NOT-ENOUGH-DATA" && b.check_failures == 0),
    );
    // The informational ns line divides FA by FS, as the cycles line does (ns = cycles / 3.2 in these runs).
    let r = b2b_case(scratch, "b2b_ns", &pair(750.0, 455.0), 0);
    c.check(
        "b2b: the ns line gives FA / FS (1.646 for 752 against 457)",
        matches!(&r, Ok(b) if b.lines.iter().any(|l| l.starts_with("F1 in ns") && l.ends_with("ratio 1.646"))),
    );
    // A guard stop leaves a STOPPED file; the analysis must say so.
    let d = scratch.join("b2b_stopped");
    write_b2b(&d, &pair(750.0, 455.0), &sampler_rows());
    fs::write(d.join("STOPPED"), "j003-FS\n").unwrap();
    c.check(
        "b2b: a STOPPED file is reported first",
        matches!(analyse_b2b(&d, 0), Ok(b) if b.lines.first().is_some_and(|l| l.starts_with("NOTE") && l.contains("STOPPED"))),
    );
    let r = b2b_case(scratch, "b2b_low", &pair(358.0, 448.0), 0);
    c.check(
        "b2b: FA/FS = 0.80 (360 / 450) gives F1 BETWEEN",
        ok(&r, "PASS", "BETWEEN"),
    );
    // Job and guard exits, a missing record, a duplicated 32 MiB line and a NaN figure each fail the job's checks.
    let bad: [(&str, fn(&mut FJob)); 9] = [
        ("b2b_rc", |j| j.rc = 1),
        ("b2b_guard", |j| j.guard_rc = 4),
        ("b2b_norecord", |j| j.record = false),
        ("b2b_dup", |j| j.dup32 = true),
        ("b2b_nan", |j| j.cyc = f64::NAN),
        ("b2b_zero", |j| j.cyc = 0.0),
        ("b2b_nan_ns", |j| j.ns_nan = true),
        ("b2b_other_zero_cyc", |j| j.other_zero_cyc = true),
        ("b2b_other_nan_ns", |j| j.other_nan_ns = true),
    ];
    for (name, spoil) in bad {
        let mut j = pair(750.0, 455.0);
        spoil(&mut j[0]);
        let r = b2b_case(scratch, name, &j, 0);
        c.check(
            &format!("b2b: {name}: the spoiled FA job fails its check and F1 lacks FA points"),
            matches!(&r, Ok(b) if b.check_failures == 1 && !b.points[0].fails.is_empty() && b.f1 == "NOT-ENOUGH-DATA"),
        );
    }
    // Two shared levels with two pairs each: the tie goes to the lower clock (96 MHz: SAME; 456 MHz: INVOCATION).
    let mut j = pair(470.0, 455.0);
    for (i, (job, rung, cyc)) in [
        ("j005-FA", "FA", 900.0),
        ("j006-FS", "FS", 455.0),
        ("j007-FS", "FS", 459.0),
        ("j008-FA", "FA", 904.0),
    ]
    .into_iter()
    .enumerate()
    {
        let t = 6000 + 300 * i as i64;
        let mut x = fj(job, rung, cyc, (t, t + 200));
        x.ends = 456;
        j.push(x);
    }
    let r = b2b_case(scratch, "b2b_tie", &j, 0);
    c.check(
        "b2b: two shared levels tied on pairs: F1 is taken at the lower clock (SAME)",
        matches!(&r, Ok(b) if b.f1 == "SAME" && b.lines.iter().any(|l| l.starts_with("F1 at clean 96 "))),
    );
    // More pairs at 456 MHz than at 96: F1 moves to 456, and the control must be read there too.
    let mut j = vec![
        fj("j001-FS", "FS", 455.0, (1000, 1200)),
        fj("j002-FS", "FS", 457.0, (1300, 1500)),
    ];
    for (i, (job, rung, cyc)) in [
        ("j003-FA", "FA", 950.0),
        ("j004-FS", "FS", 700.0),
        ("j005-FS", "FS", 700.0),
        ("j006-FA", "FA", 960.0),
    ]
    .into_iter()
    .enumerate()
    {
        let t = 6000 + 300 * i as i64;
        let mut x = fj(job, rung, cyc, (t, t + 200));
        x.ends = 456;
        j.push(x);
    }
    let r = b2b_case(scratch, "b2b_ctl_level", &j, 0);
    c.check(
        "b2b: the control is read at F1's level (FS 700 at 456 MHz): CONTROL FAIL, F1 NOT-INTERPRETED",
        ok(&r, "FAIL", "NOT-INTERPRETED"),
    );
    // A failed control wins over a missing shared level.
    let mut j = pair(750.0, 700.0);
    for i in [0, 3] {
        let x = &mut j[i];
        x.window_ms.0 += 5000;
        x.window_ms.1 += 5000;
        x.ends = 456;
    }
    let r = b2b_case(scratch, "b2b_ctl_nolevel", &j, 0);
    c.check(
        "b2b: FS out of band and no shared level gives F1 NOT-INTERPRETED",
        ok(&r, "FAIL", "NOT-INTERPRETED"),
    );
    let d = scratch.join("b2b_ladder");
    write_run(&d, &jobs_without_break(), &sampler_rows());
    c.check(
        "b2b: a ladder run folder is refused",
        analyse_b2b(&d, 0).is_err(),
    );
}

fn dry_run_b2b(c: &mut Checks, scratch: &Path, guard: PathBuf) {
    let out = scratch.join("dry_b2b");
    let _ = fs::remove_dir_all(&out);
    let opts = RunOpts {
        plan: PlanKind::B2b,
        bin: PathBuf::from("/nonexistent"),
        guard,
        out: out.clone(),
        repeats: 2,
        dry_run: true,
        sysfs_root: None,
        guard_interval_ms: Some(50),
    };
    let rc = run(&opts);
    let plan = fs::read_to_string(out.join("plan.tsv")).unwrap_or_default();
    c.check(
        &format!("dry-run of `run --plan b2b` (repeats 2) exits 0 with FA FS FS FA: {rc:?}"),
        matches!(rc, Ok(0))
            && plan
                .lines()
                .map(|l| l.split('\t').nth(1).unwrap_or(""))
                .collect::<Vec<_>>()
                == ["FA", "FS", "FS", "FA"],
    );
    let r = analyse_b2b(&out, 0);
    c.check(
        &format!("analyse-b2b of the dry run: every job passes its checks, the stub's 250 cycles fail the control: {:?}",
            r.as_ref().map(|b| (b.check_failures, b.control))),
        matches!(&r, Ok(b) if b.check_failures == 0 && b.control == "FAIL" && b.points.len() == 4),
    );
}

pub fn selftest() -> i32 {
    let exe = std::env::current_exe().expect("current_exe");
    let scratch = exe
        .parent()
        .unwrap_or(Path::new("."))
        .join(format!("a1_selftest_{}", std::process::id()));
    fs::create_dir_all(&scratch).expect("scratch dir");
    let mut c = Checks {
        failed: 0,
        total: 0,
    };
    labelling(&mut c, &scratch);
    checks(&mut c, &scratch);
    verdict_cases(&mut c, &scratch);
    dry_run(&mut c, &scratch);
    b2b_cases(&mut c, &scratch);
    let guard = std::env::var_os("A1_GUARD")
        .map(PathBuf::from)
        .unwrap_or_else(|| guard_stub(&scratch, false));
    dry_run_b2b(&mut c, &scratch, guard);
    let _ = fs::remove_dir_all(&scratch);
    println!(
        "selftest: {} of {} checks passed",
        c.total - c.failed,
        c.total
    );
    i32::from(c.failed != 0)
}
