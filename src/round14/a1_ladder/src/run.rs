//! `a1_ladder run`: the ladder driver. It starts the sampler and an mclk reader, runs each rung under the thermal guard,
//! and writes plan.tsv, jobs.tsv, state.txt, mclk.csv and one .out file per job.

use crate::util::{mono_ns, read_trim, star_mhz};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, sleep};
use std::time::{Duration, Instant};

pub const GUARD_STOP: i32 = 4;
/// Recorded when the guard ended with 0 while its job still ran (the job was then killed).
pub const GUARD_LOST: i32 = 9;
const GAPS_MS: [u64; 6] = [0, 1, 5, 20, 100, 500];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlanKind {
    /// The A1 ladder (expectations, Method).
    Ladder,
    /// Follow-up F (expectations, amendment 2): Part A's command and the single-size chase back to back.
    B2b,
}

pub struct RunOpts {
    pub plan: PlanKind,
    pub bin: PathBuf,
    pub guard: PathBuf,
    pub out: PathBuf,
    pub repeats: u32,
    pub dry_run: bool,
    pub sysfs_root: Option<PathBuf>,
    pub guard_interval_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub rung: &'static str,
    /// The size the plan declares for the footprint check (Break 1 declares 32768 and runs 131072).
    pub declared_kib: u64,
    pub gap_ms: u64,
    pub prog: &'static str,
    pub args: Vec<String>,
}

impl Spec {
    pub fn command(&self) -> String {
        std::iter::once(self.prog.to_string())
            .chain(self.args.iter().cloned())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn lat(rung: &'static str, declared: u64, run_kib: u64, trials: u32) -> Spec {
    Spec {
        rung,
        declared_kib: declared,
        gap_ms: 0,
        prog: "r9_lat",
        args: [
            "lat",
            &run_kib.to_string(),
            &trials.to_string(),
            "random",
            "3000",
        ]
        .map(String::from)
        .to_vec(),
    }
}

fn bw(rung: &'static str, kib: u64) -> Spec {
    Spec {
        rung,
        declared_kib: kib,
        gap_ms: 0,
        prog: "r9_bw",
        args: vec![kib.to_string()],
    }
}

fn cold(gap_ms: u64) -> Spec {
    Spec {
        rung: "P2",
        declared_kib: 32768,
        gap_ms,
        prog: "r9_lat",
        args: vec!["cold".into(), "32768".into()],
    }
}

/// The ladder: per repeat the rungs in forward order on odd repeats and reverse order on even ones (ABBA), then one
/// warm 32 MiB point and the gap sweep (its gaps also reversed on even repeats); once at the end, Break 1.
pub fn build_plan(repeats: u32, idle_ms: u64) -> Vec<Spec> {
    let mut plan = Vec::new();
    for rep in 0..repeats {
        let mut rungs = vec![
            Spec {
                rung: "R0",
                declared_kib: 0,
                gap_ms: 0,
                prog: "idle",
                args: vec![idle_ms.to_string()],
            },
            lat("R1", 1024, 1024, 5),
            lat("R2", 32768, 32768, 5),
            lat("R4c", 1_048_576, 1_048_576, 3),
            bw("R3", 32768),
            bw("R4", 1_048_576),
        ];
        if rep % 2 == 1 {
            rungs.reverse();
        }
        plan.extend(rungs);
        let mut warm = lat("P2W", 32768, 32768, 5);
        warm.args[2] = "1".into();
        plan.push(warm);
        let mut gaps = GAPS_MS.to_vec();
        if rep % 2 == 1 {
            gaps.reverse();
        }
        plan.extend(gaps.into_iter().map(cold));
    }
    // Break 1: a 128 MiB chase recorded as the 32 MiB cell.
    plan.push(lat("BRK1", 32768, 131_072, 3));
    plan
}

/// Part A's sizes (`kimi-followups.md` Part A): 16 KiB, 1 MiB, 32 MiB and 1 GiB in one process and one allocation.
pub const PART_A_SIZES: &str = "16,1024,32768,1048576";

/// Follow-up F: per repeat Part A's exact command (FA) and the ladder's R2 command (FS), in ABBA order over the repeats.
pub fn build_b2b(repeats: u32) -> Vec<Spec> {
    let mut plan = Vec::new();
    for rep in 0..repeats {
        let fa = Spec {
            rung: "FA",
            declared_kib: 32768,
            gap_ms: 0,
            prog: "r9_lat",
            args: ["lat", PART_A_SIZES, "5", "both"]
                .map(String::from)
                .to_vec(),
        };
        let mut pair = vec![fa, lat("FS", 32768, 32768, 5)];
        if rep % 2 == 1 {
            pair.reverse();
        }
        plan.extend(pair);
    }
    plan
}

pub fn job_id(i: usize, s: &Spec) -> String {
    if s.rung == "P2" {
        format!("j{:03}-P2-g{}", i + 1, s.gap_ms)
    } else {
        format!("j{:03}-{}", i + 1, s.rung)
    }
}

fn write_exec(path: &Path, text: &str) -> Result<(), String> {
    fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())
}

const STUB_LAT: &str = r#"#!/usr/bin/env bash
# dry-run stand-in for r9_lat: prints RESULT lines in the real format
# (one line per size and walk, as `r9_lat lat 16,1024 5 both` prints them; `cold` takes no walk argument)
mode=$1 kibs=$2 walks=${4:-random}
echo "device stub (gfx0000), r9_lat $mode uclk_process_start 96"
[[ $walks == both ]] && walks="random page"
IFS=, read -ra sizes <<<"$kibs"
for kib in "${sizes[@]}"; do
    for walk in $walks; do
        t0=$("$A1_SELF" now); sleep 0.15; t1=$("$A1_SELF" now)
        echo "RESULT r9_lat mode=$mode walk=$walk KiB=$kib cycles=250.0 ns=100.00 pointer=ok uclk_before=96 uclk_after=96 uclk_process_start=96 trials=5 t0_ns=$t0 t1_ns=$t1"
    done
done
"#;

const STUB_BW: &str = r#"#!/usr/bin/env bash
# dry-run stand-in for r9_bw
kib=$1
echo "device stub (gfx0000), 64 CUs, r9_bw uclk_process_start 96"
t0=$("$A1_SELF" now); sleep 0.15; t1=$("$A1_SELF" now)
echo "RESULT mem_stream size split S_KiB $kib.0 footprint_KiB $kib.0 passes 2 GBps 2000.0 min 1990.0 max 2010.0 us 1.00"
echo "RESULT r9_bw KiB=$kib uclk_before=96 uclk_after=96 uclk_process_start=96 t0_ns=$t0 t1_ns=$t1"
"#;

const STUB_SAMPLER: &str = r#"#!/usr/bin/env bash
# dry-run stand-in for r9_sampler: same file names and columns, a constant 96 MHz memory clock
out=$1 period=$2
trap 'exit 0' TERM INT
printf '# r9_sampler period_ms=%s\nmono_ns,read_us,uclk_cur_MHz,gfxclk_cur_MHz,sclk_star_MHz,gfx_act_pct,throttle_status,indep_throttle_status,hotspot_C,metrics_ok\n' "$period" >"$out/samples.csv"
n=0
while true; do
    echo "$("$A1_SELF" now),5,96,500,500,0,0x0,0x0,40.0,1" >>"$out/samples.csv"
    n=$((n + 1))
    [[ $n == 1 ]] && : >"$out/ready"
    sleep 0.01
done
"#;

fn make_stubs(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    write_exec(&dir.join("r9_lat"), STUB_LAT)?;
    write_exec(&dir.join("r9_bw"), STUB_BW)?;
    write_exec(&dir.join("r9_sampler"), STUB_SAMPLER)
}

/// A fake sysfs tree: the card the thermal guard looks for (1002:7550, hwmon labels junction and mem) with the files
/// the driver reads.
pub fn make_fake_sysfs(root: &Path) -> Result<(), String> {
    let dev = root.join("class/drm/card3/device");
    let hw = dev.join("hwmon/hwmon9");
    fs::create_dir_all(&hw).map_err(|e| e.to_string())?;
    let files: [(PathBuf, &str); 9] = [
        (dev.join("vendor"), "0x1002\n"),
        (dev.join("device"), "0x7550\n"),
        (
            dev.join("pp_dpm_mclk"),
            "0: 96Mhz *\n1: 456Mhz\n2: 1124Mhz\n",
        ),
        (dev.join("power_dpm_force_performance_level"), "auto\n"),
        (hw.join("name"), "amdgpu\n"),
        (hw.join("temp1_label"), "junction\n"),
        (hw.join("temp1_input"), "50000\n"),
        (hw.join("temp2_label"), "mem\n"),
        (hw.join("temp2_input"), "60000\n"),
    ];
    for (p, c) in files {
        fs::write(&p, c).map_err(|e| format!("write {}: {e}", p.display()))?;
    }
    Ok(())
}

/// (DRM_DEVICE, HWMON) of the 1002:7550 card under a sysfs root.
pub fn find_card(root: &Path) -> Result<(PathBuf, PathBuf), String> {
    let drm = root.join("class/drm");
    let mut cards: Vec<PathBuf> = fs::read_dir(&drm)
        .map_err(|e| format!("cannot list {}: {e}", drm.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.len() > 4 && n.starts_with("card") && n[4..].chars().all(|c| c.is_ascii_digit())
        })
        .collect();
    cards.sort();
    for card in cards {
        let dev = card.join("device");
        if read_trim(&dev.join("vendor")).as_deref() != Some("0x1002")
            || read_trim(&dev.join("device")).as_deref() != Some("0x7550")
        {
            continue;
        }
        if let Ok(hws) = fs::read_dir(dev.join("hwmon")) {
            for hw in hws.filter_map(|e| e.ok().map(|e| e.path())) {
                if read_trim(&hw.join("name")).as_deref() == Some("amdgpu") {
                    return Ok((dev, hw));
                }
            }
        }
    }
    Err(format!(
        "no 1002:7550 card with an amdgpu hwmon under {}",
        drm.display()
    ))
}

struct Ctx<'a> {
    o: &'a RunOpts,
    bindir: PathBuf,
    drm: PathBuf,
    hwmon: PathBuf,
    self_exe: PathBuf,
    sysfs: PathBuf,
}

fn snapshot(ctx: &Ctx, tag: &str) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ctx.o.out.join("state.txt"))
        .map_err(|e| e.to_string())?;
    let mclk = fs::read_to_string(ctx.drm.join("pp_dpm_mclk"))
        .unwrap_or_else(|e| format!("unreadable: {e}\n"));
    let level = read_trim(&ctx.drm.join("power_dpm_force_performance_level"))
        .unwrap_or_else(|| "unreadable".into());
    write!(
        f,
        "[{tag}] t_ns={}\npower_dpm_force_performance_level: {level}\npp_dpm_mclk:\n{mclk}",
        mono_ns()
    )
    .map_err(|e| e.to_string())
}

fn read_mclk(drm: &Path) -> Option<i64> {
    star_mhz(&fs::read_to_string(drm.join("pp_dpm_mclk")).ok()?)
}

fn start_sampler(ctx: &Ctx) -> Result<Child, String> {
    let dir = ctx.o.out.join("sampler");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(dir.join("ready"));
    let mut child = Command::new(ctx.bindir.join("r9_sampler"))
        .arg(&dir)
        .arg("10")
        .env("DRM_DEVICE", &ctx.drm)
        .env("HWMON", &ctx.hwmon)
        .env("A1_SELF", &ctx.self_exe)
        .stdin(Stdio::null())
        .stdout(File::create(dir.join("stdout")).map_err(|e| e.to_string())?)
        .stderr(File::create(dir.join("stderr")).map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| format!("cannot start r9_sampler: {e}"))?;
    let t0 = Instant::now();
    while !dir.join("ready").exists() {
        if let Ok(Some(st)) = child.try_wait() {
            return Err(format!(
                "r9_sampler exited early ({st}); see {}/stderr",
                dir.display()
            ));
        }
        if t0.elapsed() > Duration::from_secs(10) {
            let _ = child.kill();
            return Err("r9_sampler wrote no ready file within 10 s".into());
        }
        sleep(Duration::from_millis(20));
    }
    Ok(child)
}

fn stop_sampler(mut child: Child) {
    // TERM, not KILL: the sampler flushes its buffer on TERM.
    let _ = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(5) {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn start_mclk(
    drm: PathBuf,
    path: PathBuf,
    stop: Arc<AtomicBool>,
) -> Result<thread::JoinHandle<()>, String> {
    let mut f = File::create(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
    writeln!(f, "t_ns,mclk_MHz").map_err(|e| e.to_string())?;
    Ok(thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let t = mono_ns();
            if let Some(m) = read_mclk(&drm) {
                let _ = writeln!(f, "{t},{m}");
            }
            sleep(Duration::from_millis(50));
        }
    }))
}

struct JobRes {
    start: i64,
    end: i64,
    rc: i32,
    guard_rc: i32,
}

fn run_job(ctx: &Ctx, id: &str, spec: &Spec) -> Result<JobRes, String> {
    let out = &ctx.o.out;
    if spec.prog == "idle" {
        let ms: u64 = spec.args[0].parse().map_err(|_| "bad idle length")?;
        let start = mono_ns();
        sleep(Duration::from_millis(ms));
        let end = mono_ns();
        fs::write(
            out.join(format!("{id}.out")),
            format!("IDLE t0_ns={start} t1_ns={end}\n"),
        )
        .map_err(|e| e.to_string())?;
        return Ok(JobRes {
            start,
            end,
            rc: 0,
            guard_rc: 0,
        });
    }
    let jobdir = out.join(id);
    fs::create_dir_all(&jobdir).map_err(|e| e.to_string())?;
    if spec.gap_ms > 0 {
        sleep(Duration::from_millis(spec.gap_ms));
    }
    let start = mono_ns();
    let mut child = Command::new(ctx.bindir.join(spec.prog))
        .args(&spec.args)
        .env("DRM_DEVICE", &ctx.drm)
        .env("HWMON", &ctx.hwmon)
        .env("A1_SELF", &ctx.self_exe)
        .stdin(Stdio::null())
        .stdout(File::create(out.join(format!("{id}.out"))).map_err(|e| e.to_string())?)
        .stderr(File::create(out.join(format!("{id}.err"))).map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", spec.prog))?;
    let mut g = Command::new(&ctx.o.guard);
    g.args(["--pid", &child.id().to_string(), "--run-dir"])
        .arg(&jobdir)
        .arg("--log")
        .arg(jobdir.join("guard.csv"));
    if let Some(ms) = ctx.o.guard_interval_ms {
        g.args(["--interval-ms", &ms.to_string()]);
    }
    if ctx.o.sysfs_root.is_some() || ctx.o.dry_run {
        g.arg("--sysfs-root").arg(&ctx.sysfs);
    }
    let guard = g
        .stdin(Stdio::null())
        .stdout(File::create(jobdir.join("guard.out")).map_err(|e| e.to_string())?)
        .stderr(File::create(jobdir.join("guard.err")).map_err(|e| e.to_string())?)
        .spawn();
    let mut guard = match guard {
        Ok(g) => g,
        Err(e) => {
            // Fail closed: never leave a GPU job running without its guard.
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("cannot start the thermal guard: {e}"));
        }
    };
    // Poll both. A guard that ends while the job still runs (a thermal stop it could not finish, a crash, a bad
    // argument) leaves the job unwatched, so the job is killed and the guard's code decides what the ladder does.
    let mut guard_done: Option<i32> = None;
    let st = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            break st;
        }
        if guard_done.is_none() {
            if let Some(g) = guard.try_wait().map_err(|e| e.to_string())? {
                let code = g.code().unwrap_or(-1);
                // The job may have ended just after the poll above, and the guard, seeing it gone, ended cleanly.
                // That is a clean job, not a lost guard (guard.wait() below returns the cached 0).
                if code == 0 {
                    if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
                        break st;
                    }
                }
                guard_done = Some(code);
                eprintln!("a1_ladder: {id}: the guard ended (exit {code}) before the job; killing the job");
                let _ = child.kill();
            }
        }
        sleep(Duration::from_millis(20));
    };
    let end = mono_ns();
    let guard_rc = match guard_done {
        // An early guard exit 0 still left the job unwatched: report it as a guard failure, not as a clean job.
        Some(0) => GUARD_LOST,
        Some(c) => c,
        None => guard
            .wait()
            .map_err(|e| e.to_string())?
            .code()
            .unwrap_or(-1),
    };
    Ok(JobRes {
        start,
        end,
        rc: st.code().unwrap_or(-1),
        guard_rc,
    })
}

fn ladder(ctx: &Ctx, plan: &[Spec]) -> Result<i32, String> {
    let out = &ctx.o.out;
    let mut jobs = File::create(out.join("jobs.tsv")).map_err(|e| e.to_string())?;
    let mut any_fail = false;
    for (i, spec) in plan.iter().enumerate() {
        let id = job_id(i, spec);
        println!("a1_ladder: {id}: {}", spec.command());
        let r = run_job(ctx, &id, spec)?;
        writeln!(
            jobs,
            "{id}\t{}\t{}\t{}\t{}",
            r.start, r.end, r.rc, r.guard_rc
        )
        .map_err(|e| e.to_string())?;
        // Any guard failure ends the ladder: a stop (4), and also a guard that could not watch its job.
        if r.guard_rc != 0 {
            let why = fs::read_to_string(out.join(&id).join("STOP")).unwrap_or_default();
            let what = if r.guard_rc == GUARD_STOP {
                "thermal guard stop".to_string()
            } else {
                format!("thermal guard failed (exit {})", r.guard_rc)
            };
            fs::write(out.join("STOPPED"), format!("job {id}: {what}\n{why}"))
                .map_err(|e| e.to_string())?;
            eprintln!("a1_ladder: {what} in {id}; the ladder ends here, its points are not used");
            return Ok(GUARD_STOP);
        }
        if r.rc != 0 || r.guard_rc != 0 {
            eprintln!("a1_ladder: {id} exit {} guard {}", r.rc, r.guard_rc);
            any_fail = true;
        }
    }
    Ok(i32::from(any_fail))
}

pub fn run(o: &RunOpts) -> Result<i32, String> {
    fs::create_dir_all(&o.out).map_err(|e| format!("create {}: {e}", o.out.display()))?;
    let out = fs::canonicalize(&o.out).map_err(|e| e.to_string())?;
    let o = &RunOpts {
        out,
        bin: o.bin.clone(),
        guard: o.guard.clone(),
        sysfs_root: o.sysfs_root.clone(),
        ..*o
    };
    let self_exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let sysfs = match (&o.sysfs_root, o.dry_run) {
        (Some(p), _) => p.clone(),
        (None, true) => o.out.join("fakesys"),
        (None, false) => PathBuf::from("/sys"),
    };
    if o.dry_run && !sysfs.join("class/drm").exists() {
        make_fake_sysfs(&sysfs)?;
    }
    let env_card = match (std::env::var_os("DRM_DEVICE"), std::env::var_os("HWMON")) {
        (Some(d), Some(h)) if !o.dry_run && o.sysfs_root.is_none() => {
            Some((PathBuf::from(d), PathBuf::from(h)))
        }
        _ => None,
    };
    let (drm, hwmon) = match env_card {
        Some(c) => c,
        None => find_card(&sysfs)?,
    };
    let bindir = if o.dry_run {
        let d = o.out.join("stubs");
        make_stubs(&d)?;
        d
    } else {
        o.bin.clone()
    };
    for p in ["r9_lat", "r9_bw", "r9_sampler"] {
        if !bindir.join(p).is_file() {
            return Err(format!(
                "{} not found (build with scripts/round9/build_round9.sh)",
                bindir.join(p).display()
            ));
        }
    }
    if !o.guard.is_file() {
        return Err(format!("thermal guard {} not found", o.guard.display()));
    }
    let ctx = Ctx {
        o,
        bindir,
        drm,
        hwmon,
        self_exe,
        sysfs,
    };
    let plan = match o.plan {
        PlanKind::Ladder => build_plan(o.repeats, if o.dry_run { 300 } else { 3000 }),
        PlanKind::B2b => build_b2b(o.repeats),
    };
    let mut tsv = String::new();
    for (i, s) in plan.iter().enumerate() {
        tsv.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            job_id(i, s),
            s.rung,
            s.declared_kib,
            s.gap_ms,
            s.command()
        ));
    }
    fs::write(o.out.join("plan.tsv"), tsv).map_err(|e| e.to_string())?;
    snapshot(&ctx, "start")?;
    let sampler = start_sampler(&ctx)?;
    let stop = Arc::new(AtomicBool::new(false));
    let mclk = start_mclk(ctx.drm.clone(), o.out.join("mclk.csv"), stop.clone());
    let (res, handle) = match mclk {
        Ok(h) => (ladder(&ctx, &plan), Some(h)),
        Err(e) => (Err(e), None),
    };
    stop.store(true, Ordering::Relaxed);
    if let Some(h) = handle {
        let _ = h.join();
    }
    stop_sampler(sampler);
    snapshot(&ctx, "end")?;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_is_abba_and_ends_with_break1() {
        let p = build_plan(3, 3000);
        let per = 6 + 1 + 6;
        assert_eq!(p.len(), 3 * per + 1);
        let rungs = |rep: usize| {
            p[rep * per..rep * per + 6]
                .iter()
                .map(|s| s.rung)
                .collect::<Vec<_>>()
        };
        assert_eq!(rungs(0), ["R0", "R1", "R2", "R4c", "R3", "R4"]);
        assert_eq!(rungs(1), ["R4", "R3", "R4c", "R2", "R1", "R0"]);
        assert_eq!(rungs(2), rungs(0));
        let last = p.last().unwrap();
        assert_eq!((last.rung, last.declared_kib), ("BRK1", 32768));
        assert_eq!(last.command(), "r9_lat lat 131072 3 random 3000");
        assert_eq!(p[1].command(), "r9_lat lat 1024 5 random 3000");
        assert_eq!(p[3].command(), "r9_lat lat 1048576 3 random 3000");
        assert_eq!(p[5].command(), "r9_bw 1048576");
        assert_eq!(p[7].command(), "r9_lat cold 32768");
        let gaps: Vec<u64> = p[7..13].iter().map(|s| s.gap_ms).collect();
        assert_eq!(gaps, GAPS_MS);
    }

    #[test]
    fn b2b_plan_is_abba() {
        let p = build_b2b(3);
        let rungs: Vec<_> = p.iter().map(|s| s.rung).collect();
        assert_eq!(rungs, ["FA", "FS", "FS", "FA", "FA", "FS"]);
        assert_eq!(p[0].command(), "r9_lat lat 16,1024,32768,1048576 5 both");
        assert_eq!(p[1].command(), "r9_lat lat 32768 5 random 3000");
    }
}
