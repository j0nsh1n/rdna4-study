//! thermal_guard: watch the RX 9070 XT (1002:7550) hotspot and memory temperatures and stop a job at the study limits.
//!
//!   thermal_guard --once [--hot-mc 95000] [--mem-mc 100000]
//!       One reading. Exit 0 when both are below the limits, 4 when either is at or above its limit,
//!       or unreadable, or the card's sensors cannot be found (fail closed, same code as run_probes.sh).
//!   thermal_guard --pid PID --run-dir DIR [--group] [--interval-ms 250] [--grace-ms 10000] [--log FILE.csv]
//!       Watch until PID exits (exit 0), or stop it: write DIR/STOP with the reason, send TERM (to the process
//!       group with --group), send KILL after the grace period if it is still alive, exit 4.
//!
//! The sensors are found by the card's PCI ids and by the hwmon labels `junction` and `mem`, never by hwmon or temp
//! numbers, which change between boots. --sysfs-root points the search at a fake tree for the tests.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread::sleep;
use std::time::{Duration, Instant};

const STOP_CODE: u8 = 4;

#[derive(Debug, Clone, PartialEq)]
struct Sensors {
    junction: PathBuf,
    mem: PathBuf,
}

#[derive(Debug, Clone, PartialEq)]
enum Verdict {
    Ok { junction_mc: i64, mem_mc: i64 },
    Stop(String),
}

fn read_trim(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

/// Finds the junction and mem inputs of the first card whose PCI ids match.
fn find_sensors(sysfs_root: &Path, vendor: &str, device: &str) -> Result<Sensors, String> {
    let drm = sysfs_root.join("class/drm");
    let mut cards: Vec<PathBuf> = fs::read_dir(&drm)
        .map_err(|e| format!("cannot list {}: {e}", drm.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.starts_with("card") && n[4..].chars().all(|c| c.is_ascii_digit()) && n.len() > 4
        })
        .collect();
    cards.sort();
    for card in cards {
        let dev = card.join("device");
        if read_trim(&dev.join("vendor")).as_deref() != Some(vendor)
            || read_trim(&dev.join("device")).as_deref() != Some(device)
        {
            continue;
        }
        let Ok(hwmons) = fs::read_dir(dev.join("hwmon")) else {
            continue;
        };
        for hw in hwmons.filter_map(|e| e.ok().map(|e| e.path())) {
            if read_trim(&hw.join("name")).as_deref() != Some("amdgpu") {
                continue;
            }
            let (mut junction, mut mem) = (None, None);
            for f in fs::read_dir(&hw)
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok().map(|e| e.path()))
            {
                let name = f
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                let Some(stem) = name.strip_suffix("_label") else {
                    continue;
                };
                if !stem.starts_with("temp") {
                    continue;
                }
                let input = hw.join(format!("{stem}_input"));
                match read_trim(&f).as_deref() {
                    Some("junction") => junction = Some(input),
                    Some("mem") => mem = Some(input),
                    _ => {}
                }
            }
            if let (Some(junction), Some(mem)) = (junction, mem) {
                return Ok(Sensors { junction, mem });
            }
        }
    }
    Err(format!(
        "no {vendor}:{device} card with amdgpu hwmon labels junction and mem under {}",
        drm.display()
    ))
}

fn read_mc(p: &Path) -> Result<i64, String> {
    let s = read_trim(p).ok_or_else(|| format!("unreadable {}", p.display()))?;
    let v: i64 = s
        .parse()
        .map_err(|_| format!("not a number in {}: {s:?}", p.display()))?;
    if v <= 0 {
        return Err(format!("implausible reading {v} in {}", p.display()));
    }
    Ok(v)
}

fn judge(s: &Sensors, hot_mc: i64, mem_mc: i64) -> Verdict {
    let j = match read_mc(&s.junction) {
        Ok(v) => v,
        Err(e) => return Verdict::Stop(format!("hotspot sensor: {e}")),
    };
    let m = match read_mc(&s.mem) {
        Ok(v) => v,
        Err(e) => return Verdict::Stop(format!("memory sensor: {e}")),
    };
    if j >= hot_mc {
        return Verdict::Stop(format!(
            "hotspot {:.1} C >= {:.1} C limit",
            j as f64 / 1000.0,
            hot_mc as f64 / 1000.0
        ));
    }
    if m >= mem_mc {
        return Verdict::Stop(format!(
            "memory {:.1} C >= {:.1} C limit",
            m as f64 / 1000.0,
            mem_mc as f64 / 1000.0
        ));
    }
    Verdict::Ok {
        junction_mc: j,
        mem_mc: m,
    }
}

/// True while PID exists and is not a zombie.
fn alive(pid: u32) -> bool {
    match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat
            .rsplit_once(')')
            .map(|(_, rest)| !rest.trim_start().starts_with('Z'))
            .unwrap_or(false),
        Err(_) => false,
    }
}

/// True while any process other than a zombie has process group PGID. A group outlives its leader: a member that
/// ignored TERM, or a child left behind when the leader exited, still holds the GPU.
fn group_alive(pgid: u32) -> bool {
    let Ok(dir) = fs::read_dir("/proc") else {
        return alive(pgid);
    };
    dir.filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
        })
        .filter_map(|e| fs::read_to_string(e.path().join("stat")).ok())
        .any(|stat| {
            let Some((_, rest)) = stat.rsplit_once(')') else {
                return false;
            };
            let mut f = rest.split_whitespace();
            let state = f.next().unwrap_or("Z");
            let _ppid = f.next();
            state != "Z" && f.next().and_then(|g| g.parse::<u32>().ok()) == Some(pgid)
        })
}

/// The job is running: its process, or with --group any member of its process group. The process itself counts in
/// group mode too: a runner's `setsid job &` returns the pid before the child has made its group.
fn running(pid: u32, group: bool) -> bool {
    if group {
        alive(pid) || group_alive(pid)
    } else {
        alive(pid)
    }
}

fn signal(pid: u32, sig: &str, group: bool) {
    // If the group does not exist yet (see `running`), the process itself still gets the signal.
    if group && alive(pid) && !group_alive(pid) {
        let _ = Command::new("kill")
            .args([&format!("-{sig}"), "--", &pid.to_string()])
            .status();
    }
    let target = if group {
        format!("-{pid}")
    } else {
        pid.to_string()
    };
    match Command::new("kill")
        .args([&format!("-{sig}"), "--", &target])
        .status()
    {
        Ok(st) if !st.success() && running(pid, group) => {
            eprintln!(
                "thermal_guard: kill -{sig} {target} failed ({st}) while the job is still running"
            )
        }
        Err(e) => eprintln!("thermal_guard: cannot run kill -{sig} {target}: {e}"),
        _ => {}
    }
}

struct Opts {
    once: bool,
    pid: Option<u32>,
    run_dir: Option<PathBuf>,
    group: bool,
    hot_mc: i64,
    mem_mc: i64,
    interval_ms: u64,
    grace_ms: u64,
    log: Option<PathBuf>,
    sysfs_root: PathBuf,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        once: false,
        pid: None,
        run_dir: None,
        group: false,
        hot_mc: 95_000,
        mem_mc: 100_000,
        interval_ms: 250,
        grace_ms: 10_000,
        log: None,
        sysfs_root: PathBuf::from("/sys"),
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--once" => o.once = true,
            "--group" => o.group = true,
            "--pid" => o.pid = Some(val()?.parse().map_err(|_| "--pid wants a number")?),
            "--run-dir" => o.run_dir = Some(PathBuf::from(val()?)),
            "--hot-mc" => o.hot_mc = val()?.parse().map_err(|_| "--hot-mc wants millidegrees")?,
            "--mem-mc" => o.mem_mc = val()?.parse().map_err(|_| "--mem-mc wants millidegrees")?,
            "--interval-ms" => {
                o.interval_ms = val()?.parse().map_err(|_| "--interval-ms wants a number")?
            }
            "--grace-ms" => o.grace_ms = val()?.parse().map_err(|_| "--grace-ms wants a number")?,
            "--log" => o.log = Some(PathBuf::from(val()?)),
            "--sysfs-root" => o.sysfs_root = PathBuf::from(val()?),
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if !o.once && (o.pid.is_none() || o.run_dir.is_none()) {
        return Err("watch mode needs --pid and --run-dir (or use --once)".into());
    }
    // kill(-0) and kill(-1) would signal the guard's own group or every process the user owns.
    if o.pid.is_some_and(|p| p <= 1) {
        return Err("--pid must be above 1".into());
    }
    if o.hot_mc <= 0 || o.mem_mc <= 0 || o.interval_ms == 0 {
        return Err("limits and interval must be positive".into());
    }
    Ok(o)
}

fn stop_job(o: &Opts, pid: u32, reason: &str) {
    let run_dir = o.run_dir.as_ref().expect("checked in parse");
    let _ = fs::create_dir_all(run_dir);
    let _ = fs::write(run_dir.join("STOP"), format!("thermal_guard: {reason}\n"));
    eprintln!("thermal_guard: STOP pid {pid}: {reason}");
    signal(pid, "TERM", o.group);
    let t0 = Instant::now();
    while running(pid, o.group) && t0.elapsed() < Duration::from_millis(o.grace_ms) {
        sleep(Duration::from_millis(50));
    }
    // In group mode KILL goes to the group whatever the leader did: members may outlive it (ESRCH is harmless).
    if o.group || alive(pid) {
        if running(pid, o.group) {
            eprintln!(
                "thermal_guard: job {pid} still running after {} ms, sending KILL",
                o.grace_ms
            );
        }
        signal(pid, "KILL", o.group);
    }
    let t1 = Instant::now();
    while running(pid, o.group) && t1.elapsed() < Duration::from_millis(2000) {
        sleep(Duration::from_millis(20));
    }
    if running(pid, o.group) {
        let msg = format!("thermal_guard: job {pid} STILL RUNNING after KILL; stop it by hand\n");
        eprint!("{msg}");
        let _ = fs::OpenOptions::new()
            .append(true)
            .open(run_dir.join("STOP"))
            .and_then(|mut f| f.write_all(msg.as_bytes()));
    }
}

fn run(o: &Opts) -> u8 {
    let sensors = match find_sensors(&o.sysfs_root, "0x1002", "0x7550") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("thermal_guard: {e}");
            if let Some(pid) = o.pid.filter(|_| !o.once) {
                stop_job(o, pid, &e);
            }
            return STOP_CODE;
        }
    };
    if o.once {
        return match judge(&sensors, o.hot_mc, o.mem_mc) {
            Verdict::Ok {
                junction_mc,
                mem_mc,
            } => {
                println!(
                    "thermal_guard: ok hotspot {} mC, memory {} mC",
                    junction_mc, mem_mc
                );
                0
            }
            Verdict::Stop(r) => {
                eprintln!("thermal_guard: {r}");
                STOP_CODE
            }
        };
    }
    let pid = o.pid.expect("checked in parse");
    let mut log = o.log.as_ref().and_then(|p| fs::File::create(p).ok());
    if let Some(f) = log.as_mut() {
        let _ = writeln!(f, "t_ms,junction_mc,mem_mc");
    }
    let t0 = Instant::now();
    while running(pid, o.group) {
        match judge(&sensors, o.hot_mc, o.mem_mc) {
            Verdict::Ok {
                junction_mc,
                mem_mc,
            } => {
                if let Some(f) = log.as_mut() {
                    let _ = writeln!(f, "{},{junction_mc},{mem_mc}", t0.elapsed().as_millis());
                }
            }
            Verdict::Stop(reason) => {
                // The reading that tripped the stop goes in the log too, as a comment row.
                if let Some(f) = log.as_mut() {
                    let _ = writeln!(f, "# {} STOP {reason}", t0.elapsed().as_millis());
                }
                stop_job(o, pid, &reason);
                return STOP_CODE;
            }
        }
        sleep(Duration::from_millis(o.interval_ms));
    }
    0
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args) {
        Ok(o) => ExitCode::from(run(&o)),
        Err(e) => {
            eprintln!("thermal_guard: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;

    /// A fake sysfs tree: card0 is another vendor's card, card3 the 9070 XT with its hwmon at a made-up number and
    /// labels on swapped temp indices, so a guard that relied on numbers would read the wrong file.
    fn fake_tree(tag: &str, junction: &str, mem: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("thermal_guard_test_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let other = root.join("class/drm/card0/device");
        fs::create_dir_all(other.join("hwmon/hwmon1")).unwrap();
        fs::write(other.join("vendor"), "0x1002\n").unwrap();
        fs::write(other.join("device"), "0x13c0\n").unwrap();
        fs::write(other.join("hwmon/hwmon1/name"), "amdgpu\n").unwrap();
        fs::write(other.join("hwmon/hwmon1/temp1_label"), "edge\n").unwrap();
        fs::write(other.join("hwmon/hwmon1/temp1_input"), "30000\n").unwrap();
        let dev = root.join("class/drm/card3/device");
        let hw = dev.join("hwmon/hwmon9");
        fs::create_dir_all(&hw).unwrap();
        fs::create_dir_all(root.join("class/drm/card3-DP-1")).unwrap();
        fs::write(dev.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev.join("device"), "0x7550\n").unwrap();
        fs::write(hw.join("name"), "amdgpu\n").unwrap();
        fs::write(hw.join("temp1_label"), "mem\n").unwrap();
        fs::write(hw.join("temp1_input"), format!("{mem}\n")).unwrap();
        fs::write(hw.join("temp2_label"), "edge\n").unwrap();
        fs::write(hw.join("temp2_input"), "40000\n").unwrap();
        fs::write(hw.join("temp3_label"), "junction\n").unwrap();
        fs::write(hw.join("temp3_input"), format!("{junction}\n")).unwrap();
        root
    }

    fn sensors(root: &Path) -> Sensors {
        find_sensors(root, "0x1002", "0x7550").unwrap()
    }

    #[test]
    fn finds_sensors_by_ids_and_labels() {
        let root = fake_tree("find", "50000", "60000");
        let s = sensors(&root);
        assert!(
            s.junction
                .ends_with("card3/device/hwmon/hwmon9/temp3_input"),
            "{s:?}"
        );
        assert!(
            s.mem.ends_with("card3/device/hwmon/hwmon9/temp1_input"),
            "{s:?}"
        );
        assert!(
            find_sensors(&root, "0x1002", "0x744c").is_err(),
            "a card that is not present must not be found"
        );
    }

    #[test]
    fn limits_are_inclusive_and_per_sensor() {
        let cases = [
            ("94999", "60000", true),
            ("95000", "60000", false),
            ("50000", "99999", true),
            ("50000", "100000", false),
        ];
        for (j, m, ok) in cases {
            let root = fake_tree(&format!("lim{j}{m}"), j, m);
            let v = judge(&sensors(&root), 95_000, 100_000);
            assert_eq!(
                matches!(v, Verdict::Ok { .. }),
                ok,
                "junction {j} mem {m}: {v:?}"
            );
        }
    }

    #[test]
    fn fails_closed_on_bad_readings() {
        for (tag, j, m) in [
            ("zero", "0", "50000"),
            ("neg", "50000", "-5000"),
            ("text", "hot", "50000"),
        ] {
            let root = fake_tree(tag, j, m);
            assert!(
                matches!(judge(&sensors(&root), 95_000, 100_000), Verdict::Stop(_)),
                "{tag}"
            );
        }
        let root = fake_tree("gone", "50000", "50000");
        let s = sensors(&root);
        fs::remove_file(&s.mem).unwrap();
        assert!(
            matches!(judge(&s, 95_000, 100_000), Verdict::Stop(_)),
            "missing mem input must stop"
        );
    }

    fn opts(root: &Path, extra: &[&str]) -> Opts {
        let mut args: Vec<String> = vec![
            "--sysfs-root".into(),
            root.to_str().unwrap().into(),
            "--interval-ms".into(),
            "20".into(),
            "--grace-ms".into(),
            "2000".into(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        parse(&args).unwrap()
    }

    fn watch(
        tag: &str,
        junction: &str,
        mem: &str,
        job_secs: &str,
        extra: &[&str],
    ) -> (u8, PathBuf, bool) {
        let root = fake_tree(tag, junction, mem);
        let run_dir = root.join("run");
        let mut job = Command::new("sleep")
            .arg(job_secs)
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let pid = job.id().to_string();
        let mut args = vec!["--pid", &pid, "--run-dir", run_dir.to_str().unwrap()];
        args.extend_from_slice(extra);
        // Reap the child on a thread so it does not linger as a zombie while the guard watches it.
        let waiter = std::thread::spawn(move || job.wait().unwrap().code().is_none());
        let code = run(&opts(&root, &args));
        (code, run_dir, waiter.join().unwrap())
    }

    /// Runs `sh -c script` as the leader of a new process group, under the guard with --group (or without, for the
    /// break). Returns the guard's code and whether any member of the group was left running; leftovers are killed.
    fn watch_group(tag: &str, mem: &str, script: &str, group: bool) -> (u8, bool) {
        use std::os::unix::process::CommandExt;
        let root = fake_tree(tag, "50000", mem);
        let run_dir = root.join("run");
        let mut job = Command::new("sh")
            .args(["-c", script])
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = job.id();
        let pid_s = pid.to_string();
        let waiter = std::thread::spawn(move || {
            let _ = job.wait();
        });
        // Let the shell fork its child first, so the guard never meets a group that holds only the leader.
        sleep(Duration::from_millis(100));
        let mut args = vec![
            "--pid",
            &pid_s,
            "--run-dir",
            run_dir.to_str().unwrap(),
            "--grace-ms",
            "300",
        ];
        if group {
            args.push("--group");
        }
        let code = run(&opts(&root, &args));
        waiter.join().unwrap();
        sleep(Duration::from_millis(100));
        let left = group_alive(pid);
        signal(pid, "KILL", true);
        (code, left)
    }

    #[test]
    fn group_mode_watches_a_job_before_it_has_made_its_group() {
        // The job makes its own group only after 0.3 s, as `setsid` does when a runner starts it in the background.
        // The guard, started at once, must still wait for it instead of finding no group and returning.
        let root = fake_tree("grp_late", "50000", "50000");
        let run_dir = root.join("run");
        let mut job = Command::new("sh")
            .args(["-c", "sleep 0.3; exec setsid sleep 1"])
            .spawn()
            .unwrap();
        let pid = job.id().to_string();
        let waiter = std::thread::spawn(move || {
            let _ = job.wait();
        });
        let t0 = Instant::now();
        let code = run(&opts(
            &root,
            &[
                "--pid",
                &pid,
                "--run-dir",
                run_dir.to_str().unwrap(),
                "--group",
            ],
        ));
        let took = t0.elapsed();
        waiter.join().unwrap();
        assert_eq!(code, 0);
        assert!(
            took >= Duration::from_millis(1100),
            "the guard returned after {took:?}, before the job ended"
        );
    }

    #[test]
    fn group_mode_stops_a_hot_job_before_it_has_made_its_group() {
        // A hot card at once, and a job that makes its group only after 0.3 s: TERM to the group would find no group,
        // so the process itself must get it, ending the job long before the 5 s grace period would.
        let root = fake_tree("grp_late_hot", "50000", "100000");
        let run_dir = root.join("run");
        let mut job = Command::new("sh")
            .args(["-c", "sleep 0.3; exec setsid sleep 30"])
            .spawn()
            .unwrap();
        let pid = job.id().to_string();
        let waiter = std::thread::spawn(move || {
            let _ = job.wait();
        });
        let t0 = Instant::now();
        let code = run(&opts(
            &root,
            &[
                "--pid",
                &pid,
                "--run-dir",
                run_dir.to_str().unwrap(),
                "--group",
                "--grace-ms",
                "5000",
            ],
        ));
        let took = t0.elapsed();
        waiter.join().unwrap();
        assert_eq!(code, 4);
        assert!(
            took < Duration::from_millis(2000),
            "the job ended only after {took:?}: TERM missed it"
        );
    }

    #[test]
    fn group_members_that_ignore_term_are_killed() {
        // The leader dies on TERM; a member that ignores TERM outlives it. Only a KILL sent to the group after the
        // grace period, whatever the leader did, removes it.
        let (code, left) = watch_group(
            "grp_ignore",
            "100000",
            "sh -c \"trap '' TERM; exec sleep 30\" & sleep 30",
            true,
        );
        assert_eq!(code, 4);
        assert!(!left, "a member that ignores TERM must be killed");
    }

    #[test]
    fn group_outliving_its_leader_is_watched_and_stopped() {
        // The leader exits at once and leaves a child in the group: the guard must keep watching and stop the child.
        let (code, left) = watch_group("grp_orphan", "100000", "sleep 30 & exit 0", true);
        assert_eq!(code, 4);
        assert!(!left, "the child left behind by the leader must be stopped");
    }

    #[test]
    fn group_control_cool_job_waits_for_every_member() {
        let (code, left) = watch_group("grp_cool", "50000", "sleep 0.4 & exit 0", true);
        assert_eq!(code, 0, "a cool group ends by itself");
        assert!(!left);
    }

    #[test]
    fn break_pid_mode_misses_the_child_left_behind() {
        // Without --group the guard sees only the leader: whether it catches the leader before it exits (TERM to the
        // leader only, exit 4) or not (exit 0), the hot child keeps running. This is why runners that start more than one
        // process must use --group.
        let (_code, left) = watch_group("grp_break", "100000", "sleep 30 & sleep 0.2", false);
        assert!(left, "pid mode must not see the child");
    }

    #[test]
    fn hot_memory_stops_the_job() {
        let (code, run_dir, killed) = watch("memhot", "50000", "100000", "30", &[]);
        assert_eq!(code, 4);
        assert!(killed, "the job must end by a signal");
        let stop = fs::read_to_string(run_dir.join("STOP")).unwrap();
        assert!(stop.contains("memory 100.0 C"), "{stop}");
    }

    #[test]
    fn hot_junction_stops_the_job() {
        let (code, run_dir, killed) = watch("junhot", "95000", "50000", "30", &[]);
        assert_eq!(code, 4);
        assert!(killed);
        assert!(fs::read_to_string(run_dir.join("STOP"))
            .unwrap()
            .contains("hotspot 95.0 C"));
    }

    #[test]
    fn control_cool_job_runs_to_the_end() {
        let (code, run_dir, killed) = watch("cool", "50000", "50000", "0.3", &[]);
        assert_eq!(code, 0);
        assert!(!killed);
        assert!(!run_dir.join("STOP").exists());
    }

    #[test]
    fn break_raised_memory_limit_lets_the_hot_job_run() {
        // The same hot-memory tree with the memory limit moved to 200 C: the job must now finish on its own. This shows
        // the stop above comes from the memory comparison and not from something else in the tree.
        let (code, run_dir, killed) = watch(
            "membreak",
            "50000",
            "100000",
            "0.3",
            &["--mem-mc", "200000"],
        );
        assert_eq!(code, 0);
        assert!(!killed);
        assert!(!run_dir.join("STOP").exists());
    }

    #[test]
    fn once_mode_exit_codes() {
        let cool = fake_tree("once_ok", "50000", "50000");
        let hot = fake_tree("once_hot", "50000", "100000");
        let once = |root: &Path| run(&opts(root, &["--once"]));
        assert_eq!(once(&cool), 0);
        assert_eq!(once(&hot), 4);
        let empty =
            std::env::temp_dir().join(format!("thermal_guard_test_empty_{}", std::process::id()));
        fs::create_dir_all(empty.join("class/drm")).unwrap();
        assert_eq!(once(&empty), 4, "no card found must fail closed");
    }

    #[test]
    fn pid_zero_and_one_are_refused() {
        for p in ["0", "1"] {
            let a: Vec<String> = ["--pid", p, "--run-dir", "x"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert!(parse(&a).is_err(), "--pid {p} must be refused");
        }
        let a: Vec<String> = ["--pid", "2", "--run-dir", "x"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse(&a).is_ok(), "control: --pid 2 parses");
    }
}
