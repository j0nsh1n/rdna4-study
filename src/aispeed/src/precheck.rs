//! Read-only checks run before a job: nothing here writes, signals or kills.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::Value;

use crate::types::{DeviceFiles, Settings, TuneKeys};

pub fn read_settings(
    dev: &Path,
    hwmon: &Path,
    files: &DeviceFiles,
    keys: &TuneKeys,
) -> Result<Settings, String> {
    let vendor = read_trimmed(&dev.join(&files.vendor))?;
    let device = read_trimmed(&dev.join(&files.device))?;
    let perf_level = read_trimmed(&dev.join(&files.perf_level))?;
    let cap_text = read_trimmed(&hwmon.join(&files.power_cap))?;
    let cap_uw: u64 = cap_text
        .parse()
        .map_err(|_| format!("cannot parse power cap {cap_text:?} as microwatts"))?;
    // The driver reports microwatts; the settings type is whole watts.
    let power_cap_w = u32::try_from(cap_uw.saturating_add(500_000) / 1_000_000)
        .map_err(|_| format!("power cap {cap_uw} uW is too large"))?;
    let tune = read_text(&dev.join(&files.tune))?;
    let (clock_offset_mhz, volt_offset_mv, mem_clock_max_mhz) = parse_tune(&tune, keys)?;
    Ok(Settings {
        vendor,
        device,
        power_cap_w,
        perf_level,
        clock_offset_mhz,
        volt_offset_mv,
        mem_clock_max_mhz,
    })
}

/// One message per field that differs.
pub fn check_settings(got: &Settings, want: &Settings) -> Vec<String> {
    let mut out = Vec::new();
    macro_rules! field {
        ($name:ident) => {
            if got.$name != want.$name {
                out.push(format!(
                    "{}: got {:?}, want {:?}",
                    stringify!($name),
                    got.$name,
                    want.$name
                ));
            }
        };
    }
    field!(vendor);
    field!(device);
    field!(power_cap_w);
    field!(perf_level);
    field!(clock_offset_mhz);
    field!(volt_offset_mv);
    field!(mem_clock_max_mhz);
    out
}

/// Processes whose name, argv[0] or an argument matches `names` or `suffixes`. A name or argument whose last path part
/// is one of `allowed` (case-insensitive) never matches, and the scan goes on to the next argument.
pub fn blocking_processes(
    proc_dir: &Path,
    names: &[&str],
    suffixes: &[&str],
    allowed: &[&str],
) -> Result<Vec<(u32, String)>, String> {
    let entries = fs::read_dir(proc_dir)
        .map_err(|error| format!("cannot read {}: {error}", proc_dir.display()))?;
    let mut found = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => continue,
        };
        let pid = match entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        {
            Some(pid) => pid,
            None => continue,
        };
        if pid == std::process::id() {
            continue;
        }
        let dir = entry.path();
        // A process that exits between listing and reading is not an error.
        let comm_bytes = match fs::read(dir.join("comm")) {
            Ok(bytes) => bytes,
            Err(_) => continue,
        };
        let cmdline = match fs::read(dir.join("cmdline")) {
            Ok(bytes) => bytes,
            Err(_) => continue,
        };
        let comm = String::from_utf8_lossy(&comm_bytes);
        let comm = comm.trim();
        let argv: Vec<String> = cmdline
            .split(|byte| *byte == 0)
            .filter(|arg| !arg.is_empty())
            .map(|arg| String::from_utf8_lossy(arg).into_owned())
            .collect();

        let base = argv
            .first()
            .map(|argv0| argv0.rsplit(['/', '\\']).next().unwrap_or(argv0));
        let matched = [Some(comm), base]
            .into_iter()
            .flatten()
            .find(|name| name_matches(name, names) && !is_listed(name, allowed))
            .or_else(|| {
                argv.iter()
                    .map(String::as_str)
                    .find(|item| suffix_matches(item, suffixes) && !is_listed(item, allowed))
            });
        if let Some(text) = matched {
            found.push((pid, text.to_string()));
        }
    }
    found.sort_by_key(|(pid, _)| *pid);
    Ok(found)
}

pub fn count_matches(log: &str, must: &str, any: &[&str]) -> usize {
    if any.is_empty() {
        return 0;
    }
    let must = must.to_ascii_lowercase();
    let any: Vec<String> = any.iter().map(|item| item.to_ascii_lowercase()).collect();
    log.lines()
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            lower.contains(must.as_str()) && any.iter().any(|item| lower.contains(item.as_str()))
        })
        .count()
}

pub fn mem_used_mib(dev: &Path, file: &str) -> Option<u64> {
    let text = fs::read_to_string(dev.join(file)).ok()?;
    let bytes: u64 = text.trim().parse().ok()?;
    Some(bytes / (1024 * 1024))
}

pub fn busy_median(dev: &Path, file: &str, n: u32, every: Duration) -> Option<u32> {
    if n == 0 {
        return None;
    }
    let path = dev.join(file);
    let mut samples = Vec::with_capacity(n as usize);
    for index in 0..n {
        if index > 0 {
            std::thread::sleep(every);
        }
        let text = fs::read_to_string(&path).ok()?;
        samples.push(text.trim().parse::<u32>().ok()?);
    }
    median(samples)
}

pub fn mem_available_gb(meminfo: &Path) -> Option<u64> {
    let text = fs::read_to_string(meminfo).ok()?;
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        if fields.next() == Some("MemAvailable:") {
            let kb: u64 = fields.next()?.parse().ok()?;
            return Some(kb / (1024 * 1024));
        }
    }
    None
}

/// Names a local server says it holds, asked through `curl`. Exit 7 (could not connect) means
/// no server; every other failure is an error.
pub fn loaded_names(curl: &Path, url: &str, list_key: &str) -> Result<Vec<String>, String> {
    let out = Command::new(curl)
        .args(["-sf", "--max-time", "2", url])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("cannot run {}: {error}", curl.display()))?;
    match out.status.code() {
        Some(0) => parse_loaded(&out.stdout, list_key),
        Some(7) => Ok(Vec::new()),
        _ => Err(format!("{} {url}: {}", curl.display(), out.status)),
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
}

fn read_trimmed(path: &Path) -> Result<String, String> {
    Ok(read_text(path)?.trim().to_string())
}

fn parse_tune(text: &str, keys: &TuneKeys) -> Result<(i32, i32, u32), String> {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut clock = None;
    let mut volt = None;
    let mut mem = None;
    let mut index = 0;
    while index < lines.len() {
        let name = match header_name(lines[index]) {
            Some(name) => name,
            None => {
                index += 1;
                continue;
            }
        };
        if name == keys.clock_offset.as_str() && clock.is_none() {
            let value = following_value(&lines, index + 1)
                .ok_or_else(|| format!("no value after {} header", keys.clock_offset))?;
            clock = Some(parse_signed(value, "mhz")?);
        } else if name == keys.mem_clock.as_str() && mem.is_none() {
            let mut best: Option<(u32, u32)> = None;
            for &line in &lines[index + 1..] {
                if header_name(line).is_some() {
                    break;
                }
                if let Some((number, mhz)) = parse_mem_entry(line) {
                    if best.is_none_or(|(best_number, _)| number > best_number) {
                        best = Some((number, mhz));
                    }
                }
            }
            let (_, mhz) =
                best.ok_or_else(|| format!("no entry under {} header", keys.mem_clock))?;
            mem = Some(mhz);
        } else if name == keys.volt_offset.as_str() && volt.is_none() {
            let value = following_value(&lines, index + 1)
                .ok_or_else(|| format!("no value after {} header", keys.volt_offset))?;
            volt = Some(parse_signed(value, "mv")?);
        }
        index += 1;
    }
    let clock = clock.ok_or_else(|| format!("section {} missing", keys.clock_offset))?;
    let volt = volt.ok_or_else(|| format!("section {} missing", keys.volt_offset))?;
    let mem = mem.ok_or_else(|| format!("section {} missing", keys.mem_clock))?;
    Ok((clock, volt, mem))
}

fn header_name(line: &str) -> Option<&str> {
    let name = line.strip_suffix(':')?;
    if name.is_empty() || name.contains(':') {
        return None;
    }
    Some(name)
}

fn following_value<'a>(lines: &[&'a str], from: usize) -> Option<&'a str> {
    let line = lines
        .get(from..)?
        .iter()
        .copied()
        .find(|item| !item.is_empty())?;
    if header_name(line).is_some() {
        None
    } else {
        Some(line)
    }
}

fn parse_signed(value: &str, unit: &str) -> Result<i32, String> {
    let lower = value.trim().to_ascii_lowercase();
    let number = lower
        .strip_suffix(unit)
        .ok_or_else(|| format!("expected a {unit} value, got {value:?}"))?;
    number
        .trim()
        .parse::<i32>()
        .map_err(|_| format!("cannot parse {value:?} as {unit}"))
}

fn parse_mem_entry(line: &str) -> Option<(u32, u32)> {
    let (number, value) = line.split_once(':')?;
    let number = number.trim().parse::<u32>().ok()?;
    let lower = value.trim().to_ascii_lowercase();
    let mhz = lower.strip_suffix("mhz")?.trim().parse::<u32>().ok()?;
    Some((number, mhz))
}

/// A name ending in `*` matches as a prefix. Case is ignored.
fn name_matches(candidate: &str, names: &[&str]) -> bool {
    let lower = candidate.to_ascii_lowercase();
    names.iter().any(|name| match name.strip_suffix('*') {
        Some(prefix) => lower.starts_with(&prefix.to_ascii_lowercase()),
        None => lower == name.to_ascii_lowercase(),
    })
}

fn is_listed(item: &str, list: &[&str]) -> bool {
    let base = item.rsplit(['/', '\\']).next().unwrap_or(item);
    list.iter().any(|entry| base.eq_ignore_ascii_case(entry))
}

fn suffix_matches(item: &str, suffixes: &[&str]) -> bool {
    let lower = item.to_ascii_lowercase();
    suffixes
        .iter()
        .any(|suffix| lower.ends_with(suffix.to_ascii_lowercase().as_str()))
}

fn median(mut values: Vec<u32>) -> Option<u32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[middle])
    } else {
        let sum = u64::from(values[middle - 1]) + u64::from(values[middle]);
        Some(sum.div_ceil(2) as u32)
    }
}

fn parse_loaded(body: &[u8], list_key: &str) -> Result<Vec<String>, String> {
    let value: Value =
        serde_json::from_slice(body).map_err(|error| format!("bad JSON body: {error}"))?;
    let list = value
        .get(list_key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("body has no array {list_key:?}"))?;
    list.iter()
        .map(|item| {
            item.get("name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("entry in {list_key:?} has no string name"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testdir::TempDir;
    use std::os::unix::fs::PermissionsExt;

    const TUNE: &str = "\
CLOCK_OFFSET:
25Mhz
MEM_CLOCK:
0: 100Mhz
1: 1000MHz
RANGE:
CLOCK_OFFSET:    -500Mhz       500Mhz
MEM_CLOCK:      100Mhz       1200Mhz
VOLT_OFFSET:    -100mv          0mv
VOLT_OFFSET:
-10mV
";

    fn write_text(path: &Path, text: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, text).unwrap();
    }

    fn sample_files() -> DeviceFiles {
        DeviceFiles {
            vendor: "vendor".to_string(),
            device: "device".to_string(),
            power_cap: "power1_cap".to_string(),
            perf_level: "perf".to_string(),
            tune: "tune".to_string(),
        }
    }

    fn sample_keys() -> TuneKeys {
        TuneKeys {
            clock_offset: "CLOCK_OFFSET".to_string(),
            mem_clock: "MEM_CLOCK".to_string(),
            volt_offset: "VOLT_OFFSET".to_string(),
        }
    }

    fn write_side_files(dev: &Path, hwmon: &Path) {
        write_text(&dev.join("vendor"), "amd\n");
        write_text(&dev.join("device"), "0x1\n");
        write_text(&dev.join("perf"), "auto\n");
        write_text(&hwmon.join("power1_cap"), "1000000\n");
    }

    fn base_settings() -> Settings {
        Settings {
            vendor: "amd".to_string(),
            device: "0x73af".to_string(),
            power_cap_w: 200,
            perf_level: "high".to_string(),
            clock_offset_mhz: 25,
            volt_offset_mv: -10,
            mem_clock_max_mhz: 1000,
        }
    }

    #[test]
    fn reads_settings_from_fake_tree() {
        let tmp = TempDir::new("settings");
        let dev = tmp.path().join("dev");
        let hwmon = tmp.path().join("hwmon");
        write_text(&dev.join("vendor"), "Advanced Micro Devices\n");
        write_text(&dev.join("device"), " 0x73af \n");
        write_text(&dev.join("perf"), "high\n");
        write_text(&hwmon.join("power1_cap"), "1500000\n");
        write_text(&dev.join("tune"), TUNE);

        let got = read_settings(&dev, &hwmon, &sample_files(), &sample_keys()).unwrap();
        let want = Settings {
            vendor: "Advanced Micro Devices".to_string(),
            device: "0x73af".to_string(),
            power_cap_w: 2,
            perf_level: "high".to_string(),
            clock_offset_mhz: 25,
            volt_offset_mv: -10,
            mem_clock_max_mhz: 1000,
        };
        assert_eq!(got, want);

        write_text(&hwmon.join("power1_cap"), "220600000\n");
        let got = read_settings(&dev, &hwmon, &sample_files(), &sample_keys()).unwrap();
        assert_eq!(got.power_cap_w, 221);
    }

    #[test]
    fn missing_file_is_an_error() {
        let tmp = TempDir::new("missing-file");
        let dev = tmp.path().join("dev");
        let hwmon = tmp.path().join("hwmon");
        write_side_files(&dev, &hwmon);
        assert!(read_settings(&dev, &hwmon, &sample_files(), &sample_keys()).is_err());
    }

    #[test]
    fn unreadable_file_is_an_error() {
        let tmp = TempDir::new("unreadable-file");
        let dev = tmp.path().join("dev");
        let hwmon = tmp.path().join("hwmon");
        write_side_files(&dev, &hwmon);
        // A directory in place of the file cannot be read as text.
        fs::create_dir_all(dev.join("tune")).unwrap();
        assert!(read_settings(&dev, &hwmon, &sample_files(), &sample_keys()).is_err());
    }

    #[test]
    fn missing_section_is_an_error() {
        let tmp = TempDir::new("missing-section");
        let dev = tmp.path().join("dev");
        let hwmon = tmp.path().join("hwmon");
        write_side_files(&dev, &hwmon);
        write_text(
            &dev.join("tune"),
            "CLOCK_OFFSET:\n25Mhz\nMEM_CLOCK:\n0: 100Mhz\n1: 1000MHz\n",
        );
        assert!(read_settings(&dev, &hwmon, &sample_files(), &sample_keys()).is_err());
    }

    #[test]
    fn unparsable_value_is_an_error() {
        let tmp = TempDir::new("unparsable");
        let dev = tmp.path().join("dev");
        let hwmon = tmp.path().join("hwmon");
        write_side_files(&dev, &hwmon);
        write_text(
            &dev.join("tune"),
            "CLOCK_OFFSET:\n25watts\nMEM_CLOCK:\n0: 100Mhz\nVOLT_OFFSET:\n-10mV\n",
        );
        assert!(read_settings(&dev, &hwmon, &sample_files(), &sample_keys()).is_err());
    }

    #[test]
    fn check_settings_reports_each_wrong_field() {
        let base = base_settings();
        assert!(check_settings(&base, &base).is_empty());

        let mut cases: Vec<(&str, Settings)> = Vec::new();
        let mut changed = base.clone();
        changed.vendor = "other".to_string();
        cases.push(("vendor", changed));
        let mut changed = base.clone();
        changed.device = "0x1234".to_string();
        cases.push(("device", changed));
        let mut changed = base.clone();
        changed.power_cap_w = 201;
        cases.push(("power_cap_w", changed));
        let mut changed = base.clone();
        changed.perf_level = "low".to_string();
        cases.push(("perf_level", changed));
        let mut changed = base.clone();
        changed.clock_offset_mhz = 26;
        cases.push(("clock_offset_mhz", changed));
        let mut changed = base.clone();
        changed.volt_offset_mv = 0;
        cases.push(("volt_offset_mv", changed));
        let mut changed = base.clone();
        changed.mem_clock_max_mhz = 1200;
        cases.push(("mem_clock_max_mhz", changed));

        for (field, got) in cases {
            let messages = check_settings(&got, &base);
            assert_eq!(messages.len(), 1, "field {field}");
            assert!(
                messages[0].contains(field),
                "{:?} lacks {field}",
                messages[0]
            );
        }

        let mut got = base.clone();
        got.power_cap_w = 201;
        let messages = check_settings(&got, &base);
        assert!(messages[0].contains("201") && messages[0].contains("200"));
    }

    fn make_proc(proc_dir: &Path, pid: u32, comm: &str, argv: &[&str]) {
        let dir = proc_dir.join(pid.to_string());
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("comm"), format!("{comm}\n")).unwrap();
        let mut cmdline = Vec::new();
        for arg in argv {
            cmdline.extend_from_slice(arg.as_bytes());
            cmdline.push(0);
        }
        fs::write(dir.join("cmdline"), cmdline).unwrap();
    }

    fn pids(found: &[(u32, String)]) -> Vec<u32> {
        found.iter().map(|(pid, _)| *pid).collect()
    }

    #[test]
    fn blocking_processes_matches_names_and_suffixes() {
        let tmp = TempDir::new("procs");
        let proc_dir = tmp.path().join("proc");
        fs::create_dir_all(&proc_dir).unwrap();
        make_proc(
            &proc_dir,
            4_000_000_001,
            "benchrun",
            &["benchrun", "--flag"],
        );
        make_proc(
            &proc_dir,
            4_000_000_002,
            "benchrun-worker",
            &["benchrun-worker"],
        );
        make_proc(
            &proc_dir,
            4_000_000_003,
            "python.exe",
            &["C:\\tools\\stress.exe", "--x"],
        );
        make_proc(
            &proc_dir,
            4_000_000_004,
            "runner",
            &["runner", "--device", "board.sim"],
        );
        make_proc(&proc_dir, 4_000_000_005, "idle", &["idle"]);
        make_proc(
            &proc_dir,
            4_000_000_007,
            "dxc.exe",
            &["Z:\\opt\\dxc-shim\\bin\\DXC.EXE", "-T", "cs_6_6"],
        );
        make_proc(
            &proc_dir,
            4_000_000_008,
            "wrapper",
            &["wrapper", "/tools/dxc.exe", "C:\\games\\Cyberpunk2077.exe"],
        );
        make_proc(&proc_dir, std::process::id(), "benchrun", &["benchrun"]);
        // comm exists but cmdline is gone, as when a process exits mid-scan.
        let gone = proc_dir.join("4000000006");
        fs::create_dir_all(&gone).unwrap();
        fs::write(gone.join("comm"), "benchrun\n").unwrap();
        fs::create_dir_all(proc_dir.join("notes")).unwrap();

        let exact = blocking_processes(&proc_dir, &["benchrun"], &[], &[]).unwrap();
        assert_eq!(pids(&exact), vec![4_000_000_001]);
        assert!(exact[0].1.eq_ignore_ascii_case("benchrun"));

        let prefix = blocking_processes(&proc_dir, &["benchrun*"], &[], &[]).unwrap();
        assert_eq!(pids(&prefix), vec![4_000_000_001, 4_000_000_002]);

        let argv0 = blocking_processes(&proc_dir, &["stress.exe"], &[], &[]).unwrap();
        assert_eq!(pids(&argv0), vec![4_000_000_003]);

        let suffix = blocking_processes(&proc_dir, &[], &[".sim"], &[]).unwrap();
        assert_eq!(pids(&suffix), vec![4_000_000_004]);

        let none = blocking_processes(&proc_dir, &["absent"], &[".absent"], &[]).unwrap();
        assert!(none.is_empty());

        let tools = &["dxc.exe", "dxil_asm.exe"];
        let games = blocking_processes(&proc_dir, &["dxc.exe"], &[".exe"], tools).unwrap();
        assert_eq!(pids(&games), vec![4_000_000_003, 4_000_000_008]);
        assert_eq!(games[1].1, "C:\\games\\Cyberpunk2077.exe");
        let unlisted = blocking_processes(&proc_dir, &[], &[".exe"], &[]).unwrap();
        assert_eq!(
            pids(&unlisted),
            vec![4_000_000_003, 4_000_000_007, 4_000_000_008]
        );

        assert!(blocking_processes(&tmp.path().join("missing"), &[], &[], &[]).is_err());
    }

    #[test]
    fn count_matches_needs_both_parts() {
        let log = "Error: unit7 hung\nInfo: unit7 ready\nERROR: other\nplain unit7 line\n";
        assert_eq!(count_matches(log, "error", &["unit7"]), 1);
        assert_eq!(count_matches(log, "unit7", &["info", "error"]), 2);
        assert_eq!(count_matches(log, "error", &[]), 0);
    }

    #[test]
    fn mem_used_reads_bytes_as_mib() {
        let tmp = TempDir::new("memused");
        let dev = tmp.path();
        write_text(&dev.join("used"), "52428800\n");
        assert_eq!(mem_used_mib(dev, "used"), Some(50));
        write_text(&dev.join("used"), "52428801\n");
        assert_eq!(mem_used_mib(dev, "used"), Some(50));
        write_text(&dev.join("bad"), "lots\n");
        assert_eq!(mem_used_mib(dev, "bad"), None);
        assert_eq!(mem_used_mib(dev, "missing"), None);
    }

    #[test]
    fn busy_median_handles_edges() {
        assert_eq!(median(Vec::new()), None);
        assert_eq!(median(vec![30, 10, 20]), Some(20));
        assert_eq!(median(vec![10, 11]), Some(11));
        assert_eq!(median(vec![10, 13]), Some(12));

        let tmp = TempDir::new("busy");
        let dev = tmp.path();
        write_text(&dev.join("busy"), "42\n");
        assert_eq!(busy_median(dev, "busy", 1, Duration::ZERO), Some(42));
        assert_eq!(busy_median(dev, "busy", 0, Duration::ZERO), None);
        assert_eq!(busy_median(dev, "missing", 1, Duration::ZERO), None);
    }

    #[test]
    fn mem_available_reads_meminfo() {
        let tmp = TempDir::new("meminfo");
        let path = tmp.path().join("meminfo");
        write_text(
            &path,
            "MemTotal:       16384000 kB\nMemAvailable:    8388608 kB\n",
        );
        assert_eq!(mem_available_gb(&path), Some(8));

        write_text(&path, "MemTotal: 100 kB\n");
        assert_eq!(mem_available_gb(&path), None);
        assert_eq!(mem_available_gb(&tmp.path().join("missing")), None);
    }

    /// The live layout: the range block sits between the memory and voltage sections.
    #[test]
    fn stock_tune_text_with_the_range_block_before_the_voltage_offset() {
        let text = "OD_SCLK_OFFSET:\n0Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1259MHz\nOD_RANGE:\n\
                    SCLK_OFFSET:    -500Mhz       1000Mhz\nMCLK:      97Mhz       1500Mhz\n\
                    VDDGFX_OFFSET:    -200mv          0mv\nOD_VDDGFX_OFFSET:\n0mV\n";
        let keys = TuneKeys {
            clock_offset: "OD_SCLK_OFFSET".to_string(),
            mem_clock: "OD_MCLK".to_string(),
            volt_offset: "OD_VDDGFX_OFFSET".to_string(),
        };
        assert_eq!(parse_tune(text, &keys), Ok((0, 0, 1259)));
    }

    #[test]
    fn a_ring_timeout_and_reset_count_as_three_lines() {
        let log = "\
Dec 06 02:38:28 host kernel: amdgpu 0000:03:00.0: ring gfx_0.0.0 timeout, signaled seq=1, emitted seq=3
Dec 06 02:38:28 host kernel: amdgpu 0000:03:00.0: Starting gfx_0.0.0 ring reset
Dec 06 02:38:28 host kernel: amdgpu 0000:03:00.0: Ring gfx_0.0.0 reset succeeded
Dec 06 02:38:29 host kernel: amdgpu 0000:09:00.0: ring gfx_0.0.0 timeout
Dec 06 02:38:30 host kernel: amdgpu 0000:03:00.0: ring sdma0 test passed
";
        let any = ["timeout", "reset", "VRAM is lost", "device lost"];
        assert_eq!(count_matches(log, "amdgpu 0000:03:00.0", &any), 3);
    }

    /// A stand-in `curl`: prints `body` and exits `code`.
    fn fake_curl(dir: &TempDir, body: &str, code: i32) -> std::path::PathBuf {
        let path = dir.join(&format!("curl-{code}-{}", body.len()));
        write_text(
            &path,
            &format!("#!/bin/sh\ncat <<'EOF'\n{body}\nEOF\nexit {code}\n"),
        );
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn loaded_names_follows_the_curl_exit_status() {
        let tmp = TempDir::new("curl");
        let ask =
            |body: &str, code| loaded_names(&fake_curl(&tmp, body, code), "http://x/ps", "models");
        let good = r#"{"models": [{"name": "one"}, {"name": "two"}], "extra": true}"#;
        assert_eq!(ask(good, 0), Ok(vec!["one".to_string(), "two".to_string()]));
        assert!(ask(r#"{"models": "not a list"}"#, 0).is_err());
        assert_eq!(ask("", 7), Ok(Vec::new()));
        assert!(ask(good, 22).is_err());
        assert!(ask("", 28).is_err());
        assert!(loaded_names(&tmp.join("absent"), "http://x/ps", "models").is_err());
    }
}
