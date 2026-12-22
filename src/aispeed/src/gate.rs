//! Wiring around one job: the card (found by ids, read back, checked before each start), the
//! job line the external runner gets, the row each start leaves behind, and `aispeed hold`,
//! the wrapper that runs inside the job after the runner has taken the lock.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread::sleep;
use std::time::{Duration, SystemTime};

use crate::adapter::{self, DEFAULT_REPS, MIN_WARMUPS};
use crate::apply::{self, Applied};
use crate::compare::quality_verdict;
use crate::hold::hold;
use crate::jobs::run_job;
use crate::llamacpp::{self, Tools, WARMUP_DROP};
use crate::parse::{batched, bench, quality};
use crate::precheck::{
    blocking_processes, busy_median, check_settings, count_matches, loaded_names, mem_available_gb,
    mem_used_mib, read_settings,
};
use crate::rows::{append_jsonl, finalize};
use crate::samples;
use crate::types::{
    ArmLabel, Columns, DecodeMethod, DeviceFiles, InvalidReason, JobOutcome, JobSpec, Limits, Row,
    Sample, Settings, Status, Task, Tier, TuneKeys, Verdict, Window, WindowKind, WindowSummary,
    DRAIN_SECS, MIN_MODE_SHARE, MIN_WINDOW_SAMPLES,
};
use crate::{rfc3339, Attempt, Env, LoadedArm, LoadedCell, Step};

pub const DRM_ROOT: &str = "/sys/class/drm";
pub const PROC_ROOT: &str = "/proc";
pub const MEMINFO: &str = "/proc/meminfo";
pub const CURL: &str = "curl";
pub const OLLAMA_PS: &str = "http://127.0.0.1:11434/api/ps";
/// Recorded on a row when the runner's `.meta` names no lock.
pub const LOCK_UNKNOWN: &str = "unknown";
pub const VENDOR_AMD: &str = "0x1002";
pub const DEVICE_RX9070XT: &str = "0x7550";
/// Largest median `gpu_busy_percent` before a start is refused.
pub const GATE_BUSY_MAX_PCT: u32 = 20;
const BUSY_READS: u32 = 20;
const BUSY_EVERY: Duration = Duration::from_millis(100);
/// Free host memory needed before a start.
pub const HOST_MIN_GB: u64 = 8;
/// VRAM in use allowed while `hold` runs (5 GiB: the desktop alone holds about 4.1 GiB with Blender open).
pub const VRAM_MAX_MIB: u64 = 5120;
const HOLD_MIN_ROWS: usize = 2;
const HOLD_WINDOW: Duration = Duration::from_millis(500);
/// Exit status of a refused `hold`; the runner reads it as a job that never started.
const EXIT_REFUSED: u8 = 10;
const BLOCKED_NAMES: [&str; 3] = ["wine*", "proton*", "gamescope*"];
const BLOCKED_SUFFIXES: [&str; 1] = [".exe"];
/// CPU-only Windows-named tools another project runs natively (a shader compiler and its assembler), not games.
const ALLOWED_TOOLS: [&str; 2] = ["dxc.exe", "dxil_asm.exe"];
const RESET_WORDS: [&str; 4] = ["timeout", "reset", "VRAM is lost", "device lost"];
/// Pass/fail limits of the tiers (KL divergence mean and perplexity delta).
pub const LIMITS: Limits = Limits {
    kl_mean_max: 1e-5,
    // Owner 2026-12-08: B within about 1.5e-5 of A, both against a full-precision reference.
    kl_delta_max: 1.5e-5,
    kl_baseline_max: 1e-3,
    ppl_delta_max: 0.003,
};

/// The card's sysfs device directory and its hwmon directory.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub dev: PathBuf,
    pub hwmon: PathBuf,
    /// PCI address, taken from the device's real path (kernel log lines name it).
    pub pci: String,
}

/// The one card with the wanted vendor and device ids under `drm`.
pub fn find_card(drm: &Path) -> Result<Card, String> {
    let entries = fs::read_dir(drm).map_err(|e| format!("{}: {e}", drm.display()))?;
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        if !is_card_name(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let dev = entry.path().join("device");
        let vendor = read_trim(&dev.join("vendor"));
        let device = read_trim(&dev.join("device"));
        if vendor.as_deref() == Some(VENDOR_AMD) && device.as_deref() == Some(DEVICE_RX9070XT) {
            found.push(dev);
        }
    }
    let dev = match found.len() {
        1 => found.remove(0),
        0 => {
            return Err(format!(
                "no card {VENDOR_AMD}:{DEVICE_RX9070XT} under {}",
                drm.display()
            ))
        }
        n => return Err(format!("{n} cards match {VENDOR_AMD}:{DEVICE_RX9070XT}")),
    };
    let hwmon_dirs: Vec<PathBuf> = fs::read_dir(dev.join("hwmon"))
        .map_err(|e| format!("{}/hwmon: {e}", dev.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("hwmon"))
        })
        .collect();
    let [hwmon] = hwmon_dirs.as_slice() else {
        return Err(format!(
            "{} hwmon directories under {}",
            hwmon_dirs.len(),
            dev.display()
        ));
    };
    let real = fs::canonicalize(&dev).map_err(|e| format!("{}: {e}", dev.display()))?;
    let pci = real
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("no PCI address in {}", real.display()))?;
    Ok(Card {
        dev,
        hwmon: hwmon.clone(),
        pci,
    })
}

fn is_card_name(name: &str) -> bool {
    name.strip_prefix("card")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn read_trim(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

/// The lock the runner recorded while it held it. The environment is no guide: the runner
/// also reads `local.env`, which overrides it.
pub fn lock_slot(meta: &Path) -> String {
    fs::read_to_string(meta)
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("gpu_lock="))
                .filter(|name| !name.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| LOCK_UNKNOWN.into())
}

/// The values a job must find on the card, by plan setting name.
pub fn expected(kind: &str) -> Result<Settings, String> {
    let (power_w, clock_mhz, volt_mv, mem_max_mhz) = match kind {
        "stock" => (317, 0, 0, 1259),
        "overclock" => (330, 150, 0, 1409),
        other => {
            return Err(format!(
                "expect must be \"stock\" or \"overclock\", got {other:?}"
            ))
        }
    };
    Ok(Settings {
        vendor: VENDOR_AMD.into(),
        device: DEVICE_RX9070XT.into(),
        power_cap_w: power_w,
        perf_level: "auto".into(),
        clock_offset_mhz: clock_mhz,
        volt_offset_mv: volt_mv,
        mem_clock_max_mhz: mem_max_mhz,
    })
}

/// The LACT profile that carries each of the two expected settings.
pub fn profile_for(kind: &str) -> Result<&'static str, String> {
    match kind {
        "stock" => Ok("Testing"),
        "overclock" => Ok("Default"),
        other => Err(format!(
            "expect must be \"stock\" or \"overclock\", got {other:?}"
        )),
    }
}

pub fn device_files() -> DeviceFiles {
    DeviceFiles {
        vendor: "vendor".into(),
        device: "device".into(),
        power_cap: "power1_cap".into(),
        perf_level: "power_dpm_force_performance_level".into(),
        tune: "pp_od_clk_voltage".into(),
    }
}

pub fn tune_keys() -> TuneKeys {
    TuneKeys {
        clock_offset: "OD_SCLK_OFFSET".into(),
        mem_clock: "OD_MCLK".into(),
        volt_offset: "OD_VDDGFX_OFFSET".into(),
    }
}

/// Sampler CSV columns (`src/study/watch_card.cpp`, `kCols`).
pub fn columns() -> Columns {
    Columns {
        mono_ns: "mono_ns".into(),
        mem_clock: "uclk_cur_MHz".into(),
        core_clock: "gfxclk_cur_MHz".into(),
        limit_a: "indep_throttle_status".into(),
        limit_b: "throttle_status".into(),
        power: "socket_power_W".into(),
        hot: "hotspot_C".into(),
        memt: "mem_C".into(),
        busy: "busy_pct".into(),
    }
}

/// Names of the driver's throttler bits (`src/study/watch_card_sysfs.h`, `throttle_name`).
pub fn throttle_name(bit: u32) -> Option<&'static str> {
    const NAMES: &[(u32, &str)] = &[
        (0, "PPT0"),
        (1, "PPT1"),
        (2, "PPT2"),
        (3, "PPT3"),
        (4, "SPL"),
        (5, "FPPT"),
        (6, "SPPT"),
        (7, "SPPT_APU"),
        (16, "TDC_GFX"),
        (17, "TDC_SOC"),
        (18, "TDC_MEM"),
        (19, "TDC_VDD"),
        (20, "TDC_CVIP"),
        (21, "EDC_CPU"),
        (22, "EDC_GFX"),
        (23, "APCC"),
        (32, "TEMP_GPU"),
        (33, "TEMP_CORE"),
        (34, "TEMP_MEM"),
        (35, "TEMP_EDGE"),
        (36, "TEMP_HOTSPOT"),
        (37, "TEMP_SOC"),
        (38, "TEMP_VR_GFX"),
        (39, "TEMP_VR_SOC"),
        (40, "TEMP_VR_MEM0"),
        (41, "TEMP_VR_MEM1"),
        (42, "TEMP_LIQUID0"),
        (43, "TEMP_LIQUID1"),
        (44, "VRHOT0"),
        (45, "VRHOT1"),
        (46, "PROCHOT_CPU"),
        (47, "PROCHOT_GFX"),
        (56, "PPM"),
        (57, "FIT"),
    ];
    NAMES.iter().find(|(b, _)| *b == bit).map(|(_, n)| *n)
}

/// Driver reset lines for this card in the current boot's kernel log.
pub fn reset_count(pci: &str) -> Result<u32, String> {
    let out = Command::new("journalctl")
        .args(["-k", "-b", "--no-pager"])
        .output()
        .map_err(|e| format!("journalctl: {e}"))?;
    if !out.status.success() {
        return Err(format!("journalctl exited {}", out.status));
    }
    let log = String::from_utf8_lossy(&out.stdout);
    let n = count_matches(&log, &format!("amdgpu {pci}"), &RESET_WORDS);
    u32::try_from(n).map_err(|_| "reset count overflows".to_string())
}

/// SHA-256 of a model file, or for a folder of safetensors the hash of its sorted
/// `<name> <sha256>` lines (`*.safetensors` and `config.json`).
pub fn model_sha256(model: &Path) -> Result<String, String> {
    if !model.is_dir() {
        return sha_file(model);
    }
    let mut lines = Vec::new();
    let entries = fs::read_dir(model).map_err(|e| format!("{}: {e}", model.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if path.is_file() && (name.ends_with(".safetensors") || name == "config.json") {
            lines.push(format!("{name} {}", sha_file(&path)?));
        }
    }
    if lines.is_empty() {
        return Err(format!(
            "no safetensors or config.json in {}",
            model.display()
        ));
    }
    lines.sort();
    sha_stdin(format!("{}\n", lines.join("\n")).as_bytes())
}

fn sha_file(path: &Path) -> Result<String, String> {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|e| format!("sha256sum: {e}"))?;
    if !out.status.success() {
        return Err(format!("sha256sum {}: exit {}", path.display(), out.status));
    }
    first_word(&out.stdout)
}

fn sha_stdin(data: &[u8]) -> Result<String, String> {
    let mut child = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("sha256sum: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("sha256sum has no stdin")?;
    stdin
        .write_all(data)
        .map_err(|e| format!("sha256sum input: {e}"))?;
    drop(stdin);
    let out = child
        .wait_with_output()
        .map_err(|e| format!("sha256sum: {e}"))?;
    if !out.status.success() {
        return Err(format!("sha256sum exit {}", out.status));
    }
    first_word(&out.stdout)
}

fn first_word(out: &[u8]) -> Result<String, String> {
    String::from_utf8_lossy(out)
        .split_whitespace()
        .next()
        .map(str::to_string)
        .ok_or_else(|| "sha256sum printed nothing".to_string())
}

/// Whether a result of a llama.cpp tool is `nan` or `inf`. The rest of the log may say so on a
/// good run: `llama-perplexity` prints a `nan` uncertainty when the logits equal the base's, and
/// the timing report prints `inf tokens per second`.
fn has_nonfinite_result(task: Task, log: &str) -> bool {
    if task != Task::Quality {
        return log
            .lines()
            .map(str::trim_start)
            .any(|line| line.starts_with('{') && has_nonfinite_token(line));
    }
    let mut in_statistics = false;
    log.lines().any(|line| {
        if line.starts_with("======") && line.contains("statistics") {
            in_statistics = true;
        } else if line.trim().is_empty() {
            in_statistics = false;
        }
        // What follows the value is its uncertainty.
        let value = line.split('±').next().unwrap_or(line);
        let value = value.split("+/-").next().unwrap_or(value);
        (in_statistics || line.contains("Final estimate:")) && has_nonfinite_token(value)
    })
}

/// Whether the text holds a `nan` or `inf` word, which the tools print for a bad number.
fn has_nonfinite_token(log: &str) -> bool {
    log.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|t| matches!(t.to_ascii_lowercase().as_str(), "nan" | "inf" | "infinity"))
}

/// The runner's view of one job: the wrapper starts `aispeed hold` after the runner has
/// taken the lock, and `hold` execs the tool command.
pub fn job_spec(g: &Gate, name: &str, command: Vec<String>) -> JobSpec {
    let watch = g.run_dir.join("watch").join(name);
    let guard_csv = g.run_dir.join(format!("{name}.guard.csv"));
    let ready = watch.join("ready");
    let script = g
        .repo
        .join("scripts/study-llm.sh")
        .to_string_lossy()
        .into_owned();
    let mut env = vec![
        (
            "LLM_RUN".to_string(),
            g.run_dir.to_string_lossy().into_owned(),
        ),
        ("LLM_EXPECT_PROFILE".to_string(), g.profile.clone()),
    ];
    if g.stock {
        env.push(("LLM_CHECK_STOCK".to_string(), "1".to_string()));
    }
    JobSpec {
        runner: vec![
            script.clone(),
            // The runner's "dev" mode expects the stock profile, "r4dev" the overclock.
            if g.stock { "dev" } else { "r4dev" }.to_string(),
        ],
        env,
        run_dir: g.run_dir.clone(),
        name: name.to_string(),
        hot_limit_c: g.hot_limit_c,
        timeout_s: g.timeout_s,
        wrapper: vec![
            script,
            "__watch".to_string(),
            watch.to_string_lossy().into_owned(),
            name.to_string(),
            g.aispeed.to_string_lossy().into_owned(),
            "hold".to_string(),
            "--guard-csv".to_string(),
            guard_csv.to_string_lossy().into_owned(),
            "--ready".to_string(),
            ready.to_string_lossy().into_owned(),
            "--".to_string(),
        ],
        command,
    }
}

/// Where a Python adapter writes its result.
fn record_path(run_dir: &Path, job: &str) -> PathBuf {
    run_dir.join(format!("{job}.adapter.json"))
}

/// The tool command line for a cell and an arm.
fn tool_argv(cell: &LoadedCell, arm: &LoadedArm, out: &Path) -> Result<Vec<String>, String> {
    let applied = apply::parse(&arm.spec.runtime, &arm.spec.settings, &arm.spec.extra)?;
    if arm.python.is_some() {
        return adapter_argv(cell, arm, out, applied);
    }
    let mut tools: Tools = arm.tools.clone();
    tools.extra.splice(0..0, applied.flags);
    Ok(with_env(applied.env, llama_argv(cell, arm, &tools)?))
}

/// `env NAME=value ... CMD`, so the variables reach the workload and not the runner or guard.
fn with_env(env: Vec<String>, command: Vec<String>) -> Vec<String> {
    if env.is_empty() {
        return command;
    }
    let mut v = vec!["env".to_string()];
    v.extend(env);
    v.extend(command);
    v
}

fn llama_argv(cell: &LoadedCell, arm: &LoadedArm, t: &Tools) -> Result<Vec<String>, String> {
    match cell.task {
        Task::Prefill => {
            let rep_s = arm
                .spec
                .expected_rep_s
                .ok_or("prefill arm lacks expected_rep_s")?;
            Ok(llamacpp::prefill_argv(
                t,
                cell.prompt_len,
                llamacpp::reps_for(rep_s)?,
            ))
        }
        Task::Decode => llamacpp::decode_argv(t, cell.prompt_len, cell.gen_len, cell.streams),
        Task::Quality => {
            let text = arm.spec.text.as_deref().ok_or("quality arm lacks text")?;
            let chunks = arm.spec.chunks.ok_or("quality arm lacks chunks")?;
            Ok(llamacpp::quality_argv(
                t,
                text,
                chunks,
                arm.spec.kl_base.as_deref(),
            ))
        }
        Task::Fp8Check => Err("fp8check has no llama.cpp command".into()),
    }
}

/// `--decode-mode` changes only PyTorch's decode loop. A speed cell's covering quality cell must
/// carry the same settings, so the rig drops the flag on every other task instead of the adapter
/// refusing it there.
fn without_decode_only_flags(runtime: &str, task: Task, flags: Vec<String>) -> Vec<String> {
    if runtime != "torch" || task == Task::Decode {
        return flags;
    }
    let mut out = Vec::with_capacity(flags.len());
    let mut words = flags.into_iter();
    while let Some(word) = words.next() {
        if word == "--decode-mode" {
            words.next();
        } else {
            out.push(word);
        }
    }
    out
}

fn adapter_argv(
    cell: &LoadedCell,
    arm: &LoadedArm,
    out: &Path,
    applied: Applied,
) -> Result<Vec<String>, String> {
    let python = arm.python.as_ref().ok_or("not a Python arm")?;
    let spec = &arm.spec;
    let path = |p: &Path| p.to_string_lossy().into_owned();
    let task = match cell.task {
        Task::Prefill => "prefill",
        Task::Decode => "decode",
        Task::Quality => "quality",
        Task::Fp8Check => "fp8check",
    };
    let text = spec.text.as_deref().ok_or("Python arm lacks text")?;
    let mut args: Vec<String> = Vec::new();
    let mut flag = |name: &str, value: String| args.extend([name.to_string(), value]);
    flag("--task", task.to_string());
    flag("--model", path(&arm.tools.model));
    flag("--text", path(text));
    flag("--out", path(out));
    if cell.task.is_speed() {
        flag("--prompt-len", cell.prompt_len.to_string());
        flag("--streams", cell.streams.to_string());
        flag("--reps", spec.reps.unwrap_or(DEFAULT_REPS).to_string());
        flag("--warmups", spec.warmups.unwrap_or(MIN_WARMUPS).to_string());
        if cell.task == Task::Decode {
            flag("--gen-len", cell.gen_len.to_string());
        }
    } else {
        flag("--ctx", llamacpp::PPL_CTX.to_string());
        flag(
            "--chunks",
            spec.chunks.ok_or("arm lacks chunks")?.to_string(),
        );
        if cell.task == Task::Quality {
            let base = spec.kl_base.as_deref().ok_or("quality arm lacks kl_base")?;
            flag("--ref", path(base));
        }
    }
    let fp8_torch = spec.runtime == "torch" && spec.model_variant.eq_ignore_ascii_case("fp8");
    if cell.task == Task::Fp8Check || fp8_torch {
        args.push("--fp8".to_string());
    }
    args.extend(without_decode_only_flags(
        &spec.runtime,
        cell.task,
        applied.flags,
    ));
    args.extend(arm.tools.extra.iter().cloned());
    Ok(python.argv(applied.env, args))
}

/// What a row records: the arm's settings and everything else of the plan that picked the build
/// or changed the command.
fn applied_settings(arm: &LoadedArm) -> BTreeMap<String, String> {
    let mut m = arm.spec.settings.clone();
    match &arm.python {
        Some(py) => {
            m.insert("python".into(), py.python.to_string_lossy().into_owned());
        }
        None => {
            let dir = arm.tools.bin_dir.to_string_lossy().into_owned();
            m.insert("bin_dir".into(), dir);
            m.insert("ngl".into(), arm.tools.ngl.to_string());
        }
    }
    if !arm.tools.extra.is_empty() {
        m.insert("extra".into(), arm.tools.extra.join(" "));
    }
    m
}

/// What the gate read back before one start.
struct Pre {
    settings: Settings,
    reset: u32,
    vram_mib: u64,
    host_gb: u64,
}

/// Clock stamps and reset count taken after the job.
struct After {
    started: String,
    ended: String,
    reset: u32,
    vram_mib: u64,
}

/// Samples of the tool's timed work, as the speed measurement needs them.
struct Work {
    reps_s: Vec<f64>,
    tok_s: Option<f64>,
    decode: Option<DecodeMethod>,
    span_ns: u64,
    busy_min: f64,
    tool_model: String,
}

fn prefill_work(log: &str, pp: u32, gguf: &str) -> Result<Work, String> {
    let benches = bench::parse_bench_jsonl(log)?;
    let [b] = benches.as_slice() else {
        return Err(format!(
            "llama-bench gave {} records; need 1",
            benches.len()
        ));
    };
    if b.n_prompt != pp || b.n_gen != 0 || b.n_depth != 0 {
        return Err(format!(
            "record for prompt {} gen {} depth {} does not match the cell",
            b.n_prompt, b.n_gen, b.n_depth
        ));
    }
    let reps_s = llamacpp::timed_reps(&b.samples_ns)?;
    Ok(Work {
        tok_s: llamacpp::prefill_tok_s(&reps_s, pp),
        decode: None,
        span_ns: llamacpp::prefill_span_ns(&reps_s),
        busy_min: llamacpp::PREFILL_BUSY_PCT,
        tool_model: format!("{} {gguf}", b.model_type),
        reps_s,
    })
}

fn decode_work(log: &str, pp: u32, tg: u32, b: u32, gguf: &str) -> Result<Work, String> {
    let recs = batched::parse_batched_jsonl(log)?;
    let timed = llamacpp::timed_decode(&recs, pp, tg, b)?;
    Ok(Work {
        reps_s: timed.iter().map(|r| r.t_pp_s + r.t_tg_s).collect(),
        tok_s: llamacpp::decode_tok_s(timed),
        decode: Some(DecodeMethod::ToolTg),
        span_ns: llamacpp::decode_span_ns(timed),
        busy_min: llamacpp::DECODE_BUSY_PCT,
        tool_model: gguf.to_string(),
    })
}

fn load_samples(csv: &Path) -> Result<Vec<Sample>, String> {
    let text = fs::read_to_string(csv).map_err(|e| format!("{}: {e}", csv.display()))?;
    samples::load(&text, &columns()).map_err(|e| format!("{}: {e}", csv.display()))
}

fn window_summary(all: &[Sample], window: &Window) -> WindowSummary {
    samples::summarize(
        all,
        window,
        &throttle_name,
        MIN_WINDOW_SAMPLES as usize,
        MIN_MODE_SHARE,
    )
}

/// The row's clock, limit, power and temperature fields from the measurement window.
fn fill_window(row: &mut Row, kind: WindowKind, s: WindowSummary, hot_max_c: Option<f64>) {
    row.window_kind = Some(kind);
    row.window_samples = Some(s.samples);
    row.mem_clock_mhz = s.mem_clock;
    row.core_clock_mhz = s.core_clock;
    row.throttle_bits = s.limit_counts;
    // The window's own checks count samples that carry a memory clock, which `validate`
    // cannot see.
    row.invalid_reasons = s.flags;
    row.power_w_median = s.power_median;
    row.mem_c_max = s.memt_max;
    row.hot_c_max = [hot_max_c, s.hot_max]
        .into_iter()
        .flatten()
        .reduce(f64::max);
}

/// A job that ended badly may still be writing to the kernel log.
fn needs_drain(outcome: &JobOutcome) -> bool {
    match outcome {
        JobOutcome::Fatal { .. } | JobOutcome::Incomplete { .. } => true,
        JobOutcome::Unreadable { .. } => true,
        // A timeout shows as a nonzero exit.
        JobOutcome::Ran { exit, .. } => *exit != 0,
        JobOutcome::NotRun { .. } => false,
    }
}

/// Written by `hold` just before it starts the one-time fp8check; its presence refuses another.
pub fn fp8check_marker(repo: &Path) -> PathBuf {
    repo.join("runs/aispeed/fp8check.done")
}

fn claim_fp8check(path: &Path, who: &str) -> Result<(), String> {
    let fail = |e| format!("fp8check marker {}: {e}", path.display());
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(fail)?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(fail)?;
    writeln!(file, "{who}").map_err(fail)?;
    file.sync_all().map_err(fail)
}

/// The gate and the job wiring for one start of the plan. Nothing is signalled here.
pub struct Gate {
    pub repo: PathBuf,
    pub run_dir: PathBuf,
    pub run_id: String,
    pub card: Card,
    pub expected: Settings,
    /// LACT profile name the runner checks (`LLM_EXPECT_PROFILE`).
    pub profile: String,
    /// The stock profile: the runner also checks the stock values (`LLM_CHECK_STOCK`).
    pub stock: bool,
    pub hot_limit_c: u32,
    pub timeout_s: u32,
    /// This binary, which the job wrapper runs as `hold`.
    pub aispeed: PathBuf,
}

impl Gate {
    fn precheck(&self) -> Result<Pre, String> {
        let settings = read_settings(
            &self.card.dev,
            &self.card.hwmon,
            &device_files(),
            &tune_keys(),
        )?;
        let diffs = check_settings(&settings, &self.expected);
        if !diffs.is_empty() {
            return Err(format!(
                "card settings differ from {}: {}",
                self.profile,
                diffs.join("; ")
            ));
        }
        let busy = busy_median(&self.card.dev, "gpu_busy_percent", BUSY_READS, BUSY_EVERY)
            .ok_or("gpu_busy_percent unreadable")?;
        if busy > GATE_BUSY_MAX_PCT {
            return Err(format!("GPU busy {busy} % (limit {GATE_BUSY_MAX_PCT} %)"));
        }
        let host_gb = mem_available_gb(Path::new(MEMINFO)).ok_or("MemAvailable unreadable")?;
        if host_gb < HOST_MIN_GB {
            return Err(format!(
                "{host_gb} GB host memory free (need {HOST_MIN_GB} GB)"
            ));
        }
        let reset = reset_count(&self.card.pci)?;
        let vram_mib =
            mem_used_mib(&self.card.dev, "mem_info_vram_used").ok_or("VRAM used unreadable")?;
        Ok(Pre {
            settings,
            reset,
            vram_mib,
            host_gb,
        })
    }

    fn base_row(&self, step: &Step, pre: &Pre, after: &After) -> Row {
        let cell = step.cell;
        let arm = step.arm;
        let spec = &arm.spec;
        let speed = cell.task.is_speed();
        Row {
            schema: 1,
            run_id: self.run_id.clone(),
            job_name: step.job_name.clone(),
            lock_slot: lock_slot(&self.run_dir.join(format!("{}.meta", step.job_name))),
            start_utc: after.started.clone(),
            end_utc: after.ended.clone(),
            arm: arm.label,
            pair_id: step.pair,
            start_index: step.pair,
            starts_planned: cell.starts,
            runtime: spec.runtime.clone(),
            runtime_version: spec.runtime_version.clone(),
            build_sha: spec.build_sha.clone(),
            diff_sha256: spec.diff_sha256.clone(),
            patch_id: spec.patch_id.clone(),
            settings: applied_settings(arm),
            model_file: arm.tools.model.to_string_lossy().into_owned(),
            model_sha256: arm.model_sha256.clone(),
            model_variant: spec.model_variant.clone(),
            tool_model_type: arm.python.is_none().then(|| arm.gguf_type.clone()),
            task: cell.task,
            prompt_len: speed.then_some(cell.prompt_len),
            streams: match cell.task {
                Task::Prefill => Some(1),
                Task::Decode => Some(cell.streams),
                Task::Quality | Task::Fp8Check => None,
            },
            depth: speed.then_some(0),
            gen_len: match cell.task {
                Task::Prefill => Some(0),
                Task::Decode => Some(cell.gen_len),
                Task::Quality | Task::Fp8Check => None,
            },
            reps_s: Vec::new(),
            warmups: speed.then(|| match arm.python {
                Some(_) => spec.warmups.unwrap_or(MIN_WARMUPS),
                None => WARMUP_DROP as u32,
            }),
            tok_s: None,
            decode_method: None,
            tier: if cell.task == Task::Quality {
                cell.tier
            } else {
                Tier::None
            },
            quality_ref: if speed {
                step.quality_ref.clone()
            } else {
                None
            },
            quality_cell: step
                .quality_ref
                .as_ref()
                .filter(|_| speed)
                .and(cell.quality_cell.clone()),
            verdict: None,
            ppl: None,
            ppl_ref: None,
            kl_mean: None,
            kl_max: None,
            kl_p99: None,
            same_top_pct: None,
            tokens_equal: None,
            logits_equal: None,
            profile: self.profile.clone(),
            power_cap_w: pre.settings.power_cap_w,
            perf_level: pre.settings.perf_level.clone(),
            tune_core_offset_mhz: pre.settings.clock_offset_mhz,
            tune_volt_offset_mv: pre.settings.volt_offset_mv,
            tune_mem_max_mhz: pre.settings.mem_clock_max_mhz,
            window_kind: None,
            window_samples: None,
            mem_clock_mhz: None,
            core_clock_mhz: None,
            throttle_bits: BTreeMap::new(),
            power_w_median: None,
            hot_c_max: None,
            mem_c_max: None,
            thermal_stop: false,
            guard_lost: false,
            guard_confirmed: false,
            reset_count_before: pre.reset,
            reset_count_after: after.reset,
            vram_used_before_mib: pre.vram_mib,
            vram_used_after_mib: after.vram_mib,
            host_avail_gb: pre.host_gb,
            exit: 0,
            status: Status::NotRun,
            invalid_reasons: Vec::new(),
            nan_seen: false,
        }
    }

    /// Everything after the job: the row, and why the plan must stop if something that should
    /// have been read could not be. The row is returned either way, to be written first.
    fn conclude(
        &self,
        step: &Step,
        pre: &Pre,
        outcome: &JobOutcome,
        started: String,
        reset: Result<u32, String>,
        vram_mib: Result<u64, String>,
    ) -> (Row, Option<String>) {
        let mut errors = Vec::new();
        // An unreadable value repeats the one from before the job; the row is invalid anyway.
        let after = After {
            started,
            ended: rfc3339(SystemTime::now()),
            reset: reset.unwrap_or_else(|e| {
                errors.push(e);
                pre.reset
            }),
            vram_mib: vram_mib.unwrap_or_else(|e| {
                errors.push(e);
                pre.vram_mib
            }),
        };
        let mut row = self.finish_row(step, pre, outcome, &after, &mut errors);
        if errors.is_empty() {
            return (row, None);
        }
        row.status = Status::Invalid;
        row.invalid_reasons.push(InvalidReason::ReadFailed);
        row.invalid_reasons.sort();
        row.invalid_reasons.dedup();
        (row, Some(errors.join("; ")))
    }

    /// The row of one start: what the runner recorded, then the tool's numbers if it ran.
    fn finish_row(
        &self,
        step: &Step,
        pre: &Pre,
        outcome: &JobOutcome,
        after: &After,
        errors: &mut Vec<String>,
    ) -> Row {
        let mut row = self.base_row(step, pre, after);
        let &JobOutcome::Ran {
            exit,
            thermal_stop,
            guard_lost,
            guard_confirmed,
            hot_max_c,
        } = outcome
        else {
            let (status, reason) = match outcome {
                JobOutcome::Incomplete { .. } => (Status::Failed, InvalidReason::Incomplete),
                JobOutcome::Unreadable { .. } => (Status::Invalid, InvalidReason::ReadFailed),
                _ => (Status::NotRun, InvalidReason::NotStarted),
            };
            row.status = status;
            row.invalid_reasons = vec![reason];
            return row;
        };
        row.status = Status::Ok;
        row.exit = exit;
        row.thermal_stop = thermal_stop;
        row.guard_lost = guard_lost;
        row.guard_confirmed = guard_confirmed;
        row.hot_c_max = hot_max_c;
        let csv = self
            .run_dir
            .join("watch")
            .join(&step.job_name)
            .join("samples.csv");
        if step.arm.python.is_some() {
            let out = record_path(&self.run_dir, &step.job_name);
            fill_adapter(&mut row, step, &out, &csv, hot_max_c, errors);
        } else {
            let path = self.run_dir.join(format!("{}.log", step.job_name));
            let log = fs::read_to_string(&path).unwrap_or_else(|e| {
                errors.push(format!("{}: {e}", path.display()));
                String::new()
            });
            row.nan_seen = has_nonfinite_result(step.cell.task, &log);
            if step.cell.task == Task::Quality {
                fill_quality(&mut row, step, &log);
            } else if let Err(e) = fill_speed(&mut row, step, &log, &csv, hot_max_c) {
                errors.push(e);
            }
        }
        if step.cell.task == Task::Quality {
            row.verdict = Some(stored_verdict(&row, step.arm.spec.report_only));
        }
        finalize(row)
    }
}

/// The verdict `run` can give from one row. Arm B's waits for `compare`, which has both arms.
fn stored_verdict(row: &Row, report_only: bool) -> Verdict {
    if report_only {
        Verdict::ReportOnly
    } else if row.arm == ArmLabel::B {
        Verdict::Pending
    } else {
        quality_verdict(row, &[], &LIMITS)
    }
}

/// Numbers from a Python adapter's record, with the sampler window of its marked calls. The
/// log is not scanned for NaN words: library chatter is free text and the record says it.
fn fill_adapter(
    row: &mut Row,
    step: &Step,
    out: &Path,
    csv: &Path,
    hot_max_c: Option<f64>,
    errors: &mut Vec<String>,
) {
    // No readable record leaves the fields empty; validate then reports it.
    let rec = match adapter::read_record(out) {
        Ok(rec) => rec,
        Err(e) => {
            eprintln!("aispeed: {e}");
            return;
        }
    };
    row.nan_seen = rec.nan_seen;
    if let Some(version) = rec.runtime_version {
        row.runtime_version = version;
    }
    row.tool_model_type = rec.tool_model_type;
    if let Some(e) = rec.error {
        eprintln!("aispeed: adapter error: {e}");
        return;
    }
    if !step.cell.task.is_speed() {
        row.ppl = rec.ppl;
        row.ppl_ref = rec.ppl_ref;
        row.kl_mean = rec.kl_mean;
        row.kl_max = rec.kl_max;
        row.same_top_pct = rec.same_top_pct;
        return;
    }
    row.reps_s = rec.reps_s.into_iter().flatten().collect();
    row.tok_s = rec.tok_s;
    row.decode_method = (step.cell.task == Task::Decode).then_some(DecodeMethod::TnMinusT1);
    if rec.windows.is_empty() {
        return;
    }
    match load_samples(csv) {
        Ok(all) => {
            let sum = window_summary(&all, &Window::Marked(rec.windows));
            fill_window(row, WindowKind::Marked, sum, hot_max_c);
        }
        Err(e) => errors.push(e),
    }
}

/// Quality metrics from `llama-perplexity`. A log whose statistics do not match the command's
/// mode leaves the metrics empty, which the row reports as invalid.
fn fill_quality(row: &mut Row, step: &Step, log: &str) {
    let q = match quality::parse_quality(log) {
        Ok(q) => q,
        Err(e) => {
            eprintln!("aispeed: {}: {e}", step.job_name);
            return;
        }
    };
    let kld = step.arm.spec.mode.as_deref() == Some("kld");
    if kld != q.kl_mean.is_some() {
        eprintln!(
            "aispeed: {}: the log's statistics do not match the mode",
            step.job_name
        );
        return;
    }
    row.ppl = q.ppl;
    row.ppl_ref = q.ppl_base;
    row.kl_mean = q.kl_mean;
    row.kl_max = q.kl_max;
    row.kl_p99 = q.kl_p99;
    row.same_top_pct = q.same_top_pct;
}

/// Speed numbers from the tool, and the sampler window of the timed work.
fn fill_speed(
    row: &mut Row,
    step: &Step,
    log: &str,
    csv: &Path,
    hot_max_c: Option<f64>,
) -> Result<(), String> {
    let cell = step.cell;
    let gguf = &step.arm.gguf_type;
    let work = match cell.task {
        Task::Prefill => prefill_work(log, cell.prompt_len, gguf),
        Task::Decode => decode_work(log, cell.prompt_len, cell.gen_len, cell.streams, gguf),
        Task::Quality | Task::Fp8Check => return Ok(()),
    };
    // A log the parsers refuse leaves the speed fields empty; validate then reports it.
    let work = match work {
        Ok(work) => work,
        Err(e) => {
            eprintln!("aispeed: {}: {e}", step.job_name);
            return Ok(());
        }
    };
    row.reps_s = work.reps_s;
    row.tok_s = work.tok_s;
    row.decode_method = work.decode;
    row.tool_model_type = Some(work.tool_model);
    // Read last, so a row with no samples still carries the tool's numbers.
    let all = load_samples(csv)?;
    if let Some(w) = llamacpp::tail_window(&all, work.busy_min, work.span_ns) {
        fill_window(row, WindowKind::Tail, window_summary(&all, &w), hot_max_c);
    }
    Ok(())
}

impl Gate {
    /// The job of one start. The fp8check job also tells `hold` to claim the one-time marker.
    fn job_for(&self, step: &Step) -> Result<JobSpec, String> {
        let out = record_path(&self.run_dir, &step.job_name);
        let argv = tool_argv(step.cell, step.arm, &out)?;
        let mut spec = job_spec(self, &step.job_name, argv);
        if step.cell.task == Task::Fp8Check {
            let marker = fp8check_marker(&self.repo).to_string_lossy().into_owned();
            // Before the closing "--" of the hold arguments.
            let at = spec.wrapper.len() - 1;
            spec.wrapper.splice(at..at, ["--once".to_string(), marker]);
        }
        Ok(spec)
    }
}

impl Env for Gate {
    fn start(&mut self, step: &Step) -> Result<Attempt, String> {
        let pre = self.precheck()?;
        let started = rfc3339(SystemTime::now());
        let spec = self.job_for(step)?;
        let outcome = run_job(&spec)?;
        if needs_drain(&outcome) {
            sleep(Duration::from_secs(DRAIN_SECS));
        }
        let (row, read_error) = self.conclude(
            step,
            &pre,
            &outcome,
            started,
            reset_count(&self.card.pci),
            mem_used_mib(&self.card.dev, "mem_info_vram_used")
                .ok_or_else(|| "VRAM used unreadable after the job".to_string()),
        );
        Ok(Attempt {
            row,
            outcome,
            settings: pre.settings,
            read_error,
        })
    }

    fn record(&mut self, row: &Row) -> Result<(), String> {
        append_jsonl(&self.run_dir.join("rows.jsonl"), row)
            .map_err(|e| format!("rows.jsonl: {e}"))?;
        let tok = row.tok_s.map_or("-".to_string(), |v| format!("{v:.2}"));
        println!(
            "row {} arm={:?} status={:?} tok_s={} reasons={:?}",
            row.job_name, row.arm, row.status, tok, row.invalid_reasons
        );
        Ok(())
    }
}

/// `aispeed hold --guard-csv FILE --ready FILE [--once FILE] -- CMD [ARGS...]`: the wrapper
/// inside a job. Prints `HOLD ok` and execs CMD, or prints `HOLD refused: ...` and exits 10.
pub fn hold_main(args: &[String]) -> ExitCode {
    let h = match parse_hold(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("aispeed hold: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(why) = admit(&h, busy_checks) {
        return refuse(&why);
    }
    println!("HOLD ok");
    let _ = std::io::stdout().flush();
    let err = Command::new(&h.command[0]).args(&h.command[1..]).exec();
    eprintln!("aispeed hold: cannot start {}: {err}", h.command[0]);
    ExitCode::from(1)
}

/// Everything between the job's start and the workload's. The one-time marker is claimed last,
/// so a refusal does not use it up, and before the workload, so a hang or a crash still does.
fn admit(h: &Hold, busy: impl Fn() -> Result<(), String>) -> Result<(), String> {
    let guard = || hold(&h.guard, &h.ready, HOLD_MIN_ROWS, HOLD_WINDOW);
    guard().map_err(|e| format!("guard: {e}"))?;
    busy().map_err(|e| format!("busy: {e}"))?;
    guard().map_err(|e| format!("guard: {e}"))?;
    if let Some(marker) = &h.once {
        // A "guard" refusal is fatal to the plan: this must not be retried.
        claim_fp8check(marker, &h.guard.to_string_lossy()).map_err(|e| format!("guard: {e}"))?;
    }
    Ok(())
}

fn refuse(msg: &str) -> ExitCode {
    println!("HOLD refused: {msg}");
    ExitCode::from(EXIT_REFUSED)
}

/// Games and other GPU users under `proc_root`; the CPU-only ALLOWED_TOOLS do not count.
fn blocking_now(proc_root: &Path) -> Result<Vec<(u32, String)>, String> {
    blocking_processes(proc_root, &BLOCKED_NAMES, &BLOCKED_SUFFIXES, &ALLOWED_TOOLS)
}

/// The checks that can change between the first gate and the moment the job starts.
fn busy_checks() -> Result<(), String> {
    let card = find_card(Path::new(DRM_ROOT))?;
    let procs = blocking_now(Path::new(PROC_ROOT))?;
    if !procs.is_empty() {
        let names: Vec<String> = procs
            .iter()
            .map(|(pid, name)| format!("{name} ({pid})"))
            .collect();
        return Err(format!("running: {}", names.join(", ")));
    }
    let vram = mem_used_mib(&card.dev, "mem_info_vram_used").ok_or("VRAM used unreadable")?;
    if vram > VRAM_MAX_MIB {
        return Err(format!("VRAM used {vram} MiB (limit {VRAM_MAX_MIB} MiB)"));
    }
    let models = loaded_names(Path::new(CURL), OLLAMA_PS, "models")?;
    if !models.is_empty() {
        return Err(format!("Ollama holds {}", models.join(", ")));
    }
    Ok(())
}

/// The arguments of `aispeed hold`.
struct Hold {
    guard: PathBuf,
    ready: PathBuf,
    once: Option<PathBuf>,
    command: Vec<String>,
}

fn parse_hold(args: &[String]) -> Result<Hold, String> {
    const USAGE: &str =
        "usage: aispeed hold --guard-csv FILE --ready FILE [--once FILE] -- CMD [ARGS...]";
    let sep = args.iter().position(|a| a == "--").ok_or(USAGE)?;
    let command = args[sep + 1..].to_vec();
    if command.is_empty() {
        return Err(USAGE.into());
    }
    let mut guard = None;
    let mut ready = None;
    let mut once = None;
    let mut it = args[..sep].iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--guard-csv" => guard = Some(PathBuf::from(value)),
            "--ready" => ready = Some(PathBuf::from(value)),
            "--once" => once = Some(PathBuf::from(value)),
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(Hold {
        guard: guard.ok_or(USAGE)?,
        ready: ready.ok_or(USAGE)?,
        once,
        command,
    })
}

/// Checks that an arm's binaries and model exist. Used when the plan is loaded.
pub fn tools_present(t: &Tools, tools: &[&str]) -> Result<(), String> {
    for tool in tools {
        let p = t.bin_dir.join(tool);
        if !p.is_file() {
            return Err(format!("{} is missing", p.display()));
        }
    }
    if !t.model.is_file() {
        return Err(format!("model {} is missing", t.model.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_slot_is_the_lock_the_runner_recorded_or_unknown() {
        let dir = TempDir::new("lock-slot");
        let meta = dir.join("job.meta");
        assert_eq!(lock_slot(&meta), LOCK_UNKNOWN);
        fs::write(&meta, "uclk_before=1258\nexit=0\n").unwrap();
        assert_eq!(lock_slot(&meta), LOCK_UNKNOWN);
        fs::write(&meta, "gpu_lock=\nexit=0\n").unwrap();
        assert_eq!(lock_slot(&meta), LOCK_UNKNOWN);
        fs::write(&meta, "uclk_before=1258\ngpu_lock=my gpu.lock\nexit=0\n").unwrap();
        assert_eq!(lock_slot(&meta), "my gpu.lock");
    }
    use crate::testdir::TempDir;
    use crate::types::ArmLabel;
    use std::os::unix::fs::symlink;

    /// A fake sysfs tree: `<root>/drm/<card>/device` links to a PCI-named directory with the
    /// given ids and one hwmon directory. Returns the `drm` root.
    fn fake_card(root: &Path, card: &str, vendor: &str, device: &str, pci: &str) -> PathBuf {
        let pcidir = root.join("pci").join(pci);
        fs::create_dir_all(pcidir.join("hwmon/hwmon4")).unwrap();
        fs::write(pcidir.join("vendor"), format!("{vendor}\n")).unwrap();
        fs::write(pcidir.join("device"), format!("{device}\n")).unwrap();
        let cdir = root.join("drm").join(card);
        fs::create_dir_all(&cdir).unwrap();
        symlink(&pcidir, cdir.join("device")).unwrap();
        root.join("drm")
    }

    #[test]
    fn finds_the_one_matching_card_and_its_hwmon_and_pci() {
        let tmp = TempDir::new("find");
        let root = tmp.path().to_path_buf();
        let drm = fake_card(&root, "card0", "0x1002", "0x73af", "0000:01:00.0");
        // Connector entries are not cards, even when named "card1-DP-1".
        fs::create_dir_all(drm.join("card1-DP-1")).unwrap();
        let drm = fake_card(&root, "card1", VENDOR_AMD, DEVICE_RX9070XT, "0000:03:00.0");
        let card = find_card(&drm).unwrap();
        assert_eq!(card.pci, "0000:03:00.0");
        assert!(card.hwmon.ends_with("hwmon4"));
        assert!(card.dev.ends_with("card1/device"));
    }

    #[test]
    fn refuses_no_match_and_two_matches() {
        let tmp = TempDir::new("nomatch");
        let root = tmp.path().to_path_buf();
        let drm = fake_card(&root, "card0", "0x1002", "0x73af", "0000:01:00.0");
        assert!(find_card(&drm).unwrap_err().contains("no card"));
        fake_card(&root, "card1", VENDOR_AMD, DEVICE_RX9070XT, "0000:03:00.0");
        fake_card(&root, "card2", VENDOR_AMD, DEVICE_RX9070XT, "0000:04:00.0");
        assert!(find_card(&drm).unwrap_err().contains("2 cards"));
    }

    #[test]
    fn only_the_listed_cpu_tools_are_allowed() {
        let tmp = TempDir::new("gate-procs");
        let proc_dir = tmp.path();
        let proc = |pid: u32, comm: &str, argv: &[&str]| {
            let dir = proc_dir.join(pid.to_string());
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("comm"), format!("{comm}\n")).unwrap();
            fs::write(dir.join("cmdline"), argv.join("\0") + "\0").unwrap();
        };
        proc(
            4_000_000_001,
            "dxc.exe",
            &["/opt/x/dxc-shim/bin/x64/dxc.exe", "-T", "cs_6_6"],
        );
        proc(4_000_000_002, "DXIL_ASM.EXE", &["Z:\\tools\\DXIL_ASM.EXE"]);
        proc(
            4_000_000_003,
            "wrapper",
            &["wrapper", "dxc.exe", "C:\\games\\Cyberpunk2077.exe"],
        );
        proc(4_000_000_004, "launcher", &["/games/dxc.exe.launcher.exe"]);
        proc(4_000_000_005, "notdxc.exe", &["notdxc.exe"]);
        let found: Vec<u32> = blocking_now(proc_dir)
            .unwrap()
            .iter()
            .map(|(pid, _)| *pid)
            .collect();
        assert_eq!(found, vec![4_000_000_003, 4_000_000_004, 4_000_000_005]);
    }

    #[test]
    fn stock_and_overclock_values_match_the_study() {
        let stock = expected("stock").unwrap();
        assert_eq!(
            (
                stock.power_cap_w,
                stock.perf_level.as_str(),
                stock.clock_offset_mhz,
                stock.volt_offset_mv,
                stock.mem_clock_max_mhz
            ),
            (317, "auto", 0, 0, 1259)
        );
        let oc = expected("overclock").unwrap();
        assert_eq!(
            (
                oc.power_cap_w,
                oc.perf_level.as_str(),
                oc.clock_offset_mhz,
                oc.volt_offset_mv,
                oc.mem_clock_max_mhz
            ),
            (330, "auto", 150, 0, 1409)
        );
        assert!(expected("Default").is_err());
    }

    #[test]
    fn throttle_names_come_from_the_table() {
        assert_eq!(throttle_name(47), Some("PROCHOT_GFX"));
        assert_eq!(throttle_name(36), Some("TEMP_HOTSPOT"));
        assert_eq!(throttle_name(2), Some("PPT2"));
        assert_eq!(throttle_name(8), None);
        assert_eq!(throttle_name(60), None);
    }

    #[test]
    fn job_line_has_the_runner_wrapper_and_command_in_order() {
        let g = Gate {
            repo: PathBuf::from("/r"),
            run_dir: PathBuf::from("/r/runs/aispeed/x"),
            run_id: "x".into(),
            card: Card {
                dev: PathBuf::from("/d"),
                hwmon: PathBuf::from("/h"),
                pci: "0000:03:00.0".into(),
            },
            expected: expected("stock").unwrap(),
            profile: "Testing".into(),
            stock: true,
            hot_limit_c: 60,
            timeout_s: 900,
            aispeed: PathBuf::from("/bin/aispeed"),
        };
        let spec = job_spec(
            &g,
            "job1",
            vec!["/b/llama-bench".into(), "-p".into(), "512".into()],
        );
        assert_eq!(spec.runner, vec!["/r/scripts/study-llm.sh", "dev"]);
        assert_eq!(
            spec.env,
            vec![
                ("LLM_RUN".to_string(), "/r/runs/aispeed/x".to_string()),
                ("LLM_EXPECT_PROFILE".to_string(), "Testing".to_string()),
                ("LLM_CHECK_STOCK".to_string(), "1".to_string()),
            ]
        );
        assert_eq!(
            (spec.name.as_str(), spec.hot_limit_c, spec.timeout_s),
            ("job1", 60, 900)
        );
        assert_eq!(
            spec.wrapper,
            vec![
                "/r/scripts/study-llm.sh",
                "__watch",
                "/r/runs/aispeed/x/watch/job1",
                "job1",
                "/bin/aispeed",
                "hold",
                "--guard-csv",
                "/r/runs/aispeed/x/job1.guard.csv",
                "--ready",
                "/r/runs/aispeed/x/watch/job1/ready",
                "--",
            ]
        );
        assert_eq!(spec.command, vec!["/b/llama-bench", "-p", "512"]);
    }

    #[test]
    fn job_line_sets_no_stock_switch_for_overclock() {
        let mut g = Gate {
            repo: PathBuf::from("/r"),
            run_dir: PathBuf::from("/r/x"),
            run_id: "x".into(),
            card: Card {
                dev: PathBuf::from("/d"),
                hwmon: PathBuf::from("/h"),
                pci: String::new(),
            },
            expected: expected("overclock").unwrap(),
            profile: "Default".into(),
            stock: false,
            hot_limit_c: 70,
            timeout_s: 600,
            aispeed: PathBuf::from("/a"),
        };
        let spec = job_spec(&g, "j", vec![]);
        assert_eq!(spec.env.len(), 2);
        assert_eq!(spec.runner[1], "r4dev");
        g.stock = true;
        assert_eq!(job_spec(&g, "j", vec![]).env.len(), 3);
    }

    #[test]
    fn hold_arguments_are_parsed_up_to_the_separator() {
        let a: Vec<String> = ["--guard-csv", "g.csv", "--ready", "r", "--", "tool", "-x"]
            .map(String::from)
            .to_vec();
        let h = parse_hold(&a).unwrap();
        assert_eq!(
            (h.guard, h.ready, h.once),
            (PathBuf::from("g.csv"), PathBuf::from("r"), None)
        );
        assert_eq!(h.command, vec!["tool", "-x"]);
        let no_cmd: Vec<String> = ["--guard-csv", "g", "--ready", "r", "--"]
            .map(String::from)
            .to_vec();
        assert!(parse_hold(&no_cmd).is_err());
        let no_sep: Vec<String> = ["--guard-csv", "g", "--ready", "r", "tool"]
            .map(String::from)
            .to_vec();
        assert!(parse_hold(&no_sep).is_err());
        let unknown: Vec<String> = ["--nope", "g", "--", "tool"].map(String::from).to_vec();
        assert!(parse_hold(&unknown).is_err());
        let dangling: Vec<String> = ["--ready", "--", "tool"].map(String::from).to_vec();
        assert!(parse_hold(&dangling).is_err());
    }

    #[test]
    fn nonfinite_words_are_found_as_words_only() {
        assert!(has_nonfinite_token("PPL = nan +/- 0.1"));
        assert!(has_nonfinite_token("value -inf here"));
        assert!(!has_nonfinite_token("finance and infra and nano"));
    }

    /// A real run against its own saved logits: `-nan` uncertainties, finite summary.
    const KLD_SAME: &str = include_str!("../tests/data/kld-same.log");
    /// A real run of the AI-speed phase.
    const KLD_BF16: &str = include_str!("../tests/data/kld8-bf16.log");
    /// Real timing lines of a good run.
    const PERF: &str = include_str!("../tests/data/perf-inf.log");
    const BENCH_RECORD: &str = r#"{"n_prompt":512,"n_gen":0,"n_depth":0,"model_type":"llama Q8_0","build_commit":"abc","samples_ns":[200000000,200000000,200000000]}"#;

    #[test]
    fn real_clean_logs_have_no_nonfinite_result() {
        assert!(has_nonfinite_token(KLD_SAME) && has_nonfinite_token(PERF));
        assert!(!has_nonfinite_result(Task::Quality, KLD_SAME));
        assert!(!has_nonfinite_result(Task::Quality, KLD_BF16));
        let uncertainty = "Mean    KLD:   0.000000 ±   0.000000";
        assert!(KLD_SAME.contains(uncertainty));
        let no_spread = KLD_SAME.replace(uncertainty, "Mean    KLD:   0.000000 ±       -nan");
        assert!(!has_nonfinite_result(Task::Quality, &no_spread));
        assert!(!has_nonfinite_result(
            Task::Quality,
            "Final estimate: PPL = 7.4 +/- nan\n"
        ));
        let bench = format!("{PERF}{BENCH_RECORD}\n");
        assert!(!has_nonfinite_result(Task::Prefill, &bench));
        assert!(!has_nonfinite_result(Task::Decode, &bench));
    }

    #[test]
    fn a_nonfinite_summary_value_or_record_is_still_found() {
        for (from, to) in [
            ("Mean    KLD:   0.000000", "Mean    KLD:       -nan"),
            ("Maximum KLD:   0.000063", "Maximum KLD:        inf"),
            (
                "Mean PPL(Q)                   :   9.461824",
                "Mean PPL(Q)                   :        nan",
            ),
            ("Same top p: 100.000", "Same top p:     nan"),
        ] {
            assert!(KLD_SAME.contains(from), "{from}");
            let bad = KLD_SAME.replace(from, to);
            assert!(has_nonfinite_result(Task::Quality, &bad), "{to}");
        }
        assert!(has_nonfinite_result(
            Task::Quality,
            "Final estimate: PPL = nan +/- 0.1\n"
        ));
        let bad = BENCH_RECORD.replace("200000000]", "nan]");
        assert!(has_nonfinite_result(Task::Prefill, &bad));
    }

    #[test]
    fn a_llama_quality_row_of_a_clean_baseline_log_has_no_nan_and_keeps_the_hot_spot() {
        let dir = TempDir::new("kldsame");
        let g = test_gate(dir.path());
        fs::write(dir.join("j.log"), KLD_SAME).unwrap();
        let mut arm = py_arm("vllm");
        arm.python = None;
        arm.spec.mode = Some("kld".into());
        let (row, err) = conclude(&g, &cell_of_task(Task::Quality), &arm, 0);
        assert_eq!(err, None);
        assert!(!row.nan_seen);
        assert_eq!((row.kl_max, row.hot_c_max), (Some(0.000063), Some(61.0)));
    }

    #[test]
    fn a_llama_row_without_its_log_is_a_read_error() {
        let dir = TempDir::new("nolog");
        let g = test_gate(dir.path());
        let mut arm = py_arm("vllm");
        arm.python = None;
        let (row, err) = conclude(&g, &cell_of_task(Task::Quality), &arm, 0);
        assert!(err.unwrap().contains("j.log"));
        assert!(row.invalid_reasons.contains(&InvalidReason::ReadFailed));
    }

    #[test]
    fn a_bench_record_of_another_shape_gives_no_speed() {
        assert!(prefill_work(BENCH_RECORD, 512, "Q8_0").is_ok());
        assert!(prefill_work(BENCH_RECORD, 256, "Q8_0").is_err());
        for (from, to) in [
            ("\"n_gen\":0", "\"n_gen\":1"),
            ("\"n_depth\":0", "\"n_depth\":8"),
        ] {
            let log = BENCH_RECORD.replace(from, to);
            assert!(prefill_work(&log, 512, "Q8_0").is_err(), "{to}");
        }
    }

    #[test]
    fn rows_of_starts_that_left_no_result_say_why() {
        let g = Gate {
            repo: PathBuf::from("/r"),
            run_dir: PathBuf::from("/r/x"),
            run_id: "x".into(),
            card: Card {
                dev: PathBuf::from("/d"),
                hwmon: PathBuf::from("/h"),
                pci: String::new(),
            },
            expected: expected("overclock").unwrap(),
            profile: "Default".into(),
            stock: false,
            hot_limit_c: 70,
            timeout_s: 600,
            aispeed: PathBuf::from("/a"),
        };
        let arm = LoadedArm {
            label: ArmLabel::Single,
            spec: serde_json::from_str(
                r#"{"label": "A", "runtime": "llamacpp", "bin_dir": "/b", "model": "/m",
                    "model_variant": "Q8_0", "build_sha": "x", "diff_sha256": "clean",
                    "runtime_version": "1"}"#,
            )
            .unwrap(),
            tools: Tools {
                bin_dir: PathBuf::from("/b"),
                model: PathBuf::from("/m"),
                ngl: 99,
                extra: vec![],
            },
            model_sha256: "abc".into(),
            gguf_type: "Q8_0".into(),
            python: None,
        };
        let cell = LoadedCell {
            id: "c".into(),
            task: Task::Prefill,
            prompt_len: 512,
            streams: 1,
            gen_len: 0,
            tier: Tier::None,
            quality_cell: None,
            starts: 1,
            stop_on_nan: true,
            arms: vec![],
        };
        let step = Step {
            cell: &cell,
            arm: &arm,
            pair: 0,
            job_name: "j".into(),
            quality_ref: None,
        };
        let pre = Pre {
            settings: g.expected.clone(),
            reset: 0,
            vram_mib: 0,
            host_gb: 16,
        };
        let after = After {
            started: "t0".into(),
            ended: "t1".into(),
            reset: 0,
            vram_mib: 0,
        };
        let reason = String::new;
        for (outcome, status, why) in [
            (
                JobOutcome::NotRun { reason: reason() },
                Status::NotRun,
                InvalidReason::NotStarted,
            ),
            (
                JobOutcome::Fatal { reason: reason() },
                Status::NotRun,
                InvalidReason::NotStarted,
            ),
            (
                JobOutcome::Incomplete { reason: reason() },
                Status::Failed,
                InvalidReason::Incomplete,
            ),
        ] {
            let row = g.finish_row(&step, &pre, &outcome, &after, &mut Vec::new());
            assert_eq!((row.status, row.invalid_reasons), (status, vec![why]));
        }
    }

    #[test]
    fn card_names_are_card_plus_digits() {
        assert!(is_card_name("card0"));
        assert!(is_card_name("card12"));
        assert!(!is_card_name("card"));
        assert!(!is_card_name("card1-DP-1"));
        assert!(!is_card_name("renderD128"));
    }

    fn test_gate(run_dir: &Path) -> Gate {
        Gate {
            repo: PathBuf::from("/r"),
            run_dir: run_dir.to_path_buf(),
            run_id: "x".into(),
            card: Card {
                dev: PathBuf::from("/d"),
                hwmon: PathBuf::from("/h"),
                pci: String::new(),
            },
            expected: expected("overclock").unwrap(),
            profile: "Default".into(),
            stock: false,
            hot_limit_c: 70,
            timeout_s: 600,
            aispeed: PathBuf::from("/a"),
        }
    }

    fn py_arm(runtime: &str) -> LoadedArm {
        LoadedArm {
            label: ArmLabel::A,
            spec: serde_json::from_str(&format!(
                r#"{{"label": "A", "runtime": "{runtime}", "model": "/m", "model_variant": "bf16",
                    "build_sha": "x", "diff_sha256": "clean", "runtime_version": "plan",
                    "text": "/t.txt", "kl_base": "/k.bin", "chunks": 4, "reps": 6,
                    "extra": ["--gpu-util", "0.5"]}}"#
            ))
            .unwrap(),
            tools: Tools {
                bin_dir: PathBuf::new(),
                model: PathBuf::from("/m"),
                ngl: 99,
                extra: vec!["--gpu-util".into(), "0.5".into()],
            },
            model_sha256: "abc".into(),
            gguf_type: String::new(),
            python: Some(crate::adapter::PyTools::new(Path::new("/r"), runtime, None)),
        }
    }

    fn cell_of_task(task: Task) -> LoadedCell {
        LoadedCell {
            id: "c".into(),
            task,
            prompt_len: 512,
            streams: if task == Task::Decode { 8 } else { 1 },
            gen_len: if task == Task::Decode { 64 } else { 0 },
            tier: if task == Task::Quality {
                Tier::T2
            } else {
                Tier::None
            },
            quality_cell: None,
            starts: 1,
            stop_on_nan: true,
            arms: vec![],
        }
    }

    fn ran(exit: i32) -> JobOutcome {
        JobOutcome::Ran {
            exit,
            thermal_stop: false,
            guard_lost: false,
            guard_confirmed: true,
            hot_max_c: Some(61.0),
        }
    }

    fn pre(g: &Gate) -> Pre {
        Pre {
            settings: g.expected.clone(),
            reset: 3,
            vram_mib: 900,
            host_gb: 16,
        }
    }

    /// 60 samples, 20 ms apart from 0, with the memory clock at 1000 before sample 10 and at
    /// 1408 from then on.
    fn write_samples(run_dir: &Path, job: &str) {
        let dir = run_dir.join("watch").join(job);
        fs::create_dir_all(&dir).unwrap();
        let mut csv = String::from(
            "mono_ns,gfxclk_cur_MHz,socket_power_W,throttle_status,indep_throttle_status,hotspot_C,mem_C,busy_pct,uclk_cur_MHz\n",
        );
        for i in 0u64..60 {
            let clock = if i < 10 { 1000 } else { 1408 };
            csv.push_str(&format!(
                "{},2900,300.0,0x0,0x0,60.0,58.0,99,{clock}\n",
                i * 20_000_000
            ));
        }
        fs::write(dir.join("samples.csv"), csv).unwrap();
    }

    fn write_record(run_dir: &Path, job: &str, body: &str) {
        fs::write(
            record_path(run_dir, job),
            format!(r#"{{"v":1,"runtime_version":"0.9","tool_model_type":null,{body}}}"#),
        )
        .unwrap();
    }

    const SPEED_BODY: &str = r#""nan_seen":false,"error":null,
        "windows":[[200000000,300000000],[400000000,500000000]],"reps_s":[0.1,0.1],
        "tok_s":5120.0,"ppl":null,"kl_mean":null,"kl_max":null,"same_top_pct":null"#;

    fn conclude(g: &Gate, cell: &LoadedCell, arm: &LoadedArm, exit: i32) -> (Row, Option<String>) {
        let step = Step {
            cell,
            arm,
            pair: 0,
            job_name: "j".into(),
            quality_ref: Some("x".into()),
        };
        g.conclude(&step, &pre(g), &ran(exit), "t0".into(), Ok(3), Ok(900))
    }

    #[test]
    fn a_vllm_speed_row_takes_its_window_from_the_marked_stamps() {
        let dir = TempDir::new("marked");
        let g = test_gate(dir.path());
        write_samples(dir.path(), "j");
        write_record(dir.path(), "j", SPEED_BODY);
        let (row, err) = conclude(&g, &cell_of_task(Task::Prefill), &py_arm("vllm"), 0);
        assert_eq!(err, None);
        assert_eq!(row.status, Status::Ok, "{:?}", row.invalid_reasons);
        assert_eq!(row.window_kind, Some(WindowKind::Marked));
        // Samples 10..=15 and 20..=25; the 1000 MHz ones lie outside both windows.
        assert_eq!(row.window_samples, Some(12));
        let clock = row.mem_clock_mhz.unwrap();
        assert_eq!((clock.min, clock.mode_share), (1408.0, 1.0));
        assert_eq!(
            (row.runtime.as_str(), row.runtime_version.as_str()),
            ("vllm", "0.9")
        );
        assert_eq!((row.tok_s, row.warmups), (Some(5120.0), Some(3)));
        assert_eq!(row.reps_s, vec![0.1, 0.1]);
    }

    #[test]
    fn an_adapter_error_or_missing_record_leaves_no_numbers() {
        let dir = TempDir::new("adaptererr");
        let g = test_gate(dir.path());
        write_samples(dir.path(), "j");
        let cell = cell_of_task(Task::Prefill);
        let (row, err) = conclude(&g, &cell, &py_arm("vllm"), 0);
        assert_eq!((err, row.status, row.tok_s), (None, Status::Invalid, None));
        let body = SPEED_BODY.replace("\"error\":null", "\"error\":\"boom\"");
        write_record(dir.path(), "j", &body);
        let (row, _) = conclude(&g, &cell, &py_arm("vllm"), 0);
        assert_eq!((row.status, row.tok_s), (Status::Invalid, None));
    }

    #[test]
    fn a_python_quality_row_passes_on_the_reference_perplexity() {
        let dir = TempDir::new("pyquality");
        let g = test_gate(dir.path());
        let body = r#""nan_seen":false,"error":null,"windows":[[1,2]],"reps_s":[],"tok_s":null,
            "ppl":9.001,"ppl_ref":9.0,"kl_mean":null,"kl_max":null,"same_top_pct":null"#;
        write_record(dir.path(), "j", body);
        let cell = cell_of_task(Task::Quality);
        let (row, _) = conclude(&g, &cell, &py_arm("vllm"), 0);
        assert_eq!((row.status, row.verdict), (Status::Ok, Some(Verdict::Pass)));
        write_record(dir.path(), "j", &body.replace("9.001", "9.1"));
        let (row, _) = conclude(&g, &cell, &py_arm("vllm"), 0);
        assert_eq!(row.verdict, Some(Verdict::Fail));
    }

    #[test]
    fn a_speed_row_names_its_quality_cell_only_with_a_quality_ref() {
        let dir = TempDir::new("qcell");
        let g = test_gate(dir.path());
        write_samples(dir.path(), "j");
        write_record(dir.path(), "j", SPEED_BODY);
        let mut cell = cell_of_task(Task::Prefill);
        cell.quality_cell = Some("q".into());
        let arm = py_arm("vllm");
        let (row, _) = conclude(&g, &cell, &arm, 0);
        assert_eq!(row.quality_cell.as_deref(), Some("q"));
        let step = Step {
            cell: &cell,
            arm: &arm,
            pair: 0,
            job_name: "j".into(),
            quality_ref: None,
        };
        let (row, _) = g.conclude(&step, &pre(&g), &ran(0), "t0".into(), Ok(3), Ok(900));
        assert_eq!(row.quality_cell, None);
    }

    #[test]
    fn run_leaves_arm_b_pending_and_judges_arm_a_on_kl() {
        let dir = TempDir::new("armverdict");
        let g = test_gate(dir.path());
        let body = r#""nan_seen":false,"error":null,"windows":[[1,2]],"reps_s":[],"tok_s":null,
            "ppl":10.511639,"ppl_ref":10.507399,"kl_mean":0.0,"kl_max":0.0,"same_top_pct":100.0"#;
        write_record(dir.path(), "j", body);
        let mut cell = cell_of_task(Task::Quality);
        cell.tier = Tier::T1;
        let mut arm = py_arm("torch");
        let (row, _) = conclude(&g, &cell, &arm, 0);
        assert_eq!(row.verdict, Some(Verdict::Pass));
        arm.label = ArmLabel::B;
        let (row, _) = conclude(&g, &cell, &arm, 0);
        assert_eq!(row.verdict, Some(Verdict::Pending));
        arm.spec.report_only = true;
        let (row, _) = conclude(&g, &cell, &arm, 0);
        assert_eq!(row.verdict, Some(Verdict::ReportOnly));
    }

    #[test]
    fn unreadable_samples_or_kernel_log_leave_an_invalid_row_and_a_stop_reason() {
        let dir = TempDir::new("readfail");
        let g = test_gate(dir.path());
        write_record(dir.path(), "j", SPEED_BODY);
        let cell = cell_of_task(Task::Prefill);
        let arm = py_arm("vllm");
        // No samples.csv.
        let (row, err) = conclude(&g, &cell, &arm, 0);
        assert!(err.unwrap().contains("samples.csv"));
        assert_eq!(row.status, Status::Invalid);
        assert!(row.invalid_reasons.contains(&InvalidReason::ReadFailed));

        write_samples(dir.path(), "j");
        let step = Step {
            cell: &cell,
            arm: &arm,
            pair: 0,
            job_name: "j".into(),
            quality_ref: Some("x".into()),
        };
        for outcome in [ran(0), JobOutcome::NotRun { reason: "n".into() }] {
            let (row, err) = g.conclude(
                &step,
                &pre(&g),
                &outcome,
                "t0".into(),
                Err("journalctl exited 1".into()),
                Ok(900),
            );
            assert_eq!(err.as_deref(), Some("journalctl exited 1"));
            assert_eq!(row.status, Status::Invalid);
            assert!(row.invalid_reasons.contains(&InvalidReason::ReadFailed));
            assert_eq!(row.reset_count_after, 3);
        }
    }

    #[test]
    fn llama_rows_also_survive_unreadable_samples() {
        let dir = TempDir::new("llamaread");
        let g = test_gate(dir.path());
        fs::write(
            dir.join("j.log"),
            r#"{"n_prompt":512,"n_gen":0,"n_depth":0,"model_type":"llama Q8_0","build_commit":"abc","samples_ns":[200000000,200000000,200000000]}"#,
        )
        .unwrap();
        let mut arm = py_arm("vllm");
        arm.python = None;
        arm.gguf_type = "Q8_0".into();
        arm.spec.model_variant = "Q8_0".into();
        let (row, err) = conclude(&g, &cell_of_task(Task::Prefill), &arm, 0);
        assert!(err.unwrap().contains("samples.csv"));
        assert!(row.invalid_reasons.contains(&InvalidReason::ReadFailed));
        assert_eq!(row.tok_s, Some(2560.0));
    }

    #[test]
    fn every_bad_ending_drains_before_the_kernel_log_is_read() {
        let reason = String::new;
        assert!(needs_drain(&JobOutcome::Fatal { reason: reason() }));
        assert!(needs_drain(&JobOutcome::Incomplete { reason: reason() }));
        assert!(needs_drain(&ran(1)));
        assert!(needs_drain(&ran(124)));
        assert!(!needs_drain(&ran(0)));
        assert!(!needs_drain(&JobOutcome::NotRun { reason: reason() }));
    }

    #[test]
    fn the_fp8check_marker_can_be_claimed_only_once() {
        let dir = TempDir::new("claim");
        let marker = fp8check_marker(dir.path());
        claim_fp8check(&marker, "run-1").unwrap();
        assert!(claim_fp8check(&marker, "run-2").is_err());
        assert_eq!(
            fs::read_to_string(dir.join("runs/aispeed/fp8check.done")).unwrap(),
            "run-1\n"
        );
    }

    /// Writes a live guard (rows keep arriving) and returns the `hold` arguments for it.
    fn live_guard(dir: &Path, marker: &Path) -> (Hold, std::thread::JoinHandle<()>) {
        let guard = dir.join("g.csv");
        let ready = dir.join("ready");
        fs::write(&ready, "").unwrap();
        fs::write(&guard, "t_s,hotspot_C\n").unwrap();
        let csv = guard.clone();
        let writer = std::thread::spawn(move || {
            for i in 0..60 {
                sleep(Duration::from_millis(20));
                let mut f = OpenOptions::new().append(true).open(&csv).unwrap();
                writeln!(f, "{i},50").unwrap();
            }
        });
        let h = Hold {
            guard,
            ready,
            once: Some(marker.to_path_buf()),
            command: vec!["true".into()],
        };
        (h, writer)
    }

    #[test]
    fn a_refused_hold_leaves_the_one_time_marker_unused() {
        let dir = TempDir::new("once");
        let marker = dir.join("fp8check.done");
        let (h, writer) = live_guard(dir.path(), &marker);
        let why = admit(&h, || Err("a game".into())).unwrap_err();
        assert!(why.starts_with("busy: "), "{why}");
        assert!(!marker.exists());
        writer.join().unwrap();

        let (h, writer) = live_guard(dir.path(), &marker);
        assert_eq!(admit(&h, || Ok(())), Ok(()));
        assert!(marker.exists());
        writer.join().unwrap();

        let (h, writer) = live_guard(dir.path(), &marker);
        let why = admit(&h, || Ok(())).unwrap_err();
        assert!(why.starts_with("guard: fp8check marker"), "{why}");
        writer.join().unwrap();

        // A dead guard refuses before the claim.
        let (mut h, writer) = live_guard(dir.path(), &marker);
        h.guard = dir.join("absent.csv");
        h.once = Some(dir.join("other.done"));
        assert!(admit(&h, || Ok(())).is_err());
        assert!(!dir.join("other.done").exists());
        writer.join().unwrap();
    }

    #[test]
    fn only_the_fp8check_job_asks_hold_to_claim_the_marker() {
        let g = test_gate(Path::new("/r/x"));
        let mut arm = py_arm("torch");
        arm.spec.extra.clear();
        let wrapper = |task| {
            let cell = cell_of_task(task);
            let step = Step {
                cell: &cell,
                arm: &arm,
                pair: 0,
                job_name: "j".into(),
                quality_ref: None,
            };
            g.job_for(&step).unwrap().wrapper.join(" ")
        };
        assert!(wrapper(Task::Fp8Check).ends_with("--once /r/runs/aispeed/fp8check.done --"));
        assert!(!wrapper(Task::Prefill).contains("--once"));
    }

    fn script(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, body).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// Stands in for the runner and its wrapper: runs what follows `--` into the job log.
    const ECHO_RUNNER: &str = r#"name=$1
while [ "$1" != -- ]; do shift; done
shift
echo "runner AIS_ROUTE=${AIS_ROUTE-unset}" > "$LLM_RUN/$name.log"
"$@" >> "$LLM_RUN/$name.log" 2>&1
printf 'exit=%s thermal_stop=0 guard_lost=0\ngpu_lock=held.lock\n' "$?" > "$LLM_RUN/$name.meta"
"#;

    /// Stands in for a tool or Python: shows who ran, the variables it saw and its arguments.
    const ECHO_TOOL: &str = "#!/bin/sh
echo \"ran=$0\"
echo \"route=${AIS_ROUTE-unset} opt=${AIS_OPT-unset}\"
echo \"args=$*\"
";

    fn run_echo(dir: &Path, arm: &LoadedArm, job: &str) -> (String, Row) {
        let mut g = test_gate(dir);
        g.repo = dir.to_path_buf();
        let runner = dir.join("runner.sh");
        fs::write(&runner, ECHO_RUNNER).unwrap();
        let cell = cell_of_task(Task::Prefill);
        let step = Step {
            cell: &cell,
            arm,
            pair: 0,
            job_name: job.into(),
            quality_ref: None,
        };
        let mut spec = g.job_for(&step).unwrap();
        spec.runner = vec!["sh".into(), runner.to_string_lossy().into_owned()];
        let outcome = run_job(&spec).unwrap();
        assert!(
            matches!(outcome, JobOutcome::Ran { exit: 0, .. }),
            "{outcome:?}"
        );
        let log = fs::read_to_string(dir.join(format!("{job}.log"))).unwrap();
        let after = After {
            started: "t0".into(),
            ended: "t1".into(),
            reset: 0,
            vram_mib: 0,
        };
        let row = g.base_row(&step, &pre(&g), &after);
        assert_eq!(row.lock_slot, "held.lock");
        (log, row)
    }

    fn set(arm: &mut LoadedArm, pairs: &[(&str, &str)]) {
        arm.spec.settings = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
    }

    #[test]
    fn each_llama_arms_settings_and_build_reach_the_workload_and_the_row() {
        let dir = TempDir::new("apply");
        let arm = |build: &str| {
            let bin_dir = dir.join(build);
            script(&bin_dir.join("llama-bench"), ECHO_TOOL);
            let mut a = py_arm("vllm");
            a.python = None;
            a.spec.runtime = "llamacpp".into();
            a.spec.expected_rep_s = Some(0.2);
            a.spec.extra.clear();
            a.tools.extra.clear();
            a.tools.bin_dir = bin_dir;
            a
        };
        let mut base = arm("base");
        set(&mut base, &[("env.AIS_ROUTE", "off")]);
        let mut work = arm("work");
        set(
            &mut work,
            &[
                ("env.AIS_ROUTE", "b 0"),
                ("env.AIS_OPT", "1"),
                ("flag.-ub", "2048"),
            ],
        );

        let (log, row) = run_echo(dir.path(), &base, "a");
        let bin = base.tools.bin_dir.join("llama-bench");
        assert!(log.contains(&format!("ran={}\n", bin.display())), "{log}");
        assert!(log.contains("route=off opt=unset\n"), "{log}");
        assert!(!log.contains("-ub"), "{log}");
        assert!(log.contains("runner AIS_ROUTE=unset\n"), "{log}");
        assert_eq!(row.settings["env.AIS_ROUTE"], "off");
        assert_eq!(
            row.settings["bin_dir"],
            base.tools.bin_dir.to_string_lossy()
        );
        assert_eq!(row.settings["ngl"], "99");
        assert_eq!(row.settings.len(), 3);

        let (log, row) = run_echo(dir.path(), &work, "b");
        let bin = work.tools.bin_dir.join("llama-bench");
        assert!(log.contains(&format!("ran={}\n", bin.display())), "{log}");
        assert!(log.contains("route=b 0 opt=1\n"), "{log}");
        assert!(log.contains(" -ub 2048\n"), "{log}");
        assert_eq!(row.settings["flag.-ub"], "2048");
        assert_eq!(row.settings.len(), 5);
    }

    #[test]
    fn a_python_arms_settings_win_over_the_env_file_and_reach_the_adapter() {
        let dir = TempDir::new("applypy");
        let env_file = dir.join("env.sh");
        fs::write(&env_file, "export AIS_ROUTE=from-file AIS_OPT=from-file\n").unwrap();
        let python = dir.join("venv-b/bin/python");
        script(&python, ECHO_TOOL);
        let mut arm = py_arm("vllm");
        arm.spec.extra.clear();
        arm.tools.extra = vec!["--keep".into()];
        arm.python = Some(crate::adapter::PyTools {
            env_file,
            python: python.clone(),
            script: "/s/adapter.py".into(),
        });
        set(
            &mut arm,
            &[("env.AIS_ROUTE", "b0"), ("flag.--gpu-util", "0.6")],
        );

        let (log, row) = run_echo(dir.path(), &arm, "p");
        assert!(
            log.contains(&format!("ran={}\n", python.display())),
            "{log}"
        );
        assert!(log.contains("route=b0 opt=from-file\n"), "{log}");
        assert!(log.contains(" --gpu-util 0.6 --keep\n"), "{log}");
        assert_eq!(row.settings["python"], python.to_string_lossy());
        assert_eq!(row.settings["extra"], "--keep");
        assert_eq!(row.settings.len(), 4);
    }

    #[test]
    fn an_fp8_torch_arm_passes_fp8_to_the_adapter() {
        let cell = cell_of_task(Task::Decode);
        let out = Path::new("/o.json");
        let mut arm = py_arm("torch");
        let argv = adapter_argv(&cell, &arm, out, Applied::default()).unwrap();
        assert!(!argv.iter().any(|a| a == "--fp8"), "{argv:?}");
        arm.spec.model_variant = "fp8".into();
        let argv = adapter_argv(&cell, &arm, out, Applied::default()).unwrap();
        assert_eq!(argv.iter().filter(|a| *a == "--fp8").count(), 1, "{argv:?}");
        let mut vllm = py_arm("vllm");
        vllm.spec.model_variant = "fp8".into();
        let argv = adapter_argv(&cell, &vllm, out, Applied::default()).unwrap();
        assert!(!argv.iter().any(|a| a == "--fp8"), "{argv:?}");
    }

    #[test]
    fn decode_mode_reaches_only_the_torch_decode_task() {
        let out = Path::new("/o.json");
        let graph = || Applied {
            env: vec![],
            flags: vec![
                "--decode-mode".into(),
                "graph".into(),
                "--x".into(),
                "1".into(),
            ],
        };
        let has_mode = |argv: &[String]| argv.iter().any(|a| a == "--decode-mode" || a == "graph");
        let torch = py_arm("torch");
        let argv = adapter_argv(&cell_of_task(Task::Decode), &torch, out, graph()).unwrap();
        assert!(has_mode(&argv), "{argv:?}");
        for task in [Task::Quality, Task::Prefill] {
            let argv = adapter_argv(&cell_of_task(task), &torch, out, graph()).unwrap();
            assert!(!has_mode(&argv), "{argv:?}");
            assert!(
                argv.windows(2).any(|w| w[0] == "--x" && w[1] == "1"),
                "{argv:?}"
            );
        }
    }

    #[test]
    fn an_unreadable_job_record_leaves_an_invalid_row() {
        let g = test_gate(Path::new("/r/x"));
        let cell = cell_of_task(Task::Prefill);
        let arm = py_arm("vllm");
        let step = Step {
            cell: &cell,
            arm: &arm,
            pair: 0,
            job_name: "j".into(),
            quality_ref: None,
        };
        let outcome = JobOutcome::Unreadable {
            reason: "garbled".into(),
        };
        assert!(needs_drain(&outcome));
        let (row, err) = g.conclude(&step, &pre(&g), &outcome, "t0".into(), Ok(3), Ok(900));
        assert_eq!(err, None);
        assert_eq!(
            (row.status, row.invalid_reasons),
            (Status::Invalid, vec![InvalidReason::ReadFailed])
        );
    }

    #[test]
    fn adapter_command_lines_per_task() {
        let out = Path::new("/o.json");
        let tail = |task, runtime: &str| {
            let argv = tool_argv(&cell_of_task(task), &py_arm(runtime), out).unwrap();
            assert_eq!(
                &argv[..8],
                [
                    "bash",
                    "-c",
                    r#". "$0" && exec "$@""#,
                    "/r/build/ai-speed/env-venv.sh",
                    &format!("/r/build/ai-speed/venv-{runtime}/bin/python"),
                    "-I",
                    "-B",
                    &format!("/r/src/aispeed/adapters/{runtime}_adapter.py"),
                ]
            );
            argv[8..].join(" ")
        };
        let head = "--model /m --text /t.txt --out /o.json";
        let extra = "--gpu-util 0.5";
        assert_eq!(
            tail(Task::Decode, "vllm"),
            format!("--task decode {head} --prompt-len 512 --streams 8 --reps 6 --warmups 3 --gen-len 64 {extra}")
        );
        assert_eq!(
            tail(Task::Quality, "vllm"),
            format!("--task quality {head} --ctx 512 --chunks 4 --ref /k.bin {extra}")
        );
        assert_eq!(
            tail(Task::Fp8Check, "torch"),
            format!("--task fp8check {head} --ctx 512 --chunks 4 --fp8 {extra}")
        );
    }
}
