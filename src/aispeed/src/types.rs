use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Hard ceiling on fresh process starts per arm per cell.
pub const MAX_STARTS: u32 = 3;
/// Fewest ok rows per side before a ratio may be reported.
pub const MIN_OK: usize = 3;
pub const MIN_WINDOW_SAMPLES: u32 = 5;
pub const MIN_MODE_SHARE: f64 = 0.95;
/// Samples this close to the window median count as one clock level for `ClockStat::mode_share`.
pub const MODE_BUCKET_MHZ: f64 = 5.0;
/// All compared rows must lie within this of one common memory clock.
pub const COMMON_CLOCK_TOL_MHZ: f64 = 10.0;
/// Largest (max - min) / median of one side for which a ratio is still reported.
pub const MAX_SPREAD: f64 = 0.10;
/// Thermal stops, counted over the whole plan, that end it.
pub const MAX_THERMAL_STOPS: u32 = 2;
/// Wait after a timeout or nonzero exit before reading the system log and clocks.
pub const DRAIN_SECS: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArmLabel {
    A,
    B,
    #[serde(rename = "single")]
    Single,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Prefill,
    Decode,
    Quality,
    /// The one-time check that the FP8 matrix path is deterministic.
    #[serde(rename = "fp8check")]
    Fp8Check,
}

impl Task {
    pub fn is_speed(self) -> bool {
        matches!(self, Task::Prefill | Task::Decode)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tier {
    T0,
    T1,
    T2,
    #[serde(rename = "none")]
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecodeMethod {
    #[serde(rename = "t_n_minus_t_1")]
    TnMinusT1,
    #[serde(rename = "tool_tg")]
    ToolTg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowKind {
    Marked,
    /// Length of the timed work, ending at the last busy sample.
    Tail,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Fail,
    ReportOnly,
    /// Arm B as stored by `run`: its bar needs arm A's row, which may not exist yet.
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Invalid,
    Failed,
    NotRun,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InvalidReason {
    ThermalStop,
    GuardLost,
    GuardUnconfirmed,
    DeviceReset,
    MemClockMixed,
    TooFewSamples,
    Untiered,
    VariantMismatch,
    Nan,
    NonzeroExit,
    MissingField,
    /// The workload never started.
    NotStarted,
    /// The workload may have started but left no final record.
    Incomplete,
    /// Something that should have been read after the job could not be.
    ReadFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClockStat {
    pub min: f64,
    pub median: f64,
    pub max: f64,
    /// Fraction (0..=1) of samples within `MODE_BUCKET_MHZ` of the median, inclusive.
    pub mode_share: f64,
}

/// One fresh-process start of one measured cell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub schema: u32,
    pub run_id: String,
    pub job_name: String,
    pub lock_slot: String,
    /// RFC 3339.
    pub start_utc: String,
    pub end_utc: String,
    pub arm: ArmLabel,
    pub pair_id: u32,
    /// 0-based, counted per arm.
    pub start_index: u32,
    pub starts_planned: u32,
    pub runtime: String,
    pub runtime_version: String,
    pub build_sha: String,
    /// "clean" when the source tree has no diff.
    pub diff_sha256: String,
    pub patch_id: Option<String>,
    /// Environment variables and flags that differ between arms. A quality row covers a speed
    /// row only if the two maps are equal.
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    pub model_file: String,
    /// For a model split over several files: the hash of its sorted "<relpath> <sha256>" lines.
    pub model_sha256: String,
    pub model_variant: String,
    /// What the measured tool itself reports; space-separated words.
    pub tool_model_type: Option<String>,
    pub task: Task,
    pub prompt_len: Option<u32>,
    pub streams: Option<u32>,
    pub depth: Option<u32>,
    pub gen_len: Option<u32>,
    /// Timed repetitions in seconds, warm-ups already removed.
    #[serde(default)]
    pub reps_s: Vec<f64>,
    pub warmups: Option<u32>,
    pub tok_s: Option<f64>,
    pub decode_method: Option<DecodeMethod>,
    pub tier: Tier,
    /// `run_id` of the quality row that covers this build and model.
    pub quality_ref: Option<String>,
    /// Plan id of that quality cell; absent in rows stored before it was recorded.
    #[serde(default)]
    pub quality_cell: Option<String>,
    pub verdict: Option<Verdict>,
    pub ppl: Option<f64>,
    pub ppl_ref: Option<f64>,
    pub kl_mean: Option<f64>,
    pub kl_max: Option<f64>,
    pub kl_p99: Option<f64>,
    pub same_top_pct: Option<f64>,
    pub tokens_equal: Option<bool>,
    pub logits_equal: Option<bool>,
    pub profile: String,
    pub power_cap_w: u32,
    pub perf_level: String,
    pub tune_core_offset_mhz: i32,
    pub tune_volt_offset_mv: i32,
    pub tune_mem_max_mhz: u32,
    pub window_kind: Option<WindowKind>,
    pub window_samples: Option<u32>,
    /// Samples taken inside the measurement window only.
    pub mem_clock_mhz: Option<ClockStat>,
    pub core_clock_mhz: Option<ClockStat>,
    /// Limit bit name to number of samples with the bit set.
    #[serde(default)]
    pub throttle_bits: BTreeMap<String, u32>,
    pub power_w_median: Option<f64>,
    pub hot_c_max: Option<f64>,
    pub mem_c_max: Option<f64>,
    pub thermal_stop: bool,
    pub guard_lost: bool,
    pub guard_confirmed: bool,
    pub reset_count_before: u32,
    pub reset_count_after: u32,
    pub vram_used_before_mib: u64,
    pub vram_used_after_mib: u64,
    pub host_avail_gb: u64,
    pub exit: i32,
    pub status: Status,
    pub invalid_reasons: Vec<InvalidReason>,
    pub nan_seen: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellSummary {
    pub n: usize,
    pub median: f64,
    pub p10: f64,
    pub p90: f64,
    pub min: f64,
    pub max: f64,
    /// Every counted start's value, in input order.
    pub values: Vec<f64>,
}

/// A watched limit bit that was set during some counted samples of one side.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThrottleWarning {
    pub side: ArmLabel,
    pub bit: String,
    pub samples: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub a: CellSummary,
    pub b: CellSummary,
    /// Median of B over median of A; `None` when `wide_spread` is not empty.
    pub ratio: Option<f64>,
    /// Sides whose (max - min) / median exceeds `MAX_SPREAD`.
    pub wide_spread: Vec<ArmLabel>,
    /// Set when the quality requirement was skipped on request.
    pub unproven: bool,
    /// Set when a covering quality row is `report_only` and that was allowed.
    pub quality_changed: bool,
    pub throttle_warnings: Vec<ThrottleWarning>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompareOptions {
    pub min_ok: usize,
    /// Skip the quality requirement; the result is marked unproven.
    pub speed_only: bool,
    pub allow_report_only: bool,
    /// Names in `Row::throttle_bits` that are worth a warning.
    pub watch_bits: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    TooFewOk {
        side: ArmLabel,
        ok: usize,
        need: usize,
    },
    ProfileDiffers,
    MemClockDiffers,
    ModelDiffers,
    /// No quality row is named, or none with that `run_id` exists.
    QualityMissing {
        side: ArmLabel,
    },
    /// The named quality row was made with something else; `field` is the first difference.
    QualityMismatch {
        side: ArmLabel,
        field: String,
    },
    /// The covering quality row is not ok, or its verdict is neither pass nor report_only.
    QualityNotPassed {
        side: ArmLabel,
    },
    QualityReportOnly {
        side: ArmLabel,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    pub kl_mean_max: f64,
    /// Arm B's mean KL may exceed arm A's, both against the same base logits, by at most this.
    pub kl_delta_max: f64,
    /// Sanity cap on arm A's mean KL against a full-precision base: far above the ~1.7e-5 of the
    /// unmodified FP8 route, far below a broken route, so a bug shared by both arms cannot pass.
    pub kl_baseline_max: f64,
    pub ppl_delta_max: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bench {
    pub n_prompt: u32,
    pub n_gen: u32,
    pub n_depth: u32,
    pub model_type: String,
    pub build_commit: String,
    pub samples_ns: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Batched {
    pub pp: u32,
    pub tg: u32,
    pub b: u32,
    pub t_pp_s: f64,
    pub s_pp: f64,
    pub t_tg_s: f64,
    pub s_tg: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Quality {
    pub ppl: Option<f64>,
    pub ppl_base: Option<f64>,
    pub ppl_delta: Option<f64>,
    pub kl_mean: Option<f64>,
    pub kl_max: Option<f64>,
    pub kl_p99: Option<f64>,
    pub same_top_pct: Option<f64>,
}

/// CSV header names, chosen by the caller.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Columns {
    pub mono_ns: String,
    pub mem_clock: String,
    pub core_clock: String,
    /// Bit word whose bits have names.
    pub limit_a: String,
    /// Second bit word, counted by bit number only.
    pub limit_b: String,
    pub power: String,
    pub hot: String,
    pub memt: String,
    pub busy: String,
}

/// `None` means the value was empty or the sensor read failed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub mono_ns: u64,
    pub mem_clock: Option<u32>,
    pub core_clock: Option<u32>,
    pub limit_a: Option<u64>,
    pub limit_b: Option<u64>,
    pub power: Option<f64>,
    pub hot: Option<f64>,
    pub memt: Option<f64>,
    pub busy: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Window {
    /// Inclusive `(start_ns, end_ns)` pairs on the same clock as `Sample::mono_ns`.
    Marked(Vec<(u64, u64)>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowSummary {
    pub samples: u32,
    pub mem_clock: Option<ClockStat>,
    pub core_clock: Option<ClockStat>,
    pub limit_counts: BTreeMap<String, u32>,
    pub power_median: Option<f64>,
    pub hot_max: Option<f64>,
    pub memt_max: Option<f64>,
    pub flags: Vec<InvalidReason>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub vendor: String,
    pub device: String,
    pub power_cap_w: u32,
    pub perf_level: String,
    pub clock_offset_mhz: i32,
    pub volt_offset_mv: i32,
    pub mem_clock_max_mhz: u32,
}

/// File names inside the device and sensor directories, chosen by the caller.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceFiles {
    pub vendor: String,
    pub device: String,
    pub power_cap: String,
    pub perf_level: String,
    pub tune: String,
}

/// Section headers of the tuning text file, without the trailing colon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TuneKeys {
    pub clock_offset: String,
    pub mem_clock: String,
    pub volt_offset: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    pub runner: Vec<String>,
    pub env: Vec<(String, String)>,
    pub run_dir: PathBuf,
    pub name: String,
    pub hot_limit_c: u32,
    pub timeout_s: u32,
    pub wrapper: Vec<String>,
    pub command: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobOutcome {
    /// The workload never started; safe to retry.
    NotRun { reason: String },
    /// The setup or the safety guard is wrong; the whole plan stops.
    Fatal { reason: String },
    /// The workload may have started but no final record was written; never retried.
    Incomplete { reason: String },
    /// The runner ran, but what it left could not be read; never retried.
    Unreadable { reason: String },
    Ran {
        exit: i32,
        thermal_stop: bool,
        guard_lost: bool,
        guard_confirmed: bool,
        hot_max_c: Option<f64>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    /// Pause before every start.
    pub cooldown_secs: u64,
    /// Retries per start, for rows that never started only.
    pub retry_not_run: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    /// Rows handed to the sink.
    pub done: u32,
    pub stopped: Option<String>,
}
