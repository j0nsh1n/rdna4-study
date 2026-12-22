//! aispeed: fresh-process speed of llama.cpp, vLLM and PyTorch builds and models on the RDNA 4 card, A against B,
//! run through the study's locked runner (`scripts/study-llm.sh`). Design: RIG-DESIGN.md.
//!
//! Commands:
//!   aispeed run PLAN.json
//!   aispeed hold --guard-csv FILE --ready FILE [--once FILE] -- CMD...   (the wrapper inside a job)
//!   aispeed compare ROWS.jsonl CELL_ID [--quality Q.jsonl] [--speed-only] [--allow-report-only]
//!
//! Plan file (JSON; unknown keys are errors). Output goes to <repo>/runs/aispeed/<UTC>-<tag>/.
//! ```json
//! {
//!   "tag": "pp512-tg128",            // run name suffix: letters, digits, '-' and '_'
//!   "repo": "/path/to/rdna4-study",    // the study checkout: the runner and runs/ live here
//!   "profile": "Default",            // LACT profile name: "Testing" for stock, "Default" for overclock
//!   "expect": "overclock",           // "stock" or "overclock": card values read back before each start
//!   "hot_limit_c": 60,               // runner's hot-start limit
//!   "timeout_s": 900,                // runner's job timeout
//!   "cooldown_secs": 30,             // optional, default 30: pause before every start
//!   "retry_not_run": 1,              // optional, default 1 (0 or 1): retries of starts that never ran
//!   "cells": [
//!     { "id": "q-kld", "task": "quality", "tier": "T1", "starts": 1,
//!       "arms": [ { "label": "A", ...arm } ] },
//!     { "id": "pp512", "task": "prefill", "prompt_len": 512, "quality_cell": "q-kld",
//!       "starts": 3, "arms": [ { "label": "A", ...arm }, { "label": "B", ...arm } ] },
//!     { "id": "tg128-b8", "task": "decode", "prompt_len": 128, "gen_len": 128, "streams": 8,
//!       "quality_cell": "q-kld", "starts": 3, "stop_on_nan": true, "arms": [ ... ] }
//!   ]
//! }
//! ```
//! Settings: each key is `env.NAME` (an environment variable of the workload only, passed as
//! `env NAME=value` in front of it) or `flag.-x` (appends `-x VALUE`; llama.cpp: -b -ub -fa -ctk
//! -ctv -t; vLLM: --gpu-util --batched-tokens --max-len --cudagraph-mode --kv-cache-dtype; PyTorch:
//! --decode-mode). Anything else is refused.
//! `bin_dir` (llama.cpp) or `venv` (Python) selects the build. A row's `settings` holds the keys
//! plus `bin_dir` and `ngl`, or `python`, and `extra` when given.
//! Every arm: `label` "A" or "B" (with one arm, any label), `runtime` "llamacpp", "vllm" or
//! "torch", `model_variant`, `build_sha`, `diff_sha256`, `runtime_version`, `settings`,
//! `patch_id`, `extra` (more flags).
//! llama.cpp arm: `bin_dir` (holds llama-bench, llama-batched-bench and llama-perplexity), `model` (a GGUF file),
//! `ngl` (default 99). Prefill arms also need `expected_rep_s` (seconds per repetition, which
//! sets the repetition count).
//! Python arm: `model` (a folder), optional `venv` (default <repo>/build/ai-speed/venv-<runtime>),
//! `text`, and on speed cells `reps` (default 5) and `warmups` (default and floor 3).
//! PyTorch runs `model_variant` "bf16" or "fp8" (the study's FP8 linears; the rig passes --fp8).
//! Quality arms need `text`, `chunks`, `kl_base` (reference logits, made beforehand) and may set
//! `report_only`; llama.cpp arms also `mode` "kld". Tiers that can pass: T1 and T2 for llama.cpp
//! and PyTorch, T2 for vLLM (no KL divergence).
//! An "fp8check" cell: one "torch" arm with `model_variant` "fp8", `text`, `chunks`; 1 start;
//! stock profile; runs once ever (runs/aispeed/fp8check.done) and stops the plan unless ok.
//! Rules: quality cells come first; every speed cell names an earlier quality cell whose arm of
//! the same label has the same runtime, build, diff, model, settings, `bin_dir`, `venv`, `ngl`
//! and `extra`; 1 to 3 starts;
//! 1 or 2 arms.

mod adapter;
mod apply;
mod gate;
mod llamacpp;
#[cfg(test)]
#[allow(dead_code)]
#[path = "testdir.rs"]
mod testdir;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread::sleep;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aispeed::compare::cell_of;
use aispeed::types::{
    ArmLabel, CompareOptions, Comparison, InvalidReason, JobOutcome, Outcome, Policy, Row,
    Settings, Status, Task, Tier, Verdict, MAX_STARTS, MAX_THERMAL_STOPS, MIN_OK,
};
use aispeed::{compare, hold, jobs, parse, precheck, rows, samples, stats, types};
use serde::Deserialize;

use adapter::{PyTools, MIN_WARMUPS};
use gate::Gate;
use llamacpp::Tools;

const DEFAULT_COOLDOWN_SECS: u64 = 30;
const DEFAULT_RETRY: u32 = 1;
const DEFAULT_NGL: u32 = 99;
/// Throttler bits whose samples are worth a warning in `compare`.
const TEMP_WATCH: [&str; 3] = ["TEMP_HOTSPOT", "TEMP_MEM", "PROCHOT_GFX"];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanFile {
    tag: String,
    repo: PathBuf,
    profile: String,
    expect: String,
    hot_limit_c: u32,
    timeout_s: u32,
    #[serde(default = "default_cooldown")]
    cooldown_secs: u64,
    #[serde(default = "default_retry")]
    retry_not_run: u32,
    cells: Vec<PlanCell>,
}

fn default_cooldown() -> u64 {
    DEFAULT_COOLDOWN_SECS
}

fn default_retry() -> u32 {
    DEFAULT_RETRY
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanCell {
    id: String,
    task: Task,
    #[serde(default)]
    prompt_len: u32,
    #[serde(default)]
    streams: u32,
    #[serde(default)]
    gen_len: u32,
    tier: Option<Tier>,
    quality_cell: Option<String>,
    starts: u32,
    #[serde(default = "default_true")]
    stop_on_nan: bool,
    arms: Vec<PlanArm>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanArm {
    label: String,
    runtime: String,
    /// llama.cpp only.
    #[serde(default)]
    bin_dir: PathBuf,
    /// Python runtimes only.
    venv: Option<PathBuf>,
    reps: Option<u32>,
    warmups: Option<u32>,
    model: PathBuf,
    model_variant: String,
    #[serde(default = "default_ngl")]
    ngl: u32,
    #[serde(default)]
    extra: Vec<String>,
    #[serde(default)]
    settings: BTreeMap<String, String>,
    patch_id: Option<String>,
    build_sha: String,
    diff_sha256: String,
    runtime_version: String,
    expected_rep_s: Option<f64>,
    mode: Option<String>,
    text: Option<PathBuf>,
    chunks: Option<u32>,
    kl_base: Option<PathBuf>,
    #[serde(default)]
    report_only: bool,
}

fn default_ngl() -> u32 {
    DEFAULT_NGL
}

/// A plan cell with its files checked and its model hashed, ready to schedule.
struct LoadedCell {
    id: String,
    task: Task,
    prompt_len: u32,
    streams: u32,
    gen_len: u32,
    /// Quality cells carry their tier; speed cells keep `Tier::None` and name a quality cell.
    tier: Tier,
    quality_cell: Option<String>,
    starts: u32,
    stop_on_nan: bool,
    arms: Vec<LoadedArm>,
}

struct LoadedArm {
    label: ArmLabel,
    spec: PlanArm,
    tools: Tools,
    model_sha256: String,
    /// llama.cpp only; empty for Python arms.
    gguf_type: String,
    /// Set for vLLM and PyTorch arms.
    python: Option<PyTools>,
}

/// One start to run: its cell and arm, the pair it belongs to, and its attempt number.
struct Step<'a> {
    cell: &'a LoadedCell,
    arm: &'a LoadedArm,
    pair: u32,
    job_name: String,
    /// The run id of the covering quality cell, once that cell has an ok row.
    quality_ref: Option<String>,
}

/// What one start produced: its row, the runner's outcome, and the settings read back.
struct Attempt {
    row: Row,
    outcome: JobOutcome,
    settings: Settings,
    /// A read after the job failed; the plan stops once the row is written.
    read_error: Option<String>,
}

/// Runs one start. `start` does the gate, the job and the row; `record` appends the row. An `Err` from `start` is a gate or setup failure and ends the plan.
trait Env {
    fn start(&mut self, step: &Step) -> Result<Attempt, String>;
    fn record(&mut self, row: &Row) -> Result<(), String>;
}

fn check_id(kind: &str, id: &str) -> Result<(), String> {
    let ok = !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if ok {
        Ok(())
    } else {
        Err(format!("{kind} {id:?} must be letters, digits, '-' or '_'"))
    }
}

/// Checks a plan without touching the disk.
fn check_plan(p: &PlanFile) -> Result<(), String> {
    check_id("tag", &p.tag)?;
    gate::expected(&p.expect)?;
    // The runner applies its stock check only under the name "Testing", so a mislabelled plan
    // would skip it.
    let profile = gate::profile_for(&p.expect)?;
    if p.profile != profile {
        return Err(format!(
            "expect {:?} goes with profile {profile:?}, not {:?}",
            p.expect, p.profile
        ));
    }
    if p.timeout_s == 0 {
        return Err("timeout_s must be above 0".into());
    }
    if p.retry_not_run > 1 {
        return Err("retry_not_run must be 0 or 1".into());
    }
    if p.cells.is_empty() {
        return Err("no cells".into());
    }
    let mut ids: BTreeSet<&str> = BTreeSet::new();
    for (ci, cell) in p.cells.iter().enumerate() {
        check_id("cell id", &cell.id)?;
        if !ids.insert(cell.id.as_str()) {
            return Err(format!("cell id {:?} is used twice", cell.id));
        }
        check_cell(p, ci, cell).map_err(|e| format!("cell {:?}: {e}", cell.id))?;
    }
    if p.cells.iter().filter(|c| c.task == Task::Fp8Check).count() > 1 {
        return Err("fp8check runs once; the plan has more than one".into());
    }
    Ok(())
}

fn check_cell(p: &PlanFile, ci: usize, cell: &PlanCell) -> Result<(), String> {
    if cell.starts == 0 || cell.starts > MAX_STARTS {
        return Err(format!(
            "starts must be 1 to {MAX_STARTS}, got {}",
            cell.starts
        ));
    }
    match cell.arms.len() {
        1 => {}
        2 => {
            if cell.arms[0].label != "A" || cell.arms[1].label != "B" {
                return Err("two arms must be labelled \"A\" then \"B\"".into());
            }
        }
        n => return Err(format!("1 or 2 arms, got {n}")),
    }
    for arm in &cell.arms {
        check_arm(arm)?;
    }
    match cell.task {
        Task::Quality => check_quality_cell(cell),
        Task::Prefill | Task::Decode => check_speed_cell(p, ci, cell),
        Task::Fp8Check => check_fp8_cell(p, cell),
    }
}

fn check_arm(arm: &PlanArm) -> Result<(), String> {
    match arm.runtime.as_str() {
        "llamacpp" if arm.bin_dir.as_os_str().is_empty() => {
            return Err("a llama.cpp arm needs bin_dir".into())
        }
        "llamacpp" | "vllm" => {}
        "torch" => {
            if arm.extra.iter().any(|a| a.starts_with("--fp8")) {
                return Err("--fp8 is not allowed in extra: set model_variant to \"fp8\"".into());
            }
        }
        other => {
            return Err(format!(
                "runtime must be \"llamacpp\", \"vllm\" or \"torch\", got {other:?}"
            ))
        }
    }
    if [&arm.build_sha, &arm.diff_sha256, &arm.runtime_version]
        .iter()
        .any(|s| s.trim().is_empty())
    {
        return Err("build_sha, diff_sha256 and runtime_version must be given".into());
    }
    apply::parse(&arm.runtime, &arm.settings, &arm.extra)?;
    Ok(())
}

/// The PyTorch adapter reports its own weight type, so another label could never match.
fn check_torch_variant(arm: &PlanArm, want: &[&str]) -> Result<(), String> {
    if arm.runtime == "torch"
        && !want
            .iter()
            .any(|w| arm.model_variant.eq_ignore_ascii_case(w))
    {
        return Err(format!(
            "model_variant of this torch arm must be {want:?}, got {:?}",
            arm.model_variant
        ));
    }
    Ok(())
}

/// Refuses every quality cell that could not produce an ok, comparable row.
fn check_quality_cell(cell: &PlanCell) -> Result<(), String> {
    let tier = match cell.tier {
        Some(t @ (Tier::T1 | Tier::T2)) => t,
        Some(Tier::T0) => {
            return Err("tier T0 cannot pass: no tool here reports tokens_equal".into())
        }
        _ => return Err("a quality cell needs a tier (T1 or T2)".into()),
    };
    if cell.quality_cell.is_some() {
        return Err("a quality cell cannot name a quality cell".into());
    }
    for arm in &cell.arms {
        match (arm.runtime.as_str(), arm.mode.as_deref()) {
            // Only the KL mode prints the reference perplexity that T1 and T2 compare with.
            ("llamacpp", Some("kld")) => {}
            ("llamacpp", other) => {
                return Err(format!(
                    "a llama.cpp quality arm needs mode \"kld\", got {other:?}"
                ))
            }
            (_, Some(_)) => return Err("mode is for llama.cpp arms only".into()),
            ("vllm", None) if tier == Tier::T1 => {
                return Err("vLLM has no KL divergence, so tier T1 cannot pass; use T2".into())
            }
            (_, None) => {}
        }
        check_torch_variant(arm, &["bf16", "fp8"])?;
        if arm.kl_base.is_none() {
            return Err("a quality arm needs kl_base (the reference logits)".into());
        }
        if arm.text.is_none() {
            return Err("a quality arm needs text".into());
        }
        if arm.chunks.unwrap_or(0) == 0 {
            return Err("a quality arm needs chunks above 0".into());
        }
    }
    // B's perplexity is set against A's, so both must measure the same thing.
    if let [a, b] = cell.arms.as_slice() {
        for (what, same) in [
            ("text", a.text == b.text),
            ("chunks", a.chunks == b.chunks),
            ("kl_base", a.kl_base == b.kl_base),
            ("runtime", a.runtime == b.runtime),
            ("model", a.model == b.model),
        ] {
            if !same {
                return Err(format!("quality arms A and B must share {what}"));
            }
        }
    }
    Ok(())
}

fn check_speed_cell(p: &PlanFile, ci: usize, cell: &PlanCell) -> Result<(), String> {
    if cell.tier.is_some() {
        return Err("a speed cell takes its tier from its quality cell, not from tier".into());
    }
    if cell.prompt_len == 0 {
        return Err("prompt_len must be above 0".into());
    }
    if cell.task == Task::Decode && (cell.gen_len == 0 || cell.streams == 0) {
        return Err("a decode cell needs gen_len and streams above 0".into());
    }
    for arm in &cell.arms {
        if arm.runtime == "llamacpp" {
            if cell.task == Task::Prefill && arm.expected_rep_s.is_none() {
                return Err("a prefill arm needs expected_rep_s".into());
            }
            continue;
        }
        check_torch_variant(arm, &["bf16", "fp8"])?;
        if arm.text.is_none() {
            return Err("a Python arm needs text".into());
        }
        if arm.warmups.is_some_and(|w| w < MIN_WARMUPS) {
            return Err(format!("warmups must be at least {MIN_WARMUPS}"));
        }
        if arm.reps == Some(0) {
            return Err("reps must be above 0".into());
        }
        if cell.task == Task::Decode && cell.gen_len < 2 {
            return Err("a Python decode cell needs gen_len of at least 2".into());
        }
    }
    let qid = cell
        .quality_cell
        .as_deref()
        .ok_or("a speed cell needs quality_cell (the quality cell that covers it)")?;
    let Some(qi) = p.cells.iter().position(|c| c.id == qid) else {
        return Err(format!("quality_cell {qid:?} is not in the plan"));
    };
    if qi >= ci || p.cells[qi].task != Task::Quality {
        return Err(format!(
            "quality_cell {qid:?} must be an earlier quality cell"
        ));
    }
    // The same things `compare` requires of a covering quality row.
    for arm in &cell.arms {
        let Some(qa) = p.cells[qi].arms.iter().find(|a| a.label == arm.label) else {
            return Err(format!("quality cell {qid:?} has no arm {:?}", arm.label));
        };
        for (what, same) in [
            ("settings", qa.settings == arm.settings),
            ("runtime", qa.runtime == arm.runtime),
            ("build_sha", qa.build_sha == arm.build_sha),
            ("diff_sha256", qa.diff_sha256 == arm.diff_sha256),
            ("model", qa.model == arm.model),
            ("bin_dir", qa.bin_dir == arm.bin_dir),
            ("venv", qa.venv == arm.venv),
            ("ngl", qa.ngl == arm.ngl),
            ("extra", qa.extra == arm.extra),
        ] {
            if !same {
                return Err(format!(
                    "arm {:?}: {what} differs from quality cell {qid:?}",
                    arm.label
                ));
            }
        }
    }
    Ok(())
}

fn check_fp8_cell(p: &PlanFile, cell: &PlanCell) -> Result<(), String> {
    if p.expect != "stock" {
        return Err("fp8check runs only on the stock profile (\"Testing\")".into());
    }
    if cell.starts != 1 || cell.arms.len() != 1 {
        return Err("fp8check takes 1 arm and 1 start".into());
    }
    if cell.tier.is_some() || cell.quality_cell.is_some() {
        return Err("fp8check takes no tier and no quality_cell".into());
    }
    let arm = &cell.arms[0];
    if arm.runtime != "torch" {
        return Err("fp8check is a torch task".into());
    }
    check_torch_variant(arm, &["fp8"])?;
    if arm.text.is_none() || arm.chunks.unwrap_or(0) == 0 {
        return Err("fp8check needs text and chunks above 0".into());
    }
    Ok(())
}

fn arm_label(n_arms: usize, index: usize) -> ArmLabel {
    match (n_arms, index) {
        (1, _) => ArmLabel::Single,
        (_, 0) => ArmLabel::A,
        _ => ArmLabel::B,
    }
}

/// A reference logits file must be readable and fit the run, or every quality start would fail.
fn check_base(arm: &PlanArm, base: &Path) -> Result<(), String> {
    let (n_ctx, n_chunk) = adapter::logits_header(base)?;
    if n_ctx != llamacpp::PPL_CTX {
        return Err(format!(
            "{} was made with context {n_ctx}, not {}",
            base.display(),
            llamacpp::PPL_CTX
        ));
    }
    // llama-perplexity takes the chunk count from the file; the adapters take it from the plan.
    let chunks = arm.chunks.unwrap_or(0);
    if arm.runtime != "llamacpp" && chunks > n_chunk {
        return Err(format!(
            "{} holds {n_chunk} chunks, the arm asks for {chunks}",
            base.display()
        ));
    }
    Ok(())
}

fn load_arm(repo: &Path, task: Task, label: ArmLabel, arm: &PlanArm) -> Result<LoadedArm, String> {
    let tools = Tools {
        bin_dir: arm.bin_dir.clone(),
        model: arm.model.clone(),
        ngl: arm.ngl,
        extra: arm.extra.clone(),
    };
    for (what, file) in [("text", &arm.text), ("kl_base", &arm.kl_base)] {
        if let Some(f) = file {
            if !f.is_file() {
                return Err(format!("{what} {} is missing", f.display()));
            }
        }
    }
    if task == Task::Quality {
        if let Some(base) = &arm.kl_base {
            check_base(arm, base)?;
        }
    }
    let (python, gguf_type) = if arm.runtime == "llamacpp" {
        let tool = match task {
            Task::Prefill => "llama-bench",
            Task::Decode => "llama-batched-bench",
            Task::Quality | Task::Fp8Check => "llama-perplexity",
        };
        gate::tools_present(&tools, &[tool])?;
        let gguf = llamacpp::gguf_weight_type(&arm.model)?;
        // Quality rows have only the file's own type to match the label against.
        if task == Task::Quality && !gguf.eq_ignore_ascii_case(&arm.model_variant) {
            return Err(format!(
                "model_variant {:?} but the GGUF weights are {gguf}",
                arm.model_variant
            ));
        }
        (None, gguf)
    } else {
        let python = PyTools::new(repo, &arm.runtime, arm.venv.as_deref());
        python.present(&arm.model)?;
        (Some(python), String::new())
    };
    Ok(LoadedArm {
        label,
        tools,
        model_sha256: gate::model_sha256(&arm.model)?,
        gguf_type,
        python,
        spec: arm.clone(),
    })
}

/// Checks the files the plan names and hashes each model. Runs after `check_plan`.
fn load_cells(repo: &Path, cells: Vec<PlanCell>) -> Result<Vec<LoadedCell>, String> {
    let marker = gate::fp8check_marker(repo);
    if cells.iter().any(|c| c.task == Task::Fp8Check) && marker.exists() {
        return Err(format!(
            "fp8check already ran or was started: {} exists",
            marker.display()
        ));
    }
    let mut out = Vec::new();
    for cell in cells {
        let mut arms = Vec::new();
        for (i, arm) in cell.arms.iter().enumerate() {
            let label = arm_label(cell.arms.len(), i);
            arms.push(
                load_arm(repo, cell.task, label, arm)
                    .map_err(|e| format!("cell {:?}: {e}", cell.id))?,
            );
        }
        out.push(LoadedCell {
            id: cell.id,
            task: cell.task,
            prompt_len: cell.prompt_len,
            streams: if cell.task == Task::Prefill {
                1
            } else {
                cell.streams
            },
            gen_len: cell.gen_len,
            tier: cell.tier.unwrap_or(Tier::None),
            quality_cell: cell.quality_cell,
            starts: cell.starts,
            stop_on_nan: cell.stop_on_nan,
            arms,
        });
    }
    Ok(out)
}

/// Arm order for one pair. The arms swap on odd `cell + pair`: cell 0 runs ABBAAB over three
/// pairs and cell 1 runs BAABBA.
fn arm_order(cell: usize, pair: usize, n_arms: usize) -> Vec<usize> {
    match n_arms {
        1 => vec![0],
        _ if (cell + pair) % 2 == 1 => vec![1, 0],
        _ => vec![0, 1],
    }
}

fn arm_tag(label: ArmLabel) -> &'static str {
    match label {
        ArmLabel::A => "A",
        ArmLabel::B => "B",
        ArmLabel::Single => "single",
    }
}

/// Counters that decide whether the plan goes on.
#[derive(Default)]
struct State {
    done: u32,
    thermal: u32,
    last_reset: Option<u32>,
    first_settings: Option<Settings>,
    ok_quality: BTreeSet<String>,
}

impl State {
    /// Runs one start and its retries. `Err` ends the plan, with the reason.
    fn run_start(
        &mut self,
        env: &mut dyn Env,
        run_id: &str,
        policy: Policy,
        cell: &LoadedCell,
        arm: &LoadedArm,
        pair: u32,
    ) -> Result<(), String> {
        let quality_ref = cell
            .quality_cell
            .as_ref()
            .filter(|q| self.ok_quality.contains(*q))
            .map(|_| run_id.to_string());
        let mut attempt = 0;
        loop {
            sleep(Duration::from_secs(policy.cooldown_secs));
            let step = Step {
                cell,
                arm,
                pair,
                job_name: format!("{}-{}-s{}-t{}", cell.id, arm_tag(arm.label), pair, attempt),
                quality_ref: quality_ref.clone(),
            };
            let att = env
                .start(&step)
                .map_err(|e| format!("gate or setup: {e}"))?;
            env.record(&att.row)
                .map_err(|e| format!("writing rows: {e}"))?;
            self.done += 1;
            if cell.task == Task::Quality && att.row.status == Status::Ok {
                self.ok_quality.insert(cell.id.clone());
            }
            self.observe(cell, &att)?;
            if att.row.status == Status::NotRun && attempt < policy.retry_not_run {
                attempt += 1;
                continue;
            }
            return Ok(());
        }
    }

    /// Stop checks on one start. The row was written before this runs.
    fn observe(&mut self, cell: &LoadedCell, att: &Attempt) -> Result<(), String> {
        let row = &att.row;
        match &att.outcome {
            JobOutcome::Fatal { reason } => return Err(format!("fatal: {reason}")),
            JobOutcome::Incomplete { reason } => return Err(format!("incomplete: {reason}")),
            JobOutcome::Unreadable { reason } => {
                return Err(format!("unreadable job record: {reason}"))
            }
            JobOutcome::NotRun { .. } | JobOutcome::Ran { .. } => {}
        }
        if let Some(why) = &att.read_error {
            return Err(format!("reading after the job failed: {why}"));
        }
        if row.guard_lost {
            return Err("the guard was lost".into());
        }
        if row.reset_count_after > row.reset_count_before {
            return Err(format!(
                "GPU reset during the start ({} after)",
                row.reset_count_after
            ));
        }
        if let Some(prev) = self.last_reset {
            if row.reset_count_before > prev {
                return Err(format!(
                    "GPU reset between starts ({prev} before, {} now)",
                    row.reset_count_before
                ));
            }
        }
        self.last_reset = Some(row.reset_count_after);
        if row.thermal_stop {
            self.thermal += 1;
            if self.thermal >= MAX_THERMAL_STOPS {
                return Err(format!("{} thermal stops in this plan", self.thermal));
            }
        }
        if cell.stop_on_nan && (row.nan_seen || row.invalid_reasons.contains(&InvalidReason::Nan)) {
            return Err("a NaN was seen".into());
        }
        // Hang, differing result or anything else: the check is not repeated or worked around.
        if cell.task == Task::Fp8Check && row.status != Status::Ok {
            return Err(format!(
                "fp8check did not pass: {:?} {:?}",
                row.status, row.invalid_reasons
            ));
        }
        match &self.first_settings {
            None => self.first_settings = Some(att.settings.clone()),
            Some(first) => {
                let diffs = precheck::check_settings(&att.settings, first);
                if !diffs.is_empty() {
                    return Err(format!("card settings changed: {}", diffs.join("; ")));
                }
            }
        }
        Ok(())
    }
}

/// Runs every start in plan order and stops at the first stop condition, saying why.
fn schedule(cells: &[LoadedCell], run_id: &str, policy: Policy, env: &mut dyn Env) -> Outcome {
    if let Some(bad) = cells
        .iter()
        .find(|c| c.starts == 0 || c.starts > MAX_STARTS)
    {
        return Outcome {
            done: 0,
            stopped: Some(format!(
                "cell {:?} has {} starts; 1 to {MAX_STARTS} allowed",
                bad.id, bad.starts
            )),
        };
    }
    let mut st = State::default();
    for (ci, cell) in cells.iter().enumerate() {
        for pair in 0..cell.starts {
            for ai in arm_order(ci, pair as usize, cell.arms.len()) {
                if let Err(why) = st.run_start(env, run_id, policy, cell, &cell.arms[ai], pair) {
                    return Outcome {
                        done: st.done,
                        stopped: Some(format!("{}: {why}", cell.id)),
                    };
                }
            }
        }
    }
    Outcome {
        done: st.done,
        stopped: None,
    }
}

/// UTC time as RFC 3339, e.g. `2026-12-07T01:30:00Z`.
fn rfc3339(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let (y, mo, d) = civil_from_days(secs.div_euclid(86_400));
    let rem = secs.rem_euclid(86_400);
    format!(
        "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn cmd_run(plan_path: &Path) -> ExitCode {
    let text = match fs::read_to_string(plan_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("aispeed run: {}: {e}", plan_path.display());
            return ExitCode::from(2);
        }
    };
    let plan: PlanFile = match serde_json::from_str(&text) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("aispeed run: plan: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = check_plan(&plan) {
        eprintln!("aispeed run: plan: {e}");
        return ExitCode::from(2);
    }
    match run_plan(plan) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("aispeed run: {e}");
            ExitCode::from(1)
        }
    }
}

/// A variable left in the caller's shell would change both arms without being recorded.
fn check_environment() -> Result<(), String> {
    let mut stray: Vec<String> = env::vars_os()
        .map(|(name, _)| name.to_string_lossy().into_owned())
        .filter(|name| jobs::is_runtime_var(name))
        .collect();
    if stray.is_empty() {
        return Ok(());
    }
    stray.sort();
    Err(format!(
        "set in this shell: {}; unset them, or put them in an arm's settings as env.NAME",
        stray.join(", ")
    ))
}

/// Everything `run` does after the plan is read: card, files, run directory, schedule.
fn run_plan(plan: PlanFile) -> Result<ExitCode, String> {
    check_environment()?;
    let expected = gate::expected(&plan.expect)?;
    let card = gate::find_card(Path::new(gate::DRM_ROOT))?;
    let run_id = format!(
        "{}-{}",
        rfc3339(SystemTime::now()).replace(['-', ':'], ""),
        plan.tag
    );
    let run_dir = plan.repo.join("runs").join("aispeed").join(&run_id);
    let cells = load_cells(&plan.repo, plan.cells)?;
    fs::create_dir_all(&run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    let mut gate = Gate {
        repo: plan.repo.clone(),
        run_dir: run_dir.clone(),
        run_id: run_id.clone(),
        card,
        expected,
        profile: plan.profile.clone(),
        stock: plan.expect == "stock",
        hot_limit_c: plan.hot_limit_c,
        timeout_s: plan.timeout_s,
        aispeed: env::current_exe().map_err(|e| format!("current_exe: {e}"))?,
    };
    let policy = Policy {
        cooldown_secs: plan.cooldown_secs,
        retry_not_run: plan.retry_not_run,
    };
    println!("run {run_id}: writing {}", run_dir.display());
    let out = schedule(&cells, &run_id, policy, &mut gate);
    println!("{} rows written", out.done);
    Ok(match out.stopped {
        Some(why) => {
            println!("STOPPED: {why}");
            ExitCode::from(1)
        }
        None => {
            println!("finished: every cell ran its starts");
            ExitCode::SUCCESS
        }
    })
}

/// Rows that `compare` must not mix: the cell shape.
fn group_key(r: &Row) -> String {
    format!(
        "{:?} prompt={:?} streams={:?} depth={:?} gen={:?}",
        r.task, r.prompt_len, r.streams, r.depth, r.gen_len
    )
}

fn print_comparison(key: &str, c: &Comparison) {
    println!("{key}");
    for (side, s) in [("A", &c.a), ("B", &c.b)] {
        println!(
            "  {side}: n={} median={:.3} p10={:.3} p90={:.3} min={:.3} max={:.3}",
            s.n, s.median, s.p10, s.p90, s.min, s.max
        );
        println!("     starts: {:?}", s.values);
    }
    match c.ratio {
        Some(r) => println!("  ratio B/A: {r:.4}"),
        None => println!(
            "  no clean ratio, spread > 10 % on {:?}; see the starts above",
            c.wide_spread
        ),
    }
    if c.unproven {
        println!("  UNPROVEN: quality was not checked (--speed-only)");
    }
    if c.quality_changed {
        println!("  QUALITY-CHANGED: the covering quality row is report-only");
    }
    for w in &c.throttle_warnings {
        println!(
            "  WARNING: side {:?} had {} counted samples with {}",
            w.side, w.samples, w.bit
        );
    }
}

const COMPARE_USAGE: &str =
    "usage: aispeed compare ROWS.jsonl CELL_ID [--quality Q.jsonl] [--speed-only] [--allow-report-only]";

/// One line per quality row of a quality cell, judged from `rows`. The flag is false when a row
/// that counts did not pass. `None` when the cell has no quality rows.
fn quality_report(rows: &[Row], cell: &str) -> Option<(Vec<String>, bool)> {
    let judged = compare::rejudge(rows, &gate::LIMITS);
    let mine: Vec<&Row> = judged
        .iter()
        .filter(|r| r.task == Task::Quality && r.status != Status::NotRun)
        .filter(|r| cell_of(&r.job_name) == Some(cell))
        .collect();
    if mine.is_empty() {
        return None;
    }
    let num = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:.6}"));
    let mut lines = Vec::new();
    let mut all_passed = true;
    for r in &mine {
        let verdict = match r.verdict {
            Some(Verdict::Pass) => "PASS",
            Some(Verdict::Fail) => "FAIL",
            Some(Verdict::ReportOnly) => "REPORT-ONLY",
            Some(Verdict::Pending) | None => "NOT-JUDGED",
        };
        let against = match r.arm {
            ArmLabel::A if r.tier == Tier::T1 => "KL against the base only".to_string(),
            ArmLabel::B => match compare::baseline_of(r, &judged) {
                Some(a) => format!(
                    "dppl vs A = {} dkl vs A = {}",
                    num(r.ppl.zip(a.ppl).map(|(b, a)| (b - a).abs())),
                    num(r.kl_mean.zip(a.kl_mean).map(|(b, a)| b - a))
                ),
                None => "no usable arm A row".to_string(),
            },
            ArmLabel::A | ArmLabel::Single => format!(
                "dppl vs ppl_ref = {}",
                num(r.ppl.zip(r.ppl_ref).map(|(p, q)| (p - q).abs()))
            ),
        };
        let record = if r.arm == ArmLabel::Single {
            " [record-only: no arm A]"
        } else {
            all_passed &= r.status == Status::Ok
                && matches!(r.verdict, Some(Verdict::Pass | Verdict::ReportOnly));
            ""
        };
        let status = if r.status == Status::Ok {
            String::new()
        } else {
            format!(" status={:?}", r.status)
        };
        lines.push(format!(
            "  {:?} s{} {:?}: {verdict}{status} ppl={} kl_mean={} {against}{record}",
            r.arm,
            r.pair_id,
            r.tier,
            num(r.ppl),
            num(r.kl_mean),
        ));
    }
    let a_failed = mine
        .iter()
        .any(|r| r.arm == ArmLabel::A && r.verdict == Some(Verdict::Fail));
    if a_failed {
        lines.push("  NOTE: arm A failed its own check, so this cell cannot judge B".to_string());
    }
    Some((lines, all_passed))
}

/// The A and B speed rows of one cell.
fn split_cell(rows: &[Row], cell: &str) -> Result<(Vec<Row>, Vec<Row>), String> {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut shapes = BTreeSet::new();
    for r in rows {
        if cell_of(&r.job_name) != Some(cell) || !r.task.is_speed() {
            continue;
        }
        shapes.insert(group_key(r));
        match r.arm {
            ArmLabel::A => a.push(r.clone()),
            ArmLabel::B => b.push(r.clone()),
            ArmLabel::Single => {}
        }
    }
    if a.is_empty() || b.is_empty() {
        let known: BTreeSet<&str> = rows
            .iter()
            .filter(|r| r.task.is_speed() && r.arm != ArmLabel::Single)
            .filter_map(|r| cell_of(&r.job_name))
            .collect();
        return Err(format!(
            "cell {cell:?} has {} A and {} B speed rows; cells with arms: {known:?}",
            a.len(),
            b.len()
        ));
    }
    if shapes.len() > 1 {
        return Err(format!("cell {cell:?} mixes shapes: {shapes:?}"));
    }
    Ok((a, b))
}

fn cmd_compare(args: &[String]) -> ExitCode {
    let mut plain = Vec::new();
    let mut quality_path = None;
    let mut speed_only = false;
    let mut allow_report_only = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--quality" => match it.next() {
                Some(path) => quality_path = Some(path.clone()),
                None => {
                    eprintln!("aispeed compare: --quality needs a file\n{COMPARE_USAGE}");
                    return ExitCode::from(2);
                }
            },
            "--speed-only" => speed_only = true,
            "--allow-report-only" => allow_report_only = true,
            other if other.starts_with("--") => {
                eprintln!("aispeed compare: unknown option {other}\n{COMPARE_USAGE}");
                return ExitCode::from(2);
            }
            _ => plain.push(a.clone()),
        }
    }
    let [path, cell] = plain.as_slice() else {
        eprintln!("{COMPARE_USAGE}");
        return ExitCode::from(2);
    };
    let read = || -> Result<_, String> {
        let all = rows::read_jsonl(Path::new(path))?;
        // A run's rows.jsonl holds its quality rows too.
        let quality = match &quality_path {
            Some(q) => rows::read_jsonl(Path::new(q))?,
            None => all.clone(),
        };
        let is_speed_cell = all
            .iter()
            .any(|r| r.task.is_speed() && cell_of(&r.job_name) == Some(cell));
        if !is_speed_cell {
            if let Some(report) = quality_report(&quality, cell) {
                return Ok(Err(report));
            }
        }
        let sides = split_cell(&all, cell)?;
        // Stored verdicts may be pending or from an older rule.
        Ok(Ok((sides, compare::rejudge(&quality, &gate::LIMITS))))
    };
    let ((a, b), quality) = match read() {
        Ok(Ok(v)) => v,
        Ok(Err((lines, passed))) => {
            println!("{cell}: quality");
            for line in lines {
                println!("{line}");
            }
            return ExitCode::from(u8::from(!passed));
        }
        Err(e) => {
            eprintln!("aispeed compare: {e}");
            return ExitCode::from(2);
        }
    };
    let opt = CompareOptions {
        min_ok: MIN_OK,
        speed_only,
        allow_report_only,
        watch_bits: TEMP_WATCH.iter().map(|s| s.to_string()).collect(),
    };
    let key = format!("{cell}: {}", group_key(&a[0]));
    match compare::compare(&a, &b, &quality, &opt) {
        Ok(c) => {
            print_comparison(&key, &c);
            ExitCode::SUCCESS
        }
        Err(r) => {
            println!("{key}\n  REFUSED: {r:?}");
            ExitCode::from(1)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") if args.len() == 2 => cmd_run(Path::new(&args[1])),
        Some("hold") => gate::hold_main(&args[1..]),
        Some("compare") => cmd_compare(&args[1..]),
        _ => {
            eprintln!(
                "usage: aispeed run PLAN.json\n       aispeed hold --guard-csv FILE --ready FILE [--once FILE] -- CMD...\n       aispeed compare ROWS.jsonl CELL_ID [--quality Q.jsonl] [--speed-only] [--allow-report-only]"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aispeed::types::{DecodeMethod, WindowKind};

    fn settings() -> Settings {
        Settings {
            vendor: "0x1002".into(),
            device: "0x7550".into(),
            power_cap_w: 374,
            perf_level: "auto".into(),
            clock_offset_mhz: 150,
            volt_offset_mv: -50,
            mem_clock_max_mhz: 1409,
        }
    }

    /// A plan arm as JSON text; `extra` is more keys, each starting with ", ".
    fn arm_json(label: &str, extra: &str) -> String {
        format!(
            r#"{{"label": "{label}", "runtime": "llamacpp", "bin_dir": "/b", "model": "/m.gguf",
                "model_variant": "Q8_0", "build_sha": "x", "diff_sha256": "clean",
                "runtime_version": "1"{extra}}}"#
        )
    }

    fn speed_arm(label: &str) -> PlanArm {
        serde_json::from_str(&arm_json(label, ", \"expected_rep_s\": 0.1")).unwrap()
    }

    fn loaded_arm(label: ArmLabel) -> LoadedArm {
        LoadedArm {
            label,
            spec: speed_arm("A"),
            tools: Tools {
                bin_dir: PathBuf::from("/b"),
                model: PathBuf::from("/m.gguf"),
                ngl: 99,
                extra: vec![],
            },
            model_sha256: "abc".into(),
            gguf_type: "Q8_0".into(),
            python: None,
        }
    }

    fn loaded_cell(
        id: &str,
        starts: u32,
        arms: Vec<LoadedArm>,
        quality_cell: Option<&str>,
    ) -> LoadedCell {
        LoadedCell {
            id: id.into(),
            task: Task::Prefill,
            prompt_len: 512,
            streams: 1,
            gen_len: 0,
            tier: Tier::None,
            quality_cell: quality_cell.map(String::from),
            starts,
            stop_on_nan: true,
            arms,
        }
    }

    fn row(job: &str, label: ArmLabel, status: Status) -> Row {
        Row {
            schema: 1,
            run_id: "run".into(),
            job_name: job.into(),
            lock_slot: "gpu-bench.lock".into(),
            start_utc: "2026-12-07T00:00:00Z".into(),
            end_utc: "2026-12-07T00:01:00Z".into(),
            arm: label,
            pair_id: 0,
            start_index: 0,
            starts_planned: 3,
            runtime: "llamacpp".into(),
            runtime_version: "1".into(),
            build_sha: "abc".into(),
            diff_sha256: "clean".into(),
            patch_id: None,
            settings: BTreeMap::new(),
            model_file: "/m.gguf".into(),
            model_sha256: "abc".into(),
            model_variant: "Q8_0".into(),
            tool_model_type: Some("Q8_0".into()),
            task: Task::Prefill,
            prompt_len: Some(512),
            streams: Some(1),
            depth: Some(0),
            gen_len: Some(0),
            reps_s: vec![1.0],
            warmups: Some(2),
            tok_s: Some(500.0),
            decode_method: None::<DecodeMethod>,
            tier: Tier::None,
            quality_ref: Some("run".into()),
            quality_cell: None,
            verdict: None::<Verdict>,
            ppl: None,
            ppl_ref: None,
            kl_mean: None,
            kl_max: None,
            kl_p99: None,
            same_top_pct: None,
            tokens_equal: None,
            logits_equal: None,
            profile: "Default".into(),
            power_cap_w: 374,
            perf_level: "auto".into(),
            tune_core_offset_mhz: 150,
            tune_volt_offset_mv: -50,
            tune_mem_max_mhz: 1409,
            window_kind: Some(WindowKind::Tail),
            window_samples: Some(40),
            mem_clock_mhz: None,
            core_clock_mhz: None,
            throttle_bits: BTreeMap::new(),
            power_w_median: Some(300.0),
            hot_c_max: Some(70.0),
            mem_c_max: Some(60.0),
            thermal_stop: false,
            guard_lost: false,
            guard_confirmed: true,
            reset_count_before: 0,
            reset_count_after: 0,
            vram_used_before_mib: 1000,
            vram_used_after_mib: 1000,
            host_avail_gb: 20,
            exit: 0,
            status,
            invalid_reasons: vec![],
            nan_seen: false,
        }
    }

    fn ok_attempt(step: &Step) -> Attempt {
        Attempt {
            row: row(&step.job_name, step.arm.label, Status::Ok),
            outcome: JobOutcome::Ran {
                exit: 0,
                thermal_stop: false,
                guard_lost: false,
                guard_confirmed: true,
                hot_max_c: Some(70.0),
            },
            settings: settings(),
            read_error: None,
        }
    }

    /// An env that answers each start with `script` and logs `start`/`record` events in order.
    struct Fake<F> {
        script: F,
        events: Vec<String>,
        quality_refs: Vec<Option<String>>,
    }

    impl<F: FnMut(&Step) -> Attempt> Fake<F> {
        fn new(script: F) -> Self {
            Fake {
                script,
                events: Vec::new(),
                quality_refs: Vec::new(),
            }
        }

        fn starts(&self) -> usize {
            self.events
                .iter()
                .filter(|e| e.starts_with("start "))
                .count()
        }
    }

    impl<F: FnMut(&Step) -> Attempt> Env for Fake<F> {
        fn start(&mut self, step: &Step) -> Result<Attempt, String> {
            self.events.push(format!("start {}", step.job_name));
            self.quality_refs.push(step.quality_ref.clone());
            Ok((self.script)(step))
        }

        fn record(&mut self, row: &Row) -> Result<(), String> {
            self.events.push(format!("record {}", row.job_name));
            Ok(())
        }
    }

    fn policy(retry: u32) -> Policy {
        Policy {
            cooldown_secs: 0,
            retry_not_run: retry,
        }
    }

    fn two_arms() -> Vec<LoadedArm> {
        vec![loaded_arm(ArmLabel::A), loaded_arm(ArmLabel::B)]
    }

    fn one_arm() -> Vec<LoadedArm> {
        vec![loaded_arm(ArmLabel::Single)]
    }

    #[test]
    fn cell_zero_runs_abbaab_and_cell_one_runs_baabba() {
        let order = |c: usize| -> String {
            (0..3)
                .flat_map(|p| arm_order(c, p, 2))
                .map(|i| if i == 0 { 'A' } else { 'B' })
                .collect()
        };
        assert_eq!(order(0), "ABBAAB");
        assert_eq!(order(1), "BAABBA");
    }

    #[test]
    fn one_arm_always_runs_alone() {
        assert_eq!(arm_order(0, 0, 1), vec![0]);
        assert_eq!(arm_order(1, 1, 1), vec![0]);
    }

    #[test]
    fn schedule_follows_the_arm_order_and_records_each_row_before_the_next_start() {
        let cells = vec![loaded_cell("c0", 3, two_arms(), Some("q"))];
        let mut env = Fake::new(ok_attempt);
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(out.done, 6);
        assert_eq!(out.stopped, None);
        assert_eq!(env.events[0], "start c0-A-s0-t0");
        assert_eq!(env.events[1], "record c0-A-s0-t0");
        assert_eq!(env.events[2], "start c0-B-s0-t0");
        assert_eq!(env.events[4], "start c0-B-s1-t0");
        assert_eq!(env.events[6], "start c0-A-s1-t0");
    }

    #[test]
    fn every_start_waits_for_the_cool_down() {
        let cells = vec![loaded_cell("c", 1, one_arm(), Some("q"))];
        let mut env = Fake::new(ok_attempt);
        let policy = Policy {
            cooldown_secs: 1,
            retry_not_run: 0,
        };
        let before = std::time::Instant::now();
        schedule(&cells, "run", policy, &mut env);
        assert!(before.elapsed() >= Duration::from_secs(1));
    }

    #[test]
    fn a_profile_that_does_not_go_with_the_expected_settings_is_refused() {
        let text = plan_doc("", QUALITY_OK, &speed_cell(Q_REF, 3, REP))
            .replace("\"overclock\"", "\"stock\"");
        assert!(check_text(&text).unwrap_err().contains("Testing"));
    }

    #[test]
    fn zero_or_four_starts_run_nothing() {
        for starts in [0, 4] {
            let cells = vec![loaded_cell("c", starts, two_arms(), Some("q"))];
            let mut env = Fake::new(ok_attempt);
            let out = schedule(&cells, "run", policy(0), &mut env);
            assert_eq!(env.starts(), 0, "starts {starts}");
            assert!(out.stopped.is_some(), "starts {starts} must stop the plan");
        }
    }

    #[test]
    fn a_second_thermal_stop_ends_the_plan_and_the_first_does_not() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut n = 0;
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            if n < 2 {
                a.row.thermal_stop = true;
                a.row.status = Status::Invalid;
            }
            n += 1;
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 2);
        assert!(out.stopped.unwrap().contains("thermal"));

        let mut first_only = true;
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            if first_only {
                a.row.thermal_stop = true;
                first_only = false;
            }
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 3);
        assert_eq!(out.stopped, None);
    }

    fn nan_attempt(s: &Step) -> Attempt {
        let mut a = ok_attempt(s);
        a.row.nan_seen = true;
        a.row.status = Status::Invalid;
        a
    }

    #[test]
    fn nan_stops_the_plan_by_default() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut env = Fake::new(nan_attempt);
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 1);
        assert!(out.stopped.unwrap().contains("NaN"));
    }

    #[test]
    fn nan_does_not_stop_a_cell_that_turned_the_check_off() {
        let mut cell = loaded_cell("c", 3, one_arm(), Some("q"));
        cell.stop_on_nan = false;
        let mut env = Fake::new(nan_attempt);
        let out = schedule(&[cell], "run", policy(0), &mut env);
        assert_eq!(env.starts(), 3);
        assert_eq!(out.stopped, None);
    }

    #[test]
    fn a_not_run_start_is_retried_once_and_then_passed_by() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut first = true;
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            if s.pair == 0 && first {
                first = false;
                a.row.status = Status::NotRun;
                a.outcome = JobOutcome::NotRun {
                    reason: "busy".into(),
                };
            }
            a
        });
        let out = schedule(&cells, "run", policy(1), &mut env);
        assert_eq!(env.starts(), 4); // pair 0 twice, pairs 1 and 2 once each
        assert_eq!(out.stopped, None);
    }

    #[test]
    fn a_not_run_start_gets_no_more_than_the_retry_limit() {
        let cells = vec![loaded_cell("c", 2, one_arm(), Some("q"))];
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.status = Status::NotRun;
            a.outcome = JobOutcome::NotRun {
                reason: "busy".into(),
            };
            a
        });
        let out = schedule(&cells, "run", policy(1), &mut env);
        assert_eq!(env.starts(), 4); // two attempts for each of the two pairs
        assert_eq!(out.stopped, None);
    }

    #[test]
    fn a_reset_in_one_row_stops_the_plan() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.reset_count_after = 1;
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 1);
        assert!(out.stopped.unwrap().contains("reset"));
    }

    #[test]
    fn a_reset_between_two_starts_stops_the_plan() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut n = 0;
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.reset_count_before = n;
            n += 1;
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 2);
        assert!(out.stopped.unwrap().contains("reset"));
    }

    #[test]
    fn a_lost_guard_stops_the_plan() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.guard_lost = true;
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 1);
        assert!(out.stopped.unwrap().contains("guard"));
    }

    #[test]
    fn a_fatal_outcome_is_never_retried_and_an_incomplete_one_stops() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.status = Status::NotRun;
            a.outcome = JobOutcome::Fatal {
                reason: "LACT profile".into(),
            };
            a
        });
        let out = schedule(&cells, "run", policy(1), &mut env);
        assert_eq!(env.starts(), 1);
        assert!(out.stopped.unwrap().contains("fatal"));

        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.status = Status::Failed;
            a.outcome = JobOutcome::Incomplete {
                reason: "no exit".into(),
            };
            a
        });
        let out = schedule(&cells, "run", policy(1), &mut env);
        assert_eq!(env.starts(), 1);
        assert!(out.stopped.unwrap().contains("incomplete"));
    }

    #[test]
    fn changed_card_settings_stop_the_plan() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut n = 0;
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            if n == 1 {
                a.settings.power_cap_w = 317;
            }
            n += 1;
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.starts(), 2);
        assert!(out.stopped.unwrap().contains("settings changed"));
    }

    #[test]
    fn a_speed_start_gets_the_run_id_only_after_its_quality_cell_is_ok() {
        let mut q_arm = loaded_arm(ArmLabel::Single);
        q_arm.spec = serde_json::from_str(&arm_json(
            "A",
            ", \"mode\": \"plain\", \"text\": \"/t\", \"chunks\": 4",
        ))
        .unwrap();
        let q = LoadedCell {
            task: Task::Quality,
            tier: Tier::T1,
            ..loaded_cell("q", 1, vec![q_arm], None)
        };
        let speed = loaded_cell("s", 1, one_arm(), Some("q"));
        let cells = vec![q, speed];

        let mut env = Fake::new(ok_attempt);
        schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.quality_refs, vec![None, Some("run".to_string())]);

        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            if s.cell.task == Task::Quality {
                a.row.status = Status::Invalid;
            }
            a
        });
        schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(env.quality_refs[1], None);
    }

    /// A whole plan: a quality cell `q` (arm A), then the given speed cell JSON.
    fn plan_doc(top_extra: &str, quality_arm_extra: &str, speed_cell: &str) -> String {
        let q_arm = arm_json("A", quality_arm_extra);
        format!(
            r#"{{"tag": "t1", "repo": "/r", "profile": "Default", "expect": "overclock",
                "hot_limit_c": 60, "timeout_s": 900{top_extra},
                "cells": [
                  {{"id": "q", "task": "quality", "tier": "T1", "starts": 1, "arms": [{q_arm}]}},
                  {speed_cell}
                ]}}"#
        )
    }

    const QUALITY_OK: &str =
        ", \"mode\": \"kld\", \"kl_base\": \"/k\", \"text\": \"/t\", \"chunks\": 4";

    fn speed_cell(quality: &str, starts: u32, arm_extra: &str) -> String {
        format!(
            r#"{{"id": "pp", "task": "prefill", "prompt_len": 512, {quality} "starts": {starts},
                "arms": [{}]}}"#,
            arm_json("A", arm_extra)
        )
    }

    const Q_REF: &str = r#""quality_cell": "q","#;
    const REP: &str = ", \"expected_rep_s\": 0.1";

    fn check_text(text: &str) -> Result<(), String> {
        let p: PlanFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
        check_plan(&p)
    }

    #[test]
    fn a_valid_plan_passes() {
        let text = plan_doc("", QUALITY_OK, &speed_cell(Q_REF, 3, REP));
        assert_eq!(check_text(&text), Ok(()));
    }

    #[test]
    fn a_speed_cell_without_its_quality_cell_is_refused() {
        let text = plan_doc("", QUALITY_OK, &speed_cell("", 3, REP));
        assert!(check_text(&text).unwrap_err().contains("quality_cell"));
    }

    #[test]
    fn a_speed_cell_naming_a_missing_or_non_earlier_quality_cell_is_refused() {
        let missing = plan_doc(
            "",
            QUALITY_OK,
            &speed_cell(r#""quality_cell": "nope","#, 3, REP),
        );
        assert!(check_text(&missing)
            .unwrap_err()
            .contains("not in the plan"));
        let itself = plan_doc(
            "",
            QUALITY_OK,
            &speed_cell(r#""quality_cell": "pp","#, 3, REP),
        );
        assert!(check_text(&itself).is_err());
    }

    #[test]
    fn starts_outside_one_to_three_are_refused() {
        let four = plan_doc("", QUALITY_OK, &speed_cell(Q_REF, 4, REP));
        assert!(check_text(&four).unwrap_err().contains("starts"));
        let zero = plan_doc("", QUALITY_OK, &speed_cell(Q_REF, 0, REP));
        assert!(check_text(&zero).is_err());
    }

    #[test]
    fn three_arms_and_mislabelled_pairs_are_refused() {
        let three = format!(
            r#"{{"id": "pp", "task": "prefill", "prompt_len": 512, {Q_REF} "starts": 3,
                "arms": [{a}, {b}, {c}]}}"#,
            a = arm_json("A", REP),
            b = arm_json("B", REP),
            c = arm_json("B", REP),
        );
        assert!(check_text(&plan_doc("", QUALITY_OK, &three))
            .unwrap_err()
            .contains("arms"));
        let swapped = format!(
            r#"{{"id": "pp", "task": "prefill", "prompt_len": 512, {Q_REF} "starts": 3,
                "arms": [{a}, {b}]}}"#,
            a = arm_json("B", REP),
            b = arm_json("A", REP),
        );
        assert!(check_text(&plan_doc("", QUALITY_OK, &swapped)).is_err());
    }

    #[test]
    fn unknown_runtimes_are_refused() {
        let other = speed_cell(Q_REF, 3, REP).replace("llamacpp", "ollama");
        let err = check_text(&plan_doc("", QUALITY_OK, &other)).unwrap_err();
        assert!(err.contains("ollama"), "{err}");
    }

    #[test]
    fn a_prefill_arm_needs_its_repetition_time() {
        let text = plan_doc("", QUALITY_OK, &speed_cell(Q_REF, 3, ""));
        assert!(check_text(&text).unwrap_err().contains("expected_rep_s"));
    }

    #[test]
    fn settings_must_match_the_quality_arm_with_the_same_label() {
        let diff = speed_cell(
            Q_REF,
            3,
            &format!("{REP}, \"settings\": {{\"env.HSA_X\": \"1\"}}"),
        );
        assert!(check_text(&plan_doc("", QUALITY_OK, &diff))
            .unwrap_err()
            .contains("settings differs"));
    }

    #[test]
    fn a_settings_key_that_cannot_be_applied_refuses_the_plan() {
        let bad = format!("{REP}, \"settings\": {{\"GGML_X\": \"1\"}}");
        let text = plan_doc(
            "",
            &format!("{QUALITY_OK}, \"settings\": {{\"GGML_X\": \"1\"}}"),
            &speed_cell(Q_REF, 3, &bad),
        );
        assert!(check_text(&text).unwrap_err().contains("cannot be applied"));
    }

    #[test]
    fn kld_needs_its_base_logits_and_the_mode_must_be_known() {
        let kld = plan_doc(
            "",
            ", \"mode\": \"kld\", \"text\": \"/t\", \"chunks\": 4",
            &speed_cell(Q_REF, 3, REP),
        );
        assert!(check_text(&kld).unwrap_err().contains("kl_base"));
        let weird = plan_doc(
            "",
            ", \"mode\": \"fp8\", \"text\": \"/t\", \"chunks\": 4",
            &speed_cell(Q_REF, 3, REP),
        );
        assert!(check_text(&weird).unwrap_err().contains("mode"));
    }

    #[test]
    fn a_quality_cell_needs_a_tier_and_a_speed_cell_must_not_set_one() {
        let no_tier = format!(
            r#"{{"tag": "t1", "repo": "/r", "profile": "Default", "expect": "overclock", "hot_limit_c": 60,
                "timeout_s": 900, "cells": [{{"id": "q", "task": "quality", "starts": 1,
                "arms": [{}]}}]}}"#,
            arm_json("A", QUALITY_OK)
        );
        assert!(check_text(&no_tier).unwrap_err().contains("tier"));
        let tier_on_speed = speed_cell(&format!("{Q_REF} \"tier\": \"T1\","), 3, REP);
        assert!(check_text(&plan_doc("", QUALITY_OK, &tier_on_speed)).is_err());
    }

    #[test]
    fn unknown_keys_and_bad_retry_values_are_refused() {
        let typo = plan_doc(", \"hot_limt\": 1", QUALITY_OK, &speed_cell(Q_REF, 3, REP));
        assert!(check_text(&typo).is_err());
        let retry = plan_doc(
            ", \"retry_not_run\": 2",
            QUALITY_OK,
            &speed_cell(Q_REF, 3, REP),
        );
        assert!(check_text(&retry).unwrap_err().contains("retry_not_run"));
    }

    #[test]
    fn utc_stamps_are_rfc3339() {
        assert_eq!(rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        assert_eq!(
            rfc3339(UNIX_EPOCH + Duration::from_secs(1_700_000_000)),
            "2023-11-14T22:13:20Z"
        );
        assert_eq!(
            rfc3339(UNIX_EPOCH + Duration::from_secs(951_782_400)),
            "2000-02-29T00:00:00Z"
        );
    }

    /// A plan of one quality cell with the given arm keys and tier, for `runtime`.
    fn quality_only(runtime: &str, tier: &str, arm_extra: &str) -> String {
        let arm = arm_json("A", arm_extra).replace("llamacpp", runtime);
        let arm = if runtime == "torch" {
            arm.replace("Q8_0", "bf16")
        } else {
            arm
        };
        format!(
            r#"{{"tag": "t1", "repo": "/r", "profile": "Default", "expect": "overclock",
                "hot_limit_c": 60, "timeout_s": 900, "cells": [
                {{"id": "q", "task": "quality", "tier": "{tier}", "starts": 1, "arms": [{arm}]}}]}}"#
        )
    }

    const PY_QUALITY: &str = ", \"kl_base\": \"/k\", \"text\": \"/t\", \"chunks\": 4";

    #[test]
    fn a_llama_quality_cell_that_could_not_pass_is_refused() {
        assert_eq!(
            check_text(&quality_only("llamacpp", "T1", QUALITY_OK)),
            Ok(())
        );
        let plain = ", \"mode\": \"plain\", \"text\": \"/t\", \"chunks\": 4";
        assert!(check_text(&quality_only("llamacpp", "T2", plain))
            .unwrap_err()
            .contains("kld"));
        assert!(check_text(&quality_only("llamacpp", "T0", QUALITY_OK))
            .unwrap_err()
            .contains("T0"));
    }

    #[test]
    fn both_arms_of_a_quality_cell_must_measure_the_same_thing() {
        let plan = |b: String| {
            quality_only("llamacpp", "T2", QUALITY_OK)
                .replace(
                    "\"arms\": [",
                    &format!("\"arms\": [{}, ", arm_json("A", QUALITY_OK)),
                )
                .replace(
                    &format!(", {}]", arm_json("A", QUALITY_OK)),
                    &format!(", {b}]"),
                )
        };
        let b = arm_json("B", QUALITY_OK);
        assert_eq!(check_text(&plan(b.clone())), Ok(()));
        for (what, from, to) in [
            ("text", "\"text\": \"/t\"", "\"text\": \"/u\""),
            ("chunks", "\"chunks\": 4", "\"chunks\": 8"),
            ("kl_base", "\"kl_base\": \"/k\"", "\"kl_base\": \"/l\""),
            ("model", "\"model\": \"/m.gguf\"", "\"model\": \"/n.gguf\""),
        ] {
            let changed = b.replace(from, to);
            assert_ne!(changed, b, "{what}");
            let err = check_text(&plan(changed)).unwrap_err();
            assert!(err.contains(&format!("must share {what}")), "{what}: {err}");
        }
        let other_runtime = b
            .replace("llamacpp", "vllm")
            .replace("\"mode\": \"kld\", ", "");
        let err = check_text(&plan(other_runtime)).unwrap_err();
        assert!(err.contains("must share runtime"), "{err}");
    }

    #[test]
    fn python_quality_cells_need_a_reference_and_a_tier_they_can_meet() {
        for (runtime, tier) in [("vllm", "T2"), ("torch", "T1"), ("torch", "T2")] {
            assert_eq!(check_text(&quality_only(runtime, tier, PY_QUALITY)), Ok(()));
        }
        assert!(check_text(&quality_only("vllm", "T1", PY_QUALITY))
            .unwrap_err()
            .contains("KL"));
        let no_ref = ", \"text\": \"/t\", \"chunks\": 4";
        assert!(check_text(&quality_only("vllm", "T2", no_ref))
            .unwrap_err()
            .contains("kl_base"));
        let fp8 = quality_only("torch", "T2", PY_QUALITY).replace("bf16", "fp8");
        assert_eq!(check_text(&fp8), Ok(()));
        let wrong_label = quality_only("torch", "T2", PY_QUALITY).replace("bf16", "q8_0");
        assert!(check_text(&wrong_label)
            .unwrap_err()
            .contains("model_variant"));
    }

    #[test]
    fn a_speed_arm_must_match_what_its_quality_arm_ran() {
        let base = plan_doc("", QUALITY_OK, &speed_cell(Q_REF, 3, REP));
        for (what, from, to) in [
            ("build_sha", "\"build_sha\": \"x\"", "\"build_sha\": \"y\""),
            (
                "diff_sha256",
                "\"diff_sha256\": \"clean\"",
                "\"diff_sha256\": \"d\"",
            ),
            ("model", "\"model\": \"/m.gguf\"", "\"model\": \"/n.gguf\""),
            ("bin_dir", "\"bin_dir\": \"/b\"", "\"bin_dir\": \"/w\""),
            (
                "ngl",
                "\"build_sha\": \"x\"",
                "\"ngl\": 0, \"build_sha\": \"x\"",
            ),
            (
                "extra",
                "\"build_sha\": \"x\"",
                "\"extra\": [\"-nkvo\"], \"build_sha\": \"x\"",
            ),
            (
                "venv",
                "\"build_sha\": \"x\"",
                "\"venv\": \"/v\", \"build_sha\": \"x\"",
            ),
        ] {
            // Only the speed arm, which comes last in the text, is changed.
            let at = base.rfind(from).unwrap();
            let text = format!("{}{to}{}", &base[..at], &base[at + from.len()..]);
            let err = check_text(&text).unwrap_err();
            assert!(err.contains(&format!("{what} differs")), "{what}: {err}");
        }
    }

    fn fp8_plan(expect: &str, profile: &str, starts: u32) -> String {
        let arm = arm_json("A", ", \"text\": \"/t\", \"chunks\": 4")
            .replace("llamacpp", "torch")
            .replace("Q8_0", "fp8");
        format!(
            r#"{{"tag": "t1", "repo": "/r", "profile": "{profile}", "expect": "{expect}",
                "hot_limit_c": 60, "timeout_s": 900, "cells": [
                {{"id": "f", "task": "fp8check", "starts": {starts}, "arms": [{arm}]}}]}}"#
        )
    }

    #[test]
    fn fp8check_runs_only_stock_and_once() {
        assert_eq!(check_text(&fp8_plan("stock", "Testing", 1)), Ok(()));
        assert!(check_text(&fp8_plan("overclock", "Default", 1))
            .unwrap_err()
            .contains("Testing"));
        assert!(check_text(&fp8_plan("stock", "Testing", 2))
            .unwrap_err()
            .contains("1 start"));
        let two = fp8_plan("stock", "Testing", 1);
        let cell = &two[two.find("{\"id\"").unwrap()..two.len() - 2];
        let two = two.replace(cell, &format!("{cell}, {}", cell.replace("\"f\"", "\"g\"")));
        assert!(check_text(&two).unwrap_err().contains("runs once"));
    }

    #[test]
    fn a_marker_from_an_earlier_fp8check_refuses_the_plan_at_load() {
        let repo = testdir::TempDir::new("fp8marker");
        let marker = gate::fp8check_marker(repo.path());
        fs::create_dir_all(marker.parent().unwrap()).unwrap();
        fs::write(&marker, "earlier\n").unwrap();
        let plan: PlanFile = serde_json::from_str(&fp8_plan("stock", "Testing", 1)).unwrap();
        let err = load_cells(repo.path(), plan.cells).err().unwrap();
        assert!(err.contains("fp8check already"), "{err}");
    }

    #[test]
    fn any_fp8check_row_that_is_not_ok_ends_the_plan_without_a_retry() {
        for status in [Status::Failed, Status::Invalid, Status::NotRun] {
            let mut check = loaded_cell("f", 1, one_arm(), None);
            check.task = Task::Fp8Check;
            let cells = vec![check, loaded_cell("next", 1, one_arm(), Some("q"))];
            let mut env = Fake::new(|s: &Step| {
                let mut a = ok_attempt(s);
                a.row.status = status;
                a
            });
            let out = schedule(&cells, "run", policy(1), &mut env);
            assert_eq!(env.starts(), 1, "{status:?}");
            assert!(out.stopped.unwrap().contains("fp8check"));
        }
    }

    #[test]
    fn a_failed_read_stops_the_plan_after_the_row_is_recorded() {
        let cells = vec![loaded_cell("c", 3, one_arm(), Some("q"))];
        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.status = Status::Invalid;
            a.outcome = JobOutcome::Unreadable {
                reason: "garbled".into(),
            };
            a
        });
        let out = schedule(&cells, "run", policy(1), &mut env);
        assert_eq!(env.events.len(), 2);
        assert!(out.stopped.unwrap().contains("garbled"));

        let mut env = Fake::new(|s: &Step| {
            let mut a = ok_attempt(s);
            a.row.status = Status::Invalid;
            a.read_error = Some("journalctl: gone".into());
            a
        });
        let out = schedule(&cells, "run", policy(0), &mut env);
        assert_eq!(
            env.events,
            vec!["start c-single-s0-t0", "record c-single-s0-t0"]
        );
        assert!(out.stopped.unwrap().contains("journalctl: gone"));
    }

    #[test]
    fn compare_splits_one_cell_of_a_rows_file_into_its_arms() {
        let rows = vec![
            row("pp-512-A-s0-t0", ArmLabel::A, Status::Ok),
            row("pp-512-B-s0-t0", ArmLabel::B, Status::Ok),
            row("pp-512-B-s1-t0", ArmLabel::B, Status::Ok),
            row("pp-A-s0-t0", ArmLabel::A, Status::Ok),
            row("solo-single-s0-t0", ArmLabel::Single, Status::Ok),
        ];
        let (a, b) = split_cell(&rows, "pp-512").unwrap();
        let names = |v: &[Row]| v.iter().map(|r| r.job_name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&a), vec!["pp-512-A-s0-t0"]);
        assert_eq!(names(&b), vec!["pp-512-B-s0-t0", "pp-512-B-s1-t0"]);
        // "pp" has no B row, and is not a prefix match for "pp-512".
        assert!(split_cell(&rows, "pp").unwrap_err().contains("1 A and 0 B"));
        assert!(split_cell(&rows, "solo").is_err());
        let mut mixed = rows.clone();
        mixed[2].prompt_len = Some(128);
        assert!(split_cell(&mixed, "pp-512").unwrap_err().contains("shapes"));
    }

    fn quality_arm_row(cell: &str, arm: ArmLabel, ppl: f64, kl: f64) -> Row {
        let mut row = row(&format!("{cell}-{}-s0-t0", arm_tag(arm)), arm, Status::Ok);
        row.task = Task::Quality;
        row.tier = Tier::T1;
        row.verdict = Some(Verdict::Fail);
        row.ppl = Some(ppl);
        row.ppl_ref = Some(10.507399);
        row.kl_mean = Some(kl);
        row
    }

    #[test]
    fn a_quality_cell_report_is_judged_again_and_marks_a_record_only_arm() {
        let rows = [
            quality_arm_row("q", ArmLabel::B, 10.508854, 0.000009),
            quality_arm_row("q", ArmLabel::A, 10.511639, 0.0),
            quality_arm_row("q-solo", ArmLabel::Single, 10.511639, 0.0),
        ];
        let (lines, passed) = quality_report(&rows, "q").unwrap();
        assert!(passed, "{lines:?}");
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("B s0 T1: PASS"), "{lines:?}");
        assert!(lines[0].contains("dppl vs A = 0.002785"), "{lines:?}");
        assert!(!lines.concat().contains("record-only"));
        let (lines, passed) = quality_report(&rows, "q-solo").unwrap();
        assert!(passed, "a record does not fail the command: {lines:?}");
        assert!(lines[0].contains("FAIL"), "{lines:?}");
        assert!(lines[0].contains("[record-only: no arm A]"), "{lines:?}");
        assert_eq!(quality_report(&rows, "pp"), None);
    }

    #[test]
    fn a_failing_arm_a_is_called_out() {
        let rows = [
            // Arm A fails only on a missing or non-finite KL (owner's bar, 2026-12-08).
            quality_arm_row("q", ArmLabel::A, 10.511639, f64::NAN),
            quality_arm_row("q", ArmLabel::B, 10.511639, 0.0),
        ];
        let (lines, passed) = quality_report(&rows, "q").unwrap();
        assert!(!passed);
        assert!(
            lines.last().unwrap().contains("cannot judge B"),
            "{lines:?}"
        );
    }
}
