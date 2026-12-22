use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use crate::types::{JobOutcome, JobSpec};

/// Raw meta values, kept as text until the outcome needs them.
#[derive(Default)]
struct MetaFields {
    exit: Option<String>,
    thermal_stop: Option<String>,
    guard_lost: Option<String>,
    hotspot_max: Option<String>,
}

/// A refusal naming one of these means the setup or the guard is wrong, so a retry is no use.
const FATAL_WORDS: [&str; 6] = [
    "LACT profile",
    "card settings",
    "card configuration",
    "watch_card",
    "thermal guard",
    "memory cap",
];
/// The runner's exit status for a setup error. Its other statuses say nothing about the job.
const RUNNER_SETUP_ERROR: i32 = 2;

/// Prefixes of variables that change what a workload does. A run takes them only from an arm's
/// `env.NAME` settings, which the row records.
const RUNTIME_PREFIXES: [&str; 16] = [
    "GGML_",
    "LLAMA_",
    "HIP_",
    "HSA_",
    "ROCR_",
    "CUDA_",
    "GPU_",
    "ROCBLAS_",
    "HIPBLAS",
    "MIOPEN_",
    "AMD_SERIALIZE_",
    "VLLM_",
    "TORCH_",
    "TRITON_",
    "FLASH_ATTENTION_",
    "LLM4_",
];
/// The shell exports the first on this machine and the runner overwrites both.
const RUNTIME_EXEMPT: [&str; 2] = ["HIP_PATH", "HIP_VISIBLE_DEVICES"];

/// Whether an inherited variable would reach the workload unrecorded.
pub fn is_runtime_var(name: &str) -> bool {
    if RUNTIME_EXEMPT.contains(&name) {
        return false;
    }
    name == "LD_PRELOAD" || RUNTIME_PREFIXES.iter().any(|p| name.starts_with(p))
}

pub fn run_job(spec: &JobSpec) -> Result<JobOutcome, String> {
    let meta_path = spec.run_dir.join(format!("{}.meta", spec.name));
    let log_path = spec.run_dir.join(format!("{}.log", spec.name));
    check_spec(spec, &meta_path, &log_path)?;

    let output = run_runner(spec)?;
    // From here the workload may have run, so a failure still has to leave a row.
    Ok(classify(spec, &output, &meta_path, &log_path)
        .unwrap_or_else(|reason| JobOutcome::Unreadable { reason }))
}

fn classify(
    spec: &JobSpec,
    output: &Output,
    meta_path: &Path,
    log_path: &Path,
) -> Result<JobOutcome, String> {
    let log = read_optional(log_path)?.unwrap_or_default();
    // The summary is cumulative over the run, so only this job's lines count.
    let summary = read_optional(&spec.run_dir.join("summary.md"))?.unwrap_or_default();
    if output.status.code() == Some(RUNNER_SETUP_ERROR) {
        return Ok(fatal(output_summary(output)));
    }
    if let Some(line) = fatal_line(spec, &log, &summary, output) {
        return Ok(fatal(line));
    }
    if let Some(line) = line_starting(&log, "NOT STARTED") {
        return Ok(not_run(line));
    }
    let guard_log =
        line_starting(&log, "GUARD LOST").or_else(|| line_starting(&log, "THERMAL GUARD FAILED"));
    if let Some(line) = line_starting(&log, "HOLD refused:") {
        // The guard can die while a refused job is torn down; that must not be retried.
        return Ok(match guard_log {
            Some(guard) => fatal(guard),
            None if line.starts_with("HOLD refused: guard") => fatal(line),
            None => not_run(line),
        });
    }

    // A refusal by the runner leaves no meta; a lost guard makes the same gap fatal.
    let Some(meta_text) = read_optional(meta_path)? else {
        return Ok(match guard_log {
            Some(line) => fatal(line),
            None => not_run(output_summary(output)),
        });
    };

    let fields = parse_meta(&meta_text);
    let Some(exit_text) = fields.exit else {
        return Ok(match guard_log {
            Some(line) => fatal(line),
            None => JobOutcome::Incomplete {
                reason: format!("{} has no exit entry", meta_path.display()),
            },
        });
    };
    let Ok(exit) = exit_text.parse::<i32>() else {
        return Err(format!("unparsable exit value {exit_text:?}"));
    };

    Ok(JobOutcome::Ran {
        exit,
        thermal_stop: parse_flag("thermal_stop", fields.thermal_stop.as_deref())?,
        guard_lost: parse_flag("guard_lost", fields.guard_lost.as_deref())? || guard_log.is_some(),
        guard_confirmed: guard_confirmed(&log),
        hot_max_c: fields.hotspot_max.and_then(|text| text.parse().ok()),
    })
}

fn not_run(reason: String) -> JobOutcome {
    JobOutcome::NotRun { reason }
}

fn fatal(reason: String) -> JobOutcome {
    JobOutcome::Fatal { reason }
}

fn line_starting(text: &str, prefix: &str) -> Option<String> {
    text.lines()
        .find(|line| line.starts_with(prefix))
        .map(|line| line.trim_end().to_string())
}

/// A refusal before the lock leaves only a summary line; one after it is also in the job log.
fn fatal_line(spec: &JobSpec, log: &str, summary: &str, output: &Output) -> Option<String> {
    let own = format!("- {}: ", spec.name);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut refusals = log
        .lines()
        .filter(|line| line.starts_with("NOT STARTED"))
        .chain(
            stdout
                .lines()
                .chain(summary.lines())
                .filter(|line| line.starts_with(&own) && line.contains("NOT RUN")),
        );
    refusals
        .find(|line| FATAL_WORDS.iter().any(|word| line.contains(word)))
        .map(|line| line.trim_end().to_string())
}

fn check_spec(spec: &JobSpec, meta_path: &Path, log_path: &Path) -> Result<(), String> {
    if spec.runner.is_empty() {
        return Err("job runner is empty".to_string());
    }
    if spec.name.is_empty() {
        return Err("job name is empty".to_string());
    }
    if spec.name.contains('/') {
        return Err(format!("job name {:?} contains a slash", spec.name));
    }
    for path in [meta_path, log_path] {
        if path.exists() {
            return Err(format!("{} already exists", path.display()));
        }
    }
    Ok(())
}

fn run_runner(spec: &JobSpec) -> Result<Output, String> {
    let mut command = Command::new(&spec.runner[0]);
    command.args(&spec.runner[1..]);
    command.arg(&spec.name);
    command.arg(spec.hot_limit_c.to_string());
    command.arg(spec.timeout_s.to_string());
    command.args(&spec.wrapper);
    command.args(&spec.command);
    for (key, _) in std::env::vars_os() {
        if is_runtime_var(&key.to_string_lossy()) {
            command.env_remove(key);
        }
    }
    for (key, value) in &spec.env {
        command.env(key, value);
    }
    // Closed stdin keeps a runner from blocking on a terminal read.
    command.stdin(Stdio::null());
    match command.output() {
        Ok(output) => Ok(output),
        Err(err) => Err(format!("failed to run {}: {err}", spec.runner[0])),
    }
}

/// Last non-empty lines of the runner's output, used when it wrote no meta.
fn output_summary(output: &Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let lines: Vec<&str> = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.is_empty() {
        return "job runner wrote no output".to_string();
    }
    lines[lines.len().saturating_sub(3)..].join("\n")
}

fn read_optional(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("cannot read {}: {err}", path.display())),
    }
}

fn parse_meta(text: &str) -> MetaFields {
    let mut fields = MetaFields::default();
    for line in text.lines() {
        for token in line.split_whitespace() {
            let Some((key, value)) = token.split_once('=') else {
                continue;
            };
            let slot = match key {
                "exit" => &mut fields.exit,
                "thermal_stop" => &mut fields.thermal_stop,
                "guard_lost" => &mut fields.guard_lost,
                "hotspot_max" => &mut fields.hotspot_max,
                _ => continue,
            };
            *slot = Some(value.to_string());
        }
    }
    fields
}

fn parse_flag(key: &str, value: Option<&str>) -> Result<bool, String> {
    match value {
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("{key} is {other:?}, expected 0 or 1")),
        None => Err(format!("meta has no {key} entry")),
    }
}

fn guard_confirmed(log: &str) -> bool {
    log.lines().any(|line| line.trim_end() == "HOLD ok")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use crate::testdir::TempDir;
    use crate::types::{JobOutcome, JobSpec};

    use super::run_job;

    struct Fixture {
        dir: TempDir,
        run_dir: PathBuf,
    }

    impl Fixture {
        fn new(tag: &str) -> Self {
            let dir = TempDir::new(tag);
            let run_dir = dir.join("run");
            fs::create_dir_all(&run_dir).expect("create run dir");
            Self { dir, run_dir }
        }

        fn meta_path(&self) -> PathBuf {
            self.run_dir.join("job.meta")
        }

        fn log_path(&self) -> PathBuf {
            self.run_dir.join("job.log")
        }

        fn spec(&self, script_body: &str) -> JobSpec {
            let script = self.dir.join("runner.sh");
            fs::write(&script, script_body).expect("write runner script");
            let script_path = script.to_string_lossy().into_owned();
            let runner = vec!["sh".to_string(), script_path];
            JobSpec {
                runner,
                env: Vec::new(),
                run_dir: self.run_dir.clone(),
                name: "job".to_string(),
                hot_limit_c: 80,
                timeout_s: 30,
                wrapper: Vec::new(),
                command: Vec::new(),
            }
        }
    }

    fn shell_quote(path: &Path) -> String {
        let text = path.to_string_lossy().replace('\'', "'\\''");
        format!("'{text}'")
    }

    /// Shell snippet that writes `contents` to `path` when the script runs.
    fn write_file_at_runtime(path: &Path, contents: &str) -> String {
        let quote = shell_quote(path);
        format!("cat > {quote} <<'BEOF'\n{contents}BEOF\n")
    }

    fn script_body(fixture: &Fixture, log_text: &str, meta_text: &str) -> String {
        let log = write_file_at_runtime(&fixture.log_path(), log_text);
        let meta = write_file_at_runtime(&fixture.meta_path(), meta_text);
        format!("{log}{meta}")
    }

    fn ran(exit: i32, thermal_stop: bool, guard_lost: bool, guard_confirmed: bool) -> JobOutcome {
        JobOutcome::Ran {
            exit,
            thermal_stop,
            guard_lost,
            guard_confirmed,
            hot_max_c: None,
        }
    }

    fn not_run(reason: String) -> JobOutcome {
        JobOutcome::NotRun { reason }
    }

    fn not_run_reason(outcome: JobOutcome) -> String {
        match outcome {
            JobOutcome::NotRun { reason } => reason,
            other => panic!("expected NotRun, got {other:?}"),
        }
    }

    fn incomplete_reason(outcome: JobOutcome) -> String {
        match outcome {
            JobOutcome::Incomplete { reason } => reason,
            other => panic!("expected Incomplete, got {other:?}"),
        }
    }

    #[test]
    fn runtime_variables_are_the_listed_prefixes_without_the_runner_own_two() {
        for name in [
            "GGML_HIP_FP8_ROUTE",
            "LLAMA_ARG_N_GPU_LAYERS",
            "HIP_LAUNCH_BLOCKING",
            "HSA_ENABLE_SDMA",
            "ROCR_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "GPU_MAX_HW_QUEUES",
            "ROCBLAS_LAYER",
            "HIPBLASLT_LOG_LEVEL",
            "MIOPEN_LOG_LEVEL",
            "AMD_SERIALIZE_KERNEL",
            "VLLM_USE_AOT_COMPILE",
            "TORCH_LOGS",
            "TRITON_CACHE_DIR",
            "FLASH_ATTENTION_FWD",
            "LLM4_EAGER",
            "LD_PRELOAD",
        ] {
            assert!(super::is_runtime_var(name), "{name}");
        }
        for name in [
            "HIP_PATH",
            "HIP_VISIBLE_DEVICES",
            "AMD_VULKAN_ICD",
            "ROCM_PATH",
            "LD_LIBRARY_PATH",
            "LLM_RUN",
            "PATH",
        ] {
            assert!(!super::is_runtime_var(name), "{name}");
        }
    }

    #[test]
    fn inherited_runtime_variables_do_not_reach_the_job() {
        std::env::set_var("GGML_AISPEED_TEST_STRAY", "1");
        let fixture = Fixture::new("stray-env");
        let seen = fixture.dir.join("env.txt");
        let mut spec = fixture.spec(&format!("env > {}\n", shell_quote(&seen)));
        spec.env = vec![("GGML_AISPEED_TEST_OWN".to_string(), "2".to_string())];

        run_job(&spec).expect("run job");
        std::env::remove_var("GGML_AISPEED_TEST_STRAY");
        let env = fs::read_to_string(seen).expect("read env");
        assert!(!env.contains("GGML_AISPEED_TEST_STRAY"));
        // What the caller of `run_job` asks for still arrives.
        assert!(env.contains("GGML_AISPEED_TEST_OWN=2"));
    }

    #[test]
    fn a_missing_memory_cap_is_fatal_not_retried() {
        let fixture = Fixture::new("memcap");
        let line = "NOT STARTED: no memory cap available (systemd-run --user --scope failed); a GPU job never runs uncapped";
        let body = write_file_at_runtime(&fixture.log_path(), &format!("{line}\n"));
        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        assert_eq!(
            outcome,
            JobOutcome::Fatal {
                reason: line.to_string()
            }
        );
    }

    #[test]
    fn a_guard_lost_beside_a_hold_refusal_is_fatal() {
        for guard in ["GUARD LOST: status 1", "THERMAL GUARD FAILED TO START"] {
            let fixture = Fixture::new("holdguard");
            let log = format!("HOLD refused: busy: VRAM used\n{guard}\n");
            let body = write_file_at_runtime(&fixture.log_path(), &log);
            let outcome = run_job(&fixture.spec(&body)).expect("run job");
            assert_eq!(
                outcome,
                JobOutcome::Fatal {
                    reason: guard.to_string()
                }
            );
        }
    }

    #[test]
    fn classifies_a_finished_job() {
        let fixture = Fixture::new("ran-ok");
        let meta = "hotspot_max=63\nthermal_stop=0\nguard_lost=0\nexit=0\n";
        let body = script_body(&fixture, "HOLD ok\n", meta);

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        let want = JobOutcome::Ran {
            exit: 0,
            thermal_stop: false,
            guard_lost: false,
            guard_confirmed: true,
            hot_max_c: Some(63.0),
        };
        assert_eq!(outcome, want);
    }

    #[test]
    fn reports_not_started_from_log() {
        let fixture = Fixture::new("not-started");
        let body = write_file_at_runtime(&fixture.log_path(), "NOT STARTED too hot\n");

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        assert_eq!(outcome, not_run("NOT STARTED too hot".to_string()));
    }

    #[test]
    fn reports_thermal_stop() {
        let fixture = Fixture::new("thermal");
        let meta = "exit=0\nthermal_stop=1\nguard_lost=0\n";
        let body = script_body(&fixture, "HOLD ok\n", meta);

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        assert_eq!(outcome, ran(0, true, false, true));
    }

    #[test]
    fn reports_guard_lost_and_ignores_a_non_numeric_hotspot() {
        let fixture = Fixture::new("guard-lost");
        let meta = "exit=0 thermal_stop=0 guard_lost=1 hotspot_max=unknown\n";
        let body = script_body(&fixture, "HOLD ok\n", meta);

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        assert_eq!(outcome, ran(0, false, true, true));
    }

    #[test]
    fn does_not_confirm_a_log_without_the_exact_hold_line() {
        let fixture = Fixture::new("no-hold-ok");
        let meta = "exit=0\nthermal_stop=0\nguard_lost=0\n";
        let body = script_body(&fixture, "HOLD ok but late\nHOLD start\n", meta);

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        assert_eq!(outcome, ran(0, false, false, false));
    }

    #[test]
    fn ignores_the_runner_exit_status() {
        let fixture = Fixture::new("runner-exit");
        let meta = "exit=3\nexit=1\nstatus=exit=9\nthermal_stop=0 guard_lost=0\n";
        let mut body = script_body(&fixture, "HOLD ok\n", meta);
        body.push_str("exit 0\n");

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        assert_eq!(outcome, ran(1, false, false, true));
    }

    #[test]
    fn reports_incomplete_meta_without_exit() {
        let fixture = Fixture::new("no-exit");
        let meta = "thermal_stop=0 guard_exit=0 guard_lost=0\n";
        let body = script_body(&fixture, "HOLD ok\n", meta);

        let outcome = run_job(&fixture.spec(&body)).expect("run job");
        let reason = incomplete_reason(outcome);
        assert!(reason.contains("exit"), "reason: {reason}");
    }

    #[test]
    fn reports_last_output_lines_when_meta_is_missing() {
        let fixture = Fixture::new("no-meta");
        let body = "printf 'first\\nsecond\\nthird\\nfourth\\n' >&2\n";

        let outcome = run_job(&fixture.spec(body)).expect("run job");
        let reason = not_run_reason(outcome);
        assert!(reason.contains("fourth"), "reason: {reason}");
        assert!(!reason.contains("first"), "reason: {reason}");
    }

    #[test]
    fn reports_a_fixed_message_when_the_runner_is_silent() {
        let fixture = Fixture::new("silent");

        let outcome = run_job(&fixture.spec(":\n")).expect("run job");
        let reason = not_run_reason(outcome);
        assert!(!reason.is_empty());
    }

    #[test]
    fn refuses_to_overwrite_an_existing_meta() {
        let fixture = Fixture::new("stale-meta");
        fs::write(fixture.meta_path(), "exit=0\n").expect("write stale meta");
        let marker = fixture.dir.join("marker");
        let body = format!("printf 'ran\\n' > {}\n", shell_quote(&marker));
        let spec = fixture.spec(&body);

        let err = run_job(&spec).expect_err("stale meta must be rejected");
        assert!(err.contains("already exists"), "error: {err}");
        assert!(!marker.exists(), "runner must not start");
    }

    #[test]
    fn refuses_to_overwrite_an_existing_log() {
        let fixture = Fixture::new("stale-log");
        fs::write(fixture.log_path(), "old run\n").expect("write stale log");
        let marker = fixture.dir.join("marker");
        let body = format!("printf 'ran\\n' > {}\n", shell_quote(&marker));
        let spec = fixture.spec(&body);

        let err = run_job(&spec).expect_err("stale log must be rejected");
        assert!(err.contains("already exists"), "error: {err}");
        assert!(!marker.exists(), "runner must not start");
    }

    #[test]
    fn rejects_an_empty_runner_and_bad_names() {
        let fixture = Fixture::new("validation");
        let spec = fixture.spec(":\n");

        let mut empty_runner = spec.clone();
        empty_runner.runner.clear();
        assert!(run_job(&empty_runner).is_err());

        let mut empty_name = spec.clone();
        empty_name.name = String::new();
        assert!(run_job(&empty_name).is_err());

        let mut slash_name = spec;
        slash_name.name = "sub/job".to_string();
        assert!(run_job(&slash_name).is_err());
    }

    #[test]
    fn passes_arguments_in_order_and_adds_the_environment() {
        let fixture = Fixture::new("args");
        let args_path = fixture.dir.join("args.txt");
        let quote = shell_quote(&args_path);
        let write_args = format!("printf '%s\\n' \"$@\" > {quote}\n");
        let write_env = format!("printf 'env:%s\\n' \"$BENCH_ENV\" >> {quote}\n");
        let body = format!("{write_args}{write_env}");
        let mut spec = fixture.spec(&body);
        spec.env = vec![("BENCH_ENV".to_string(), "value".to_string())];
        spec.wrapper = vec!["wrap-a".to_string(), "wrap-b".to_string()];
        spec.command = vec!["cmd-a".to_string(), "cmd-b".to_string()];

        run_job(&spec).expect("run job");

        let captured = fs::read_to_string(&args_path).expect("read args");
        let want = "job\n80\n30\nwrap-a\nwrap-b\ncmd-a\ncmd-b\nenv:value\n";
        assert_eq!(captured, want);
    }

    #[test]
    fn a_garbled_final_record_is_an_outcome_not_an_error() {
        for meta in [
            "exit=zero\n",
            "exit=0\nthermal_stop=maybe\nguard_lost=0\n",
            "exit=0\n",
        ] {
            let outcome = outcome_of("HOLD ok\n", Some(meta));
            assert!(
                matches!(outcome, JobOutcome::Unreadable { .. }),
                "{meta}: {outcome:?}"
            );
        }
    }

    fn fatal_reason(outcome: JobOutcome) -> String {
        match outcome {
            JobOutcome::Fatal { reason } => reason,
            other => panic!("expected Fatal, got {other:?}"),
        }
    }

    /// Runs a fake runner that leaves `log` and, when given, `meta`.
    fn outcome_of(log: &str, meta: Option<&str>) -> JobOutcome {
        let fixture = Fixture::new("branch");
        let mut body = write_file_at_runtime(&fixture.log_path(), log);
        if let Some(meta) = meta {
            body.push_str(&write_file_at_runtime(&fixture.meta_path(), meta));
        }
        run_job(&fixture.spec(&body)).expect("run job")
    }

    const DONE: &str = "exit=0\nthermal_stop=0\nguard_lost=0\n";

    #[test]
    fn runner_exit_two_is_fatal() {
        let fixture = Fixture::new("exit-two");
        let outcome = run_job(&fixture.spec("echo 'setup broke' >&2\nexit 2\n")).unwrap();
        assert!(fatal_reason(outcome).contains("setup broke"));
    }

    #[test]
    fn a_not_started_line_naming_the_setup_is_fatal() {
        let line = "NOT STARTED: card configuration changed since the start of the run\n";
        assert!(fatal_reason(outcome_of(line, None)).contains("card configuration"));
    }

    #[test]
    fn a_refusal_before_the_lock_is_read_from_the_summary() {
        let fixture = Fixture::new("pre-lock");
        let summary = fixture.run_dir.join("summary.md");
        let line = "- job: NOT RUN: LACT profile is 'x', not 'y'; all GPU work stopped\n";
        let outcome = run_job(&fixture.spec(&write_file_at_runtime(&summary, line))).unwrap();
        assert!(fatal_reason(outcome).contains("LACT profile"));
    }

    #[test]
    fn a_refusal_printed_on_stdout_is_fatal() {
        let fixture = Fixture::new("stdout");
        let body = "echo '- job: NOT RUN: the thermal guard (watch_card) could not be built'\n";
        let outcome = run_job(&fixture.spec(body)).unwrap();
        assert!(fatal_reason(outcome).contains("watch_card"));
    }

    #[test]
    fn another_jobs_refusal_in_the_summary_is_ignored() {
        let fixture = Fixture::new("other-job");
        let summary = fixture.run_dir.join("summary.md");
        let line = "- job2: NOT RUN: LACT profile is 'x', not 'y'\n";
        let mut body = write_file_at_runtime(&summary, line);
        body.push_str(&script_body(&fixture, "HOLD ok\n", DONE));
        let outcome = run_job(&fixture.spec(&body)).unwrap();
        assert_eq!(outcome, ran(0, false, false, true));
    }

    #[test]
    fn a_hold_refusal_is_fatal_for_the_guard_and_not_run_for_a_busy_card() {
        let guard = "HOLD refused: guard: the guard has ended\n";
        assert!(fatal_reason(outcome_of(guard, Some(DONE))).contains("guard"));
        let busy = "HOLD refused: busy: VRAM used\n";
        assert!(not_run_reason(outcome_of(busy, Some(DONE))).contains("busy"));
    }

    #[test]
    fn a_lost_guard_without_a_final_record_is_fatal() {
        let log = "HOLD ok\nTHERMAL GUARD FAILED TO START (exit 2): the job was stopped\n";
        assert!(fatal_reason(outcome_of(log, None)).contains("GUARD FAILED"));
        assert!(fatal_reason(outcome_of(log, Some("uclk_before=1\n"))).contains("GUARD FAILED"));
    }

    #[test]
    fn a_guard_line_in_the_log_overrides_guard_lost_zero() {
        for line in [
            "GUARD LOST: ended with status 1",
            "THERMAL GUARD FAILED: exited 2",
        ] {
            let outcome = outcome_of(&format!("HOLD ok\n{line}\n"), Some(DONE));
            assert_eq!(outcome, ran(0, false, true, true), "{line}");
        }
    }
}
