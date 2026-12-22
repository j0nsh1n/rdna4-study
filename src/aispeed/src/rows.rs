use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use crate::types::{
    ClockStat, InvalidReason, Row, Status, Task, Tier, MIN_MODE_SHARE, MIN_WINDOW_SAMPLES,
};

fn is_blank(s: &str) -> bool {
    s.trim().is_empty()
}

fn clock_has_non_finite(c: &ClockStat) -> bool {
    [c.min, c.median, c.max, c.mode_share]
        .iter()
        .any(|v| !v.is_finite())
}

fn optional_floats(row: &mut Row) -> [&mut Option<f64>; 10] {
    [
        &mut row.tok_s,
        &mut row.ppl,
        &mut row.ppl_ref,
        &mut row.kl_mean,
        &mut row.kl_max,
        &mut row.kl_p99,
        &mut row.same_top_pct,
        &mut row.power_w_median,
        &mut row.hot_c_max,
        &mut row.mem_c_max,
    ]
}

/// Removes every non-finite number, which JSON cannot hold, and says whether there was one.
fn strip_non_finite(row: &mut Row) -> bool {
    let before = row.reps_s.len();
    row.reps_s.retain(|v| v.is_finite());
    let mut found = row.reps_s.len() != before;
    for value in optional_floats(row) {
        if value.is_some_and(|x| !x.is_finite()) {
            *value = None;
            found = true;
        }
    }
    for clock in [&mut row.mem_clock_mhz, &mut row.core_clock_mhz] {
        if clock.as_ref().is_some_and(clock_has_non_finite) {
            *clock = None;
            found = true;
        }
    }
    found
}

fn row_has_non_finite(row: &Row) -> bool {
    strip_non_finite(&mut row.clone())
}

fn has_variant_mismatch(row: &Row) -> bool {
    let Some(tool_model_type) = &row.tool_model_type else {
        return false;
    };
    !tool_model_type
        .split_whitespace()
        .any(|word| word.eq_ignore_ascii_case(&row.model_variant))
}

fn has_missing_field(row: &Row) -> bool {
    if row.schema != 1 {
        return true;
    }
    let required = [
        &row.run_id,
        &row.job_name,
        &row.lock_slot,
        &row.start_utc,
        &row.end_utc,
        &row.runtime,
        &row.runtime_version,
        &row.build_sha,
        &row.diff_sha256,
        &row.model_file,
        &row.model_sha256,
        &row.model_variant,
        &row.profile,
        &row.perf_level,
    ];
    if required.iter().any(|s| is_blank(s)) {
        return true;
    }
    // The adapter reports a perplexity only when every pass of the check succeeded.
    if row.task == Task::Fp8Check && row.ppl.is_none() {
        return true;
    }
    if row.task.is_speed() {
        if row.prompt_len.is_none()
            || row.streams.is_none()
            || row.depth.is_none()
            || row.gen_len.is_none()
            || row.warmups.is_none()
            || row.tok_s.is_none()
            || row.window_kind.is_none()
            || row.window_samples.is_none()
            || row.mem_clock_mhz.is_none()
            || row.core_clock_mhz.is_none()
            || row.power_w_median.is_none()
            || row.hot_c_max.is_none()
            || row.mem_c_max.is_none()
            || row.reps_s.is_empty()
        {
            return true;
        }
        if row.task == Task::Decode && row.decode_method.is_none() {
            return true;
        }
    }
    false
}

fn has_untiered(row: &Row) -> bool {
    if row.task == Task::Fp8Check {
        return false;
    }
    if row.task != Task::Quality {
        return match &row.quality_ref {
            None => true,
            Some(s) => is_blank(s),
        };
    }
    if row.tier == Tier::None || row.verdict.is_none() {
        return true;
    }
    match row.tier {
        Tier::T0 => row.tokens_equal.is_none(),
        Tier::T1 => row.kl_mean.is_none() || row.ppl.is_none() || row.ppl_ref.is_none(),
        Tier::T2 => row.ppl.is_none() || row.ppl_ref.is_none(),
        Tier::None => true,
    }
}

pub fn validate(row: &Row) -> Vec<InvalidReason> {
    let mut reasons = row.invalid_reasons.clone();

    if row.thermal_stop {
        reasons.push(InvalidReason::ThermalStop);
    }
    if row.guard_lost {
        reasons.push(InvalidReason::GuardLost);
    }
    if !row.guard_confirmed {
        reasons.push(InvalidReason::GuardUnconfirmed);
    }
    if row.reset_count_after > row.reset_count_before {
        reasons.push(InvalidReason::DeviceReset);
    }
    if row.exit != 0 {
        reasons.push(InvalidReason::NonzeroExit);
    }
    if row.nan_seen || row_has_non_finite(row) {
        reasons.push(InvalidReason::Nan);
    }
    if has_variant_mismatch(row) {
        reasons.push(InvalidReason::VariantMismatch);
    }
    if has_missing_field(row) {
        reasons.push(InvalidReason::MissingField);
    }
    if row.task.is_speed() {
        if let Some(c) = &row.mem_clock_mhz {
            if c.mode_share < MIN_MODE_SHARE {
                reasons.push(InvalidReason::MemClockMixed);
            }
        }
        if let Some(samples) = row.window_samples {
            if samples < MIN_WINDOW_SAMPLES {
                reasons.push(InvalidReason::TooFewSamples);
            }
        }
    }
    if has_untiered(row) {
        reasons.push(InvalidReason::Untiered);
    }

    reasons.sort();
    reasons.dedup();
    reasons
}

pub fn finalize(mut row: Row) -> Row {
    if row.status == Status::NotRun {
        return row;
    }
    if strip_non_finite(&mut row) {
        row.nan_seen = true;
    }
    let reasons = validate(&row);
    row.status = match reasons.as_slice() {
        [] => row.status,
        [InvalidReason::NonzeroExit] => Status::Failed,
        _ => Status::Invalid,
    };
    row.invalid_reasons = reasons;
    row
}

pub fn read_jsonl(p: &Path) -> Result<Vec<Row>, String> {
    let file = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line.map_err(|e| format!("{}:{line_no}: {e}", p.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Row =
            serde_json::from_str(&line).map_err(|e| format!("{}:{line_no}: {e}", p.display()))?;
        rows.push(row);
    }
    Ok(rows)
}

pub fn append_jsonl(p: &Path, r: &Row) -> io::Result<()> {
    if row_has_non_finite(r) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "row contains a non-finite float",
        ));
    }
    let mut file = OpenOptions::new().create(true).append(true).open(p)?;
    serde_json::to_writer(&mut file, r)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    file.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testdir::TempDir;
    use crate::types::{
        ArmLabel, ClockStat, InvalidReason, Status, Task, Tier, Verdict, WindowKind,
    };
    use std::collections::BTreeMap;
    use std::fs;

    fn valid_clock() -> ClockStat {
        ClockStat {
            min: 1000.0,
            median: 1000.0,
            max: 1000.0,
            mode_share: 1.0,
        }
    }

    fn valid_speed_row() -> Row {
        Row {
            schema: 1,
            run_id: "run-1".to_string(),
            job_name: "job".to_string(),
            lock_slot: "slot-a".to_string(),
            start_utc: "2026-01-01T00:00:00Z".to_string(),
            end_utc: "2026-01-01T00:00:10Z".to_string(),
            arm: ArmLabel::A,
            pair_id: 0,
            start_index: 0,
            starts_planned: 1,
            runtime: "rt".to_string(),
            runtime_version: "1.0".to_string(),
            build_sha: "abc".to_string(),
            diff_sha256: "clean".to_string(),
            patch_id: None,
            settings: BTreeMap::new(),
            model_file: "m.gguf".to_string(),
            model_sha256: "deadbeef".to_string(),
            model_variant: "Q4".to_string(),
            tool_model_type: Some("llama Q4 7B".to_string()),
            task: Task::Prefill,
            prompt_len: Some(512),
            streams: Some(1),
            depth: Some(0),
            gen_len: Some(128),
            reps_s: vec![1.0, 1.1, 1.2],
            warmups: Some(1),
            tok_s: Some(100.0),
            decode_method: None,
            tier: Tier::None,
            quality_ref: Some("qrun-1".to_string()),
            quality_cell: None,
            verdict: None,
            ppl: None,
            ppl_ref: None,
            kl_mean: None,
            kl_max: None,
            kl_p99: None,
            same_top_pct: None,
            tokens_equal: None,
            logits_equal: None,
            profile: "p1".to_string(),
            power_cap_w: 200,
            perf_level: "high".to_string(),
            tune_core_offset_mhz: 0,
            tune_volt_offset_mv: 0,
            tune_mem_max_mhz: 1000,
            window_kind: Some(WindowKind::Marked),
            window_samples: Some(10),
            mem_clock_mhz: Some(valid_clock()),
            core_clock_mhz: Some(valid_clock()),
            throttle_bits: BTreeMap::new(),
            power_w_median: Some(150.0),
            hot_c_max: Some(70.0),
            mem_c_max: Some(60.0),
            thermal_stop: false,
            guard_lost: false,
            guard_confirmed: true,
            reset_count_before: 0,
            reset_count_after: 0,
            vram_used_before_mib: 100,
            vram_used_after_mib: 100,
            host_avail_gb: 32,
            exit: 0,
            status: Status::Ok,
            invalid_reasons: Vec::new(),
            nan_seen: false,
        }
    }

    fn valid_quality_row() -> Row {
        let mut r = valid_speed_row();
        r.task = Task::Quality;
        r.prompt_len = None;
        r.streams = None;
        r.depth = None;
        r.gen_len = None;
        r.reps_s = Vec::new();
        r.warmups = None;
        r.tok_s = None;
        r.window_kind = None;
        r.window_samples = None;
        r.mem_clock_mhz = None;
        r.core_clock_mhz = None;
        r.power_w_median = None;
        r.hot_c_max = None;
        r.mem_c_max = None;
        r.quality_ref = None;
        r.tier = Tier::T0;
        r.verdict = Some(Verdict::Pass);
        r.tokens_equal = Some(true);
        r
    }

    #[test]
    fn valid_speed_row_is_ok() {
        let r = valid_speed_row();
        assert!(validate(&r).is_empty());
        let out = finalize(r);
        assert_eq!(out.status, Status::Ok);
        assert!(out.invalid_reasons.is_empty());
    }

    #[test]
    fn valid_quality_row_is_ok() {
        let r = valid_quality_row();
        assert!(validate(&r).is_empty());
        let out = finalize(r);
        assert_eq!(out.status, Status::Ok);
        assert!(out.invalid_reasons.is_empty());
    }

    #[test]
    fn reason_thermal_stop() {
        let mut r = valid_speed_row();
        r.thermal_stop = true;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::ThermalStop));
    }

    #[test]
    fn reason_guard_lost() {
        let mut r = valid_speed_row();
        r.guard_lost = true;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::GuardLost));
    }

    #[test]
    fn reason_guard_unconfirmed() {
        let mut r = valid_speed_row();
        r.guard_confirmed = false;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out
            .invalid_reasons
            .contains(&InvalidReason::GuardUnconfirmed));
    }

    #[test]
    fn reason_device_reset() {
        let mut r = valid_speed_row();
        r.reset_count_before = 1;
        r.reset_count_after = 2;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::DeviceReset));
    }

    #[test]
    fn reason_mem_clock_mixed() {
        let mut r = valid_speed_row();
        r.mem_clock_mhz = Some(ClockStat {
            min: 900.0,
            median: 1000.0,
            max: 1100.0,
            mode_share: 0.50,
        });
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::MemClockMixed));
    }

    #[test]
    fn reason_too_few_samples() {
        let mut r = valid_speed_row();
        r.window_samples = Some(MIN_WINDOW_SAMPLES - 1);
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::TooFewSamples));
    }

    #[test]
    fn a_caller_set_reason_survives_finalize() {
        let mut r = valid_speed_row();
        r.invalid_reasons.push(InvalidReason::ReadFailed);
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::ReadFailed));
    }

    #[test]
    fn an_fp8check_row_needs_only_its_perplexity() {
        let mut r = valid_quality_row();
        r.task = Task::Fp8Check;
        r.tier = Tier::None;
        r.verdict = None;
        r.tokens_equal = None;
        r.ppl = Some(9.0);
        assert!(validate(&r).is_empty());
        r.ppl = None;
        assert_eq!(validate(&r), vec![InvalidReason::MissingField]);
    }

    #[test]
    fn reason_untiered() {
        let mut r = valid_speed_row();
        r.quality_ref = None;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::Untiered));
    }

    #[test]
    fn reason_variant_mismatch() {
        let mut r = valid_speed_row();
        r.model_variant = "AB".to_string();
        r.tool_model_type = Some("x CD".to_string());
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out
            .invalid_reasons
            .contains(&InvalidReason::VariantMismatch));
    }

    #[test]
    fn reason_nan() {
        let mut r = valid_speed_row();
        r.hot_c_max = Some(f64::NAN);
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::Nan));
    }

    #[test]
    fn reason_nonzero_exit() {
        let mut r = valid_speed_row();
        r.exit = 1;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::NonzeroExit));
    }

    #[test]
    fn reason_missing_field() {
        let mut r = valid_speed_row();
        r.run_id = "   ".to_string();
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::MissingField));
    }

    #[test]
    fn variant_mismatch_cases() {
        let mut r = valid_speed_row();
        r.model_variant = "AB".to_string();
        r.tool_model_type = Some("x ABC".to_string());
        let out = finalize(r);
        assert!(out
            .invalid_reasons
            .contains(&InvalidReason::VariantMismatch));

        let mut r = valid_speed_row();
        r.model_variant = "ab".to_string();
        r.tool_model_type = Some("x AB y".to_string());
        let out = finalize(r);
        assert!(!out
            .invalid_reasons
            .contains(&InvalidReason::VariantMismatch));
    }

    #[test]
    fn thermal_stop_flag_is_non_ok() {
        let mut r = valid_speed_row();
        r.thermal_stop = true;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::ThermalStop));
    }

    #[test]
    fn quality_tier_none_is_non_ok() {
        let mut r = valid_quality_row();
        r.tier = Tier::None;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::Untiered));
    }

    #[test]
    fn t0_requires_tokens_equal() {
        let mut r = valid_quality_row();
        r.logits_equal = Some(true);
        r.tokens_equal = None;
        let out = finalize(r);
        assert_ne!(out.status, Status::Ok);
        assert!(out.invalid_reasons.contains(&InvalidReason::Untiered));
    }

    #[test]
    fn nan_tok_s_finalize_cleans_and_can_append() {
        let mut r = valid_speed_row();
        r.tok_s = Some(f64::NAN);
        let out = finalize(r);
        assert_eq!(out.status, Status::Invalid);
        assert!(out.invalid_reasons.contains(&InvalidReason::Nan));
        assert!(out.nan_seen);
        assert_eq!(out.tok_s, None);

        let dir = TempDir::new("nan_append");
        let path = dir.join("rows.jsonl");
        append_jsonl(&path, &out).unwrap();
        let read_back = read_jsonl(&path).unwrap();
        assert_eq!(read_back.len(), 1);
        assert_eq!(read_back[0], out);
    }

    #[test]
    fn finalize_is_idempotent() {
        let mut r = valid_speed_row();
        r.model_variant = "AB".to_string();
        r.tool_model_type = Some("x CD".to_string());
        let once = finalize(r.clone());
        let twice = finalize(once.clone());
        assert_eq!(once, twice);
    }

    #[test]
    fn finalize_is_idempotent_nan_case() {
        let mut r = valid_speed_row();
        r.tok_s = Some(f64::NAN);
        let once = finalize(r);
        let twice = finalize(once.clone());
        assert_eq!(once, twice);
        assert!(twice.invalid_reasons.contains(&InvalidReason::Nan));
        assert!(twice.nan_seen);
    }

    #[test]
    fn not_run_stays_not_run() {
        let mut r = valid_speed_row();
        r.status = Status::NotRun;
        let out = finalize(r.clone());
        assert_eq!(out, r);
    }

    #[test]
    fn failed_with_no_reasons_stays_failed() {
        let mut r = valid_speed_row();
        r.status = Status::Failed;
        let out = finalize(r);
        assert_eq!(out.status, Status::Failed);
        assert!(out.invalid_reasons.is_empty());
    }

    #[test]
    fn jsonl_round_trip_and_corrupt_line() {
        let dir = TempDir::new("jsonl");
        let path = dir.join("rows.jsonl");
        let a = valid_speed_row();
        let mut b = valid_quality_row();
        b.run_id = "run-2".to_string();
        append_jsonl(&path, &a).unwrap();
        append_jsonl(&path, &b).unwrap();

        let rows = read_jsonl(&path).unwrap();
        assert_eq!(rows, vec![a.clone(), b.clone()]);

        let corrupt = dir.join("corrupt.jsonl");
        let content = format!("{}\n{{not json}}\n", serde_json::to_string(&a).unwrap());
        fs::write(&corrupt, content).unwrap();
        let err = read_jsonl(&corrupt).unwrap_err();
        assert!(err.contains(":2:"), "error should name line 2: {err}");
    }

    #[test]
    fn append_refuses_nan_row() {
        let dir = TempDir::new("nan_refuse");
        let path = dir.join("rows.jsonl");
        let mut r = valid_speed_row();
        r.tok_s = Some(f64::NAN);
        let err = append_jsonl(&path, &r).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!path.exists());
    }
}
