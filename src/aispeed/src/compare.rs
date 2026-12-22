use crate::stats::summarize;
use crate::types::{
    ArmLabel, CompareOptions, Comparison, Limits, Refusal, Row, Status, Task, ThrottleWarning,
    Tier, Verdict, COMMON_CLOCK_TOL_MHZ, MAX_SPREAD,
};

/// Speed rows of one side that `summarize` would keep.
fn counted(rows: &[Row]) -> Vec<&Row> {
    rows.iter()
        .filter(|row| row.task.is_speed())
        .filter(|row| row.status == Status::Ok)
        .filter(|row| matches!(row.tok_s, Some(value) if value.is_finite() && value > 0.0))
        .collect()
}

fn covers(candidate: &Row, row: &Row) -> bool {
    candidate.build_sha == row.build_sha
        && candidate.diff_sha256 == row.diff_sha256
        && candidate.model_sha256 == row.model_sha256
        && candidate.runtime == row.runtime
        && candidate.settings == row.settings
}

fn first_difference(candidate: &Row, row: &Row) -> &'static str {
    if candidate.build_sha != row.build_sha {
        "build_sha"
    } else if candidate.diff_sha256 != row.diff_sha256 {
        "diff_sha256"
    } else if candidate.model_sha256 != row.model_sha256 {
        "model_sha256"
    } else if candidate.runtime != row.runtime {
        "runtime"
    } else {
        "settings"
    }
}

/// Returns whether an allowed `report_only` row was seen; any refusal wins.
fn check_quality(
    row: &Row,
    quality: &[Row],
    side: ArmLabel,
    allow_report_only: bool,
) -> Result<bool, Refusal> {
    let reference = match row.quality_ref.as_deref() {
        Some(name) if !name.trim().is_empty() => name,
        _ => return Err(Refusal::QualityMissing { side }),
    };
    let candidates: Vec<&Row> = quality
        .iter()
        .filter(|candidate| candidate.task == Task::Quality && candidate.run_id == reference)
        // An attempt that never started says nothing about quality; its retry does.
        .filter(|candidate| candidate.status != Status::NotRun)
        // A single arm is a record only.
        .filter(|candidate| candidate.arm != ArmLabel::Single)
        // One run has one `run_id` for all its quality cells.
        .filter(|candidate| match row.quality_cell.as_deref() {
            Some(cell) => cell_of(&candidate.job_name) == Some(cell),
            None => true,
        })
        .collect();
    if candidates.is_empty() {
        return Err(Refusal::QualityMissing { side });
    }
    let first = candidates[0];

    let mut covered = false;
    let mut report_only = false;
    for candidate in candidates {
        if !covers(candidate, row) {
            continue;
        }
        covered = true;
        if candidate.status != Status::Ok {
            return Err(Refusal::QualityNotPassed { side });
        }
        match candidate.verdict {
            Some(Verdict::Pass) => {}
            Some(Verdict::ReportOnly) => report_only = true,
            // A missing or failing verdict is not a pass.
            _ => return Err(Refusal::QualityNotPassed { side }),
        }
    }
    if !covered {
        let field = first_difference(first, row).to_string();
        return Err(Refusal::QualityMismatch { side, field });
    }
    if report_only {
        if !allow_report_only {
            return Err(Refusal::QualityReportOnly { side });
        }
        return Ok(true);
    }
    Ok(false)
}

pub fn compare(
    a: &[Row],
    b: &[Row],
    quality: &[Row],
    opt: &CompareOptions,
) -> Result<Comparison, Refusal> {
    let a_rows = counted(a);
    let b_rows = counted(b);
    let need = opt.min_ok.max(1);
    if a_rows.len() < need {
        return Err(Refusal::TooFewOk {
            side: ArmLabel::A,
            ok: a_rows.len(),
            need,
        });
    }
    if b_rows.len() < need {
        return Err(Refusal::TooFewOk {
            side: ArmLabel::B,
            ok: b_rows.len(),
            need,
        });
    }

    let mut both = a_rows.iter().chain(b_rows.iter());
    let profile = both.next().map(|row| row.profile.as_str());
    if both.any(|row| Some(row.profile.as_str()) != profile) {
        return Err(Refusal::ProfileDiffers);
    }

    let mut both = a_rows.iter().chain(b_rows.iter());
    let model = both.next().map(|row| row.model_sha256.as_str());
    if both.any(|row| Some(row.model_sha256.as_str()) != model) {
        return Err(Refusal::ModelDiffers);
    }

    let mut clock_low = f64::INFINITY;
    let mut clock_high = f64::NEG_INFINITY;
    for row in a_rows.iter().chain(b_rows.iter()) {
        let Some(clock) = row.mem_clock_mhz else {
            return Err(Refusal::MemClockDiffers);
        };
        if !clock.median.is_finite() {
            return Err(Refusal::MemClockDiffers);
        }
        clock_low = clock_low.min(clock.median);
        clock_high = clock_high.max(clock.median);
    }
    if clock_high - clock_low > 2.0 * COMMON_CLOCK_TOL_MHZ {
        return Err(Refusal::MemClockDiffers);
    }

    let mut quality_changed = false;
    if !opt.speed_only {
        for row in &a_rows {
            quality_changed |= check_quality(row, quality, ArmLabel::A, opt.allow_report_only)?;
        }
        for row in &b_rows {
            quality_changed |= check_quality(row, quality, ArmLabel::B, opt.allow_report_only)?;
        }
    }

    // Counted rows are non-empty with finite values, so summarizing cannot fail.
    let summary_a = summarize(&a_rows).expect("counted rows summarize");
    let summary_b = summarize(&b_rows).expect("counted rows summarize");

    let mut wide_spread = Vec::new();
    for (side, summary) in [(ArmLabel::A, &summary_a), (ArmLabel::B, &summary_b)] {
        if (summary.max - summary.min) / summary.median > MAX_SPREAD {
            wide_spread.push(side);
        }
    }
    let ratio = if wide_spread.is_empty() {
        Some(summary_b.median / summary_a.median)
    } else {
        None
    };

    let mut throttle_warnings = Vec::new();
    for (side, rows) in [(ArmLabel::A, &a_rows), (ArmLabel::B, &b_rows)] {
        for bit in &opt.watch_bits {
            let samples = rows
                .iter()
                .map(|row| row.throttle_bits.get(bit).copied().unwrap_or(0))
                .fold(0, u32::saturating_add);
            if samples > 0 {
                throttle_warnings.push(ThrottleWarning {
                    side,
                    bit: bit.to_string(),
                    samples,
                });
            }
        }
    }

    Ok(Comparison {
        a: summary_a,
        b: summary_b,
        ratio,
        wide_spread,
        unproven: opt.speed_only,
        quality_changed,
        throttle_warnings,
    })
}

/// The cell id in a job name, `<cell>-<arm>-s<pair>-t<attempt>`.
pub fn cell_of(job_name: &str) -> Option<&str> {
    job_name.rsplitn(4, '-').nth(3)
}

/// Arm A's finished row of the same cell, run and pair, measured by the same tool on the same
/// model, so its perplexity can be set against `b`'s.
pub fn baseline_of<'a>(b: &Row, rows: &'a [Row]) -> Option<&'a Row> {
    let cell = cell_of(&b.job_name)?;
    rows.iter().find(|a| {
        a.task == Task::Quality
            && a.arm == ArmLabel::A
            && a.status == Status::Ok
            && a.run_id == b.run_id
            && a.pair_id == b.pair_id
            && a.tier == b.tier
            && a.runtime == b.runtime
            && a.model_sha256 == b.model_sha256
            && cell_of(&a.job_name) == Some(cell)
    })
}

/// The owner's bar (2026-12-08), by arm. A is the unmodified route (first arm of a two-arm
/// cell); both arms' mean KL is against the same base logits, a full-precision reference:
/// - A, T1: a finite mean KL under `kl_baseline_max`, a sanity cap. The unmodified route is itself about 1.7e-5 from the
///   reference, and `ppl_ref` is not the base run's perplexity (llama-perplexity recomputes
///   it from the saved logits), so there is nothing else to hold A to. T2 keeps `tier_verdict`.
/// - B: perplexity against A's own perplexity, and for T1 a mean KL at most `kl_delta_max`
///   above A's.
/// - A single arm has nothing to be set against: `tier_verdict`, a record only.
pub fn quality_verdict(row: &Row, rows: &[Row], lim: &Limits) -> Verdict {
    if row.verdict == Some(Verdict::ReportOnly) || !matches!(row.tier, Tier::T1 | Tier::T2) {
        return tier_verdict(row, lim);
    }
    let passed = match row.arm {
        ArmLabel::A if row.tier == Tier::T1 => finite_at_most(row.kl_mean, lim.kl_baseline_max),
        ArmLabel::A | ArmLabel::Single => return tier_verdict(row, lim),
        ArmLabel::B => baseline_of(row, rows).is_some_and(|a| {
            ppl_within(row.ppl, a.ppl, lim.ppl_delta_max)
                && (row.tier == Tier::T2 || kl_within(row.kl_mean, a.kl_mean, lim.kl_delta_max))
        }),
    };
    pass_if(passed)
}

fn kl_within(kl: Option<f64>, kl_a: Option<f64>, max_delta: f64) -> bool {
    match (kl, kl_a) {
        (Some(kl), Some(kl_a)) if kl.is_finite() && kl_a.is_finite() => kl - kl_a <= max_delta,
        _ => false,
    }
}

/// Stored rows with every quality verdict worked out again from the rows themselves.
pub fn rejudge(rows: &[Row], lim: &Limits) -> Vec<Row> {
    rows.iter()
        .map(|row| {
            let mut out = row.clone();
            let judged = matches!(row.tier, Tier::T1 | Tier::T2);
            if row.task == Task::Quality && row.status == Status::Ok && judged {
                out.verdict = Some(quality_verdict(row, rows, lim));
            }
            out
        })
        .collect()
}

fn pass_if(passed: bool) -> Verdict {
    if passed {
        Verdict::Pass
    } else {
        Verdict::Fail
    }
}

pub fn tier_verdict(row: &Row, lim: &Limits) -> Verdict {
    if row.verdict == Some(Verdict::ReportOnly) {
        return Verdict::ReportOnly;
    }
    let kl_ok = finite_at_most(row.kl_mean, lim.kl_mean_max);
    let ppl_ok = ppl_within(row.ppl, row.ppl_ref, lim.ppl_delta_max);
    let passed = match row.tier {
        Tier::T0 => row.tokens_equal == Some(true) && row.logits_equal != Some(false),
        Tier::T1 => kl_ok && ppl_ok,
        Tier::T2 => ppl_ok,
        Tier::None => false,
    };
    pass_if(passed)
}

fn finite_at_most(value: Option<f64>, max: f64) -> bool {
    value.is_some_and(|v| v.is_finite() && v <= max)
}

fn ppl_within(ppl: Option<f64>, ppl_ref: Option<f64>, max_delta: f64) -> bool {
    match (ppl, ppl_ref) {
        (Some(ppl), Some(ppl_ref)) if ppl.is_finite() && ppl_ref.is_finite() => {
            (ppl - ppl_ref).abs() <= max_delta
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{compare, quality_verdict, rejudge, tier_verdict};
    use crate::types::{
        ArmLabel, ClockStat, CompareOptions, Limits, Refusal, Row, Status, Task, Tier, Verdict,
    };
    use std::collections::BTreeMap;

    fn clock(mhz: f64) -> ClockStat {
        ClockStat {
            min: mhz,
            median: mhz,
            max: mhz,
            mode_share: 1.0,
        }
    }

    fn base_row() -> Row {
        Row {
            schema: 1,
            run_id: "speed-1".to_string(),
            job_name: "job-1".to_string(),
            lock_slot: "slot-1".to_string(),
            start_utc: "2026-01-01T00:00:00Z".to_string(),
            end_utc: "2026-01-01T00:00:10Z".to_string(),
            arm: ArmLabel::A,
            pair_id: 0,
            start_index: 0,
            starts_planned: 3,
            runtime: "llama.cpp".to_string(),
            runtime_version: "b1".to_string(),
            build_sha: "abc".to_string(),
            diff_sha256: "clean".to_string(),
            patch_id: None,
            settings: BTreeMap::new(),
            model_file: "model.gguf".to_string(),
            model_sha256: "sha".to_string(),
            model_variant: "Q4".to_string(),
            tool_model_type: None,
            task: Task::Decode,
            prompt_len: Some(512),
            streams: Some(1),
            depth: Some(0),
            gen_len: Some(128),
            reps_s: Vec::new(),
            warmups: Some(0),
            tok_s: Some(100.0),
            decode_method: None,
            tier: Tier::T0,
            quality_ref: Some("quality-1".to_string()),
            quality_cell: None,
            verdict: None,
            ppl: None,
            ppl_ref: None,
            kl_mean: None,
            kl_max: None,
            kl_p99: None,
            same_top_pct: None,
            tokens_equal: Some(true),
            logits_equal: Some(true),
            profile: "p1".to_string(),
            power_cap_w: 200,
            perf_level: "high".to_string(),
            tune_core_offset_mhz: 0,
            tune_volt_offset_mv: 0,
            tune_mem_max_mhz: 0,
            window_kind: None,
            window_samples: None,
            mem_clock_mhz: Some(clock(1000.0)),
            core_clock_mhz: Some(clock(2000.0)),
            throttle_bits: BTreeMap::new(),
            power_w_median: None,
            hot_c_max: None,
            mem_c_max: None,
            thermal_stop: false,
            guard_lost: false,
            guard_confirmed: true,
            reset_count_before: 0,
            reset_count_after: 0,
            vram_used_before_mib: 0,
            vram_used_after_mib: 0,
            host_avail_gb: 32,
            exit: 0,
            status: Status::Ok,
            invalid_reasons: Vec::new(),
            nan_seen: false,
        }
    }

    fn rows(values: &[f64]) -> Vec<Row> {
        values
            .iter()
            .map(|value| {
                let mut row = base_row();
                row.tok_s = Some(*value);
                row
            })
            .collect()
    }

    fn quality_row() -> Row {
        let mut row = base_row();
        row.task = Task::Quality;
        row.run_id = "quality-1".to_string();
        row.verdict = Some(Verdict::Pass);
        row
    }

    fn options() -> CompareOptions {
        CompareOptions {
            min_ok: 3,
            speed_only: false,
            allow_report_only: false,
            watch_bits: Vec::new(),
        }
    }

    #[test]
    fn invalid_rows_are_not_counted() {
        let mut a = rows(&[100.0, 101.0, 900.0]);
        a[2].status = Status::Invalid;
        let b = rows(&[100.0, 101.0, 102.0]);
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        match err {
            Refusal::TooFewOk { side, ok, need } => {
                assert_eq!(side, ArmLabel::A);
                assert_eq!(ok, 2);
                assert_eq!(need, 3);
            }
            other => panic!("expected TooFewOk, got {other:?}"),
        }
    }

    #[test]
    fn too_few_ok_on_b_names_b() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let b = rows(&[100.0, 101.0]);
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        match err {
            Refusal::TooFewOk { side, ok, need } => {
                assert_eq!(side, ArmLabel::B);
                assert_eq!(ok, 2);
                assert_eq!(need, 3);
            }
            other => panic!("expected TooFewOk, got {other:?}"),
        }
    }

    #[test]
    fn profile_differs_is_refused() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let mut b = rows(&[100.0, 100.0, 100.0]);
        b[1].profile = "p2".to_string();
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        assert_eq!(err, Refusal::ProfileDiffers);
    }

    #[test]
    fn model_differs_is_refused() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let mut b = rows(&[100.0, 100.0, 100.0]);
        b[0].model_sha256 = "other".to_string();
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        assert_eq!(err, Refusal::ModelDiffers);
    }

    #[test]
    fn one_clock_row_far_off_is_refused() {
        let mut a = rows(&[100.0, 100.0, 100.0]);
        a[1].mem_clock_mhz = Some(clock(1150.0));
        let b = rows(&[100.0, 100.0, 100.0]);
        // The two sides' own clock values still agree; the per-row test must catch this.
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        assert_eq!(err, Refusal::MemClockDiffers);
    }

    #[test]
    fn clock_rows_20_apart_pass() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let mut b = rows(&[100.0, 100.0, 100.0]);
        for row in &mut b {
            row.mem_clock_mhz = Some(clock(1020.0));
        }
        let cmp = compare(&a, &b, &[quality_row()], &options()).unwrap();
        assert_eq!(cmp.a.n, 3);
    }

    #[test]
    fn clock_rows_21_apart_are_refused() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let mut b = rows(&[100.0, 100.0, 100.0]);
        b[0].mem_clock_mhz = Some(clock(1021.0));
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        assert_eq!(err, Refusal::MemClockDiffers);
    }

    #[test]
    fn quality_ref_missing_is_refused() {
        let mut a = rows(&[100.0, 100.0, 100.0]);
        for row in &mut a {
            row.quality_ref = None;
        }
        let b = rows(&[100.0, 100.0, 100.0]);
        let err = compare(&a, &b, &[quality_row()], &options()).unwrap_err();
        match err {
            Refusal::QualityMissing { side } => assert_eq!(side, ArmLabel::A),
            other => panic!("expected QualityMissing, got {other:?}"),
        }
    }

    #[test]
    fn quality_settings_mismatch_names_settings() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let b = rows(&[100.0, 100.0, 100.0]);
        let mut q = quality_row();
        q.settings.insert("mode".to_string(), "fast".to_string());
        let err = compare(&a, &b, &[q], &options()).unwrap_err();
        match err {
            Refusal::QualityMismatch { side, field } => {
                assert_eq!(side, ArmLabel::A);
                assert_eq!(field, "settings");
            }
            other => panic!("expected QualityMismatch, got {other:?}"),
        }
    }

    #[test]
    fn one_failing_covering_row_is_not_passed() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let b = rows(&[100.0, 100.0, 100.0]);
        let mut failed = quality_row();
        failed.verdict = Some(Verdict::Fail);
        let passing = quality_row();
        let err = compare(&a, &b, &[failed, passing], &options()).unwrap_err();
        match err {
            Refusal::QualityNotPassed { side } => assert_eq!(side, ArmLabel::A),
            other => panic!("expected QualityNotPassed, got {other:?}"),
        }
    }

    #[test]
    fn a_quality_attempt_that_never_started_does_not_count() {
        let mut a = rows(&[100.0, 100.0, 100.0]);
        let mut b = rows(&[110.0, 110.0, 110.0]);
        for row in a.iter_mut().chain(b.iter_mut()) {
            row.quality_ref = Some("quality-1".to_string());
        }
        let mut not_run = quality_row();
        not_run.status = Status::NotRun;
        not_run.verdict = None;
        let retried = [not_run.clone(), quality_row()];
        assert!(compare(&a, &b, &retried, &options()).is_ok());
        assert_eq!(
            compare(&a, &b, &[not_run], &options()),
            Err(Refusal::QualityMissing { side: ArmLabel::A })
        );
        let mut failed = quality_row();
        failed.status = Status::Failed;
        assert_eq!(
            compare(&a, &b, &[failed, quality_row()], &options()),
            Err(Refusal::QualityNotPassed { side: ArmLabel::A })
        );
    }

    #[test]
    fn report_only_quality_needs_the_flag() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let b = rows(&[100.0, 100.0, 100.0]);
        let mut candidate = quality_row();
        candidate.verdict = Some(Verdict::ReportOnly);
        let err = compare(&a, &b, &[candidate], &options()).unwrap_err();
        match err {
            Refusal::QualityReportOnly { side } => assert_eq!(side, ArmLabel::A),
            other => panic!("expected QualityReportOnly, got {other:?}"),
        }
    }

    #[test]
    fn report_only_quality_is_accepted_with_the_flag() {
        let a = rows(&[100.0, 100.0, 100.0]);
        let b = rows(&[100.0, 100.0, 100.0]);
        let mut candidate = quality_row();
        candidate.verdict = Some(Verdict::ReportOnly);
        let mut opt = options();
        opt.allow_report_only = true;
        let cmp = compare(&a, &b, &[candidate], &opt).unwrap();
        assert!(cmp.quality_changed);
        assert!(!cmp.unproven);
    }

    #[test]
    fn speed_only_skips_quality_and_marks_unproven() {
        let mut a = rows(&[100.0, 100.0, 100.0]);
        let mut b = rows(&[100.0, 100.0, 100.0]);
        for row in a.iter_mut().chain(b.iter_mut()) {
            row.quality_ref = None;
        }
        let mut opt = options();
        opt.speed_only = true;
        let cmp = compare(&a, &b, &[], &opt).unwrap();
        assert!(cmp.unproven);
        assert!(!cmp.quality_changed);
    }

    #[test]
    fn spread_at_the_limit_still_reports_a_ratio() {
        let a = rows(&[95.0, 100.0, 105.0]);
        let b = rows(&[95.0, 100.0, 105.0]);
        let cmp = compare(&a, &b, &[quality_row()], &options()).unwrap();
        assert!(cmp.wide_spread.is_empty());
        assert_eq!(cmp.ratio, Some(1.0));
    }

    #[test]
    fn wide_spread_suppresses_the_ratio() {
        let a = rows(&[94.0, 100.0, 105.0]);
        let b = rows(&[100.0, 100.0, 100.0]);
        let cmp = compare(&a, &b, &[quality_row()], &options()).unwrap();
        assert_eq!(cmp.wide_spread, vec![ArmLabel::A]);
        assert_eq!(cmp.ratio, None);
    }

    #[test]
    fn throttle_warnings_cover_watched_bits_per_side() {
        let mut a = rows(&[100.0, 100.0, 100.0, 100.0]);
        a[3].status = Status::Failed;
        a[3].throttle_bits.insert("sclk".to_string(), 7);
        a[0].throttle_bits.insert("sclk".to_string(), 2);
        a[1].throttle_bits.insert("sclk".to_string(), 2);
        a[1].throttle_bits.insert("mclk".to_string(), 1);
        a[2].throttle_bits.insert("vdd".to_string(), 9);
        let mut b = rows(&[100.0, 100.0, 100.0]);
        b[2].throttle_bits.insert("sclk".to_string(), 1);
        let mut opt = options();
        opt.watch_bits = vec!["sclk".to_string(), "mclk".to_string()];
        let cmp = compare(&a, &b, &[quality_row()], &opt).unwrap();
        let seen: Vec<(ArmLabel, &str, u32)> = cmp
            .throttle_warnings
            .iter()
            .map(|warning| (warning.side, warning.bit.as_str(), warning.samples))
            .collect();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0], (ArmLabel::A, "sclk", 4));
        assert_eq!(seen[1], (ArmLabel::A, "mclk", 1));
        assert_eq!(seen[2], (ArmLabel::B, "sclk", 1));
    }

    fn limits() -> Limits {
        Limits {
            kl_mean_max: 0.25,
            kl_delta_max: 0.25,
            kl_baseline_max: 0.25,
            ppl_delta_max: 0.5,
        }
    }

    #[test]
    fn t0_needs_equal_tokens() {
        let mut row = base_row();
        row.tier = Tier::T0;
        row.tokens_equal = None;
        row.logits_equal = Some(true);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn t0_fails_when_logits_differ() {
        let mut row = base_row();
        row.tier = Tier::T0;
        row.tokens_equal = Some(true);
        row.logits_equal = Some(false);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn t0_passes_with_unset_logits() {
        let mut row = base_row();
        row.tier = Tier::T0;
        row.tokens_equal = Some(true);
        row.logits_equal = None;
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Pass);
    }

    #[test]
    fn t1_limits_are_inclusive() {
        let mut row = base_row();
        row.tier = Tier::T1;
        row.kl_mean = Some(0.25);
        row.ppl = Some(10.0);
        row.ppl_ref = Some(10.5);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Pass);

        row.kl_mean = Some(0.5);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn t1_ppl_delta_holds_in_both_directions() {
        let mut row = base_row();
        row.tier = Tier::T1;
        row.kl_mean = Some(0.0);
        row.ppl = Some(9.5);
        row.ppl_ref = Some(10.0);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Pass);

        row.ppl = Some(10.5);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Pass);

        row.ppl = Some(10.75);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);

        row.ppl = Some(9.25);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn t2_ignores_kl_mean() {
        let mut row = base_row();
        row.tier = Tier::T2;
        row.kl_mean = None;
        row.ppl = Some(10.0);
        row.ppl_ref = Some(10.5);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Pass);

        row.ppl_ref = Some(11.0);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn t1_with_missing_values_fails() {
        let mut row = base_row();
        row.tier = Tier::T1;
        row.kl_mean = Some(0.0);
        row.ppl = Some(10.0);
        row.ppl_ref = None;
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn no_tier_fails() {
        let mut row = base_row();
        row.tier = Tier::None;
        row.tokens_equal = Some(true);
        assert_eq!(tier_verdict(&row, &limits()), Verdict::Fail);
    }

    #[test]
    fn report_only_verdict_is_kept() {
        let mut row = base_row();
        row.tier = Tier::T0;
        row.verdict = Some(Verdict::ReportOnly);
        row.tokens_equal = None;
        assert_eq!(tier_verdict(&row, &limits()), Verdict::ReportOnly);
    }

    const BAR: Limits = Limits {
        kl_mean_max: 1e-5,
        kl_delta_max: 1.5e-5,
        kl_baseline_max: 1e-3,
        ppl_delta_max: 0.003,
    };

    /// A T1 quality row of cell `q`; `ppl_ref` is the recomputed "PPL(base)" of the real run.
    fn arm_row(arm: ArmLabel, ppl: f64, kl: f64) -> Row {
        let tag = match arm {
            ArmLabel::A => "A",
            ArmLabel::B => "B",
            ArmLabel::Single => "single",
        };
        let mut row = quality_row();
        row.arm = arm;
        row.job_name = format!("q-{tag}-s0-t0");
        row.tier = Tier::T1;
        row.ppl = Some(ppl);
        row.ppl_ref = Some(10.507399);
        row.kl_mean = Some(kl);
        row.verdict = Some(Verdict::Fail);
        row
    }

    fn verdicts(rows: &[Row]) -> Vec<Option<Verdict>> {
        rejudge(rows, &BAR).iter().map(|r| r.verdict).collect()
    }

    #[test]
    fn arm_a_needs_only_a_finite_kl() {
        // Against a full-precision reference the unmodified route itself is about 1.7e-5 away.
        for kl in [0.0, 0.000017] {
            let a = arm_row(ArmLabel::A, 10.511639, kl);
            assert_eq!(verdicts(&[a]), [Some(Verdict::Pass)], "kl {kl}");
        }
        let broken = arm_row(ArmLabel::A, 10.511639, f64::NAN);
        assert_eq!(verdicts(&[broken]), [Some(Verdict::Fail)]);
        // a bug shared by both arms: B matches A, so only A's cap can catch it
        let shared_bug_a = arm_row(ArmLabel::A, 10.511639, 0.05);
        let shared_bug_b = arm_row(ArmLabel::B, 10.511639, 0.05);
        assert_eq!(
            verdicts(&[shared_bug_a, shared_bug_b]),
            [Some(Verdict::Fail), Some(Verdict::Pass)]
        );
    }

    #[test]
    fn arm_b_kl_is_set_against_arm_a_kl() {
        let a = arm_row(ArmLabel::A, 10.511639, 0.000017);
        let close = arm_row(ArmLabel::B, 10.511639, 0.000019);
        assert_eq!(verdicts(&[a.clone(), close])[1], Some(Verdict::Pass));
        let closer_than_a = arm_row(ArmLabel::B, 10.511639, 0.000010);
        assert_eq!(
            verdicts(&[a.clone(), closer_than_a])[1],
            Some(Verdict::Pass)
        );
        let far = arm_row(ArmLabel::B, 10.511639, 0.000033);
        assert_eq!(verdicts(&[a.clone(), far])[1], Some(Verdict::Fail));
        let nan = arm_row(ArmLabel::B, 10.511639, f64::NAN);
        assert_eq!(verdicts(&[a, nan])[1], Some(Verdict::Fail));
        let broken_a = arm_row(ArmLabel::A, 10.511639, f64::NAN);
        let b = arm_row(ArmLabel::B, 10.511639, 0.000010);
        assert_eq!(verdicts(&[broken_a, b])[1], Some(Verdict::Fail));
    }

    #[test]
    fn arm_b_perplexity_is_set_against_arm_a_not_ppl_ref() {
        let a = arm_row(ArmLabel::A, 10.511639, 0.0);
        // 0.0028 from A, 0.0015 from ppl_ref.
        let near = arm_row(ArmLabel::B, 10.508854, 0.000009);
        assert_eq!(verdicts(&[near, a.clone()])[0], Some(Verdict::Pass));
        // 0.0040 from A, 0.0002 from ppl_ref.
        let far = arm_row(ArmLabel::B, 10.5076, 0.0);
        assert_eq!(verdicts(&[a.clone(), far])[1], Some(Verdict::Fail));
        // 0.0035 above A: the limit holds on both sides.
        let above = arm_row(ArmLabel::B, 10.515139, 0.0);
        assert_eq!(verdicts(&[a, above])[1], Some(Verdict::Fail));
    }

    #[test]
    fn arm_b_still_needs_its_kl() {
        let a = arm_row(ArmLabel::A, 10.511639, 0.0);
        let within = arm_row(ArmLabel::B, 10.511639, 0.000014);
        assert_eq!(verdicts(&[a.clone(), within])[1], Some(Verdict::Pass));
        let over = arm_row(ArmLabel::B, 10.511639, 0.000016);
        assert_eq!(verdicts(&[a, over])[1], Some(Verdict::Fail));
    }

    #[test]
    fn arm_b_without_a_usable_arm_a_fails() {
        let a = arm_row(ArmLabel::A, 10.511639, 0.0);
        let b = arm_row(ArmLabel::B, 10.511639, 0.0);
        assert_eq!(
            quality_verdict(&b, std::slice::from_ref(&a), &BAR),
            Verdict::Pass
        );
        assert_eq!(quality_verdict(&b, &[], &BAR), Verdict::Fail);
        let changes: [fn(&mut Row); 7] = [
            |r| r.status = Status::Failed,
            |r| r.run_id = "other-run".to_string(),
            |r| r.job_name = "q-ub2048-A-s0-t0".to_string(),
            |r| r.pair_id = 1,
            |r| r.tier = Tier::T2,
            |r| r.runtime = "vllm".to_string(),
            |r| r.model_sha256 = "other".to_string(),
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut other = a.clone();
            change(&mut other);
            let got = quality_verdict(&b, &[other], &BAR);
            assert_eq!(got, Verdict::Fail, "change {i}");
        }
    }

    #[test]
    fn t2_arm_b_is_set_against_arm_a_and_arm_a_keeps_the_reference() {
        let mut a = arm_row(ArmLabel::A, 10.511639, 0.0);
        let mut b = arm_row(ArmLabel::B, 10.511639, 0.5);
        for row in [&mut a, &mut b] {
            row.tier = Tier::T2;
        }
        // Both are 0.0042 from ppl_ref and equal to each other.
        assert_eq!(
            verdicts(&[a, b]),
            [Some(Verdict::Fail), Some(Verdict::Pass)]
        );
    }

    #[test]
    fn a_single_arm_keeps_the_reference_comparison() {
        let same_as_ref = arm_row(ArmLabel::Single, 10.507399, 0.0);
        assert_eq!(verdicts(&[same_as_ref]), [Some(Verdict::Pass)]);
        let off = arm_row(ArmLabel::Single, 10.511639, 0.0);
        assert_eq!(verdicts(&[off]), [Some(Verdict::Fail)]);
    }

    #[test]
    fn rejudge_leaves_report_only_unfinished_and_t0_rows_alone() {
        let mut report = arm_row(ArmLabel::A, 10.511639, 0.0);
        report.verdict = Some(Verdict::ReportOnly);
        let mut failed = arm_row(ArmLabel::A, 10.511639, 0.0);
        failed.status = Status::Failed;
        let mut t0 = arm_row(ArmLabel::A, 10.511639, 0.0);
        t0.tier = Tier::T0;
        assert_eq!(
            verdicts(&[report, failed, t0]),
            [
                Some(Verdict::ReportOnly),
                Some(Verdict::Fail),
                Some(Verdict::Fail)
            ]
        );
    }

    #[test]
    fn a_stored_pending_or_failed_pair_covers_speed_rows_after_rejudge() {
        let mut speed_a = rows(&[100.0, 100.0, 100.0]);
        let mut speed_b = rows(&[110.0, 110.0, 110.0]);
        for row in speed_a.iter_mut().chain(speed_b.iter_mut()) {
            row.quality_ref = Some("quality-1".to_string());
        }
        for row in &mut speed_b {
            row.arm = ArmLabel::B;
            row.settings.insert("env.R".to_string(), "b".to_string());
        }
        let qa = arm_row(ArmLabel::A, 10.511639, 0.0);
        let mut qb = arm_row(ArmLabel::B, 10.508854, 0.000009);
        qb.settings.insert("env.R".to_string(), "b".to_string());
        qb.verdict = Some(Verdict::Pending);
        let stored = [qa, qb];
        assert_eq!(
            compare(&speed_a, &speed_b, &stored, &options()),
            Err(Refusal::QualityNotPassed { side: ArmLabel::A })
        );
        let judged = rejudge(&stored, &BAR);
        assert!(compare(&speed_a, &speed_b, &judged, &options()).is_ok());
    }

    fn speed_sides(quality_cell: Option<&str>) -> (Vec<Row>, Vec<Row>) {
        let mut a = rows(&[100.0, 100.0, 100.0]);
        for row in &mut a {
            row.quality_cell = quality_cell.map(str::to_string);
        }
        let mut b = a.clone();
        for row in &mut b {
            row.arm = ArmLabel::B;
        }
        (a, b)
    }

    fn cell_row(cell: &str, verdict: Verdict) -> Row {
        let mut row = quality_row();
        row.job_name = format!("{cell}-A-s0-t0");
        row.verdict = Some(verdict);
        row
    }

    #[test]
    fn a_single_arm_record_never_covers_or_refuses_a_speed_row() {
        let (a, b) = speed_sides(None);
        let mut record = cell_row("q-solo", Verdict::Fail);
        record.arm = ArmLabel::Single;
        let good = cell_row("q", Verdict::Pass);
        assert!(compare(&a, &b, &[good, record.clone()], &options()).is_ok());
        record.verdict = Some(Verdict::Pass);
        assert_eq!(
            compare(&a, &b, &[record], &options()),
            Err(Refusal::QualityMissing { side: ArmLabel::A })
        );
    }

    #[test]
    fn a_speed_row_that_names_its_quality_cell_is_judged_by_that_cell_only() {
        let (a, b) = speed_sides(Some("q"));
        let other = cell_row("q-f32", Verdict::Fail);
        let named = cell_row("q", Verdict::Pass);
        assert!(compare(&a, &b, &[other.clone(), named], &options()).is_ok());
        assert_eq!(
            compare(
                &a,
                &b,
                &[
                    cell_row("q", Verdict::Fail),
                    cell_row("q-f32", Verdict::Pass)
                ],
                &options()
            ),
            Err(Refusal::QualityNotPassed { side: ArmLabel::A })
        );
        assert_eq!(
            compare(&a, &b, &[cell_row("q-f32", Verdict::Pass)], &options()),
            Err(Refusal::QualityMissing { side: ArmLabel::A })
        );
    }

    #[test]
    fn a_stored_row_without_quality_cell_is_covered_by_every_matching_cell() {
        let mut stored = serde_json::to_value(base_row()).unwrap();
        stored
            .as_object_mut()
            .unwrap()
            .remove("quality_cell")
            .unwrap();
        let old: Row = serde_json::from_value(stored).unwrap();
        assert_eq!(old.quality_cell, None);
        let (a, b) = speed_sides(None);
        let both = [
            cell_row("q", Verdict::Pass),
            cell_row("q-f32", Verdict::Fail),
        ];
        assert!(compare(&a, &b, &both[..1], &options()).is_ok());
        assert_eq!(
            compare(&a, &b, &both, &options()),
            Err(Refusal::QualityNotPassed { side: ArmLabel::A })
        );
    }
}
