use crate::types::{CellSummary, Row, Status};

/// Percentile with linear interpolation between the two nearest ranks (type 7).
pub fn percentile(v: &[f64], p: f64) -> Option<f64> {
    if v.is_empty() || !(0.0..=100.0).contains(&p) {
        return None;
    }
    if v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut sorted = v.to_vec();
    sorted.sort_by(f64::total_cmp);
    let h = (sorted.len() - 1) as f64 * p / 100.0;
    let lower_rank = h.floor();
    let upper_rank = h.ceil();
    let lower = sorted[lower_rank as usize];
    let upper = sorted[upper_rank as usize];
    Some(lower + (h - lower_rank) * (upper - lower))
}

pub fn median(v: &[f64]) -> Option<f64> {
    percentile(v, 50.0)
}

/// Summarizes the usable speed rows; rows that are not ok or not positive are never counted.
pub fn summarize(rows: &[&Row]) -> Option<CellSummary> {
    let values: Vec<f64> = rows
        .iter()
        .filter(|row| row.status == Status::Ok)
        .filter_map(|row| row.tok_s)
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect();
    if values.is_empty() {
        return None;
    }
    let mid = median(&values)?;
    let p10 = percentile(&values, 10.0)?;
    let p90 = percentile(&values, 90.0)?;
    let min = values.iter().copied().reduce(f64::min)?;
    let max = values.iter().copied().reduce(f64::max)?;
    Some(CellSummary {
        n: values.len(),
        median: mid,
        p10,
        p90,
        min,
        max,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::{median, percentile, summarize};
    use crate::types::{ArmLabel, Row, Status, Task, Tier};
    use std::collections::BTreeMap;

    fn row(tok_s: Option<f64>, status: Status) -> Row {
        Row {
            schema: 1,
            run_id: "run-1".to_string(),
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
            tok_s,
            decode_method: None,
            tier: Tier::None,
            quality_ref: None,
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
            tune_mem_max_mhz: 0,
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
            guard_confirmed: true,
            reset_count_before: 0,
            reset_count_after: 0,
            vram_used_before_mib: 0,
            vram_used_after_mib: 0,
            host_avail_gb: 32,
            exit: 0,
            status,
            invalid_reasons: Vec::new(),
            nan_seen: false,
        }
    }

    #[test]
    fn median_and_percentiles_interpolate() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mid = median(&values).unwrap();
        assert!((mid - 3.0).abs() < 1e-12);
        let p10 = percentile(&values, 10.0).unwrap();
        assert!((p10 - 1.4).abs() < 1e-12);
        let p90 = percentile(&values, 90.0).unwrap();
        assert!((p90 - 4.6).abs() < 1e-12);
    }

    #[test]
    fn percentile_rejects_unusable_input() {
        assert!(percentile(&[], 50.0).is_none());
        assert!(percentile(&[1.0, f64::NAN], 50.0).is_none());
        assert!(percentile(&[1.0, f64::INFINITY], 50.0).is_none());
        assert!(percentile(&[1.0, 2.0], -0.5).is_none());
        assert!(percentile(&[1.0, 2.0], 100.5).is_none());
        assert!(percentile(&[1.0, 2.0], f64::NAN).is_none());
        assert_eq!(percentile(&[7.0], 37.0), Some(7.0));
        assert_eq!(percentile(&[1.0, 2.0], 0.0), Some(1.0));
        assert_eq!(percentile(&[1.0, 2.0], 100.0), Some(2.0));
    }

    #[test]
    fn summarize_skips_non_ok_rows_and_keeps_input_order() {
        let rows = [
            row(Some(100.0), Status::Ok),
            row(Some(1.0), Status::Failed),
            row(Some(300.0), Status::Ok),
            row(Some(200.0), Status::Ok),
        ];
        let refs: Vec<&Row> = rows.iter().collect();
        let summary = summarize(&refs).unwrap();
        assert_eq!(summary.n, 3);
        assert_eq!(summary.values, vec![100.0, 300.0, 200.0]);
        assert_eq!(summary.min, 100.0);
        assert_eq!(summary.max, 300.0);
        assert_eq!(summary.median, 200.0);
    }

    #[test]
    fn summarize_needs_a_usable_value() {
        let empty: Vec<&Row> = Vec::new();
        assert!(summarize(&empty).is_none());

        let rows = [
            row(Some(100.0), Status::Invalid),
            row(None, Status::Ok),
            row(Some(0.0), Status::Ok),
            row(Some(f64::NAN), Status::Ok),
        ];
        let refs: Vec<&Row> = rows.iter().collect();
        assert!(summarize(&refs).is_none());
    }
}
