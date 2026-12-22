use std::collections::BTreeMap;

use crate::stats;
use crate::types::{
    ClockStat, Columns, InvalidReason, Sample, Window, WindowSummary, MODE_BUCKET_MHZ,
};

/// Blank and `#` lines are skipped and the first other line is the header. A last data line
/// without its newline is an interrupted write and is dropped.
pub fn load(csv: &str, c: &Columns) -> Result<Vec<Sample>, String> {
    let mut columns: Option<(usize, ColumnIndex)> = None;
    let mut out = Vec::new();
    for raw in csv.split_inclusive('\n') {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        let Some((width, index)) = &columns else {
            columns = Some((cells.len(), ColumnIndex::new(&cells, c)?));
            continue;
        };
        if !raw.ends_with('\n') {
            break;
        }
        if cells.len() != *width {
            return Err(format!(
                "column count mismatch: expected {width}, got {}",
                cells.len()
            ));
        }
        out.push(parse_sample(&cells, index)?);
    }
    if columns.is_none() {
        return Err("missing header".to_string());
    }
    Ok(out)
}

pub fn summarize(
    s: &[Sample],
    w: &Window,
    names: &dyn Fn(u32) -> Option<&'static str>,
    min_samples: usize,
    min_mode_share: f64,
) -> WindowSummary {
    let selected: Vec<&Sample> = s.iter().filter(|sample| in_window(sample, w)).collect();
    let samples = selected.len() as u32;

    let mem_values: Vec<u32> = selected.iter().filter_map(|s| s.mem_clock).collect();
    let core_values: Vec<u32> = selected.iter().filter_map(|s| s.core_clock).collect();
    let power_values: Vec<f64> = selected.iter().filter_map(|s| s.power).collect();

    let mem_clock = clock_stat(&mem_values);
    let core_clock = clock_stat(&core_values);

    let mut limit_counts: BTreeMap<String, u32> = BTreeMap::new();
    for sample in &selected {
        if let Some(bits) = sample.limit_a {
            let name = |i| names(i).map_or_else(|| format!("a{i}"), str::to_string);
            count_bits(bits, name, &mut limit_counts);
        }
        if let Some(bits) = sample.limit_b {
            count_bits(bits, |i| format!("b{i}"), &mut limit_counts);
        }
    }

    let mut flags = Vec::new();
    if mem_clock.is_some_and(|c| c.mode_share < min_mode_share) {
        flags.push(InvalidReason::MemClockMixed);
    }
    if mem_values.len() < min_samples {
        flags.push(InvalidReason::TooFewSamples);
    }
    flags.sort();

    WindowSummary {
        samples,
        mem_clock,
        core_clock,
        limit_counts,
        power_median: stats::median(&power_values),
        hot_max: selected.iter().filter_map(|s| s.hot).reduce(f64::max),
        memt_max: selected.iter().filter_map(|s| s.memt).reduce(f64::max),
        flags,
    }
}

struct ColumnIndex {
    mono_ns: usize,
    mem_clock: usize,
    core_clock: usize,
    limit_a: usize,
    limit_b: usize,
    power: usize,
    hot: usize,
    memt: usize,
    busy: usize,
}

impl ColumnIndex {
    fn new(header: &[&str], c: &Columns) -> Result<Self, String> {
        let find = |name: &str| -> Result<usize, String> {
            header
                .iter()
                .position(|h| *h == name)
                .ok_or_else(|| format!("missing column: {name}"))
        };
        Ok(Self {
            mono_ns: find(&c.mono_ns)?,
            mem_clock: find(&c.mem_clock)?,
            core_clock: find(&c.core_clock)?,
            limit_a: find(&c.limit_a)?,
            limit_b: find(&c.limit_b)?,
            power: find(&c.power)?,
            hot: find(&c.hot)?,
            memt: find(&c.memt)?,
            busy: find(&c.busy)?,
        })
    }
}

fn parse_sample(cells: &[&str], idx: &ColumnIndex) -> Result<Sample, String> {
    Ok(Sample {
        mono_ns: cells[idx.mono_ns]
            .parse()
            .map_err(|_| format!("mono_ns: invalid integer '{}'", cells[idx.mono_ns]))?,
        mem_clock: parse_opt_u32(cells[idx.mem_clock], "mem_clock")?,
        core_clock: parse_opt_u32(cells[idx.core_clock], "core_clock")?,
        limit_a: parse_opt_hex(cells[idx.limit_a], "limit_a")?,
        limit_b: parse_opt_hex(cells[idx.limit_b], "limit_b")?,
        power: parse_opt_f64(cells[idx.power], "power")?,
        hot: parse_opt_f64(cells[idx.hot], "hot")?,
        memt: parse_opt_f64(cells[idx.memt], "memt")?,
        busy: parse_opt_f64(cells[idx.busy], "busy")?,
    })
}

/// Empty, negative (the sampler writes -1 for a failed read) and non-finite values are missing.
fn parse_opt_f64(s: &str, field: &str) -> Result<Option<f64>, String> {
    if s.is_empty() {
        return Ok(None);
    }
    let v: f64 = s
        .parse()
        .map_err(|_| format!("{field}: invalid number '{s}'"))?;
    Ok((v.is_finite() && !v.is_sign_negative()).then_some(v))
}

fn parse_opt_u32(s: &str, field: &str) -> Result<Option<u32>, String> {
    if parse_opt_f64(s, field)?.is_none() {
        return Ok(None);
    }
    s.parse()
        .map(Some)
        .map_err(|_| format!("{field}: invalid integer '{s}'"))
}

fn parse_opt_hex(s: &str, field: &str) -> Result<Option<u64>, String> {
    if s.is_empty() || (s.starts_with('-') && s.parse::<f64>().is_ok()) {
        return Ok(None);
    }
    s.strip_prefix("0x")
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
        .map(Some)
        .ok_or_else(|| format!("{field}: expected a 0x word, got '{s}'"))
}

fn in_window(sample: &Sample, w: &Window) -> bool {
    match w {
        Window::Marked(ranges) => ranges
            .iter()
            .any(|(start, end)| sample.mono_ns >= *start && sample.mono_ns <= *end),
    }
}

fn clock_stat(values: &[u32]) -> Option<ClockStat> {
    let v: Vec<f64> = values.iter().map(|&x| f64::from(x)).collect();
    let median = stats::median(&v)?;
    let near = v
        .iter()
        .filter(|&&x| (x - median).abs() <= MODE_BUCKET_MHZ)
        .count();
    Some(ClockStat {
        min: v.iter().copied().reduce(f64::min)?,
        median,
        max: v.iter().copied().reduce(f64::max)?,
        mode_share: near as f64 / v.len() as f64,
    })
}

fn count_bits(bits: u64, name: impl Fn(u32) -> String, out: &mut BTreeMap<String, u32>) {
    for i in (0..u64::BITS).filter(|i| bits & (1 << i) != 0) {
        *out.entry(name(i)).or_insert(0) += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{InvalidReason, MIN_MODE_SHARE};

    fn cols() -> Columns {
        Columns {
            mono_ns: "ts".to_string(),
            mem_clock: "mclk".to_string(),
            core_clock: "sclk".to_string(),
            limit_a: "limit_a".to_string(),
            limit_b: "limit_b".to_string(),
            power: "pwr".to_string(),
            hot: "hot".to_string(),
            memt: "memt".to_string(),
            busy: "busy".to_string(),
        }
    }

    fn no_names(_: u32) -> Option<&'static str> {
        None
    }

    fn sample(mono_ns: u64) -> Sample {
        Sample {
            mono_ns,
            mem_clock: None,
            core_clock: None,
            limit_a: None,
            limit_b: None,
            power: None,
            hot: None,
            memt: None,
            busy: None,
        }
    }

    fn clocked(mono_ns: u64, mem_clock: u32) -> Sample {
        Sample {
            mem_clock: Some(mem_clock),
            ..sample(mono_ns)
        }
    }

    #[test]
    fn samples_outside_window_are_ignored() {
        let full = |t, mem, core, power, hot, memt| Sample {
            core_clock: Some(core),
            power: Some(power),
            hot: Some(hot),
            memt: Some(memt),
            ..clocked(t, mem)
        };
        let samples = vec![
            full(100, 1000, 500, 50.0, 40.0, 30.0),
            full(200, 2000, 800, 90.0, 70.0, 60.0),
            full(300, 2000, 800, 91.0, 71.0, 61.0),
            full(400, 1000, 500, 55.0, 45.0, 35.0),
        ];
        let window = Window::Marked(vec![(200, 300)]);
        let summary = summarize(&samples, &window, &no_names, 1, 0.0);
        assert_eq!(summary.samples, 2);
        let mem = summary.mem_clock.expect("mem clock");
        assert_eq!((mem.min, mem.median, mem.max), (2000.0, 2000.0, 2000.0));
        assert_eq!(mem.mode_share, 1.0);
        let core = summary.core_clock.expect("core clock");
        assert_eq!((core.min, core.max), (800.0, 800.0));
        assert_eq!(summary.power_median, Some(90.5));
        assert_eq!(summary.hot_max, Some(71.0));
        assert_eq!(summary.memt_max, Some(61.0));
    }

    #[test]
    fn mixed_mem_clock_sets_flag() {
        let samples = vec![
            clocked(10, 1000),
            clocked(20, 1000),
            clocked(30, 2000),
            clocked(40, 2000),
        ];
        let window = Window::Marked(vec![(10, 40)]);
        let summary = summarize(&samples, &window, &no_names, 1, 0.95);
        let mem = summary.mem_clock.expect("mem clock");
        // The median lies halfway between the two clocks, so nothing is near it.
        assert_eq!(mem.mode_share, 0.0);
        assert!(summary.flags.contains(&InvalidReason::MemClockMixed));
    }

    #[test]
    fn too_few_samples_boundary() {
        let mut samples: Vec<Sample> = (1..=4).map(|t| clocked(t, 1000)).collect();
        let window = Window::Marked(vec![(1, 10)]);
        let four = summarize(&samples, &window, &no_names, 5, 0.95);
        assert_eq!(four.samples, 4);
        assert_eq!(four.flags, vec![InvalidReason::TooFewSamples]);

        samples.push(clocked(5, 1000));
        let five = summarize(&samples, &window, &no_names, 5, 0.95);
        assert_eq!(five.samples, 5);
        assert!(five.flags.is_empty());
    }

    #[test]
    fn load_and_summarize_rules() {
        let csv = concat!(
            "# comment\n",
            "\n",
            "ts,mclk,sclk,limit_a,limit_b,pwr,hot,memt,busy,other\n",
            "100,1000,500,0x5,0x2,50.0,40.0,30.0,10.0,ignored\n",
            "200,-1.0,,0x0,0x1,60.0,41.0,31.0,90.0,x\n",
            "300,1200,600,0x5,0x0,70.0,42.0,32.0,95.0,y\n",
            "400,1200,600,0x1,0x2,80.0,43.0,33.0,99.0,z\n",
            "999,9999,9999,0xff,0xff,1.0,1.0,1.0,99.0,truncated"
        );
        // The last line has no terminating newline, so it is skipped as an interrupted write.
        let loaded = load(csv, &cols()).expect("load");
        assert_eq!(loaded.len(), 4);

        assert_eq!(loaded[0].mem_clock, Some(1000));
        assert_eq!(loaded[1].mem_clock, None);
        assert_eq!(loaded[1].core_clock, None);
        assert_eq!(loaded[0].limit_a, Some(0x5));
        assert_eq!(loaded[0].limit_b, Some(0x2));

        let names = |bit: u32| -> Option<&'static str> {
            match bit {
                0 => Some("throttle"),
                2 => Some("power"),
                _ => None,
            }
        };

        let summary = summarize(
            &loaded,
            &Window::Marked(vec![(200, 400)]),
            &names,
            2,
            MIN_MODE_SHARE,
        );
        assert_eq!(summary.samples, 3);
        // mem_clock present values in the window are 1200,1200 => no mix, no too-few.
        let mem = summary.mem_clock.expect("mem clock");
        assert_eq!(mem.min, 1200.0);
        assert_eq!(mem.median, 1200.0);
        assert_eq!(mem.max, 1200.0);
        assert!(!summary.flags.contains(&InvalidReason::MemClockMixed));
        assert!(!summary.flags.contains(&InvalidReason::TooFewSamples));

        // limit_a bits: sample 200 has 0x0, sample 300 has 0x5 (bits 0 and 2), sample 400 has 0x1 (bit 0)
        assert_eq!(summary.limit_counts.get("throttle"), Some(&2));
        assert_eq!(summary.limit_counts.get("power"), Some(&1));
        // limit_b: sample 200 has 0x1 (bit 0), sample 300 has 0x0, sample 400 has 0x2 (bit 1)
        assert_eq!(summary.limit_counts.get("b0"), Some(&1));
        assert_eq!(summary.limit_counts.get("b1"), Some(&1));
    }

    #[test]
    fn missing_column_is_error() {
        let csv = "ts,mclk,sclk,limit_a,limit_b,pwr,hot,memt\n1,2,3,0x0,0x0,1,2,3\n";
        let err = load(csv, &cols()).unwrap_err();
        assert!(err.contains("missing column"));
        assert!(err.contains("busy"));
    }

    fn clock_of(values: &[u32]) -> (ClockStat, Vec<InvalidReason>) {
        let samples: Vec<Sample> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| clocked(i as u64, v))
            .collect();
        let all = Window::Marked(vec![(0, values.len() as u64)]);
        let sum = summarize(&samples, &all, &no_names, 1, MIN_MODE_SHARE);
        (sum.mem_clock.expect("mem clock"), sum.flags)
    }

    #[test]
    fn jitter_inside_the_bucket_is_one_clock() {
        let (c, flags) = clock_of(&[1257, 1258, 1258, 1258, 1259]);
        assert_eq!(c.mode_share, 1.0);
        assert!(flags.is_empty());
    }

    #[test]
    fn one_sample_at_another_clock_is_mixed() {
        let (c, flags) = clock_of(&[1258, 1258, 1258, 1258, 1408]);
        assert_eq!(c.mode_share, 0.8);
        assert_eq!(flags, vec![InvalidReason::MemClockMixed]);
    }

    #[test]
    fn the_bucket_edge_is_inclusive() {
        // Median 1000: 1005 and 995 are in, 1006 and 994 are out.
        assert_eq!(clock_of(&[995, 1000, 1000, 1000, 1005]).0.mode_share, 1.0);
        assert_eq!(clock_of(&[994, 1000, 1000, 1000, 1006]).0.mode_share, 0.6);
    }
}
