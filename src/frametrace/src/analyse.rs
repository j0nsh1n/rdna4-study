use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use crate::percentile_nearest_rank;

pub const DEFAULT_PERIOD_NS: u64 = 2_777_778;

#[derive(Debug, Clone)]
pub struct AnalyseOptions {
    pub dir: PathBuf,
    pub from_ns: Option<u64>,
    pub to_ns: Option<u64>,
    pub period_ns: u64,
    pub csv: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct AnalyseOutcome {
    pub text: String,
    pub frames: usize,
    pub insufficient: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Screen {
    pub(crate) card: u32,
    pub(crate) connector: String,
    pub(crate) crtc_index: u32,
    pub(crate) crtc_id: u32,
}

pub(crate) fn parse_screen(text: &str) -> Result<Screen, String> {
    let mut card = None;
    let mut connector = None;
    let mut crtc_index = None;
    let mut crtc_id = None;
    for token in text.split_whitespace() {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        match key {
            "card" => card = value.parse().ok(),
            "connector" => connector = Some(value.to_string()),
            "crtc_index" => crtc_index = value.parse().ok(),
            "crtc_id" => crtc_id = value.parse().ok(),
            _ => {}
        }
    }
    Ok(Screen {
        card: card.ok_or("screen.txt has no card=...")?,
        connector: connector.ok_or("screen.txt has no connector=...")?,
        crtc_index: crtc_index.ok_or("screen.txt has no crtc_index=...")?,
        crtc_id: crtc_id.ok_or("screen.txt has no crtc_id=...")?,
    })
}

#[derive(Debug, Clone)]
struct Frame {
    time_ns: i64,
    seq: u32,
}

enum Parsed {
    Vblank {
        crtc: i64,
        seq: u32,
        time_ns: i64,
    },
    Refresh {
        crtc_index: i64,
        duration_ns: i64,
        trace_ns: Option<i64>,
    },
    AtomicCheck {
        crtc_id: i64,
        vrr_enabled: bool,
        async_flip: bool,
        trace_ns: Option<i64>,
    },
    CommitBegin {
        trace_ns: Option<i64>,
    },
    CommitFinish {
        trace_ns: Option<i64>,
    },
}

/// Recorded with `record --flip-events` for flipgap and `--flipq-event` for
/// flipq; analyse skips them.
pub(crate) const FLIP_EVENTS: [&str; 4] = [
    "dcn_optc_lock_unlock_state:",
    "amdgpu_dm_dc_pipe_state:",
    "fams2_flip:",
    "amdgpu_dm_flipq:",
];

const EVENTS: [&str; 5] = [
    "drm_vblank_event",
    "amdgpu_refresh_rate_track",
    "amdgpu_dm_crtc_atomic_check",
    "amdgpu_dm_atomic_commit_tail_begin",
    "amdgpu_dm_atomic_commit_tail_finish",
];

/// Extract the integer after `needle` (e.g. "seq=") up to the first
/// non-digit/sign character.
pub(crate) fn int_after(payload: &str, needle: &str) -> Option<i64> {
    let start = payload.find(needle)? + needle.len();
    let rest = &payload[start..];
    let mut end = 0;
    for (i, ch) in rest.char_indices() {
        if ch.is_ascii_digit() || (i == 0 && ch == '-') {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    rest[..end].parse::<i64>().ok()
}

fn bracket_duration(payload: &str) -> Option<i64> {
    let start = payload.find('(')? + 1;
    let rest = &payload[start..];
    let end = rest.find(')')?;
    rest[..end].trim().parse::<i64>().ok()
}

/// Trace timestamp before "<event>:" as nanoseconds, if it parses. The task
/// name may contain spaces and dashes, so take the last whitespace-separated
/// token before the event's colon.
pub(crate) fn trace_timestamp_ns(line: &str, event_at: usize) -> Option<i64> {
    let before = &line[..event_at];
    let before = before.trim_end().strip_suffix(':')?.trim_end();
    let token = before.rsplit(|c: char| c.is_whitespace()).next()?;
    let (sec, usec) = token.split_once('.')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(sec) || usec.len() != 6 || !digits(usec) {
        return None;
    }
    let sec: i64 = sec.parse().ok()?;
    let usec: i64 = usec.parse().ok()?;
    sec.checked_mul(1_000_000_000)
        .and_then(|s| s.checked_add(usec.checked_mul(1_000)?))
}

fn parse_line(line: &str) -> Option<Parsed> {
    let mut found: Option<(&str, usize)> = None;
    for event in EVENTS {
        if let Some(at) = line.find(&format!("{event}:")) {
            found = Some((event, at));
            break;
        }
    }
    let (event, at) = found?;
    let payload_start = at + event.len() + 1;
    let payload = line[payload_start..].trim_start();
    let trace_ns = trace_timestamp_ns(line, at);
    match event {
        "drm_vblank_event" => {
            let crtc = int_after(payload, "crtc=")?;
            let seq = int_after(payload, "seq=")?;
            let time_ns = int_after(payload, "time=")?;
            if seq < 0 || seq > i64::from(u32::MAX) || time_ns < 0 {
                return None;
            }
            Some(Parsed::Vblank {
                crtc,
                seq: seq as u32,
                time_ns,
            })
        }
        "amdgpu_refresh_rate_track" => Some(Parsed::Refresh {
            crtc_index: int_after(payload, "crtc_index=")?,
            duration_ns: bracket_duration(payload)?,
            trace_ns,
        }),
        "amdgpu_dm_crtc_atomic_check" => Some(Parsed::AtomicCheck {
            crtc_id: int_after(payload, "crtc_id=")?,
            vrr_enabled: int_after(payload, "vrr_enabled=")? != 0,
            async_flip: int_after(payload, "async_flip=")? != 0,
            trace_ns,
        }),
        "amdgpu_dm_atomic_commit_tail_begin" => Some(Parsed::CommitBegin { trace_ns }),
        _ => Some(Parsed::CommitFinish { trace_ns }),
    }
}

fn in_window(trace_ns: Option<i64>, from_ns: Option<u64>, to_ns: Option<u64>) -> bool {
    match trace_ns {
        None => from_ns.is_none() && to_ns.is_none(),
        Some(t) => {
            if t < 0 {
                return false;
            }
            let t = t as u64;
            from_ns.map_or(true, |f| t >= f) && to_ns.map_or(true, |to| t < to)
        }
    }
}

fn ms(ns: Option<i64>) -> String {
    match ns {
        Some(v) => format!("{:.3}", v as f64 / 1_000_000.0),
        None => "n/a".to_string(),
    }
}

fn share(count: usize, total: usize) -> String {
    if total == 0 {
        "n/a".to_string()
    } else {
        format!("{:.3}", count as f64 / total as f64)
    }
}

pub fn run_analyse(opts: &AnalyseOptions) -> Result<AnalyseOutcome, String> {
    if opts.period_ns == 0 {
        return Err("--period-ns must be above 0".to_string());
    }
    let screen_text = fs::read_to_string(opts.dir.join("screen.txt")).map_err(|e| {
        format!(
            "could not read {}: {e}",
            opts.dir.join("screen.txt").display()
        )
    })?;
    let screen = parse_screen(&screen_text)?;
    let trace_text = fs::read_to_string(opts.dir.join("trace.txt")).map_err(|e| {
        format!(
            "could not read {}: {e}",
            opts.dir.join("trace.txt").display()
        )
    })?;

    let mut frames: Vec<Frame> = Vec::new();
    let mut refresh_values: Vec<i64> = Vec::new();
    let mut atomic_count: usize = 0;
    let mut atomic_vrr: usize = 0;
    let mut atomic_async: usize = 0;
    let mut commit_begin: usize = 0;
    let mut commit_finish: usize = 0;
    let mut unparsed: usize = 0;

    for line in trace_text.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if FLIP_EVENTS.iter().any(|e| line.contains(e)) {
            continue;
        }
        match parse_line(line) {
            None => unparsed += 1,
            Some(Parsed::Vblank { crtc, seq, time_ns }) => {
                if crtc < 0 || crtc as u64 != screen.crtc_index as u64 {
                    continue;
                }
                let t = time_ns as u64;
                if opts.from_ns.map_or(false, |f| t < f) {
                    continue;
                }
                if opts.to_ns.map_or(false, |to| t >= to) {
                    continue;
                }
                frames.push(Frame { time_ns, seq });
            }
            Some(Parsed::Refresh {
                crtc_index,
                duration_ns,
                trace_ns,
            }) => {
                if crtc_index < 0 || crtc_index as u64 != screen.crtc_index as u64 {
                    continue;
                }
                if in_window(trace_ns, opts.from_ns, opts.to_ns) {
                    refresh_values.push(duration_ns);
                }
            }
            Some(Parsed::AtomicCheck {
                crtc_id,
                vrr_enabled,
                async_flip,
                trace_ns,
            }) => {
                if crtc_id < 0 || crtc_id as u64 != screen.crtc_id as u64 {
                    continue;
                }
                if !in_window(trace_ns, opts.from_ns, opts.to_ns) {
                    continue;
                }
                atomic_count += 1;
                if vrr_enabled {
                    atomic_vrr += 1;
                }
                if async_flip {
                    atomic_async += 1;
                }
            }
            Some(Parsed::CommitBegin { trace_ns }) => {
                if in_window(trace_ns, opts.from_ns, opts.to_ns) {
                    commit_begin += 1;
                }
            }
            Some(Parsed::CommitFinish { trace_ns }) => {
                if in_window(trace_ns, opts.from_ns, opts.to_ns) {
                    commit_finish += 1;
                }
            }
        }
    }

    frames.sort_by_key(|f| (f.time_ns, f.seq));
    let mut seen_seq: HashSet<u32> = HashSet::new();
    frames.retain(|f| seen_seq.insert(f.seq));

    let seq_gaps = frames
        .windows(2)
        .filter(|w| w[1].seq != w[0].seq.wrapping_add(1))
        .count();

    let intervals: Vec<i64> = frames
        .windows(2)
        .map(|w| w[1].time_ns - w[0].time_ns)
        .collect();
    let neighbour_diffs: Vec<i64> = intervals.windows(2).map(|w| (w[1] - w[0]).abs()).collect();

    let mut sorted_intervals = intervals.clone();
    sorted_intervals.sort_unstable();
    let mut sorted_diffs = neighbour_diffs.clone();
    sorted_diffs.sort_unstable();
    let mut sorted_refresh = refresh_values.clone();
    sorted_refresh.sort_unstable();

    let above = neighbour_diffs.iter().filter(|&&d| d > 500_000).count();
    let near_period = intervals
        .iter()
        .filter(|&&interval| {
            let interval = interval as i128;
            if interval <= 0 {
                return false;
            }
            let p = opts.period_ns as i128;
            let mut k = (interval + p / 2) / p;
            if k < 1 {
                k = 1;
            }
            (interval - k * p).abs() <= 100_000
        })
        .count();

    if let Some(csv_path) = &opts.csv {
        let mut out = String::from("time_ns,seq,interval_ns\n");
        for (i, frame) in frames.iter().enumerate() {
            if i == 0 {
                out.push_str(&format!("{},{},\n", frame.time_ns, frame.seq));
            } else {
                out.push_str(&format!(
                    "{},{},{}\n",
                    frame.time_ns,
                    frame.seq,
                    intervals[i - 1]
                ));
            }
        }
        fs::write(csv_path, out)
            .map_err(|e| format!("could not write {}: {e}", csv_path.display()))?;
    }

    let from_s = opts.from_ns.map_or("-".to_string(), |v| v.to_string());
    let to_s = opts.to_ns.map_or("-".to_string(), |v| v.to_string());
    let mut text = String::new();
    text.push_str(&format!(
        "screen card={} connector={} crtc_index={} crtc_id={}\n",
        screen.card, screen.connector, screen.crtc_index, screen.crtc_id
    ));
    text.push_str(&format!("window from_ns={from_s} to_ns={to_s}\n"));
    text.push_str(&format!("frames={}\n", frames.len()));
    text.push_str(&format!("seq_gaps={seq_gaps}\n"));
    text.push_str(&format!("unparsed={unparsed}\n"));
    text.push_str(&format!(
        "interval_median_ms={}\n",
        ms(percentile_nearest_rank(&sorted_intervals, 50.0))
    ));
    text.push_str(&format!(
        "interval_p5_ms={}\n",
        ms(percentile_nearest_rank(&sorted_intervals, 5.0))
    ));
    text.push_str(&format!(
        "interval_p95_ms={}\n",
        ms(percentile_nearest_rank(&sorted_intervals, 95.0))
    ));
    text.push_str(&format!(
        "interval_min_ms={}\n",
        ms(sorted_intervals.first().copied())
    ));
    text.push_str(&format!(
        "interval_max_ms={}\n",
        ms(sorted_intervals.last().copied())
    ));
    text.push_str(&format!(
        "neighbour_diff_median_ms={}\n",
        ms(percentile_nearest_rank(&sorted_diffs, 50.0))
    ));
    text.push_str(&format!(
        "neighbour_diff_p95_ms={}\n",
        ms(percentile_nearest_rank(&sorted_diffs, 95.0))
    ));
    text.push_str(&format!(
        "share_neighbour_diff_above_0.5ms={}\n",
        share(above, neighbour_diffs.len())
    ));
    text.push_str(&format!(
        "share_intervals_within_0.1ms_of_period_multiple={} period_ns={}\n",
        share(near_period, intervals.len()),
        opts.period_ns
    ));
    text.push_str(&format!("refresh_count={}\n", refresh_values.len()));
    text.push_str(&format!(
        "refresh_median_ms={}\n",
        ms(percentile_nearest_rank(&sorted_refresh, 50.0))
    ));
    text.push_str(&format!(
        "refresh_p95_ms={}\n",
        ms(percentile_nearest_rank(&sorted_refresh, 95.0))
    ));
    text.push_str(&format!("atomic_check_count={atomic_count}\n"));
    text.push_str(&format!("atomic_vrr_enabled={atomic_vrr}\n"));
    text.push_str(&format!("atomic_async_flip={atomic_async}\n"));
    text.push_str(&format!("commit_tail_begin_count={commit_begin}\n"));
    text.push_str(&format!("commit_tail_finish_count={commit_finish}\n"));

    Ok(AnalyseOutcome {
        insufficient: frames.len() < 2,
        frames: frames.len(),
        text,
    })
}
