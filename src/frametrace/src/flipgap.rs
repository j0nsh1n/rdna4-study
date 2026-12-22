use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use crate::analyse::{int_after, parse_screen, trace_timestamp_ns};
use crate::percentile_nearest_rank;

/// A flip programmed within this long after a frame start has to wait for the
/// shortest frame length (one 360 Hz refresh), so its gap measures that wait.
pub const DEFAULT_MIN_GAP_NS: u64 = 2_800_000;

#[derive(Debug, Clone)]
pub struct FlipgapOptions {
    pub dir: PathBuf,
    pub from_ns: Option<u64>,
    pub to_ns: Option<u64>,
    pub optc: Option<OptcChoice>,
    pub min_gap_ns: u64,
    pub csv: Option<PathBuf>,
}

/// `--optc N` or `--optc N/OPP/VSTARTUP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptcChoice {
    pub instance: u32,
    pub timing: Option<(i64, i64)>,
}

impl OptcChoice {
    pub fn parse(v: &str) -> Option<Self> {
        let mut parts = v.split('/');
        let instance = parts.next()?.parse().ok()?;
        let timing = match (parts.next(), parts.next(), parts.next()) {
            (None, _, _) => None,
            (Some(opp), Some(vs), None) => Some((opp.parse().ok()?, vs.parse().ok()?)),
            _ => return None,
        };
        Some(OptcChoice { instance, timing })
    }

    fn admits(&self, k: &Stream) -> bool {
        k.instance == self.instance
            && self.timing.map_or(true, |(opp, vs)| {
                (k.opp_count, k.vstartup_start) == (opp, vs)
            })
    }
}

#[derive(Debug, Clone)]
pub struct FlipgapOutcome {
    pub text: String,
    pub insufficient: bool,
}

/// One optc timing generator. The tracepoint names no GPU, and every amdgpu
/// card numbers its optc instances from 0, so the instance alone can mix two
/// cards' flips; the stream's timing fields tell them apart.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Stream {
    instance: u32,
    opp_count: i64,
    vstartup_start: i64,
}

impl std::fmt::Display for Stream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}/{}/{}",
            self.instance, self.opp_count, self.vstartup_start
        )
    }
}

#[derive(Default)]
struct Trace {
    frames: Vec<i64>,
    unlocks: BTreeMap<Stream, Vec<i64>>,
    fams2: Vec<i64>,
    pipe_states: Vec<(i64, bool)>,
    unparsed: usize,
}

fn parse_trace(text: &str, crtc_index: u32) -> Trace {
    let mut t = Trace::default();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(at) = line.find("drm_vblank_event:") {
            let payload = &line[at..];
            match (int_after(payload, "crtc="), int_after(payload, "time=")) {
                (Some(crtc), Some(time)) if time >= 0 => {
                    if crtc == i64::from(crtc_index) {
                        t.frames.push(time);
                    }
                }
                _ => t.unparsed += 1,
            }
        } else if let Some(at) = line.find("dcn_optc_lock_unlock_state:") {
            let payload = line[at + "dcn_optc_lock_unlock_state:".len()..].trim_start();
            // Leading spaces so that a longer field name ending in the same
            // words (say min_vstartup_start=) cannot match.
            let stream = match (
                int_after(payload, " optc_instance=").and_then(|i| u32::try_from(i).ok()),
                int_after(payload, " opp_count="),
                int_after(payload, " vstartup_start="),
            ) {
                (Some(instance), Some(opp_count), Some(vstartup_start)) => Some(Stream {
                    instance,
                    opp_count,
                    vstartup_start,
                }),
                _ => None,
            };
            let stamp = trace_timestamp_ns(line, at);
            match (stream, stamp) {
                (Some(stream), Some(ns)) if ns >= 0 => {
                    if payload.starts_with("Unlock:") {
                        t.unlocks.entry(stream).or_default().push(ns);
                    } else if !payload.starts_with("Lock:") {
                        t.unparsed += 1;
                    }
                }
                _ => t.unparsed += 1,
            }
        } else if let Some(at) = line.find("fams2_flip:") {
            match trace_timestamp_ns(line, at) {
                Some(ns) if ns >= 0 => t.fams2.push(ns),
                _ => t.unparsed += 1,
            }
        } else if let Some(at) = line.find("amdgpu_dm_dc_pipe_state:") {
            match (
                int_after(&line[at..], "flip_immediate="),
                trace_timestamp_ns(line, at),
            ) {
                (Some(v), Some(ns)) if ns >= 0 => t.pipe_states.push((ns, v != 0)),
                _ => t.unparsed += 1,
            }
        }
    }
    t.frames.sort_unstable();
    t.frames.dedup();
    for marks in t.unlocks.values_mut() {
        marks.sort_unstable();
    }
    t.fams2.sort_unstable();
    t
}

fn in_window(ns: i64, opts: &FlipgapOptions) -> bool {
    let Ok(ns) = u64::try_from(ns) else {
        return false;
    };
    opts.from_ns.map_or(true, |f| ns >= f) && opts.to_ns.map_or(true, |to| ns < to)
}

#[derive(Default)]
struct PathStats {
    marks: usize,
    early: usize,
    merged: usize,
    no_frame: usize,
    no_prev_frame: usize,
    gaps: Vec<i64>,
}

/// Pairs each windowed mark with the next frame start after it. `marks` is
/// the whole sorted path, so a mark just inside the window is still seen as
/// merged when the next mark lies past it. `rows` collects (mark, frame,
/// used) for the CSV.
fn measure(
    marks: &[i64],
    frames: &[i64],
    opts: &FlipgapOptions,
    rows: &mut Vec<(i64, Option<i64>, bool)>,
) -> PathStats {
    let mut stats = PathStats::default();
    for (k, &mark) in marks.iter().enumerate() {
        if !in_window(mark, opts) {
            continue;
        }
        stats.marks += 1;
        let next = frames.partition_point(|&f| f <= mark);
        let Some(&frame) = frames.get(next) else {
            stats.no_frame += 1;
            rows.push((mark, None, false));
            continue;
        };
        // Without the frame start before it, the early rule cannot be applied.
        if next == 0 {
            stats.no_prev_frame += 1;
            rows.push((mark, Some(frame), false));
            continue;
        }
        let early = ((mark - frames[next - 1]) as u64) < opts.min_gap_ns;
        let merged = marks.get(k + 1).is_some_and(|&m| m < frame);
        if early {
            stats.early += 1;
        } else if merged {
            stats.merged += 1;
        } else {
            stats.gaps.push(frame - mark);
        }
        rows.push((mark, Some(frame), !early && !merged));
    }
    stats.gaps.sort_unstable();
    stats
}

fn ms(ns: Option<i64>) -> String {
    match ns {
        Some(v) => format!("{:.3}", v as f64 / 1_000_000.0),
        None => "n/a".to_string(),
    }
}

fn report(text: &mut String, name: &str, s: &PathStats) {
    let p = |pct: f64| percentile_nearest_rank(&s.gaps, pct);
    text.push_str(&format!("{name}_marks={}\n", s.marks));
    text.push_str(&format!("{name}_used={}\n", s.gaps.len()));
    text.push_str(&format!("{name}_early={}\n", s.early));
    text.push_str(&format!("{name}_merged={}\n", s.merged));
    text.push_str(&format!("{name}_no_frame={}\n", s.no_frame));
    text.push_str(&format!("{name}_no_prev_frame={}\n", s.no_prev_frame));
    for (label, pct) in [
        ("median", 50.0),
        ("p1", 1.0),
        ("p5", 5.0),
        ("p95", 95.0),
        ("p99", 99.0),
    ] {
        text.push_str(&format!("{name}_gap_{label}_ms={}\n", ms(p(pct))));
    }
    text.push_str(&format!(
        "{name}_gap_min_ms={}\n",
        ms(s.gaps.first().copied())
    ));
    text.push_str(&format!(
        "{name}_gap_max_ms={}\n",
        ms(s.gaps.last().copied())
    ));
    let spread = match (p(1.0), p(99.0)) {
        (Some(lo), Some(hi)) => format!("{:.1}", (hi - lo) as f64 / 1_000.0),
        _ => "n/a".to_string(),
    };
    text.push_str(&format!("{name}_spread_p1_p99_us={spread}\n"));
}

pub fn run_flipgap(opts: &FlipgapOptions) -> Result<FlipgapOutcome, String> {
    let read = |name: &str| {
        let path = opts.dir.join(name);
        fs::read_to_string(&path).map_err(|e| format!("could not read {}: {e}", path.display()))
    };
    let screen = parse_screen(&read("screen.txt")?)?;
    let trace = parse_trace(&read("trace.txt")?, screen.crtc_index);

    let frames_in_window = trace.frames.iter().filter(|&&f| in_window(f, opts)).count();
    let counts: BTreeMap<Stream, usize> = trace
        .unlocks
        .iter()
        .map(|(&k, marks)| (k, marks.iter().filter(|&&m| in_window(m, opts)).count()))
        .collect();
    let chosen = counts
        .iter()
        .filter(|(k, &n)| n > 0 && opts.optc.map_or(true, |c| c.admits(k)))
        .min_by_key(|(&k, &n)| (n.abs_diff(frames_in_window), k))
        .map(|(&k, _)| k);

    let mut rows: Vec<(&str, i64, Option<i64>, bool)> = Vec::new();
    let mut path_rows = Vec::new();
    let optc_marks = chosen
        .and_then(|i| trace.unlocks.get(&i))
        .map_or(&[][..], |m| &m[..]);
    let optc = measure(optc_marks, &trace.frames, opts, &mut path_rows);
    rows.extend(path_rows.drain(..).map(|(m, f, u)| ("optc", m, f, u)));
    let fams2 = measure(&trace.fams2, &trace.frames, opts, &mut path_rows);
    rows.extend(path_rows.drain(..).map(|(m, f, u)| ("fams2", m, f, u)));

    if let Some(csv_path) = &opts.csv {
        let mut out = String::from("path,mark_ns,frame_ns,gap_ns,used\n");
        for (path, mark, frame, used) in &rows {
            let (frame_s, gap_s) = match frame {
                Some(f) => (f.to_string(), (f - mark).to_string()),
                None => (String::new(), String::new()),
            };
            out.push_str(&format!(
                "{path},{mark},{frame_s},{gap_s},{}\n",
                u8::from(*used)
            ));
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
    text.push_str(&format!("frames={frames_in_window}\n"));
    text.push_str(&format!("unparsed={}\n", trace.unparsed));
    text.push_str(&format!("min_gap_ns={}\n", opts.min_gap_ns));
    let counts_s = counts
        .iter()
        .map(|(k, n)| format!("{k}:{n}"))
        .collect::<Vec<_>>()
        .join(",");
    text.push_str(&format!("optc_unlock_counts={counts_s}\n"));
    let how = if opts.optc.is_some() { "given" } else { "auto" };
    text.push_str(&format!(
        "optc_instance={} ({how})\n",
        chosen
            .map(|k| k.instance)
            .or(opts.optc.map(|c| c.instance))
            .map_or("none".to_string(), |i| i.to_string())
    ));
    text.push_str(&format!(
        "optc_stream={}\n",
        chosen.map_or("none".to_string(), |k| k.to_string())
    ));
    report(&mut text, "optc", &optc);
    report(&mut text, "fams2", &fams2);
    let pipe: Vec<bool> = trace
        .pipe_states
        .iter()
        .filter(|(ns, _)| in_window(*ns, opts))
        .map(|&(_, immediate)| immediate)
        .collect();
    text.push_str(&format!("pipe_state_count={}\n", pipe.len()));
    let share = if pipe.is_empty() {
        "n/a".to_string()
    } else {
        let immediate = pipe.iter().filter(|&&i| i).count();
        format!("{:.3}", immediate as f64 / pipe.len() as f64)
    };
    text.push_str(&format!("share_flip_immediate={share}\n"));

    Ok(FlipgapOutcome {
        insufficient: optc.gaps.len() < 2 && fams2.gaps.len() < 2,
        text,
    })
}
