use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;

use crate::analyse::{int_after, parse_screen, Screen};
use crate::percentile_nearest_rank;

// Tolerances and pass marks from PLAN-F8a section 9.
const JOIN_TOL_NS: i64 = 2_000;
const MATCH_LINES: i64 = 2;
const HIT_TOL_NS: i64 = 20_000;
const HIT_SHARE: f64 = 0.99;
const SHOW_MEDIAN_TOL_NS: i64 = 20_000;
const MIN_REQUESTED: usize = 50;
const MAX_TIE_SHARE: f64 = 0.03;
const CLASS_SHARE: f64 = 0.95;
const WRITE_P999_LIMIT_NS: i64 = 150_000;
/// A frame start can join a stream whose last sequence is at most this far
/// below it, so a lost frame start shows as a gap rather than a new stream.
const MAX_SEQ_STEP: u32 = 16;
/// Frame lengths a stream keeps to judge the next frame start. 16 holds a
/// whole pattern or the 8-frame cycle of --target-every 8.
const STREAM_HISTORY: usize = 16;
const RESULT_SET: i64 = 0;
/// The kernel could not tell whether the flip beat the frame end. The time
/// the row showed settles it.
const RESULT_FLIP_UNSURE: i64 = 12;
const RESULT_LAST: i64 = 13;
/// The results the kernel gives once it has written a frame length: set,
/// the two clamps, raced after, flip refused and flip unsure. Every other
/// result means nothing was written.
const RESULTS_AFTER_A_WRITE: [i64; 6] = [RESULT_SET, 3, 4, 7, 11, RESULT_FLIP_UNSURE];

/// A mode's line counts are 16-bit numbers in the kernel.
const MAX_LINES: i64 = 65_535;
const MAX_LINE_PS: i64 = MAX_LINES * 1_000_000_000;
/// 104 days of uptime. Every time read from a file stays under it, so sums
/// of a few of them, and one multiplication by 1000, fit an i64.
const MAX_TIME_NS: i64 = 1 << 53;
const MAX_U32: i64 = u32::MAX as i64;
const MAX_I32: i64 = i32::MAX as i64;
const NS_PER_S: i64 = 1_000_000_000;

const CSV_COLUMNS: &str = "frame,measured,has_target,interval_ns,target_ns,commit_ns,event_ns,event_exact,seq,error_ns,reanchored";
/// Every field of an amdgpu_dm_flipq event, with the lowest and highest
/// value the scorer takes for it.
const FLIPQ_KEYS: [(&str, i64, i64); 23] = [
    ("card", 0, MAX_I32),
    ("crtc_index", 0, MAX_I32),
    ("target_ns", 0, MAX_TIME_NS),
    ("frame_start_ns", 0, MAX_TIME_NS),
    ("now_ns", 0, MAX_TIME_NS),
    ("done_ns", 0, MAX_TIME_NS),
    ("line_ps", 0, MAX_LINE_PS),
    ("lines", 0, MAX_LINES),
    ("vmin", 0, MAX_LINES),
    ("vmax", 0, MAX_LINES),
    ("result", 0, RESULT_LAST),
    ("attempted", 0, 1),
    ("route", 0, 3),
    ("fams2", 0, 1),
    ("otg_line", -1, MAX_LINES),
    ("hw_frame_before", 0, MAX_U32),
    ("hw_frame_after", 0, MAX_U32),
    ("vblank_count", 0, i64::MAX),
    ("restore_seq_before", 0, MAX_U32),
    ("restore_seq_after", 0, MAX_U32),
    ("restore_dropped", 0, MAX_U32),
    ("update_type", 0, 2),
    ("keepout_line", -MAX_I32, MAX_I32),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Gate,
    Score,
}

impl Mode {
    pub fn parse(v: &str) -> Option<Self> {
        match v {
            "gate" => Some(Mode::Gate),
            "score" => Some(Mode::Score),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Mode::Gate => "gate",
            Mode::Score => "score",
        }
    }
}

#[derive(Debug, Clone)]
pub struct FlipqOptions {
    pub dir: PathBuf,
    pub kmsflip: PathBuf,
    pub mode: Mode,
    pub json: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct FlipqOutcome {
    pub text: String,
    pub failed_conditions: Vec<&'static str>,
    pub passed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    Hw,
    Sw,
    Early,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Hw => "hw",
            Arm::Sw => "sw",
            Arm::Early => "early",
        }
    }
}

struct RunHeader {
    arm: Arm,
    card: u32,
    connector: String,
    crtc_index: u32,
    target_every: i64,
    vtotal: i64,
    vsync_start: i64,
    line_ps: i64,
    seconds_ns: i64,
}

struct CsvRow {
    frame: u64,
    measured: bool,
    has_target: bool,
    interval_ns: i64,
    target_ns: i64,
    /// kmsflip's clock just before it sent the commit.
    commit_ns: i64,
    event_ns: i64,
    seq: u32,
    reanchored: bool,
}

struct CompleteLine {
    frames: u64,
    measured: u64,
    restore_ok: bool,
    is_last: bool,
}

struct KmsflipRun {
    header: RunHeader,
    rows: Vec<CsvRow>,
    complete: Option<CompleteLine>,
}

/// Fields the scorer uses. The kernel prints every one as a number; a
/// commit that never reached the flip path has 0 in the frame, line and
/// counter fields.
struct FlipqEvent {
    card: i64,
    crtc_index: i64,
    target_ns: i64,
    frame_start_ns: i64,
    now_ns: i64,
    done_ns: i64,
    line_ps: i64,
    lines: i64,
    vmin: i64,
    vmax: i64,
    result: i64,
    attempted: bool,
    route: i64,
    fams2: i64,
    otg_line: i64,
    hw_frame_before: i64,
    hw_frame_after: i64,
    vblank_count: i64,
    restore_seq_before: i64,
    restore_seq_after: i64,
    restore_dropped: i64,
    update_type: i64,
    keepout_line: i64,
}

impl FlipqEvent {
    /// The flip path reads the mode's line time before anything else; the
    /// report for a commit it never saw leaves the field at 0. (So does a
    /// mode without a pixel clock, which the CSV header rules out.)
    fn reached_flip_path(&self) -> bool {
        self.line_ps != 0
    }

    /// The first way this event differs from what the kernel patch writes
    /// (dm_flipq_program, dm_flipq_trace and dm_flipq_report_skipped), given
    /// the mode in the CSV header.
    fn fault(&self, header: &RunHeader) -> Option<String> {
        let result = self.result;
        if self.done_ns < self.now_ns {
            return Some("done_ns is before now_ns".to_string());
        }
        if !self.attempted && self.done_ns != self.now_ns {
            return Some("nothing was written, yet done_ns is not now_ns".to_string());
        }
        if !self.reached_flip_path() {
            if !matches!(result, 10 | 13) {
                return Some(format!("result={result} with line_ps=0"));
            }
            let zero = [self.frame_start_ns, self.lines, self.vmin, self.vmax];
            if zero.iter().any(|&v| v != 0) {
                return Some("line_ps=0 with a frame start, length or range".to_string());
            }
            let flip_path_only = [
                self.route,
                self.fams2,
                self.otg_line,
                self.hw_frame_before,
                self.hw_frame_after,
                self.vblank_count,
                self.restore_seq_before,
                self.restore_seq_after,
                self.restore_dropped,
                self.keepout_line,
            ];
            return flip_path_only
                .iter()
                .any(|&v| v != 0)
                .then(|| "line_ps=0 with a value only the flip path reads".to_string());
        }
        if self.line_ps != header.line_ps {
            return Some(format!(
                "line_ps={}, the mode in the CSV header gives {}",
                self.line_ps, header.line_ps
            ));
        }
        if self.update_type == 1 {
            return Some("update_type=1 on a commit that reached the flip path".to_string());
        }
        // The route is named, and the counters are read again, only after a
        // write; a counter that moved across it makes the result 7.
        let counters_moved = self.hw_frame_after != self.hw_frame_before
            || self.restore_seq_after != self.restore_seq_before;
        if self.attempted != (1..=3).contains(&self.route) {
            return Some(format!(
                "attempted={} with route={}",
                u8::from(self.attempted),
                self.route
            ));
        }
        if counters_moved && result != 7 {
            return Some(format!(
                "result={result} although a counter differs across the write"
            ));
        }
        // Every result below comes after the test of the line just read.
        if self.otg_line < 0 && !matches!(result, 2 | 6 | 8 | 10 | 13) {
            return Some(format!("result={result} with otg_line={}", self.otg_line));
        }
        let span_ns = self.target_ns - self.frame_start_ns;
        match result {
            // Given up before the frame length was worked out.
            2 | 6 | 8 | 9 | 13 => {
                (self.lines != 0).then(|| format!("result={result} with lines={}", self.lines))
            }
            10 => (self.lines != 0 || self.update_type != 2).then(|| {
                format!(
                    "result=10 on the flip path with lines={} update_type={}",
                    self.lines, self.update_type
                )
            }),
            1 if span_ns <= 0 => (self.lines != 0).then(|| {
                format!(
                    "lines={} for a target that is not after frame_start_ns",
                    self.lines
                )
            }),
            _ => self.length_fault(span_ns, header.vtotal - header.vsync_start),
        }
    }

    /// For an event whose frame length was worked out: `lines` is the span
    /// from the frame start to the target, capped at 1 s, in whole lines,
    /// held inside vmin to vmax. Results 0, 3 and 4 also say whether it had
    /// to be held. Unless the result is 1, the kernel also found that the
    /// frame's vertical sync, `blank_end` lines before the next picture
    /// start, had not begun: by the clock and by the line just read.
    fn length_fault(&self, span_ns: i64, blank_end: i64) -> Option<String> {
        if span_ns <= 0 {
            return Some(format!(
                "result={} for a target that is not after frame_start_ns",
                self.result
            ));
        }
        if self.vmin < 1 || self.vmax < self.vmin {
            return Some(format!(
                "vmin={} vmax={} is not a range",
                self.vmin, self.vmax
            ));
        }
        let raw = (span_ns.min(NS_PER_S) * 1000 + self.line_ps / 2) / self.line_ps;
        let fits = match self.result {
            RESULT_SET => (self.vmin..=self.vmax).contains(&raw),
            3 => raw < self.vmin,
            4 => raw > self.vmax,
            _ => true,
        };
        if self.lines != raw.clamp(self.vmin, self.vmax) || !fits {
            return Some(format!(
                "lines={} result={}, where target_ns and frame_start_ns give {raw} lines in {} to {}",
                self.lines, self.result, self.vmin, self.vmax
            ));
        }
        let sync_start_ns = self.frame_start_ns + (self.lines - blank_end) * self.line_ps / 1000;
        (self.result != 1 && (sync_start_ns < self.now_ns || self.lines < self.otg_line)).then(|| {
            format!(
                "result={} although the frame's sync had begun: now_ns is {} ns past it, otg_line={} of {} lines",
                self.result,
                self.now_ns - sync_start_ns,
                self.otg_line,
                self.lines
            )
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameStart {
    seq: u32,
    time_ns: i64,
}

#[derive(Default)]
struct Trace {
    frame_starts: Vec<FrameStart>,
    flipq: Vec<FlipqEvent>,
    lost_events: u64,
    unparsed: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Latch {
    ThisFrame,
    OneLate,
    TwoLate,
    ThreeLate,
    None,
    Tie,
}

impl Latch {
    const ALL: [Latch; 6] = [
        Latch::ThisFrame,
        Latch::OneLate,
        Latch::TwoLate,
        Latch::ThreeLate,
        Latch::None,
        Latch::Tie,
    ];

    fn name(self) -> &'static str {
        match self {
            Latch::ThisFrame => "this_frame",
            Latch::OneLate => "one_late",
            Latch::TwoLate => "two_late",
            Latch::ThreeLate => "three_late",
            Latch::None => "none",
            Latch::Tie => "tie",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateVerdict {
    Undecided(&'static str),
    Decided(Latch),
}

/// One completeness condition (plan 9a); `failure` says why it failed.
struct Check {
    name: &'static str,
    failure: Option<String>,
}

struct Completeness {
    checks: Vec<Check>,
}

impl Completeness {
    fn failed(&self) -> Vec<&'static str> {
        self.checks
            .iter()
            .filter(|c| c.failure.is_some())
            .map(|c| c.name)
            .collect()
    }
}

fn check(name: &'static str, failure: Option<String>) -> Check {
    Check { name, failure }
}

fn parse_header(line: &str) -> Result<RunHeader, String> {
    let rest = line
        .strip_prefix("# kmsflip ")
        .ok_or("the kmsflip CSV does not start with a '# kmsflip' header line")?;
    let fields: HashMap<&str, &str> = rest
        .split_whitespace()
        .filter_map(|t| t.split_once('='))
        .collect();
    let get = |key: &str| {
        fields
            .get(key)
            .copied()
            .ok_or_else(|| format!("the kmsflip header has no {key}="))
    };
    let positive = |key: &str| -> Result<i64, String> {
        let v = get(key)?;
        v.parse::<i64>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("kmsflip header {key}={v} is not a positive integer"))
    };
    let version = get("version")?;
    if version != "2" {
        return Err(format!(
            "kmsflip header version={version}; only version 2 is understood"
        ));
    }
    let arm = match get("arm")? {
        "hw" => Arm::Hw,
        "sw" => Arm::Sw,
        "early" => Arm::Early,
        other => {
            return Err(format!(
                "kmsflip header arm={other}; expected hw, sw or early"
            ))
        }
    };
    let card_path = get("card")?;
    let card = card_path
        .rsplit_once("card")
        .and_then(|(_, n)| n.parse::<u32>().ok())
        .ok_or_else(|| format!("kmsflip header card={card_path} does not end in cardN"))?;
    let crtc_index = get("crtc_index")?;
    let crtc_index = crtc_index
        .parse::<u32>()
        .map_err(|_| format!("kmsflip header crtc_index={crtc_index} is not a number"))?;
    let seconds = get("seconds")?;
    let seconds_ns = seconds
        .parse::<f64>()
        .ok()
        .filter(|s| s.is_finite() && *s >= 0.0)
        .map(|s| (s * 1e9).round() as i64)
        .ok_or_else(|| format!("kmsflip header seconds={seconds} is not a number"))?;
    let up_to = |key: &str, max: i64| -> Result<i64, String> {
        let v = positive(key)?;
        if v > max {
            return Err(format!("kmsflip header {key}={v} is above {max}"));
        }
        Ok(v)
    };
    let htotal = up_to("htotal", MAX_LINES)?;
    let clock_khz = up_to("clock_khz", MAX_U32)?;
    let line_ps = htotal * NS_PER_S / clock_khz;
    if line_ps == 0 {
        return Err(format!(
            "kmsflip header htotal={htotal} clock_khz={clock_khz} gives a line time of 0 ps"
        ));
    }
    Ok(RunHeader {
        arm,
        card,
        connector: get("connector")?.to_string(),
        crtc_index,
        target_every: positive("target_every")?,
        vtotal: up_to("vtotal", MAX_LINES)?,
        vsync_start: up_to("vsync_start", MAX_LINES)?,
        line_ps,
        seconds_ns,
    })
}

fn parse_row(line: &str) -> Result<CsvRow, String> {
    let names: Vec<&str> = CSV_COLUMNS.split(',').collect();
    let f: Vec<&str> = line.split(',').collect();
    if f.len() != names.len() {
        return Err(format!("expected {} fields, got {}", names.len(), f.len()));
    }
    let int = |i: usize| {
        f[i].parse::<i64>()
            .map_err(|_| format!("{} is not an integer: {:?}", names[i], f[i]))
    };
    let flag = |i: usize| match f[i] {
        "0" => Ok(false),
        "1" => Ok(true),
        v => Err(format!("{} must be 0 or 1, got {v:?}", names[i])),
    };
    let time = |i: usize| {
        int(i)?
            .try_into()
            .ok()
            .filter(|v| (0..=MAX_TIME_NS).contains(v))
            .ok_or_else(|| format!("{} is not 0 to {MAX_TIME_NS}: {:?}", names[i], f[i]))
    };
    let frame = u64::try_from(int(0)?).map_err(|_| "frame is negative".to_string())?;
    let seq = u32::try_from(int(8)?).map_err(|_| "seq is out of range".to_string())?;
    // Validated though unused, so a malformed row is not scored.
    flag(7)?;
    int(9)?;
    Ok(CsvRow {
        frame,
        measured: flag(1)?,
        has_target: flag(2)?,
        interval_ns: time(3)?,
        target_ns: time(4)?,
        commit_ns: time(5)?,
        event_ns: time(6)?,
        seq,
        reanchored: flag(10)?,
    })
}

fn parse_complete(rest: &str) -> Result<(u64, u64, bool), String> {
    let fields: HashMap<&str, &str> = rest
        .split_whitespace()
        .filter_map(|t| t.split_once('='))
        .collect();
    let num = |key: &str| {
        fields
            .get(key)
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| format!("the COMPLETE line has no numeric {key}="))
    };
    Ok((
        num("frames")?,
        num("measured")?,
        fields.get("restore") == Some(&"ok"),
    ))
}

fn parse_kmsflip(text: &str) -> Result<KmsflipRun, String> {
    let lines: Vec<&str> = text.lines().collect();
    let first = lines.first().ok_or("the kmsflip CSV is empty")?;
    let header = parse_header(first.trim_end())?;
    let last_nonempty = lines.iter().rposition(|l| !l.trim().is_empty());
    let mut rows = Vec::new();
    let mut complete = None;
    let mut have_columns = false;
    for (i, raw) in lines.iter().enumerate().skip(1) {
        let line = raw.trim_end();
        let n = i + 1;
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# COMPLETE") {
            let (frames, measured, restore_ok) =
                parse_complete(rest).map_err(|e| format!("kmsflip CSV line {n}: {e}"))?;
            complete = Some(CompleteLine {
                frames,
                measured,
                restore_ok,
                is_last: Some(i) == last_nonempty,
            });
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        if !have_columns {
            if line != CSV_COLUMNS {
                return Err(format!(
                    "kmsflip CSV line {n}: expected the column line {CSV_COLUMNS}, got {line:?}"
                ));
            }
            have_columns = true;
            continue;
        }
        match parse_row(line) {
            Ok(row) => rows.push(row),
            // A killed kmsflip can leave half a row at the end; that run
            // already lacks its COMPLETE line.
            Err(_) if i + 1 == lines.len() && !text.ends_with('\n') => {}
            Err(e) => return Err(format!("kmsflip CSV line {n}: {e}")),
        }
    }
    Ok(KmsflipRun {
        header,
        rows,
        complete,
    })
}

fn parse_flipq(payload: &str) -> Result<FlipqEvent, String> {
    let mut fields: HashMap<&str, &str> = HashMap::new();
    for (key, value) in payload.split_whitespace().filter_map(|t| t.split_once('=')) {
        if fields.insert(key, value).is_some() {
            return Err(format!("has {key}= twice"));
        }
    }
    let mut values: HashMap<&str, i64> = HashMap::new();
    for (key, min, max) in FLIPQ_KEYS {
        let raw = fields.get(key).ok_or_else(|| format!("has no {key}="))?;
        let value = raw
            .parse::<i64>()
            .ok()
            .filter(|v| (min..=max).contains(v))
            .ok_or_else(|| format!("{key}={raw} is not {min} to {max}"))?;
        values.insert(key, value);
    }
    let get = |key: &str| values[key];
    let (result, attempted) = (get("result"), get("attempted") == 1);
    if attempted != RESULTS_AFTER_A_WRITE.contains(&result) {
        return Err(format!(
            "result={result} with attempted={} is not a pair the kernel writes",
            u8::from(attempted)
        ));
    }
    Ok(FlipqEvent {
        card: get("card"),
        crtc_index: get("crtc_index"),
        target_ns: get("target_ns"),
        frame_start_ns: get("frame_start_ns"),
        now_ns: get("now_ns"),
        done_ns: get("done_ns"),
        line_ps: get("line_ps"),
        lines: get("lines"),
        vmin: get("vmin"),
        vmax: get("vmax"),
        result,
        attempted,
        route: get("route"),
        fams2: get("fams2"),
        otg_line: get("otg_line"),
        hw_frame_before: get("hw_frame_before"),
        hw_frame_after: get("hw_frame_after"),
        vblank_count: get("vblank_count"),
        restore_seq_before: get("restore_seq_before"),
        restore_seq_after: get("restore_seq_after"),
        restore_dropped: get("restore_dropped"),
        update_type: get("update_type"),
        keepout_line: get("keepout_line"),
    })
}

/// The ring buffer reports overwritten events as "CPU:N [LOST M EVENTS]".
fn lost_events(line: &str) -> Option<u64> {
    let rest = line.split_once("[LOST ")?.1;
    Some(
        rest.split_once(" EVENTS]")
            .and_then(|(n, _)| n.trim().parse().ok())
            .unwrap_or(1),
    )
}

fn parse_trace(text: &str, crtc_index: u32) -> Result<Trace, String> {
    let mut t = Trace::default();
    for (i, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(lost) = lost_events(line) {
            t.lost_events += lost;
        } else if let Some(at) = line.find("drm_vblank_event:") {
            let payload = &line[at..];
            match (
                int_after(payload, "crtc="),
                int_after(payload, "seq=").and_then(|s| u32::try_from(s).ok()),
                int_after(payload, "time="),
            ) {
                (Some(crtc), Some(seq), Some(time_ns)) if (0..=MAX_TIME_NS).contains(&time_ns) => {
                    if crtc == i64::from(crtc_index) {
                        t.frame_starts.push(FrameStart { seq, time_ns });
                    }
                }
                _ => t.unparsed += 1,
            }
        } else if let Some(at) = line.find("amdgpu_dm_flipq:") {
            let event = parse_flipq(&line[at + "amdgpu_dm_flipq:".len()..])
                .map_err(|e| format!("trace.txt line {}: amdgpu_dm_flipq {e}", i + 1))?;
            t.flipq.push(event);
        }
    }
    t.frame_starts.sort_by_key(|f| f.time_ns);
    Ok(t)
}

struct Stream {
    frames: Vec<FrameStart>,
    /// Per-frame lengths of the last steps, oldest first.
    recent: VecDeque<i64>,
}

impl Stream {
    /// How badly `f` fits as the next frame start: the distance of its time
    /// gap per sequence step from the range of recent lengths, then from the
    /// newest one. None when the step is above MAX_SEQ_STEP, or when a step
    /// of two or more frames gives under a third of the shortest recent
    /// length per frame. Steps of 0 and 1 are never refused, so repeats and
    /// early frames stay in the stream.
    fn misfit(&self, f: FrameStart) -> Option<(i64, i64)> {
        let last = self.frames.last()?;
        let step = f.seq.wrapping_sub(last.seq);
        if step > MAX_SEQ_STEP {
            return None;
        }
        let gap = f.time_ns - last.time_ns;
        if step == 0 {
            // A repeat carries the time of the frame it repeats.
            return Some((gap, 0));
        }
        let per_frame = gap / i64::from(step);
        let (Some(&lo), Some(&hi), Some(&newest)) = (
            self.recent.iter().min(),
            self.recent.iter().max(),
            self.recent.back(),
        ) else {
            return Some((0, i64::MAX));
        };
        if step >= 2 && per_frame * 3 < lo {
            return None;
        }
        Some((
            (lo - per_frame).max(per_frame - hi).max(0),
            (per_frame - newest).abs(),
        ))
    }

    fn push(&mut self, f: FrameStart) {
        if let Some(last) = self.frames.last() {
            let step = f.seq.wrapping_sub(last.seq);
            if step > 0 {
                if self.recent.len() == STREAM_HISTORY {
                    self.recent.pop_front();
                }
                self.recent
                    .push_back((f.time_ns - last.time_ns) / i64::from(step));
            }
        }
        self.frames.push(f);
    }
}

/// Two cards can both drive a CRTC with this index and the stock event names
/// no card. Where their counters meet, the sequence step alone cannot tell
/// the streams apart, so the time gap decides among the streams the step
/// allows. A frame start that only one stream allows joins it whatever its
/// timing, so a repeat, a gap or an early frame stays where mark 3 sees it.
fn split_streams(frames: &[FrameStart]) -> Vec<Vec<FrameStart>> {
    let mut streams: Vec<Stream> = Vec::new();
    for &f in frames {
        let best = streams
            .iter()
            .enumerate()
            .filter_map(|(i, s)| Some((s.misfit(f)?, i)))
            .min();
        match best {
            Some((_, i)) => streams[i].push(f),
            None => streams.push(Stream {
                frames: vec![f],
                recent: VecDeque::new(),
            }),
        }
    }
    streams.into_iter().map(|s| s.frames).collect()
}

/// For each row, the index of the one frame start in `stream` with the row's
/// sequence and a time within 2 us of its event time.
fn join_rows(rows: &[CsvRow], stream: &[FrameStart]) -> Vec<Option<usize>> {
    let mut by_seq: HashMap<u32, Vec<usize>> = HashMap::new();
    for (j, f) in stream.iter().enumerate() {
        by_seq.entry(f.seq).or_default().push(j);
    }
    rows.iter()
        .map(|row| {
            let found: Vec<usize> = by_seq
                .get(&row.seq)
                .map(|js| {
                    js.iter()
                        .copied()
                        .filter(|&j| (stream[j].time_ns - row.event_ns).abs() <= JOIN_TOL_NS)
                        .collect()
                })
                .unwrap_or_default();
            match found.as_slice() {
                [j] => Some(*j),
                _ => None,
            }
        })
        .collect()
}

/// The frame start in `stream` each event names, within `tol_ns`.
fn frame_of_events(
    events: &[FlipqEvent],
    stream: &[FrameStart],
    tol_ns: i64,
) -> Vec<Option<usize>> {
    events
        .iter()
        .map(|e| {
            if !e.reached_flip_path() {
                return None;
            }
            let start = e.frame_start_ns;
            let j = stream.partition_point(|f| f.time_ns < start - tol_ns);
            stream
                .get(j)
                .filter(|f| (f.time_ns - start).abs() <= tol_ns)
                .map(|_| j)
        })
        .collect()
}

fn consecutive(stream: &[FrameStart], j: usize) -> bool {
    stream[j].seq == stream[j - 1].seq.wrapping_add(1)
}

fn classify(lengths: [i64; 4], written_ns: i64, tol_ns: i64) -> Latch {
    let matches: Vec<usize> = (0..4)
        .filter(|&m| (lengths[m] - written_ns).abs() <= tol_ns)
        .collect();
    match matches.as_slice() {
        [] => Latch::None,
        [0] => Latch::ThisFrame,
        [1] => Latch::OneLate,
        [2] => Latch::TwoLate,
        [3] => Latch::ThreeLate,
        _ => Latch::Tie,
    }
}

/// What the scorer joined: rows to frame starts of the kept stream, and
/// flipq events to the frame they were written in and to their target.
struct Pairing<'a> {
    stream: &'a [FrameStart],
    /// Per CSV row, its frame start's index in `stream`.
    joins: &'a [Option<usize>],
    /// Per flipq event, the index in `stream` of the frame start it names.
    event_frame: Vec<Option<usize>>,
    /// Flipq events by the target they carry.
    events_with_target: HashMap<i64, Vec<usize>>,
    flipq: &'a [FlipqEvent],
}

impl Pairing<'_> {
    /// The one event carrying `target_ns`, with the frame it was written in.
    /// A target is a time, so every request has its own.
    fn event_for(&self, target_ns: i64) -> Option<(&FlipqEvent, Option<usize>)> {
        match self.events_with_target.get(&target_ns)?.as_slice() {
            [e] => Some((&self.flipq[*e], self.event_frame[*e])),
            _ => None,
        }
    }
}

struct LatchTest {
    /// Measured rows with a target.
    requested: usize,
    /// Rows whose fast update DC promoted (plan 3a K4); left out of the
    /// shares.
    promoted: usize,
    /// Rows without exactly one event carrying their target.
    unpaired: usize,
    /// Rows whose event says no write was attempted.
    not_written: usize,
    /// Written rows whose event names no frame start of the stream, or
    /// without four frames in sequence after it.
    unclassified: usize,
    counts: BTreeMap<&'static str, usize>,
    classified: usize,
    l0_minus_w: Vec<i64>,
    l1_minus_w: Vec<i64>,
    this_frame_residual: Vec<i64>,
}

impl LatchTest {
    /// The shares' denominator: every requested frame DC did not promote.
    fn judged(&self) -> usize {
        self.requested - self.promoted
    }

    fn count(&self, class: Latch) -> usize {
        self.counts.get(class.name()).copied().unwrap_or(0)
    }

    fn share(&self, class: Latch) -> f64 {
        if self.judged() == 0 {
            return 0.0;
        }
        self.count(class) as f64 / self.judged() as f64
    }

    fn verdict(&self) -> GateVerdict {
        if self.judged() < MIN_REQUESTED {
            GateVerdict::Undecided("fewer than 50 requested frames")
        } else if self.share(Latch::Tie) > MAX_TIE_SHARE {
            GateVerdict::Undecided("ties above 3 %")
        } else {
            match Latch::ALL
                .into_iter()
                .find(|&c| self.share(c) >= CLASS_SHARE)
            {
                Some(class) => GateVerdict::Decided(class),
                None => GateVerdict::Undecided("no class reaches 95 %"),
            }
        }
    }
}

/// Plan 9c over the measured rows with a target. Each is judged on the frame
/// its own event names, whenever its flip showed. A request that was not
/// written, or that cannot be paired or classified, stays in the denominator
/// and is in no class. A promoted update can change the timing on its own,
/// so its frame length shows nothing about where the write latched.
fn latch_test(
    rows: &[CsvRow],
    measured_rows: &[usize],
    pairing: &Pairing,
    tol_ns: i64,
) -> LatchTest {
    let stream = pairing.stream;
    let mut t = LatchTest {
        requested: 0,
        promoted: 0,
        unpaired: 0,
        not_written: 0,
        unclassified: 0,
        counts: BTreeMap::new(),
        classified: 0,
        l0_minus_w: Vec::new(),
        l1_minus_w: Vec::new(),
        this_frame_residual: Vec::new(),
    };
    for &k in measured_rows {
        let row = &rows[k];
        if !row.has_target {
            continue;
        }
        t.requested += 1;
        let Some((e, frame)) = pairing.event_for(row.target_ns) else {
            t.unpaired += 1;
            continue;
        };
        if e.update_type != 0 {
            t.promoted += 1;
            continue;
        }
        if !e.attempted {
            t.not_written += 1;
            continue;
        }
        let window = frame
            .filter(|&j| j + 4 < stream.len() && (j + 1..=j + 4).all(|m| consecutive(stream, m)));
        let Some(j) = window else {
            t.unclassified += 1;
            continue;
        };
        let written_ns = e.lines * e.line_ps / 1000;
        let lengths: [i64; 4] =
            std::array::from_fn(|m| stream[j + m + 1].time_ns - stream[j + m].time_ns);
        let class = classify(lengths, written_ns, tol_ns);
        *t.counts.entry(class.name()).or_default() += 1;
        t.classified += 1;
        t.l0_minus_w.push(lengths[0] - written_ns);
        t.l1_minus_w.push(lengths[1] - written_ns);
        if class == Latch::ThisFrame {
            t.this_frame_residual.push(lengths[0] - written_ns);
        }
    }
    t.l0_minus_w.sort_unstable();
    t.l1_minus_w.sort_unstable();
    t.this_frame_residual.sort_unstable();
    t
}

enum Val {
    Int(i64),
    Num(f64, usize),
    Text(String),
    Na,
}

impl Val {
    fn opt(v: Option<i64>) -> Val {
        v.map_or(Val::Na, Val::Int)
    }

    fn text(&self) -> String {
        match self {
            Val::Int(v) => v.to_string(),
            Val::Num(v, prec) => format!("{v:.prec$}"),
            Val::Text(s) => s.clone(),
            Val::Na => "n/a".to_string(),
        }
    }

    fn json(&self) -> String {
        match self {
            Val::Int(v) => v.to_string(),
            Val::Num(v, prec) if v.is_finite() => format!("{v:.prec$}"),
            Val::Num(..) | Val::Na => "null".to_string(),
            Val::Text(s) => json_string(s),
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One block of the report; the text table and the JSON file are both
/// rendered from these, so they carry the same numbers.
struct Section {
    key: &'static str,
    title: String,
    rows: Vec<(String, Val)>,
}

impl Section {
    fn new(key: &'static str, title: impl Into<String>) -> Self {
        Section {
            key,
            title: title.into(),
            rows: Vec::new(),
        }
    }

    fn put(&mut self, key: impl Into<String>, value: Val) {
        self.rows.push((key.into(), value));
    }
}

fn render_text(sections: &[Section]) -> String {
    let mut text = String::new();
    for s in sections {
        text.push_str(&format!("{}\n", s.title));
        for (k, v) in &s.rows {
            text.push_str(&format!("  {k:<34} {}\n", v.text()));
        }
    }
    text
}

fn render_json(sections: &[Section]) -> String {
    let body = sections
        .iter()
        .map(|s| {
            let rows = s
                .rows
                .iter()
                .map(|(k, v)| format!("    {}: {}", json_string(k), v.json()))
                .collect::<Vec<_>>()
                .join(",\n");
            format!("  {}: {{\n{rows}\n  }}", json_string(s.key))
        })
        .collect::<Vec<_>>()
        .join(",\n");
    format!("{{\n{body}\n}}\n")
}

fn share(count: usize, total: usize) -> Val {
    if total == 0 {
        Val::Na
    } else {
        Val::Num(count as f64 / total as f64, 3)
    }
}

fn pct(sorted: &[i64], p: f64) -> Val {
    Val::opt(percentile_nearest_rank(sorted, p))
}

fn lines_of(ns: Option<i64>, line_ps: i64) -> Val {
    ns.map_or(Val::Na, |v| Val::Num(v as f64 * 1000.0 / line_ps as f64, 2))
}

fn yes_no(v: bool) -> Val {
    Val::Text(if v { "yes" } else { "no" }.to_string())
}

fn mark_word(judged: bool, ok: bool) -> &'static str {
    match (judged, ok) {
        (false, _) => "info",
        (true, true) => "pass",
        (true, false) => "fail",
    }
}

struct Inputs {
    run: KmsflipRun,
    screen: Screen,
    trace: Trace,
}

fn read_inputs(opts: &FlipqOptions) -> Result<Inputs, String> {
    let read = |path: PathBuf| {
        fs::read_to_string(&path).map_err(|e| format!("could not read {}: {e}", path.display()))
    };
    let run = parse_kmsflip(&read(opts.kmsflip.clone())?)?;
    let screen = parse_screen(&read(opts.dir.join("screen.txt"))?)?;
    let trace = parse_trace(&read(opts.dir.join("trace.txt"))?, run.header.crtc_index)?;
    Ok(Inputs { run, screen, trace })
}

/// Per-row numbers, plan 9b and 9d.
struct RowScore {
    denominator: usize,
    hits: usize,
    reanchored: usize,
    unpaired: usize,
    not_set: usize,
    off_frame: usize,
    early_show: usize,
    earliest_show: Option<i64>,
    median_abs_show: Option<i64>,
}

/// Write timing, margins, result codes and restore steps (hw arm).
struct WriteStats {
    write_ns: Vec<i64>,
    margins: Vec<i64>,
    firmware: bool,
    span_events: usize,
    results: BTreeMap<i64, usize>,
    restore_dropped_max: Option<i64>,
    restore_steps: usize,
    restore_steps_bad: usize,
}

struct Report<'a> {
    mode: Mode,
    header: &'a RunHeader,
    csv_rows: usize,
    measured_rows: usize,
    span_ns: Option<i64>,
    /// First sequence and matched measured rows of every stream.
    stream_matches: Vec<(u32, usize)>,
    kept_first_seq: Option<u32>,
    kept_frames: usize,
    flipq_events: usize,
    trace_unparsed: usize,
    lost_events: u64,
    completeness: Completeness,
    rows: RowScore,
    short_frames: usize,
    /// The shortest frame in the measured span, and the length below which
    /// a frame counts as short.
    shortest_frame_ns: Option<i64>,
    short_limit_ps: i64,
    seq_breaks: usize,
    /// Hw arm only.
    hw: Option<(LatchTest, WriteStats)>,
}

impl Report<'_> {
    fn complete(&self) -> bool {
        self.completeness.failed().is_empty()
    }

    fn mark1(&self) -> bool {
        let r = &self.rows;
        r.denominator > 0 && r.hits as f64 >= HIT_SHARE * r.denominator as f64
    }

    fn mark2(&self) -> bool {
        self.rows
            .median_abs_show
            .is_some_and(|m| m <= SHOW_MEDIAN_TOL_NS)
    }

    fn mark3(&self) -> bool {
        self.rows.early_show == 0 && self.short_frames == 0 && self.seq_breaks == 0
    }

    fn passed(&self) -> bool {
        self.complete()
            && match (self.mode, &self.hw) {
                (Mode::Score, Some(_)) => self.mark1() && self.mark2() && self.mark3(),
                (Mode::Score, None) => self.mark3(),
                (Mode::Gate, Some((latch, _))) => {
                    matches!(latch.verdict(), GateVerdict::Decided(_))
                }
                (Mode::Gate, None) => true,
            }
    }
}

pub fn run_flipq(opts: &FlipqOptions) -> Result<FlipqOutcome, String> {
    let inputs = read_inputs(opts)?;
    let report = score(&inputs, opts.mode);
    let sections = report.sections();
    if let Some(path) = &opts.json {
        fs::write(path, render_json(&sections))
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
    }
    Ok(FlipqOutcome {
        text: render_text(&sections),
        failed_conditions: report.completeness.failed(),
        passed: report.passed(),
    })
}

fn score(inputs: &Inputs, mode: Mode) -> Report<'_> {
    let Inputs { run, screen, trace } = inputs;
    let header = &run.header;
    let rows = &run.rows;
    let line_ps = header.line_ps;
    let tol_ns = MATCH_LINES * line_ps / 1000;
    let hw = header.arm == Arm::Hw;

    let streams = split_streams(&trace.frame_starts);
    let joins_per_stream: Vec<Vec<Option<usize>>> =
        streams.iter().map(|s| join_rows(rows, s)).collect();
    let matched = |joins: &Vec<Option<usize>>| {
        rows.iter()
            .zip(joins)
            .filter(|(r, j)| r.measured && j.is_some())
            .count()
    };
    let kept =
        (0..streams.len()).max_by_key(|&i| (matched(&joins_per_stream[i]), std::cmp::Reverse(i)));
    let stream: &[FrameStart] = kept.map_or(&[], |i| &streams[i]);
    let joins = kept.map_or_else(|| vec![None; rows.len()], |i| joins_per_stream[i].clone());

    let measured_rows: Vec<usize> = (0..rows.len()).filter(|&k| rows[k].measured).collect();
    // kmsflip ends the run at the first measured row shown `seconds` after the
    // first measured row was shown.
    let span_ns = match (measured_rows.first(), measured_rows.last()) {
        (Some(&first), Some(&last)) => Some(rows[last].event_ns - rows[first].event_ns),
        _ => None,
    };
    let completeness = completeness(run, screen, trace, &measured_rows, &joins, span_ns);

    // Stream frames from the one during the first measured commit to the last
    // measured row's frame start.
    let joined_measured: Vec<usize> = measured_rows.iter().filter_map(|&k| joins[k]).collect();
    let span = match (joined_measured.first(), joined_measured.last()) {
        (Some(&a), Some(&b)) => Some((a.saturating_sub(1), b)),
        _ => None,
    };

    let event_frame = frame_of_events(&trace.flipq, stream, tol_ns);
    let mut events_with_target: HashMap<i64, Vec<usize>> = HashMap::new();
    for (e, event) in trace.flipq.iter().enumerate() {
        events_with_target
            .entry(event.target_ns)
            .or_default()
            .push(e);
    }
    let pairing = Pairing {
        stream,
        joins: &joins,
        event_frame,
        events_with_target,
        flipq: &trace.flipq,
    };
    let row_score = score_rows(run, &measured_rows, &pairing);

    let short_limit_ps = (header.vtotal - MATCH_LINES) * line_ps;
    let (mut short_frames, mut seq_breaks) = (0usize, 0usize);
    let mut shortest_frame_ns: Option<i64> = None;
    if let Some((lo, hi)) = span {
        for j in lo + 1..=hi {
            let length = stream[j].time_ns - stream[j - 1].time_ns;
            shortest_frame_ns = Some(shortest_frame_ns.map_or(length, |s| s.min(length)));
            if length * 1000 < short_limit_ps {
                short_frames += 1;
            }
            if !consecutive(stream, j) {
                seq_breaks += 1;
            }
        }
    }

    let span_events: Vec<(&FlipqEvent, usize)> = match span {
        Some((lo, hi)) => trace
            .flipq
            .iter()
            .zip(&pairing.event_frame)
            .filter_map(|(e, j)| j.filter(|j| (lo..=hi).contains(j)).map(|j| (e, j)))
            .collect(),
        None => Vec::new(),
    };
    let hw_detail = hw.then(|| {
        (
            latch_test(rows, &measured_rows, &pairing, tol_ns),
            write_stats(&span_events, header, stream),
        )
    });

    Report {
        mode,
        header,
        csv_rows: rows.len(),
        measured_rows: measured_rows.len(),
        span_ns,
        stream_matches: streams
            .iter()
            .zip(&joins_per_stream)
            .map(|(st, js)| (st[0].seq, matched(js)))
            .collect(),
        kept_first_seq: stream.first().map(|f| f.seq),
        kept_frames: stream.len(),
        flipq_events: trace.flipq.len(),
        trace_unparsed: trace.unparsed,
        lost_events: trace.lost_events,
        completeness,
        rows: row_score,
        short_frames,
        shortest_frame_ns,
        short_limit_ps,
        seq_breaks,
        hw: hw_detail,
    }
}

/// Plan 9a.
fn completeness(
    run: &KmsflipRun,
    screen: &Screen,
    trace: &Trace,
    measured_rows: &[usize],
    joins: &[Option<usize>],
    span_ns: Option<i64>,
) -> Completeness {
    let header = &run.header;
    let rows = &run.rows;
    let mut checks = Vec::new();
    checks.push(check(
        "complete_line",
        match &run.complete {
            None => Some("no '# COMPLETE' line".to_string()),
            Some(c) if !c.is_last => Some("the COMPLETE line is not the last line".to_string()),
            Some(c)
                if c.frames != rows.len() as u64 || c.measured != measured_rows.len() as u64 =>
            {
                Some(format!(
                    "COMPLETE says frames={} measured={}, the CSV has {} and {}",
                    c.frames,
                    c.measured,
                    rows.len(),
                    measured_rows.len()
                ))
            }
            Some(_) => None,
        },
    ));
    checks.push(check(
        "restore_ok",
        match &run.complete {
            Some(c) if c.restore_ok => None,
            Some(_) => Some("the COMPLETE line lacks restore=ok".to_string()),
            None => Some("no COMPLETE line, so no restore=ok".to_string()),
        },
    ));
    checks.push(check(
        "frames_contiguous",
        rows.iter()
            .enumerate()
            .find(|(k, r)| r.frame != *k as u64)
            .map(|(k, r)| format!("row {k} has frame={}", r.frame)),
    ));
    checks.push(check(
        "measured_span",
        match span_ns {
            None => Some("no measured rows".to_string()),
            Some(s) if s < header.seconds_ns => Some(format!(
                "measured rows span {s} ns, the header asks for {} ns",
                header.seconds_ns
            )),
            Some(_) => None,
        },
    ));
    checks.push(check(
        "no_lost_events",
        (trace.lost_events > 0)
            .then(|| format!("trace.txt reports {} lost events", trace.lost_events)),
    ));
    checks.push(check(
        "frame_starts_readable",
        (trace.unparsed > 0).then(|| {
            format!(
                "{} drm_vblank_event lines in trace.txt have no readable crtc, seq or time",
                trace.unparsed
            )
        }),
    ));
    checks.push(check(
        "screen_match",
        (screen.card != header.card || screen.crtc_index != header.crtc_index).then(|| {
            format!(
                "screen.txt has card={} crtc_index={}, the CSV header card{} crtc_index={}",
                screen.card, screen.crtc_index, header.card, header.crtc_index
            )
        }),
    ));
    if header.arm == Arm::Hw {
        let wrong = trace
            .flipq
            .iter()
            .filter(|e| {
                e.card != i64::from(header.card) || e.crtc_index != i64::from(header.crtc_index)
            })
            .count();
        checks.push(check(
            "flipq_screen",
            if trace.flipq.is_empty() {
                Some("no amdgpu_dm_flipq events; was record run with --flipq-event?".to_string())
            } else if wrong > 0 {
                Some(format!(
                    "{wrong} of {} flipq events name another card or crtc_index than card{} crtc_index={}",
                    trace.flipq.len(),
                    header.card,
                    header.crtc_index
                ))
            } else {
                None
            },
        ));
    }
    checks.push(check(
        "targets_on_schedule",
        rows.iter()
            .enumerate()
            .find(|(k, r)| {
                let planned = header.arm != Arm::Early && *k as i64 % header.target_every == 0;
                r.has_target != planned
            })
            .map(|(k, r)| {
                format!(
                    "row {k} has has_target={}, which arm={} target_every={} does not plan",
                    u8::from(r.has_target),
                    header.arm.name(),
                    header.target_every
                )
            }),
    ));
    if header.arm == Arm::Hw {
        let mut events_with: HashMap<i64, usize> = HashMap::new();
        for e in &trace.flipq {
            *events_with.entry(e.target_ns).or_default() += 1;
        }
        let requests: Vec<&CsvRow> = rows.iter().filter(|r| r.has_target).collect();
        let mut rows_with: HashMap<i64, usize> = HashMap::new();
        for r in &requests {
            *rows_with.entry(r.target_ns).or_default() += 1;
        }
        let events_of = |r: &CsvRow| events_with.get(&r.target_ns).copied().unwrap_or(0);
        let none = requests.iter().filter(|r| events_of(r) == 0).count();
        let several = requests.iter().filter(|r| events_of(r) > 1).count();
        let shared = requests
            .iter()
            .filter(|r| rows_with[&r.target_ns] > 1)
            .count();
        let stray = trace
            .flipq
            .iter()
            .filter(|e| !rows_with.contains_key(&e.target_ns))
            .count();
        checks.push(check(
            "events_match_rows",
            (none + several + shared + stray > 0).then(|| {
                format!(
                    "of {} rows with a target, {none} have no flipq event with that target, {several} have more than one and {shared} share their target with another row; {stray} flipq events carry no row's target",
                    requests.len()
                )
            }),
        ));
        // Each request with one event of its own; the others are counted
        // above.
        let event_of: HashMap<i64, usize> = trace
            .flipq
            .iter()
            .enumerate()
            .map(|(i, e)| (e.target_ns, i))
            .collect();
        let paired: Vec<(usize, usize)> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.has_target && rows_with[&r.target_ns] == 1 && events_of(r) == 1)
            .map(|(k, r)| (k, event_of[&r.target_ns]))
            .collect();
        let mut faults: BTreeMap<usize, String> = trace
            .flipq
            .iter()
            .enumerate()
            .filter_map(|(i, e)| Some((i, e.fault(header)?)))
            .collect();
        // Result 13 means flipq switched itself off, and it stays off until
        // the next boot.
        if let Some(off_ns) = trace
            .flipq
            .iter()
            .filter(|e| e.result == 13)
            .map(|e| e.now_ns)
            .min()
        {
            for (i, e) in trace.flipq.iter().enumerate() {
                if e.result != 13 && e.now_ns > off_ns {
                    faults.entry(i).or_insert_with(|| {
                        format!("result={} after an event with result=13", e.result)
                    });
                }
            }
        }
        // The kernel handles a request after kmsflip sent it. On the flip
        // path it reads both clocks before it programs the flip, so before
        // kmsflip sees that flip and sends the next request; the report for
        // a commit that never got there can follow the flip's event.
        // rows_in_order holds the commit times to row order, so this holds
        // the events on the flip path to it as well.
        for &(k, i) in &paired {
            let e = &trace.flipq[i];
            let fault = if e.now_ns < rows[k].commit_ns {
                "now_ns is before its row's commit_ns"
            } else if e.reached_flip_path()
                && rows
                    .get(k + 1)
                    .is_some_and(|next| e.done_ns >= next.commit_ns)
            {
                "done_ns is not before the next row's commit_ns"
            } else {
                continue;
            };
            faults.entry(i).or_insert_with(|| fault.to_string());
        }
        checks.push(check(
            "events_consistent",
            faults.first_key_value().map(|(&i, fault)| {
                format!(
                    "{} of {} flipq events are not what the kernel patch writes for this run; the first has target_ns={}: {fault}",
                    faults.len(),
                    trace.flipq.len(),
                    trace.flipq[i].target_ns
                )
            }),
        ));
    } else {
        checks.push(check(
            "no_flipq_events",
            (!trace.flipq.is_empty()).then(|| {
                format!(
                    "{} flipq events in a run of the {} arm, which sets no kernel target",
                    trace.flipq.len(),
                    header.arm.name()
                )
            }),
        ));
    }
    let unjoined = joins.iter().filter(|j| j.is_none()).count();
    checks.push(check(
        "rows_joined",
        (unjoined > 0).then(|| {
            format!(
                "{unjoined} of {} rows join no single frame start",
                rows.len()
            )
        }),
    ));
    let mut last_join: Option<usize> = None;
    let mut out_of_order: Option<usize> = None;
    for (k, &j) in joins.iter().enumerate() {
        let Some(j) = j else { continue };
        if out_of_order.is_none() && last_join.is_some_and(|p| j <= p) {
            out_of_order = Some(k);
        }
        last_join = Some(j);
    }
    let commit_out_of_order = rows
        .windows(2)
        .position(|w| w[1].commit_ns <= w[0].commit_ns)
        .map(|k| format!("row {}'s commit_ns is not after the row before it", k + 1));
    checks.push(check(
        "rows_in_order",
        out_of_order
            .map(|k| format!("row {k} joins a frame start that is not after the row before it"))
            .or(commit_out_of_order),
    ));
    Completeness { checks }
}

/// Plan 9b: hits, misses and show-time errors of the measured rows.
fn score_rows(run: &KmsflipRun, measured_rows: &[usize], pairing: &Pairing) -> RowScore {
    let rows = &run.rows;
    let (stream, joins) = (pairing.stream, pairing.joins);
    let hw = run.header.arm == Arm::Hw;
    let mut r = RowScore {
        denominator: 0,
        hits: 0,
        reanchored: 0,
        unpaired: 0,
        not_set: 0,
        off_frame: 0,
        early_show: 0,
        earliest_show: None,
        median_abs_show: None,
    };
    let mut abs_show: Vec<i64> = Vec::new();
    let early_limit_ps = -(run.header.line_ps / 2 + 1_000_000);
    for &k in measured_rows {
        let row = &rows[k];
        if !row.has_target {
            continue;
        }
        r.denominator += 1;
        let Some(j) = joins[k] else { continue };
        let show_err = stream[j].time_ns - row.target_ns;
        abs_show.push(show_err.abs());
        r.earliest_show = Some(r.earliest_show.map_or(show_err, |e| e.min(show_err)));
        if show_err * 1000 < early_limit_ps {
            r.early_show += 1;
        }
        let len_err = k
            .checked_sub(1)
            .and_then(|p| joins[p])
            .map(|p| stream[j].time_ns - stream[p].time_ns - row.interval_ns);
        if row.reanchored {
            r.reanchored += 1;
        }
        let event_ok = if hw {
            match pairing.event_for(row.target_ns) {
                None => {
                    r.unpaired += 1;
                    false
                }
                Some((e, _))
                    if !matches!(e.result, RESULT_SET | RESULT_FLIP_UNSURE)
                        || e.update_type != 0 =>
                {
                    r.not_set += 1;
                    false
                }
                Some((_, frame)) => {
                    // The row showed at the end of the frame its event was
                    // written in, with no frame start missing between them.
                    let in_time = j > 0 && consecutive(stream, j) && frame == Some(j - 1);
                    if !in_time {
                        r.off_frame += 1;
                    }
                    in_time
                }
            }
        } else {
            true
        };
        if len_err.is_some_and(|e| e.abs() <= HIT_TOL_NS) && !row.reanchored && event_ok {
            r.hits += 1;
        }
    }
    abs_show.sort_unstable();
    r.median_abs_show = percentile_nearest_rank(&abs_show, 50.0);
    r
}

fn write_stats(
    span_events: &[(&FlipqEvent, usize)],
    header: &RunHeader,
    stream: &[FrameStart],
) -> WriteStats {
    let attempted: Vec<&FlipqEvent> = span_events
        .iter()
        .map(|(e, _)| *e)
        .filter(|e| e.attempted)
        .collect();
    let mut write_ns: Vec<i64> = attempted.iter().map(|e| e.done_ns - e.now_ns).collect();
    write_ns.sort_unstable();
    // Frame end counted from sync start, which lies (vtotal - vsync_start)
    // lines before the next picture start.
    let picture_offset = header.vtotal - header.vsync_start;
    let mut margins: Vec<i64> = attempted
        .iter()
        .map(|e| e.frame_start_ns + (e.lines - picture_offset) * e.line_ps / 1000 - e.done_ns)
        .collect();
    margins.sort_unstable();
    let mut results: BTreeMap<i64, usize> = BTreeMap::new();
    for (e, _) in span_events {
        *results.entry(e.result).or_default() += 1;
    }
    let mut ordered: Vec<(i64, usize)> = span_events
        .iter()
        .map(|(e, j)| (e.restore_seq_before, *j))
        .collect();
    ordered.sort_by_key(|&(_, j)| j);
    let restore_steps_bad = ordered
        .windows(2)
        .filter(|w| {
            let frames = i64::from(stream[w[1].1].seq.wrapping_sub(stream[w[0].1].seq));
            w[1].0 - w[0].0 != frames
        })
        .count();
    WriteStats {
        firmware: attempted.iter().any(|e| e.route == 2 || e.route == 3),
        write_ns,
        margins,
        span_events: span_events.len(),
        results,
        restore_dropped_max: span_events.iter().map(|(e, _)| e.restore_dropped).max(),
        restore_steps: ordered.len().saturating_sub(1),
        restore_steps_bad,
    }
}

impl Report<'_> {
    fn sections(&self) -> Vec<Section> {
        let header = self.header;
        let mode = self.mode;
        let hw = self.hw.is_some();
        let complete = self.complete();
        let failed = self.completeness.failed();
        let r = &self.rows;

        let mut sections = Vec::new();
        let mut s = Section::new(
            "run",
            format!(
                "frametrace flipq: {} mode, {} arm",
                mode.name(),
                header.arm.name()
            ),
        );
        s.put("mode", Val::Text(mode.name().to_string()));
        s.put("arm", Val::Text(header.arm.name().to_string()));
        s.put("card", Val::Int(i64::from(header.card)));
        s.put("connector", Val::Text(header.connector.clone()));
        s.put("crtc_index", Val::Int(i64::from(header.crtc_index)));
        s.put("line_ps", Val::Int(header.line_ps));
        s.put("seconds_ns", Val::Int(header.seconds_ns));
        s.put("csv_rows", Val::Int(self.csv_rows as i64));
        s.put("measured_rows", Val::Int(self.measured_rows as i64));
        s.put("measured_span_ns", Val::opt(self.span_ns));
        s.put("vblank_streams", Val::Int(self.stream_matches.len() as i64));
        s.put(
            "stream_matches",
            Val::Text(
                self.stream_matches
                    .iter()
                    .map(|(seq, n)| format!("{seq}:{n}"))
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        );
        s.put(
            "kept_stream_first_seq",
            Val::opt(self.kept_first_seq.map(i64::from)),
        );
        s.put("kept_stream_frames", Val::Int(self.kept_frames as i64));
        s.put("flipq_events", Val::Int(self.flipq_events as i64));
        s.put("trace_unparsed", Val::Int(self.trace_unparsed as i64));
        s.put("lost_events", Val::Int(self.lost_events as i64));
        sections.push(s);

        let mut s = Section::new(
            "completeness",
            if complete {
                "completeness: complete".to_string()
            } else {
                format!("completeness: INCOMPLETE, failed {}", failed.join(", "))
            },
        );
        s.put(
            "completeness",
            Val::Text(if complete { "complete" } else { "incomplete" }.to_string()),
        );
        s.put(
            "failed",
            Val::Text(if complete {
                "none".to_string()
            } else {
                failed.join(",")
            }),
        );
        for c in &self.completeness.checks {
            s.put(
                c.name,
                Val::Text(match &c.failure {
                    None => "ok".to_string(),
                    Some(why) => format!("FAILED: {why}"),
                }),
            );
        }
        sections.push(s);

        let judged = mode == Mode::Score;
        let reference = if hw {
            ""
        } else {
            "; marks 1 and 2 are reference only"
        };
        let mut s = Section::new(
            "marks",
            if judged {
                format!("pass marks, score mode{reference}")
            } else {
                "pass marks, information only in gate mode".to_string()
            },
        );
        let mark_12 = |ok: bool| {
            if judged && !hw {
                "reference"
            } else {
                mark_word(judged && hw, ok)
            }
        };
        s.put("mark1_hits", Val::Int(r.hits as i64));
        s.put("mark1_rows", Val::Int(r.denominator as i64));
        s.put("mark1_share", share(r.hits, r.denominator));
        s.put("mark1", Val::Text(mark_12(self.mark1()).to_string()));
        s.put("reanchored_rows", Val::Int(r.reanchored as i64));
        if hw {
            s.put("unpaired_rows", Val::Int(r.unpaired as i64));
            s.put("not_set_rows", Val::Int(r.not_set as i64));
            s.put("off_frame_rows", Val::Int(r.off_frame as i64));
        }
        s.put(
            "mark2_median_abs_show_error_ns",
            Val::opt(r.median_abs_show),
        );
        s.put("mark2", Val::Text(mark_12(self.mark2()).to_string()));
        s.put("mark3_early_show", Val::Int(r.early_show as i64));
        s.put("mark3_earliest_show_error_ns", Val::opt(r.earliest_show));
        s.put("mark3_short_frames", Val::Int(self.short_frames as i64));
        s.put("mark3_shortest_frame_ns", Val::opt(self.shortest_frame_ns));
        s.put(
            "mark3_short_limit_ns",
            Val::Num(self.short_limit_ps as f64 / 1000.0, 3),
        );
        s.put("mark3_seq_breaks", Val::Int(self.seq_breaks as i64));
        s.put(
            "mark3",
            Val::Text(mark_word(judged, self.mark3()).to_string()),
        );
        s.put("mark4", Val::Text(mark_word(judged, complete).to_string()));
        sections.push(s);

        if let Some((latch, write)) = &self.hw {
            sections.push(latch_section(latch, judged, header.line_ps, complete));
            sections.push(write_section(write, latch));
        }

        let mut s = Section::new("outcome", "outcome");
        s.put(
            "result",
            Val::Text(
                if !complete {
                    "incomplete"
                } else if self.passed() {
                    "pass"
                } else {
                    "fail"
                }
                .to_string(),
            ),
        );
        sections.push(s);
        sections
    }
}

fn latch_section(latch: &LatchTest, judged: bool, line_ps: i64, complete: bool) -> Section {
    let mut s = Section::new(
        "latch",
        if judged {
            "latch test, information only in score mode"
        } else {
            "latch test"
        },
    );
    s.put("latch_requested", Val::Int(latch.requested as i64));
    s.put("latch_promoted", Val::Int(latch.promoted as i64));
    s.put("latch_judged", Val::Int(latch.judged() as i64));
    s.put("latch_classified", Val::Int(latch.classified as i64));
    s.put("latch_unpaired", Val::Int(latch.unpaired as i64));
    s.put("latch_not_written", Val::Int(latch.not_written as i64));
    s.put("latch_unclassified", Val::Int(latch.unclassified as i64));
    for class in Latch::ALL {
        s.put(
            format!("{}_share", class.name()),
            share(latch.count(class), latch.judged()),
        );
    }
    s.put(
        "l0_minus_w_median_lines",
        lines_of(percentile_nearest_rank(&latch.l0_minus_w, 50.0), line_ps),
    );
    s.put(
        "l1_minus_w_median_lines",
        lines_of(percentile_nearest_rank(&latch.l1_minus_w, 50.0), line_ps),
    );
    // An incomplete start decides nothing (plan 9a), whatever its rows say.
    let (verdict, reason) = match latch.verdict() {
        _ if !complete => ("undecided", "the start is incomplete"),
        GateVerdict::Decided(c) => (c.name(), "-"),
        GateVerdict::Undecided(why) => ("undecided", why),
    };
    s.put("latch_verdict", Val::Text(verdict.to_string()));
    s.put("latch_verdict_reason", Val::Text(reason.to_string()));
    s
}

fn write_section(w: &WriteStats, latch: &LatchTest) -> Section {
    let mut s = Section::new("write", "write timing");
    s.put("write_events", Val::Int(w.write_ns.len() as i64));
    s.put("write_time_p50_ns", pct(&w.write_ns, 50.0));
    s.put("write_time_p99_ns", pct(&w.write_ns, 99.0));
    s.put("write_time_p999_ns", pct(&w.write_ns, 99.9));
    s.put(
        "write_time_p999_under_150us",
        match percentile_nearest_rank(&w.write_ns, 99.9) {
            Some(v) => Val::Text(mark_word(true, v < WRITE_P999_LIMIT_NS).to_string()),
            None => Val::Na,
        },
    );
    s.put("margin_p1_ns", pct(&w.margins, 1.0));
    s.put("margin_p50_ns", pct(&w.margins, 50.0));
    s.put(
        "margin_kind",
        Val::Text(
            if w.firmware {
                "upper bound (firmware route)"
            } else {
                "direct"
            }
            .to_string(),
        ),
    );
    for (code, n) in &w.results {
        s.put(format!("result_{code}_share"), share(*n, w.span_events));
    }
    s.put("restore_dropped_max", Val::opt(w.restore_dropped_max));
    s.put("restore_steps", Val::Int(w.restore_steps as i64));
    s.put("restore_steps_bad", Val::Int(w.restore_steps_bad as i64));
    s.put(
        "restore_steps_exact",
        yes_no(w.restore_steps > 0 && w.restore_steps_bad == 0),
    );
    s.put(
        "this_frame_residual_p50_ns",
        pct(&latch.this_frame_residual, 50.0),
    );
    s.put(
        "this_frame_residual_p99_ns",
        pct(&latch.this_frame_residual, 99.0),
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A written request on a mode slow enough for the kernel's 1 s cap on
    /// the span to change the frame length: 0.1 ms a line.
    fn slow_mode_write(lines: i64) -> FlipqEvent {
        FlipqEvent {
            card: 1,
            crtc_index: 0,
            target_ns: 3 * NS_PER_S,
            frame_start_ns: 0,
            now_ns: 1000,
            done_ns: 2000,
            line_ps: 100_000_000_000,
            lines,
            vmin: 5,
            vmax: 50,
            result: RESULT_SET,
            attempted: true,
            route: 2,
            fams2: 1,
            otg_line: 0,
            hw_frame_before: 7,
            hw_frame_after: 7,
            vblank_count: 7,
            restore_seq_before: 7,
            restore_seq_after: 7,
            restore_dropped: 0,
            update_type: 0,
            keepout_line: 0,
        }
    }

    #[test]
    fn the_span_to_the_target_is_capped_at_one_second() {
        // 1 s of the 3 s span is 10 lines; all of it would be 30.
        assert_eq!(slow_mode_write(10).length_fault(3 * NS_PER_S, 0), None);
        assert!(slow_mode_write(30).length_fault(3 * NS_PER_S, 0).is_some());
    }
}
