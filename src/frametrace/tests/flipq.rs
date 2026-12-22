use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

// DP-1 2560x1440 at 360 Hz: htotal 2720, clock 1,690,000 kHz.
const LINE_PS: i64 = 1_609_467;
const VTOTAL: i64 = 1726;
/// The screen's frame length range in lines, as the kernel prints it.
const VMIN: i64 = 1726;
const VMAX: i64 = 12944;
const T0: i64 = 1_000_000_000_000;
const SEQ0: u32 = 5000;
const G2_MS: [f64; 5] = [3.2, 4.0, 5.5, 4.7, 3.6];

#[derive(Clone, Copy)]
enum Display {
    /// The frame on screen takes the length written `delay` frames earlier.
    Applies(usize),
    /// Every frame ends at the shortest length, whatever was written.
    Ignores,
    /// Every frame takes the length written for it plus this many ns.
    Slow(i64),
}

/// A second card's 60 Hz CRTC with the same index: its frame start numbered
/// `seq` is at `time_ns`, and the others follow every 16.67 ms both ways.
#[derive(Clone, Copy)]
struct OtherCard {
    seq: u32,
    time_ns: i64,
}

const OTHER_PERIOD_NS: i64 = 16_666_667;

/// One made-up run: kmsflip flips every frame, and the commit for row i is
/// written during frame i (which starts at start[i]) and shows at start[i+1].
struct Sim {
    pattern_ms: Vec<f64>,
    display: Display,
    warmup: usize,
    measured: usize,
    complete: bool,
    lost_line: bool,
    flipq_crtc: u32,
    early_at: Option<usize>,
    result1_at: Option<usize>,
    /// This row's flipq event carries this result code; the write still
    /// happens.
    result_code_at: Option<(usize, u8)>,
    /// Rows the kernel skipped: result=10 update_type=2, no write, and no
    /// frame start, line or counter values.
    skipped: Vec<usize>,
    /// This row's flipq event names the frame start before its own.
    event_names_frame_before_at: Option<usize>,
    /// This CSV row carries the target of the row before it and has no flipq
    /// event of its own.
    target_of_row_before_at: Option<usize>,
    /// This CSV row says has_target=0 with empty target fields, though its
    /// flipq event is in the trace.
    hide_target_at: Option<usize>,
    second_card: bool,
    arm: &'static str,
    target_every: usize,
    seconds: i64,
    restore: &'static str,
    /// End the rows the way kmsflip does: at the first measured row shown at
    /// least `seconds` after the first measured row; `measured` is ignored.
    kmsflip_stop: bool,
    other_card: Option<OtherCard>,
    /// Rows whose flipq event says update_type=2 (DC installed a new state
    /// with the flip); their write is lost and the frame ends at the
    /// shortest length.
    promoted: Vec<usize>,
    /// From this frame start on, every sequence number is one higher, so one
    /// number never appears.
    seq_skip_at: Option<usize>,
    /// One extra frame-start line with the sequence of this frame start,
    /// 1 ms after it.
    repeat_at: Option<usize>,
    /// From this row on, the frame index is one higher.
    frame_skip_at: Option<usize>,
    /// Rows whose flipq event says result=1 attempted=0; nothing is written
    /// and the frame ends at the shortest length.
    not_written: Vec<usize>,
    /// This row's commit leaves no flipq event.
    drop_event_at: Option<usize>,
    /// This row's flipq event names a target 1 us later than the row's.
    wrong_target_at: Option<usize>,
    /// This row's event_ns is 50 us off, so it joins no frame start.
    shift_event_at: Option<usize>,
    /// This row repeats the event_ns and seq of the row before it.
    duplicate_row_at: Option<usize>,
}

impl Sim {
    fn new(pattern_ms: &[f64], display: Display) -> Self {
        Sim {
            pattern_ms: pattern_ms.to_vec(),
            display,
            warmup: 20,
            measured: 400,
            complete: true,
            lost_line: false,
            flipq_crtc: 0,
            early_at: None,
            result1_at: None,
            result_code_at: None,
            skipped: Vec::new(),
            event_names_frame_before_at: None,
            target_of_row_before_at: None,
            hide_target_at: None,
            second_card: false,
            arm: "hw",
            target_every: 1,
            seconds: 1,
            restore: "ok",
            kmsflip_stop: false,
            other_card: None,
            promoted: Vec::new(),
            seq_skip_at: None,
            repeat_at: None,
            frame_skip_at: None,
            not_written: Vec::new(),
            drop_event_at: None,
            wrong_target_at: None,
            shift_event_at: None,
            duplicate_row_at: None,
        }
    }

    /// kmsflip's rule: a target when frame % N == 0, counted over every
    /// frame, and the pattern advances once per targeted flip.
    fn interval(&self, row: usize) -> Option<i64> {
        (self.arm != "early" && row % self.target_every == 0).then(|| {
            let ms = self.pattern_ms[(row / self.target_every) % self.pattern_ms.len()];
            (ms * 1e6).round() as i64
        })
    }

    fn written_lines(&self, row: usize) -> Option<i64> {
        self.interval(row)
            .map(|iv| (iv * 1000 + LINE_PS / 2) / LINE_PS)
    }

    fn seq(&self, frame_start: usize) -> u32 {
        let skip = self.seq_skip_at.is_some_and(|m| frame_start >= m);
        SEQ0 + frame_start as u32 + u32::from(skip)
    }

    /// Frame starts for `rows` rows plus four more frames.
    fn starts_for(&self, rows: usize) -> Vec<i64> {
        let ns = |lines: i64| lines * LINE_PS / 1000;
        let written = |row: usize| {
            (row < rows
                && !self.promoted.contains(&row)
                && !self.not_written.contains(&row)
                && !self.skipped.contains(&row))
            .then(|| self.written_lines(row))
            .flatten()
        };
        let mut start = vec![T0];
        for i in 0..rows + 4 {
            let length = if self.early_at == Some(i) {
                ns(1500)
            } else {
                match self.display {
                    Display::Applies(d) if i >= d => ns(written(i - d).unwrap_or(VTOTAL)),
                    Display::Slow(extra) => ns(written(i).unwrap_or(VTOTAL)) + extra,
                    _ => ns(VTOTAL),
                }
            };
            start.push(start[i] + length);
        }
        start
    }

    /// Returns the row count and the frame starts.
    fn starts(&self) -> (usize, Vec<i64>) {
        if !self.kmsflip_stop {
            let n = self.warmup + self.measured;
            return (n, self.starts_for(n));
        }
        let probe = self.starts_for(self.warmup + 100_000);
        let end = probe[self.warmup + 1] + self.seconds * 1_000_000_000;
        let last = (self.warmup..)
            .find(|&i| probe[i + 1] >= end)
            .expect("the run ends");
        (last + 1, self.starts_for(last + 1))
    }

    /// kmsflip's header line, in its write_header format.
    fn header(&self) -> String {
        let pattern: Vec<String> = self
            .pattern_ms
            .iter()
            .map(|ms| format!("{ms:.3}"))
            .collect();
        format!(
            "# kmsflip version=2 arm={} targets=relative target_every={} card=/dev/dri/card1 connector=DP-1 crtc_id=83 crtc_index=0 mode=2560x1440@360 htotal=2720 vtotal={VTOTAL} vdisplay=1440 vsync_start=1443 vsync_end=1448 clock_khz=1690000 lead_ns=470000 render_ns=1000000 seconds={} warmup={} token=none pattern_ms={}\n",
            self.arm,
            self.target_every,
            self.seconds,
            self.warmup,
            pattern.join(",")
        )
    }

    /// Returns (kmsflip CSV, trace.txt).
    fn build(&self) -> (String, String) {
        let (n, start) = self.starts();
        let mut csv = self.header();
        csv.push_str("frame,measured,has_target,interval_ns,target_ns,commit_ns,event_ns,event_exact,seq,error_ns,reanchored\n");
        let mut trace: Vec<(i64, String)> = Vec::new();
        for i in 0..n {
            if self.arm == "sw" && i == self.warmup {
                let samples = (0..i).filter(|&k| self.interval(k).is_some()).count();
                csv.push_str(&format!("# calibrated lead_ns=470000 samples={samples}\n"));
            }
            let interval = self.interval(i);
            let target = interval.map_or(0, |iv| start[i] + iv);
            let hidden = self.hide_target_at == Some(i);
            let copied = self.target_of_row_before_at == Some(i);
            let csv_target = match (hidden, copied) {
                (true, _) => 0,
                (_, true) => start[i - 1] + self.interval(i - 1).expect("a target"),
                _ => target,
            };
            let csv_interval = if hidden { None } else { interval };
            // The frame start this row's flip is shown at.
            let shown = i + 1 - usize::from(self.duplicate_row_at == Some(i));
            let event = start[shown] + i64::from(self.shift_event_at == Some(i)) * 50_000;
            let frame = i + usize::from(self.frame_skip_at.is_some_and(|m| i >= m));
            csv.push_str(&format!(
                "{frame},{},{},{},{csv_target},{},{event},1,{},{},0\n",
                u8::from(i >= self.warmup),
                u8::from(csv_interval.is_some()),
                csv_interval.unwrap_or(0),
                start[i] + 1_000_000,
                self.seq(shown),
                csv_interval.map_or(0, |_| event - csv_target)
            ));
            if interval.is_none() || self.arm != "hw" {
                continue;
            }
            if self.drop_event_at == Some(i) || copied {
                continue;
            }
            let not_written = self.not_written.contains(&i);
            let event_target = target + i64::from(self.wrong_target_at == Some(i)) * 1000;
            let now = start[i] + 1_000_100;
            if self.skipped.contains(&i) {
                trace.push((
                    now,
                    format!(
                        "  kmsflip-4321    [007] d..1.  {}: amdgpu_dm_flipq: card=1 crtc_index={} target_ns={event_target} frame_start_ns=0 now_ns={now} done_ns={now} line_ps=0 lines=0 vmin=0 vmax=0 result=10 attempted=0 route=0 fams2=0 otg_line=0 hw_frame_before=0 hw_frame_after=0 vblank_count=0 restore_seq_before=0 restore_seq_after=0 restore_dropped=0 update_type=2 keepout_line=0\n",
                        ts(now),
                        self.flipq_crtc
                    ),
                ));
                continue;
            }
            let result = match self.result_code_at {
                Some((at, code)) if at == i => code,
                _ => u8::from(self.result1_at == Some(i) || not_written),
            };
            let named = i - usize::from(self.event_names_frame_before_at == Some(i));
            // What dm_flipq_program works out and prints for this request.
            let raw = ((event_target - start[named]) * 1000 + LINE_PS / 2) / LINE_PS;
            let lines = raw.clamp(VMIN, VMAX);
            let result = match (result, raw) {
                (0, r) if r < VMIN => 3,
                (0, r) if r > VMAX => 4,
                _ => result,
            };
            let attempted = [0, 3, 4, 7, 11, 12].contains(&result);
            trace.push((
                now,
                format!(
                    "  kmsflip-4321    [007] d..1.  {}: amdgpu_dm_flipq: card=1 crtc_index={} target_ns={event_target} frame_start_ns={} now_ns={now} done_ns={} line_ps={LINE_PS} lines={lines} vmin={VMIN} vmax={VMAX} result={} attempted={} route={} fams2=1 otg_line=904 hw_frame_before={i} hw_frame_after={i} vblank_count={} restore_seq_before={} restore_seq_after={} restore_dropped=0 update_type={} keepout_line=1701\n",
                    ts(now),
                    self.flipq_crtc,
                    start[named],
                    now + i64::from(attempted) * 40_000,
                    result,
                    u8::from(attempted),
                    2 * u8::from(attempted),
                    self.seq(i),
                    100 + i,
                    100 + i,
                    2 * u8::from(self.promoted.contains(&i))
                ),
            ));
        }
        if self.complete {
            csv.push_str(&format!(
                "# COMPLETE frames={n} measured={} restore={}\n",
                n - self.warmup,
                self.restore
            ));
        }
        for (k, &t) in start.iter().enumerate() {
            trace.push((t, vblank(t, self.seq(k))));
        }
        if let Some(m) = self.repeat_at {
            trace.push((
                start[m] + 1_000_000,
                vblank(start[m] + 1_000_000, self.seq(m)),
            ));
        }
        if let Some(other) = self.other_card {
            let end = start[n + 4];
            let back = (other.time_ns - T0) / OTHER_PERIOD_NS;
            let mut t = other.time_ns - back * OTHER_PERIOD_NS;
            let mut seq = other.seq - back as u32;
            while t < end {
                trace.push((t, vblank(t, seq)));
                t += OTHER_PERIOD_NS;
                seq += 1;
            }
        }
        if self.second_card {
            let mut t = T0 + 3_000_000;
            let mut seq = 70_000;
            while t < start[n + 4] {
                trace.push((t, vblank(t, seq)));
                t += 16_666_667;
                seq += 1;
            }
        }
        if self.lost_line {
            trace.push((start[n / 2], "CPU:3 [LOST 12 EVENTS]\n".to_string()));
        }
        trace.sort_by_key(|(t, _)| *t);
        (csv, trace.into_iter().map(|(_, l)| l).collect())
    }
}

fn ts(time_ns: i64) -> String {
    format!(
        "{}.{:06}",
        time_ns / 1_000_000_000,
        (time_ns % 1_000_000_000) / 1_000
    )
}

fn vblank(time_ns: i64, seq: u32) -> String {
    format!(
        "  <idle>-0    [003] d.h1.  {}: drm_vblank_event: crtc=0, seq={seq}, time={time_ns}, high-prec=true\n",
        ts(time_ns)
    )
}

struct Run {
    output: Output,
    dir: PathBuf,
}

impl Run {
    fn stdout(&self) -> String {
        String::from_utf8_lossy(&self.output.stdout).into_owned()
    }

    fn code(&self) -> i32 {
        self.output.status.code().expect("exit code")
    }

    fn value(&self, key: &str) -> String {
        let out = self.stdout();
        out.lines()
            .find_map(|l| {
                let mut parts = l.split_whitespace();
                (parts.next() == Some(key)).then(|| parts.collect::<Vec<_>>().join(" "))
            })
            .unwrap_or_else(|| panic!("no {key} in:\n{out}"))
    }
}

fn run(name: &str, sim: &Sim, mode: &str) -> Run {
    let (csv, trace) = sim.build();
    run_files(name, &csv, &trace, mode)
}

fn run_files(name: &str, csv: &str, trace: &str, mode: &str) -> Run {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("flipq-{name}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create dir");
    fs::write(
        dir.join("screen.txt"),
        "card=1 connector=DP-1 crtc_index=0 crtc_id=83\n",
    )
    .expect("screen.txt");
    fs::write(dir.join("trace.txt"), trace).expect("trace.txt");
    fs::write(dir.join("kmsflip.csv"), csv).expect("kmsflip.csv");
    let output = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .arg("flipq")
        .arg(&dir)
        .arg("--kmsflip")
        .arg(dir.join("kmsflip.csv"))
        .args(["--mode", mode, "--json"])
        .arg(dir.join("score.json"))
        .output()
        .expect("run flipq");
    Run { output, dir }
}

#[test]
fn write_applied_to_the_frame_on_screen_is_this_frame_and_passes() {
    let sim = Sim::new(&G2_MS, Display::Applies(0));
    let gate = run("this-gate", &sim, "gate");
    assert_eq!(gate.code(), 0, "{}", gate.stdout());
    assert_eq!(gate.value("completeness"), "complete");
    assert_eq!(gate.value("latch_verdict"), "this_frame");
    assert_eq!(gate.value("this_frame_share"), "1.000");
    assert_eq!(gate.value("latch_requested"), "400");
    assert_eq!(gate.value("latch_classified"), "400");

    let score = run("this-score", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("off_frame_rows"), "0");
    assert_eq!(score.value("mark1_hits"), "400");
    assert_eq!(score.value("mark1_rows"), "400");
    for mark in ["mark1", "mark2", "mark3", "mark4"] {
        assert_eq!(score.value(mark), "pass", "{mark}");
    }
    // The shortest requested frame is 3.2 ms, written as 1988 lines; a frame
    // is short below vtotal - 2 lines.
    assert_eq!(score.value("mark3_shortest_frame_ns"), "3199620");
    assert_eq!(score.value("mark3_short_limit_ns"), "2774721.108");
    // The 4.0 ms rows are written as 2485 lines, 3999525 ns: no row shows
    // further ahead of its target than those 475 ns.
    assert_eq!(score.value("mark3_earliest_show_error_ns"), "-475");
    assert_eq!(score.value("restore_steps_exact"), "yes");
    assert_eq!(score.value("result_0_share"), "1.000");
    assert_eq!(score.value("write_time_p999_ns"), "40000");
    assert_eq!(score.value("margin_kind"), "upper bound (firmware route)");
    assert_eq!(score.value("result"), "pass");
}

#[test]
fn json_file_carries_the_table_numbers() {
    let sim = Sim::new(&G2_MS, Display::Applies(0));
    let gate = run("json", &sim, "gate");
    let json = fs::read_to_string(gate.dir.join("score.json")).expect("score.json");
    assert!(json.contains("\"latch_verdict\": \"this_frame\""), "{json}");
    assert!(json.contains("\"latch_classified\": 400"), "{json}");
    assert!(json.contains("\"mark1_share\": 1.000"), "{json}");
    assert!(json.trim_start().starts_with('{') && json.trim_end().ends_with('}'));
}

#[test]
fn write_applied_one_frame_late_is_one_late_and_fails_the_marks() {
    let sim = Sim::new(&G2_MS, Display::Applies(1));
    let gate = run("one-late-gate", &sim, "gate");
    assert_eq!(gate.code(), 0, "{}", gate.stdout());
    assert_eq!(gate.value("latch_verdict"), "one_late");
    assert_eq!(gate.value("one_late_share"), "1.000");

    let score = run("one-late-score", &sim, "score");
    assert_eq!(score.code(), 4, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("mark1"), "fail");
    assert_eq!(score.value("result"), "fail");
}

#[test]
fn ignored_write_is_none() {
    let sim = Sim::new(&G2_MS, Display::Ignores);
    let gate = run("ignored", &sim, "gate");
    assert_eq!(gate.code(), 0, "{}", gate.stdout());
    assert_eq!(gate.value("latch_verdict"), "none");
    assert_eq!(gate.value("none_share"), "1.000");
}

#[test]
fn three_value_pattern_three_frames_late_ties_and_is_undecided() {
    // With a period of 3, the length written now equals the one written three
    // frames earlier, so L0 and L3 both match.
    let sim = Sim::new(&[3.2, 4.0, 5.5], Display::Applies(3));
    let gate = run("tie", &sim, "gate");
    assert_eq!(gate.code(), 4, "{}", gate.stdout());
    assert_eq!(gate.value("latch_verdict"), "undecided");
    assert_eq!(gate.value("latch_verdict_reason"), "ties above 3 %");
    assert_eq!(gate.value("tie_share"), "1.000");
}

#[test]
fn csv_without_complete_line_is_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.complete = false;
    let score = run("no-complete", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "incomplete");
    assert!(score.value("failed").contains("complete_line"));
    assert!(score.value("complete_line").starts_with("FAILED"));
    assert_eq!(score.value("result"), "incomplete");
    let stderr = String::from_utf8_lossy(&score.output.stderr);
    assert!(stderr.contains("complete_line"), "{stderr}");
}

#[test]
fn lost_trace_events_make_the_run_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.lost_line = true;
    let score = run("lost", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "no_lost_events");
    assert_eq!(score.value("lost_events"), "12");
}

#[test]
fn flipq_events_on_another_crtc_make_the_run_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.flipq_crtc = 1;
    let gate = run("wrong-crtc", &sim, "gate");
    assert_eq!(gate.code(), 3, "{}", gate.stdout());
    assert_eq!(gate.value("failed"), "flipq_screen");
}

#[test]
fn one_early_frame_start_fails_mark_3() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.early_at = Some(200);
    let score = run("early", &sim, "score");
    assert_eq!(score.code(), 4, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("mark3_short_frames"), "1");
    assert_eq!(score.value("mark3_shortest_frame_ns"), "2414200");
    assert_eq!(score.value("mark3_early_show"), "1");
    // Row 200 asked for 3.2 ms and its frame ran 1500 lines, 2414200 ns.
    assert_eq!(score.value("mark3_earliest_show_error_ns"), "-785800");
    assert_eq!(score.value("mark3"), "fail");
    // One miss in 400 rows still leaves mark 1 at 99.75 %.
    assert_eq!(score.value("mark1_hits"), "399");
    assert_eq!(score.value("mark1"), "pass");
}

#[test]
fn paired_event_with_result_late_counts_as_a_miss() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.result1_at = Some(250);
    let score = run("result1", &sim, "score");
    assert_eq!(score.value("mark1_hits"), "399");
    assert_eq!(score.value("mark1_rows"), "400");
    assert_eq!(score.value("not_set_rows"), "1");
}

#[test]
fn second_card_with_the_same_crtc_index_is_split_off() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.second_card = true;
    let score = run("two-cards", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("vblank_streams"), "2");
    assert_eq!(score.value("kept_stream_first_seq"), SEQ0.to_string());
    assert_eq!(score.value("mark3_seq_breaks"), "0");
    assert_eq!(score.value("result"), "pass");
}

#[test]
fn flipq_help_describes_every_option() {
    let out = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["flipq", "--help"])
        .output()
        .expect("run");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    for needle in ["--kmsflip", "--mode", "--json", "Exit code", "undecided"] {
        assert!(text.contains(needle), "flipq help lacks {needle}");
    }
    let top = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .arg("--help")
        .output()
        .expect("run");
    let top = String::from_utf8_lossy(&top.stdout);
    assert!(top.contains("frametrace flipq DIR"), "{top}");
    assert!(top.contains("--flipq-event"), "{top}");
}

#[test]
fn flipq_without_mode_is_a_usage_error() {
    let out = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["flipq", "somewhere", "--kmsflip", "x.csv"])
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--mode"));
}

#[test]
fn flipq_event_without_a_contract_key_is_an_error() {
    let sim = Sim::new(&G2_MS, Display::Applies(0));
    let (csv, trace) = sim.build();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("flipq-missing-key-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create dir");
    fs::write(
        dir.join("screen.txt"),
        "card=1 connector=DP-1 crtc_index=0 crtc_id=83\n",
    )
    .expect("screen.txt");
    fs::write(
        dir.join("trace.txt"),
        trace.replacen(" update_type=0", "", 1),
    )
    .expect("trace");
    fs::write(dir.join("kmsflip.csv"), csv).expect("csv");
    let out = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .arg("flipq")
        .arg(&dir)
        .arg("--kmsflip")
        .arg(dir.join("kmsflip.csv"))
        .args(["--mode", "gate"])
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("has no update_type="), "{stderr}");
}

fn assert_only_our_stream_is_kept(score: &Run, sim: &Sim) {
    let (n, start) = sim.starts();
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("vblank_streams"), "2");
    assert_eq!(score.value("kept_stream_first_seq"), SEQ0.to_string());
    assert_eq!(score.value("kept_stream_frames"), start.len().to_string());
    assert_eq!(score.value("mark1_hits"), (n - sim.warmup).to_string());
    assert_eq!(score.value("mark3_seq_breaks"), "0");
    assert_eq!(score.value("mark3_short_frames"), "0");
    assert_eq!(score.value("result"), "pass");
}

#[test]
fn second_card_counter_overtaken_mid_run_keeps_our_stream() {
    // The other card's counter starts 30 ahead; ours runs about four times
    // faster, so it passes the other one during the measured rows.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.other_card = Some(OtherCard {
        seq: SEQ0 + 30,
        time_ns: T0 + 3_000_000,
    });
    let score = run("overtaken", &sim, "score");
    assert_only_our_stream_is_kept(&score, &sim);
}

#[test]
fn second_card_with_an_equal_counter_stays_apart() {
    // The other card's frame start 220 comes 0.2 ms after or before ours.
    for offset in [200_000, -200_000] {
        let mut sim = Sim::new(&G2_MS, Display::Applies(0));
        let (_, start) = sim.starts();
        sim.other_card = Some(OtherCard {
            seq: SEQ0 + 220,
            time_ns: start[220] + offset,
        });
        let score = run("equal-counter", &sim, "score");
        assert_only_our_stream_is_kept(&score, &sim);
    }
}

#[test]
fn second_card_first_frame_start_a_few_counts_ahead_stays_apart() {
    // The other card's first frame start is 0.2 ms after our third one, with
    // a counter three ahead: the step is allowed, the time per step is not.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    let (_, start) = sim.starts();
    sim.other_card = Some(OtherCard {
        seq: SEQ0 + 5,
        time_ns: start[2] + 200_000,
    });
    let score = run("first-frame-ahead", &sim, "score");
    assert_only_our_stream_is_kept(&score, &sim);
}

#[test]
fn dropped_frame_start_number_fails_mark_3() {
    // The counter skips one number, so that frame start never appears; every
    // row still joins its frame start.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.seq_skip_at = Some(250);
    let score = run("seq-gap", &sim, "score");
    assert_eq!(score.code(), 4, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("vblank_streams"), "1");
    assert_eq!(score.value("mark3_seq_breaks"), "1");
    assert_eq!(score.value("mark3"), "fail");
    assert_eq!(score.value("result"), "fail");
}

#[test]
fn repeated_frame_start_sequence_fails_mark_3() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.repeat_at = Some(250);
    let score = run("seq-repeat", &sim, "score");
    assert_eq!(score.code(), 4, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("vblank_streams"), "1");
    assert_eq!(score.value("mark3_seq_breaks"), "1");
    assert_eq!(score.value("mark3"), "fail");
    assert_eq!(score.value("result"), "fail");
}

#[test]
fn promoted_updates_are_left_out_of_the_latch_test_and_are_misses() {
    // Ten measured rows whose update DC promoted; their frames show the
    // stock length, which the latch test would otherwise class as none.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.promoted = (100..110).collect();
    let gate = run("promoted-gate", &sim, "gate");
    assert_eq!(gate.code(), 0, "{}", gate.stdout());
    assert_eq!(gate.value("latch_requested"), "400");
    assert_eq!(gate.value("latch_promoted"), "10");
    assert_eq!(gate.value("latch_judged"), "390");
    assert_eq!(gate.value("latch_classified"), "390");
    assert_eq!(gate.value("this_frame_share"), "1.000");
    assert_eq!(gate.value("none_share"), "0.000");
    assert_eq!(gate.value("latch_verdict"), "this_frame");

    let score = run("promoted-score", &sim, "score");
    assert_eq!(score.value("mark1_rows"), "400");
    assert_eq!(score.value("mark1_hits"), "390");
    assert_eq!(score.value("not_set_rows"), "10");
}

#[test]
fn restore_not_ok_in_the_complete_line_is_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.restore = "vrr-only";
    let score = run("restore", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "restore_ok");
    assert_eq!(score.value("complete_line"), "ok");
    assert!(score.value("restore_ok").starts_with("FAILED"));
}

#[test]
fn non_contiguous_frame_indexes_are_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.frame_skip_at = Some(100);
    let score = run("frame-gap", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "frames_contiguous");
    assert_eq!(
        score.value("frames_contiguous"),
        "FAILED: row 100 has frame=101"
    );
}

#[test]
fn measured_span_shorter_than_seconds_is_incomplete() {
    // 400 measured rows of 3.2 to 5.5 ms span under 2.2 s.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.seconds = 5;
    let score = run("short-span", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "measured_span");
}

#[test]
fn sw_arm_marks_1_and_2_are_reference_only() {
    // Every frame lasts 300 us longer than planned, so every row misses on
    // length and shows 300 us late; only mark 3 is judged in the sw arm.
    let mut sim = Sim::new(&G2_MS, Display::Slow(300_000));
    sim.arm = "sw";
    let score = run("sw", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("mark1_rows"), "400");
    assert_eq!(score.value("mark1_hits"), "0");
    assert_eq!(score.value("mark1"), "reference");
    assert_eq!(score.value("mark2"), "reference");
    let median: i64 = score
        .value("mark2_median_abs_show_error_ns")
        .parse()
        .expect("median");
    // The written length is rounded to whole lines: at most half a line off.
    assert!((median - 300_000).abs() <= LINE_PS / 2000, "{median}");
    assert_eq!(score.value("mark3"), "pass");
    assert_eq!(score.value("result"), "pass");

    sim.arm = "hw";
    let hw = run("sw-as-hw", &sim, "score");
    assert_eq!(hw.code(), 4, "{}", hw.stdout());
    assert_eq!(hw.value("mark1"), "fail");
    assert_eq!(hw.value("mark2"), "fail");
}

#[test]
fn early_arm_has_no_targets_and_reference_marks() {
    let mut sim = Sim::new(&G2_MS, Display::Ignores);
    sim.arm = "early";
    let score = run("early-arm", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("completeness"), "complete");
    assert_eq!(score.value("mark1_rows"), "0");
    assert_eq!(score.value("mark1"), "reference");
    assert_eq!(score.value("mark2_median_abs_show_error_ns"), "n/a");
    assert_eq!(score.value("mark2"), "reference");
    assert_eq!(score.value("mark3"), "pass");
    assert_eq!(score.value("result"), "pass");
}

#[test]
fn target_every_8_scores_only_the_targeted_rows() {
    // Measured rows are 20 to 419; the targeted ones are 24, 32, ..., 416.
    let mut sim = Sim::new(&[6.0, 4.0], Display::Applies(0));
    sim.target_every = 8;
    let gate = run("every8-gate", &sim, "gate");
    assert_eq!(gate.code(), 0, "{}", gate.stdout());
    assert_eq!(gate.value("latch_requested"), "50");
    assert_eq!(gate.value("latch_classified"), "50");
    assert_eq!(gate.value("this_frame_share"), "1.000");
    assert_eq!(gate.value("latch_verdict"), "this_frame");

    let score = run("every8-score", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("mark1_rows"), "50");
    assert_eq!(score.value("mark1_hits"), "50");
    assert_eq!(score.value("unpaired_rows"), "0");
    assert_eq!(score.value("result"), "pass");
}

#[test]
fn kmsflip_output_and_its_stop_rule_are_accepted_exactly() {
    // Header, column line, rows and COMPLETE line in kmsflip's formats, with
    // its defaults (warmup 120, token none) and its stop rule.
    let mut sim = Sim::new(&[6.0, 4.0], Display::Applies(0));
    sim.target_every = 8;
    sim.warmup = 120;
    sim.kmsflip_stop = true;
    let (csv, trace) = sim.build();
    let score = run_files("kmsflip", &csv, &trace, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("measured_span"), "ok");
    assert_eq!(score.value("result"), "pass");

    // Without its last row the run is short of the full measured span,
    // which kmsflip counts from the first measured row's event_ns.
    let mut lines: Vec<&str> = csv.lines().collect();
    let complete = lines.pop().expect("COMPLETE line");
    let (n, _) = sim.starts();
    assert_eq!(
        complete,
        format!(
            "# COMPLETE frames={n} measured={} restore=ok",
            n - sim.warmup
        )
    );
    lines.pop();
    let fewer = format!(
        "{}\n# COMPLETE frames={} measured={} restore=ok\n",
        lines.join("\n"),
        n - 1,
        n - 1 - sim.warmup
    );
    let short = run_files("kmsflip-short", &fewer, &trace, "score");
    assert_eq!(short.code(), 3, "{}", short.stdout());
    // The trace still holds the dropped row's flipq event.
    assert_eq!(short.value("failed"), "measured_span,events_match_rows");
}

#[test]
fn sw_arm_calibrated_line_is_read_as_a_comment() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.arm = "sw";
    let (csv, _) = sim.build();
    assert!(csv.contains("\n# calibrated lead_ns=470000 samples=20\n20,1,"));
    let score = run("sw-calibrated", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("csv_rows"), "420");
}

#[test]
fn requests_that_were_not_written_stay_in_the_latch_denominator() {
    // Every second measured request comes back LATE with nothing written;
    // the written half lands on its own frame. Half is not a verdict.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.not_written = (20..420).step_by(2).collect();
    let gate = run("half-late", &sim, "gate");
    assert_eq!(gate.code(), 4, "{}", gate.stdout());
    assert_eq!(gate.value("completeness"), "complete");
    assert_eq!(gate.value("latch_requested"), "400");
    assert_eq!(gate.value("latch_judged"), "400");
    assert_eq!(gate.value("latch_not_written"), "200");
    assert_eq!(gate.value("latch_classified"), "200");
    assert_eq!(gate.value("this_frame_share"), "0.500");
    assert_eq!(gate.value("latch_verdict"), "undecided");
    assert_eq!(gate.value("latch_verdict_reason"), "no class reaches 95 %");
}

#[test]
fn fewer_than_fifty_requested_frames_is_undecided() {
    // 49 written requests and nothing else: measured rows 20 to 411, with
    // targets on 24, 32, ..., 408.
    let mut sim = Sim::new(&[6.0, 4.0], Display::Applies(0));
    sim.target_every = 8;
    sim.measured = 392;
    let gate = run("forty-nine", &sim, "gate");
    assert_eq!(gate.code(), 4, "{}", gate.stdout());
    assert_eq!(gate.value("completeness"), "complete");
    assert_eq!(gate.value("latch_requested"), "49");
    assert_eq!(gate.value("this_frame_share"), "1.000");
    assert_eq!(gate.value("latch_verdict"), "undecided");
    assert_eq!(
        gate.value("latch_verdict_reason"),
        "fewer than 50 requested frames"
    );
}

#[test]
fn a_request_without_its_flipq_event_makes_the_run_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.drop_event_at = Some(200);
    let gate = run("no-event", &sim, "gate");
    assert_eq!(gate.code(), 3, "{}", gate.stdout());
    assert_eq!(gate.value("failed"), "events_match_rows");
    assert_eq!(
        gate.value("events_match_rows"),
        "FAILED: of 420 rows with a target, 1 have no flipq event with that target, 0 have more than one and 0 share their target with another row; 0 flipq events carry no row's target"
    );
    assert_eq!(gate.value("latch_unpaired"), "1");
    // An incomplete start decides nothing, though 399 of 400 landed.
    assert_eq!(gate.value("this_frame_share"), "0.998");
    assert_eq!(gate.value("latch_verdict"), "undecided");
    assert_eq!(
        gate.value("latch_verdict_reason"),
        "the start is incomplete"
    );
}

#[test]
fn a_flipq_event_with_another_target_is_a_miss_and_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.wrong_target_at = Some(200);
    let score = run("wrong-target", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "events_match_rows");
    assert_eq!(
        score.value("events_match_rows"),
        "FAILED: of 420 rows with a target, 1 have no flipq event with that target, 0 have more than one and 0 share their target with another row; 1 flipq events carry no row's target"
    );
    assert_eq!(score.value("unpaired_rows"), "1");
    assert_eq!(score.value("mark1_rows"), "400");
    assert_eq!(score.value("mark1_hits"), "399");
    assert_eq!(score.value("latch_unpaired"), "1");
}

#[test]
fn a_warm_up_row_that_joins_no_frame_start_is_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.shift_event_at = Some(5);
    let score = run("warmup-unjoined", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "rows_joined");
    assert_eq!(
        score.value("rows_joined"),
        "FAILED: 1 of 420 rows join no single frame start"
    );
}

#[test]
fn two_rows_on_one_frame_start_are_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.duplicate_row_at = Some(200);
    let score = run("row-reuse", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "rows_in_order");
    assert_eq!(score.value("rows_joined"), "ok");
    assert_eq!(
        score.value("rows_in_order"),
        "FAILED: row 200 joins a frame start that is not after the row before it"
    );
}

#[test]
fn incomplete_gate_run_reports_an_undecided_latch_verdict() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.complete = false;
    let gate = run("incomplete-gate", &sim, "gate");
    assert_eq!(gate.code(), 3, "{}", gate.stdout());
    assert_eq!(gate.value("this_frame_share"), "1.000");
    assert_eq!(gate.value("latch_verdict"), "undecided");
    assert_eq!(
        gate.value("latch_verdict_reason"),
        "the start is incomplete"
    );
    let json = fs::read_to_string(gate.dir.join("score.json")).expect("score.json");
    assert!(json.contains("\"latch_verdict\": \"undecided\""), "{json}");
}

#[test]
fn two_rows_claiming_one_flipq_event_are_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.target_of_row_before_at = Some(200);
    let gate = run("shared-target", &sim, "gate");
    assert_eq!(gate.code(), 3, "{}", gate.stdout());
    assert_eq!(gate.value("failed"), "events_match_rows");
    assert_eq!(
        gate.value("events_match_rows"),
        "FAILED: of 420 rows with a target, 0 have no flipq event with that target, 0 have more than one and 2 share their target with another row; 0 flipq events carry no row's target"
    );
    assert_eq!(gate.value("latch_verdict"), "undecided");
}

#[test]
fn a_request_hidden_from_the_csv_is_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.hide_target_at = Some(200);
    let score = run("hidden-target", &sim, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(
        score.value("failed"),
        "targets_on_schedule,events_match_rows"
    );
    assert_eq!(
        score.value("targets_on_schedule"),
        "FAILED: row 200 has has_target=0, which arm=hw target_every=1 does not plan"
    );
    assert_eq!(
        score.value("events_match_rows"),
        "FAILED: of 419 rows with a target, 0 have no flipq event with that target, 0 have more than one and 0 share their target with another row; 1 flipq events carry no row's target"
    );
    assert_eq!(score.value("mark1_rows"), "399");
}

#[test]
fn the_latch_test_judges_a_write_on_the_frame_its_event_names() {
    // Row 200's show time joins no frame start, as when its flip showed
    // somewhere else. Its write still names its frame, so it is classified.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.shift_event_at = Some(200);
    let gate = run("latch-own-frame", &sim, "gate");
    assert_eq!(gate.value("failed"), "rows_joined");
    assert_eq!(gate.value("latch_unpaired"), "0");
    assert_eq!(gate.value("latch_classified"), "400");
    assert_eq!(gate.value("this_frame_share"), "1.000");
}

#[test]
fn a_skipped_commit_is_left_out_of_the_latch_test() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.skipped = vec![150, 160, 170, 180, 190, 200];
    let gate = run("skipped", &sim, "gate");
    assert_eq!(gate.code(), 0, "{}", gate.stdout());
    assert_eq!(gate.value("latch_requested"), "400");
    assert_eq!(gate.value("latch_promoted"), "6");
    assert_eq!(gate.value("latch_judged"), "394");
    assert_eq!(gate.value("latch_unpaired"), "0");
    assert_eq!(gate.value("this_frame_share"), "1.000");
    assert_eq!(gate.value("latch_verdict"), "this_frame");
}

#[test]
fn a_flip_the_kernel_was_unsure_of_counts_by_when_it_showed() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.result_code_at = Some((200, 12));
    let score = run("unsure", &sim, "score");
    assert_eq!(score.code(), 0, "{}", score.stdout());
    assert_eq!(score.value("mark1_hits"), "400");
    assert_eq!(score.value("not_set_rows"), "0");

    // Result 11: DC refused the flip, whatever the times look like.
    sim.result_code_at = Some((200, 11));
    let refused = run("refused", &sim, "score");
    assert_eq!(refused.value("mark1_hits"), "399");
    assert_eq!(refused.value("not_set_rows"), "1");
}

#[test]
fn a_write_made_during_another_frame_is_a_miss() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.event_names_frame_before_at = Some(200);
    let score = run("off-frame", &sim, "score");
    assert_eq!(score.value("events_match_rows"), "ok");
    assert_eq!(score.value("mark1_hits"), "399");
    assert_eq!(score.value("off_frame_rows"), "1");
    assert_eq!(score.value("not_set_rows"), "0");
}

/// The trace with the flipq event of row `at` rewritten by `edit`.
fn with_event_of_row(trace: &str, at: usize, edit: impl Fn(&str) -> String) -> String {
    let mut seen = 0;
    trace
        .lines()
        .map(|line| {
            let is_event = line.contains("amdgpu_dm_flipq:");
            let out = if is_event && seen == at {
                edit(line)
            } else {
                line.to_string()
            };
            seen += usize::from(is_event);
            out + "\n"
        })
        .collect()
}

fn target_of(line: &str) -> &str {
    let rest = line.split_once(" target_ns=").expect("target_ns").1;
    rest.split_once(' ').expect("field end").0
}

fn score_error(name: &str, csv: &str, trace: &str) -> String {
    let run = run_files(name, csv, trace, "gate");
    assert_eq!(run.code(), 1, "{}", run.stdout());
    String::from_utf8_lossy(&run.output.stderr).into_owned()
}

/// The value of ` key=` in a trace line.
fn field(line: &str, key: &str) -> i64 {
    let rest = line
        .split_once(&format!(" {key}="))
        .unwrap_or_else(|| panic!("no {key} in {line}"))
        .1;
    let end = rest.find(' ').unwrap_or(rest.len());
    rest[..end].parse().expect("a number")
}

/// The trace line with ` key=` set to `value`.
fn with_field(line: &str, key: &str, value: &str) -> String {
    line.replacen(
        &format!(" {key}={}", field(line, key)),
        &format!(" {key}={value}"),
        1,
    )
}

/// The trace line with its two kernel clock readings moved by `by` ns.
fn moved(line: &str, by: i64) -> String {
    let now = field(line, "now_ns") + by;
    let done = field(line, "done_ns") + by;
    with_field(
        &with_field(line, "now_ns", &now.to_string()),
        "done_ns",
        &done.to_string(),
    )
}

#[test]
fn flipq_events_that_trade_targets_are_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    sim.not_written = vec![150, 160, 170, 180, 190, 200];
    let (csv, trace) = sim.build();
    // A warm-up write and a measured request that was not written trade
    // targets: every target still has one row and one event.
    let events: Vec<&str> = trace
        .lines()
        .filter(|l| l.contains("amdgpu_dm_flipq:"))
        .collect();
    let (warm, late) = (5, 200);
    let (warm_target, late_target) = (target_of(events[warm]), target_of(events[late]));
    let traded = with_event_of_row(&trace, warm, |l| with_field(l, "target_ns", late_target));
    let traded = with_event_of_row(&traded, late, |l| with_field(l, "target_ns", warm_target));
    let gate = run_files("traded-targets", &csv, &traded, "gate");
    assert_eq!(gate.code(), 3, "{}", gate.stdout());
    assert_eq!(gate.value("events_match_rows"), "ok");
    assert_eq!(gate.value("failed"), "events_consistent");
    assert!(
        gate.value("events_consistent")
            .starts_with("FAILED: 2 of 420 flipq events"),
        "{}",
        gate.stdout()
    );
    assert_eq!(gate.value("latch_verdict"), "undecided");

    let untouched = run_files("untraded-targets", &csv, &trace, "gate");
    assert_eq!(untouched.value("events_consistent"), "ok");
}

#[test]
fn a_flipq_field_outside_its_range_is_an_error() {
    let sim = Sim::new(&G2_MS, Display::Applies(0));
    let (csv, trace) = sim.build();
    let at = sim.warmup + 200;
    let line_ps = format!(" line_ps={LINE_PS} ");
    let cases: [(&str, &str, &str, &str); 10] = [
        (
            "unsure-unwritten",
            " result=0 attempted=1",
            " result=12 attempted=0",
            "result=12 with attempted=0 is not a pair the kernel writes",
        ),
        (
            "late-written",
            " result=0 attempted=1",
            " result=1 attempted=1",
            "result=1 with attempted=1 is not a pair the kernel writes",
        ),
        (
            "unknown-result",
            " result=0 ",
            " result=14 ",
            "result=14 is not 0 to 13",
        ),
        (
            "update-type",
            " update_type=0",
            " update_type=-1",
            "update_type=-1 is not 0 to 2",
        ),
        (
            "long-line",
            &line_ps,
            " line_ps=9000000000000000 ",
            "line_ps=9000000000000000 is not 0 to 65535000000000",
        ),
        // The kernel prints every field as a number.
        (
            "empty-line-time",
            &line_ps,
            " line_ps= ",
            "line_ps= is not 0 to 65535000000000",
        ),
        (
            "empty-length",
            " vmin=1726 ",
            " vmin= ",
            "vmin= is not 0 to 65535",
        ),
        (
            "negative-range",
            " vmax=12944 ",
            " vmax=-12944 ",
            "vmax=-12944 is not 0 to 65535",
        ),
        // The kernel prints each field once.
        (
            "field-twice",
            " update_type=0",
            " update_type=0 update_type=2",
            "has update_type= twice",
        ),
        (
            "attempted-flag",
            " attempted=1 ",
            " attempted=2 ",
            "attempted=2 is not 0 to 1",
        ),
    ];
    for (name, from, to, message) in cases {
        let edited = with_event_of_row(&trace, at, |l| {
            assert!(l.contains(from), "{name}: {l}");
            l.replacen(from, to, 1)
        });
        let stderr = score_error(name, &csv, &edited);
        assert!(stderr.contains(message), "{name}: {stderr}");
    }

    // A line time that passes one multiplication and overflows the next.
    let edited = with_event_of_row(&trace, at, |l| {
        with_field(&with_field(l, "lines", "1"), "line_ps", "40000000000000000")
    });
    let stderr = score_error("margin-overflow", &csv, &edited);
    assert!(
        stderr.contains("line_ps=40000000000000000 is not 0 to 65535000000000"),
        "{stderr}"
    );
    let edited = with_event_of_row(&trace, at, |l| with_field(l, "frame_start_ns", "-5"));
    let stderr = score_error("negative-start", &csv, &edited);
    assert!(stderr.contains("frame_start_ns=-5 is not 0 to"), "{stderr}");
}

/// The line of a written request, as the kernel would print it had it
/// given up with `result` before any write.
fn given_up(line: &str, result: &str) -> String {
    let line = line.replacen(
        " result=0 attempted=1",
        &format!(" result={result} attempted=0"),
        1,
    );
    let now = field(&line, "now_ns").to_string();
    with_field(&with_field(&line, "done_ns", &now), "route", "0")
}

/// Scores `trace` in gate mode and returns the fault events_consistent names.
fn inconsistent(name: &str, csv: &str, trace: &str) -> String {
    let gate = run_files(name, csv, trace, "gate");
    assert_eq!(gate.code(), 3, "{name}: {}", gate.stdout());
    assert_eq!(gate.value("failed"), "events_consistent", "{name}");
    assert_eq!(gate.value("latch_verdict"), "undecided", "{name}");
    gate.value("events_consistent")
}

#[test]
fn a_flipq_event_that_disagrees_with_its_request_is_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    let (written, unwritten, skipped) = (200, 210, 220);
    sim.not_written = vec![unwritten];
    sim.skipped = vec![skipped];
    let (csv, trace) = sim.build();
    let clean = run_files("consistent", &csv, &trace, "gate");
    assert_eq!(clean.code(), 0, "{}", clean.stdout());
    assert_eq!(clean.value("events_consistent"), "ok");

    type Edit = fn(&str) -> String;
    let cases: [(&str, usize, Edit, &str); 25] = [
        // The kernel holds the length at vmin or above before any write.
        (
            "set-without-a-length",
            written,
            |l| with_field(l, "lines", "0"),
            "lines=0 result=0, where target_ns and frame_start_ns give",
        ),
        (
            "length-off-by-one",
            written,
            |l| with_field(l, "lines", &(field(l, "lines") + 1).to_string()),
            "result=0, where target_ns and frame_start_ns give",
        ),
        (
            "clamp-not-needed",
            written,
            |l| l.replacen(" result=0 ", " result=3 ", 1),
            "result=3, where target_ns and frame_start_ns give",
        ),
        (
            "range-upside-down",
            written,
            |l| with_field(l, "vmax", "1000"),
            "vmin=1726 vmax=1000 is not a range",
        ),
        (
            "range-from-zero",
            written,
            |l| with_field(l, "vmin", "0"),
            "vmin=0 vmax=12944 is not a range",
        ),
        // A target at or before the frame start is late before any length
        // is worked out.
        (
            "late-at-the-frame-start-with-a-length",
            unwritten,
            |l| with_field(l, "frame_start_ns", &field(l, "target_ns").to_string()),
            "for a target that is not after frame_start_ns",
        ),
        // A medium update never reaches the flip path.
        (
            "medium-update-on-the-flip-path",
            unwritten,
            |l| with_field(l, "update_type", "1"),
            "update_type=1 on a commit that reached the flip path",
        ),
        (
            "another-mode",
            written,
            |l| with_field(l, "line_ps", &(LINE_PS + 1).to_string()),
            "line_ps=1609468, the mode in the CSV header gives 1609467",
        ),
        (
            "done-before-now",
            written,
            |l| with_field(l, "done_ns", &(field(l, "now_ns") - 1).to_string()),
            "done_ns is before now_ns",
        ),
        (
            "unwritten-with-a-write-time",
            unwritten,
            |l| with_field(l, "done_ns", &(field(l, "now_ns") + 40_000).to_string()),
            "nothing was written, yet done_ns is not now_ns",
        ),
        (
            "given-up-with-a-length",
            written,
            |l| given_up(l, "9"),
            "result=9 with lines=",
        ),
        (
            "plain-flip-called-skipped",
            written,
            |l| given_up(l, "10"),
            "result=10 on the flip path with lines=",
        ),
        (
            "skipped-with-a-flip-result",
            skipped,
            |l| l.replacen(" result=10 ", " result=2 ", 1),
            "result=2 with line_ps=0",
        ),
        (
            "skipped-with-a-length",
            skipped,
            |l| with_field(l, "lines", "2000"),
            "line_ps=0 with a frame start, length or range",
        ),
        (
            "target-not-after-its-frame",
            written,
            |l| with_field(l, "frame_start_ns", &field(l, "target_ns").to_string()),
            "result=0 for a target that is not after frame_start_ns",
        ),
        // A counter that moved across the write makes the result 7.
        (
            "raced-write-called-set",
            written,
            |l| {
                with_field(
                    l,
                    "hw_frame_after",
                    &(field(l, "hw_frame_after") + 1).to_string(),
                )
            },
            "result=0 although a counter differs across the write",
        ),
        (
            "restore-ran-during-a-set",
            written,
            |l| {
                let after = field(l, "restore_seq_after") + 1;
                with_field(l, "restore_seq_after", &after.to_string())
            },
            "result=0 although a counter differs across the write",
        ),
        (
            "unwritten-with-a-route",
            unwritten,
            |l| with_field(l, "route", "2"),
            "attempted=0 with route=2",
        ),
        (
            "written-without-a-route",
            written,
            |l| with_field(l, "route", "0"),
            "attempted=1 with route=0",
        ),
        (
            "written-without-a-line-reading",
            written,
            |l| with_field(l, "otg_line", "-1"),
            "result=0 with otg_line=-1",
        ),
        // The kernel refuses a write once the frame's sync has begun, which
        // is 283 lines before the next picture start in this mode.
        (
            "written-after-sync-began",
            written,
            |l| {
                let sync_start =
                    field(l, "frame_start_ns") + (field(l, "lines") - 283) * LINE_PS / 1000;
                moved(l, sync_start + 1 - field(l, "now_ns"))
            },
            "result=0 although the frame's sync had begun: now_ns is 1 ns past it",
        ),
        (
            "written-with-the-line-past-the-length",
            written,
            |l| with_field(l, "otg_line", &(field(l, "lines") + 1).to_string()),
            "result=0 although the frame's sync had begun",
        ),
        (
            "skipped-with-a-route",
            skipped,
            |l| with_field(l, "route", "2"),
            "line_ps=0 with a value only the flip path reads",
        ),
        // The two below agree with themselves; only the row's clock shows
        // that the kernel did not handle this request then.
        (
            "handled-before-it-was-sent",
            unwritten,
            |l| moved(l, -200),
            "now_ns is before its row's commit_ns",
        ),
        (
            "handled-after-the-next-request",
            unwritten,
            |l| moved(l, 5_000_000),
            "done_ns is not before the next row's commit_ns",
        ),
    ];
    for (name, at, edit, fault) in cases {
        let edited = with_event_of_row(&trace, at, edit);
        assert_ne!(edited, trace, "{name}");
        let found = inconsistent(name, &csv, &edited);
        assert!(
            found.starts_with("FAILED: 1 of 420 flipq events") && found.contains(fault),
            "{name}: {found}"
        );
    }

    // The report for a commit that never reached the flip path is written
    // after the flip's event can go out, so it may follow the next request.
    let late_report = with_event_of_row(&trace, skipped, |l| moved(l, 5_000_000));
    let gate = run_files("late-skipped-report", &csv, &late_report, "gate");
    assert_eq!(gate.value("events_consistent"), "ok");

    // A request is late exactly when the frame's sync is too near, so a
    // late event may show the line already past the length it worked out.
    let late_line = with_event_of_row(&trace, unwritten, |l| {
        with_field(l, "otg_line", &(field(l, "lines") + 1).to_string())
    });
    let gate = run_files("late-with-the-line-past", &csv, &late_line, "gate");
    assert_eq!(gate.value("events_consistent"), "ok");

    // Result 13 means flipq switched itself off until the next boot, so no
    // later request can be written.
    let went_off = with_event_of_row(&trace, skipped, |l| {
        l.replacen(" result=10 ", " result=13 ", 1)
    });
    let found = inconsistent("writes-after-flipq-went-off", &csv, &went_off);
    assert!(
        found.starts_with("FAILED: 199 of 420 flipq events")
            && found.contains("result=0 after an event with result=13"),
        "{found}"
    );
}

#[test]
fn a_frame_start_line_the_scorer_cannot_read_is_incomplete() {
    let sim = Sim::new(&G2_MS, Display::Applies(0));
    let (csv, trace) = sim.build();
    let far = vblank(9_100_000_000_000_000_000, 70_000_000);
    let gate = run_files("far-frame-start", &csv, &format!("{trace}{far}"), "gate");
    assert_eq!(gate.code(), 3, "{}", gate.stdout());
    assert_eq!(gate.value("trace_unparsed"), "1");
    assert_eq!(gate.value("failed"), "frame_starts_readable");
    assert_eq!(gate.value("latch_verdict"), "undecided");

    let clean = run_files("readable-frame-starts", &csv, &trace, "gate");
    assert_eq!(clean.value("frame_starts_readable"), "ok");
}

#[test]
fn a_warm_up_write_copied_onto_an_unwritten_request_is_incomplete() {
    // The first measured request was not written. Its event is replaced by
    // a copy of the last warm-up write that carries its target and a clock
    // 1 us later, which would count it as one more write that matched.
    let mut sim = Sim::new(&G2_MS, Display::Applies(0));
    let first = sim.warmup;
    sim.not_written = vec![first];
    let (csv, trace) = sim.build();
    let events: Vec<&str> = trace
        .lines()
        .filter(|l| l.contains("amdgpu_dm_flipq:"))
        .collect();
    let (source, target) = (events[first - 1], target_of(events[first]));
    let copied = with_event_of_row(&trace, first, |_| {
        moved(&with_field(source, "target_ns", target), 1000)
    });
    inconsistent("copied-warm-up-write", &csv, &copied);

    let untouched = run_files("no-copy", &csv, &trace, "gate");
    assert_eq!(untouched.value("events_consistent"), "ok");
}

#[test]
fn flipq_events_in_a_run_without_kernel_targets_are_incomplete() {
    let hw = Sim::new(&G2_MS, Display::Applies(0));
    let event = hw
        .build()
        .1
        .lines()
        .find(|l| l.contains("amdgpu_dm_flipq:"))
        .expect("an event")
        .to_string();
    let mut sim = Sim::new(&G2_MS, Display::Slow(300_000));
    sim.arm = "sw";
    let (csv, trace) = sim.build();
    let score = run_files(
        "sw-with-events",
        &csv,
        &format!("{trace}{event}\n"),
        "score",
    );
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "no_flipq_events");

    let clean = run_files("sw-without-events", &csv, &trace, "score");
    assert_eq!(clean.value("no_flipq_events"), "ok");
}

/// The CSV with column `column` of data row `row` set to `value`.
fn with_csv_field(csv: &str, row: usize, column: usize, value: &str) -> String {
    let mut seen = 0;
    csv.lines()
        .map(|line| {
            let is_row = line.starts_with(|c: char| c.is_ascii_digit());
            let out = if is_row && seen == row {
                let mut fields: Vec<&str> = line.split(',').collect();
                fields[column] = value;
                fields.join(",")
            } else {
                line.to_string()
            };
            seen += usize::from(is_row);
            out + "\n"
        })
        .collect()
}

#[test]
fn rows_committed_out_of_order_are_incomplete() {
    let mut sim = Sim::new(&G2_MS, Display::Slow(300_000));
    sim.arm = "sw";
    let (csv, trace) = sim.build();
    let commit_ns = 5;
    let before: Vec<&str> = csv
        .lines()
        .filter(|l| l.starts_with(|c: char| c.is_ascii_digit()))
        .nth(199)
        .expect("row 199")
        .split(',')
        .collect();
    let edited = with_csv_field(&csv, 200, commit_ns, before[commit_ns]);
    let score = run_files("commit-order", &edited, &trace, "score");
    assert_eq!(score.code(), 3, "{}", score.stdout());
    assert_eq!(score.value("failed"), "rows_in_order");
    assert_eq!(
        score.value("rows_in_order"),
        "FAILED: row 200's commit_ns is not after the row before it"
    );
}

#[test]
fn a_header_or_row_number_outside_its_range_is_an_error() {
    let sim = Sim::new(&G2_MS, Display::Applies(0));
    let (csv, trace) = sim.build();
    let headers = [
        (
            "wide-mode",
            " htotal=2720 ",
            " htotal=70000 ",
            "kmsflip header htotal=70000 is above 65535",
        ),
        (
            "tall-mode",
            " vtotal=1726 ",
            " vtotal=9000000000000000000 ",
            "kmsflip header vtotal=9000000000000000000 is above 65535",
        ),
        (
            "no-line-time",
            " htotal=2720 vtotal=1726 vdisplay=1440 vsync_start=1443 vsync_end=1448 clock_khz=1690000 ",
            " htotal=1 vtotal=1726 vdisplay=1440 vsync_start=1443 vsync_end=1448 clock_khz=4294967295 ",
            "gives a line time of 0 ps",
        ),
    ];
    for (name, from, to, message) in headers {
        assert!(csv.contains(from), "{name}");
        let stderr = score_error(name, &csv.replacen(from, to, 1), &trace);
        assert!(stderr.contains(message), "{name}: {stderr}");
    }
    let (interval_ns, target_ns) = (3, 4);
    for (name, column, value) in [
        ("long-interval", interval_ns, "9007199254740993"),
        ("far-target", target_ns, "9223372036854775807"),
        ("negative-target", target_ns, "-1"),
    ] {
        let stderr = score_error(name, &with_csv_field(&csv, 200, column, value), &trace);
        assert!(
            stderr.contains(&format!("is not 0 to 9007199254740992: {value:?}")),
            "{name}: {stderr}"
        );
    }
}
