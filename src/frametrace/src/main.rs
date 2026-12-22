use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use frametrace::analyse::{run_analyse, AnalyseOptions, DEFAULT_PERIOD_NS};
use frametrace::flipgap::{run_flipgap, FlipgapOptions, OptcChoice, DEFAULT_MIN_GAP_NS};
use frametrace::flipq::{run_flipq, FlipqOptions, Mode};
use frametrace::record::{run_record, RecordOptions};

const TOP_HELP: &str = "\
frametrace records kernel frame-timing trace events and prints frame-interval statistics.

Usage:
  frametrace record --out DIR [options]
  frametrace analyse DIR [options]
  frametrace flipgap DIR [options]
  frametrace flipq DIR --kmsflip FILE --mode gate|score [options]

record switches on a few trace events, copies what they produce to DIR, and
always switches them off again. Run it as root.
analyse reads a folder made by record and prints statistics for one screen.
flipgap reads a folder made by 'record --flip-events' and prints the time from
flip programming to the next frame start.
flipq scores a kmsflip run against a folder made by 'record --flipq-event'.

Run 'frametrace <subcommand> --help' for full details.

record options: --out DIR (required, output folder), --seconds N (how long to
record, default 60), --connector NAME (connected connector to record),
--card N (DRM card number), --commit-events (also record commit tail events),
--flip-events (also record flip programming and the firmware flip probe),
--flipq-event (also record the flipq test kernel's event), --ready-file PATH
(created once tracing is on), --tracefs PATH, --debugfs PATH, --sysfs-drm
PATH, --kallsyms PATH (kernel roots and files; tests point them at fakes),
--help.

analyse options: DIR (recording folder), --from-ns A and --to-ns B (window in
nanoseconds), --period-ns P (refresh period, default 2777778), --csv FILE
(write one row per frame), --help.

flipgap options: DIR, --from-ns A and --to-ns B (window), --optc N (optc
instance), --min-gap-ns G (default 2800000), --csv FILE, --help.

flipq options: DIR, --kmsflip FILE (kmsflip CSV), --mode gate|score, --json
FILE (write the same numbers as JSON), --help.
";

const RECORD_HELP: &str = "\
Usage: frametrace record --out DIR [--seconds N] [--connector NAME] [--card N]
                          [--commit-events] [--flip-events] [--flipq-event]
                          [--ready-file PATH] [--tracefs PATH] [--debugfs PATH]
                          [--sysfs-drm PATH] [--kallsyms PATH]

Record frame-timing trace events for one screen. Run as root. On exit (normal,
error, Ctrl-C or SIGTERM) every tracefs setting it changed is put back.

WARNING: record uses the kernel's global trace buffer. It clears that buffer
when it starts and reads it empty while it runs. When it ends it stops tracing
for a moment to read the rest, then puts the earlier settings back. A trace
another tool is collecting is lost, and events that were already switched on
land in trace.txt. Save any trace you need first and run nothing
else that uses tracefs at the same time. trace.txt can name other processes on
the machine: read it before you share it.

Options:
  --out DIR            Folder to write screen.txt, trace.txt, meta.txt and a
                       formats/ folder into. Must not exist or must be empty.
  --seconds N          How long to record, in seconds (default 60). Ctrl-C or
                       SIGTERM stops early.
  --connector NAME     Which connected connector to record (for example DP-1).
                       Default: the only connected connector on the card; if
                       several are connected this option is required.
  --card N             DRM card number to use (for example 1). Default: the
                       card whose total VRAM matches the RX 9070 XT.
  --commit-events      Also record the atomic commit tail begin/finish events.
                       Off by default; analyse only counts them.
  --flip-events        Also record when the driver programs each flip, for
                       flipgap: amdgpu_dm/dcn_optc_lock_unlock_state,
                       amdgpu_dm/amdgpu_dm_dc_pipe_state, and a kprobe named
                       frametrace/fams2_flip on
                       dc_dmub_srv_fams2_passthrough_flip (the firmware flip
                       path). The probe is added only if the function is in
                       kallsyms and is removed again on exit. If a
                       frametrace/fams2_flip probe already exists (left by a
                       killed run), record refuses and says how to remove it.
  --flipq-event        Also record amdgpu_dm/amdgpu_dm_flipq, one event per
                       flip that carried a target time, for 'frametrace
                       flipq'. The event is recorded unfiltered, and flipq
                       checks the card and crtc_index of every event. Only
                       the F8a flipq test kernel has this event. On any other
                       kernel record refuses before it creates the out folder
                       or changes anything.
  --ready-file PATH    Once every event is enabled and tracing is on, create
                       PATH holding ready_ns=<monotonic ns>. A run script
                       starts the test only after PATH exists. record writes
                       the file under a temporary name and renames it, so a
                       script never sees it half written. PATH must not exist
                       yet. record leaves it in place on exit.
  --tracefs PATH       tracefs root (default /sys/kernel/tracing). Tests point
                       this at a fake folder.
  --debugfs PATH       debugfs root containing dri/<card>/state
                       (default /sys/kernel/debug). Tests point this at a fake
                       folder.
  --sysfs-drm PATH     DRM sysfs root holding cardN entries
                       (default /sys/class/drm). Tests point this at a fake
                       folder.
  --kallsyms PATH      Kernel symbol list checked for the probe's function
                       (default /proc/kallsyms). Tests point this at a fake.
  --help               Show this help.
";

const ANALYSE_HELP: &str = "\
Usage: frametrace analyse DIR [--from-ns A] [--to-ns B] [--period-ns P] [--csv FILE]

Read a folder made by 'frametrace record' (screen.txt and trace.txt) and print
frame-interval statistics for that one screen. Exit code is 0 when statistics
were printed, 2 when fewer than 2 frames fall in the window. Refresh,
atomic-check and commit events are windowed by the trace line's own
timestamp (microseconds, mono clock), vblank frames by their time= field.

Options:
  DIR                  Recording folder to analyse.
  --from-ns A          Only count frames at or after A nanoseconds on the
                       monotonic clock (the vblank time). No lower bound by
                       default.
  --to-ns B            Only count frames before B nanoseconds (exclusive).
                       No upper bound by default.
  --period-ns P        Refresh period in nanoseconds used for the share of
                       intervals within 0.1 ms of a whole multiple of P
                       (default 2777778, one 360 Hz refresh).
  --csv FILE           Also write one row per frame to FILE with columns
                       time_ns,seq,interval_ns.
  --help               Show this help.
";

const FLIPGAP_HELP: &str = "\
Usage: frametrace flipgap DIR [--from-ns A] [--to-ns B] [--optc N[/OPP/VS]]
                              [--min-gap-ns G] [--csv FILE]

Read a folder made by 'frametrace record --flip-events' and print, for each
flip-programming path, the time from the end of flip programming (a mark) to
the next frame start (the screen's next drm_vblank_event time). Paths: optc
(Unlock lines of dcn_optc_lock_unlock_state for one optc stream) and fams2
(hits of the firmware flip probe). A mark less than G after the previous frame
start is left out (early), and so is a mark followed by another mark of the
same path before its frame start (merged), even when that next mark lies past
the window. A mark before the first recorded frame start is left out too
(no_prev_frame). Marks and pipe_state lines are windowed by their trace
timestamp; frames are counted (frames=, and the optc stream choice) by
their time= field inside the window, but a mark is paired with the next frame
start even when that lies past the window. Exit code is 0 when a path has at
least 2 used marks, 2 otherwise.

Options:
  DIR                  Recording folder.
  --from-ns A          Only use marks at or after A nanoseconds (mono clock).
  --to-ns B            Only use marks before B nanoseconds (exclusive).
  --optc N[/OPP/VS]    optc stream to use. Unlock lines are grouped into
                       streams by instance, opp_count and vstartup_start
                       (instance/opp_count/vstartup_start in the output),
                       because each GPU numbers its instances from 0. Of the
                       streams with Unlock lines in the window (only those of
                       instance N, or the one stream N/OPP/VS, if given), the
                       one whose count is closest to the number of frames is
                       used (on a tie, the lowest by instance, then opp_count,
                       then vstartup_start). A mode or timing change during
                       the recording splits one screen into two streams, and
                       only one is used: check optc_unlock_counts, and window
                       around the change.
  --min-gap-ns G       Leave out marks less than G ns after a frame start
                       (default 2800000, about one 360 Hz refresh).
  --csv FILE           Also write one row per mark with columns
                       path,mark_ns,frame_ns,gap_ns,used.
  --help               Show this help.
";

const FLIPQ_HELP: &str = "\
Usage: frametrace flipq DIR --kmsflip FILE --mode gate|score [--json FILE]

Score one kmsflip run against the folder DIR that 'frametrace record' wrote
during that run. DIR needs screen.txt and trace.txt, and the hw arm needs a
recording made with --flipq-event. The table goes to stdout.

Completeness. An incomplete run never passes. A run is complete when all of
these hold:
  complete_line      The CSV ends with '# COMPLETE', and its counts match
                     the rows.
  restore_ok         That line says restore=ok.
  frames_contiguous  Frame indexes run 0, 1, 2 and so on.
  measured_span      The measured rows span at least the header's seconds,
                     from the first measured row's event_ns to the last
                     one's, as kmsflip counts it.
  no_lost_events     trace.txt reports no lost events.
  frame_starts_readable
                     Every drm_vblank_event line in trace.txt has a crtc, a
                     seq and a time the scorer can read.
  screen_match       screen.txt names the CSV header's card and crtc_index.
  flipq_screen       Hw arm only. The trace has flipq events, and every one
                     names that card and crtc_index.
  targets_on_schedule
                     has_target is 1 on every target_every-th row, counted
                     from row 0, and on no other row. In the early arm it is
                     0 on every row.
  events_match_rows  Hw arm only. Every row with has_target=1, warm-up rows
                     included, has exactly one flipq event with its
                     target_ns, no two rows have the same target_ns, and
                     every flipq event carries the target_ns of a row.
  events_consistent  Hw arm only. Every flipq event is one the kernel patch
                     can write for this run. Its frame length is the span
                     from its frame start to its target in whole lines of
                     the header's mode, held inside vmin to vmax, or 0 when
                     the result says the length was never worked out; its
                     result, update_type, route, counters and times agree
                     with that; a write came before the frame's sync began;
                     the kernel handled it between its own row's commit_ns
                     and the next row's; and no event follows a result 13
                     with another result.
  no_flipq_events    Sw and early arms only. The trace has no flipq events,
                     because those arms set no kernel target.
  rows_joined        Every row, warm-up rows included, joins exactly one
                     frame start.
  rows_in_order      Each row's frame start and commit_ns come after those
                     of the row before it.

Frame starts are the drm_vblank_event times for the header's crtc_index.
Two cards can both have that CRTC index, so the frame starts are split into
streams. A frame start can join a stream whose last sequence is 0 to 16
below its own. For a step of 2 or more, the time gap divided by the step
must be at least a third of the stream's shortest recent frame length. When
several streams qualify, the frame start joins the stream whose last 16
frame lengths best match its time gap per step, so two cards' streams stay
apart where their counters meet. A repeat or a gap that only one stream
allows stays in that stream, where mark 3 counts it.
The stream that matches the most measured rows is kept. A row joins the
frame start with its seq and a time within 2 us of its event_ns. A flipq
event belongs to the frame start within 2 lines of its frame_start_ns. A
row's event is the one flipq event with the row's target_ns.

Every measured row with has_target=1 is in the denominator. Show-time error
is frame start - target_ns. Length error is (frame start - previous row's
frame start) - interval_ns. A hit needs |length error| <= 20 us and
reanchored=0. In the hw arm it also needs the row's event to have
update_type=0 and result=0 or 12 (not_set_rows counts the others), and to
belong to the frame that ends at the row's frame start (off_frame_rows).
Result 12 means the kernel could not tell whether the flip was programmed
before the frame ended; the time the row showed settles that.

Pass marks:
  1  Hits are at least 99 % of the rows.
  2  The median |show-time error| is at most 20 us.
  3  No early frame start. No show-time error is below -(half a line +
     1 us), no two frame starts in the measured span are closer than
     vtotal - 2 lines, and the sequence has no gap or repeat there. The
     2 lines allow for jitter in the frame start times. The table shows
     the shortest frame and that limit.
  4  The run is complete.
In the sw and early arms, marks 1 and 2 are reference only.

Latch test, hw arm. Every measured row with has_target=1 is a requested
frame. Its event is the one flipq event with the row's target_ns, and the
write is judged on the frame that event names, whenever the row's flip
showed. The test leaves out the requests whose event has update_type other
than 0, because DC made them a larger update and may have changed the
timing itself; latch_promoted counts them. All other requests
are in the denominator, latch_judged. A request with attempted=1 wrote the
length W = lines * line_ps / 1000. W is compared with L0, the length of the
frame the event names, and with L1 to L3, the next three. A length matches
within 2 lines. One match gives this_frame, one_late, two_late or
three_late. No match gives none, and several give tie. A request is in no
class when it has no such event (latch_unpaired), when its event has
attempted=0 (latch_not_written), or when the frame the event names and the
four after it are not all in the trace (latch_unclassified). The verdict is
undecided for an incomplete run, with fewer than 50 requested frames, with
ties above 3 %, or when no class reaches 95 %. Otherwise it is the class at
95 % or more. The hw arm also reports the write time (done_ns - now_ns),
the margin left before the frame end, the share of each result code, and
the restore counter steps.

Exit code: 0 pass, 1 unreadable or malformed input, 2 bad options, 3
incomplete run, 4 failed. Score mode fails on mark 1, 2 or 3 in the hw arm
and on mark 3 in the sw and early arms. Gate mode fails in the hw arm when
the latch verdict is undecided, and its marks are information only.

Options:
  DIR                  Recording folder made by 'frametrace record'.
  --kmsflip FILE       The kmsflip CSV of the same run.
  --mode gate|score    gate for the latch runs G1, G1b and G2; score for the
                       scoring runs P0 to P4.
  --json FILE          Also write the table's numbers to FILE as JSON.
  --help               Show this help.
";

fn take_value<'a>(
    args: &'a [String],
    i: &mut usize,
    inline: Option<&'a str>,
    flag: &str,
) -> Result<String, String> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value"))
}

/// Split "--flag=value" into ("--flag", Some("value")); plain "--flag" gives None.
fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
        _ => (arg, None),
    }
}

fn parse_u64(text: &str, flag: &str) -> Result<u64, String> {
    text.parse::<u64>()
        .map_err(|_| format!("{flag} needs a number, got {text:?}"))
}

fn parse_record_args(args: &[String]) -> Result<RecordOptions, String> {
    let mut opts = RecordOptions::default();
    let mut have_out = false;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "--out" => {
                opts.out = PathBuf::from(take_value(args, &mut i, inline, "--out")?);
                have_out = true;
            }
            "--seconds" => {
                let v = take_value(args, &mut i, inline, "--seconds")?;
                opts.seconds = parse_u64(&v, "--seconds")?;
            }
            "--connector" => {
                opts.connector = Some(take_value(args, &mut i, inline, "--connector")?);
            }
            "--card" => {
                let v = take_value(args, &mut i, inline, "--card")?;
                opts.card = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("--card needs a number, got {v:?}"))?,
                );
            }
            "--commit-events" => {
                if inline.is_some() {
                    return Err("--commit-events takes no value".to_string());
                }
                opts.commit_events = true;
            }
            "--flip-events" => {
                if inline.is_some() {
                    return Err("--flip-events takes no value".to_string());
                }
                opts.flip_events = true;
            }
            "--flipq-event" => {
                if inline.is_some() {
                    return Err("--flipq-event takes no value".to_string());
                }
                opts.flipq_event = true;
            }
            "--ready-file" => {
                let v = take_value(args, &mut i, inline, "--ready-file")?;
                if v.is_empty() {
                    return Err("--ready-file must not be empty".to_string());
                }
                opts.ready_file = Some(PathBuf::from(v));
            }
            "--kallsyms" => {
                opts.kallsyms = PathBuf::from(take_value(args, &mut i, inline, "--kallsyms")?);
            }
            "--tracefs" => {
                opts.tracefs = PathBuf::from(take_value(args, &mut i, inline, "--tracefs")?);
            }
            "--debugfs" => {
                opts.debugfs = PathBuf::from(take_value(args, &mut i, inline, "--debugfs")?);
            }
            "--sysfs-drm" => {
                opts.sysfs_drm = PathBuf::from(take_value(args, &mut i, inline, "--sysfs-drm")?);
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    if !have_out {
        return Err("--out DIR is required".to_string());
    }
    if opts.out.as_os_str().is_empty() {
        return Err("--out must not be empty".to_string());
    }
    if opts.seconds > 86400 {
        return Err("--seconds must be at most 86400".to_string());
    }
    Ok(opts)
}

fn parse_analyse_args(args: &[String]) -> Result<AnalyseOptions, String> {
    let mut dir: Option<PathBuf> = None;
    let mut opts_from = None;
    let mut opts_to = None;
    let mut period_ns = DEFAULT_PERIOD_NS;
    let mut csv = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "--from-ns" => {
                opts_from = Some(parse_u64(
                    &take_value(args, &mut i, inline, "--from-ns")?,
                    "--from-ns",
                )?);
            }
            "--to-ns" => {
                opts_to = Some(parse_u64(
                    &take_value(args, &mut i, inline, "--to-ns")?,
                    "--to-ns",
                )?);
            }
            "--period-ns" => {
                period_ns = parse_u64(
                    &take_value(args, &mut i, inline, "--period-ns")?,
                    "--period-ns",
                )?;
            }
            "--csv" => {
                csv = Some(PathBuf::from(take_value(args, &mut i, inline, "--csv")?));
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                if dir.is_some() {
                    return Err(format!("unexpected extra argument {other:?}"));
                }
                dir = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }
    let dir = dir.ok_or("analyse needs a recording folder DIR")?;
    Ok(AnalyseOptions {
        dir,
        from_ns: opts_from,
        to_ns: opts_to,
        period_ns,
        csv,
    })
}

fn parse_flipgap_args(args: &[String]) -> Result<FlipgapOptions, String> {
    let mut opts = FlipgapOptions {
        dir: PathBuf::new(),
        from_ns: None,
        to_ns: None,
        optc: None,
        min_gap_ns: DEFAULT_MIN_GAP_NS,
        csv: None,
    };
    let mut have_dir = false;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "--from-ns" => {
                let v = take_value(args, &mut i, inline, "--from-ns")?;
                opts.from_ns = Some(parse_u64(&v, "--from-ns")?);
            }
            "--to-ns" => {
                let v = take_value(args, &mut i, inline, "--to-ns")?;
                opts.to_ns = Some(parse_u64(&v, "--to-ns")?);
            }
            "--optc" => {
                let v = take_value(args, &mut i, inline, "--optc")?;
                opts.optc = Some(OptcChoice::parse(&v).ok_or_else(|| {
                    format!("--optc needs N or N/OPP/VSTARTUP (numbers), got {v:?}")
                })?);
            }
            "--min-gap-ns" => {
                let v = take_value(args, &mut i, inline, "--min-gap-ns")?;
                opts.min_gap_ns = parse_u64(&v, "--min-gap-ns")?;
            }
            "--csv" => {
                opts.csv = Some(PathBuf::from(take_value(args, &mut i, inline, "--csv")?));
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                if have_dir {
                    return Err(format!("unexpected extra argument {other:?}"));
                }
                opts.dir = PathBuf::from(other);
                have_dir = true;
            }
        }
        i += 1;
    }
    if !have_dir {
        return Err("flipgap needs a recording folder DIR".to_string());
    }
    Ok(opts)
}

fn parse_flipq_args(args: &[String]) -> Result<FlipqOptions, String> {
    let mut dir: Option<PathBuf> = None;
    let mut kmsflip = None;
    let mut mode = None;
    let mut json = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "--kmsflip" => {
                kmsflip = Some(PathBuf::from(take_value(
                    args,
                    &mut i,
                    inline,
                    "--kmsflip",
                )?));
            }
            "--mode" => {
                let v = take_value(args, &mut i, inline, "--mode")?;
                mode = Some(
                    Mode::parse(&v)
                        .ok_or_else(|| format!("--mode needs gate or score, got {v:?}"))?,
                );
            }
            "--json" => {
                json = Some(PathBuf::from(take_value(args, &mut i, inline, "--json")?));
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                if dir.is_some() {
                    return Err(format!("unexpected extra argument {other:?}"));
                }
                dir = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }
    Ok(FlipqOptions {
        dir: dir.ok_or("flipq needs a recording folder DIR")?,
        kmsflip: kmsflip.ok_or("flipq needs --kmsflip FILE")?,
        mode: mode.ok_or("flipq needs --mode gate or --mode score")?,
        json,
    })
}

fn wants_help(args: &[String]) -> bool {
    args.iter().any(|a| a == "--help" || a == "-h")
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    match args.first().map(String::as_str) {
        Some("record") => {
            if wants_help(&args[1..]) {
                print!("{RECORD_HELP}");
                return ExitCode::SUCCESS;
            }
            match parse_record_args(&args[1..]) {
                Ok(opts) => match run_record(&opts) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("frametrace record: {e}");
                        ExitCode::from(1)
                    }
                },
                Err(e) => {
                    eprintln!("frametrace record: {e}\n\n{RECORD_HELP}");
                    ExitCode::from(2)
                }
            }
        }
        Some("analyse") => {
            if wants_help(&args[1..]) {
                print!("{ANALYSE_HELP}");
                return ExitCode::SUCCESS;
            }
            match parse_analyse_args(&args[1..]) {
                Ok(opts) => match run_analyse(&opts) {
                    Ok(outcome) => {
                        print!("{}", outcome.text);
                        if outcome.insufficient {
                            eprintln!(
                                "frametrace analyse: fewer than 2 frames in the window (found {})",
                                outcome.frames
                            );
                            ExitCode::from(2)
                        } else {
                            ExitCode::SUCCESS
                        }
                    }
                    Err(e) => {
                        eprintln!("frametrace analyse: {e}");
                        ExitCode::from(1)
                    }
                },
                Err(e) => {
                    eprintln!("frametrace analyse: {e}\n\n{ANALYSE_HELP}");
                    ExitCode::from(2)
                }
            }
        }
        Some("flipgap") => {
            if wants_help(&args[1..]) {
                print!("{FLIPGAP_HELP}");
                return ExitCode::SUCCESS;
            }
            match parse_flipgap_args(&args[1..]) {
                Ok(opts) => match run_flipgap(&opts) {
                    Ok(outcome) => {
                        print!("{}", outcome.text);
                        if outcome.insufficient {
                            eprintln!("frametrace flipgap: no path has 2 or more used marks");
                            ExitCode::from(2)
                        } else {
                            ExitCode::SUCCESS
                        }
                    }
                    Err(e) => {
                        eprintln!("frametrace flipgap: {e}");
                        ExitCode::from(1)
                    }
                },
                Err(e) => {
                    eprintln!("frametrace flipgap: {e}\n\n{FLIPGAP_HELP}");
                    ExitCode::from(2)
                }
            }
        }
        Some("flipq") => {
            if wants_help(&args[1..]) {
                print!("{FLIPQ_HELP}");
                return ExitCode::SUCCESS;
            }
            match parse_flipq_args(&args[1..]) {
                Ok(opts) => match run_flipq(&opts) {
                    Ok(outcome) => {
                        print!("{}", outcome.text);
                        if !outcome.failed_conditions.is_empty() {
                            eprintln!(
                                "frametrace flipq: incomplete run, failed {}",
                                outcome.failed_conditions.join(", ")
                            );
                            ExitCode::from(3)
                        } else if !outcome.passed {
                            eprintln!("frametrace flipq: the run failed");
                            ExitCode::from(4)
                        } else {
                            ExitCode::SUCCESS
                        }
                    }
                    Err(e) => {
                        eprintln!("frametrace flipq: {e}");
                        ExitCode::from(1)
                    }
                },
                Err(e) => {
                    eprintln!("frametrace flipq: {e}\n\n{FLIPQ_HELP}");
                    ExitCode::from(2)
                }
            }
        }
        Some("--help") | Some("-h") => {
            print!("{TOP_HELP}");
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("{TOP_HELP}");
            ExitCode::from(2)
        }
    }
}
