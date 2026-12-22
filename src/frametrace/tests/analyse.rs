use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn trace_ts(time_ns: u64) -> String {
    format!(
        "{}.{:06}",
        time_ns / 1_000_000_000,
        (time_ns % 1_000_000_000) / 1_000
    )
}

fn vblank_line(time_ns: u64, seq: u64, crtc: u64) -> String {
    format!(
        "    game - test run-42    [000] d.h1.  {}: drm_vblank_event: crtc={}, seq={}, time={}, high-prec=true\n",
        trace_ts(time_ns),
        crtc,
        seq,
        time_ns
    )
}

fn refresh_line(time_ns: u64, crtc_index: u64, duration_ns: u64) -> String {
    format!(
        "    game - test run-42    [000] d.h1.  {}: amdgpu_refresh_rate_track: crtc_index={} refresh_rate=120Hz ({})\n",
        trace_ts(time_ns),
        crtc_index,
        duration_ns
    )
}

fn atomic_line(time_ns: u64, crtc_id: u64, vrr: u64, async_flip: u64) -> String {
    format!(
        "    game - test run-42    [000] d.h1.  {}: amdgpu_dm_crtc_atomic_check: crtc_id={} crtc_state=0xffff state=0xeeee commit=0xdddd changed(planes=1 mode=1 active=1 conn=1 zpos=0 color_mgmt=0) state(enable=1 active=1 async_flip={} vrr_enabled={} self_refresh_active=0 no_vblank=0) mask(plane=1 conn=1 enc=0)\n",
        trace_ts(time_ns),
        crtc_id,
        async_flip,
        vrr
    )
}

struct AnalyserRun {
    output: Output,
}

fn run_analyse(name: &str, trace: &str, extra: &[&str]) -> AnalyserRun {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("analyse-{name}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create analyse dir");
    fs::write(
        dir.join("screen.txt"),
        "card=1 connector=DP-1 crtc_index=0 crtc_id=83\n",
    )
    .expect("screen.txt");
    fs::write(dir.join("trace.txt"), trace).expect("trace.txt");
    let output = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .arg("analyse")
        .arg(&dir)
        .args(extra)
        .output()
        .expect("run frametrace analyse");
    AnalyserRun { output }
}

fn stdout(run: &AnalyserRun) -> String {
    String::from_utf8_lossy(&run.output.stdout).into_owned()
}

fn value<'a>(text: &'a str, key: &str) -> &'a str {
    let prefix = format!("{key}=");
    text.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("no {key}= in output:\n{text}"))
}

fn steady_trace(step_ns: u64, count: u64, start_seq: u64) -> String {
    let mut s = String::from("# tracer: nop\n\n");
    for i in 0..count {
        s.push_str(&vblank_line(1_000_000_000 + i * step_ns, start_seq + i, 0));
    }
    s
}

#[test]
fn steady_8333_ms_frames_have_median_and_zero_large_diffs() {
    let trace = steady_trace(8_333_000, 10, 100);
    let run = run_analyse("steady", &trace, &[]);
    assert!(
        run.output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&run.output.stderr)
    );
    let out = stdout(&run);
    assert_eq!(value(&out, "frames"), "10");
    assert_eq!(value(&out, "interval_median_ms"), "8.333");
    assert_eq!(value(&out, "share_neighbour_diff_above_0.5ms"), "0.000");
    assert_eq!(value(&out, "seq_gaps"), "0");
    assert_eq!(value(&out, "unparsed"), "0");
}

#[test]
fn alternating_intervals_give_neighbour_diff_median_4ms() {
    let mut trace = String::new();
    let mut t = 1_000_000_000u64;
    for i in 0..11u64 {
        trace.push_str(&vblank_line(t, 200 + i, 0));
        t += if i % 2 == 0 { 8_000_000 } else { 12_000_000 };
    }
    let run = run_analyse("alternating", &trace, &[]);
    assert!(run.output.status.success());
    let out = stdout(&run);
    assert_eq!(value(&out, "neighbour_diff_median_ms"), "4.000");
    assert_eq!(value(&out, "neighbour_diff_p95_ms"), "4.000");
}

#[test]
fn one_missing_frame_is_one_seq_gap_and_max_20ms() {
    let mut trace = String::new();
    for i in 0..10u64 {
        if i == 5 {
            continue; // seq 105 missing, its 10 ms slot leaves a 20 ms interval
        }
        trace.push_str(&vblank_line(1_000_000_000 + i * 10_000_000, 100 + i, 0));
    }
    let run = run_analyse("missing", &trace, &[]);
    assert!(run.output.status.success());
    let out = stdout(&run);
    assert_eq!(value(&out, "seq_gaps"), "1");
    assert_eq!(value(&out, "interval_max_ms"), "20.000");
    assert_eq!(value(&out, "frames"), "9");
}

#[test]
fn lines_for_another_crtc_are_ignored() {
    let mut trace = steady_trace(10_000_000, 5, 100);
    for i in 0..5u64 {
        trace.push_str(&vblank_line(1_005_000_000 + i * 10_000_000, 500 + i, 1));
    }
    trace.push_str(&refresh_line(1_010_000_000, 1, 99_000_000));
    trace.push_str(&refresh_line(1_010_000_000, 0, 8_333_000));
    trace.push_str(&atomic_line(1_010_000_000, 999, 1, 1));
    trace.push_str(&atomic_line(1_010_000_000, 83, 1, 0));
    trace.push_str(&atomic_line(1_010_000_000, 83, 0, 1));
    let run = run_analyse("other-crtc", &trace, &[]);
    assert!(run.output.status.success());
    let out = stdout(&run);
    assert_eq!(value(&out, "frames"), "5");
    assert_eq!(value(&out, "refresh_count"), "1");
    assert_eq!(value(&out, "refresh_median_ms"), "8.333");
    assert_eq!(value(&out, "atomic_check_count"), "2");
    assert_eq!(value(&out, "atomic_vrr_enabled"), "1");
    assert_eq!(value(&out, "atomic_async_flip"), "1");
}

#[test]
fn from_and_to_ns_select_only_the_window() {
    let trace = steady_trace(10_000_000, 10, 100);
    // Frames at 1.00s, 1.01s, ... 1.09s. Window [1.03s, 1.06s) keeps 3 frames.
    let run = run_analyse(
        "window",
        &trace,
        &["--from-ns", "1030000000", "--to-ns", "1060000000"],
    );
    assert!(run.output.status.success());
    let out = stdout(&run);
    assert_eq!(value(&out, "frames"), "3");
    assert_eq!(value(&out, "interval_median_ms"), "10.000");
}

#[test]
fn garbage_line_is_counted_not_fatal_and_csv_rows_match() {
    let mut trace = steady_trace(10_000_000, 4, 100);
    trace.push_str("this is not a trace line at all\n# header line\n");
    let run0 = run_analyse("garbage0", &trace, &[]);
    assert!(
        run0.output.status.success(),
        "a garbage line must not be fatal"
    );
    let out = stdout(&run0);
    assert_eq!(value(&out, "unparsed"), "1");

    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let csv = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("out-{n}-{}-{n}.csv", std::process::id()));
    let run = run_analyse("garbage", &trace, &["--csv", csv.to_str().unwrap()]);
    assert!(run.output.status.success());
    let csv_text = fs::read_to_string(&csv).expect("csv file");
    let rows: Vec<&str> = csv_text.lines().collect();
    assert_eq!(rows[0], "time_ns,seq,interval_ns");
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[1], "1000000000,100,");
    assert_eq!(rows[2], "1010000000,101,10000000");
}

#[test]
fn task_name_with_spaces_and_dashes_still_parses() {
    // vblank_line uses a task name with spaces and dashes already.
    let trace = steady_trace(10_000_000, 3, 7);
    assert!(trace.contains("game - test run-42"));
    let run = run_analyse("task-name", &trace, &[]);
    assert!(run.output.status.success());
    assert_eq!(value(&stdout(&run), "frames"), "3");
}

#[test]
fn fewer_than_two_frames_exits_2() {
    let trace = vblank_line(1_000_000_000, 1, 0);
    let run = run_analyse("few", &trace, &[]);
    assert_eq!(run.output.status.code(), Some(2));
    assert_eq!(value(&stdout(&run), "frames"), "1");
}

#[test]
fn seq_wrap_at_u32_max_is_not_a_gap() {
    let mut trace = String::new();
    for (i, seq) in [4_294_967_294u64, 4_294_967_295, 0, 1].iter().enumerate() {
        trace.push_str(&vblank_line(1_000_000_000 + i as u64 * 10_000_000, *seq, 0));
    }
    let run = run_analyse("seq-wrap", &trace, &[]);
    assert!(
        run.output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&run.output.stderr)
    );
    let out = stdout(&run);
    assert_eq!(value(&out, "frames"), "4");
    assert_eq!(value(&out, "seq_gaps"), "0");
}

#[test]
fn negative_time_and_oversized_seq_count_as_unparsed() {
    let mut trace = steady_trace(10_000_000, 3, 100);
    trace.push_str(
        "    game - test run-42    [000] d.h1.  1.030000: drm_vblank_event: crtc=0, seq=103, time=-5, high-prec=true\n",
    );
    trace.push_str(&vblank_line(1_040_000_000, 4_294_967_296, 0));
    let run = run_analyse("bad-vblank", &trace, &[]);
    assert!(run.output.status.success());
    let out = stdout(&run);
    assert_eq!(value(&out, "frames"), "3");
    assert_eq!(value(&out, "unparsed"), "2");
}

#[test]
fn help_texts_describe_every_option() {
    for args in [
        vec!["--help"],
        vec!["record", "--help"],
        vec!["analyse", "--help"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_frametrace"))
            .args(&args)
            .output()
            .expect("run help");
        assert!(out.status.success(), "help {args:?} failed");
        let text = String::from_utf8_lossy(&out.stdout);
        if args.len() == 1 {
            assert!(text.contains("Usage:"), "top help missing Usage:\n{text}");
            assert!(
                text.contains("frametrace record --out"),
                "top help missing record usage:\n{text}"
            );
            assert!(
                text.contains("frametrace analyse"),
                "top help missing analyse usage:\n{text}"
            );
            for needle in [
                "--out",
                "--seconds",
                "--commit-events",
                "--flip-events",
                "--from-ns",
                "--csv",
            ] {
                assert!(text.contains(needle), "top help missing {needle}:\n{text}");
            }
            continue;
        }
        if args.contains(&"record") {
            for needle in [
                "--out",
                "--seconds",
                "--connector",
                "--card",
                "--commit-events",
                "--tracefs",
                "--debugfs",
                "--sysfs-drm",
                "--flip-events",
                "--kallsyms",
                "--flipq-event",
                "--ready-file",
            ] {
                assert!(
                    text.contains(needle),
                    "record help missing {needle}:\n{text}"
                );
            }
        }
        if args.contains(&"analyse") {
            for needle in ["--from-ns", "--to-ns", "--period-ns", "--csv"] {
                assert!(
                    text.contains(needle),
                    "analyse help missing {needle}:\n{text}"
                );
            }
            assert!(
                text.contains("windowed by the trace line's own")
                    && text.contains("timestamp (microseconds, mono clock)"),
                "analyse help missing windowing sentence:\n{text}"
            );
            assert!(
                text.contains("vblank frames by their time= field"),
                "analyse help missing vblank windowing:\n{text}"
            );
        }
    }
}

#[test]
fn flip_event_lines_are_skipped_not_unparsed() {
    let mut trace = steady_trace(10_000_000, 10, 100);
    trace.push_str("  kwin-1 [003] .....  1.000300: dcn_optc_lock_unlock_state: Unlock: optc1_unlock()+42: optc_instance=1 opp_count=1 vready_offset=30\n");
    trace.push_str("  kwin-1 [003] .....  1.000300: amdgpu_dm_dc_pipe_state: pipe_idx=0 stream=00000000deadbeef flip_immediate=0 pitch=2560 format=10 swizzle=0 update_flags=4\n");
    trace.push_str("  kwin-1 [003] d....  1.000400: fams2_flip: (dc_dmub_srv_fams2_passthrough_flip+0x4/0x5d0 [amdgpu])\n");
    trace.push_str("  kmsflip-7 [005] d..1.  1.000500: amdgpu_dm_flipq: card=1 crtc_index=0 target_ns=1004000000 result=0\n");
    let run = run_analyse("flip-lines", &trace, &[]);
    assert!(run.output.status.success());
    let out = stdout(&run);
    assert_eq!(value(&out, "frames"), "10");
    assert_eq!(value(&out, "unparsed"), "0");
}
