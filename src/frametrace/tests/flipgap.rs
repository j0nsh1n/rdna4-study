use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

const T0: u64 = 5_000_000_000;
const FRAME_NS: u64 = 10_000_000;

fn trace_ts(time_ns: u64) -> String {
    format!(
        "{}.{:06}",
        time_ns / 1_000_000_000,
        (time_ns % 1_000_000_000) / 1_000
    )
}

fn vblank(time_ns: u64, seq: u64) -> String {
    format!(
        "  kwin_wayland-1234    [003] d.h1.  {}: drm_vblank_event: crtc=0, seq={seq}, time={time_ns}, high-prec=true\n",
        trace_ts(time_ns)
    )
}

fn optc(time_ns: u64, lock: bool, instance: u32) -> String {
    optc_stream(time_ns, lock, instance, 1, 40)
}

fn optc_stream(time_ns: u64, lock: bool, instance: u32, opp_count: u32, vstartup: u32) -> String {
    format!(
        "  kwin_wayland-1234    [003] .....  {}: dcn_optc_lock_unlock_state: {}: optc1_unlock()+42: optc_instance={instance} opp_count={opp_count} max_h_total=32768 max_v_total=32768 min_h_blank=32 min_h_sync_width=4 min_v_sync_width=1 min_v_blank=2 min_v_blank_interlace=5 vstartup_start={vstartup} vupdate_offset=10 vupdate_width=20 vready_offset=30\n",
        trace_ts(time_ns),
        if lock { "Lock" } else { "Unlock" }
    )
}

fn fams2(time_ns: u64) -> String {
    format!(
        "  kwin_wayland-1234    [003] d....  {}: fams2_flip: (dc_dmub_srv_fams2_passthrough_flip+0x4/0x5d0 [amdgpu])\n",
        trace_ts(time_ns)
    )
}

fn pipe_state(time_ns: u64, immediate: u32) -> String {
    format!(
        "  kwin_wayland-1234    [003] .....  {}: amdgpu_dm_dc_pipe_state: pipe_idx=0 stream=00000000deadbeef rct(2560,1440) dst=(0,0,2560,1440) src=(0,0,2560,1440) clip=(0,0,2560,1440) recout=(0,0,2560,1440) viewport=(0,0,2560,1440) flip_immediate={immediate} pitch=2560 format=10 swizzle=0 update_flags=4\n",
        trace_ts(time_ns)
    )
}

fn run(name: &str, trace: &str, extra: &[&str]) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("flipgap-{name}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create dir");
    fs::write(
        dir.join("screen.txt"),
        "card=1 connector=DP-1 crtc_index=0 crtc_id=83\n",
    )
    .expect("screen.txt");
    fs::write(dir.join("trace.txt"), trace).expect("trace.txt");
    Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .arg("flipgap")
        .arg(&dir)
        .args(extra)
        .output()
        .expect("run flipgap")
}

fn value<'a>(text: &'a str, key: &str) -> &'a str {
    let prefix = format!("{key}=");
    text.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("no {key} in:\n{text}"))
}

/// Jitter in whole microseconds, -20..=20, deterministic.
fn jitter_ns(k: u64) -> i64 {
    (((k * 7) % 41) as i64 - 20) * 1_000
}

/// 300 frames 10 ms apart; instance 1 unlocks 0.700 ms (+- 20 us) before each
/// frame start; instance 0 unlocks only before every 10th frame. One extra
/// instance-1 mark 1 ms after a frame start (early) and one 2 ms before a
/// frame start, followed by the regular mark (merged).
fn optc_trace() -> String {
    let mut lines = Vec::new();
    for k in 0..300u64 {
        let frame = T0 + k * FRAME_NS;
        lines.push((frame, vblank(frame, 100 + k)));
        if k == 0 {
            continue;
        }
        let mark = (frame as i64 - 700_000 + jitter_ns(k)) as u64;
        lines.push((mark - 50_000, optc(mark - 50_000, true, 1)));
        lines.push((mark, optc(mark, false, 1)));
        lines.push((mark, pipe_state(mark, 0)));
        if k % 10 == 0 {
            lines.push((mark + 1_000, optc(mark + 1_000, false, 0)));
        }
        if k == 50 {
            let early = frame - FRAME_NS + 1_000_000;
            lines.push((early, optc(early, false, 1)));
        }
        if k == 80 {
            let merged = frame - 2_000_000;
            lines.push((merged, optc(merged, false, 1)));
        }
    }
    lines.sort_by_key(|(t, _)| *t);
    let mut text = String::from("# tracer: nop\n");
    for (_, l) in lines {
        text.push_str(&l);
    }
    text
}

#[test]
fn constant_optc_gap_is_measured_with_early_and_merged_marks_left_out() {
    let trace = optc_trace();
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let csv_path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("flipgap-rows-{}-{n}.csv", std::process::id()));
    let out = run("optc", &trace, &["--csv", csv_path.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "stdout={text} stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(value(&text, "optc_instance"), "1 (auto)");
    assert_eq!(value(&text, "optc_unlock_counts"), "0/1/40:29,1/1/40:301");
    assert_eq!(value(&text, "optc_stream"), "1/1/40");
    assert_eq!(value(&text, "optc_marks"), "301");
    assert_eq!(value(&text, "optc_early"), "1");
    assert_eq!(value(&text, "optc_merged"), "1");
    assert_eq!(value(&text, "optc_used"), "299");
    let median: f64 = value(&text, "optc_gap_median_ms").parse().unwrap();
    assert!((median - 0.700).abs() <= 0.001, "median {median}");
    // Jitter spans -20..=20 us and each extreme occurs 7-8 times, so p1 and
    // p99 land on the extremes.
    assert_eq!(value(&text, "optc_spread_p1_p99_us"), "40.0");
    assert_eq!(value(&text, "optc_no_frame"), "0");
    assert_eq!(value(&text, "optc_no_prev_frame"), "0");
    assert_eq!(value(&text, "fams2_marks"), "0");
    assert_eq!(value(&text, "share_flip_immediate"), "0.000");
    assert_eq!(value(&text, "unparsed"), "0");
    let csv = fs::read_to_string(&csv_path).expect("csv file");
    assert!(csv.starts_with("path,mark_ns,frame_ns,gap_ns,used\n"));
    assert_eq!(csv.lines().count(), 1 + 301);
    assert_eq!(csv.lines().filter(|l| l.ends_with(",0")).count(), 2);
}

#[test]
fn given_optc_instance_is_used() {
    let out = run("optc-given", &optc_trace(), &["--optc", "0"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&text, "optc_instance"), "0 (given)");
    assert_eq!(value(&text, "optc_marks"), "29");
}

#[test]
fn fams2_probe_hits_are_measured() {
    let mut text = String::new();
    for k in 0..200u64 {
        let frame = T0 + k * FRAME_NS;
        if k > 0 {
            text.push_str(&fams2(frame - 500_000));
        }
        text.push_str(&vblank(frame, k));
    }
    let out = run("fams2", &text, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}");
    assert_eq!(value(&stdout, "fams2_used"), "199");
    assert_eq!(value(&stdout, "fams2_gap_median_ms"), "0.500");
    assert_eq!(value(&stdout, "fams2_spread_p1_p99_us"), "0.0");
    assert_eq!(value(&stdout, "optc_instance"), "none (auto)");
}

#[test]
fn window_and_min_gap_options_apply() {
    let from = (T0 + 100 * FRAME_NS).to_string();
    let to = (T0 + 200 * FRAME_NS).to_string();
    let out = run(
        "window",
        &optc_trace(),
        &[
            "--from-ns",
            &from,
            "--to-ns",
            &to,
            "--min-gap-ns",
            "9500000",
        ],
    );
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&text, "frames"), "100");
    assert_eq!(value(&text, "optc_marks"), "100");
    // Every regular mark lies about 9.3 ms after the previous frame start,
    // so a 9.5 ms minimum leaves all of them out.
    assert_eq!(value(&text, "optc_early"), "100");
    assert_eq!(value(&text, "optc_used"), "0");
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn immediate_flips_and_bad_lines_are_counted() {
    let mut text = optc_trace();
    text.push_str(&pipe_state(T0 + 5 * FRAME_NS, 1));
    text.push_str("  x-1 [000] ..... bad: fams2_flip: (dc_dmub_srv_fams2_passthrough_flip+0x4/0x5d0 [amdgpu])\n");
    text.push_str(
        "  x-1 [000] ..... nonsense: dcn_optc_lock_unlock_state: Unlock: f()+1: optc_instance=1\n",
    );
    // Timestamps must carry exactly six microsecond digits.
    text.push_str("  x-1 [000] ..... 9.5: fams2_flip: (dc_dmub_srv_fams2_passthrough_flip+0x4/0x5d0 [amdgpu])\n");
    text.push_str("  x-1 [000] ..... 9.-50000: fams2_flip: (dc_dmub_srv_fams2_passthrough_flip+0x4/0x5d0 [amdgpu])\n");
    let out = run("bad", &text, &[]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&stdout, "unparsed"), "4");
    assert_eq!(value(&stdout, "fams2_marks"), "0");
    assert_eq!(value(&stdout, "pipe_state_count"), "300");
    assert_eq!(value(&stdout, "share_flip_immediate"), "0.003");
}

#[test]
fn flipgap_help_describes_every_option() {
    let out = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["flipgap", "--help"])
        .output()
        .expect("run");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success());
    for opt in [
        "--from-ns",
        "--to-ns",
        "--optc",
        "--min-gap-ns",
        "--csv",
        "early",
        "merged",
    ] {
        assert!(text.contains(opt), "flipgap help lacks {opt}");
    }
    let top = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .arg("--help")
        .output()
        .expect("run");
    assert!(String::from_utf8_lossy(&top.stdout).contains("frametrace flipgap DIR"));
}

fn frames_trace(count: u64) -> String {
    (0..count).map(|k| vblank(T0 + k * FRAME_NS, k)).collect()
}

#[test]
fn auto_pick_skips_an_instance_with_no_marks_in_the_window() {
    // Window: frames 50..99 (50 frames). Instance 0 unlocks only before the
    // window; instance 1 unlocks three times per frame inside it, so its
    // count (150) is farther from 50 than instance 0's zero.
    let mut lines = Vec::new();
    for k in 1..100u64 {
        let frame = T0 + k * FRAME_NS;
        if k < 10 {
            lines.push((frame - 700_000, optc(frame - 700_000, false, 0)));
        }
        for off in [5_000_000, 3_000_000, 700_000] {
            lines.push((frame - off, optc(frame - off, false, 1)));
        }
    }
    lines.sort_by_key(|(t, _)| *t);
    let mut text = frames_trace(100);
    for (_, l) in lines {
        text.push_str(&l);
    }
    let from = (T0 + 50 * FRAME_NS - 6_000_000).to_string();
    let out = run("auto-zero", &text, &["--from-ns", &from]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}");
    assert_eq!(value(&stdout, "optc_unlock_counts"), "0/1/40:0,1/1/40:150");
    assert_eq!(value(&stdout, "optc_instance"), "1 (auto)");
    assert_eq!(value(&stdout, "optc_used"), "50");
    assert_eq!(value(&stdout, "optc_merged"), "100");
}

#[test]
fn empty_window_picks_no_instance() {
    let mut text = frames_trace(20);
    text.push_str(&optc(T0 + 5 * FRAME_NS - 700_000, false, 0));
    let from = (T0 + 100 * FRAME_NS).to_string();
    let out = run("empty-window", &text, &["--from-ns", &from]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&stdout, "frames"), "0");
    assert_eq!(value(&stdout, "optc_instance"), "none (auto)");
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn a_mark_is_merged_even_when_the_next_mark_lies_past_the_window() {
    // Regular marks 0.7 ms before frames 1..9; one more mark 5 ms before
    // frame 5. The window ends 2 ms before frame 5, so the 0.7 ms mark of
    // frame 5 is outside it but still supersedes the 5 ms one.
    let mut lines = Vec::new();
    for k in 1..10u64 {
        let frame = T0 + k * FRAME_NS;
        lines.push((frame - 700_000, fams2(frame - 700_000)));
    }
    let frame5 = T0 + 5 * FRAME_NS;
    lines.push((frame5 - 5_000_000, fams2(frame5 - 5_000_000)));
    lines.sort_by_key(|(t, _)| *t);
    let mut text = frames_trace(10);
    for (_, l) in lines {
        text.push_str(&l);
    }
    let to = (frame5 - 2_000_000).to_string();
    let out = run("merged-edge", &text, &["--to-ns", &to]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}");
    assert_eq!(value(&stdout, "fams2_marks"), "5");
    assert_eq!(value(&stdout, "fams2_merged"), "1");
    assert_eq!(value(&stdout, "fams2_used"), "4");
    assert_eq!(value(&stdout, "fams2_gap_max_ms"), "0.700");
}

#[test]
fn marks_without_a_frame_before_or_after_are_left_out() {
    let mut text = fams2(T0 - 1_000_000);
    for k in 0..10u64 {
        let frame = T0 + k * FRAME_NS;
        if k > 0 {
            text.push_str(&fams2(frame - 700_000));
        }
        text.push_str(&vblank(frame, k));
    }
    text.push_str(&fams2(T0 + 9 * FRAME_NS + 1_000_000));
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let csv_path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("flipgap-edges-{}-{n}.csv", std::process::id()));
    let out = run("edges", &text, &["--csv", csv_path.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}");
    assert_eq!(value(&stdout, "fams2_marks"), "11");
    assert_eq!(value(&stdout, "fams2_no_prev_frame"), "1");
    assert_eq!(value(&stdout, "fams2_no_frame"), "1");
    assert_eq!(value(&stdout, "fams2_used"), "9");
    assert_eq!(value(&stdout, "fams2_gap_max_ms"), "0.700");
    let csv = fs::read_to_string(&csv_path).expect("csv file");
    let last = format!("fams2,{},,,0", T0 + 9 * FRAME_NS + 1_000_000);
    assert_eq!(csv.lines().last(), Some(last.as_str()));
}

#[test]
fn another_gpus_instance_0_does_not_take_this_screens_frames() {
    // Both GPUs number their first optc 0. This screen's stream (opp_count 2,
    // vstartup 285) unlocks 0.47 ms before each frame; the other GPU's stream
    // (opp_count 1, vstartup 84) unlocks 0.2 ms before every 5th frame, between
    // this screen's mark and its frame start.
    let mut lines = Vec::new();
    for k in 1..100u64 {
        let frame = T0 + k * FRAME_NS;
        lines.push((
            frame - 470_000,
            optc_stream(frame - 470_000, false, 0, 2, 285),
        ));
        if k % 5 == 0 {
            lines.push((
                frame - 200_000,
                optc_stream(frame - 200_000, false, 0, 1, 84),
            ));
        }
    }
    lines.sort_by_key(|(t, _)| *t);
    let mut text = frames_trace(100);
    for (_, l) in lines {
        text.push_str(&l);
    }
    for extra in [&[][..], &["--optc", "0"][..]] {
        let out = run("two-gpus", &text, extra);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{stdout}");
        assert_eq!(value(&stdout, "optc_unlock_counts"), "0/1/84:19,0/2/285:99");
        assert_eq!(value(&stdout, "optc_stream"), "0/2/285");
        assert_eq!(value(&stdout, "optc_used"), "99");
        assert_eq!(value(&stdout, "optc_merged"), "0");
        assert_eq!(value(&stdout, "optc_gap_min_ms"), "0.470");
        assert_eq!(value(&stdout, "optc_gap_max_ms"), "0.470");
    }
}

#[test]
fn optc_stream_can_be_given_and_an_absent_instance_is_reported() {
    let mut lines = Vec::new();
    for k in 1..50u64 {
        let frame = T0 + k * FRAME_NS;
        lines.push((
            frame - 470_000,
            optc_stream(frame - 470_000, false, 0, 2, 285),
        ));
        lines.push((
            frame - 300_000,
            optc_stream(frame - 300_000, false, 0, 1, 84),
        ));
    }
    lines.sort_by_key(|(t, _)| *t);
    let mut text = frames_trace(50);
    for (_, l) in lines {
        text.push_str(&l);
    }
    // Equal counts: the tie goes to the lower stream, 0/1/84.
    let out = run("stream-tie", &text, &["--optc", "0"]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&stdout, "optc_stream"), "0/1/84");
    let out = run("stream-given", &text, &["--optc", "0/2/285"]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}");
    assert_eq!(value(&stdout, "optc_stream"), "0/2/285");
    assert_eq!(value(&stdout, "optc_instance"), "0 (given)");
    assert_eq!(value(&stdout, "optc_used"), "49");
    assert_eq!(value(&stdout, "optc_gap_median_ms"), "0.470");
    let out = run("stream-absent", &text, &["--optc", "2"]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&stdout, "optc_instance"), "2 (given)");
    assert_eq!(value(&stdout, "optc_stream"), "none");
    assert_eq!(out.status.code(), Some(2));
    let bad = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["flipgap", "x", "--optc", "0/2"])
        .output()
        .expect("run");
    assert_eq!(bad.status.code(), Some(2), "usage errors exit 2");
    assert!(String::from_utf8_lossy(&bad.stderr).contains("N/OPP/VSTARTUP"));
}

#[test]
fn unlock_lines_need_their_own_stream_fields() {
    let mut text = frames_trace(10);
    let t = trace_ts(T0 + 5 * FRAME_NS - 470_000);
    // Missing opp_count and vstartup_start: unparsed, Lock or Unlock alike.
    text.push_str(&format!("  k-1 [000] .....  {t}: dcn_optc_lock_unlock_state: Unlock: optc1_unlock()+690: optc_instance=0 vready_offset=299\n"));
    text.push_str(&format!("  k-1 [000] .....  {t}: dcn_optc_lock_unlock_state: Lock: optc3_lock()+132: optc_instance=0 opp_count=2\n"));
    // A longer field name ending in vstartup_start= must not be read as it.
    text.push_str(&format!("  k-1 [000] .....  {t}: dcn_optc_lock_unlock_state: Unlock: optc1_unlock()+690: optc_instance=0 opp_count=2 min_vstartup_start=10 vstartup_start=285 vready_offset=299\n"));
    let out = run("stream-fields", &text, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(value(&stdout, "unparsed"), "2");
    assert_eq!(value(&stdout, "optc_unlock_counts"), "0/2/285:1");
}
