use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn fresh_root(name: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("record-{name}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create test root");
    root
}

fn write(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, content).expect("write fake file");
}

const EVENTS: [(&str, &str); 5] = [
    ("drm", "drm_vblank_event"),
    ("amdgpu_dm", "amdgpu_refresh_rate_track"),
    ("amdgpu_dm", "amdgpu_dm_crtc_atomic_check"),
    ("amdgpu_dm", "amdgpu_dm_atomic_commit_tail_begin"),
    ("amdgpu_dm", "amdgpu_dm_atomic_commit_tail_finish"),
];

const SAMPLE_TRACE: &str = "\
     kworker/u64:3-1234    [005] d.h1.  1234.567890: drm_vblank_event: crtc=0, seq=1201, time=1234567890123, high-prec=true
        game - one-9    [000] d.h1.  1234.576223: amdgpu_refresh_rate_track: crtc_index=0 refresh_rate=120Hz (8333000)
";

/// Build a fake tracefs/debugfs/sysfs tree. If `omit_filter` names an event,
/// that event's filter file is left out.
fn build_fake_tree(root: &Path, omit_filter: Option<&str>) -> (PathBuf, PathBuf, PathBuf) {
    let tracefs = root.join("tracefs");
    let debugfs = root.join("debugfs");
    let sysfs = root.join("sysfs");

    write(&tracefs.join("trace_clock"), "global [local] mono\n");
    write(&tracefs.join("buffer_size_kb"), "1024\n");
    write(&tracefs.join("tracing_on"), "0\n");
    write(&tracefs.join("trace"), "old trace contents\n");
    write(&tracefs.join("trace_pipe"), SAMPLE_TRACE);
    for (system, event) in EVENTS {
        let dir = tracefs.join("events").join(system).join(event);
        write(&dir.join("enable"), "0\n");
        if Some(event) != omit_filter {
            write(&dir.join("filter"), "priorfiler\n");
        }
        write(&dir.join("format"), &format!("format: {event}\n"));
    }

    write(
        &debugfs.join("dri/1/state"),
        "crtc[83]: crtc-0\n\tenable=1\n\tactive=1\nconnector[105]: DP-1\n\tcrtc=crtc-0\nconnector[106]: HDMI-A-1\n\tcrtc=(null)\n",
    );

    write(
        &sysfs.join("card1/device/mem_info_vram_total"),
        "17095983104\n",
    );
    write(&sysfs.join("card1-DP-1/status"), "connected\n");
    write(&sysfs.join("card1-HDMI-A-1/status"), "disconnected\n");
    (tracefs, debugfs, sysfs)
}

fn run_record(root: &Path, tracefs: &Path, debugfs: &Path, sysfs: &Path) -> std::process::Output {
    run_record_with(root, tracefs, debugfs, sysfs, &[])
}

fn run_record_with(
    root: &Path,
    tracefs: &Path,
    debugfs: &Path,
    sysfs: &Path,
    extra: &[&str],
) -> std::process::Output {
    let out = root.join("out");
    Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["record", "--out"])
        .arg(&out)
        .args(["--seconds", "1", "--tracefs"])
        .arg(tracefs)
        .args(["--debugfs"])
        .arg(debugfs)
        .args(["--sysfs-drm"])
        .arg(sysfs)
        .args(extra)
        .output()
        .expect("run frametrace record")
}

fn assert_restored(tracefs: &Path, omit_filter: Option<&str>) {
    let read = |p: &Path| fs::read_to_string(p).unwrap_or_default().trim().to_string();
    assert_eq!(read(&tracefs.join("trace_clock")), "local", "trace_clock");
    assert_eq!(read(&tracefs.join("buffer_size_kb")), "1024");
    assert_eq!(read(&tracefs.join("tracing_on")), "0");
    for (system, event) in EVENTS {
        let dir = tracefs.join("events").join(system).join(event);
        assert_eq!(read(&dir.join("enable")), "0", "enable {event}");
        if Some(event) != omit_filter {
            assert_eq!(read(&dir.join("filter")), "priorfiler", "filter {event}");
        }
    }
}

#[test]
fn record_restores_prior_values_and_copies_trace() {
    let root = fresh_root("ok");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let output = run_record(&root, &tracefs, &debugfs, &sysfs);
    assert!(
        output.status.success(),
        "record failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    assert_restored(&tracefs, None);

    let out = root.join("out");
    let trace = fs::read_to_string(out.join("trace.txt")).expect("trace.txt");
    assert!(trace.contains("drm_vblank_event"), "trace.txt: {trace}");
    assert!(
        trace.contains("amdgpu_refresh_rate_track"),
        "trace.txt: {trace}"
    );
    assert!(
        trace.contains(SAMPLE_TRACE.lines().next().unwrap()),
        "whole sample line kept"
    );

    let screen = fs::read_to_string(out.join("screen.txt")).expect("screen.txt");
    assert_eq!(
        screen.trim(),
        "card=1 connector=DP-1 crtc_index=0 crtc_id=83"
    );

    for (_, event) in EVENTS.iter().take(3) {
        let format = out.join("formats").join(format!("{event}.format"));
        assert!(format.exists(), "missing {}", format.display());
        assert!(fs::read_to_string(&format).unwrap().contains(event));
    }
    let meta = fs::read_to_string(out.join("meta.txt")).expect("meta.txt");
    assert!(meta.contains("start_ns="), "meta: {meta}");
    assert!(meta.contains("end_ns="), "meta: {meta}");
    assert!(meta.contains("lines_read=2"), "meta: {meta}");
}

#[test]
fn record_failure_after_save_still_restores_and_errors() {
    // The failure (a missing format file) happens after tracefs has been
    // written: trace_clock, buffer_size_kb, filters, enables and
    // tracing_on have all been changed by then and must be put back.
    let root = fresh_root("missing-format");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    fs::remove_file(tracefs.join("events/amdgpu_dm/amdgpu_dm_crtc_atomic_check/format"))
        .expect("remove format file");
    let output = run_record(&root, &tracefs, &debugfs, &sysfs);
    assert!(
        !output.status.success(),
        "record should fail when an event format file is missing"
    );
    assert_restored(&tracefs, None);
}

/// Put `content` into one tracefs file, run record, and check that it fails
/// with the "another tool" message and leaves every fake file as it was.
fn assert_unrestorable_readback_changes_nothing(name: &str, rel: &str, content: &str) {
    let root = fresh_root(name);
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    write(&tracefs.join(rel), content);

    let mut fake_files: Vec<PathBuf> = vec![
        tracefs.join("trace_clock"),
        tracefs.join("buffer_size_kb"),
        tracefs.join("tracing_on"),
        tracefs.join("trace"),
        tracefs.join("trace_pipe"),
    ];
    for (system, event) in EVENTS {
        let dir = tracefs.join("events").join(system).join(event);
        fake_files.push(dir.join("enable"));
        fake_files.push(dir.join("filter"));
        fake_files.push(dir.join("format"));
    }
    let before: Vec<String> = fake_files
        .iter()
        .map(|p| fs::read_to_string(p).expect("read fake file before"))
        .collect();

    let output = run_record(&root, &tracefs, &debugfs, &sysfs);
    assert!(
        !output.status.success(),
        "record should fail when {rel} reads {content:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("another tool is using tracing, stop it first"),
        "stderr should explain: {stderr}"
    );
    for (path, expected) in fake_files.iter().zip(before.iter()) {
        assert_eq!(
            &fs::read_to_string(path).expect("read fake file after"),
            expected,
            "fake file {} changed",
            path.display()
        );
    }
}

#[test]
fn unrestorable_enable_readback_fails_and_changes_nothing() {
    assert_unrestorable_readback_changes_nothing(
        "unrestorable-enable",
        "events/drm/drm_vblank_event/enable",
        "0*\n",
    );
}

#[test]
fn unrestorable_tracing_on_readback_fails_and_changes_nothing() {
    assert_unrestorable_readback_changes_nothing("unrestorable-tracing-on", "tracing_on", "X\n");
}

const OTHER_PROBE: &str = "p:other/probe some_fn\n";
const FLIP_EVENTS: [(&str, &str); 3] = [
    ("amdgpu_dm", "dcn_optc_lock_unlock_state"),
    ("amdgpu_dm", "amdgpu_dm_dc_pipe_state"),
    ("frametrace", "fams2_flip"),
];

/// Adds what --flip-events reads: kprobe_events holding another tool's probe,
/// the two display events, and the probe's event folder, which the kernel
/// would create when the probe line is appended.
fn add_flip_tree(root: &Path, tracefs: &Path, with_symbol: bool) -> PathBuf {
    write(&tracefs.join("kprobe_events"), OTHER_PROBE);
    for (system, event) in FLIP_EVENTS {
        let dir = tracefs.join("events").join(system).join(event);
        write(&dir.join("enable"), "0\n");
        write(&dir.join("filter"), "none\n");
        write(&dir.join("format"), &format!("format: {event}\n"));
    }
    let kallsyms = root.join("kallsyms");
    let mut content = String::from("ffffffffc0a00000 t dc_dmub_srv_other\t[amdgpu]\n");
    if with_symbol {
        content.push_str("ffffffffc0a1b2c0 t dc_dmub_srv_fams2_passthrough_flip\t[amdgpu]\n");
    }
    write(&kallsyms, &content);
    kallsyms
}

fn read_trimmed(path: &Path) -> String {
    fs::read_to_string(path)
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn assert_flip_events_restored(tracefs: &Path) {
    for (system, event) in FLIP_EVENTS {
        let dir = tracefs.join("events").join(system).join(event);
        assert_eq!(read_trimmed(&dir.join("enable")), "0", "enable {event}");
        assert_eq!(read_trimmed(&dir.join("filter")), "none", "filter {event}");
    }
}

fn flip_args(kallsyms: &Path) -> Vec<&str> {
    vec!["--flip-events", "--kallsyms", kallsyms.to_str().unwrap()]
}

#[test]
fn flip_events_add_the_probe_and_remove_it_on_exit() {
    let root = fresh_root("flip-ok");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let kallsyms = add_flip_tree(&root, &tracefs, true);
    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &flip_args(&kallsyms));
    assert!(
        output.status.success(),
        "record failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    assert_restored(&tracefs, None);
    assert_flip_events_restored(&tracefs);
    assert_eq!(
        fs::read_to_string(tracefs.join("kprobe_events")).unwrap(),
        format!(
            "{OTHER_PROBE}p:frametrace/fams2_flip dc_dmub_srv_fams2_passthrough_flip\n-:frametrace/fams2_flip\n"
        ),
        "probe appended after the other probe, then removed"
    );
    let out = root.join("out");
    for (_, event) in FLIP_EVENTS {
        let format = out.join("formats").join(format!("{event}.format"));
        assert!(format.exists(), "missing {}", format.display());
    }
    let meta = fs::read_to_string(out.join("meta.txt")).expect("meta.txt");
    assert!(meta.contains("flip_events=on\n"), "meta: {meta}");
    assert!(meta.contains("fams2_probe=on\n"), "meta: {meta}");
}

#[test]
fn leftover_probe_is_refused_and_nothing_changes() {
    let root = fresh_root("flip-leftover");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let kallsyms = add_flip_tree(&root, &tracefs, true);
    let leftover =
        format!("{OTHER_PROBE}p:frametrace/fams2_flip dc_dmub_srv_fams2_passthrough_flip\n");
    write(&tracefs.join("kprobe_events"), &leftover);

    let mut files = vec![
        tracefs.join("kprobe_events"),
        tracefs.join("trace_clock"),
        tracefs.join("buffer_size_kb"),
        tracefs.join("tracing_on"),
        tracefs.join("trace"),
    ];
    for (system, event) in EVENTS.iter().chain(FLIP_EVENTS.iter()) {
        let dir = tracefs.join("events").join(system).join(event);
        files.push(dir.join("enable"));
        files.push(dir.join("filter"));
    }
    let before: Vec<String> = files
        .iter()
        .map(|p| fs::read_to_string(p).expect("read before"))
        .collect();

    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &flip_args(&kallsyms));
    assert!(!output.status.success(), "a leftover probe must be refused");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("a frametrace probe already exists")
            && stderr.contains("echo 0 >")
            && stderr.contains("-:frametrace/fams2_flip"),
        "stderr should explain and give the removal line: {stderr}"
    );
    for (path, expected) in files.iter().zip(before.iter()) {
        assert_eq!(
            &fs::read_to_string(path).expect("read after"),
            expected,
            "{} changed",
            path.display()
        );
    }
}

#[test]
fn missing_symbol_records_without_the_probe() {
    let root = fresh_root("flip-nosym");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let kallsyms = add_flip_tree(&root, &tracefs, false);
    let mut near = fs::read_to_string(&kallsyms).unwrap();
    near.push_str("ffffffffc0a1b2c0 t dc_dmub_srv_fams2_passthrough_flip_v2\t[amdgpu]\n");
    write(&kallsyms, &near);
    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &flip_args(&kallsyms));
    assert!(
        output.status.success(),
        "record failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("dc_dmub_srv_fams2_passthrough_flip not in"),
        "stderr should warn: {stderr}"
    );
    assert_eq!(
        fs::read_to_string(tracefs.join("kprobe_events")).unwrap(),
        OTHER_PROBE
    );
    assert_restored(&tracefs, None);
    assert_flip_events_restored(&tracefs);
    let out = root.join("out");
    assert!(out
        .join("formats/dcn_optc_lock_unlock_state.format")
        .exists());
    assert!(!out.join("formats/fams2_flip.format").exists());
    let meta = fs::read_to_string(out.join("meta.txt")).expect("meta.txt");
    assert!(meta.contains("fams2_probe=absent\n"), "meta: {meta}");
}

#[test]
fn without_flip_events_kprobe_events_is_not_touched() {
    let root = fresh_root("flip-off");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    add_flip_tree(&root, &tracefs, true);
    let output = run_record(&root, &tracefs, &debugfs, &sysfs);
    assert!(output.status.success());
    assert_eq!(
        fs::read_to_string(tracefs.join("kprobe_events")).unwrap(),
        OTHER_PROBE
    );
    let out = root.join("out");
    assert!(!out
        .join("formats/dcn_optc_lock_unlock_state.format")
        .exists());
    let meta = fs::read_to_string(out.join("meta.txt")).expect("meta.txt");
    assert!(meta.contains("flip_events=off\n"), "meta: {meta}");
    assert!(meta.contains("fams2_probe=off\n"), "meta: {meta}");
}

#[test]
fn failure_after_adding_the_probe_still_removes_it() {
    let root = fresh_root("flip-fail");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let kallsyms = add_flip_tree(&root, &tracefs, true);
    fs::remove_file(tracefs.join("events/frametrace/fams2_flip/format"))
        .expect("remove probe format");
    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &flip_args(&kallsyms));
    assert!(
        !output.status.success(),
        "record should fail when the probe's format file is missing"
    );
    assert_restored(&tracefs, None);
    assert_flip_events_restored(&tracefs);
    assert_eq!(
        fs::read_to_string(tracefs.join("kprobe_events")).unwrap(),
        format!(
            "{OTHER_PROBE}p:frametrace/fams2_flip dc_dmub_srv_fams2_passthrough_flip\n-:frametrace/fams2_flip\n"
        ),
        "removal line written after the failure"
    );
}

#[test]
fn a_new_probe_that_reads_enabled_is_refused_and_removed() {
    let root = fresh_root("flip-enabled");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let kallsyms = add_flip_tree(&root, &tracefs, true);
    write(&tracefs.join("events/frametrace/fams2_flip/enable"), "1\n");
    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &flip_args(&kallsyms));
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("expected 0"), "stderr: {stderr}");
    assert_restored(&tracefs, None);
    // The kernel refuses to remove an enabled probe, so it must end disabled.
    assert_flip_events_restored(&tracefs);
    assert_eq!(
        fs::read_to_string(tracefs.join("kprobe_events")).unwrap(),
        format!(
            "{OTHER_PROBE}p:frametrace/fams2_flip dc_dmub_srv_fams2_passthrough_flip\n-:frametrace/fams2_flip\n"
        )
    );
}

#[test]
fn a_failed_probe_add_writes_no_removal_line() {
    use std::os::unix::fs::PermissionsExt;
    let root = fresh_root("flip-addfail");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let kallsyms = add_flip_tree(&root, &tracefs, true);
    let kprobe_events = tracefs.join("kprobe_events");
    fs::set_permissions(&kprobe_events, fs::Permissions::from_mode(0o444)).unwrap();
    if fs::OpenOptions::new()
        .append(true)
        .open(&kprobe_events)
        .is_ok()
    {
        // Running as root: read-only permissions do not stop the append.
        return;
    }
    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &flip_args(&kallsyms));
    fs::set_permissions(&kprobe_events, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("could not restore"), "stderr: {stderr}");
    assert_restored(&tracefs, None);
    assert_flip_events_restored(&tracefs);
    assert_eq!(fs::read_to_string(&kprobe_events).unwrap(), OTHER_PROBE);
}

fn add_flipq_event(tracefs: &Path) -> PathBuf {
    let dir = tracefs.join("events/amdgpu_dm/amdgpu_dm_flipq");
    write(&dir.join("enable"), "0\n");
    write(&dir.join("filter"), "result == 0\n");
    write(&dir.join("format"), "format: amdgpu_dm_flipq\n");
    dir
}

#[test]
fn a_setting_that_cannot_be_written_back_fails_the_recording() {
    let root = fresh_root("flipq-no-restore");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let flipq = add_flipq_event(&tracefs);
    let ready = root.join("ready");
    let mut child = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["record", "--out"])
        .arg(root.join("out"))
        .args(["--seconds", "1", "--tracefs"])
        .arg(&tracefs)
        .arg("--debugfs")
        .arg(&debugfs)
        .arg("--sysfs-drm")
        .arg(&sysfs)
        .arg("--flipq-event")
        .arg("--ready-file")
        .arg(&ready)
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("start frametrace record");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ready.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(ready.exists(), "no ready file within 10 s");
    // The cleared filter can no longer be written: a directory is in its place.
    fs::remove_file(flipq.join("filter")).expect("remove the filter file");
    fs::create_dir(flipq.join("filter")).expect("put a directory there");
    let output = child.wait_with_output().expect("wait for record");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("1 tracing settings could not be written back"),
        "stderr: {stderr}"
    );
    assert_restored(&tracefs, None);
}

#[test]
fn flipq_event_is_on_once_the_ready_file_exists_and_restored_after() {
    let root = fresh_root("flipq-ok");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let flipq = add_flipq_event(&tracefs);
    let ready = root.join("ready");
    let mut child = Command::new(env!("CARGO_BIN_EXE_frametrace"))
        .args(["record", "--out"])
        .arg(root.join("out"))
        .args(["--seconds", "1", "--tracefs"])
        .arg(&tracefs)
        .arg("--debugfs")
        .arg(&debugfs)
        .arg("--sysfs-drm")
        .arg(&sysfs)
        .arg("--flipq-event")
        .arg("--ready-file")
        .arg(&ready)
        .spawn()
        .expect("start frametrace record");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ready.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(ready.exists(), "no ready file within 10 s");
    // Read while record is still in its 1 s copy loop.
    let tracing_on = read_trimmed(&tracefs.join("tracing_on"));
    let flipq_enable = read_trimmed(&flipq.join("enable"));
    let flipq_filter = read_trimmed(&flipq.join("filter"));
    let vblank_enable = read_trimmed(&tracefs.join("events/drm/drm_vblank_event/enable"));
    let status = child.wait().expect("wait for record");
    assert!(status.success());
    assert_eq!(tracing_on, "1", "tracing_on when ready");
    assert_eq!(flipq_enable, "1", "flipq enable when ready");
    assert_eq!(
        flipq_filter, "0",
        "a filter left on the flipq event is cleared while recording"
    );
    assert_eq!(vblank_enable, "1", "vblank enable when ready");
    assert!(read_trimmed(&ready).starts_with("ready_ns="));

    assert_restored(&tracefs, None);
    assert_eq!(read_trimmed(&flipq.join("enable")), "0");
    assert_eq!(read_trimmed(&flipq.join("filter")), "result == 0");
    let out = root.join("out");
    assert!(out.join("formats/amdgpu_dm_flipq.format").exists());
    let meta = fs::read_to_string(out.join("meta.txt")).expect("meta.txt");
    assert!(meta.contains("flipq_event=on\n"), "meta: {meta}");
    assert!(meta.contains("amdgpu_dm/amdgpu_dm_flipq"), "meta: {meta}");
}

#[test]
fn missing_flipq_event_names_the_test_kernel_and_changes_nothing() {
    let root = fresh_root("flipq-missing");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let mut files = vec![
        tracefs.join("trace_clock"),
        tracefs.join("buffer_size_kb"),
        tracefs.join("tracing_on"),
        tracefs.join("trace"),
    ];
    for (system, event) in EVENTS {
        let dir = tracefs.join("events").join(system).join(event);
        files.push(dir.join("enable"));
        files.push(dir.join("filter"));
    }
    let before: Vec<String> = files
        .iter()
        .map(|p| fs::read_to_string(p).expect("read before"))
        .collect();
    let output = run_record_with(&root, &tracefs, &debugfs, &sysfs, &["--flipq-event"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("amdgpu_dm_flipq") && stderr.contains("flipq test kernel"),
        "stderr should name the test kernel: {stderr}"
    );
    for (path, expected) in files.iter().zip(before.iter()) {
        assert_eq!(
            &fs::read_to_string(path).expect("read after"),
            expected,
            "{} changed",
            path.display()
        );
    }
}

#[test]
fn existing_ready_file_is_refused() {
    let root = fresh_root("ready-exists");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let ready = root.join("ready");
    write(&ready, "ready_ns=1\n");
    let output = run_record_with(
        &root,
        &tracefs,
        &debugfs,
        &sysfs,
        &["--ready-file", ready.to_str().unwrap()],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("already exists"), "stderr: {stderr}");
    assert_eq!(read_trimmed(&tracefs.join("tracing_on")), "0");
    assert!(!root.join("out/trace.txt").exists());
}

#[test]
fn missing_flipq_event_leaves_no_out_folder_so_a_retry_can_reuse_it() {
    let root = fresh_root("flipq-retry");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let first = run_record_with(&root, &tracefs, &debugfs, &sysfs, &["--flipq-event"]);
    assert!(!first.status.success());
    assert!(!root.join("out").exists(), "the refused run made --out");

    add_flipq_event(&tracefs);
    let retry = run_record_with(&root, &tracefs, &debugfs, &sysfs, &["--flipq-event"]);
    assert!(
        retry.status.success(),
        "retry: {}",
        String::from_utf8_lossy(&retry.stderr)
    );
    assert!(root.join("out/screen.txt").exists());
    assert_restored(&tracefs, None);
}

#[test]
fn int_term_and_hup_each_stop_a_recording_and_restore_tracing() {
    for signal in ["INT", "TERM", "HUP"] {
        let root = fresh_root(&format!("signal-{signal}"));
        let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
        let ready = root.join("ready");
        let mut child = Command::new(env!("CARGO_BIN_EXE_frametrace"))
            .args(["record", "--out"])
            .arg(root.join("out"))
            .args(["--seconds", "30", "--tracefs"])
            .arg(&tracefs)
            .arg("--debugfs")
            .arg(&debugfs)
            .arg("--sysfs-drm")
            .arg(&sysfs)
            .arg("--ready-file")
            .arg(&ready)
            .spawn()
            .expect("start frametrace record");
        let started = std::time::Instant::now();
        while !ready.exists() && started.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(ready.exists(), "{signal}: no ready file within 10 s");
        assert_eq!(read_trimmed(&tracefs.join("tracing_on")), "1", "{signal}");
        let sent = Command::new("kill")
            .arg(format!("-{signal}"))
            .arg(child.id().to_string())
            .status()
            .expect("run kill");
        assert!(sent.success(), "{signal}: kill failed");
        let status = child.wait().expect("wait for record");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(20),
            "{signal}: record ran on to its time limit"
        );
        assert_eq!(status.code(), Some(0), "{signal}: exit status");
        assert_restored(&tracefs, None);
    }
}

#[test]
fn a_link_planted_at_the_ready_files_temporary_name_is_not_written_through() {
    let root = fresh_root("ready-link");
    let (tracefs, debugfs, sysfs) = build_fake_tree(&root, None);
    let victim = root.join("victim");
    write(&victim, "keep me\n");
    let ready = root.join("ready");
    std::os::unix::fs::symlink(&victim, root.join("ready.tmp")).expect("plant the link");
    let output = run_record_with(
        &root,
        &tracefs,
        &debugfs,
        &sysfs,
        &["--ready-file", ready.to_str().unwrap()],
    );
    assert!(!output.status.success());
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep me\n");
    assert!(!ready.exists(), "the ready file was still published");
    assert_restored(&tracefs, None);
}
