use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const DEFAULT_TRACEFS: &str = "/sys/kernel/tracing";
pub const DEFAULT_DEBUGFS: &str = "/sys/kernel/debug";
pub const DEFAULT_SYSFS_DRM: &str = "/sys/class/drm";
pub const DEFAULT_KALLSYMS: &str = "/proc/kallsyms";
/// Kernel function the firmware flip path goes through; probed with --flip-events.
const FAMS2_SYMBOL: &str = "dc_dmub_srv_fams2_passthrough_flip";
const PROBE_NAME: &str = "frametrace/fams2_flip";
const FLIPQ_EVENT: &str = "amdgpu_dm_flipq";
/// Total VRAM of the RX 9070 XT in bytes; identifies its cardN entry.
pub const VRAM_TOTAL_BYTES: u64 = 17_095_983_104;
const DRAIN_CAP_BYTES: u64 = 64 * 1024 * 1024;
const O_NONBLOCK: i32 = 0o4000;
const SIGHUP: i32 = 1;
const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;
/// Each of these ends a recording through the restore path. SIGHUP is in the
/// list because a closed terminal or ssh link sends it to a root recording.
const STOP_SIGNALS: [(i32, &str); 3] =
    [(SIGINT, "SIGINT"), (SIGTERM, "SIGTERM"), (SIGHUP, "SIGHUP")];
const CLOCK_MONOTONIC: i32 = 1;

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    STOP.store(true, Ordering::SeqCst);
}

#[allow(unsafe_code)]
mod ffi {
    use super::CLOCK_MONOTONIC;

    #[repr(C)]
    pub struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    extern "C" {
        pub fn signal(signum: i32, handler: usize) -> usize;
        pub fn clock_gettime(clk_id: i32, ts: *mut Timespec) -> i32;
    }

    /// Previous signal dispositions, restored on drop so every exit path
    /// from `run_record` puts them back.
    pub struct SignalRestore {
        prev: Vec<(i32, usize)>,
    }

    impl Drop for SignalRestore {
        fn drop(&mut self) {
            for (signum, handler) in self.prev.drain(..) {
                unsafe {
                    signal(signum, handler);
                }
            }
        }
    }

    pub fn install_signal_handlers() -> Result<SignalRestore, String> {
        let mut restore = SignalRestore { prev: Vec::new() };
        for (signum, name) in super::STOP_SIGNALS {
            let prev = unsafe { signal(signum, super::on_signal as extern "C" fn(i32) as usize) };
            if prev == usize::MAX {
                return Err(format!("could not install a handler for {name}"));
            }
            restore.prev.push((signum, prev));
        }
        Ok(restore)
    }

    pub fn monotonic_ns() -> u64 {
        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
        if rc != 0 {
            return 0;
        }
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    }
}

pub fn monotonic_ns() -> u64 {
    ffi::monotonic_ns()
}

#[derive(Debug, Clone)]
pub struct RecordOptions {
    pub out: PathBuf,
    pub seconds: u64,
    pub connector: Option<String>,
    pub card: Option<u32>,
    pub commit_events: bool,
    pub flip_events: bool,
    pub flipq_event: bool,
    pub ready_file: Option<PathBuf>,
    pub tracefs: PathBuf,
    pub debugfs: PathBuf,
    pub sysfs_drm: PathBuf,
    pub kallsyms: PathBuf,
}

impl Default for RecordOptions {
    fn default() -> Self {
        Self {
            out: PathBuf::new(),
            seconds: 60,
            connector: None,
            card: None,
            commit_events: false,
            flip_events: false,
            flipq_event: false,
            ready_file: None,
            tracefs: PathBuf::from(DEFAULT_TRACEFS),
            debugfs: PathBuf::from(DEFAULT_DEBUGFS),
            sysfs_drm: PathBuf::from(DEFAULT_SYSFS_DRM),
            kallsyms: PathBuf::from(DEFAULT_KALLSYMS),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Screen {
    pub card: u32,
    pub connector: String,
    pub crtc_index: u32,
    pub crtc_id: u32,
}

#[derive(Debug, Clone)]
struct EventSpec {
    system: &'static str,
    name: &'static str,
    filter: Option<String>,
}

impl EventSpec {
    fn dir(&self, tracefs: &Path) -> PathBuf {
        tracefs.join("events").join(self.system).join(self.name)
    }
    fn label(&self) -> String {
        format!("{}/{}", self.system, self.name)
    }
}

fn event_specs(
    screen: &Screen,
    commit_events: bool,
    flip_events: bool,
    flipq_event: bool,
) -> Vec<EventSpec> {
    let mut events = vec![
        EventSpec {
            system: "drm",
            name: "drm_vblank_event",
            filter: Some(format!("crtc == {}", screen.crtc_index)),
        },
        EventSpec {
            system: "amdgpu_dm",
            name: "amdgpu_refresh_rate_track",
            filter: Some(format!("crtc_index == {}", screen.crtc_index)),
        },
        EventSpec {
            system: "amdgpu_dm",
            name: "amdgpu_dm_crtc_atomic_check",
            filter: Some(format!("crtc_id == {}", screen.crtc_id)),
        },
    ];
    if commit_events {
        events.push(EventSpec {
            system: "amdgpu_dm",
            name: "amdgpu_dm_atomic_commit_tail_begin",
            filter: None,
        });
        events.push(EventSpec {
            system: "amdgpu_dm",
            name: "amdgpu_dm_atomic_commit_tail_finish",
            filter: None,
        });
    }
    // The optc instance and pipe of the screen are not known in advance, so
    // these stay unfiltered and flipgap selects afterwards.
    if flip_events {
        events.push(EventSpec {
            system: "amdgpu_dm",
            name: "dcn_optc_lock_unlock_state",
            filter: None,
        });
        events.push(EventSpec {
            system: "amdgpu_dm",
            name: "amdgpu_dm_dc_pipe_state",
            filter: None,
        });
    }
    // Unfiltered so that flipq can check the card and CRTC every event names.
    // "0" clears a filter someone left on the event, which would otherwise
    // drop requests from the recording without a trace of it.
    if flipq_event {
        events.push(EventSpec {
            system: "amdgpu_dm",
            name: FLIPQ_EVENT,
            filter: Some("0".to_string()),
        });
    }
    events
}

fn probe_event() -> EventSpec {
    EventSpec {
        system: "frametrace",
        name: "fams2_flip",
        filter: None,
    }
}

fn kallsyms_has(content: &str, symbol: &str) -> bool {
    content
        .lines()
        .any(|line| line.split_whitespace().nth(2) == Some(symbol))
}

/// kprobe_events must only ever be appended to: opening it with truncate
/// deletes every probe on the system, including other tools' probes.
fn append_value(path: &Path, value: &str) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|e| format!("could not open {}: {e}", path.display()))?;
    file.write_all(value.as_bytes())
        .map_err(|e| format!("could not write {}: {e}", path.display()))
}

struct SavedFile {
    path: PathBuf,
    value: String,
    append: bool,
}

/// Restores every saved tracefs file in reverse order on drop (or on an
/// explicit `restore` call). A failed write is reported and the rest still run.
#[derive(Default)]
struct Guard {
    saved: Vec<SavedFile>,
}

impl Guard {
    /// Registers a prior value read (and validated) earlier, immediately
    /// before the file is written. Files never registered are never
    /// written back.
    fn register(&mut self, path: &Path, value: &str) {
        self.saved.push(SavedFile {
            path: path.to_path_buf(),
            value: value.to_string(),
            append: false,
        });
    }

    fn register_append(&mut self, path: &Path, line: &str) {
        self.saved.push(SavedFile {
            path: path.to_path_buf(),
            value: line.to_string(),
            append: true,
        });
    }

    fn save_trace_clock(&mut self, path: &Path) -> Result<(), String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("could not read {}: {e}", path.display()))?;
        // Parse before registering: an unparseable read-back must not be
        // registered, or restore would write it back as is.
        let selected = parse_trace_clock(&raw).ok_or_else(|| {
            format!(
                "could not find the selected clock in {}: {:?}",
                path.display(),
                raw.trim()
            )
        })?;
        // trace_clock takes the clock name alone, not the bracketed list.
        self.register(path, &selected);
        Ok(())
    }

    /// Returns how many saved values could not be written back.
    fn restore(&mut self) -> usize {
        let mut failed = 0;
        for entry in self.saved.drain(..).rev() {
            let written = if entry.append {
                append_value(&entry.path, &entry.value)
            } else {
                fs::write(&entry.path, &entry.value)
                    .map_err(|e| format!("could not write {}: {e}", entry.path.display()))
            };
            if let Err(e) = written {
                eprintln!("frametrace: warning: could not restore: {e}");
                failed += 1;
            }
        }
        failed
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.restore();
    }
}

/// The selected clock is the token inside `[...]` in the trace_clock file.
fn parse_trace_clock(content: &str) -> Option<String> {
    let start = content.find('[')?;
    let rest = &content[start + 1..];
    let end = rest.find(']')?;
    let name = rest[..end].trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

/// An event filter file reads "none" when no filter is set; writing "0" clears it.
fn restorable_filter(raw: &str) -> String {
    if raw.trim() == "none" {
        "0".to_string()
    } else {
        raw.to_string()
    }
}

/// buffer_size_kb reads "7 (expanded: 1408)" until the buffer first grows;
/// the expanded size is the one to write back.
fn restorable_buffer_size(raw: &str) -> String {
    match raw.split_once("(expanded:") {
        Some((_, rest)) => rest.trim().trim_end_matches(')').trim().to_string(),
        None => raw.to_string(),
    }
}

/// Written through a temporary name and renamed, so a script that sees the
/// file also sees its whole content. The temporary file must be new: record
/// runs as root, and writing through a link someone left at that name would
/// overwrite the file it points to.
fn write_ready_file(path: &Path, ready_ns: u64) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .and_then(|mut file| file.write_all(format!("ready_ns={ready_ns}\n").as_bytes()))
        .map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        format!(
            "could not rename {} to {}: {e}",
            tmp.display(),
            path.display()
        )
    })
}

fn write_value(path: &Path, value: &str) -> Result<(), String> {
    fs::write(path, format!("{value}\n"))
        .map_err(|e| format!("could not write {}: {e}", path.display()))
}

fn resolve_card(sysfs_drm: &Path, card_override: Option<u32>) -> Result<u32, String> {
    if let Some(card) = card_override {
        return Ok(card);
    }
    let entries = fs::read_dir(sysfs_drm)
        .map_err(|e| format!("could not list {}: {e}", sysfs_drm.display()))?;
    let mut matches = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("could not list {}: {e}", sysfs_drm.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(minor) = name.strip_prefix("card") else {
            continue;
        };
        if minor.is_empty() || !minor.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(minor_num) = minor.parse::<u32>() else {
            continue;
        };
        let vram_path = entry.path().join("device/mem_info_vram_total");
        let Ok(text) = fs::read_to_string(&vram_path) else {
            continue;
        };
        if text.trim() == VRAM_TOTAL_BYTES.to_string() {
            matches.push(minor_num);
        }
    }
    match matches.as_slice() {
        [only] => Ok(*only),
        [] => Err(format!(
            "no DRM card with {} bytes of VRAM found under {}; use --card N",
            VRAM_TOTAL_BYTES,
            sysfs_drm.display()
        )),
        many => Err(format!(
            "several DRM cards have {} bytes of VRAM ({many:?}); use --card N",
            VRAM_TOTAL_BYTES
        )),
    }
}

fn resolve_connector(
    sysfs_drm: &Path,
    card: u32,
    connector_override: Option<&str>,
) -> Result<String, String> {
    let prefix = format!("card{card}-");
    let entries = fs::read_dir(sysfs_drm)
        .map_err(|e| format!("could not list {}: {e}", sysfs_drm.display()))?;
    let mut connected = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("could not list {}: {e}", sysfs_drm.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(connector) = name.strip_prefix(&prefix) else {
            continue;
        };
        let status = fs::read_to_string(entry.path().join("status"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if status == "connected" {
            connected.push(connector.to_string());
        }
    }
    connected.sort();
    if let Some(wanted) = connector_override {
        if connected.iter().any(|c| c == wanted) {
            return Ok(wanted.to_string());
        }
        return Err(format!(
            "connector {wanted} is not connected on card{card} (connected: {})",
            if connected.is_empty() {
                "none".to_string()
            } else {
                connected.join(", ")
            }
        ));
    }
    match connected.as_slice() {
        [only] => Ok(only.clone()),
        [] => Err(format!("no connected connector found on card{card}")),
        many => Err(format!(
            "several connected connectors on card{card} ({}); use --connector NAME",
            many.join(", ")
        )),
    }
}

struct ConnectorBlock {
    name: String,
    // None = no crtc= line seen; Some(None) = crtc=(null); Some(Some(i)) = index.
    crtc_index: Option<Option<u32>>,
}

/// Parse the debugfs DRM state file into crtc index -> object id plus each
/// connector's CRTC index.
fn parse_dri_state(text: &str) -> (BTreeMap<u32, u32>, Vec<ConnectorBlock>) {
    let mut crtcs: BTreeMap<u32, u32> = BTreeMap::new();
    let mut connectors: Vec<ConnectorBlock> = Vec::new();
    let mut current: Option<usize> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("crtc[") {
            if let Some((id, tail)) = rest.split_once("]: crtc-") {
                if let (Ok(id), Ok(idx)) = (id.trim().parse::<u32>(), tail.trim().parse::<u32>()) {
                    crtcs.insert(idx, id);
                }
            }
            current = None;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("connector[") {
            if let Some((_, name)) = rest.split_once("]: ") {
                connectors.push(ConnectorBlock {
                    name: name.trim().to_string(),
                    crtc_index: None,
                });
                current = Some(connectors.len() - 1);
            } else {
                current = None;
            }
            continue;
        }
        if !line.starts_with(|c: char| c.is_whitespace()) && !trimmed.is_empty() {
            current = None;
            continue;
        }
        if let Some(i) = current {
            if let Some(block) = connectors.get_mut(i) {
                if let Some(value) = trimmed.strip_prefix("crtc=") {
                    let value = value.trim();
                    block.crtc_index = Some(match value.strip_prefix("crtc-") {
                        Some(idx) => idx.trim().parse::<u32>().ok(),
                        _ => None,
                    });
                }
            }
        }
    }
    (crtcs, connectors)
}

fn resolve_screen(opts: &RecordOptions) -> Result<Screen, String> {
    let card = resolve_card(&opts.sysfs_drm, opts.card)?;
    let connector = resolve_connector(&opts.sysfs_drm, card, opts.connector.as_deref())?;
    // Accept both <debugfs>/dri/<card>/state (the real layout) and a folder
    // pointed straight at the dri directory.
    let nested = opts
        .debugfs
        .join("dri")
        .join(card.to_string())
        .join("state");
    let direct = opts.debugfs.join(card.to_string()).join("state");
    let state_path = if nested.exists() || !direct.exists() {
        nested
    } else {
        direct
    };
    let text = fs::read_to_string(&state_path)
        .map_err(|e| format!("could not read {}: {e}", state_path.display()))?;
    let (crtcs, connectors) = parse_dri_state(&text);
    let block = connectors
        .iter()
        .find(|b| b.name == connector)
        .ok_or_else(|| {
            format!(
                "connector {connector} not found in {}",
                state_path.display()
            )
        })?;
    let crtc_index = block
        .crtc_index
        .ok_or_else(|| {
            format!(
                "connector {connector} has no crtc= line in {}",
                state_path.display()
            )
        })?
        .ok_or_else(|| format!("connector {connector} is not attached to a CRTC (crtc=(null))"))?;
    let crtc_id = crtcs.get(&crtc_index).copied().ok_or_else(|| {
        format!(
            "CRTC index {crtc_index} for connector {connector} not found in {}",
            state_path.display()
        )
    })?;
    Ok(Screen {
        card,
        connector,
        crtc_index,
        crtc_id,
    })
}

pub fn run_record(opts: &RecordOptions) -> Result<(), String> {
    if opts.out.as_os_str().is_empty() {
        return Err("--out must not be empty".to_string());
    }
    if opts.seconds > 86400 {
        return Err("--seconds must be at most 86400".to_string());
    }
    // A marker left by an earlier run would start the test before tracing is on.
    if let Some(ready) = &opts.ready_file {
        if ready.exists() {
            return Err(format!(
                "{} already exists; remove it or choose another --ready-file",
                ready.display()
            ));
        }
    }
    // Before the out folder exists, so a retry can reuse the same --out.
    if opts.flipq_event {
        let dir = opts.tracefs.join("events/amdgpu_dm").join(FLIPQ_EVENT);
        if !dir.is_dir() {
            return Err(format!(
                "{} does not exist. amdgpu_dm:{FLIPQ_EVENT} is only in the F8a flipq test kernel; boot that kernel or drop --flipq-event",
                dir.display()
            ));
        }
    }
    STOP.store(false, Ordering::SeqCst);
    // Restores the previous dispositions on drop, on every return path.
    // Installation fails before any tracefs access.
    let _signals = ffi::install_signal_handlers()?;
    let start_ns = monotonic_ns();

    if opts.out.exists() {
        if !opts.out.is_dir() {
            return Err(format!(
                "{} exists and is not a directory",
                opts.out.display()
            ));
        }
        let mut entries = fs::read_dir(&opts.out)
            .map_err(|e| format!("could not list {}: {e}", opts.out.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "{} already exists and is not empty; refusing to overwrite it",
                opts.out.display()
            ));
        }
    } else {
        fs::create_dir_all(&opts.out)
            .map_err(|e| format!("could not create {}: {e}", opts.out.display()))?;
    }

    let screen = resolve_screen(opts)?;
    let screen_line = format!(
        "card={} connector={} crtc_index={} crtc_id={}\n",
        screen.card, screen.connector, screen.crtc_index, screen.crtc_id
    );
    fs::write(opts.out.join("screen.txt"), &screen_line)
        .map_err(|e| format!("could not write screen.txt: {e}"))?;

    let mut events = event_specs(
        &screen,
        opts.commit_events,
        opts.flip_events,
        opts.flipq_event,
    );
    let tracefs = opts.tracefs.clone();
    let trace_clock_path = tracefs.join("trace_clock");
    let buffer_size_path = tracefs.join("buffer_size_kb");
    let tracing_on_path = tracefs.join("tracing_on");
    let kprobe_events_path = tracefs.join("kprobe_events");
    let mut probe_state = if opts.flip_events { "absent" } else { "off" };
    let mut guard = Guard::default();
    let mut lines_read: u64 = 0;
    let mut pipe: Option<File> = None;
    let mut trace_out: Option<File> = None;
    let mut enabled_events: Vec<PathBuf> = Vec::new();
    let mut tracing_on_enabled = false;

    let mut result = (|| -> Result<(), String> {
        // Read and validate every prior value first, without registering
        // anything: a failure here changes nothing in tracefs.
        let trace_clock_raw = fs::read_to_string(&trace_clock_path)
            .map_err(|e| format!("could not read {}: {e}", trace_clock_path.display()))?;
        parse_trace_clock(&trace_clock_raw).ok_or_else(|| {
            format!(
                "could not find the selected clock in {}: {:?}",
                trace_clock_path.display(),
                trace_clock_raw.trim()
            )
        })?;
        let buffer_raw = fs::read_to_string(&buffer_size_path)
            .map_err(|e| format!("could not read {}: {e}", buffer_size_path.display()))?;
        let buffer_prior = restorable_buffer_size(&buffer_raw);
        let buffer_prior = buffer_prior.trim().to_string();
        if buffer_prior.parse::<u64>().is_err() {
            return Err(format!(
                "{} reads '{}'; another tool is using tracing, stop it first",
                buffer_size_path.display(),
                buffer_prior
            ));
        }
        let tracing_on_prior = fs::read_to_string(&tracing_on_path)
            .map_err(|e| format!("could not read {}: {e}", tracing_on_path.display()))?;
        if tracing_on_prior.trim() != "0" && tracing_on_prior.trim() != "1" {
            return Err(format!(
                "{} reads '{}'; another tool is using tracing, stop it first",
                tracing_on_path.display(),
                tracing_on_prior.trim()
            ));
        }
        // Prior (enable, filter-if-set) per event, in event order.
        let mut event_priors: Vec<(String, Option<String>)> = Vec::new();
        for event in &events {
            let dir = event.dir(&tracefs);
            let enable_path = dir.join("enable");
            let enable_raw = fs::read_to_string(&enable_path)
                .map_err(|e| format!("could not read {}: {e}", enable_path.display()))?;
            let enable_trimmed = enable_raw.trim();
            if enable_trimmed != "0" && enable_trimmed != "1" {
                return Err(format!(
                    "{} reads '{}'; another tool is using tracing, stop it first",
                    enable_path.display(),
                    enable_trimmed
                ));
            }
            let filter_prior = if event.filter.is_some() {
                let filter_path = dir.join("filter");
                let raw = fs::read_to_string(&filter_path)
                    .map_err(|e| format!("could not read {}: {e}", filter_path.display()))?;
                Some(restorable_filter(&raw))
            } else {
                None
            };
            event_priors.push((enable_raw, filter_prior));
        }
        let mut want_probe = false;
        if opts.flip_events {
            let kprobes = fs::read_to_string(&kprobe_events_path)
                .map_err(|e| format!("could not read {}: {e}", kprobe_events_path.display()))?;
            if kprobes.contains(PROBE_NAME) {
                return Err(format!(
                    "a frametrace probe already exists; remove it with `echo 0 > {}` and then `echo '-:{PROBE_NAME}' >> {}`",
                    probe_event().dir(&tracefs).join("enable").display(),
                    kprobe_events_path.display()
                ));
            }
            let kallsyms = fs::read_to_string(&opts.kallsyms)
                .map_err(|e| format!("could not read {}: {e}", opts.kallsyms.display()))?;
            want_probe = kallsyms_has(&kallsyms, FAMS2_SYMBOL);
            if !want_probe {
                eprintln!(
                    "frametrace: warning: {FAMS2_SYMBOL} not in {}; recording without the firmware flip probe",
                    opts.kallsyms.display()
                );
            }
        }

        // Set up tracing, registering each file with the guard immediately
        // before writing it. Reverse restore then turns tracing_on and the
        // events off before it clears filters.
        guard.save_trace_clock(&trace_clock_path)?;
        write_value(&trace_clock_path, "mono")?;
        guard.register(&buffer_size_path, &buffer_prior);
        write_value(&buffer_size_path, "8192")?;
        fs::write(tracefs.join("trace"), "")
            .map_err(|e| format!("could not clear {}: {e}", tracefs.join("trace").display()))?;
        if want_probe {
            // A failed append creates no probe, so the removal is registered
            // only after it succeeds, and before the probe's enable, so
            // reverse restore disables the probe and only then removes it.
            append_value(
                &kprobe_events_path,
                &format!("p:{PROBE_NAME} {FAMS2_SYMBOL}\n"),
            )?;
            guard.register_append(&kprobe_events_path, &format!("-:{PROBE_NAME}\n"));
            let probe = probe_event();
            let enable_path = probe.dir(&tracefs).join("enable");
            let enable_raw = fs::read_to_string(&enable_path).map_err(|e| {
                format!(
                    "the probe was added but {} cannot be read: {e}",
                    enable_path.display()
                )
            })?;
            // The kernel refuses to remove an enabled probe, so restore must
            // write 0 whatever a new probe reads, including on the refusal below.
            guard.register(&enable_path, "0\n");
            if enable_raw.trim() != "0" {
                return Err(format!(
                    "{} reads '{}' after adding the probe, expected 0",
                    enable_path.display(),
                    enable_raw.trim()
                ));
            }
            write_value(&enable_path, "1")?;
            enabled_events.push(enable_path);
            probe_state = "on";
        }
        for (event, (enable_prior, filter_prior)) in events.iter().zip(event_priors.iter()) {
            let dir = event.dir(&tracefs);
            if let Some(filter) = &event.filter {
                if let Some(prior) = filter_prior {
                    guard.register(&dir.join("filter"), prior);
                }
                write_value(&dir.join("filter"), filter)?;
            }
            // A missing enable/format file must fail the run, not pass quietly.
            guard.register(&dir.join("enable"), enable_prior);
            write_value(&dir.join("enable"), "1")?;
            enabled_events.push(dir.join("enable"));
        }
        if probe_state == "on" {
            events.push(probe_event());
        }
        guard.register(&tracing_on_path, &tracing_on_prior);
        write_value(&tracing_on_path, "1")?;
        tracing_on_enabled = true;

        let formats_dir = opts.out.join("formats");
        fs::create_dir_all(&formats_dir)
            .map_err(|e| format!("could not create {}: {e}", formats_dir.display()))?;
        for event in &events {
            let src = event.dir(&tracefs).join("format");
            let dst = formats_dir.join(format!("{}.format", event.name));
            fs::copy(&src, &dst).map_err(|e| {
                format!("could not copy {} to {}: {e}", src.display(), dst.display())
            })?;
        }

        let opened = OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(tracefs.join("trace_pipe"))
            .map_err(|e| {
                format!(
                    "could not open {}: {e}",
                    tracefs.join("trace_pipe").display()
                )
            })?;
        let out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(opts.out.join("trace.txt"))
            .map_err(|e| format!("could not open trace.txt: {e}"))?;

        println!(
            "recording {} crtc {} for {} s; Ctrl-C stops early",
            screen.connector, screen.crtc_index, opts.seconds
        );
        // Kept in the outer variables so the final drain runs even if the
        // copy loop fails.
        pipe = Some(opened);
        trace_out = Some(out);
        if let Some(ready) = &opts.ready_file {
            write_ready_file(ready, monotonic_ns())?;
        }
        copy_loop(
            pipe.as_mut().expect("pipe just set"),
            trace_out.as_mut().expect("trace output just set"),
            opts.seconds,
            &mut lines_read,
        )?;
        Ok(())
    })();

    // Stop first, then drain whatever is left, close, and only then
    // restore, in every case.
    if tracing_on_enabled {
        if let Err(e) = write_value(&tracing_on_path, "0") {
            eprintln!("frametrace: warning: could not stop tracing: {e}");
        }
    }
    for enable_path in &enabled_events {
        if let Err(e) = write_value(enable_path, "0") {
            eprintln!("frametrace: warning: could not disable {enable_path:?}: {e}");
        }
    }
    if let (Some(p), Some(out)) = (pipe.as_mut(), trace_out.as_mut()) {
        if let Err(e) = drain(p, out, &mut lines_read) {
            if result.is_ok() {
                result = Err(e);
            } else {
                eprintln!("frametrace: warning: draining trace_pipe failed: {e}");
            }
        }
    }
    drop(pipe.take());
    drop(trace_out.take());
    let not_restored = guard.restore();
    if not_restored > 0 && result.is_ok() {
        result = Err(format!(
            "{not_restored} tracing settings could not be written back; see the warnings above"
        ));
    }
    let end_ns = monotonic_ns();

    let kernel_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let events_used = events
        .iter()
        .map(|e| e.label())
        .collect::<Vec<_>>()
        .join(",");
    let flip_events = if opts.flip_events { "on" } else { "off" };
    let flipq_event = if opts.flipq_event { "on" } else { "off" };
    let meta = format!(
        "kernel_release={kernel_release}\nstart_ns={start_ns}\nend_ns={end_ns}\nlines_read={lines_read}\nevents_used={events_used}\nflip_events={flip_events}\nfams2_probe={probe_state}\nflipq_event={flipq_event}\n"
    );
    if let Err(e) = fs::write(opts.out.join("meta.txt"), &meta) {
        eprintln!("frametrace: warning: could not write meta.txt: {e}");
        if result.is_ok() {
            return Err(format!("could not write meta.txt: {e}"));
        }
    }

    match &result {
        Ok(()) => {
            println!(
                "stopped: wrote {} lines to {}",
                lines_read,
                opts.out.join("trace.txt").display()
            );
            Ok(())
        }
        Err(e) => Err(e.clone()),
    }
}

fn copy_loop(
    pipe: &mut File,
    out: &mut File,
    seconds: u64,
    lines_read: &mut u64,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let mut buf = [0u8; 8192];
    while Instant::now() < deadline && !STOP.load(Ordering::SeqCst) {
        match pipe.read(&mut buf) {
            Ok(0) => std::thread::sleep(Duration::from_millis(20)),
            Ok(n) => {
                out.write_all(&buf[..n])
                    .map_err(|e| format!("could not write trace.txt: {e}"))?;
                *lines_read += buf[..n].iter().filter(|&&b| b == b'\n').count() as u64;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20))
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("could not read trace_pipe: {e}")),
        }
    }
    Ok(())
}

fn drain(pipe: &mut File, out: &mut File, lines_read: &mut u64) -> Result<(), String> {
    let mut buf = [0u8; 8192];
    let mut drained: u64 = 0;
    loop {
        if drained >= DRAIN_CAP_BYTES {
            return Err(format!(
                "stopped draining trace_pipe after {} MiB; trace.txt is incomplete",
                DRAIN_CAP_BYTES / (1024 * 1024)
            ));
        }
        match pipe.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                out.write_all(&buf[..n])
                    .map_err(|e| format!("could not write trace.txt: {e}"))?;
                *lines_read += buf[..n].iter().filter(|&&b| b == b'\n').count() as u64;
                drained += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("could not read trace_pipe: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_filter_restores_as_clear() {
        assert_eq!(restorable_filter("none\n"), "0");
        assert_eq!(restorable_filter("crtc == 1\n"), "crtc == 1\n");
    }

    #[test]
    fn unexpanded_buffer_size_restores_expanded_value() {
        assert_eq!(restorable_buffer_size("7 (expanded: 1408)\n"), "1408");
        assert_eq!(restorable_buffer_size("1024\n"), "1024\n");
    }

    #[test]
    fn selected_trace_clock_is_the_bracketed_name() {
        assert_eq!(
            parse_trace_clock("local global [mono] boot\n").as_deref(),
            Some("mono")
        );
        assert_eq!(parse_trace_clock("local global\n"), None);
    }
}
