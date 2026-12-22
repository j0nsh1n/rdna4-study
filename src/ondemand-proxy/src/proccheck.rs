//! Scanning a `/proc`-shaped tree for processes that match the block rules.
//!
//! The root is a parameter so the matcher can be exercised against a fake tree
//! in tests; production passes `/proc`.

use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    Comm,
    Argv0,
    ArgvSuffix,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMatch {
    pub pid: u32,
    /// Human-readable evidence: which name/argument matched.
    pub evidence: String,
    pub kind: MatchKind,
}

/// Linux truncates the `comm` field to 15 bytes, so a longer block name can
/// only ever match its first 15 bytes there.
const COMM_LEN: usize = 15;

/// Returns the lowest-pid process whose `comm` or `argv[0]` basename equals one
/// of `names` (ASCII case-insensitive), or any `argv` item ending with `suffix`
/// (ASCII case-insensitive). `own_pid` and `skip_pid` (the proxy's own backend
/// child) are skipped. Entries whose files cannot be read are skipped.
pub fn is_blocked(
    root: &Path,
    own_pid: u32,
    skip_pid: Option<u32>,
    names: &[String],
    suffix: Option<&str>,
) -> Option<BlockMatch> {
    let suffix = suffix.map(str::to_ascii_lowercase);
    scan_pids(root, own_pid, skip_pid)?
        .into_iter()
        .find_map(|pid| {
            let (comm, argv) = read_process(&root.join(pid.to_string()))?;
            match_process(pid, comm.as_deref(), &argv, names, suffix.as_deref())
        })
}

/// Like [`is_blocked`], but ignores a process when every name it matched is in
/// `allow`, compared ASCII case-insensitively. A process matches block names by
/// `comm` or `argv[0]`, and the basename of each `argv` item that ends with
/// `suffix`. That basename splits on both `/` and `\` so Windows paths work.
/// With `allow` empty this is [`is_blocked`].
pub fn is_blocked_allowing(
    root: &Path,
    own_pid: u32,
    skip_pid: Option<u32>,
    names: &[String],
    suffix: Option<&str>,
    allow: &[String],
) -> Option<BlockMatch> {
    if allow.is_empty() {
        return is_blocked(root, own_pid, skip_pid, names, suffix);
    }
    let suffix = suffix.map(str::to_ascii_lowercase);
    scan_pids(root, own_pid, skip_pid)?
        .into_iter()
        .find_map(|pid| {
            let (comm, argv) = read_process(&root.join(pid.to_string()))?;
            let found = match_process(pid, comm.as_deref(), &argv, names, suffix.as_deref())?;
            let allowed = |name: &str| allow.iter().any(|ok| ok.eq_ignore_ascii_case(name));
            let names_ok = names
                .iter()
                .filter(|name| names_match(comm.as_deref(), &argv, name))
                .all(|name| allowed(name));
            let suffix_ok = suffix.as_deref().is_none_or(|suffix| {
                argv.iter()
                    .filter(|item| item.to_ascii_lowercase().ends_with(suffix))
                    .all(|item| allowed(item.rsplit(['/', '\\']).next().unwrap_or(item)))
            });
            if names_ok && suffix_ok {
                None
            } else {
                Some(found)
            }
        })
}

/// Numeric entries of `root` other than `own_pid` and `skip_pid`, in pid order.
fn scan_pids(root: &Path, own_pid: u32, skip_pid: Option<u32>) -> Option<Vec<u32>> {
    let read_dir = fs::read_dir(root).ok()?;

    let mut pids = Vec::new();
    for entry in read_dir.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == own_pid || Some(pid) == skip_pid {
            continue;
        }
        pids.push(pid);
    }
    pids.sort_unstable();
    Some(pids)
}

/// Compares `comm` with a block name, also trying the name's 15-byte prefix
/// because Linux truncates `comm` to that length.
fn comm_matches(comm: &str, name: &str) -> bool {
    if comm.eq_ignore_ascii_case(name) {
        return true;
    }
    let name = name.as_bytes();
    if name.len() <= COMM_LEN || comm.len() != COMM_LEN {
        return false;
    }
    name[..COMM_LEN].eq_ignore_ascii_case(comm.as_bytes())
}

/// `argv[0]`'s basename; the whole item when it has none.
fn argv0_basename(argv0: &str) -> String {
    Path::new(argv0)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| argv0.to_string())
}

/// Whether block name `name` matches by `comm` or by `argv[0]`'s basename.
fn names_match(comm: Option<&str>, argv: &[String], name: &str) -> bool {
    comm.is_some_and(|comm| comm_matches(comm, name))
        || argv
            .first()
            .is_some_and(|argv0| name.eq_ignore_ascii_case(&argv0_basename(argv0)))
}

/// The process's `comm` and `argv`; `None` when neither file can be read.
fn read_process(dir: &Path) -> Option<(Option<String>, Vec<String>)> {
    let comm_raw = fs::read(dir.join("comm")).ok();
    let cmdline_raw = fs::read(dir.join("cmdline")).ok();
    if comm_raw.is_none() && cmdline_raw.is_none() {
        return None;
    }

    let comm = comm_raw.map(|bytes| {
        String::from_utf8_lossy(&bytes)
            .trim_end_matches(['\n', '\r'])
            .to_string()
    });
    let argv: Vec<String> = cmdline_raw
        .map(|bytes| {
            bytes
                .split(|byte| *byte == 0)
                .filter(|item| !item.is_empty())
                .map(|item| String::from_utf8_lossy(item).into_owned())
                .collect()
        })
        .unwrap_or_default();
    Some((comm, argv))
}

fn match_process(
    pid: u32,
    comm: Option<&str>,
    argv: &[String],
    names: &[String],
    suffix: Option<&str>,
) -> Option<BlockMatch> {
    if let Some(comm) = comm {
        if let Some(name) = names.iter().find(|name| comm_matches(comm, name)) {
            let note = if comm.eq_ignore_ascii_case(name) {
                String::new()
            } else {
                format!(" (comm truncated to {COMM_LEN} bytes)")
            };
            return Some(BlockMatch {
                pid,
                evidence: format!("comm {comm:?} matches block name {name:?}{note}"),
                kind: MatchKind::Comm,
            });
        }
    }

    if let Some(argv0) = argv.first() {
        let basename = argv0_basename(argv0);
        if let Some(name) = names
            .iter()
            .find(|name| name.eq_ignore_ascii_case(&basename))
        {
            return Some(BlockMatch {
                pid,
                evidence: format!("argv[0] basename {basename:?} equals block name {name:?}"),
                kind: MatchKind::Argv0,
            });
        }
    }

    if let Some(suffix) = suffix {
        if let Some(item) = argv
            .iter()
            .find(|item| item.to_ascii_lowercase().ends_with(suffix))
        {
            return Some(BlockMatch {
                pid,
                evidence: format!("argv item {item:?} ends with block suffix {suffix:?}"),
                kind: MatchKind::ArgvSuffix,
            });
        }
    }

    None
}
