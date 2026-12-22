#![forbid(unsafe_code)]

mod cli;
mod handshake;
mod proccheck;

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use cli::Config;

const MONITOR_TICK: Duration = Duration::from_secs(2);
const READY_POLL: Duration = Duration::from_millis(200);
const STOP_GRACE: Duration = Duration::from_secs(10);
const CONNECT_PROBE_TIMEOUT: Duration = Duration::from_millis(300);
const HEADER_TIMEOUT: Duration = Duration::from_secs(2);
const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// Absolute path so the proxy never runs a `kill` from `$PATH`.
const KILL_BIN: &str = "/usr/bin/kill";
const FORBIDDEN_RESPONSE: &[u8] =
    b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";

static LOG_START: OnceLock<Instant> = OnceLock::new();

fn elapsed_secs() -> f64 {
    LOG_START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

macro_rules! logline {
    ($($arg:tt)*) => {{
        let _ = writeln!(io::stderr(), "[{:.3}s] {}", elapsed_secs(), format_args!($($arg)*));
    }};
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Starting,
    Ready,
    Stopping,
}

struct Inner {
    phase: Phase,
    child: Option<Child>,
    pgid: Option<u32>,
    active: usize,
    last_activity: Instant,
    /// Set while a process matching the block rules exists.
    blocked: Option<String>,
}

struct Shared {
    mu: Mutex<Inner>,
    cv: Condvar,
}

impl Shared {
    fn new() -> Self {
        Self {
            mu: Mutex::new(Inner {
                phase: Phase::Idle,
                child: None,
                pgid: None,
                active: 0,
                last_activity: Instant::now(),
                blocked: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.mu
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn begin_conn(&self) {
        let mut inner = self.lock();
        inner.active += 1;
        inner.last_activity = Instant::now();
    }

    fn end_conn(&self) {
        let mut inner = self.lock();
        inner.active = inner.active.saturating_sub(1);
        inner.last_activity = Instant::now();
    }

    fn touch(&self) {
        self.lock().last_activity = Instant::now();
    }
}

/// Keeps the active-connection counter balanced even on early returns.
struct ConnGuard(Arc<Shared>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.end_conn();
    }
}

fn main() {
    LOG_START.get_or_init(Instant::now);
    let raw: Vec<_> = env::args_os().skip(1).collect();
    let wants_help = raw
        .iter()
        .take_while(|arg| arg.as_os_str() != OsStr::new("--"))
        .any(|arg| arg.as_os_str() == OsStr::new("-h") || arg.as_os_str() == OsStr::new("--help"));

    if wants_help {
        println!("{}", cli::usage());
        return;
    }

    let config = match cli::parse_args(raw) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("ondemand-proxy: {err}");
            eprintln!();
            eprintln!("{}", cli::usage());
            std::process::exit(2);
        }
    };

    // No signal handlers by design (see BRIEF.md): the child lives in its own
    // process group, and --pid-file lets a service manager clean it up.
    let shutdown = Arc::new(AtomicBool::new(false));
    if let Err(err) = run(&config, &shutdown) {
        logline!("fatal: {err}");
        std::process::exit(1);
    }
}

fn run(config: &Config, shutdown: &Arc<AtomicBool>) -> io::Result<()> {
    let listener = TcpListener::bind(config.listen)?;
    listener.set_nonblocking(true)?;
    logline!(
        "listening on {} -> backend {}",
        config.listen,
        config.backend
    );

    let shared = Arc::new(Shared::new());
    let monitor = {
        let config = config.clone();
        let shared = shared.clone();
        let shutdown = shutdown.clone();
        thread::spawn(move || monitor_loop(&config, &shared, &shutdown))
    };

    let result = accept_loop(config, &listener, &shared, shutdown);

    // Normal exit path: stop the child before returning.
    shutdown.store(true, Ordering::SeqCst);
    shared.cv.notify_all();
    // A client thread may still be spawning/waiting for the child. Give it time
    // to notice the shutdown flag and kill what it started.
    wait_while_starting(&shared, Duration::from_millis(1500));
    if let Some((child, pgid)) = take_ready_child(&shared, |_| true) {
        finish_stop(config, &shared, child, pgid, "proxy exiting");
    }
    let _ = monitor.join();
    result
}

fn wait_while_starting(shared: &Shared, limit: Duration) {
    let deadline = Instant::now() + limit;
    let mut inner = shared.lock();
    while inner.phase == Phase::Starting && Instant::now() < deadline {
        let (guard, _) = shared
            .cv
            .wait_timeout(inner, Duration::from_millis(50))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner = guard;
    }
}

fn accept_loop(
    config: &Config,
    listener: &TcpListener,
    shared: &Arc<Shared>,
    shutdown: &Arc<AtomicBool>,
) -> io::Result<()> {
    loop {
        if shutdown.load(Ordering::Relaxed) {
            return Ok(());
        }
        match listener.accept() {
            Ok((stream, peer)) => {
                if shutdown.load(Ordering::Relaxed) {
                    logline!("refused connection from {peer}: proxy is shutting down");
                    continue;
                }
                let blocked = shared.lock().blocked.clone();
                if let Some(reason) = blocked {
                    logline!("refused connection from {peer}: {reason}");
                    continue;
                }
                let config = config.clone();
                let shared = shared.clone();
                let shutdown = shutdown.clone();
                thread::spawn(move || {
                    handle_client(stream, peer, &config, &shared, &shutdown);
                });
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                logline!("accept failed: {err}");
                return Err(err);
            }
        }
    }
}

fn handle_client(
    mut client: TcpStream,
    peer: SocketAddr,
    config: &Config,
    shared: &Arc<Shared>,
    shutdown: &AtomicBool,
) {
    let _ = client.set_nodelay(true);

    // Inspect the first header block before the backend is started, so a
    // page in a local browser can never cost a model load. The bytes are kept
    // and forwarded first, because they must not be consumed from the stream.
    let head = read_header_block(&mut client);
    if let Err(reason) = handshake::check(&head) {
        if head.is_empty() {
            // A client that connected and sent nothing yet is not a request;
            // do not answer it, so an empty poll costs no reply either.
            logline!("closing connection from {peer}: no request bytes");
            let _ = client.shutdown(Shutdown::Both);
            return;
        }
        logline!("rejected connection from {peer}: {reason}");
        let _ = client.write_all(FORBIDDEN_RESPONSE);
        let _ = client.flush();
        let _ = client.shutdown(Shutdown::Both);
        return;
    }

    // Only an accepted request counts as activity. Otherwise rejected browser
    // polls would keep resetting the idle timer and hold the backend loaded.
    shared.begin_conn();
    let _guard = ConnGuard(shared.clone());

    if let Err(err) = ensure_backend(config, shared, shutdown) {
        logline!("closing connection from {peer}: {err}");
        return;
    }
    let mut backend = match TcpStream::connect(config.backend) {
        Ok(stream) => stream,
        Err(err) => {
            logline!("closing connection from {peer}: backend connect failed: {err}");
            return;
        }
    };
    let _ = backend.set_nodelay(true);
    if !head.is_empty() && backend.write_all(&head).is_err() {
        logline!("closing connection from {peer}: could not forward buffered request");
        return;
    }
    shared.touch();
    proxy_both_ways(client, backend, shared);
    logline!("connection from {peer} closed");
}

/// Reads the client's first HTTP header block (or the first bytes of anything
/// else) without consuming it from the proxy stream. Stops at the blank line,
/// at [handshake::HEADER_MAX] bytes, or at one [HEADER_TIMEOUT] deadline for the
/// whole head, whichever comes first. The deadline is shared by every read, so
/// a client trickling bytes cannot extend it.
fn read_header_block(client: &mut TcpStream) -> Vec<u8> {
    let deadline = Instant::now() + HEADER_TIMEOUT;
    let mut head = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        let _ = client.set_read_timeout(Some(remaining.max(Duration::from_millis(1))));
        match client.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                head.extend_from_slice(&chunk[..read]);
                if handshake::header_end(&head).is_some() || head.len() >= handshake::HEADER_MAX {
                    break;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            // Deadline or reset: the caller rejects an incomplete head.
            Err(_) => break,
        }
    }
    let _ = client.set_read_timeout(None);
    head
}

/// Makes sure a ready backend is running, starting and waiting for it if needed.
fn ensure_backend(config: &Config, shared: &Shared, shutdown: &AtomicBool) -> Result<(), String> {
    let mut inner = shared.lock();
    loop {
        if shutdown.load(Ordering::Relaxed) {
            return Err("proxy is shutting down".to_string());
        }
        if let Some(reason) = &inner.blocked {
            return Err(reason.clone());
        }
        match inner.phase {
            Phase::Ready => return Ok(()),
            Phase::Idle => {
                inner.phase = Phase::Starting;
                break;
            }
            Phase::Starting | Phase::Stopping => {
                let (guard, _) = shared
                    .cv
                    .wait_timeout(inner, Duration::from_millis(500))
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                inner = guard;
            }
        }
    }
    drop(inner);

    let outcome = spawn_backend(config, shared, shutdown);
    let mut inner = shared.lock();
    match outcome {
        Ok((child, pgid)) => {
            inner.child = Some(child);
            inner.pgid = Some(pgid);
            inner.phase = Phase::Ready;
            inner.last_activity = Instant::now();
            drop(inner);
            shared.cv.notify_all();
            Ok(())
        }
        Err(err) => {
            inner.phase = Phase::Idle;
            drop(inner);
            shared.cv.notify_all();
            Err(err)
        }
    }
}

fn spawn_backend(
    config: &Config,
    shared: &Shared,
    shutdown: &AtomicBool,
) -> Result<(Child, u32), String> {
    // Checked synchronously here as well as by the monitor: a blocking process
    // or a taken lock may have appeared since the last monitor tick.
    if let Some(reason) = blocking_reason(config, shared) {
        logline!("not starting the backend: {reason}");
        shared.lock().blocked = Some(reason.clone());
        return Err(reason);
    }
    if port_in_use(config.backend) {
        let reason = format!("backend port already in use: {}", config.backend);
        logline!("{reason}");
        return Err(reason);
    }

    let mut command = Command::new(&config.command[0]);
    command.args(&config.command[1..]);
    command.process_group(0);
    let mut child = command
        .spawn()
        .map_err(|err| format!("could not start backend {:?}: {err}", config.command[0]))?;
    let pgid = child.id();
    logline!("started child pid {pgid}");

    if let Some(path) = &config.pid_file {
        if let Err(err) = fs::write(path, format!("{pgid}\n")) {
            logline!("could not write pid file {}: {err}", path.display());
        }
    }

    let started = Instant::now();
    let deadline = started + config.ready_timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                logline!("child exited before becoming ready: {status}");
                remove_pid_file(config);
                return Err(format!("backend exited before it was ready ({status})"));
            }
            Ok(None) => {}
            Err(err) => logline!("could not poll child: {err}"),
        }

        if shutdown.load(Ordering::Relaxed) {
            logline!("shutting down while waiting for the backend");
            kill_child_group(&mut child, pgid);
            remove_pid_file(config);
            return Err("proxy is shutting down".to_string());
        }
        if let Some(reason) = shared.lock().blocked.clone() {
            logline!("blocked while waiting for the backend: {reason}");
            kill_child_group(&mut child, pgid);
            remove_pid_file(config);
            return Err(reason);
        }

        if backend_healthy(config.backend) {
            logline!(
                "backend ready after {:.1}s",
                started.elapsed().as_secs_f64()
            );
            return Ok((child, pgid));
        }

        if Instant::now() >= deadline {
            logline!(
                "backend not healthy after {}s; stopping child",
                config.ready_timeout.as_secs()
            );
            kill_child_group(&mut child, pgid);
            remove_pid_file(config);
            return Err(format!(
                "backend did not answer GET /health with HTTP/1.1 200 within {}s",
                config.ready_timeout.as_secs()
            ));
        }

        thread::sleep(READY_POLL);
    }
}

/// True when something already accepts connections on `addr`.
fn port_in_use(addr: SocketAddr) -> bool {
    TcpStream::connect_timeout(&addr, CONNECT_PROBE_TIMEOUT).is_ok()
}

/// Readiness means `GET /health` answers `HTTP/1.1 200`, not merely that the
/// port accepts connections.
fn backend_healthy(addr: SocketAddr) -> bool {
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, CONNECT_PROBE_TIMEOUT) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(HEALTH_PROBE_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HEALTH_PROBE_TIMEOUT));
    let request = format!(
        "GET /health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        host_header(addr)
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }

    let mut status = Vec::with_capacity(32);
    let mut chunk = [0u8; 256];
    while status.len() < 32 {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => status.extend_from_slice(&chunk[..read]),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    status.starts_with(b"HTTP/1.1 200")
}

fn host_header(addr: SocketAddr) -> String {
    match addr.ip() {
        IpAddr::V6(ip) => format!("[{ip}]:{}", addr.port()),
        IpAddr::V4(ip) => format!("{ip}:{}", addr.port()),
    }
}

/// A held exclusive lock on any configured block-lock file means a blocking
/// process is present. A shared probe lock fails only while an exclusive lock
/// is held elsewhere; the file is closed as soon as the check returns.
fn block_lock_held(path: &Path) -> Option<String> {
    let file = fs::File::open(path).ok()?;
    match file.try_lock_shared() {
        Ok(()) => None,
        Err(fs::TryLockError::WouldBlock) => Some(format!(
            "block lock {} is held by another process",
            path.display()
        )),
        // Unsupported filesystem or similar: do not block on it.
        Err(fs::TryLockError::Error(_)) => None,
    }
}

/// The block reason the monitor and the pre-spawn check share: a matching
/// process or a held block lock.
fn blocking_reason(config: &Config, shared: &Shared) -> Option<String> {
    let skip_pid = shared.lock().pgid;
    if let Some(found) = proccheck::is_blocked_allowing(
        Path::new("/proc"),
        std::process::id(),
        skip_pid,
        &config.block_names,
        config.block_suffix.as_deref(),
        &config.allow_names,
    ) {
        return Some(format!(
            "blocked process {} ({})",
            found.pid, found.evidence
        ));
    }
    config
        .block_locks
        .iter()
        .find_map(|path| block_lock_held(path))
}

fn monitor_loop(config: &Config, shared: &Shared, shutdown: &AtomicBool) {
    loop {
        // Scanned before the first sleep so a block that predates the proxy is
        // seen at once, not one tick later.
        monitor_once(config, shared);
        if !sleep_cancellable(MONITOR_TICK, shutdown) {
            return;
        }
    }
}

fn monitor_once(config: &Config, shared: &Shared) {
    let reason = blocking_reason(config, shared);
    let was_blocked = {
        let mut inner = shared.lock();
        let was_blocked = inner.blocked.is_some();
        inner.blocked = reason.clone();
        was_blocked
    };

    if let Some(reason) = &reason {
        if !was_blocked {
            logline!("blocking connections: {reason}");
        }
        stop_ready_child(config, shared, reason);
        return;
    }
    if was_blocked {
        logline!("block cleared: accepting connections again");
    }

    reap_exited_child(config, shared);

    if let Some((child, pgid)) = take_ready_child(shared, |inner| {
        inner.active == 0 && inner.last_activity.elapsed() > config.idle
    }) {
        finish_stop(
            config,
            shared,
            child,
            pgid,
            &format!("idle for {}s", config.idle.as_secs()),
        );
    }
}

fn sleep_cancellable(total: Duration, shutdown: &AtomicBool) -> bool {
    let deadline = Instant::now() + total;
    while Instant::now() < deadline {
        if shutdown.load(Ordering::Relaxed) {
            return false;
        }
        thread::sleep((deadline - Instant::now()).min(Duration::from_millis(100)));
    }
    !shutdown.load(Ordering::Relaxed)
}

fn reap_exited_child(config: &Config, shared: &Shared) {
    let status = {
        let mut inner = shared.lock();
        if inner.phase != Phase::Ready {
            return;
        }
        let mut status = None;
        if let Some(child) = inner.child.as_mut() {
            if let Ok(Some(exited)) = child.try_wait() {
                status = Some(exited);
            }
        }
        if status.is_some() {
            inner.child = None;
            inner.pgid = None;
            inner.phase = Phase::Idle;
        }
        status
    };

    if let Some(status) = status {
        logline!("child exited: {status}");
        remove_pid_file(config);
        shared.cv.notify_all();
    }
}

/// Takes the running child out of the shared state if `pred` holds.
fn take_ready_child(shared: &Shared, pred: impl FnOnce(&Inner) -> bool) -> Option<(Child, u32)> {
    let mut inner = shared.lock();
    if inner.phase != Phase::Ready || !pred(&inner) {
        return None;
    }
    match (inner.child.take(), inner.pgid.take()) {
        (Some(child), Some(pgid)) => {
            inner.phase = Phase::Stopping;
            Some((child, pgid))
        }
        _ => {
            inner.phase = Phase::Idle;
            inner.pgid = None;
            None
        }
    }
}

fn stop_ready_child(config: &Config, shared: &Shared, why: &str) {
    if let Some((child, pgid)) = take_ready_child(shared, |_| true) {
        finish_stop(config, shared, child, pgid, why);
    }
}

fn finish_stop(config: &Config, shared: &Shared, mut child: Child, pgid: u32, why: &str) {
    logline!("stopping child pid {pgid}: {why}");
    kill_child_group(&mut child, pgid);
    remove_pid_file(config);
    let mut inner = shared.lock();
    inner.phase = Phase::Idle;
    inner.last_activity = Instant::now();
    drop(inner);
    shared.cv.notify_all();
}

fn kill_child_group(child: &mut Child, pgid: u32) {
    send_signal_group("-TERM", pgid);

    let deadline = Instant::now() + STOP_GRACE;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                logline!("child pid {pgid} stopped: {status}");
                return;
            }
            Ok(None) => {}
            Err(err) => logline!("could not poll child pid {pgid}: {err}"),
        }
        if Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }

    send_signal_group("-KILL", pgid);
    match child.wait() {
        Ok(status) => logline!("child pid {pgid} reaped after SIGKILL: {status}"),
        Err(err) => logline!("could not reap child pid {pgid}: {err}"),
    }
}

fn send_signal_group(signal: &str, pgid: u32) {
    // "-0" and "-1" would signal our own group or every process of the user.
    if pgid <= 1 {
        logline!("refusing to signal process group {pgid}");
        return;
    }
    match Command::new(KILL_BIN)
        .arg(signal)
        // Without "--" some kill implementations read "-PGID" as another option.
        .arg("--")
        .arg(format!("-{pgid}"))
        .status()
    {
        Ok(status) if status.success() => {
            logline!("sent SIG{} to process group {pgid}", &signal[1..]);
        }
        Ok(status) => logline!("{KILL_BIN} {signal} -{pgid} failed: {status}"),
        Err(err) => logline!("could not run {KILL_BIN} {signal} -{pgid}: {err}"),
    }
}

fn remove_pid_file(config: &Config) {
    if let Some(path) = &config.pid_file {
        let _ = fs::remove_file(path);
    }
}

fn proxy_both_ways(client: TcpStream, backend: TcpStream, shared: &Arc<Shared>) {
    let (client_reader, backend_reader) = match (client.try_clone(), backend.try_clone()) {
        (Ok(client_reader), Ok(backend_reader)) => (client_reader, backend_reader),
        _ => {
            logline!("could not clone sockets; closing connection");
            return;
        }
    };

    let shared_up = shared.clone();
    let upload = thread::spawn(move || pipe(client_reader, backend_reader, &shared_up));
    pipe(backend, client, shared);
    let _ = upload.join();
}

/// Copies bytes one way until EOF or error, then half-closes the destination so
/// the other side sees the end of the request. The read side of `from` is left
/// alone: a client half-close must not cut off the backend's reply, which is
/// still being read by the opposite direction.
fn pipe(mut from: TcpStream, mut to: TcpStream, shared: &Shared) {
    let mut buffer = [0u8; 16 * 1024];
    loop {
        match from.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                shared.touch();
                if to.write_all(&buffer[..read]).is_err() {
                    break;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let _ = to.shutdown(Shutdown::Write);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicU32;

    fn testtmp_dir(name: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        // Cargo runs the test binary from <target>/<profile>/deps, so the
        // default lands in cargo's target dir, wherever it is, and not in the
        // crate folder. An empty TMPDIR would give a path relative to the crate.
        let base = env::var_os("TMPDIR")
            .filter(|dir| !dir.is_empty())
            .map_or_else(
                || {
                    let exe = env::current_exe().expect("test binary path");
                    exe.parent()
                        .filter(|dir| dir.ends_with("deps"))
                        .and_then(Path::parent)
                        .expect("test binary is not in <target>/<profile>/deps; set TMPDIR")
                        .join("testtmp")
                },
                PathBuf::from,
            );
        let dir = base.join(format!("{name}-{}-{unique}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create testtmp dir");
        dir
    }

    fn write_proc_entry(root: &Path, pid: u32, comm: Option<&[u8]>, cmdline: Option<&[u8]>) {
        let dir = root.join(pid.to_string());
        fs::create_dir_all(&dir).expect("create fake /proc entry");
        if let Some(comm) = comm {
            fs::write(dir.join("comm"), comm).expect("write comm");
        }
        if let Some(cmdline) = cmdline {
            fs::write(dir.join("cmdline"), cmdline).expect("write cmdline");
        }
    }

    #[test]
    fn proc_scan_matches_comm_case_insensitively() {
        let root = testtmp_dir("proc-comm");
        write_proc_entry(&root, 201, Some(b"STEAM\n"), Some(b"/opt/app\0"));
        let matched = proccheck::is_blocked(&root, 9999, None, &["steam".to_string()], None)
            .expect("comm match");
        assert_eq!(matched.pid, 201);
        assert_eq!(matched.kind, proccheck::MatchKind::Comm);
    }

    #[test]
    fn proc_scan_matches_argv0_basename() {
        let root = testtmp_dir("proc-argv0");
        write_proc_entry(
            &root,
            202,
            Some(b"game\n"),
            Some(b"/opt/Game/Steam\0--run\0"),
        );
        let matched = proccheck::is_blocked(&root, 9999, None, &["steam".to_string()], None)
            .expect("argv[0] match");
        assert_eq!(matched.pid, 202);
        assert_eq!(matched.kind, proccheck::MatchKind::Argv0);
    }

    #[test]
    fn proc_scan_matches_any_argv_suffix() {
        let root = testtmp_dir("proc-suffix");
        write_proc_entry(
            &root,
            203,
            Some(b"wine\n"),
            Some(b"/usr/bin/wine\0C:\\Games\\Thing.EXE\0"),
        );
        let matched = proccheck::is_blocked(
            &root,
            9999,
            None,
            &["no-such-name".to_string()],
            Some(".exe"),
        )
        .expect("suffix match");
        assert_eq!(matched.pid, 203);
        assert_eq!(matched.kind, proccheck::MatchKind::ArgvSuffix);
    }

    #[test]
    fn proc_scan_skips_own_pid_even_when_it_matches() {
        let root = testtmp_dir("proc-own");
        write_proc_entry(&root, 301, Some(b"steam\n"), Some(b"/opt/steam\0"));
        assert!(proccheck::is_blocked(&root, 301, None, &["steam".to_string()], None).is_none());
    }

    #[test]
    fn proc_scan_skips_unreadable_and_unrelated_entries() {
        let root = testtmp_dir("proc-skip");
        // Directory with neither comm nor cmdline.
        fs::create_dir_all(root.join("401")).expect("entry dir");
        // Numeric name that is a plain file, not a process directory.
        fs::write(root.join("402"), b"not a directory").expect("entry file");
        // Non-numeric entries are not processes.
        fs::create_dir_all(root.join("self")).expect("entry dir");
        // comm that is not valid UTF-8.
        write_proc_entry(&root, 403, Some(&[0xff, 0xfe, b'\n']), None);

        assert!(proccheck::is_blocked(&root, 1, None, &["steam".to_string()], None).is_none());
        assert!(
            proccheck::is_blocked(&root, 1, None, &["nothing".to_string()], Some(".exe")).is_none()
        );
    }

    #[test]
    fn proc_scan_skips_permission_denied_entries() {
        use std::os::unix::fs::PermissionsExt;

        let root = testtmp_dir("proc-perm");
        let dir = root.join("601");
        fs::create_dir_all(&dir).expect("entry dir");
        let comm = dir.join("comm");
        fs::write(&comm, b"steam\n").expect("write comm");
        fs::set_permissions(&comm, fs::Permissions::from_mode(0o000)).expect("chmod 000");

        // As root the file is still readable, which says nothing about the skip
        // path, so only assert when the read really is denied.
        if fs::read(&comm).is_err() {
            assert!(proccheck::is_blocked(&root, 1, None, &["steam".to_string()], None).is_none());
        }
    }

    #[test]
    fn proc_scan_requires_exact_names_not_substrings() {
        let root = testtmp_dir("proc-exact");
        write_proc_entry(&root, 501, Some(b"steamwebhelper\n"), Some(b"/bin/bash\0"));
        assert!(proccheck::is_blocked(&root, 9999, None, &["steam".to_string()], None).is_none());
        assert!(
            proccheck::is_blocked(&root, 9999, None, &["steam".to_string()], Some(".exe"))
                .is_none()
        );
    }

    #[test]
    fn proc_scan_skips_the_backend_child_pid() {
        let root = testtmp_dir("proc-child");
        write_proc_entry(
            &root,
            701,
            Some(b"llama-server\n"),
            Some(b"/opt/llama-server\0"),
        );
        // A block name that would match the backend's own process.
        let names = ["llama-server".to_string()];
        assert!(proccheck::is_blocked(&root, 1, None, &names, None).is_some());
        assert!(proccheck::is_blocked(&root, 1, Some(701), &names, None).is_none());
    }

    #[test]
    fn proc_scan_matches_truncated_comm_prefix() {
        let root = testtmp_dir("proc-trunc");
        // Linux stores at most 15 bytes of comm, so "wine64-preloader" (16
        // bytes) shows up as "wine64-preloade".
        write_proc_entry(
            &root,
            801,
            Some(b"wine64-preloade\n"),
            Some(b"/usr/bin/wine\0"),
        );
        let matched =
            proccheck::is_blocked(&root, 1, None, &["wine64-preloader".to_string()], None)
                .expect("truncated comm match");
        assert_eq!(matched.pid, 801);
        assert_eq!(matched.kind, proccheck::MatchKind::Comm);
        assert!(
            matched.evidence.contains("truncated"),
            "evidence should name the truncation: {}",
            matched.evidence
        );
    }

    #[test]
    fn short_block_names_do_not_match_longer_comm_by_prefix() {
        let root = testtmp_dir("proc-noprefix");
        write_proc_entry(&root, 802, Some(b"steamwebhelper\n"), Some(b"/bin/bash\0"));
        assert!(proccheck::is_blocked(&root, 1, None, &["steam".to_string()], None).is_none());
        // A 15-byte comm must not match a name whose prefix is shorter than 15.
        write_proc_entry(&root, 803, Some(b"wine64-preloade\n"), Some(b"/bin/bash\0"));
        assert!(proccheck::is_blocked(&root, 1, None, &["wine".to_string()], None).is_none());
    }

    // ---- allowed programs (--allow-names) -------------------------------

    const LAUNCHER_BLOCK_NAMES: &[&str] = &[
        "wine",
        "wine64",
        "wine64-preloader",
        "wineserver",
        "gamescope",
        "proton",
    ];
    const DXC_CHAIN: &[&str] = &["dxc.exe", "dxv.exe", "dxil_asm.exe"];

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    fn add_process(root: &Path, pid: u32, comm: &str, argv: &[&str]) {
        let mut cmdline = argv.join("\0").into_bytes();
        cmdline.push(0);
        write_proc_entry(
            root,
            pid,
            Some(format!("{comm}\n").as_bytes()),
            Some(&cmdline),
        );
    }

    /// The launcher's rules with `allow`. Also checks that an empty allow list,
    /// and one that matches nothing, give exactly `is_blocked`'s answer.
    fn scan_allowing(
        root: &Path,
        own_pid: u32,
        skip_pid: Option<u32>,
        allow: &[&str],
    ) -> Option<u32> {
        let names = strings(LAUNCHER_BLOCK_NAMES);
        let today = proccheck::is_blocked(root, own_pid, skip_pid, &names, Some(".exe"));
        assert_eq!(
            proccheck::is_blocked_allowing(root, own_pid, skip_pid, &names, Some(".exe"), &[]),
            today,
            "without --allow-names the scan must match is_blocked"
        );
        assert_eq!(
            proccheck::is_blocked_allowing(
                root,
                own_pid,
                skip_pid,
                &names,
                Some(".exe"),
                &strings(&["__ondemand_proxy_absent_name__"]),
            ),
            today,
            "an allow list that matches nothing must not change the result"
        );
        proccheck::is_blocked_allowing(
            root,
            own_pid,
            skip_pid,
            &names,
            Some(".exe"),
            &strings(allow),
        )
        .map(|found| found.pid)
    }

    #[test]
    fn allowed_programs_alone_do_not_block() {
        let variants: &[(&str, &[&str])] = &[
            ("dxc.exe", &["/opt/x/dxc.exe", "-T", "ps_6_0"]),
            ("dxc.exe", &["C:\\x\\dxc.exe"]),
            ("DXC.EXE", &["Z:\\x\\DXC.EXE"]),
            ("dxc.exe", &["C:/x/dxc.exe"]),
            ("Dxc.Exe", &["/x/Dxc.Exe"]),
            ("dxv.exe", &["/x/dxv.exe", "a.dxil", "-o", "b.dxil"]),
            (
                "dxil_asm.exe",
                &["/x/dxil_asm.exe", "dxcompiler.dll", "a.ll", "a.dxil"],
            ),
            // One process naming two allowed programs.
            ("sh", &["/bin/sh", "/x/dxc.exe", "/x/dxv.exe"]),
        ];
        for (n, (comm, argv)) in variants.iter().enumerate() {
            let root = testtmp_dir(&format!("allow-alone-{n}"));
            add_process(&root, 200, comm, argv);
            add_process(&root, 201, "bash", &["/bin/bash"]);
            assert_eq!(
                scan_allowing(&root, 9999, None, &[]),
                Some(200),
                "{argv:?} blocks today"
            );
            assert_eq!(
                scan_allowing(&root, 9999, None, DXC_CHAIN),
                None,
                "{argv:?} alone must not block"
            );
        }

        let root = testtmp_dir("allow-chain");
        add_process(&root, 10, "dxc.exe", &["/x/dxc.exe"]);
        add_process(&root, 11, "dxv.exe", &["/x/dxv.exe"]);
        add_process(&root, 12, "dxil_asm.exe", &["/x/dxil_asm.exe"]);
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), None);
        // The option's own case does not matter either.
        assert_eq!(
            scan_allowing(&root, 9999, None, &["DXC.EXE", "Dxv.Exe", "DXIL_ASM.exe"]),
            None
        );
    }

    #[test]
    fn anything_else_blocks_next_to_an_allowed_program() {
        let blockers: &[(&str, &[&str])] = &[
            ("game.exe", &["C:\\Games\\game.exe"]),
            // A Wine loader running dxc.exe also matches "wine".
            ("wine", &["wine", "Z:\\opt\\dxc.exe", "-T", "x"]),
            ("wine", &["wine", "C:\\Games\\game.exe"]),
            ("wineserver", &["/usr/bin/wineserver"]),
            ("wine64-preloade", &["/usr/bin/wine64-preloader"]),
            ("wine64", &["/usr/bin/wine64"]),
            ("services.exe", &["C:\\windows\\system32\\services.exe"]),
            ("winedevice.exe", &["C:\\windows\\system32\\winedevice.exe"]),
            (
                "explorer.exe",
                &["C:\\windows\\system32\\explorer.exe", "/desktop"],
            ),
            ("gamescope", &["gamescope", "--", "app"]),
            ("proton", &["/opt/proton/proton", "run"]),
            ("launcher", &["/usr/bin/gamescope", "/x/dxc.exe"]),
            // Allowed name only as a substring, or next to a game in one argv.
            ("notdxc.exe", &["/x/notdxc.exe"]),
            ("mydxc.exe", &["C:\\x\\mydxc.exe"]),
            ("game.exe", &["C:\\Games\\game.exe", "C:\\x\\dxc.exe"]),
        ];
        for (n, (comm, argv)) in blockers.iter().enumerate() {
            let root = testtmp_dir(&format!("allow-other-{n}"));
            add_process(&root, 200, "dxc.exe", &["/opt/x/dxc.exe"]);
            add_process(&root, 300, comm, argv);
            assert_eq!(
                scan_allowing(&root, 9999, None, DXC_CHAIN),
                Some(300),
                "{argv:?} must still block"
            );
        }
    }

    #[test]
    fn allow_names_report_the_lowest_blocking_pid() {
        let root = testtmp_dir("allow-lowest");
        add_process(&root, 9, "dxc.exe", &["/x/dxc.exe"]);
        add_process(&root, 10, "dxv.exe", &["/x/dxv.exe"]);
        add_process(&root, 50, "other.exe", &["/x/other.exe"]);
        add_process(&root, 100, "game.exe", &["/x/game.exe"]);
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), Some(50));

        let root = testtmp_dir("allow-lowest-helper");
        add_process(&root, 1, "dxc.exe", &["/x/dxc.exe"]);
        add_process(&root, 2, "wineserver", &["/usr/bin/wineserver"]);
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), Some(2));
    }

    #[test]
    fn allow_names_without_an_allowed_program_block_as_today() {
        let root = testtmp_dir("allow-none");
        add_process(&root, 100, "wineserver", &["/usr/bin/wineserver"]);
        add_process(
            &root,
            101,
            "wine64-preloade",
            &["/usr/bin/wine64-preloader"],
        );
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), Some(100));

        let root = testtmp_dir("allow-none-service");
        add_process(
            &root,
            150,
            "services.exe",
            &["C:\\windows\\system32\\services.exe"],
        );
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), Some(150));

        // Names that only look like an allowed one are not matched at all.
        let root = testtmp_dir("allow-none-lookalike");
        add_process(&root, 160, "dxc.exe.bak", &["/x/dxc.exe.bak"]);
        add_process(&root, 161, "dxc.exe2", &["/x/dxc.exe2"]);
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), None);
    }

    #[test]
    fn allow_names_keep_own_and_backend_pid_skips() {
        let root = testtmp_dir("allow-own");
        add_process(&root, 301, "game.exe", &["/x/game.exe"]);
        add_process(&root, 302, "dxc.exe", &["/x/dxc.exe"]);
        assert_eq!(scan_allowing(&root, 301, None, DXC_CHAIN), None);

        let root = testtmp_dir("allow-skip");
        add_process(&root, 302, "dxc.exe", &["/x/dxc.exe"]);
        add_process(&root, 700, "wineserver", &["/usr/bin/wineserver"]);
        assert_eq!(scan_allowing(&root, 9999, Some(700), DXC_CHAIN), None);

        let root = testtmp_dir("allow-skip-allowed");
        add_process(&root, 100, "wineserver", &["/usr/bin/wineserver"]);
        add_process(&root, 701, "dxc.exe", &["/x/dxc.exe"]);
        assert_eq!(scan_allowing(&root, 9999, Some(701), DXC_CHAIN), Some(100));
    }

    #[test]
    fn allow_names_skip_unreadable_entries() {
        let root = testtmp_dir("allow-junk");
        add_process(&root, 100, "dxc.exe", &["/x/dxc.exe"]);
        fs::create_dir_all(root.join("401")).expect("entry dir");
        fs::write(root.join("402"), b"not a directory").expect("entry file");
        fs::create_dir_all(root.join("self")).expect("entry dir");
        write_proc_entry(&root, 403, Some(&[0xff, 0xfe, b'\n']), None);
        // The suffix rule never looks at comm, so a comm-only .exe stays unseen.
        write_proc_entry(&root, 800, Some(b"game.exe\n"), None);
        assert_eq!(scan_allowing(&root, 9999, None, DXC_CHAIN), None);
    }

    // ---- backend probes -------------------------------------------------

    fn serve_once(listener: TcpListener, response: &'static [u8]) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut request = [0u8; 1024];
                let _ = stream.read(&mut request);
                let _ = stream.write_all(response);
            }
        })
    }

    #[test]
    fn health_probe_requires_http_200() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = serve_once(listener, b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
        assert!(backend_healthy(addr), "HTTP/1.1 200 should count as ready");
        server.join().expect("server thread");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = serve_once(listener, b"HTTP/1.1 503 Service Unavailable\r\n\r\n");
        assert!(!backend_healthy(addr), "a 503 must not count as ready");
        server.join().expect("server thread");
    }

    #[test]
    fn health_probe_fails_when_nothing_listens() {
        let addr = format!("127.0.0.1:{}", free_port()).parse().unwrap();
        assert!(!backend_healthy(addr));
    }

    #[test]
    fn port_in_use_is_detected() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        assert!(port_in_use(addr));
        drop(listener);
        assert!(!port_in_use(addr));
    }

    #[test]
    fn held_block_lock_blocks_and_released_lock_does_not() {
        let dir = testtmp_dir("block-lock");
        let path = dir.join("game.lock");

        // A missing lock file is not a block.
        assert!(block_lock_held(&path).is_none());

        fs::write(&path, b"").expect("create lock file");
        let held = fs::File::open(&path).expect("open lock file");
        held.try_lock().expect("take exclusive lock");

        let reason = block_lock_held(&path).expect("held lock should block");
        assert!(
            reason.contains("game.lock"),
            "reason should name the file: {reason}"
        );

        held.unlock().expect("release lock");
        assert!(block_lock_held(&path).is_none());
    }

    #[test]
    fn deploy_files_carry_the_required_settings() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");

        let script = fs::read_to_string(root.join("llm-serve.sh")).expect("read llm-serve.sh");
        assert!(
            script.contains("--cors-origins localhost"),
            "llm-serve.sh must restrict CORS origins"
        );
        assert!(
            script.contains("--no-cors-credentials"),
            "llm-serve.sh must disable CORS credentials"
        );
        assert!(
            script.contains("--block-lock \"$BLOCK_LOCK\"") && script.contains("runs/gpu.lock"),
            "llm-serve.sh must block on the study GPU lock"
        );
        assert!(
            script.contains("--allow-names dxc.exe,dxv.exe,dxil_asm.exe \\\n"),
            "llm-serve.sh must allow exactly dxc.exe, dxv.exe and dxil_asm.exe"
        );

        let unit = fs::read_to_string(root.join("llm-ondemand.service"))
            .expect("read llm-ondemand.service");
        for line in [
            "StartLimitIntervalSec=60",
            "StartLimitBurst=5",
            "TimeoutStopSec=15",
            "ExecStopPost=-/usr/bin/rm -f %t/llm-ondemand.pid",
        ] {
            assert!(
                unit.lines().any(|present| present.trim() == line),
                "llm-ondemand.service is missing {line}"
            );
        }
    }

    #[test]
    fn monitor_marks_blocked_from_a_held_lock() {
        let dir = testtmp_dir("monitor-lock");
        let path = dir.join("busy.lock");
        fs::write(&path, b"").expect("create lock file");
        let held = fs::File::open(&path).expect("open lock file");
        held.try_lock().expect("take exclusive lock");

        let config = Config {
            listen: "127.0.0.1:1".parse().unwrap(),
            backend: "127.0.0.1:1".parse().unwrap(),
            idle: Duration::from_secs(60),
            block_names: vec!["__ondemand_proxy_absent_name__".to_string()],
            block_suffix: None,
            allow_names: Vec::new(),
            ready_timeout: Duration::from_secs(1),
            pid_file: None,
            block_locks: vec![path.clone()],
            command: vec![OsString::from("true")],
        };
        let shared = Shared::new();

        monitor_once(&config, &shared);
        let blocked = shared.lock().blocked.clone();
        assert!(
            blocked.is_some(),
            "a held lock should mark the proxy blocked"
        );

        drop(held);
        monitor_once(&config, &shared);
        assert!(
            shared.lock().blocked.is_none(),
            "the block should clear once the lock is released"
        );
    }

    #[test]
    fn occupied_backend_port_is_refused() {
        // Something already listening looks like a backend that is up; the
        // proxy must refuse rather than adopt it or start a second one.
        let occupied = TcpListener::bind("127.0.0.1:0").expect("bind occupied port");
        let backend_port = occupied.local_addr().expect("addr").port();
        let listen_port = free_port();
        let tmp = testtmp_dir("port-in-use");
        let marker = tmp.join("backend-started");

        let config = Config {
            listen: format!("127.0.0.1:{listen_port}").parse().unwrap(),
            backend: format!("127.0.0.1:{backend_port}").parse().unwrap(),
            idle: Duration::from_secs(60),
            block_names: vec!["__ondemand_proxy_absent_name__".to_string()],
            block_suffix: None,
            allow_names: Vec::new(),
            ready_timeout: Duration::from_secs(2),
            pid_file: None,
            block_locks: Vec::new(),
            command: vec![
                OsString::from("sh"),
                OsString::from("-c"),
                OsString::from(format!("echo started > {}", marker.display())),
            ],
        };

        let shutdown = Arc::new(AtomicBool::new(false));
        let run_config = config.clone();
        let run_shutdown = shutdown.clone();
        let proxy = thread::spawn(move || run(&run_config, &run_shutdown));

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut client = loop {
            match TcpStream::connect(("127.0.0.1", listen_port)) {
                Ok(stream) => break stream,
                Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
                Err(err) => panic!("proxy never listened on 127.0.0.1:{listen_port}: {err}"),
            }
        };
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        client
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write request");

        let mut reply = Vec::new();
        let mut chunk = [0u8; 256];
        loop {
            match client.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => reply.extend_from_slice(&chunk[..read]),
                Err(err) => panic!("read failed: {err}"),
            }
        }
        assert!(
            reply.is_empty(),
            "the connection should be closed, got {reply:?}"
        );
        thread::sleep(Duration::from_millis(300));
        assert!(
            !marker.exists(),
            "no backend may be started while the port is occupied"
        );

        shutdown.store(true, Ordering::SeqCst);
        proxy
            .join()
            .expect("proxy thread panicked")
            .expect("proxy run returned an error");
        drop(occupied);
    }

    #[test]
    fn half_close_still_delivers_the_full_backend_reply() {
        let backend_listener = TcpListener::bind("127.0.0.1:0").expect("bind backend");
        let backend_addr = backend_listener.local_addr().expect("backend addr");
        let backend = thread::spawn(move || {
            let (mut stream, _) = backend_listener.accept().expect("accept proxy");
            let mut request = Vec::new();
            let mut chunk = [0u8; 256];
            // Wait for the proxy's half-close, then answer in full.
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => request.extend_from_slice(&chunk[..read]),
                }
            }
            assert!(!request.is_empty(), "backend should receive the request");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\n\r\na-full-reply")
                .expect("write reply");
        });

        // A connected pair stands in for client <-> proxy.
        let proxy_listener = TcpListener::bind("127.0.0.1:0").expect("bind proxy");
        let proxy_addr = proxy_listener.local_addr().expect("proxy addr");
        let mut client = TcpStream::connect(proxy_addr).expect("connect client");
        let (proxy_client, _) = proxy_listener.accept().expect("accept client");
        let proxy_backend = TcpStream::connect(backend_addr).expect("connect backend");

        let shared = Arc::new(Shared::new());
        let pump = {
            let shared = shared.clone();
            thread::spawn(move || proxy_both_ways(proxy_client, proxy_backend, &shared))
        };

        client
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write request");
        client.shutdown(Shutdown::Write).expect("client half-close");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");

        let mut reply = Vec::new();
        let mut chunk = [0u8; 256];
        loop {
            match client.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => reply.extend_from_slice(&chunk[..read]),
                Err(err) => panic!("client read failed after half-close: {err}"),
            }
        }
        assert_eq!(
            reply, b"HTTP/1.1 200 OK\r\n\r\na-full-reply",
            "the reply must survive the client's half-close"
        );

        pump.join().expect("pump thread");
        backend.join().expect("backend thread");
    }

    // ---- end to end -----------------------------------------------------

    fn free_port() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        listener.local_addr().expect("local addr").port()
    }

    fn wait_listening(port: u16, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        panic!("nothing accepted on 127.0.0.1:{port} within {timeout:?}");
    }

    fn wait_pid_file(path: &Path, timeout: Duration) -> u32 {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(text) = fs::read_to_string(path) {
                if let Ok(pid) = text.trim().parse::<u32>() {
                    return pid;
                }
            }
            if Instant::now() >= deadline {
                panic!("pid file {} not written within {timeout:?}", path.display());
            }
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn wait_gone(pid: u32, timeout: Duration) -> bool {
        let path = PathBuf::from(format!("/proc/{pid}"));
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if !path.exists() {
                return true;
            }
            thread::sleep(Duration::from_millis(100));
        }
        false
    }

    /// The backend command for the end-to-end tests: a real python3 child that
    /// answers `GET /health` with 200 and otherwise echoes. `None` when python3
    /// is missing, which skips the end-to-end tests.
    fn backend_command(port: u16) -> Option<Vec<OsString>> {
        let python_works = Command::new("python3")
            .arg("--version")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false);
        if !python_works {
            eprintln!("python3 not found: skipping end-to-end backend tests");
            return None;
        }

        let script = format!(
            "import socket, threading\n\
             s = socket.socket()\n\
             s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n\
             s.bind((\"127.0.0.1\", {port}))\n\
             s.listen(16)\n\
             def handle(c):\n\
             \x20   try:\n\
             \x20       c.settimeout(10)\n\
             \x20       data = b\"\"\n\
             \x20       while len(data) < 65536:\n\
             \x20           chunk = c.recv(65536)\n\
             \x20           if not chunk:\n\
             \x20               break\n\
             \x20           data += chunk\n\
             \x20           if data.startswith(b\"GET \"):\n\
             \x20               if b\"\\r\\n\\r\\n\" in data:\n\
             \x20                   break\n\
             \x20           else:\n\
             \x20               break\n\
             \x20       if data.startswith(b\"GET /health\"):\n\
             \x20           c.sendall(b\"HTTP/1.1 200 OK\\r\\nContent-Length: 0\\r\\nConnection: close\\r\\n\\r\\n\")\n\
             \x20           return\n\
             \x20       if data:\n\
             \x20           c.sendall(data)\n\
             \x20       while True:\n\
             \x20           chunk = c.recv(65536)\n\
             \x20           if not chunk:\n\
             \x20               break\n\
             \x20           c.sendall(chunk)\n\
             \x20   except OSError:\n\
             \x20       pass\n\
             \x20   finally:\n\
             \x20       c.close()\n\
             while True:\n\
             \x20   conn, _ = s.accept()\n\
             \x20   threading.Thread(target=handle, args=(conn,), daemon=True).start()\n"
        );
        Some(vec![
            OsString::from("python3"),
            OsString::from("-c"),
            OsString::from(script),
        ])
    }

    #[test]
    fn cross_site_request_is_forbidden_before_backend_starts() {
        let backend_port = free_port();
        let listen_port = free_port();
        let tmp = testtmp_dir("forbidden");
        let marker = tmp.join("backend-started");

        let config = Config {
            listen: format!("127.0.0.1:{listen_port}").parse().unwrap(),
            backend: format!("127.0.0.1:{backend_port}").parse().unwrap(),
            idle: Duration::from_secs(60),
            block_names: vec!["__ondemand_proxy_absent_name__".to_string()],
            block_suffix: None,
            allow_names: Vec::new(),
            ready_timeout: Duration::from_secs(5),
            pid_file: None,
            block_locks: Vec::new(),
            command: vec![
                OsString::from("sh"),
                OsString::from("-c"),
                OsString::from(format!("echo started > {}", marker.display())),
            ],
        };

        let shutdown = Arc::new(AtomicBool::new(false));
        let run_config = config.clone();
        let run_shutdown = shutdown.clone();
        let proxy = thread::spawn(move || run(&run_config, &run_shutdown));

        // Waiting must not itself start the backend, so the only connection is
        // the rejected one: keep trying to connect until the listener is up.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut client = loop {
            match TcpStream::connect(("127.0.0.1", listen_port)) {
                Ok(stream) => break stream,
                Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
                Err(err) => panic!("proxy never listened on 127.0.0.1:{listen_port}: {err}"),
            }
        };
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        client
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n")
            .expect("write request");

        let mut reply = Vec::new();
        let mut chunk = [0u8; 256];
        loop {
            match client.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => reply.extend_from_slice(&chunk[..read]),
                Err(err) => panic!("read of the 403 response failed: {err}"),
            }
        }
        assert!(
            String::from_utf8_lossy(&reply).starts_with("HTTP/1.1 403 Forbidden"),
            "unexpected reply: {:?}",
            String::from_utf8_lossy(&reply)
        );
        // Give a wrongly started backend time to create the marker.
        thread::sleep(Duration::from_millis(300));
        assert!(
            !marker.exists(),
            "the backend must not be started for a rejected request"
        );

        shutdown.store(true, Ordering::SeqCst);
        proxy
            .join()
            .expect("proxy thread panicked")
            .expect("proxy run returned an error");
    }

    /// Feeds `head` through `handle_client` on one loopback pair and returns
    /// the bytes written back plus the path a wrongly started backend would
    /// create. The client half-closes after writing, so the proxy's read ends
    /// at EOF exactly as it would for a client that went away.
    fn handle_one_head(name: &str, head: &[u8]) -> (Vec<u8>, PathBuf, Arc<Shared>) {
        let marker = testtmp_dir(name).join("backend-started");
        let config = Config {
            // Port 1 has no listener, so a started backend never looks healthy
            // and is stopped; the marker is the only thing the test judges.
            listen: "127.0.0.1:1".parse().unwrap(),
            backend: "127.0.0.1:1".parse().unwrap(),
            idle: Duration::from_secs(60),
            block_names: vec!["__ondemand_proxy_absent_name__".to_string()],
            block_suffix: None,
            allow_names: Vec::new(),
            ready_timeout: Duration::from_millis(200),
            pid_file: None,
            block_locks: Vec::new(),
            command: vec![
                OsString::from("sh"),
                OsString::from("-c"),
                OsString::from(format!("echo started > {}", marker.display())),
            ],
        };

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let head = head.to_vec();
        let client = thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).expect("connect client");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            if !head.is_empty() {
                stream.write_all(&head).expect("write head");
            }
            stream.shutdown(Shutdown::Write).expect("client half-close");
            let mut reply = Vec::new();
            stream.read_to_end(&mut reply).expect("read reply");
            reply
        });

        let (stream, peer) = listener.accept().expect("accept client");
        let shared = Arc::new(Shared::new());
        let shutdown = AtomicBool::new(false);
        handle_client(stream, peer, &config, &shared, &shutdown);
        let reply = client.join().expect("client thread");
        (reply, marker, shared)
    }

    #[test]
    fn empty_connection_closes_silently_without_starting_the_backend() {
        let (reply, marker, shared) = handle_one_head("empty-head", b"");
        assert!(
            reply.is_empty(),
            "an empty connection must get no reply, got {reply:?}"
        );
        assert!(
            !marker.exists(),
            "the backend must not start for an empty connection"
        );
        assert_eq!(
            shared.lock().active,
            0,
            "a rejected connection must not count as activity"
        );
    }

    #[test]
    fn incomplete_or_non_http_head_is_forbidden_before_backend_starts() {
        // TLS ClientHello bytes and a head cut off before its blank line both
        // leave nothing to judge, so the connection must not reach the backend.
        for (name, head) in [
            ("tls", &[0x16u8, 0x03, 0x01, 0x00, 0xa5, 0xff, 0x00][..]),
            ("cut-off", &b"GET / HTTP/1.1\r\nHost: localhost\r\n"[..]),
        ] {
            let (reply, marker, shared) = handle_one_head(name, head);
            assert!(
                String::from_utf8_lossy(&reply).starts_with("HTTP/1.1 403 Forbidden"),
                "{name}: unexpected reply {:?}",
                String::from_utf8_lossy(&reply)
            );
            assert!(!marker.exists(), "{name}: the backend must not be started");
            assert_eq!(
                shared.lock().active,
                0,
                "{name}: a rejected connection must not count as activity"
            );
        }
    }

    #[test]
    fn header_read_has_one_deadline_for_the_whole_head() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut client = TcpStream::connect(addr).expect("connect client");
        let (mut server, _) = listener.accept().expect("accept client");

        let trickle = thread::spawn(move || {
            // One byte every 300ms. A per-read timeout alone never fires, so
            // only one deadline for the whole head can stop this read.
            for byte in b"GET / HTTP/1.1\r\nHost: local".iter() {
                if client.write_all(&[*byte]).is_err() {
                    return;
                }
                thread::sleep(Duration::from_millis(300));
            }
        });

        let started = Instant::now();
        let head = read_header_block(&mut server);
        let elapsed = started.elapsed();

        assert!(
            elapsed >= HEADER_TIMEOUT - Duration::from_millis(100),
            "the head must not be cut short, took {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(4),
            "one deadline for the whole head, took {elapsed:?}"
        );
        assert!(
            head.len() < 26,
            "the trickled head must stop at the deadline, got {} bytes",
            head.len()
        );
        drop(server);
        trickle.join().expect("trickle thread");
    }

    #[test]
    fn rejected_polls_do_not_keep_the_backend_alive() {
        // Both ports are reserved at once so they cannot come out equal.
        let backend_reserve = TcpListener::bind("127.0.0.1:0").expect("bind backend port");
        let listen_reserve = TcpListener::bind("127.0.0.1:0").expect("bind listen port");
        let backend_port = backend_reserve.local_addr().expect("addr").port();
        let listen_port = listen_reserve.local_addr().expect("addr").port();
        drop((backend_reserve, listen_reserve));
        let Some(command) = backend_command(backend_port) else {
            return;
        };

        let tmp = testtmp_dir("rejected-polls");
        let pid_file = tmp.join("backend.pid");
        let config = Config {
            listen: format!("127.0.0.1:{listen_port}").parse().unwrap(),
            backend: format!("127.0.0.1:{backend_port}").parse().unwrap(),
            idle: Duration::from_secs(1),
            block_names: vec!["__ondemand_proxy_absent_name__".to_string()],
            block_suffix: Some(".__ondemand_proxy_absent_suffix__".to_string()),
            allow_names: Vec::new(),
            ready_timeout: Duration::from_secs(30),
            pid_file: Some(pid_file.clone()),
            block_locks: Vec::new(),
            command,
        };

        let shutdown = Arc::new(AtomicBool::new(false));
        let run_config = config.clone();
        let run_shutdown = shutdown.clone();
        let proxy = thread::spawn(move || run(&run_config, &run_shutdown));

        wait_listening(listen_port, Duration::from_secs(10));

        // A real request starts the backend.
        let request = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let mut client = TcpStream::connect(("127.0.0.1", listen_port)).expect("connect");
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("set read timeout");
        client.write_all(request).expect("write request");
        let mut echoed = vec![0u8; request.len()];
        client.read_exact(&mut echoed).expect("read echo");
        let child_pid = wait_pid_file(&pid_file, Duration::from_secs(5));
        drop(client);

        // Browser polls that fail the check must not reset the idle timer.
        let poll = b"GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n";
        let env = PathBuf::from(format!("/proc/{child_pid}"));
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut stopped = false;
        while Instant::now() < deadline {
            let mut client = TcpStream::connect(("127.0.0.1", listen_port)).expect("connect poll");
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            client.write_all(poll).expect("write poll");
            let mut reply = Vec::new();
            client.read_to_end(&mut reply).expect("read 403");
            assert!(
                reply.starts_with(b"HTTP/1.1 403 Forbidden"),
                "unexpected poll reply: {:?}",
                String::from_utf8_lossy(&reply)
            );
            drop(client);
            if !env.exists() {
                stopped = true;
                break;
            }
            thread::sleep(Duration::from_millis(200));
        }
        assert!(
            stopped,
            "rejected polls kept backend pid {child_pid} alive past the idle timeout"
        );

        shutdown.store(true, Ordering::SeqCst);
        proxy
            .join()
            .expect("proxy thread panicked")
            .expect("proxy run returned an error");
    }

    #[test]
    fn end_to_end_proxy_and_idle_stop() {
        let backend_port = free_port();
        let listen_port = free_port();
        let Some(command) = backend_command(backend_port) else {
            return;
        };

        let tmp = testtmp_dir("e2e");
        let pid_file = tmp.join("backend.pid");
        let config = Config {
            listen: format!("127.0.0.1:{listen_port}").parse().unwrap(),
            backend: format!("127.0.0.1:{backend_port}").parse().unwrap(),
            idle: Duration::from_secs(1),
            // Sentinel values so an unrelated process on this machine cannot
            // trip the block rules while the test runs.
            block_names: vec!["__ondemand_proxy_absent_name__".to_string()],
            block_suffix: Some(".__ondemand_proxy_absent_suffix__".to_string()),
            allow_names: Vec::new(),
            ready_timeout: Duration::from_secs(30),
            pid_file: Some(pid_file.clone()),
            block_locks: Vec::new(),
            command,
        };

        let shutdown = Arc::new(AtomicBool::new(false));
        let run_config = config.clone();
        let run_shutdown = shutdown.clone();
        let proxy = thread::spawn(move || run(&run_config, &run_shutdown));

        // The first connection triggers the backend start and readiness wait.
        wait_listening(listen_port, Duration::from_secs(10));

        let mut client = TcpStream::connect(("127.0.0.1", listen_port)).expect("connect to proxy");
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("set read timeout");
        let request = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
        client.write_all(request).expect("write to proxy");

        let mut echoed = vec![0u8; request.len()];
        client.read_exact(&mut echoed).expect("read echo");
        assert_eq!(echoed, request);

        let child_pid = wait_pid_file(&pid_file, Duration::from_secs(5));
        drop(client);

        assert!(
            wait_gone(child_pid, Duration::from_secs(5)),
            "child pid {child_pid} still running 5s after the last connection closed"
        );

        let pid_file_gone_deadline = Instant::now() + Duration::from_secs(2);
        while pid_file.exists() && Instant::now() < pid_file_gone_deadline {
            thread::sleep(Duration::from_millis(50));
        }
        assert!(!pid_file.exists(), "pid file should be removed on stop");

        // The next connection must start the backend again.
        let mut again = TcpStream::connect(("127.0.0.1", listen_port)).expect("reconnect");
        again
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("set read timeout");
        again
            .write_all(request)
            .expect("write to restarted backend");
        let mut echoed = vec![0u8; request.len()];
        again
            .read_exact(&mut echoed)
            .expect("read echo after restart");
        assert_eq!(echoed, request);
        let second_pid = wait_pid_file(&pid_file, Duration::from_secs(5));
        assert_ne!(second_pid, child_pid, "backend should have a new pid");
        drop(again);

        shutdown.store(true, Ordering::SeqCst);
        proxy
            .join()
            .expect("proxy thread panicked")
            .expect("proxy run returned an error");
        assert!(
            wait_gone(second_pid, Duration::from_secs(5)),
            "proxy exit should stop child pid {second_pid}"
        );
    }
}
