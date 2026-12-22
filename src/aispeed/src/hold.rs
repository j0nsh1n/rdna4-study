use std::fs;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// First line prefix the guard writes when it ends.
const END_TRAILER: &str = "# samples=";

/// Wait until `ready` exists and the guard has appended `min_rows` rows to `guard_csv` since
/// this call began: rows already there do not show that the guard still runs.
pub fn hold(
    guard_csv: &Path,
    ready: &Path,
    min_rows: usize,
    timeout: Duration,
) -> Result<(), String> {
    let start = Instant::now();
    let wanted = data_rows(&read(guard_csv)) + min_rows;
    loop {
        let text = read(guard_csv);
        if text.lines().any(|line| line.starts_with(END_TRAILER)) {
            return Err("the guard has ended (its closing line is present)".to_string());
        }
        let ready_ok = ready.exists();
        let rows = data_rows(&text);
        if ready_ok && rows >= wanted {
            return Ok(());
        }
        if start.elapsed() >= timeout {
            let mut missing = Vec::new();
            if !ready_ok {
                missing.push("ready file".to_string());
            }
            if rows < wanted {
                missing.push(format!("new guard rows ({rows} rows, need {wanted})"));
            }
            return Err(format!(
                "hold timed out after {} ms: {} not met",
                timeout.as_millis(),
                missing.join(", ")
            ));
        }
        thread::sleep(POLL_INTERVAL);
    }
}

/// A guard file that is missing or unreadable holds no rows.
fn read(path: &Path) -> String {
    fs::read(path)
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default()
}

/// Only a row whose trailing newline landed can be trusted as fully written.
fn data_rows(text: &str) -> usize {
    text.split_inclusive('\n')
        .filter(|line| line.ends_with('\n') && line.starts_with(|c: char| c.is_ascii_digit()))
        .count()
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::Duration;

    use super::hold;
    use crate::testdir::TempDir;

    const SHORT: Duration = Duration::from_millis(200);
    const LONG: Duration = Duration::from_secs(5);

    /// A ready file and a guard CSV holding `rows` complete rows.
    fn guard(dir: &TempDir, rows: usize) -> (PathBuf, PathBuf) {
        let csv = dir.join("guard.csv");
        let ready = dir.join("ready");
        fs::write(&ready, "").unwrap();
        let mut text = String::from("# period_ms=20\nt_s,hotspot_C\n");
        for i in 0..rows {
            text.push_str(&format!("{i},50\n"));
        }
        fs::write(&csv, text).unwrap();
        (csv, ready)
    }

    /// Appends each chunk 50 ms apart, as a running guard would.
    fn append(csv: &Path, chunks: &'static [&'static str]) -> thread::JoinHandle<()> {
        let csv = csv.to_path_buf();
        thread::spawn(move || {
            for chunk in chunks {
                thread::sleep(Duration::from_millis(50));
                let mut file = OpenOptions::new().append(true).open(&csv).unwrap();
                file.write_all(chunk.as_bytes()).unwrap();
            }
        })
    }

    #[test]
    fn rows_already_there_do_not_count() {
        let dir = TempDir::new("static");
        let (csv, ready) = guard(&dir, 10);
        let err = hold(&csv, &ready, 2, SHORT).expect_err("nothing new");
        assert!(err.contains("new guard rows"), "error: {err}");
    }

    #[test]
    fn one_new_row_is_not_enough() {
        let dir = TempDir::new("one-new");
        let (csv, ready) = guard(&dir, 10);
        let writer = append(&csv, &["10,50\n"]);
        assert!(hold(&csv, &ready, 2, SHORT).is_err());
        writer.join().unwrap();
    }

    #[test]
    fn two_new_rows_pass() {
        let dir = TempDir::new("two-new");
        let (csv, ready) = guard(&dir, 10);
        let writer = append(&csv, &["10,50\n", "11,50\n"]);
        assert_eq!(hold(&csv, &ready, 2, LONG), Ok(()));
        writer.join().unwrap();
    }

    #[test]
    fn an_unterminated_row_does_not_count() {
        let dir = TempDir::new("unterminated");
        let (csv, ready) = guard(&dir, 3);
        let writer = append(&csv, &["3,52\n", "4,52"]);
        assert!(hold(&csv, &ready, 2, SHORT).is_err());
        writer.join().unwrap();
    }

    #[test]
    fn the_end_trailer_fails_even_while_rows_grow() {
        let dir = TempDir::new("trailer");
        let (csv, ready) = guard(&dir, 3);
        let writer = append(&csv, &["3,50\n# samples=4 missed_slots=0\n4,50\n5,50\n"]);
        let err = hold(&csv, &ready, 2, LONG).expect_err("guard ended");
        assert!(err.contains("ended"), "error: {err}");
        writer.join().unwrap();
    }

    #[test]
    fn times_out_without_the_ready_file() {
        let dir = TempDir::new("no-ready");
        let (csv, ready) = guard(&dir, 0);
        fs::remove_file(&ready).unwrap();
        let writer = append(&csv, &["0,50\n", "1,50\n"]);
        let err = hold(&csv, &ready, 2, SHORT).expect_err("ready file missing");
        assert!(err.contains("ready"), "error: {err}");
        writer.join().unwrap();
    }

    #[test]
    fn a_missing_guard_file_fails() {
        let dir = TempDir::new("no-csv");
        let ready = dir.join("ready");
        fs::write(&ready, "").unwrap();
        assert!(hold(&dir.join("guard.csv"), &ready, 2, SHORT).is_err());
    }
}
