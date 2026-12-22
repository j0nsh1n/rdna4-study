//! Python side of a job (vLLM and PyTorch): the files an arm needs, the command line, the
//! result record the adapter writes to `--out`, and the header of a reference logits file.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;

const RECORD_VERSION: u32 = 1;
/// Fewest warm-up calls the adapters accept.
pub const MIN_WARMUPS: u32 = 3;
pub const DEFAULT_REPS: u32 = 5;

/// What every start of one Python arm runs.
#[derive(Clone, Debug, PartialEq)]
pub struct PyTools {
    /// Shell file sourced before Python: caches and offline switches.
    pub env_file: PathBuf,
    pub python: PathBuf,
    pub script: PathBuf,
}

impl PyTools {
    /// The files of `runtime` ("vllm" or "torch") in the study checkout. `venv` overrides the
    /// default virtual environment.
    pub fn new(repo: &Path, runtime: &str, venv: Option<&Path>) -> PyTools {
        let ai = repo.join("build/ai-speed");
        let venv = venv.map_or_else(|| ai.join(format!("venv-{runtime}")), Path::to_path_buf);
        PyTools {
            env_file: ai.join("env-venv.sh"),
            python: venv.join("bin/python"),
            script: repo.join(format!("src/aispeed/adapters/{runtime}_adapter.py")),
        }
    }

    pub fn present(&self, model: &Path) -> Result<(), String> {
        for file in [&self.env_file, &self.python, &self.script] {
            if !file.is_file() {
                return Err(format!("{} is missing", file.display()));
            }
        }
        if !model.is_dir() {
            return Err(format!("model folder {} is missing", model.display()));
        }
        Ok(())
    }

    /// Sources the env file, then runs the adapter. `-I` keeps the user's Python settings out
    /// and the adapters add the paths they need; `-B` because `-I` ignores
    /// PYTHONDONTWRITEBYTECODE.
    /// `env` words come after the env file, so an arm's variables win over it.
    pub fn argv(&self, env: Vec<String>, args: Vec<String>) -> Vec<String> {
        let mut v: Vec<String> = ["bash", "-c", r#". "$0" && exec "$@""#]
            .map(String::from)
            .to_vec();
        v.push(text(&self.env_file));
        if !env.is_empty() {
            v.push("env".into());
            v.extend(env);
        }
        v.extend([
            text(&self.python),
            "-I".into(),
            "-B".into(),
            text(&self.script),
        ]);
        v.extend(args);
        v
    }
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// The adapter's result (RIG-DESIGN section 4). Non-finite numbers arrive as null.
#[derive(Clone, Debug, Deserialize)]
pub struct Record {
    pub v: u32,
    pub runtime_version: Option<String>,
    pub tool_model_type: Option<String>,
    pub nan_seen: bool,
    pub error: Option<String>,
    /// `(start_ns, end_ns)` of each timed call, on the sampler's monotonic clock.
    pub windows: Vec<(u64, u64)>,
    pub reps_s: Vec<Option<f64>>,
    pub tok_s: Option<f64>,
    pub ppl: Option<f64>,
    pub ppl_ref: Option<f64>,
    pub kl_mean: Option<f64>,
    pub kl_max: Option<f64>,
    pub same_top_pct: Option<f64>,
}

pub fn read_record(path: &Path) -> Result<Record, String> {
    let body = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let rec: Record =
        serde_json::from_str(&body).map_err(|e| format!("{}: {e}", path.display()))?;
    if rec.v != RECORD_VERSION {
        return Err(format!(
            "{}: record version {}, expected {RECORD_VERSION}",
            path.display(),
            rec.v
        ));
    }
    Ok(rec)
}

/// `(n_ctx, n_chunk)` from the header of a llama.cpp logits file.
pub fn logits_header(path: &Path) -> Result<(u32, u32), String> {
    let mut head = [0u8; 20];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut head))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if &head[..8] != b"_logits_" {
        return Err(format!("{} is not a llama.cpp logits file", path.display()));
    }
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    Ok((word(8), word(16)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testdir::TempDir;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn default_files_sit_in_the_checkout_and_venv_can_be_overridden() {
        let t = PyTools::new(Path::new("/r"), "vllm", None);
        assert_eq!(
            t.python,
            PathBuf::from("/r/build/ai-speed/venv-vllm/bin/python")
        );
        assert_eq!(t.env_file, PathBuf::from("/r/build/ai-speed/env-venv.sh"));
        assert_eq!(
            t.script,
            PathBuf::from("/r/src/aispeed/adapters/vllm_adapter.py")
        );
        let other = PyTools::new(Path::new("/r"), "torch", Some(Path::new("/v")));
        assert_eq!(other.python, PathBuf::from("/v/bin/python"));
    }

    #[test]
    fn command_sources_the_env_file_and_runs_python_isolated() {
        let dir = TempDir::new("argv");
        let env_file = dir.join("env.sh");
        fs::write(&env_file, "export FROM_ENV_FILE=yes\n").unwrap();
        // A stand-in for Python that shows the variable it got and its arguments.
        let python = dir.join("python");
        fs::write(&python, "#!/bin/sh\necho \"$FROM_ENV_FILE $*\"\n").unwrap();
        fs::set_permissions(&python, fs::Permissions::from_mode(0o755)).unwrap();
        let tools = PyTools {
            env_file,
            python,
            script: "/s/adapter.py".into(),
        };
        let argv = tools.argv(Vec::new(), vec!["--task".into(), "prefill".into()]);
        let out = std::process::Command::new(&argv[0])
            .args(&argv[1..])
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "yes -I -B /s/adapter.py --task prefill\n"
        );
    }

    #[test]
    fn record_reads_windows_and_nulls_and_refuses_another_version() {
        let dir = TempDir::new("record");
        let path = dir.join("r.json");
        let line = r#"{"v":1,"task":"prefill","runtime_version":"9","tool_model_type":null,"nan_seen":true,
            "error":null,"windows":[[5,9]],"reps_s":[0.5,null],"tok_s":null,"token_ids":null,"ppl":null,
            "mean_abs_dlogp":null,"kl_mean":null,"kl_max":null,"same_top_pct":null}"#;
        fs::write(&path, line).unwrap();
        let r = read_record(&path).unwrap();
        assert_eq!(r.windows, vec![(5, 9)]);
        assert_eq!(r.reps_s, vec![Some(0.5), None]);
        assert!(r.nan_seen);
        fs::write(&path, line.replace("\"v\":1", "\"v\":2")).unwrap();
        assert!(read_record(&path).unwrap_err().contains("version"));
        assert!(read_record(&dir.join("absent.json")).is_err());
    }

    #[test]
    fn logits_header_gives_context_and_chunks() {
        let dir = TempDir::new("logits");
        let path = dir.join("base.bin");
        let mut b = b"_logits_".to_vec();
        for n in [512u32, 128256, 8] {
            b.extend(n.to_le_bytes());
        }
        fs::write(&path, &b).unwrap();
        assert_eq!(logits_header(&path), Ok((512, 8)));
        b[0] = b'x';
        fs::write(&path, &b).unwrap();
        assert!(logits_header(&path)
            .unwrap_err()
            .contains("not a llama.cpp"));
        fs::write(&path, b"_logits_").unwrap();
        assert!(logits_header(&path).is_err());
    }
}
