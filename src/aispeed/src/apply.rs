//! An arm's `settings` map: what each key does to the job, and which keys are refused.
//!
//! `env.NAME` sets environment variable NAME for the workload only. `flag.-x` appends `-x VALUE`
//! to the tool's command line. Nothing else is accepted, so no setting is recorded without
//! being applied.

use std::collections::BTreeMap;

/// llama-bench, llama-batched-bench and llama-perplexity all take these, and the rig sets none
/// of them itself.
const LLAMA_FLAGS: [&str; 6] = ["-b", "-ub", "-fa", "-ctk", "-ctv", "-t"];
const TORCH_FLAGS: [&str; 1] = ["--decode-mode"];
const VLLM_FLAGS: [&str; 5] = [
    "--gpu-util",
    "--batched-tokens",
    "--max-len",
    "--cudagraph-mode",
    "--kv-cache-dtype",
];
/// The runner pins the card with these; another value would measure another device.
const DEVICE_VARS: [&str; 4] = [
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
];

#[derive(Debug, Default, PartialEq)]
pub struct Applied {
    /// `NAME=value` words for the `env` command.
    pub env: Vec<String>,
    /// Flag and value words.
    pub flags: Vec<String>,
}

pub fn parse(
    runtime: &str,
    settings: &BTreeMap<String, String>,
    extra: &[String],
) -> Result<Applied, String> {
    let flags: &[&str] = match runtime {
        "llamacpp" => &LLAMA_FLAGS,
        "vllm" => &VLLM_FLAGS,
        "torch" => &TORCH_FLAGS,
        _ => &[],
    };
    let mut out = Applied::default();
    for (key, value) in settings {
        if let Some(name) = key.strip_prefix("env.") {
            check_env(runtime, name)?;
            out.env.push(format!("{name}={value}"));
        } else if let Some(flag) = key.strip_prefix("flag.") {
            if !flags.contains(&flag) {
                return Err(format!(
                    "settings key {key:?}: a {runtime} arm can apply only the flags {flags:?}"
                ));
            }
            if value.is_empty() {
                return Err(format!("settings key {key:?} needs a value"));
            }
            if extra.iter().any(|a| a == flag) {
                return Err(format!("{flag} is both in settings and in extra"));
            }
            out.flags.extend([flag.to_string(), value.clone()]);
        } else {
            return Err(format!(
                "settings key {key:?} cannot be applied: use env.NAME or flag.-x"
            ));
        }
    }
    Ok(out)
}

fn check_env(runtime: &str, name: &str) -> Result<(), String> {
    let well_formed = name
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !well_formed {
        return Err(format!(
            "settings key \"env.{name}\" is not a variable name"
        ));
    }
    if DEVICE_VARS.contains(&name) {
        return Err(format!("settings may not set {name}: the runner owns it"));
    }
    // The adapters run Python with -I, which ignores every PYTHON* variable.
    if runtime != "llamacpp" && name.starts_with("PYTHON") {
        return Err(format!("a {runtime} arm cannot apply {name} (python -I)"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn env_and_flag_keys_split_into_their_words() {
        let got = parse(
            "llamacpp",
            &map(&[("env.GGML_HIP_FP8_ROUTE", "b0"), ("flag.-ub", "2048")]),
            &[],
        )
        .unwrap();
        assert_eq!(got.env, vec!["GGML_HIP_FP8_ROUTE=b0"]);
        assert_eq!(got.flags, vec!["-ub", "2048"]);
        assert!(parse("vllm", &map(&[("flag.--gpu-util", "0.5")]), &[]).is_ok());
        let got = parse("torch", &map(&[("flag.--decode-mode", "graph")]), &[]).unwrap();
        assert_eq!(got.flags, vec!["--decode-mode", "graph"]);
        for (flag, value) in [
            ("--cudagraph-mode", "FULL_DECODE_ONLY"),
            ("--kv-cache-dtype", "fp8"),
        ] {
            let got = parse("vllm", &map(&[(&format!("flag.{flag}"), value)]), &[]).unwrap();
            assert_eq!(got.flags, vec![flag, value]);
        }
    }

    #[test]
    fn a_key_the_runtime_cannot_apply_is_refused() {
        for (runtime, key, value) in [
            ("llamacpp", "GGML_CUDA_GRAPH_OPT", "1"),
            ("llamacpp", "mode", "fast"),
            ("llamacpp", "env.", "1"),
            ("llamacpp", "env.A=B", "1"),
            ("llamacpp", "env.1A", "1"),
            ("llamacpp", "env.HIP_VISIBLE_DEVICES", "1"),
            ("llamacpp", "flag.-p", "64"),
            ("llamacpp", "flag.-ub", ""),
            ("vllm", "flag.-ub", "2048"),
            ("torch", "flag.--max-len", "4096"),
            ("torch", "flag.--decode-mode", ""),
            ("torch", "flag.--fp8", "1"),
            ("torch", "env.PYTHONPATH", "/x"),
        ] {
            assert!(
                parse(runtime, &map(&[(key, value)]), &[]).is_err(),
                "{runtime} {key}={value}"
            );
        }
        let extra = ["-ub".to_string(), "512".to_string()];
        assert!(parse("llamacpp", &map(&[("flag.-ub", "2048")]), &extra).is_err());
    }
}
