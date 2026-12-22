//! `aispeed run` refuses a shell that would change a run behind the plan's back. The plan names
//! a model that does not exist, so no run can start either way.

#[path = "../src/testdir.rs"]
mod testdir;

use std::fs;
use std::process::Command;

#[test]
fn a_stray_runtime_variable_stops_the_run_before_anything_else() {
    let dir = testdir::TempDir::new("strayenv");
    let plan = dir.join("plan.json");
    let text = r#"{"tag": "t", "repo": "REPO", "profile": "Default", "expect": "overclock",
        "hot_limit_c": 60, "timeout_s": 60, "cells": [{"id": "q", "task": "quality",
        "tier": "T1", "starts": 1, "arms": [{"label": "A", "runtime": "llamacpp",
        "bin_dir": "/nonexistent", "model": "/nonexistent.gguf", "model_variant": "Q8_0",
        "build_sha": "x", "diff_sha256": "clean", "runtime_version": "1", "mode": "kld",
        "text": "/nonexistent.txt", "chunks": 1, "kl_base": "/nonexistent.bin"}]}]}"#;
    fs::write(&plan, text.replace("REPO", &dir.path().to_string_lossy())).expect("write plan");

    let out = Command::new(env!("CARGO_BIN_EXE_aispeed"))
        .arg("run")
        .arg(&plan)
        .env_clear()
        .env("GGML_HIP_FP8_ROUTE", "b0")
        .env("HIP_PATH", "/opt/rocm")
        .output()
        .expect("run aispeed");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        err.contains("set in this shell: GGML_HIP_FP8_ROUTE;"),
        "{err}"
    );
    assert!(!dir.join("runs").exists());
}
