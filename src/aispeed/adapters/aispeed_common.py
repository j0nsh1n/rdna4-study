"""Shared by the vLLM and PyTorch adapters: argument rules, prompt slicing and the AISPEED result line.

Imports only the standard library, so the tests can run without torch or vllm.
"""
import argparse
import json
import math
import os

RECORD_VERSION = 1
MIN_WARMUPS = 3
# Stream i reads its prompt from text offset 1 + 7*i, as llm4_vllm.py and llm4_torch.py do, so no two streams share a prompt.
STREAM_STRIDE = 7


class NonFinite(RuntimeError):
    """A NaN or infinity in a result. The record gets nan_seen, which stops the plan."""


def decode_span(t_n, t_1):
    span = t_n - t_1
    if span <= 0:
        raise RuntimeError(f"the long call took {t_n} s and the one-token call {t_1} s: no decode time to rate")
    return span


def base_parser(tasks):
    # an abbreviation such as --fp would reach --fp8 past the rig's check of `extra`
    ap = argparse.ArgumentParser(allow_abbrev=False, description="Timing and quality for the AI-speed rig. The last stdout line is AISPEED {json}.")
    ap.add_argument("--task", required=True, choices=tasks)
    ap.add_argument("--model", required=True, help="model folder")
    ap.add_argument("--text", required=True, help="study text file")
    ap.add_argument("--out", required=True, help="result file; gets the same JSON as the AISPEED line")
    ap.add_argument("--prompt-len", type=int, default=128, help="prompt tokens per stream (prefill; context before decode)")
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--gen-len", type=int, default=128, help="decode: tokens of the long call (T_N)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmups", type=int, default=MIN_WARMUPS)
    ap.add_argument("--max-len", type=int, default=None, help="engine context; default is what the task needs")
    ap.add_argument("--ctx", type=int, default=512, help="quality: tokens per chunk")
    ap.add_argument("--chunks", type=int, default=4, help="quality: chunks of the text")
    ap.add_argument("--ref", default=None, help="quality: llama.cpp logits file to compare against")
    return ap


def check_args(a):
    """Rules both adapters share. Returns the problem as text, or None."""
    if a.warmups < MIN_WARMUPS:
        return f"--warmups {a.warmups}: at least {MIN_WARMUPS} (the cold call and two more)"
    if a.reps < 1 or a.streams < 1 or a.prompt_len < 1:
        return "--reps, --streams and --prompt-len must be at least 1"
    if a.task == "decode" and a.gen_len < 2:
        return "decode needs --gen-len of at least 2: the rate is streams * (N - 1) / (T_N - T_1)"
    return None


def stream_prompts(ids, streams, n):
    need = 1 + STREAM_STRIDE * (streams - 1) + n
    if need > len(ids):
        raise ValueError(f"the text has {len(ids)} tokens; {streams} streams of {n} need {need}")
    return [ids[1 + STREAM_STRIDE * i: 1 + STREAM_STRIDE * i + n] for i in range(streams)]


def new_record(a):
    return {
        "v": RECORD_VERSION,
        "task": a.task,
        "model": os.path.basename(os.path.normpath(a.model)),
        "runtime_version": None,
        "tool_model_type": None,
        "nan_seen": False,
        "error": None,
        "windows": [],
        "reps_s": [],
        "tok_s": None,
        "token_ids": None,
        "ppl": None,
        "ppl_ref": None,
        "mean_abs_dlogp": None,
        "kl_mean": None,
        "kl_max": None,
        "same_top_pct": None,
    }


def _finite(obj, seen):
    if isinstance(obj, float) and not math.isfinite(obj):
        seen.append(obj)
        return None
    if isinstance(obj, dict):
        return {k: _finite(v, seen) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v, seen) for v in obj]
    return obj


def encode(record):
    """One JSON line. NaN and infinities become null and set nan_seen: plain json writes NaN, which serde rejects."""
    seen = []
    clean = _finite(record, seen)
    clean["nan_seen"] = bool(record.get("nan_seen")) or bool(seen)
    return json.dumps(clean, allow_nan=False, separators=(",", ":"))


def emit(record, out_path):
    line = encode(record)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(line + "\n")
    print("AISPEED " + line, flush=True)


def run_and_emit(a, rec, body, problem):
    """Run body(a, rec), then always emit the record. A failure goes into rec["error"], not around it. Returns the exit code."""
    try:
        msg = problem(a)
        if msg:
            raise ValueError(msg)
        body(a, rec)
        code = 0
    except (Exception, SystemExit) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        if isinstance(e, NonFinite):
            rec["nan_seen"] = True
        code = 1
    emit(rec, a.out)
    return code
