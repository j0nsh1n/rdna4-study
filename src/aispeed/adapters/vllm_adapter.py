#!/usr/bin/env python3
"""vLLM side of the AI-speed rig (RIG-DESIGN section 4). One engine per process.

  <vllm venv>/bin/python -I -B adapters/vllm_adapter.py --task prefill|decode|quality --model DIR --text FILE --out FILE.json [options]
"""
import importlib.util
import json
import math
import os
import statistics
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I drops the script folder from sys.path
import aispeed_common as common  # noqa: E402

SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "scripts"))
TASKS = ("prefill", "decode", "quality")
AMD_SMI_DIR = os.path.join("_rocm_sdk_core", "share", "amd_smi")


def add_amd_smi():
    # -I drops PYTHONPATH, and the ROCm 10.1 vLLM build imports amd_smi from this wheel folder. ROCm 10.2's venv
    # installs a working amdsmi package; putting the folder copy before it makes vLLM find no GPU.
    if importlib.util.find_spec("amdsmi") is not None:
        return
    v = sys.version_info
    path = os.path.join(sys.prefix, "lib", f"python{v.major}.{v.minor}", "site-packages", AMD_SMI_DIR)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"amd_smi folder missing: {path}")
    sys.path.insert(0, path)


def import_study_llm4_vllm():
    if not os.path.isdir(SCRIPTS):
        raise FileNotFoundError(f"study scripts folder missing: {SCRIPTS}")
    sys.path.insert(0, SCRIPTS)
    import llm4_vllm  # sets the vLLM environment defaults at import, so it must come before vllm
    return llm4_vllm


def weights_type(model_dir):
    """What config.json says the stored weights are, in the words a plan's model_variant uses."""
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    quant = cfg.get("quantization_config")
    if quant:
        groups = quant.get("config_groups") or {}
        kinds = {f"{w.get('type')}{w.get('num_bits')}" for w in (g.get("weights") or {} for g in groups.values())}
        if kinds == {"float8"}:
            return "fp8"
        # anything else must not pass for fp8
        return "quantized-" + ("+".join(sorted(kinds)) or str(quant.get("quant_method")))
    dtype = cfg.get("torch_dtype") or cfg.get("dtype")
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype, dtype)


def gen(llm, prompts, sp):
    """One generate call. Returns (seconds, [start_ns, end_ns], outputs); the stamps use the sampler's clock."""
    start = time.monotonic_ns()
    out = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
    end = time.monotonic_ns()
    return (end - start) / 1e9, [start, end], out


def run_prefill(a, rec, llm, ids, SamplingParams):
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    prompts = common.stream_prompts(ids, a.streams, a.prompt_len)
    for _ in range(a.warmups):
        gen(llm, prompts, sp)
    for _ in range(a.reps):
        dt, win, _ = gen(llm, prompts, sp)
        rec["reps_s"].append(dt)
        rec["windows"].append(win)
    rec["tok_s"] = a.streams * a.prompt_len / statistics.median(rec["reps_s"])


def run_decode(a, rec, llm, ids, SamplingParams):
    # The rate is the extra time of gen_len tokens over one token, same batch (as llm4_vllm.py:79-85).
    sp1 = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    spn = SamplingParams(max_tokens=a.gen_len, temperature=0.0, ignore_eos=True)
    prompts = common.stream_prompts(ids, a.streams, a.prompt_len)
    for _ in range(a.warmups):
        gen(llm, prompts, sp1)
        gen(llm, prompts, spn)
    rates = []
    for _ in range(a.reps):
        t1, w1, _ = gen(llm, prompts, sp1)
        tn, wn, out = gen(llm, prompts, spn)
        if any(len(o.outputs[0].token_ids) != a.gen_len for o in out):
            raise RuntimeError(f"a stream stopped before --gen-len {a.gen_len}")
        span = common.decode_span(tn, t1)
        rec["windows"] += [w1, wn]
        rec["reps_s"].append(span)
        rates.append(a.streams * (a.gen_len - 1) / span)
    rec["tok_s"] = statistics.median(rates)
    rec["token_ids"] = [list(o.outputs[0].token_ids) for o in out]


def ref_scores(path, ids, n_ctx, first, chunks, rows):
    """(mean |log p - log p_ref|, reference perplexity) of the target tokens over the scored positions; the reference is llama.cpp's logits file (as llm4_vllm.py)."""
    import numpy as np
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            raise ValueError("not a llama.cpp logits file")
        rn_ctx, rn_vocab, rn_chunk = (int(x) for x in np.frombuffer(f.read(12), dtype=np.int32))
        rtok = np.frombuffer(f.read(4 * rn_ctx * rn_chunk), dtype=np.int32)
        off = f.tell()
    if rn_ctx != n_ctx or len(chunks) > rn_chunk:
        raise ValueError(f"logits file has n_ctx {rn_ctx} and {rn_chunk} chunks; this run needs {n_ctx} and {len(chunks)}")
    nt = len(chunks) * n_ctx
    if list(rtok[:nt]) != list(ids[:nt]):
        raise ValueError("reference tokens differ from this tokenizer's")
    nv = 2 * ((rn_vocab + 1) // 2) + 4
    per = n_ctx - 1 - first
    mm = np.memmap(path, dtype=np.uint16, mode="r", offset=off)
    d, nll, n = 0.0, 0.0, 0
    for i, row in enumerate(rows):
        blk = mm[i * per * nv:(i + 1) * per * nv].reshape(per, nv)
        hdr = np.ascontiguousarray(blk[:, :4]).view(np.float32)  # scale, minimum log-probability
        for r in range(per):
            tgt = chunks[i][first + 1 + r]
            ref_lp = float(hdr[r, 0]) * float(blk[r, 4 + tgt]) + float(hdr[r, 1])
            d += abs(ref_lp - row[r])
            nll -= ref_lp
            n += 1
    return d / n, math.exp(nll / n)


def run_quality(a, rec, llm, ids, bos, SamplingParams):
    n_ctx, first = a.ctx, a.ctx // 2
    if a.chunks * n_ctx > len(ids):
        raise ValueError(f"the text has {len(ids)} tokens; {a.chunks} chunks of {n_ctx} need {a.chunks * n_ctx}")
    chunks = []
    for i in range(a.chunks):
        c = list(ids[i * n_ctx:(i + 1) * n_ctx])
        c[0] = bos  # llama-perplexity puts BOS in front of every chunk
        chunks.append(c)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    start = time.monotonic_ns()
    out = llm.generate([{"prompt_token_ids": c} for c in chunks], sp, use_tqdm=False)
    rec["windows"].append([start, time.monotonic_ns()])
    nll, count, rows = 0.0, 0, []
    for c, o in zip(chunks, out):
        row = []
        for j in range(first + 1, n_ctx):
            lp = o.prompt_logprobs[j][c[j]].logprob  # entry j is the log-probability of token j given the tokens before it
            nll -= lp
            count += 1
            row.append(lp)
        rows.append(row)
    rec["ppl"] = math.exp(nll / count)
    if a.ref:
        rec["mean_abs_dlogp"], rec["ppl_ref"] = ref_scores(a.ref, ids, n_ctx, first, chunks, rows)


def run(a, rec):
    add_amd_smi()
    llm4_vllm = import_study_llm4_vllm()
    import vllm
    from vllm import SamplingParams
    rec["runtime_version"] = vllm.__version__
    rec["tool_model_type"] = weights_type(a.model)
    if a.task == "prefill":
        need = a.prompt_len + 1
    elif a.task == "decode":
        need = a.prompt_len + a.gen_len
    else:
        need = a.ctx + 1  # run_quality asks for one token after the chunk
    max_len = a.max_len or need
    if max_len < need:
        raise ValueError(f"--max-len {max_len} is below the {need} tokens this task needs")
    ids, bos = llm4_vllm.load_ids(a.model, a.text)
    engine = types.SimpleNamespace(model=a.model, max_len=max_len, gpu_util=a.gpu_util, max_seqs=max(16, a.streams),
                                   batched_tokens=a.batched_tokens, eager=False, cudagraph_mode=a.cudagraph_mode,
                                   compilation_mode=None, kv_cache_dtype=a.kv_cache_dtype)
    llm = llm4_vllm.make_llm(engine)
    if a.task == "prefill":
        run_prefill(a, rec, llm, ids, SamplingParams)
    elif a.task == "decode":
        run_decode(a, rec, llm, ids, SamplingParams)
    else:
        run_quality(a, rec, llm, ids, bos, SamplingParams)


def build_parser():
    ap = common.base_parser(TASKS)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--batched-tokens", type=int, default=4096)
    ap.add_argument("--cudagraph-mode", default=None,
                    choices=["NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"])
    ap.add_argument("--kv-cache-dtype", default=None, choices=["auto", "fp8", "fp8_e4m3"])
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    rec = common.new_record(a)
    sys.exit(common.run_and_emit(a, rec, run, common.check_args))


if __name__ == "__main__":
    main()
