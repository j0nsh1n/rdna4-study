#!/usr/bin/env python3
"""PyTorch side of the AI-speed rig (RIG-DESIGN section 4). bf16, or with --fp8 the study's FP8 linears.

  <torch venv>/bin/python -I -B adapters/torch_adapter.py --task prefill|decode|quality|fp8check --model DIR --text FILE --out FILE.json [options]
"""
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I drops the script folder from sys.path
import aispeed_common as common  # noqa: E402

SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "scripts"))
TASKS = ("prefill", "decode", "quality", "fp8check")
# The model's GEMM shapes (3B gate/up, down and q), as llm4_torch.py's task_detgemm.
GEMM_SHAPES = {"gate_up": (8192, 3072), "down": (3072, 8192), "q": (3072, 3072)}


def import_study_llm4_torch():
    if not os.path.isdir(SCRIPTS):
        raise FileNotFoundError(f"study scripts folder missing: {SCRIPTS}")
    sys.path.insert(0, SCRIPTS)
    import llm4_torch
    return llm4_torch


def timed(fn, torch):
    """Runs fn between two device syncs. Returns (seconds, [start_ns, end_ns], result)."""
    torch.cuda.synchronize()
    start = time.monotonic_ns()
    result = fn()
    torch.cuda.synchronize()
    end = time.monotonic_ns()
    return (end - start) / 1e9, [start, end], result


def require_finite_logits(torch, logits):
    # argmax would turn all-NaN logits into token 0 and the run would look fine
    if not torch.isfinite(logits).all().item():
        raise common.NonFinite("the logits are not finite")


def run_prefill(a, rec, model, ids, torch):
    x = torch.tensor(common.stream_prompts(ids, a.streams, a.prompt_len), device="cuda")

    def once():
        with torch.no_grad():
            return model(x, use_cache=False, logits_to_keep=1).logits

    for _ in range(a.warmups):
        once()
    for _ in range(a.reps):
        dt, win, logits = timed(once, torch)
        require_finite_logits(torch, logits)
        rec["reps_s"].append(dt)
        rec["windows"].append(win)
    rec["tok_s"] = a.streams * a.prompt_len / statistics.median(rec["reps_s"])


def graph_decoder(model, cfg, x, max_out, torch, StaticCache):
    """greedy(n_out) for one prompt batch whose single-token step is captured once as a HIP graph and replayed on a
    static cache. The cache keeps its own position counter (StaticLayer.cumulative_length), which the captured step
    advances on every replay, so greedy() resets the cache before each prefill and never passes positions."""
    cache = StaticCache(config=cfg, max_cache_len=x.shape[1] + max_out)
    tok = torch.zeros((x.shape[0], 1), dtype=torch.long, device=x.device)

    def prefill():
        cache.reset()
        out = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].argmax(-1, keepdim=True), out.logits

    def step():
        return model(tok, past_key_values=cache, use_cache=True, logits_to_keep=1).logits

    with torch.no_grad():
        tok.copy_(prefill()[0])
        # torch.cuda.graph needs one warm run on a side stream; it moves the position counter, which prefill() resets
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = step()

    def greedy(n_out):
        with torch.no_grad():
            nxt, first = prefill()
            toks = [nxt]
            for _ in range(n_out - 1):
                tok.copy_(nxt)
                graph.replay()
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                toks.append(nxt)
        return torch.cat(toks, dim=1), (first if n_out == 1 else logits)

    return greedy


def run_decode(a, rec, model, cfg, ids, torch, DynamicCache, StaticCache):
    # T_k is the prefill plus k - 1 greedy steps, so (T_N - T_1) is the decode time of N - 1 tokens, as in the vLLM adapter.
    x = torch.tensor(common.stream_prompts(ids, a.streams, a.prompt_len), device="cuda")

    def greedy(n_out):
        cache = DynamicCache(config=cfg)
        with torch.no_grad():
            out = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            toks = [nxt]
            for _ in range(n_out - 1):
                out = model(nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                toks.append(nxt)
        return torch.cat(toks, dim=1), out.logits

    if a.decode_mode == "graph":
        # captured once, outside the timed calls, so T_N - T_1 holds only the replays
        greedy = graph_decoder(model, cfg, x, a.gen_len, torch, StaticCache)
    for _ in range(a.warmups):
        greedy(1)
        greedy(a.gen_len)
    rates = []
    for _ in range(a.reps):
        t1, w1, (_, logits_1) = timed(lambda: greedy(1), torch)
        require_finite_logits(torch, logits_1)
        tn, wn, (toks, logits_n) = timed(lambda: greedy(a.gen_len), torch)
        require_finite_logits(torch, logits_n)
        span = common.decode_span(tn, t1)
        rec["windows"] += [w1, wn]
        rec["reps_s"].append(span)
        rates.append(a.streams * (a.gen_len - 1) / span)
    rec["tok_s"] = statistics.median(rates)
    rec["token_ids"] = toks.tolist()


def ppl_pass(a, t, torch, model, ids, bos, ref_path, expect=None):
    """llama-perplexity's scoring over --chunks chunks; with a reference file, also the KL terms (as llm4_torch.py's task_ppl).
    The first chunk that is not finite, or differs from `expect` (an earlier pass's "chunk_nll"), ends the pass."""
    n_ctx, first = a.ctx, a.ctx // 2
    if a.chunks * n_ctx > len(ids):
        raise ValueError(f"the text has {len(ids)} tokens; {a.chunks} chunks of {n_ctx} need {a.chunks * n_ctx}")
    ref = t.RefLogits(ref_path, n_ctx) if ref_path else None
    if ref is not None:
        nt = a.chunks * n_ctx
        if a.chunks > int(ref.n_chunk) or list(ref.tokens[:nt]) != list(ids[:nt]):
            raise ValueError("the reference file's tokens differ from this tokenizer's (or it has fewer chunks)")
    nll_all, count = [], 0
    kl_sum, kl_max, top_same, kl_n, dlp, ref_nll = 0.0, 0.0, 0, 0, 0.0, 0.0
    start = time.monotonic_ns()
    for i in range(a.chunks):
        c = t.chunk_inputs(ids, bos, n_ctx, i)
        with torch.no_grad():
            logits = model(torch.tensor([c], device="cuda"), use_cache=False).logits[0].float()
        require_finite_logits(torch, logits)
        nll, lp = t.nll_for_chunk(logits, c, first)
        chunk_nll = nll.double().sum().item()
        if not math.isfinite(chunk_nll):
            raise common.NonFinite(f"perplexity is not finite in chunk {i}")
        if expect is not None and chunk_nll != expect[i]:
            raise RuntimeError(f"perplexity differs between two passes in chunk {i}: {expect[i]} and {chunk_nll}")
        nll_all.append(chunk_nll)
        count += nll.numel()
        if ref is not None:
            lq = ref.chunk_logprobs(i)
            # llama-perplexity keeps only reference entries above -16; the clipped tail would add a bias
            kl = (lq.exp() * (lq - lp) * (lq > -16.0)).sum(-1)
            kl_sum += kl.double().sum().item()
            kl_n += kl.numel()
            kl_max = max(kl_max, kl.max().item())
            top_same += (lq.argmax(-1) == lp.argmax(-1)).sum().item()
            tgt = torch.tensor(c[first + 1:], device="cuda")[:, None]
            dlp += (lq.gather(1, tgt) - lp.gather(1, tgt)).abs().double().sum().item()
            ref_nll -= lq.gather(1, tgt).double().sum().item()
    out = {"ppl": math.exp(sum(nll_all) / count), "window": [start, time.monotonic_ns()], "chunk_nll": nll_all}
    if ref is not None:
        out.update(kl_mean=kl_sum / kl_n, kl_max=kl_max, same_top_pct=100.0 * top_same / kl_n, mean_abs_dlogp=dlp / kl_n,
                   ppl_ref=math.exp(ref_nll / kl_n))
    return out


def take_quality(rec, res):
    rec["ppl"] = res["ppl"]
    rec["windows"].append(res["window"])
    for key in ("ppl_ref", "kl_mean", "kl_max", "same_top_pct", "mean_abs_dlogp"):
        if key in res:
            rec[key] = res[key]


def gemm_check(a, rec, t, torch):
    """llm4_torch.py's task_detgemm, except that the first NaN or differing result ends it: this workload has hung the card."""
    rows = rec["checks"]["detgemm"] = {}
    n = a.tokens
    for name, (m, k) in GEMM_SHAPES.items():
        g = torch.Generator(device="cuda").manual_seed(1)
        w8 = (torch.randn(m, k, device="cuda", generator=g) * 0.5).to(t.FP8)
        x8 = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(t.FP8)
        wb = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
        xb = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g)
        one = torch.ones((), device="cuda")
        for label, fn in (("fp8", lambda: torch._scaled_mm(x8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)),
                          ("bf16", lambda: xb @ wb.t())):
            row = rows[f"{name}:{label}"] = {"calls": 0, "differing_results": 0, "results_with_nan": 0}

            def require_number(y):
                if torch.isnan(y).any().item():
                    row["results_with_nan"] = 1
                    raise common.NonFinite(f"GEMM {name}:{label} gave NaN after {row['calls']} calls")

            ref = fn()
            torch.cuda.synchronize()
            require_number(ref)
            t_end = time.perf_counter() + a.seconds
            while time.perf_counter() < t_end:
                y = fn()
                row["calls"] += 1
                require_number(y)
                if not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                    row["differing_results"] = 1
                    raise RuntimeError(f"GEMM {name}:{label} not reproducible at call {row['calls']}")


def run_fp8check(a, rec, t, torch):
    # Order as the spec: the GEMM determinism pass, then perplexity twice. The first NaN, differing value or non-finite
    # perplexity stops the check with an error. A hang is caught by the job timeout, a GPU reset by the driver.
    rec["checks"] = {}
    gemm_check(a, rec, t, torch)
    model, _, _ = t.load_model(a.model, True)
    ids, bos = t.ppl_tokens(a.model, a.text)
    first = ppl_pass(a, t, torch, model, ids, bos, None)
    rec["checks"]["ppl"] = [first["ppl"]]
    second = ppl_pass(a, t, torch, model, ids, bos, None, expect=first["chunk_nll"])
    rec["checks"]["ppl"].append(second["ppl"])
    take_quality(rec, first)


def run(a, rec):
    t = import_study_llm4_torch()
    import torch
    from transformers import DynamicCache, StaticCache
    rec["runtime_version"] = torch.__version__
    rec["tool_model_type"] = "fp8" if a.fp8 else "bf16"
    if a.task == "fp8check":
        return run_fp8check(a, rec, t, torch)
    model, cfg, _ = t.load_model(a.model, a.fp8)
    ids, bos = t.ppl_tokens(a.model, a.text)
    if a.task == "prefill":
        run_prefill(a, rec, model, ids, torch)
    elif a.task == "decode":
        run_decode(a, rec, model, cfg, ids, torch, DynamicCache, StaticCache)
    else:
        take_quality(rec, ppl_pass(a, t, torch, model, ids, bos, a.ref))


def torch_problem(a):
    if a.decode_mode == "graph" and a.task != "decode":
        return "--decode-mode graph applies to the decode task only"
    if a.task == "fp8check" and not a.fp8:
        return "fp8check runs the FP8 path: pass --fp8"
    return common.check_args(a)


def build_parser():
    ap = common.base_parser(TASKS)
    ap.add_argument("--fp8", action="store_true", help="the study's FP8 linears (needed for fp8check)")
    ap.add_argument("--decode-mode", choices=["eager", "graph"], default="eager",
                    help="decode: eager steps with a dynamic cache, or one captured step replayed on a static cache")
    ap.add_argument("--seconds", type=float, default=20.0, help="fp8check: seconds per GEMM shape and label")
    ap.add_argument("--tokens", type=int, default=512, help="fp8check: rows of the GEMM inputs")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    rec = common.new_record(a)
    sys.exit(common.run_and_emit(a, rec, run, torch_problem))


if __name__ == "__main__":
    main()
