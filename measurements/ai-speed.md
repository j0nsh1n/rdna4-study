# Faster local AI on the RX 9070 XT, round 1

Measured 2026-12-07 on gfx1201. Goal: faster FP16, BF16 and FP8 prompt and reply speed in llama.cpp, vLLM and PyTorch,
with answer quality held to a stated bar. Local patches only. Speeds are on the stock profile unless a line says overclock.

## Plain summary

1. **One speedup passed the quality test: BF16 replies are 10 % faster with patch 0007.** The 3B model went from 78
   to 86 tokens/s at `-ub 1`. The top token matched at 99.951 % of the tested positions. Whole replies were not
   compared. MEASURED, `build/ai-speed/results/recompare2-b6-stock.txt`.
2. **The new FP8 route, route b, reads prompts up to 1.38x faster.** That is the 3B model with a 512-token prompt, or
   1.39x on the overclock. Longer prompts and the 8B model gain 1.04x to 1.10x. Reply speed is unchanged. These
   numbers are UNPROVEN, for the reason in point 3. MEASURED, `build/ai-speed/results/speedonly-all.txt`.
3. **Route b changes the answers very slightly, just over the bar.** KL divergence measures how far the next-word
   probabilities moved, and 0 means identical. Route b's KL against the unmodified route is 1.4e-5 to 1.5e-5, and the
   bar is 1e-5. The unmodified route moves by the same amount when only its batch size changes. The top word differs
   on about 1 token in 250 to 700. The owner kept the 1e-5 bar on 2026-12-07, so route b stays measured but not
   accepted.
4. **Route b0, the FP8 route that also converts activations to FP8, is broken.** It gave NaN in 3 of 5 runs, and the
   cause was not found. It is marked do-not-use, and a debug round is next.
5. **Two settings did not help.** `GGML_CUDA_GRAPH_OPT=1` matches on the reported quality measures but gives 2 to
   3.5 % slower replies, so leave it off. vLLM's `VLLM_USE_AOT_COMPILE=0` changed nothing except about 6 s slower start-up.
6. **PyTorch FP8 passed a short safety check.** It had no hang, reset or NaN, and repeat runs were identical. Each test
   ran only 1 s, so long FP8 loads are still untested.
7. **An Ollama replacement is ready but switched off.** It is llama-server behind a small local proxy that loads the
   model on demand and unloads it when idle or when a game starts. Ollama is unchanged.

## Terms, profiles, and rules

**Prompt speed** means how fast the model reads a prompt, in prompt tokens/s. **Decode** or **reply speed** means how fast it writes one answer, in generated tokens/s. The reply tests use one stream.

**KL divergence** means how far the next-word probabilities moved from the reference. Zero means identical distributions. **Perplexity** is a text-scoring measure. Lower is better, and the quality rule checks the size of the change rather than its sign.

FP8 stores numbers in 8 bits. BF16 and FP16 use 16 bits. Route b keeps FP8 weights but uses 16-bit activations. Route b0 quantises both weights and activations to FP8.

**Unmodified** and **route off** mean the same patched study binary with the experimental route not selected. That build is `6d3568e31+study-fp8`: upstream 6d3568e31 plus the base diff and the first patches in `patches/llama.cpp/`. The two arms of a pair always share one build. The route b and GRAPH_OPT rows use patches 0001 to 0006 (`c2fe363ac`), and the BF16 rows add 0007 (`b6286b06c`). Patches 0008 to 0010 came later, and 0009 changes route b, so a build with all of them is not the build measured here. READ in the `build_sha` field of each run's `rows.jsonl`. The base diff already adds the RDNA 3 study's FP8 multiply. Neither term means upstream llama.cpp. READ in `patches/llama.cpp/README.md`.

The profiles are:

- **Stock** is LACT profile `Testing`. It has a 317 W cap, no core or voltage offset, and memory at 1258 MHz in the timed windows. The run rows record these settings in `runs/aispeed/20261207T113335Z-proof-stock/rows.jsonl`.
- **Overclock** is LACT profile `Default`. It has a 374 W cap, core offset +150 MHz, voltage offset -50 mV, and memory at 1408 MHz in the timed windows. The run rows record these settings in `runs/aispeed/20261207T124932Z-proof-oc/rows.jsonl`. These are the settings of 2026-12-07 and are historical. Later FP8 replay checks on this card produced wrong results with undervolted profiles: 0 wrong calls in 39,200 on stock, 5 in 13,720 at -50 mV and 5 in 23,716 at -40 mV. Other settings also differed between those runs, so this is an observation and not a proven cause (MEASURED in `build/ai-speed/RUN-SHEET.md`). The study then set the overclock profile to a 330 W cap, +150 MHz and 0 mV (READ in `scripts/study-llm.sh`). The published runner and rig expect the new values and refuse the older ones. Do not recreate the undervolt or switch the checks off to reproduce the overclock rows.

Every wall-clock result below names its profile. Medians and ratios are copied as printed from the comparison files. Prose values marked with "about" are rounded to three significant figures.

Labels follow the study convention. **MEASURED** names a run or result file. **READ** names source or documentation. **INFERRED** marks reasoning rather than a direct test.

For a new kernel, the approved bar is mean KL at most 0.000010 against the unmodified route's saved logits. The absolute perplexity difference against arm A must also be at most 0.003. The implementation is in `src/aispeed/src/compare.rs`. The limits are recorded in `build/ai-speed/RUN-SHEET.md`.

The rig refuses a speed ratio when quality fails. A ratio produced with `--speed-only` is **UNPROVEN**, not an accepted speedup. The rig also withholds a ratio when either arm has a max-to-min spread above 10 % of its median. READ in `src/aispeed/src/compare.rs` and `src/aispeed/src/types.rs`.

## llama.cpp route b

Patches 0004 to 0006 add `GGML_HIP_FP8_ROUTE=b`. This route multiplies FP8 weights by F16 activations on the RDNA 4 matrix units. The new kernel runs only when the switch selects it. READ in `patches/llama.cpp/README.md`.

All rows in this table are MEASURED in `build/ai-speed/results/speedonly-all.txt`. Each median uses three fresh process starts. Every ratio is UNPROVEN because these comparisons used `--speed-only` after the quality cells failed.

| Profile | Model | Test | Unmodified tokens/s | Route b tokens/s | B/A ratio |
|---|---|---|---:|---:|---:|
| Stock | 3B | Prompt 512 | 9,280.829 | 12,817.918 | 1.3811 |
| Stock | 3B | Prompt 2048, first run | 11,856.810 | 13,101.680 | 1.1050 |
| Stock | 3B | Prompt 2048, repeat | 11,755.425 | 12,960.610 | 1.1025 |
| Stock | 3B | Reply 128 | 145.233 | 145.227 | 1.0000 |
| Stock | 8B | Prompt 512 | 4,663.153 | 5,137.791 | 1.1018 |
| Stock | 8B | Prompt 2048, first run | 5,706.681 | 5,955.166 | 1.0435 |
| Stock | 8B | Prompt 2048, repeat | 5,704.018 | 5,959.239 | 1.0447 |
| Stock | 8B | Reply 128 | 72.123 | 72.137 | 1.0002 |
| Overclock | 3B | Prompt 512 | 9,769.824 | 13,569.520 | 1.3889 |
| Overclock | 3B | Reply 128 | 158.959 | 158.834 | 0.9992 |

The prompt gain is largest on the 3B at 512 tokens. It falls at 2048 tokens and on the 8B. Reply speed is unchanged within these runs. This is a prompt-route change, not an FP8 reply-speed improvement. MEASURED in `build/ai-speed/results/speedonly-all.txt`.

Neon's explanation is that the unmodified route pays a fixed cost to widen FP8 weights into a full 16-bit copy before every multiply. That cost weighs most on the small 3B prompt-512 case. Neon also infers that the larger 8B shapes favour the library's 16-bit multiply over the new kernel, which runs one wave per SIMD at 239 registers. INFERRED in `build/ai-speed/neon-results/NEON.md`. The register count is READ in `patches/llama.cpp/0005-feat-gfx12-WMMA-tile-for-the-FP8-W8A16-kernel-B-2.patch`.

Under the 317 W stock cap, route b's core-clock medians were about 2 % lower than arm A on 3B prompt 512 and about 4 % lower on prompt 2048. The stock ratios may therefore slightly understate the kernel's own gain. This is an INFERRED caveat from `runs/aispeed/20261207T113335Z-proof-stock/rows.jsonl` and `runs/aispeed/20261207T131235Z-extra-stock/rows.jsonl`. No clock-normalised ratios are reported.

The overclock route-b prompt starts had median power readings of 359, 364, and 367 W. The comparison also reports hotspot throttle warnings. MEASURED in `build/ai-speed/results/proof-oc-summary.txt` and `build/ai-speed/results/speedonly-all.txt`.

A `TEMP_HOTSPOT` warning does not show a hot chip. In stock `pp512-3b-B` start 0, the rig's `0x1000000000` status bit appeared during the first power spike at 0.92 to 1.08 s. Power peaked at 374 W while hotspot temperature rose from 52 to 68 C, below the 95 C stop limit. Which limiter this bit really reports is unknown. The steady limiter on stock prompt runs is the power cap, shown by PPT bits `0x1` and `0x4000`. MEASURED in `runs/aispeed/20261207T113335Z-proof-stock/watch/pp512-3b-B-s0-t0/samples.csv` and `runs/aispeed/20261207T113335Z-proof-stock/rows.jsonl`.

One overclock route-b reply start produced 147.234909 tokens/s. The other two produced 159.019852 and 158.834351 tokens/s. The slow start had a core-clock reading as low as 426 MHz. Its watch samples show a short stall, not a throttle. Just before 4.52 s, GPU busy was 100 % and power was 294 W. Between 4.52 and 4.78 s, GPU busy fell as low as 5 % and power fell as low as 47 W, with throttle status `0x0`. Both recovered within the same process. The cause is unknown. MEASURED in `build/ai-speed/results/proof-oc-summary.txt` and `runs/aispeed/20261207T124932Z-proof-oc/watch/tg128-3b-B-s2-t0/samples.csv`.

### Route b quality

The table compares route b with the unmodified route at matched `-ub 2048`, then shows two controls. The p99 column is the 99th percentile. "Same top" is the percentage of positions with an unchanged top token. All rows are stock MEASURED rows from `runs/aispeed/20261207T113335Z-proof-stock/rows.jsonl` and `runs/aispeed/20261207T131235Z-extra-stock/rows.jsonl`.

| Comparison | Model | Mean KL | p99 KL | Max KL | Same top |
|---|---|---:|---:|---:|---:|
| Route b vs unmodified, matched `-ub 2048` | 3B | 0.000014 | 0.000087 | 0.000249 | 99.853 % |
| Route b vs unmodified, matched `-ub 2048` | 8B | 0.000015 | 0.000086 | 0.000291 | 99.608 % |
| Unmodified `-ub 2048` vs its own `-ub 512` logits | 3B | 0.000014 | 0.000083 | 0.000524 | 99.902 % |
| Unmodified `-ub 2048` vs its own `-ub 512` logits | 8B | 0.000015 | 0.000085 | 0.000266 | 99.657 % |
| Same route and batch, repeatability | 3B | 0 | 0.000035 | 0.000058 | 100.000 % |
| Same route and batch, repeatability | 8B | 0 | 0.000036 | 0.000048 | 100.000 % |

Route b's KL is about the same size as the unmodified route's own batch-size change in every measure these rows hold. With matching `-ub 2048` base logits, arm A has mean KL 0. MEASURED in the same two `rows.jsonl` files.

At micro-batch 512, route b's absolute perplexity differences were 0.002785 for the 3B and 0.000101 for the 8B. At matched micro-batch 2048 they were 0.000168 and 0.000525. Every difference is inside 0.003. Every route-b mean KL value is above 0.000010, so the rig refuses all route-b speed ratios in a normal comparison. MEASURED in `build/ai-speed/results/recompare2-proof-stock.txt` and `build/ai-speed/results/extra-stock-compare.txt`.

Against the separate F32 reference, route b has mean KL 0.003693. The unmodified route has 0.003687. That comparison shows little added distance from F32, but it does not replace the approved comparison against the unmodified route. MEASURED in `patches/llama.cpp/README.md`.

**Owner decision (2026-12-07).** The lead recommended raising the new-kernel KL limit to 0.000020, which the measured route-b values would fit. The owner kept 0.000010, so route b is measured but not accepted, and its speed ratios stay UNPROVEN.

Neon proposes separate checks for kernels that change summation order: p99 KL below 0.000100, maximum KL below 0.001000, and same top token of at least 99.5 %. This is a proposal for the owner, not a current rule. READ in `build/ai-speed/neon-results/NEON.md`.

## llama.cpp route b0

Patches 0001 to 0003 add route b0. It sends FP8 weights and quantised FP8 activations through hipBLASLt. The activation scale is dynamic and per tensor. READ in `patches/llama.cpp/README.md`.

Route b0 gave NaN in 3 of 5 perplexity runs. Finite runs also drifted. The debugging limit was reached without a root cause. The patch is marked do-not-use and parked. MEASURED in `build/ai-speed/RUN-SHEET.md` and `patches/llama.cpp/README.md`.

An early non-rig stock check gave 3B prompt-512 speed of 9,628 tokens/s with the route off and 11,526 with b0, about 1.2 times. This is UNPROVEN and is not comparable with the accepted rig rows. MEASURED in the `05:05` stitch-and-test entry in `build/ai-speed/RUN-SHEET.md`.

A faster quantiser fragment was written and checked in isolation. It was not stitched into the route. READ in `build/ai-speed/RUN-SHEET.md`.

## llama.cpp B6 BF16 reply loads

Patch 0007 adds `GGML_HIP_BF16_VEC16=1`. The BF16 matrix-vector reply path then reads 16 bytes at a time on RDNA 4. READ in `patches/llama.cpp/README.md`.

The stock 3B BF16 reply median rose from 78.158 to 86.132 tokens/s. The ratio was 1.1020. Against switch-off saved logits, mean KL printed as 0.000000 and perplexity differed by 0.000230. The rig accepted this ratio. MEASURED in `build/ai-speed/results/recompare2-b6-stock.txt` and `runs/aispeed/20261207T123759Z-b6-stock/rows.jsonl`.

Passing the test does not mean identical output. In the same quality run the top token matched at 99.951 % of the tested positions (plus or minus 0.049) and the largest KL at one position was 0.000088. The switch-off arm against its own saved logits matched at 100 %. MEASURED in `runs/aispeed/20261207T123759Z-b6-stock/q-3b-B-s0-t0.log`.

The caveat is important. Both arms used `-ub 1` so the quality run and speed run took the same path. At the default `-ub 512`, prompt processing never reaches this kernel. B6 is therefore a proven reply-path change only. READ in `build/ai-speed/RUN-SHEET.md`.

## GGML_CUDA_GRAPH_OPT

`GGML_CUDA_GRAPH_OPT=1` needed no code change. At stock with `-ub 1`, 3B reply speed changed from 145.851 to 140.818 tokens/s, a ratio of 0.9655. The 8B changed from 72.229 to 70.783 tokens/s, a ratio of 0.9800. MEASURED in `build/ai-speed/results/extra-stock-compare.txt`.

Both quality cells passed with mean KL printed as 0.000000 and the same perplexity to six decimals. The option therefore matches on the reported quality measures in these cells and is proven slower. The logits were not compared bit for bit. Leave it off. MEASURED in `build/ai-speed/results/extra-stock-compare.txt`.

The medians imply 0.245 ms more time per 3B token and 0.283 ms more per 8B token. Dividing by 28 and 32 layers gives 8.75 and 8.84 microseconds per layer per token. Both round to about 8.8 microseconds. This constant per-layer cost indicates that the setting changed what ran. Arithmetic on MEASURED medians in `build/ai-speed/results/extra-stock-compare.txt`. The conclusion is INFERRED.

Neon infers that the cause is an extra stream fork and join inside the HIP graph. Neon also infers that `-ub 1` is not the cause because arm A at `-ub 1` was as fast as arm A at the default micro-batch size: 145.851 vs 145.233 tokens/s on the 3B and 72.229 vs 72.123 on the 8B. INFERRED in `build/ai-speed/neon-results/NEON.md`, using MEASURED rows in `build/ai-speed/results/extra-stock-compare.txt` and `build/ai-speed/results/speedonly-all.txt`.

## vLLM settings study

The stock 3B FP8 study compared the default engine with `VLLM_USE_AOT_COMPILE=0`. Both arms used `--gpu-util 0.65` and `--max-len 513`. Each speed median used three fresh engine starts. READ and MEASURED in `runs/aispeed/20261207T122128Z-vllm-levels/rows.jsonl`.

With AOT compile disabled, reply speed was 144.965 tokens/s against 145.164 for the default. The ratio was 0.9986. Prompt-512 speed was 21,598.047 against 21,575.031 tokens/s. The ratio was 1.0011. These are no-effect results, not speedups. MEASURED in `build/ai-speed/results/vllm-levels-compare.txt`.

Neon read the `init engine` log lines as about 6 s slower with AOT compile disabled, about 11 s against 5 s. The setting did not change steady speed. READ in `runs/aispeed/20261207T122128Z-vllm-levels/`. MEASURED in `build/ai-speed/results/vllm-levels-compare.txt`.

The slow and fast start levels seen in earlier rounds did not appear in these six starts. Three starts per arm are weak evidence that the levels are gone. MEASURED in `build/ai-speed/results/vllm-levels-compare.txt`. The earlier behaviour is described in `measurements/llm-runtimes.md`.

In the first, discarded attempt, `runs/aispeed/20261207T120427Z-vllm-levels`, both arms had one slow reply start that recovered within the same process. That run is invalid because `--max-len 512` could not hold a 512-token prompt plus an output token. This weakly supports Neon's inference that the slow level is not caused by `VLLM_USE_AOT_COMPILE=0`. There was only one slow start for each arm. MEASURED in that run's `rows.jsonl` and READ in its `vq-3b-A-s0-t0.log` and `vq-3b-B-s0-t0.log`. The conclusion is INFERRED.

vLLM FP8 quantises activations. Its quality rows are report-only, so the llama.cpp new-kernel bar does not apply. The two quality rows printed identical perplexity in `runs/aispeed/20261207T122128Z-vllm-levels/rows.jsonl`.

## PyTorch FP8 guarded stock check

The one-time stock check used PyTorch 2.15.0+rocm10.0 and the Red Hat 3B FP8 checkpoint. It ran each GEMM shape for 1 s and scored four text chunks. MEASURED in `build/ai-speed/results/fp8check-summary.txt`.

Six shape and type cases had zero differing repeated GEMM results and zero NaN cases. Two perplexity passes both printed 9.723354488355179. The run had no hang, thermal stop, guard loss, or GPU reset. Its maximum hotspot was 80 C. MEASURED in `build/ai-speed/results/fp8check-summary.txt` and `runs/aispeed/20261207T125935Z-fp8check/rows.jsonl`.

This shows short-run repeatability, not correctness against a reference. It says little about long FP8 loads. Earlier rounds had four hangs under PyTorch FP8 on the overclock profile. MEASURED in `build/ai-speed/results/fp8check-summary.txt` and `measurements/llm-runtimes.md`. The long-load test remains undone.

## Ollama replacement

`llama-server` runs behind a small local proxy at `127.0.0.1:11435`. The OpenAI-compatible API is under `/v1`. The default model in this round was the Llama 3.1 8B FP8 GGUF. READ in `build/ai-speed/app/HOWTO.md` and `scripts/llm-serve.sh`.

The launcher changed after this round: it now defaults to a Qwen4 model, and its Llama route uses `b3`, a later variant of route b. The comments in `scripts/llm-serve.sh` describe both.

The proxy loads the model on the first connection. It unloads the model after 10 idle minutes. It stops the model for Wine, Proton, gamescope, `.exe` processes, and study jobs holding the shared GPU lock. READ in `build/ai-speed/app/HOWTO.md` and `scripts/llm-serve.sh`.

The proxy listens only on loopback. It refuses cross-site browser requests before starting the model. Two reviews found and closed bypasses, including a fail-open path on malformed request heads. READ in `build/ai-speed/RUN-SHEET.md` and `src/ondemand-proxy/src/main.rs`.

In this round the launcher set `GGML_HIP_FP8_ROUTE=b`, which the owner's KL decision leaves not accepted. The owner chose to keep route b for the server anyway on 2026-12-07: on the 8B it saves about 10 to 15 ms per prompt, and the answer change is the near-tie level described above. The service is installed but disabled, and the unit has never been started (the smoke tests ran `scripts/llm-serve.sh` directly). Ollama remains untouched. READ in `scripts/llm-serve.sh` and `build/ai-speed/app/HOWTO.md`.

## The measurement rig

The `src/aispeed` rig runs speed jobs with three fresh starts per arm. It checks the stock or overclock settings (for the overclock today: 330 W, +150 MHz and 0 mV, not this round's 374 W and -50 mV) and samples memory clock, core clock, power, and throttle bits during the timed window. The run rows contain those records. READ in `src/aispeed/src/types.rs` and MEASURED in the listed `rows.jsonl` files.

A normal comparison requires matching settings and passing quality rows. It also refuses a ratio when either arm has more than 10 % spread. `--speed-only` can print the measured medians, but it marks them UNPROVEN. READ in `src/aispeed/src/compare.rs`.

The vLLM and PyTorch arms source the shell file `build/ai-speed/env-venv.sh` before they start, and refuse to run without it. `build/` is not in the repository, so create the file yourself. The study's copy keeps every cache and temporary folder inside `build/ai-speed/` and keeps the arms off the network. A working example, with your own checkout path:

```
AI=/path/to/checkout/build/ai-speed
export XDG_CACHE_HOME=$AI/cache/xdg VLLM_CACHE_ROOT=$AI/cache/vllm TRITON_CACHE_DIR=$AI/cache/triton HF_HOME=$AI/cache/hf TMPDIR=$AI/tmp
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1
```

Each arm also needs a virtual environment at `build/ai-speed/venv-vllm` or `build/ai-speed/venv-torch`, or the path given as `venv` in the plan. READ in `src/aispeed/src/adapter.rs`.

## Things we learned about the card and tools

- **Disk writes stalled the thermal guard.** Under heavy writeback, the 20 ms guard went 21.6 s without a hotspot sample. Moving its file writes to a separate thread fixed the reproduced stall. Keep disk-heavy work out of GPU jobs. MEASURED in `build/ai-speed/RUN-SHEET.md`.
- **ccache served stale GPU code.** A device-only edit reused an old kernel. Build HIP code with `CCACHE_DISABLE=1`. READ in `patches/llama.cpp/README.md` and `build/ai-speed/RUN-SHEET.md`.
- **The idle stock card reports `S: 0Mhz *`.** The guard first rejected this deep-sleep clock line. The parser was fixed before GPU work ran. MEASURED in `build/ai-speed/RUN-SHEET.md`.
- **KL mode recomputes base perplexity from rounded values.** The base file stores log probabilities as 16-bit integers, so the recomputed value carries rounding. Saved logits produced 10.507399 while the base run itself printed 10.511639. This explains the single-arm `basebuild` FAIL: perplexity was 0.004240 above the recomputed reference while KL was 0. The base build's output equals the work build with the route unset in this cell. Both printed 10.511639 and KL 0. The rig now compares arm B's perplexity with arm A's own row. READ in `build/ai-speed/src-work/tools/perplexity/perplexity.cpp:79` and `build/ai-speed/src-work/tools/perplexity/perplexity.cpp:172`. MEASURED in `runs/aispeed/20261207T113335Z-proof-stock/rows.jsonl` and `build/ai-speed/results/recompare2-proof-stock.txt`.
- **vLLM needs room above the prompt length.** A 512-token perplexity window needed `--max-len 513`. The corrected setting is recorded in `runs/aispeed/20261207T122128Z-vllm-levels/rows.jsonl` and `build/ai-speed/RUN-SHEET.md`.

## Not done

- B4a, the FP8 reply path using hardware conversion, was not built. Its expected gain was low. READ in `build/ai-speed/PLAN.md`.
- HIP graph capture was not tested together with the new routes.
- Route b0 needs another debugging round. It remains do-not-use.
- The PyTorch FP8 long-load test was not run.
- Route b's speed remains UNPROVEN under the 1e-5 bar the owner kept.
- No local patch was sent upstream. READ in `build/ai-speed/PLAN.md`.

## Files

Run folders, each with `rows.jsonl`, logs, metadata, and guard samples:

- `runs/aispeed/20261207T113335Z-proof-stock/`
- `runs/aispeed/20261207T124932Z-proof-oc/`
- `runs/aispeed/20261207T131235Z-extra-stock/`
- `runs/aispeed/20261207T123759Z-b6-stock/`
- `runs/aispeed/20261207T122128Z-vllm-levels/`
- `runs/aispeed/20261207T120427Z-vllm-levels/`. This discarded run had an invalid maximum-length setting.
- `runs/aispeed/20261207T125935Z-fp8check/`

Comparison and summary files:

- `build/ai-speed/results/speedonly-all.txt`
- `build/ai-speed/results/proof-oc-summary.txt`
- `build/ai-speed/results/recompare2-proof-stock.txt`
- `build/ai-speed/results/extra-stock-compare.txt`
- `build/ai-speed/results/recompare2-b6-stock.txt`
- `build/ai-speed/results/vllm-levels-compare.txt`
- `build/ai-speed/results/fp8check-summary.txt`

Source, setup, and history:

- `patches/llama.cpp/README.md`
- `build/ai-speed/src-work/tools/perplexity/perplexity.cpp`
- `build/ai-speed/neon-results/NEON.md`
- `build/ai-speed/RUN-SHEET.md`
- `build/ai-speed/PLAN.md`
- `build/ai-speed/app/HOWTO.md`
- `scripts/llm-serve.sh`
- `src/ondemand-proxy/`
- `src/aispeed/`
- `measurements/llm-runtimes.md`
