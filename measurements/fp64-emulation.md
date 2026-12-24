# FP64 emulation with INT8 matrix instructions

Date: 2026-12-06. Card: Radeon RX 9070 XT (gfx1201, RDNA 4), ROCm 10.1, wave32. Most earlier tables used the
overclocked `Default` profile; the later A/B runs used both `Default` and `Testing` as configured on 2026-12-06
(374 W cap; the older pages ran `Testing` at 317 W). A sustained GEMM-v1 loop measured 2.70 GHz in Follow-up 2.
Clocks were not fixed for every run, and the card state changed between sessions. Wall-clock times and speedups belong
to their named profile and session. MEASURED means observed on this card, READ means taken from a document or source
file, and INFERRED means reasoning from those observations.

## In short

- Sixteen-moduli FP64 emulation with the final GEMM v2g2 and recombine v2 takes 16.96 ms at `4096^3`, 9.10x the 154.4 ms that rocBLAS dgemm took in the same run. Two other runs of that session gave 8.98x (GEMM v1, 17.70 ms against 159.0 ms) and 9.45x (expert mode, 16.98 ms against 160.5 ms). MEASURED.
- On `Testing` as configured on 2026-12-06 (374 W cap), the pipeline takes 16.32-16.49 ms against 162.8-163.5 ms for that session's rocBLAS dgemm, or 9.9-10.0x. Sustained GEMM loops take the same time on both profiles; the 15-rep runs are 1.3-2.6 % slower on `Testing`. MEASURED.
- With GEMM v1 and recombine v2 at K = 256 and 1024, 16-moduli pipelines take 3.58 and 6.98 ms, or 2.9x and 6.0x rocBLAS's same-run 10.4 and 41.6 ms. Small-K gain is about 3x. MEASURED.
- The final GEMM-v2 pipeline takes 3.21 and 5.85 ms at K = 256 and 1024, or 3.33x and 7.17x rocBLAS's same-run 10.68 and 41.98 ms. MEASURED.
- With 14 moduli and GEMM v1, recombine v2 gives 3.1x, 7.1x and 8.9x rocBLAS at K = 256, 1024 and 4096. MEASURED.
- Recombine v2 cuts recombination from 5.4-7.3 ms to about 2 ms. GEMM v2 then reaches 234 INT8 TOPS at `4096^3`. MEASURED.
- Sixteen moduli beat rocBLAS accuracy on uniform, skew8 and skew24 inputs, but are worse on skew48. Fewer moduli lose accuracy quickly. MEASURED.
- FP32 emulation loses to rocBLAS sgemm at every tested point: 0.62-0.76x its speed at `4096^3` and 0.30-0.38x at K = 1024. MEASURED.
- LLVM's expert-scheduling flag leaves both GEMM versions within run-to-run noise. MEASURED.
- INT4 was not built. Its doubled matrix rate does not offset the paper's roughly threefold GEMM count, so it remains about 1.5x slower than INT8 in the matrix part. INFERRED.

## Sources

The method comes from Mazumder, Calotoiu and Hoefler, "FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You
Have", arXiv:2609.37693v1, ETH Zurich, 2026-09-29. READ. The synthesis notes say that the full text was read only in
part through a fetch helper. This page does not claim a fuller reading.

The implementation is [fp64emu.hip](../src/study/fp64emu/fp64emu.hip), with
[emu_host.h](../src/study/fp64emu/emu_host.h), [emu_split.h](../src/study/fp64emu/emu_split.h),
[emu_gemm.h](../src/study/fp64emu/emu_gemm.h), [emu_gemm2.h](../src/study/fp64emu/emu_gemm2.h),
[emu_recombine.h](../src/study/fp64emu/emu_recombine.h) and
[emu_recombine2.h](../src/study/fp64emu/emu_recombine2.h). The test plan is
[fp64emu_run_all.sh](../scripts/fp64emu_run_all.sh).

The numerical evidence is in the local `fp64emu` results notebook, the `int-emulation` synthesis notebook and the
`stock-oc` N14 and A/B notes. The run folders are `runs/fp64emu/`, with later passes in `v3` through `v7`, and
`runs/coissue-afk/observer/`. These local notes and runs are not published. Later follow-ups supersede earlier timings
where they cover the same configuration.

## 1. The method in plain words

FP64 means a 64-bit floating-point number. GEMM means general matrix multiplication. A wave matrix multiply-accumulate
(WMMA) instruction multiplies small matrices across a wave. The INT8 form accumulates exact 32-bit integer results.
The VALU is the vector arithmetic logic unit, and a VGPR is a vector general-purpose register. The Chinese remainder
theorem reconstructs an integer from its remainders modulo several pairwise-coprime numbers. Here `n` is the number
of moduli, not a matrix dimension.

The implementation follows the paper's Ozaki scheme II family. READ from the paper citation and the implementation.

1. Scale each row of A and each column of B by a power of two. The largest magnitude in each row or column sets the
   scale. Truncate the scaled values to integers with a budget of `b` bits.
2. For each modulus, replace each integer with a balanced residue, a signed representative near zero rather than a
   value from 0 to m - 1. It is small enough to fit INT8. The implementation uses pairwise-coprime moduli from 173
   through 256. READ from [emu_host.h](../src/study/fp64emu/emu_host.h).
3. Run one INT8 matrix multiplication per modulus. Each K = 16 instruction computes a `16x16` output tile contribution.
   The no-clamp form keeps the integer sum exact while the true sum fits 32 bits. Reduce each result back to a balanced
   INT8 residue. READ from [emu_gemm.h](../src/study/fp64emu/emu_gemm.h).
4. Recombine the per-modulus output residues with Garner's algorithm, which reconstructs the integer one mixed-radix
   digit at a time. Convert it to FP64 and undo the row and column scales. READ from
   [emu_recombine.h](../src/study/fp64emu/emu_recombine.h).

The bit budget falls as K grows and rises with more moduli. At n = 16, the results text gives b = 55 at K = 4096, and
the later truncation-bound table gives b = 56 at K = 512 and 1024. READ from those notes. INT128 recombination is valid
only through n = 16. The driver uses FP64 Horner recombination for n = 18 and 20. READ from the driver and headers.

The pre-run synthesis predicted that FP64 could gain because 16 INT8 GEMMs still offer much more integer matrix
throughput than native FP64 FMA. It also predicted that FP32 had no margin after splitting and recombination, and that
FP64 recombination could erase the FP64 gain near K = 1024. INFERRED predictions from synthesis sections 3 and 4, not
measurements. The later runs confirmed the FP32 warning and the recombination cost. MEASURED below.

## 2. Speed against rocBLAS dgemm

The speed tables use `M = N = 4096`, uniform inputs and 15 repetitions. Effective FP64 TFLOP/s is `2MNK / pipeline time`.
A pipeline timing places one event pair around split A, split B, all INT8 GEMMs and recombination. READ from the driver.

rocBLAS dgemm usually runs at 0.8-0.86 TFLOP/s on this card. One 4096-cubed run took 258 ms and 0.53 TFLOP/s,
against 155-170 ms in five other runs, a swing of up to 1.6x. MEASURED. Each speedup below uses its own run's rocBLAS
time rather than that outlier.

### Recombine v2 with GEMM v1

This table gives the complete same-session size and modulus-count comparison from Follow-up 4. All rows are MEASURED.
The n = 16 rows were later improved by GEMM v2; no n = 14 GEMM-v2 run is recorded.

| n | K | Pipeline, INT128 recombine | Effective FP64 TFLOP/s | rocBLAS dgemm | Speedup |
|---|---:|---:|---:|---:|---:|
| 14 | 256 | 3.51 ms | 2.45 | 11.0 ms | 3.1x |
| 14 | 1024 | 6.01 ms | 5.72 | 42.4 ms | 7.1x |
| 14 | 4096 | 17.61 ms | 7.80 | 157.4 ms | 8.9x |
| 16 | 256 | 3.58 ms | 2.40 | 10.4 ms | 2.9x |
| 16 | 1024 | 6.98 ms | 4.92 | 41.6 ms | 6.0x |
| 16 | 4096 | 19.36 ms | 7.10 | 157.1 ms | 8.1x |

An earlier `8192 x 8192 x 4096` run with n = 16 took 84.7 ms against 646.3 ms for rocBLAS, or 7.6x. That row used a
sum of per-phase times and one older configuration, not the final back-to-back pipeline. MEASURED; it is not directly
comparable with the final table.

### GEMM v2 with recombine v2

Follow-up 6 compared GEMM versions in one session with n = 16 and recombine v2. All cells are MEASURED. The pipeline
columns include both splits and INT128 recombination.

| K | GEMM v1 pipeline | GEMM v2g2 pipeline | GEMM v2g2 phase | GEMM v2g2 INT8 TOPS |
|---|---:|---:|---:|---:|
| 256 | 3.52 ms | 3.21 ms | 1.03 ms | 133 |
| 1024 | 6.06 ms | 5.85 ms | 2.58 ms | 213 |
| 4096 | 17.70 ms | 16.96 ms | 9.40 ms | 234 |

GEMM v2g2 is 4.7 %, 6.7 % and 7.9 % faster than v1 in the GEMM phase at these three K values. MEASURED. Each v2g2 run
also timed rocBLAS dgemm: 10.68, 41.98 and 154.44 ms at the three K values. The v2g2 pipeline is therefore 3.33x,
7.17x and 9.10x faster, each against its own run. At K = 4096 the v1 run paired 17.70 ms with 158.97 ms (8.98x), and
the expert-mode v2g2 run paired 16.98 ms with 160.50 ms (9.45x). MEASURED, ratios as the driver printed them.

GEMM v2g4 prefetches twice as many K tiles per burst but is no faster than v2g2 and uses 54 more VGPRs. The default is
therefore v2g2. MEASURED and READ from the driver default.

## 3. Where the time goes

At `4096^3`, n = 16, the recombine-v2 run with GEMM v1 gave this breakdown. MEASURED.

| Phase | Time |
|---|---:|
| Split A | 2.46 ms |
| Split B | 3.41 ms |
| INT8 GEMMs | 11.30 ms |
| Recombine v2, INT128 | 2.27 ms |
| Sum of phases | 19.44 ms |
| Back-to-back pipeline | 19.36 ms |

The first recombine used sequential Garner digit generation. Recombine v2 turns that work into dot products whose
intermediate digits are exact in FP32, fixes n at compile time and handles four output columns per thread. READ from
[emu_recombine2.h](../src/study/fp64emu/emu_recombine2.h). It reduces recombination time by 2.7-3.1x, from 5.4-7.3 ms
to about 2.0-2.3 ms per `4096^2` output. MEASURED. At K = 256, the n = 16 speedup changes from 1.2x with recombine v1
to 2.9x with v2 in that run. MEASURED. Accuracy results match v1 to every printed digit in the checks, although the
output arrays were not compared bit for bit. MEASURED and method limit.

GEMM v2 replaces vector pointer arithmetic with buffer loads, per-lane constant offsets and scalar uniform offsets.
It prefetches two or four K tiles into alternating register sets. READ from
[emu_gemm2.h](../src/study/fp64emu/emu_gemm2.h). The notes calculate a 354-TOPS peak at 2.70 GHz with 64 CUs assumed,
not queried. The clock came from the earlier GEMM-v1 session, while 234 TOPS came from the later GEMM-v2 session. The
resulting 66 % of peak is INFERRED across sessions, not a simultaneous measurement.

The residue-reduction epilogue has about 1,180 VALU instructions per wave. The trace also shows load waits and uneven
work across SIMDs. MEASURED counts and trace imbalance. Their shares of end-to-end loss are INFERRED. In the GEMM-v2
trace, 0 of 154,800 loads issued while the wave's own WMMAs were outstanding. The load-issue gap's 90th percentile fell
from 207 cycles in v1 to 86 in v2g2. MEASURED. The final one-SIMD trace ran faster than the whole kernel, so its 82.8 %
matrix-busy figure is not a card-wide rate.

## 4. Accuracy against rocBLAS

The main accuracy metric is `|C - Cref| / sum|A||B|`, against a CPU double-double reference. The tables express it in
`u = 2^-53`. "Skew8", "skew24" and "skew48" spread exponents inside rows of A and columns of B, then apply further
random power-of-two row or column scales. READ from [emu_host.h](../src/study/fp64emu/emu_host.h).

These n = 16 rows use INT128 recombination. Each maximum is over all output elements. The normalized errors are
MEASURED; conversion to u is arithmetic. The n = 16 INT128 median is about 0.01 u on uniform input and below 1 u on all four inputs. MEASURED.

| Input | Emu 512 | rocBLAS 512 | Emu 1024 | rocBLAS 1024 |
|---|---:|---:|---:|---:|
| uniform | 0.47 u | 4.1 u | 0.26 u | 4.9 u |
| skew8 | 0.54 u | 10.7 u | 0.37 u | 13.5 u |
| skew24 | 10.2 u | 26.4 u | 3.54 u | 31.3 u |
| skew48 | 378 u | 29.8 u | 64.3 u | 47.2 u |

Uniform, skew8 and skew24 favour emulation. On skew24, emulation's maximum error is 2.6x lower at 512 and 8.8x lower
at 1024. MEASURED table values and arithmetic. The source prose says "about equal" at skew24, but its own table gives
these ratios. Skew48 favours rocBLAS, especially in the 512 case. MEASURED. Per-row and per-column scaling uses the
largest element, so small elements in a wide-range row or column lose low bits. INFERRED from the implementation and
input pattern; the paper lists the same limitation. READ.

Heavy cancellation in a few elements is the proposed explanation for the large maxima. INFERRED. FP64 Horner
recombination is up to 4x worse than INT128 on skew8 in the tested n = 16 rows. MEASURED.

Three early runs exceeded a 4-ulp agreement rule between INT128 and FP64 recombination, with at most 5 elements in a
1024-square output. The later driver reports that agreement as information rather than a verdict rule, and the host
Garner check still passed for INT128. MEASURED. The FP64 recombine had the larger reference error in those same runs.
MEASURED. FP64 Horner rounding is the proposed cause. INFERRED.

Fewer moduli reduce both time and accuracy. At uniform inputs, n = 14 gives about 7-11 u, n = 12 gives roughly
2,000-3,000 u, and n = 8 gives about `10^8` u. MEASURED. The practical accuracy choice among the tested cases is
n = 16, with special caution for wide-range inputs. INFERRED.

The later checks added a truncation bound, finite and zero-product checks, host Garner checks and deliberate residue
breaks. Follow-up 3 passed 34 of 34 checks. Recombine v2 passed all 24 of its checks, and the GEMM-v2 normal and
expert combinations passed all 32 of theirs. Deliberate breaks reported `FAIL` and exit status 1 as intended.
MEASURED. Recombine v2 supports n = 12, 14 and 16; other n values fall back to v1. READ from the driver.

Since a later fix, non-finite reference or output values fail before error sorting. The accuracy-against-rocBLAS
bound applies only to n = 16, uniform input and K <= 4096. Other cases, including n != 16 and skew inputs, print
`INFO (no bound)` and a qualified `PASS (truncation bound only; no FP64-accuracy bound for this case)`. READ from
[fp64emu.hip](../src/study/fp64emu/fp64emu.hip).

## 5. FP32 emulation loses to native sgemm

These runs rounded A and B to FP32 once so rocBLAS, emulation and the reference saw the same inputs. They used GEMM
v2g2 and recombine v1. All speed cells are MEASURED.

| Size | rocBLAS sgemm | Emu n = 7 | Emu n = 8 | Emu n = 9 |
|---|---:|---:|---:|---:|
| `4096^3` | 7.59 ms, 18.1 TFLOP/s | 9.94 ms, 0.76x | 11.22 ms, 0.68x | 12.21 ms, 0.62x |
| `4096 x 4096 x 1024` | 1.49 ms, 23.0 TFLOP/s | 3.93 ms, 0.38x | 4.43 ms, 0.34x | 4.96 ms, 0.30x |

The ratio is sgemm time divided by emulation time, so every row is slower than sgemm. The INT8 GEMM phase alone is
1.4-1.75x faster at `4096^3`, but splitting and recombination add 5.0-6.3 ms. At K = 1024 the GEMM phase roughly ties
sgemm and the extra phases add 2.4-3.4 ms. MEASURED. This confirms the pre-run prediction that there was no end-to-end
margin. INFERRED conclusion from the measured rows.

Accuracy is not the main obstacle. At `1024^3`, n = 8 gives 0.17 u against sgemm's 5.41 u on uniform input, and
11.9 u against 24.5 u on skew24, where `u = 2^-24`. MEASURED. N = 7 is too coarse on skew24 at 263 u. MEASURED.
The FP32 split B and recombine v1 were not tuned for this use, so a different implementation could reduce the loss;
no such gain was measured.

## 6. Expert scheduling and the missing INT4 version

The LLVM flag `-mllvm -amdgpu-expert-scheduling-mode` lets the compiler use expert scheduling mode 2 and insert its
dependency waits. READ from the LLVM option and listings. All eight FP64 expert-build checks passed in Follow-up 5,
and all 32 normal/expert GEMM-v2 checks passed in Follow-up 6. MEASURED.

The flag did not speed up these kernels. At K = 4096, GEMM v1 took 11.40 ms normally and 11.55 ms with expert mode in
Follow-up 5. In the later same-session comparison, v1 took 10.14 and 10.20 ms, while v2g2 took 9.40 and 9.53 ms.
The v2g2 pipelines were 16.96 ms normally and 16.98 ms with expert mode. These differences are within run-to-run noise.
MEASURED. The expert trace's 75.6 % matrix-busy figure on one SIMD is not evidence of a faster kernel because the
untraced whole-kernel time was unchanged. MEASURED times and trace limit.

The listings place `va_vdst(0)` waits before load groups. READ. In the expert build, 0 of 153,000 loads issued while
the wave's own WMMAs were outstanding. The median gap after the latest WMMA completed was 74 cycles, against 72 in the
normal build. MEASURED. Register reuse requiring those waits and preserving the old load order is INFERRED. The next
untested step for this GEMM is a third fragment set without the `v_dual_mov` copies, from the local notes;
[matrix-vector-issue.md](matrix-vector-issue.md) measures register sets only in a synthetic loop.

No INT4 Ozaki-II implementation was built. The pre-run plan listed it as an open experiment. READ from synthesis
section 5. The paper's K = 2^14 count is about 50 INT4 GEMMs against 16 for INT8. READ from the paper summary. On this
card, the tested INT4 K = 32 instruction takes 8 cycles like INT8 K = 16, so it doubles arithmetic per instruction.
MEASURED in the matrix-form probe. Three times as many GEMMs at twice the rate leaves INT4 about 1.5x slower in the
matrix part. INFERRED. That predicted disadvantage is why INT4 remains a lower-value untested variant, not a measured
speed result.

## 7. Clock, power and the LACT profiles

The later A/B runs compared both LACT profiles. `Testing` here means the profile as configured on 2026-12-06 (374 W cap; the older pages ran `Testing` at 317 W). These settings are READ from the LACT configuration.

| Profile | GFX offset | Voltage offset | Memory request | Power cap |
|---|---:|---:|---:|---:|
| `Default` | +150 MHz | -50 mV | 1409 MHz | 374 W |
| `Testing` | 0 MHz | 0 mV | no offset | 374 W |

Two sustained rounds per profile measured the following times. `uclk` was 1258 MHz on `Testing` and 1408 on `Default`;
SoC clock was 1280 and 1371 MHz. All rows are MEASURED.

| Kernel | `Testing`: time, GFX MHz | `Default`: time, GFX MHz |
|---|---|---|
| FP64-emulation GEMM | 9.277, 9.326 ms at 2543, 2557 | 9.306, 9.295 ms at 2686, 2685 |
| rocBLAS sgemm | 8.178, 8.179 ms at 3095 | 8.006, 8.007 ms at 3161 |
| hipBLASLt FP8 | 0.4158, 0.4013 ms at 3087, 3053 | 0.3956, 0.3963 ms at 3146, 3145 |

In the steady part of the sustained loops (PPT0 throttling only, no TEMP_HOTSPOT), the emulation GEMM takes 9.30 ms on
both profiles although `Default` runs +5 % GFX, +12 % memory and +7 % SoC clock. The lower clock samples (down to
2.1 GHz, and 231 W) fall in the first 0.5 s, which carries hotspot throttling, so they do not show clock independence
by themselves. Within that range the GEMM does not follow core, memory or SoC clock. One-SIMD traces have the WMMA pipe 76-83 % busy.
MEASURED. rocBLAS sgemm instead takes 25.3 million cycles on both profiles and tracks GFX clock; hipBLASLt FP8 gains
about 3 % for a 2.5 % clock gain, within its 3.5 % round-to-round spread. MEASURED.

Two traces per profile, each covering one whole GEMM dispatch on one SIMD, show more `s_wait_loadcnt` stall at higher clock.
The two `Default` traces differ by 10 % in pipe busy, so only that direction is solid. MEASURED with this caveat. The
proposed cause is the L2/MALL feed rate for this load pattern, not the WMMA pipe or a simple L2-bandwidth ceiling.
INFERRED. A read microbenchmark reaches about 5 TB/s against the GEMM's 1.8 TB/s demand, but has a different access
pattern. MEASURED.

A follow-up isolated the feed. Aliasing the operand addresses, with the same work and workgroup count, cuts the GEMM
time by 12-15 %: the 536 MB footprint runs at 9.2 ms (239 TOPS), a 33 MB slice at 8.1 ms (271 TOPS), and a 4 MB
L2-resident set at 7.85 ms (280 TOPS). Tiles per load burst (1 to 8) and non-power-of-two strides change nothing.
In a whole-dispatch trace, four WGPs of shader engine 0 ran about 1,228 waves each and the other four 734-884, all
finishing together, so the slow WGPs are really slower; a smaller footprint evens them out. MEASURED. So the shared
L2/MALL/DRAM feed to some WGPs costs about 15 % (INFERRED). A grouped or swizzled workgroup order, so that concurrent
workgroups share operand tiles, is the change most likely to recover it; it has not been run yet.

The full FP64-recombine pipeline is slower on `Testing`; split and recombine following memory clock is the proposed
explanation, not an isolated test. INFERRED. Split B took 3.03 versus 2.87 ms and recombine 1.91 versus 1.86 ms on
`Testing` and `Default`; the sustained GEMM took 9.30 ms on both. The 15-rep GEMM phase was 1.3-2.6 % slower on
`Testing`. The pipeline took 16.32 and 16.49 ms on `Testing`, 1.6-2.8 % slower than 16.03 and 16.06 ms on `Default`.
rocBLAS dgemm took 162.8-163.5 ms. The `Testing` speedup is therefore 9.9-10.0x, against 10.2x on `Default`. MEASURED.

This is a different session from the earlier 16.96 ms pipeline and its 154.4 ms rocBLAS baseline, which gave 9.10x.
Quote each speedup with its own run rather than treating 9.0-10.0x as one measurement interval. MEASURED times;
the comparison is arithmetic.

## Method and how to rerun

The driver warms up for at least 0.5 s, then times rocBLAS alone, the emulation pipeline back to back and each phase
separately. Speed tables use medians over 15 repetitions. READ from
[fp64emu.hip](../src/study/fp64emu/fp64emu.hip). The runs did not flush or rotate buffers between repetitions. Host
padding was not timed. Accuracy uses fixed seeds and a CPU double-double reference.

Build from the repository root, with `ROCM_PATH` set to the ROCm folder (the exact flags of the timed builds were not
recorded):

```
hipcc -isystem "$ROCM_PATH/include" -O3 -std=c++17 --offload-arch=gfx1201 src/study/fp64emu/fp64emu.hip -lrocblas -o fp64emu
```

**Header note (added 2026-12-24).** The timed builds used Fedora's HIP 7.1.1 headers in `/usr/include/hip`, which
`hipcc` of ROCm 10.1.0 finds before its own. READ from the preprocessed source for the last build; INFERRED for the
earlier builds of that day, because the package was installed throughout. Rebuilding both ways changes only the four
16-moduli `emu_recombine2` kernels, which get 3 or 4 more instructions with the Fedora headers (639 against 635 in the
smallest). MEASURED on the compiled code, not on the card. The matrix step, both splits and recombine v1 are identical.
The timings stand for the binaries that ran. If every instruction costs the same, the difference is at most 0.1 % of the
16.96 ms pipeline. INFERRED. The `-isystem` flag above selects ROCm's own headers. The 2026-12-06 check compiled the
command without that flag; the command above compiled on 2026-12-24 with ROCm 10.2.0.

This writes `./fp64emu`. Place the binary at `build/fp64emu/fp64emu` before using the runner.

The runner gives each job the lock and a 900 s time limit. It has no automatic thermal stop and no free-memory check,
so watch the card's temperatures yourself while it runs. It exits with an error when the binary is missing, when a
check fails, or when the deliberate break is not caught.

Run the test plan with:

```
scripts/fp64emu_run_all.sh
```

The script reads optional `local.env`, then `ROCM_PATH` and `STUDY_GPU_LOCK`. It takes the lock for each job and writes
local logs under `runs/fp64emu/`. It checks n = 8, 12, 14 and 16 at 512 and 1024, runs a deliberate break, and sweeps
K = 256 through 4096 for n = 14 and 16. READ from [fp64emu_run_all.sh](../scripts/fp64emu_run_all.sh).

The script now runs the driver's defaults, GEMM v2g2 and recombine v2. It no longer reproduces the v1 tables. For the
original v1 configuration, pass `--gemm v1 --rec v1` to the binary. For the Follow-up 4 tables, use `--gemm v1` with
recombine v2. The tracked usage text now lists `--gemm v1|v2g2|v2g4`, `--sgemm`, `--rsrc-check` and `--loop-gemm L`
as well as the check, break, recombine and repetition options. READ from the driver.

Example direct commands after placing the binary are:

```
build/fp64emu/fp64emu 4096 4096 4096 16 uniform --reps 15
build/fp64emu/fp64emu 4096 4096 4096 16 uniform --reps 15 --gemm v1 --rec v1
build/fp64emu/fp64emu 4096 4096 4096 16 uniform --reps 15 --gemm v1
build/fp64emu/fp64emu 4096 4096 4096 16 uniform --reps 15 --gemm v2g4
build/fp64emu/fp64emu 1024 1024 1024 8 skew24 --sgemm --check --reps 3
```

Direct jobs need the same GPU lock as the script. Compare normal and expert builds only within one session because
the measured card state changed between sessions.

## Not measured

- No INT4 implementation, other GPU or multi-GPU run was tested. The exact L2/MALL feed limit is not isolated.
- Accuracy was tested on square sizes only, 512 and 1024. The speed sweeps covered `4096 x 4096 x K` for several K.
  K above 4096 and non-multiple-of-128 sizes were not run.
- N = 18 and 20 have one 512 uniform check each with FP64 recombination, not speed or broad input coverage.
- No end-to-end application used the emulation. Host padding, cache flushing and a production integration were not timed.
- The 2.70 GHz clock came from a sustained INT8 GEMM loop. It does not pin every earlier or later table to that clock.
- The one-SIMD traces do not establish card-wide busy fractions or the exact cost of dispatch imbalance.
- FP32 used untuned split B and recombine v1. Other FP32 implementations remain untested.
