# Matrix and vector work on one SIMD

Date: 2026-12-06. Card: Radeon RX 9070 XT (gfx1201, RDNA 4), ROCm 10.1, wave32. The probes used CU mode and the
LACT default overclock profile unless an item says otherwise. Times are shader-clock cycles. MEASURED means seen on
this card in a named run, READ means taken from a named document, and INFERRED means reasoning from observations.

A WMMA instruction computes a small matrix multiply-accumulate across a wave. The VALU is the vector arithmetic logic
unit. Here "VALU-class" includes WMMA, ordinary vector arithmetic, moves, compares and transcendental instructions.
VOPD is an encoding with two vector operations in one instruction. The SALU is the scalar arithmetic logic unit, and
LDS is the compute unit's local data share. The arbiter selects which wave can issue an instruction.

## In short

- A WMMA and another VALU-class instruction do not overlap on one SIMD. Budget their times as a sum. MEASURED.
- Another wave's SALU, LDS and global-load work runs at full rate beside an older WMMA chain. MEASURED.
- The SIMD still selects other waves during a WMMA. The vector-issue path, not the whole arbiter, is occupied. INFERRED.
- A trace starts with a nine-entry WMMA burst, then settles to one WMMA every 16 cycles for FP16 or 8 for FP8. MEASURED.
- An in-order queue of about eight entries fits the burst, but it is only a partial model. Free slots and short bursts do not guarantee admission. INFERRED.
- A wave's own vector loads and stores in scheduling mode 0 wait for its earlier WMMAs to finish. MEASURED.
- Expert scheduling mode 2 lets loads issue one cycle after the last WMMA issue, but leaves `VA_VDST`, `VM_VSRC` and load-overwrites-unread-reader hazards to software. MEASURED.
- Higher `s_setprio` priority beats age. Levels 1 and 3 behave the same in the tested pair, and neither reduces total matrix plus VALU time. MEASURED.
- Matrix and transcendental work on two SIMDs overlaps. An LDS handoff costs about 140 cycles, so the split needs more than about 16 FP16 WMMAs per handoff. MEASURED.
- The expert-mode flag changes compiled test loops by about -1 % to +5 %. A safe six-set hand-scheduled loop reaches about 16.8 cycles per WMMA against 24.6-25.1 in mode 0 at one wave per SIMD, and about 1.2 cycles (3.5 %) at two. MEASURED.
- AMD's large FP8 GEMM keeps the matrix pipe busy 91.2 % of the traced SIMD span. Its large FP16 GEMM reaches 63.2 % in the trace and about 86 % by an untraced-time estimate. MEASURED and INFERRED respectively.

## Sources

The probes are [coissue_pair.hip](../src/study/coissue_pair.hip), [coissue_more.hip](../src/study/coissue_more.hip),
[coissue_more2.hip](../src/study/coissue_more2.hip), [coissue_trans.hip](../src/study/coissue_trans.hip),
[hazard_mode2.hip](../src/study/hazard_mode2.hip) and [hazard_mode2b.hip](../src/study/hazard_mode2b.hip). Expert-mode tests use
[expert_gemm.hip](../src/study/expert_gemm.hip), [expert_gemm2.hip](../src/study/expert_gemm2.hip) and [war_load.hip](../src/study/war_load.hip).
Vendor checks use [vendor_pattern.hip](../src/study/vendor_pattern.hip), [war_store.hip](../src/study/war_store.hip),
[vendor_check.hip](../src/study/vendor_check.hip) and [simd_map.hip](../src/study/simd_map.hip). The trace reader is
[att_pair.py](../scripts/att_pair.py). Older measurements are in [matrix-timing.md](matrix-timing.md) and [leftovers-c-b.md](leftovers-c-b.md).

The numerical evidence comes from the local `coissue-afk`, `trace-old`, `vendor-trace`, `fp64emu` and `llama-expert`
notebooks and run folders. Those local notes and runs are not published. The main counter run is `pair-2`. Later notes
supersede earlier interpretations. Independent reviews checked the probes and traces without seeing the main conclusions.

## 1. What runs beside a WMMA chain

### Another wave on the same SIMD

The pair probe placed two running waves on one SIMD. Rank 0 is INFERRED to be the older wave. "Share" is the younger
wave's work inside the older matrix wave's region, divided by what it would complete there alone. The table is
MEASURED in `pair-2`, 30 pairs per row. Alone rates were FP16 16.02 cycles per WMMA, FP8 8.01, FMA 1.08 and
`v_exp_f32` 4.07.

| Younger wave's work | FP16 chain: share, matrix cycles per WMMA | FP8 chain: share, matrix cycles per WMMA |
|---|---|---|
| `v_fma_f32`, `v_nop`, `v_mov_b32` | 0.00, 16.07-16.13 | 0.00-0.01, 8.07-8.12 |
| `v_exp_f32` | 0.00, 16.11 | 0.01, 8.10 |
| `v_dual_fmac_f32` | 0.00, 16.13 | 0.01, 8.12 |
| `v_cmp_gt_f32` to VCC | 0.00, 16.13 | 0.01, 8.12 |
| `s_add_co_u32` | 1.00, 16.02 | 0.99, 8.01 |
| `ds_load_b32` | 1.00, 16.02 | 1.02, 8.01 |
| `global_load_b32` | 1.01, 16.03 | 1.03, 8.02 |

The same roles on the CU's other SIMD keep their alone rates. MEASURED positive control. Non-VALU progress rules out
an arbiter that stops selecting waves. An accepted VALU instruction still waits behind earlier WMMAs. INFERRED from
the table and the traces below.

No-matrix controls isolate the paths. Two VALU waves give the younger 0.08 of its rate, and two SALU waves give 0.06.
A SALU wave and a VALU wave each keep 1.00. An older FMA stream leaves a younger `v_exp_f32` stream 0.07. MEASURED.
Transcendental work therefore uses the same issue path as FMAs. INFERRED.

The alone run uses both SIMDs, so its LDS and global-load rates include CU-level sharing. The VOPD and compare streams
also have register dependences. READ from the independent review. These limits do not change the shares near 0 or 1.

### Instructions in the WMMA wave itself

A one-wave probe ran k chained FP16 WMMAs followed by one tail instruction. These issue times are MEASURED. The chain
finishes at about cycle 84 for k = 4 and 180 for k = 10.

| Tail instruction | Issue at k = 4 | Issue at k = 10 | Reading |
|---|---:|---:|---|
| `v_fma_f32` | 5 | 57 | Presented early, then executes behind the WMMAs |
| `s_add_co_u32` | 5 | 58 | Scalar issue continues |
| `s_load_b32` | 7 | 57 | Scalar memory issue continues |
| `ds_load_b32` | 84 | 180 | Waits for the chain in mode 0 |
| `ds_store_b32` | 84 | 180 | Waits for the chain in mode 0 |
| `ds_load_addtid_b32` | 84 | 180 | No VGPR address dependence explains the wait |
| `global_load_b32`, VGPR or SGPR base | 84 | 180 | Waits for the chain in mode 0 |
| `buffer_load_b32` | 84 | 179 | Waits for the chain in mode 0 |

The same-wave FMA result becomes readable 2 to 3 cycles after the chain result. MEASURED. A cycle-counter read is not
an issue timestamp: `s_getreg SHADER_CYCLES` waits for earlier vector work to drain. Counter tables measure completion;
issue order comes from the trace. MEASURED in all six tail variants.

## 2. The issue queue

AMD's Matrix Instruction Calculator marks every RDNA 4 matrix instruction `coexec: False`. READ. The RDNA 4 ISA guide
of 7 April 2025 has no co-execution statement. Its WMMA hazard table treats an independent VALU instruction as a filler
between dependent WMMAs. READ from sections 7.12 and 7.12.1. LLVM's gfx12 model gives WMMA the ordinary `HWVALU`
resource. It models a separate `HWXDL` resource and WMMA or transcendental co-execution hazards only for gfx1250,
gfx12.5 and CDNA, not gfx1200 or gfx1201. READ from `GFX12SpeedModel`, `GCNHazardRecognizer` and LLVM main at 481588b3.
There is no hidden co-execution mode to unlock on gfx1201. INFERRED from these documents and the measurements.

Advanced Thread Trace (ATT) records instruction timing. These traces used `rocprofv3 --att` and AMD's trace decoder
0.2.2. Reading `time` as presentation time and `issue = time + stall` is INFERRED. It yields exactly 16-cycle spacing
for steady FP16 and 8-cycle spacing for FP8. MEASURED cadence.

Six matrix forms have a nine-entry starting burst with one-cycle presentation spacing. The detailed ten-WMMA trace
shows eight entries with stall 0 and the ninth waiting about 17 cycles. The first notebook counted nine consecutive
entries; the later trace gives the more precise reading. MEASURED fields, INFERRED queue interpretation.

| Form | Cycles per WMMA | Starting burst | Most common steady gap |
|---|---:|---:|---:|
| FP16 `16x16x16` | 16.00 | 9 | 16 |
| BF16 `16x16x16` | 16.00 | 9 | 16 |
| sparse FP16 `16x16x32` | 16.00 | 9 | 16 |
| FP8 `16x16x16` | 8.00 | 9 | 8 |
| IU8 `16x16x16` | 8.00 | 9 | 8 |
| IU4 `16x16x32` | 8.00 | 9 | 8 |

The capacity counts instructions, not matrix cycles. INFERRED from equal bursts for 8-cycle and 16-cycle forms. About
eight in-order entries fit the burst and drain. This is a behavioral model, not a measured register count. At a chain's
end, seven FMAs leave 16 cycles apart while the queue drains, then resume one-cycle spacing. MEASURED.

Three tests limit the simple oldest-ready-wave model. An older `v_exp_f32` stream leaves three issue cycles in four,
and a younger FMA uses them, but a younger WMMA enters mainly at loop control. One `s_nop 0` after four FMAs is enough
to admit a WMMA. A burst smaller than eight WMMAs does not itself admit an FMA; pipe idle time matters instead.
MEASURED. A WMMA may require a cycle with no pending VALU instruction from an older, higher-priority wave. INFERRED.
The traces refute the earlier guesses that it needs several free slots, an empty queue or no transcendental in flight.

The follow-up notes list four contradictions to a strict queue reading: free slots under an exp stream do not admit a
WMMA, one idle cycle does, fewer than eight queued WMMAs gives no extra FMA share, and FMAs leak into an older
loop-free WMMA stream at 5-15 % of their rate. MEASURED. The surviving model is one head-of-line resource per SIMD,
filled mostly in age order and held 16 cycles by an FP16 WMMA, with stricter WMMA entry rules. INFERRED.

## 3. Wave order, priority and transcendental streams

The instruction `s_setprio` sets a wave's scheduling priority. Age and priority control order, not co-execution.
MEASURED. These rows are medians from two corrected runs with equal-length regions, shown as run 1 / run 2.

| Older wave | Younger wave | Older cycles per op | Younger cycles per op |
|---|---|---:|---:|
| FP16 WMMA | FMA | 16.10 / 16.11 | 2.24 / 2.24 |
| FP16 WMMA, priority 0 | FMA, `s_setprio 1` | 30.18 / 30.19 | 1.57 / 1.57 |
| FP16 WMMA, priority 0 | FMA, `s_setprio 3` | 30.37 / 30.37 | 1.57 / 1.57 |
| FMA | FP16 WMMA | 1.57 / 1.58 | 30.26 / 30.20 |
| FMA, `s_setprio 1` | FP16 WMMA | 1.57 / 1.57 | 30.18 / 30.18 |
| FP16 WMMA | FP16 WMMA | 16.59 / 16.59 | 32.10 / 32.10 |

A younger FMA at priority 1 or 3 takes the pipe from an older priority-0 matrix wave. Priority 1 and 3 behave the same
here. Two equal-priority matrix waves do not alternate per WMMA: the younger gets bursts of about six near the older
wave's loop control. MEASURED.

Beside an older FMA wave the younger FP16 matrix wave runs at 30.2-30.4 cycles per WMMA in every pair row and in the
looped row, once both regions have equal length; an earlier 20-cycle reading was an average diluted by a short FMA
region. Whether the rate depends on the FMA loop's length was not retested. MEASURED. The earlier 17.09-cycle rate beside an older scalar stream was loop-counter
starvation; a loop-free rerun gives 16.04. MEASURED.

Older `v_exp_f32`, `v_rcp_f32` and `v_sqrt_f32` streams admit younger FMAs into unused issue cycles but keep younger
WMMAs mostly at loop control. MEASURED. With exp older, the younger FMA runs at about 1.39 cycles per FMA, against 1.13
alone, while the exp stream keeps about 4.1 cycles per exp. MEASURED in the corrected counter runs.

## 4. A wave's own loads and expert scheduling mode

### The default-mode wait

In mode 0, a load after four chained WMMAs issues about 79 cycles after the last WMMA issue. Eight WMMAs give 139.
Four independent accumulators give 80 and 140. No WMMA is still running at the load. MEASURED. The same wait survives
distant registers, four or eight WMMAs, another wave on the SIMD, and flat, global, buffer or LDS load families. These
tests refute a dependent-chain, full-queue or register-overlap explanation. MEASURED.

A vendor-shaped `WMMA, load, WMMA, load` pattern gives 35 cycles after the preceding WMMA issue and 19 after it ends.
This matches the decode kernel's load placement, not its whole 49-cycle WMMA-to-WMMA step. MEASURED. Every delayed
load has trace stall 0 because it is presented late. The study's own INT8 GEMM
([src/study/fp64emu/emu_gemm2.h](../src/study/fp64emu/emu_gemm2.h)) has 0 of 153,000 loads early. In one FP16
`4096^3` vendor trace, loads follow WMMAs that stalled 14-15 cycles, then appear 1-2 cycles after that WMMA starts.
MEASURED. WGP mode, 256 VGPRs and barriers were not chased because the mode bit explains the difference.

### Expert scheduling mode

The large FP16 and FP8 hipBLASLt listings contain this write before the main loop and restore 0 after it. The decode
listing has no such write. READ from the static listings:

```
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2
```

Changing only this mode in the probe gives the following MEASURED results.

| Case, four WMMAs unless named | Mode | Load issue after last WMMA issue | WMMAs still running |
|---|---:|---:|---:|
| Chained or independent, LDS load | 0 | 79-80 | 0 |
| Chained or independent, LDS load | 2 | 1 | 1, maximum 4 |
| Chained, flat, buffer or global load | 2 | 1 | 4 |
| Eight chained WMMAs, LDS load | 2 | 1 | 2, maximum 8 |
| Mode 2, but mode 0 written around the load | 0 at load | 89 | 0 |

The mode at the load controls the behavior. Four chained WMMAs plus a load and wait fall from about 115 cycles in mode
0 to 64 in mode 2, while the WMMA chain keeps 16-cycle spacing. MEASURED. Mode 2 does not make matrix and VALU
arithmetic overlap. MEASURED in the fixed-work rebuilds. Mode 1's loop count was not honored, so its apparent equality
with mode 2 is unverified.

LLVM PR #169840 exposes the register. PR #170319 adds the `amdgpu-expert-scheduling-mode` attribute and
`-mllvm -amdgpu-expert-scheduling-mode` for GFX12 and later. The compiler sets mode 2 at entry and inserts dependency
waits. READ from those changes. ROCm 10.1's AMD clang accepts the flag. MEASURED. The April 2025 ISA guide does not
document expert scheduling mode. READ.

### What mode 2 leaves to software

The hazard probe checked 1,536,000 samples per cell, with idle and busy memory pipes. These rows are MEASURED.

| Producer, then consumer with no intervening wait | Mode 0 wrong | Mode 2 wrong, idle / busy |
|---|---:|---:|
| VALU result used as LDS load address | 0 | 100 / 94 % |
| VALU result used as global-load address | 0 | 100 / 96 % |
| Transcendental result used as LDS load address | 0 | 100 / 100 % |
| WMMA result used as LDS or global address | 0 | 100 / 100 % |
| WMMA result used as LDS or global store data | 0 | 100 / 100 % |
| LDS store's data register overwritten by VALU | 0 | 0 / 9.5 % |
| Global store's data register overwritten by VALU | 0 | 0 / 25 % |
| LDS load address register overwritten by VALU | 0 | 0 / 4 % |
| Global load address register overwritten by VALU | 0 | 0 / 2.5 % |

The first five rows are `VA_VDST`: vector memory reads a VGPR that VALU or WMMA still writes. The next four are
`VM_VSRC`: VALU overwrites a VGPR that vector memory has not finished reading. Those WAR rows are **not checked**; the
idle zeroes are timing, while the busy-pipe failures prove the missing check. Use `s_wait_alu depctr_va_vdst` and
`depctr_vm_vsrc`. MEASURED behavior; software must place the waits.

A first probe found many other non-load dependences correct in mode 2 (DPP, `v_permlane16_b32`, `v_readlane_b32`,
VALU into SGPR and SALU, VCC into `v_cndmask` and branches, `v_cmpx` into later VALU and global stores), but its
design could not tell a hardware check from a consumer that simply issued late, so those rows are unverified. A
stricter probe (consumer right after a slowed producer, mode-0 golden values, a negative control per test) confirms
only these: `v_readfirstlane` into buffer descriptors and global `saddr`, and `v_exp_f32` into WMMA A or C, are
checked in mode 2. MEASURED. It also adds:

| Producer, then immediate consumer | Mode 0 wrong | Mode 2 wrong |
|---|---:|---:|
| WMMA D used as the next WMMA's A operand | 73-98 % | 73-98 % |
| WMMA D used as the next WMMA's C operand | 0 | 0 |

D consumed as A needs a wait or spacing in **every** mode. D fed back as C needs no wait in either mode, but these tests
cannot separate a hardware check from pipeline spacing. MEASURED; mechanism unresolved.

Load results are software's job in both modes when a VALU or WMMA reads them and when a later load overwrites another
load result in a write-after-write dependence. Use `s_wait_loadcnt` or `s_wait_dscnt`. Without the required wait,
75-100 % of samples were wrong. MEASURED.

A third mode-2-only hazard is a load destination overwriting a register that an earlier WMMA or VALU has not read yet.
Let D be the number of the wave's later WMMAs before the load. At one test wave per SIMD, hot global loads were clean
from D = 3 and FP16 LDS loads from D = 6; cold far-page loads showed no corruption. `va_vdst(0)` worked, and exact
`va_vdst(D)` worked in the stated tests, but D+1 is not generally safe. Fixed `s_nop` delays failed. MEASURED. This is
a race between load return and reader scheduling, not an eight-entry queue-depth rule. INFERRED from the windows and
traces.

FMA, exp and VOPD rates change by at most 0.03 cycles per operation in mode 2. `s_delay_alu` adds the same 0.4-0.5
cycles per operation in both modes. MEASURED. Whether it changes scheduling in mode 2 is not shown.

### What expert mode is worth in kernels

The compiled [expert_gemm.hip](../src/study/expert_gemm.hip) loop tried S = 2 to 4 rotating register sets, early and
late source placement, and one or two waves per SIMD. It runs at 41-72 cycles per WMMA, against per-wave ideals of 16
at one wave per SIMD and 32 at two. Expert mode changes the result by about -1 % to +5 %: four sets are about 1 %
faster, while three sets at two waves per SIMD are about 5 % slower. Early and late placement match because the
compiler groups each iteration's loads behind one `s_wait_loadcnt` before the WMMAs. Only the expert build adds
`depctr_va_vdst(0)` before the load group. In the S = 3 trace, loads issue after the WMMAs drain, 85 cycles after the
last WMMA in the base build and 88 in the expert build. MEASURED.

The replacement hand-scheduled probe checks every wave of every launch: 960 at one wave per SIMD and 1,920 at two.
Unsafe S4 PD3 early is wrong in 1,920 of 1,920 waves at two waves per SIMD; distance-safe and guarded variants have
zero failures. MEASURED. With S = 6 and enough load distance, mode 2 gets about 16.8-16.9 cycles per WMMA against
24.6-25.1 in mode 0 at one wave per SIMD, roughly 32 % faster. At two waves per SIMD there is no meaningful gain:
safe mode-2 code is about 32.7 and mode 0 about 33.9 against an ideal of 32, so the matrix pipe is nearly saturated.
MEASURED. Distance, not omitted protection, makes the fast loop safe.

The fp64emu GEMM agrees. Follow-up 5 passes all eight correctness checks but is no faster. Follow-up 6 finds expert
mode within noise for both GEMM versions. At K = 4096, normal and expert times are 10.14 and 10.20 ms for version 1,
and 9.40 and 9.53 ms for version 2g2. Run-to-run noise is about 1 %. MEASURED. The flag alone did not speed up these
compiled kernels.

A llama.cpp HIP build gave the same overall answer. The flag reached all WMMA kernels; MUL_MAT passed 2,688 of 2,688
tests and MUL_MAT_ID 1,040 of 1,040 in both builds. Across 279 performance cases, the median expert/base time ratio
was 1.005. FP16, BF16 and FP8 WMMA shapes were flat (median 1.000-1.008), but quantised prompt-size cases were
1.5-2.8 % slower (q2_K 9.2 %), and 53 of 279 cases were more than 2 % slower. No WMMA kernel was traced, so why the
flag gains nothing there is INFERRED. Passing tests are evidence, not proof, of correctness. The load-bound, non-WMMA `mul_mat_vec_q` q8_0 case at m = 16384 gained
up to 10 %, while q6_K lost up to 13 %. MEASURED. Earlier load issue versus added dependency waits explains the movers.
INFERRED from traces. End-to-end `llama-bench` was not run.

## 5. Arrangements for mixed work

The fixed-work probe ran 64 FP16 WMMAs plus 256 `v_exp_f32`, or 1,024 FMAs per SIMD. Alone totals were 1,056 cycles
for matrix work and about 1,057 for either vector stream. The sum is about 2,114. All rows here are MEASURED in the
original mixed-work run.

| Arrangement | 256 exps | 1,024 FMAs |
|---|---:|---:|
| One wave, interleaved blocks | 2,155 | 2,275 |
| One wave, all WMMAs then all VALU | 2,103 | 2,106 |
| Two waves, matrix older | 2,088 | 2,094 |
| Two waves, VALU older | 2,089 | 2,088 |
| Four waves, tested age and priority orders | 2,102-2,104 | 2,109-2,125 |
| First four arrangements with four independent accumulators | 2,162 / 2,103 / 2,086 / 2,088 | Not run |

No arrangement approaches the 1,058-cycle full-overlap target. The 26-cycle saving in the best row comes from counting
drain overhead twice in the alone-time sum. INFERRED from the trace and accounting. Expert mode changes these totals
by at most 7 cycles in the later rebuild. MEASURED.

A second probe put matrix work on SIMD 0 and exp work on SIMD 1, with an optional LDS tile and flag handoff. MEASURED.

| Arrangement | Total cycles |
|---|---:|
| Same SIMD, no handoff | 2,087 |
| Two SIMDs, no handoff | 1,058 |
| Two SIMDs, handoff every 8 WMMAs | 2,399 |
| Two SIMDs, handoff every 16 WMMAs | 2,081 |
| Same SIMD, handoff every 8 WMMAs | 3,195 with matrix older; 3,113 with exp older |
| Same SIMD, handoff every 16 WMMAs | 2,777 |

Each cross-SIMD handoff adds about 140 cycles to the matrix wave. MEASURED. After each block, the tile stores wait
about 20 cycles for the chain to drain. The tile and flag have two LDS waits of about 31 cycles each, the flag store
is ordered behind them, and the matrix pipe idles during the handoff. This breakdown is INFERRED. Same-SIMD handoffs
are worse because the spin loop and tile reads are vector work behind the queue. The exp wave ends 100-215 cycles
after the matrix wave. MEASURED.

At one handoff per 16 WMMAs the split is level with plain same-SIMD work. It wins only above about 16 WMMAs per handoff
in these tests. MEASURED arithmetic. The unmodified handoff probe hangs in mode 2, and added `depctr_va_vdst(0)` waits
make it run with totals close to mode 0. MEASURED. Stale WMMA and flag data causing the hang is INFERRED. A result
store must wait for its WMMA in either mode, so expert mode does not remove this cost. INFERRED from the matching totals.

## 6. AMD's own GEMM kernels

The vendor study traced one dispatch on CU 1, SIMD 0 of SE 0 for four hipBLASLt kernels. These per-SIMD figures are
MEASURED. Busy fraction is WMMA count times 8 or 16, divided by SIMD span.

| Kernel | Live waves | WMMAs / SIMD span | Matrix pipe busy |
|---|---:|---:|---:|
| FP8 `4096^3` | 5 | 131,072 / 1,149,853 | 91.2 % |
| FP16 `4096^3` | 4 | 139,264 / 3,524,740 | 63.2 % in traced dispatch |
| FP8 `4096x16x4096` | 2 | 2,048 / 41,277 | 39.7 % |
| FP16 `4096x16x4096` | 2 | 512 / 51,600 | 15.9 % |

Untraced dispatch times were 435-445 us and about 310 TFLOPS for large FP8, and 934-1,243 us and 110-147 TFLOPS for
large FP16. MEASURED. Scaling the traced FP16 matrix cycles by the fastest untraced time gives about 86 % busy.
INFERRED. Epilogues contain 25,216 FP8 and 35,564 FP16 VALU instructions per SIMD, about 2.4 % and 1.1 % of their
spans. The large FP8 main loop has no VALU instructions. MEASURED.

In the large kernels, 96 % of FP8 and 93 % of FP16 LDS loads issue before the wave's previous WMMA finishes. Their
mean memory-instruction stalls are 0.0-0.2 cycles. MEASURED. The large-kernel listings set expert mode, and the probe
shows that this mode removes the load wait. READ and MEASURED respectively. Independent accumulators do not remove it.
The FP16 decode listing has no mode write. READ. Its next LDS load issues 35 cycles after a WMMA starts and 19 after
it ends, and the next WMMA starts 49 cycles after the previous one. MEASURED.

The large FP16 loop refills A-fragment registers four WMMAs after their last reader, with no dependency wait. READ.
A replay of that pattern corrupts without stalls at D = 0 to 5 and is clean from D = 6. MEASURED. The vendor trace has
a median 288-cycle and minimum 100-cycle reader-to-load gap. The loop has at least two waves per SIMD, where the replay
needs about six 16-cycle stall units in addition to the four WMMAs. MEASURED. The minimum traced gap (100 cycles) is
below that margin, and traced runs are slower than untraced ones, so the untraced margin may be smaller. The FP16
kernel is therefore correct by its observed stall margin, not an enforced dependency. INFERRED. The FP8 replay is
clean from D = 4 but 28 % wrong at D = 3 with four waves per SIMD, so FP8 sits one WMMA above the cliff; that its
margin is instruction distance is INFERRED from the replay. Staging loads that refill registers a `ds_store` has just
read are also unchecked in mode 2: a hot load corrupts the stored data at D = 0-1 and is clean from D = 2
([war_store.hip](../src/study/war_store.hip)). MEASURED. The vendor staging loads are thought safe only because they
fetch from far memory with long latency. INFERRED. Random exact-input checks over 20 runs of 13 shapes found no differing sampled outputs,
and a negative control detected a deliberate error. MEASURED. Kernel selection for the smaller shapes was not confirmed.

At most 2-3 % of the large FP8 span comes from VALU work that cannot hide. INFERRED upper bound. Two FP16 `v_xor_b32`
address toggles per K-block have 155,000 stall wave-cycles, at most 4.4 % of the SIMD span. MEASURED stalls, INFERRED
upper bound. Per-wave stall sums give 1.31 million cycles to `s_wait_loadcnt`, ranking global-load waits above the
other FP16 stalls. MEASURED. The separate gap-based shares over-count and are used only for ranking. In FP16 decode,
global-load waiting is about 1,600 cycles per K-block and 63 % of wave time, larger than the roughly 530-cycle ordering
loss. MEASURED. Moving loads to separate waves is not supported for large FP8 because its loads already have stall 0
and an LDS handoff costs about 140 cycles. INFERRED from both studies.

## 7. What this means for RDNA 4 kernels

All items here are INFERRED. Not every suggested change was built and timed.

- Add matrix and VALU cycles per SIMD. More accumulators, waves, priority or expert mode do not make them overlap.
- Use scalar address arithmetic where possible. Use another wave for independent loads only when data exchange is cheap.
- Issue next-tile loads before a mode-0 WMMA burst. In expert mode, keep all required dependency and memory-count waits.
- Protect unread WMMA and VALU sources with a dependency wait or a distance shown safe for that load and reader. The
  tested six-set loop gains about 32 % this way at one wave per SIMD, and about 3.5 % at two.
- Give `s_setprio` to the work whose result is needed first, not to reduce total work.
- Split matrix and softmax streams across SIMDs only above the measured handoff break-even for a similar kernel shape.
- Replace VALU LDS address toggles with unrolling and immediate offsets where possible. The vendor bound is not a promised gain.
- Reduce epilogue VALU instructions, such as alpha = 1 multiplies and beta = 0 adds.
- READ: LLVM's gfx12 cost model gives WMMA one issue cycle. MEASURED: FP16 occupies the matrix path for 16 cycles and
  FP8 for 8. No end-to-end slowdown from that mismatch was measured.

## Method

The pair and follow-up probes used a 1,024-thread CU-mode group to control placement. Counter rows are medians over 15
launches and two SIMDs unless stated. Traces cover CU 1, SIMD 0. Final counter probes printed `VERDICT PASS`, and their
deliberate breaks printed `FAIL`. MEASURED. A placement probe shows that a block's waves alternate between the CU's two
SIMDs: two or four waves per block mean one or two waves per SIMD. MEASURED.

Looped transcendental-probe regions pay about 3,000 cycles of cold instruction fetch. The corrected pair tables compare
equal regions of about 60,000-65,000 cycles; earlier n = 4 calibration diluted fast regions and those per-op values are
superseded. Steady trace windows start after 6,000 cycles. Loop-free bodies are 8 or 16 KiB and still show code-layout
effects. MEASURED. The old trace decoder sometimes puts about 5 % of matrix instructions into one-cycle bursts. Only
cadences repeated across waves and repetitions were used. Repetition 0 was cold; quoted old-trace results use
repetitions 1 and 2. READ from the trace-old method notes.

## How to rerun

Each probe is one file in `src/study/`; the generated ones (war_load, expert_gemm2, vendor_pattern, war_store,
hazard_mode2b) come from the generators in `scripts/coissue-gen/`, whose headers give their command lines. Build any of
them from the repository root (checked to compile on 2026-12-06):

```
hipcc -O3 -std=c++17 --offload-arch=gfx1201 -DHARNESS_ARCH='"gfx1201"' src/study/<probe>.hip -o <probe>
```

`vendor_check.hip` links hipBLASLt; its header has its own build line. Probes in this page: coissue_pair, coissue_more,
coissue_more2, coissue_trans, hazard_mode2, hazard_mode2b, simd_map, expert_gemm (superseded for correctness by
expert_gemm2), expert_gemm2, war_load, war_store, vendor_pattern and vendor_check. Run them under the shared GPU lock.
Choose new output folders, because trace tools replace their outputs.

Summarize a pair capture with [att_pair.py](../scripts/att_pair.py). The ATT command has this generalized form.

- `STUDY_GPU_LOCK` is the path of a lock file shared by GPU jobs.
- `ROCM` is the ROCm install prefix.
- `ATT_DECODER` is the folder containing the rocprof trace decoder library.

```
python3 -I scripts/att_pair.py <rocprofv3-output-directory>
HIP_VISIBLE_DEVICES=0 timeout 600 flock -w 7200 "$STUDY_GPU_LOCK" \
  nice -n 5 "$ROCM/bin/rocprofv3" \
  --att --att-library-path "$ATT_DECODER" \
  --att-target-cu 1 --att-simd-select 0 --att-buffer-size 0x10000000 \
  -d <output-directory> -o out -- build/coissue/coissue_pair --one wmma_f16 v_fma_f32 4
```

For a compiled expert-mode build, add `-mllvm -amdgpu-expert-scheduling-mode`. Compare correctness and performance
with a mode-0 build. An idle-pipe test can pass while a busy-pipe run corrupts data. MEASURED.

## Not measured

- The physical queue and exact admission rule are not visible. About eight entries is INFERRED.
- The late FMA bursts in the loop-free older-WMMA trace are unexplained. Instruction fetch is an INFERRED candidate.
- Transcendental admission tests used FP16, not FP8. SIMD 1 was not traced.
- Mode 1's loop count was not honored, so equality with mode 2 is unverified. `s_delay_alu` behavior in mode 2 remains open.
- The load-overwrite rule covers the tested b128 loads, readers and placements. Three waves per SIMD, other widths and readers, and compiler proof of distance remain open.
- The LDS handoff probe did not check transferred tile values, several matrix waves, double-buffered accumulators or more than one exp wave.
- The vendor study traced one dispatch and one SIMD per kernel. Its suggested kernel edits were not applied and measured.
- The FP16 vendor margin was not tested with artificially shortened stalls. Kernel selection for smaller correctness shapes was not confirmed.
- Vendor gap-based idle attribution over-counts overlapping wave stalls. Busy fractions use instruction counts, and stall-based losses are upper bounds.
- End-to-end llama.cpp tokens/s and MUL_MAT_ID performance were not measured.
