# Round 14 A1: memory-side cache (MALL) under the automatic memory clock, preregistered expectations

Drafted: 2026-12-01 23:43 PST (committed then; the time first written here, 2026-12-02 00:15, was wrong), BEFORE any A1 run. Card: RX 9070 XT (gfx1201), ROCm 10.1 `hipcc`, unpinned (`auto`).
Labels: MEASURED (cited), READ (source or sysfs), INFERRED (prediction before running).

## State read before drafting (READ, sysfs; time not recorded, before the 23:43 draft. "2026-12-02 00:12" first written here was wrong)
`pp_dpm_mclk` lists 96, 456, 772, 875, 1124 and 1258 MHz with 96 current at the idle desktop; no 1408 level, so the
memory overclock is probably not applied (it took effect only after the displays blanked before, `scheduling-and-clocks.md`
item 5a). `power_dpm_force_performance_level` = `auto`. The slot records both again at its start and end.

## Known
- Pinned 456, 875 and 1124 MHz gave random-walk latency in 32 MiB (MALL) of 345.07, 260.44 and 226.88 ns, and in 1 GiB
  (GDDR6) 384.04, 289.10 and 251.32 ns, at a core clock of about 3.23 GHz. L0 stayed at 80.6 cycles (MEASURED,
  `kimi-followups.md` Part A).
- A latency chase does not raise the memory clock by itself (MEASURED, `round9.md` item E "What is open"). Round 9's
  points were too short for the sampler; this run fixes that with a minimum point length of 3 s.
- Under `auto`, cache-resident Vulkan and compute cells sat at 96 MHz on most samples (MEASURED, `round13-ffx-suite.md`
  summary item 4; `round11.md` item 5).
- Not measured anywhere: MALL latency or bandwidth with the memory clock at 96 MHz, and which load moves it off 96.

## Method (A1-p1 ladder, A1-p2 gap)
Existing binaries, unchanged: `r9_lat lat <KiB> <trials> random 3000` (a one-wave random chase, with the pointer check
and the uclk readings before and after), `r9_bw <KiB>` (whole-card read bandwidth), and `r9_sampler` at a 10 ms period
(gpu_metrics `current_uclk` and `current_gfxclk`, hotspot). Beside them, a reader of `pp_dpm_mclk` at 50 ms records the
second clock field. Each point is labelled by the Round 9 rule: clean only if its uclk before and after agree and at least
90 % of the sampler rows inside its window (3 or more rows) read that clock. Otherwise the point is too short, its
endpoints differ, or it is mixed, and it is reported apart. Rungs, 3 repeats each, in ABBA order:
- R0: idle, displays on, 3 s (sampler only).
- R1: chase in 1 MiB (L2). R2: chase in 32 MiB (MALL). R4c: chase in 1 GiB (GDDR6).
- R3: `r9_bw` in 32 MiB (MALL bandwidth). R4: `r9_bw` in 1 GiB (GDDR6 bandwidth).
- A1-p2: the 32 MiB chase started after an idle gap of 0, 1, 5, 20, 100 and 500 ms (`r9_lat cold`, one trial each).
The thermal guard (`src/round14/thermal_guard`) watches every job at 95 C hotspot / 100 C memory.

## Expectations (INFERRED)
- E1: R1, R2 and R3 stay at 96 or 456 MHz on at least 90 % of their samples and never reach 1124 MHz or more.
- E2: R4 reaches 1124 MHz or more within 50 ms of the load start (MEASURED precedent: 10 to 30 ms).
- E3: R2 points clean at 96 MHz read above 345.1 ns (the 456 MHz pin). No number is predicted. A fit of latency against
  1/clock through the three pinned points is poor, since it predicts a 20 ns step from 875 to 1124 MHz where 33.6 ns was
  measured, so no extrapolation to 96 MHz is trusted.
- E4: R1 (L2) latency in core cycles is the same, within 3 %, at every memory-clock label it gets (L2 is in the core
  clock domain, as L0 was flat in Part A).
- E5 (A1-p2): chases after gaps of 100 ms or more read higher than warm ones (gap 0). The difference tracks the uclk
  reading at the start of the chase.

## Contradiction
- R3 pulls the memory clock to 875 MHz or more, which would make MALL traffic count as demand.
- R2 at a clean 96 MHz reads 260 ns or less, which would mean MALL is not in this clock domain or 96 is not the clock
  that matters.
- R1 cycles move with the memory clock.

## Check, break, control
- Check: `pointer=ok` on every chase row, and a bandwidth row's bytes match its loop count. A failed check means the
  point is not used.
- Break 1: a 128 MiB chase labelled as the 32 MiB cell must fail its footprint check. Its latency must also move toward
  the GDDR6 value.
- Break 2: the analysis run with a sampler file shifted by 2 s must change point labels. This shows the labelling reads
  the window it claims.
- Control: R4 shows the sampler sees the clock move, and R1 shows a level that should not move with it.
- If the guard stops a job, the slot ends and the stopped job's points are not used.

## Amendment 1 (2026-12-02 00:09 PST, committed before any A1 run; from review round 1)
- A1-p2 cannot test short gaps. `r9_lat cold` starts a new HIP process, copies the 32 MiB chase buffer, cools down and
  runs a 262,144-step warm-up in the same launch before the timed chase (READ, `src/round9/r9_lat.hip`). The card is
  therefore never idle for the nominal gap: setup alone is longer than the 0 to 20 ms gaps, and the warm-up touches
  the same memory just before the timed part. The P2 rows still run (they cost seconds), but E5 is NOT INTERPRETED in
  this slot and the gap labels are nominal. A real gap test needs an in-process idle wait after the warm-up.
- E1 and the first contradiction overlap: R3 at 875 MHz but under 1124 MHz meets E1's wording and the contradiction
  at once. The contradiction wins: such a run is reported as "R3 pulls the clock up", not as an E1 pass. (The analysis
  already prints both lines, E1 and C1.)

## Amendment 2: follow-up F (2026-12-02 11:35 PST, before any follow-up F run)
Why: the first A1 run read about 455 cycles for the 32 MiB chase at a clean 96 MHz, against Part A's 1110.9 cycles
pinned at 456 MHz and 752.8 cycles in Part A's own unpinned row (contradiction C2, `round14-a1-ladder.md`). The two
invocations differ in more than the memory clock. Owner's word (2026-12-02): run Part A's exact command and the
single-size command back to back, unpinned.
- Method: `a1_ladder run --plan b2b --repeats 3`, one slot, unpinned (`auto`), the same `r9_sampler` (10 ms), thermal
  guard and labelling rule as the ladder. Six jobs in ABBA order: FA FS FS FA FA FS. FA is Part A's command unchanged,
  `r9_lat lat 16,1024,32768,1048576 5 both` (four sizes in one process and one 1 GiB allocation, 5 trials, no minimum
  length). FS is the ladder's R2 command, `r9_lat lat 32768 5 random 3000`. Only the 32 MiB random result of each job
  is compared.
- Checks: `pointer=ok` on every result line of the job; exactly one 32 MiB random result per job; an FA job must print
  a random result at all four sizes (Part A's command ran to the end); job and guard exit 0. A job that fails a check
  is not used.
- Control (known answer): FS repeats the ladder's R2. Its median at the clean clock level with the most FS points must
  lie in 420 to 500 cycles (A1 read 448 to 463 clean at 96 MHz, MEASURED; `memory-system.md` gives 420 to 500 for
  Infinity Cache random hits, READ). Otherwise the slot does not compare with the A1 run, and F1 is NOT INTERPRETED.
- F1 (INFERRED; no direction is predicted): at the clean clock level where both FA and FS have points (the level with
  the most such pairs; ties to the lower clock), the ratio of FA's median cycles to FS's median:
  - 1.30 or more: INVOCATION. The 2.6x gap in C2 comes mostly from how Part A's command runs, not from the clock.
    Part A's conclusion that the Infinity Cache sits in the memory-clock domain then rests on pinned rows taken with
    that same invocation, and is not supported by this comparison.
  - within 10 % (0.90 to 1.10): SAME. The invocation does not explain C2; the clock (or the pin itself) remains the
    lead explanation.
  - anything else: BETWEEN, reported with the ratio and not interpreted further.
  - no shared clean level: NOT ENOUGH DATA.
- Break: the analysis run with the sampler shifted by 2 s reports how many labels change. If every point sits at one
  clock, none need change, so this break is informational for this slot and does not gate the result. The analysis's
  own verdict rules are proven by `a1_ladder selftest` (hand-worked cases, including the 1.30 edge and a failed
  control, and eight mutations, each caught).
- Not predicted: where FA's 16 KiB, 1 MiB and 1 GiB rows land; they are printed for context only.

## Amendment 3 (2026-12-02 11:59 PST): review round 7, before any follow-up F run
- Reading of INVOCATION, corrected: a ratio of 1.30 or more means the invocation alone changes the 32 MiB figure by
  that much. It does not by itself mean the C2 gap "comes mostly from" the invocation: that gap is 1110.9 against
  about 455 cycles, 2.44x, and a 1.30x effect covers about 29 % of it on a log scale. The analysis prints that share
  (informational). Part A's conclusion is weakened in proportion, not overturned, unless the share is large; no
  threshold for "large" is set, so the share is reported, not graded.
- The control is read at F1's own clock level (the shared level with the most FA/FS pairs, ties to the lower clock),
  so the FS figure F1 divides by is the one the control checked. Only when there is no shared level is it read at
  FS's busiest level, for the record. A failed control makes F1 NOT INTERPRETED even when there is no shared level.
- F1 needs at least two clean points of each rung at its level, else NOT ENOUGH DATA.
- The SAME band includes both ends: 0.90 and 1.10 exactly count as SAME.
- A result line whose cycles or ns is not a finite number above zero fails the job's check.
- F1 is a ratio of core cycles. The same ratio in nanoseconds is printed beside it (informational), since the core
  clock can differ between the rungs (A1 saw 3.23 to 3.57 GHz).
- `analyse-b2b` prints the guard's STOPPED note, as `analyse` does. The runner repeats its game, memory and
  `thermal_guard --once` checks after waiting for the lock, and records `r9_lat`'s sha256 and the load average in
  `meta.txt`. Follow-up F uses the same `r9_lat` binary as the A1 run (build/round9/bin, built 2026-12-01).
- Correction to amendment 2: FA's 16 KiB, 1 MiB and 1 GiB rows are not printed by the analysis; they stay in each
  job's `.out` file for context.
- Correction to amendment 2's last check line: what the selftest covers is now named. `a1_ladder selftest` (53 checks)
  has hand-worked b2b cases for INVOCATION, SAME, BETWEEN, both SAME edges, the 1.30 edge, a ratio of 0.80, a failed
  control, the control read at F1's level, a failed control with no shared level, no shared level, a window across
  the clock step, a cut-off FA job, a wrong pointer, a missing 32 MiB result, a duplicated 32 MiB result, job exit 1,
  guard exit 4, a missing jobs.tsv record, a NaN figure, a tie between two levels, and the share line. Eleven
  one-line mutations of the verdict code each turned it red (list: `build/round14/mutations-r7.txt`).

## Amendment 4 (2026-12-02 12:08 PST): review round 8, before any follow-up F run
- Correction to amendment 3: the band edges need a slack. 378.9 / 421.0 is 0.90 in decimals but just below it in
  floating point, and 547.3 / 421.0 just below 1.30; both read BETWEEN. All three edges (0.90, 1.10, 1.30) now have a
  1e-9 slack, so ratios that are exact in decimals count as written.
- `analyse-b2b` prints the STOPPED note as its first line (from the analysis itself, so the selftest covers it).
- `a1_ladder selftest` (60 checks) adds both decimal edges, a zero cycles figure, a NaN ns figure, one FS point at
  F1's level, the ns line's direction, and the STOPPED note. Mutations: `build/round14/mutations-r8.txt`.
- The A1 run did not record `r9_lat`'s sha256. That follow-up F uses the same binary rests on its file time
  (build/round9/bin/r9_lat, 2026-12-01 23:45, before the A1 run started at 00:30 on 12-02) and on no rebuild since.
- Also from review round 8 (Neon), 12:14 PST: every result line of a job, not only its 32 MiB random line, must carry cycles and
  ns that are finite and above zero, else the job fails its check (as amendment 3 says). Selftest cases added for a
  zero figure on another size and for the level chosen by pairs, not points (62 checks).
- From review round 9 (Sonnet, PASS), 12:19 PST: the every-line check has a case for each half (zero cycles with good
  ns, NaN ns with good cycles, on a non-32 MiB row; 63 checks).


## Amendment 5 (2026-12-02 16:07 PST): a second follow-up F run, before it runs
- Why: the first follow-up F run (`runs/20261202T215643Z-a1`, 13:56) ended NOT-ENOUGH-DATA. At the clean 96 MHz
  level FA had 2 points and FS 1; three of six jobs read "endpoints differ" (`round14-a1-ladder.md`, follow-up F).
  Owner's word (2026-12-02, after the run): rerun F with more single-size repeats.
- Method: as Amendment 2, but `--repeats 6` (new switch in `scripts/round14/run_a1.sh`; default stays 3): twelve jobs
  in this order: FA FS FS FA FA FS FS FA FA FS FS FA (six FA, six FS). Same `r9_lat` binary
  (`build/round9/bin/r9_lat`, sha256 4034f503...), same checks, control, F1 bands and edge slack (Amendments 2 to 4).
- N is fixed at 6: all twelve jobs are analysed as they come out. A job that fails a check is left out, not
  replaced; a run cut short (thermal stop, time cap, fault) is analysed as it stands, with no top-up or restart.
- This run is analysed on its own. It is not pooled with the first run, and the first run's result stays
  NOT-ENOUGH-DATA. If this run also ends NOT-ENOUGH-DATA, F stays open; no third run without a new amendment.
- The first run's informational ratio (0.987, toward SAME) was seen before this amendment. No band moves because of it.
