# Round 14 A1: memory-clock ladder, first run

Run: `runs/20261202T083011Z-a1`, 2026-12-02 00:30:11 to 00:31:23 PST. Card: RX 9070 XT, `auto`, unpinned. The
displays were off (DPMS Off) at the slot's start (READ, `slot1.log`). Their state during the rest of the run was not
recorded. Expectations:
`measurements/round14-a1-expectations.md` (drafted 23:43, amended 00:09, both before this run). Labels: MEASURED
(this run unless cited), READ (source or file), INFERRED.

## In short
- With the memory clock at its lowest level (96 MHz), a random chase in 32 MiB, which fits the 64 MB Infinity Cache
  (MALL), took about 134 ns. The prediction said it would be slower than 345 ns, the figure measured earlier with the
  memory clock pinned at 456 MHz. It was 2.6 times faster. This is the preregistered contradiction C2: "R2 at a clean
  96 MHz reads 260 ns or less".
- One of the two clean 32 MiB points ran at the same core clock as that earlier pinned run (3.23 against 3.22 GHz), so
  the core clock does not explain the gap. Three explanations remain: the Infinity Cache does not slow down when the
  memory clock drops; or 96 MHz is not the clock that matters (the preregistered wording), for example a fabric clock
  that stays up under `auto` while the memory clock reads 96, and drops under the pin (this run did not record the
  fabric clock); or the earlier pinned figures were measured in a way that does not compare with this run. This run
  cannot tell which. The follow-up proposed below ran later the same day (Follow-up F): how the command ran does not
  explain the gap.
- A 1 GiB chase (which misses the Infinity Cache and goes to the GDDR6 chips) let the memory clock fall from 1124 to
  96 MHz while it ran, and averaged about 850 ns. A latency chase alone does not hold the memory clock up.
- Several parts gave no verdict: the bandwidth points were too short for the clock sampler, and every clean L2 point
  was at 96 MHz.

## Results (MEASURED)
| Rung | What | Points used / total | Clean at 96 MHz | Latency, clean 96 MHz | Cycles |
|---|---|---|---|---|---|
| R1 | chase 1 MiB (L2) | 3 / 3 | 3 | 68.4 to 75.2 ns | 240 to 244 |
| R2 | chase 32 MiB (MALL) | 3 / 3 | 2 | 130.6 and 138.4 ns | 463, 448 |
| P2W | warm 32 MiB chase | 3 / 3 | 1 | 132.9 ns | 469 |
| R4c | chase 1 GiB (GDDR6) | 3 / 3 after the re-analysis (0 / 6 in the first output, see below) | - | random walk 836 to 854 ns, clock falling 1124 or 875 to 96 | 2847 to 3037 |
| R3 | read bandwidth 32 MiB | 3 / 3 | 0 (0 or 1 sampler rows each) | 2002 to 2019 GB/s, clock 96 before, 772 or 875 after | - |
| R4 | read bandwidth 1 GiB | 3 / 3 | 0 (2 rows each) | 709 GB/s, clock 1408 after every point | - |

Core clock per chase row, from cycles over nanoseconds (INFERRED): 3.23 to 3.57 GHz. R1 3.23, 3.57, 3.23; R2 3.30,
3.55, 3.23; P2W 3.53, 3.30, 3.54; R4c random walks 3.56, 3.54, 3.41 GHz. Part A's pinned MALL and GDDR6 rows ran at
3.22 to 3.30 GHz, its pinned L0 rows and L2 random row at about 1.98 GHz, its pinned L2 page row at 2.10 to 2.67 GHz (`kimi-followups.md`, Part A table). The card is
overclocked (see the run sheet's caveat on wall-clock figures), so the nanosecond figures here are not stock figures.

## Verdicts against the expectations
- E1 (cache-resident loads do not raise the memory clock): NOT ENOUGH DATA. R1 stayed at 96 (239 of 239 rows) and R2
  at 96 or 456 on 385 of 389 rows, but R3 had only 2 sampler rows in all.
- C1 ("R3 pulls the clock to 875 MHz or more", counted when over 10 % of R3 rows do): NOT ENOUGH DATA, 1 of 2 rows at
  875. Amendment 1 says that if R3 reaches 875 but stays under 1124, the run is reported as "R3 pulls the clock up",
  not as an E1 pass; with 2 rows there is not enough to say either.
- E2 (a 1 GiB bandwidth load reaches 1124 MHz or more within 50 ms): PASS, on 1 job (3.7 ms). The other 2 R4 jobs
  started already high and are not counted.
- E3 (R2 at 96 MHz reads above 345.1 ns): FAIL, and contradiction C2 occurred: 130.6 and 138.4 ns.
- E4 (L2 cycles do not move with the memory clock) and C3 (its contradiction): NOT ENOUGH DATA. Every clean R1 point
  was at 96 MHz.
- E5 (gaps): NOT INTERPRETED, as amendment 1 said before the run. The analysis prints PASS (132.5 ns after no gap
  against 134.5 ns after 100 ms or more), but `r9_lat cold` cannot make a real idle gap.
- Break 1, first part (a 128 MiB chase labelled as the 32 MiB cell must fail its footprint check): caught. Second part
  (its latency moves toward the GDDR6 value): NOT ENOUGH DATA in the first output; PASS in the re-analysis below.
- Break 2 (the analysis with the sampler shifted by 2 s must change point labels): not run by the slot's runner, which
  did not include it. Run afterwards on the same data (`analysis-break2.txt` in the run folder): 10 of 37 point labels
  changed, PASS. The runner now runs it.
- Checks: 6 points failed in the first output, all R4c. `r9_lat lat` prints two results for buffers of 64 MiB or more,
  a long random walk and a short "fresh" one (READ, `src/round9/r9_lat.hip`, the `pass` loop). The ladder's check
  expected one, so every 1 GiB row failed. The check was wrong, not the data. The "fresh" rows (140 ns) re-walk the same
  12,288 nodes in each of their 279 to 286 trials (READ, the same loop), so they are most likely served from cache
  (INFERRED) and say nothing about GDDR6.
- Re-analysis after the run (2026-12-02, `analysis-r2.txt` in the run folder; the first output, `analysis.txt`, is
  kept). The check now sets the "fresh" result aside at 64 MiB or more and fails one at any smaller size. That was the
  only change, and no number moved. All 1 GiB rows pass their checks (3 random walks, all "endpoints differ"), and
  Break 1's second part has its data: PASS (128 MiB 552.3 ns, between R2's 136.0 and R4c's 851.7 ns). Every other
  verdict is unchanged.
- Thermal: hotspot at most 50 C, memory at most 44 C (guard logs). No thermal stop. No new kernel fault lines (the two
  in `faults.log` are from boot on Nov 30).

## Why C2 matters, and what it does not show
- The 345 ns figure (Part A, `kimi-followups.md`) came from one process walking 16 KiB, 1 MiB, 32 MiB and 1 GiB in
  turn, inside one 1 GiB allocation, with 5 trials per size and no minimum length (`r9_lat lat 16,1024,32768,1048576
  5 both`), and the memory clock pinned by `scripts/round10/pin_mclk.sh` (READ). This run walked 32 MiB in its own
  process and allocation, with a 3 s minimum that gave 25 to 49 trials on R2 (25 to 55 with P2W).
- Part A's own unpinned row read 752.8 cycles for the 32 MiB walk. This run read 448 to 463 cycles. That is in the 420
  to 500 cycle range `memory-system.md` gives for Infinity Cache random hits (READ, its table of levels), and close to
  the 433.9 cycles Round 9's E2 run read for the same walk at idle with the clock labelled 456 (READ, `round9.md`, E2
  table; one point, from a run whose results were judged not interpretable).
- The two runs also differ below the Infinity Cache: Part A's pinned L2 walk read 339.7, 332.7 and 283.7 cycles, this
  run 240 to 244.
- So the runs differ in more than the memory clock: allocation size, the order of sizes, the trial count, the pinning
  script and whatever it changes besides the memory clock. Not the core clock: the clean point j029-R2 ran at 3.23 GHz
  (447.5 cycles, 138.4 ns), the same core clock as Part A's pinned 456 MHz MALL row (3.22 GHz, 1110.9 cycles,
  345.07 ns). Any of the other differences may explain the gap, and so may a clock this run did not record, such as the
  fabric clock (INFERRED). Part A's conclusion that the Infinity Cache
  sits in the memory-clock domain is therefore now in doubt. It is not disproved.
- Proposed follow-up (run later, see Follow-up F below): in one slot, unpinned, run Part A's exact command and this
  run's single-size command back to back, with the same sampler. If Part A's command still reads about 750 cycles with the clock at 96 MHz, the
  difference is the invocation, not the clock.

## Problems in this run's design, found from the data
- Most points are shorter than the 3 s minimum the method set: steady chases in L2 and the Infinity Cache lasted 0.8
  to 2.0 s, cold 32 MiB chases 0.04 to 0.12 s, 1 GiB random walks 9.0 to 10.7 s, bandwidth points 8 to 9 ms (R3) and
  22 ms (R4) (MEASURED, `t0_ns` and `t1_ns` in the raw results). `r9_lat` times one thrown-away trial and divides
  the minimum by it, with at most 400 trials (READ, `src/round9/r9_lat.hip`, the `min_ms` branch). The L2 points hit
  the 400 cap (MEASURED, `trials=400`). The 32 MiB points got 25 to 55 trials, so their timing trial took about 55 to
  125 ms (INFERRED from the trial counts) against 36 to 38 ms for later ones (MEASURED). Why it is slower is not
  known: the single cold 32 MiB trials, also timed straight after `cool_down()`, mostly took 37 to 39 ms (15 of 18;
  MEASURED).
  Bandwidth points have no minimum at all, so the 10 ms sampler sees 0 to 2 rows per point; R3 needs a longer
  bandwidth loop before E1 or C1 can be judged. The whole run took 72 s.
- The 1 GiB check did not accept the second "fresh" result, and the runner did not run Break 2. Both fixed after the
  run (above).
- The runner's own memory-clock log (`mclk.csv`, from `pp_dpm_mclk`) cannot show 1408 MHz, which that file does not
  list (`scheduling-and-clocks.md`, the memory-clock item). Point labels use `r9_sampler`'s `gpu_metrics` readings
  instead, which do show it.

## Follow-up F (2026-12-02 13:56 PST): Part A's command and the single-size command, back to back
Run: `runs/20261202T215643Z-a1`, unpinned, preregistered in `round14-a1-expectations.md` (Amendments 3 and 4).
The question: is C2's gap (134 ns here against 345 ns pinned) caused by how Part A's command ran the 32 MiB point
(F1 = INVOCATION), or is the point the same either way (SAME)?

- No verdict. The rule needs at least 2 clean points of each command at the same memory-clock level. At 96 MHz
  Part A's command gave 2 clean points and the single-size command 1; three jobs read "endpoints differ" (the
  memory clock changed during the point) and are left out (MEASURED).
- The control passed: the single-size command read 462.4 cycles at a clean 96 MHz (band 420 to 500).
- For information only: at 96 MHz the two commands read 456.5 and 462.4 cycles (ratio 0.99; 134.2 and 131.0 ns).
  That points to SAME, not INVOCATION, but it is one point against two.
- 0 of 6 jobs failed a check; `r9_lat` was the unchanged round 9 binary (sha256 4034f503...); no new kernel faults.


## Follow-up F, second run (2026-12-02 16:09 PST): SAME
Run: `runs/20261203T000940Z-a1`, unpinned, twelve jobs (`--repeats 6`), preregistered in Amendment 5 before it ran.
Analysed on its own; the first run stays NOT-ENOUGH-DATA.

- **Result: SAME.** At a clean 96 MHz memory clock, Part A's command read 473.1 cycles (median of 4 points) and the
  single-size command 463.5 (4 points). The ratio is 1.02, inside the 0.90 to 1.10 band for SAME (MEASURED).
- **What it means:** how Part A's command runs (four sizes in one process, a 1 GiB allocation, no minimum length)
  does not explain C2's gap (2.44 times in cycles: Part A's 1110.9 pinned at 456 MHz against about 455 here); it
  accounts for about 2 % of it on a log scale. So that gap comes from the clock setting or from pinning itself, as the
  ladder write-up's other explanations say (INFERRED, per Amendment 2's SAME reading). This run does not tell those
  apart.
- The control passed (single-size median 463.5 cycles, band 420 to 500). 0 of 12 jobs failed a check; four read
  "endpoints differ" and are left out. Same `r9_lat` binary (sha256 4034f503...), no new kernel faults, CPU load
  average about 2 at the start. In nanoseconds the ratio is 1.017 (informational).
- Observer (`build/next-areas/observer/slot-day3-20261203T000930Z.csv`): hotspot 39 C at most, power 87 W at most.
