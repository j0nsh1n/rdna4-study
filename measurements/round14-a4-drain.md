# Round 14 A4: the 18 us late group, repeat run

Run: `runs/20261202T215605Z-a4`, 2026-12-02 13:56:05 to about 13:57 PST. Card: RX 9070 XT (gfx1201), Mesa RADV,
unpinned (`auto`), overclocked (see the run sheet's caveat on wall-clock figures). Arms A, B and D. Expectations:
`measurements/round14-a4-expectations.md` (drafted 2026-12-01 23:48, amendments up to 7, all before this run).
Labels: MEASURED (this run unless cited), READ, INFERRED.

## In short
- The known answer did not come back. With waves spinning 60,000 cycles, the earlier study saw one group end about
  18 us after the others in most dispatches. In this run the median drain was 0.40 us at every quiet body, from
  30,000 to 60,000 cycles. X1 failed, so arms B and D are not interpreted, as preregistered.
- Not planned, found after the verdicts: a few dispatches (0.5 to 5.5 %) at every body from 34,000 up, and none at
  30,000, still have one group ending late, by about 79 us rather than 18 us.
- The run itself was sound: every condition got its planned 4,000 samples, vkgame's 5 ms sampler check passed for
  every job, the core clock sat at about 3.22 GHz in arm A, and the CPU load average was about 1.1.
- Today's first A4 run (11:27, `runs/20261202T192708Z-a4`, CPU load average 25 to 30) did see a late group at every
  body from 34,000 to 60,000, but of 29 to 32 us, and its arm A job failed the sampler check, so it gave no verdict.
  Host load is one difference between the two runs; neither run tests it (INFERRED).

## Results (MEASURED)
| Arm | Bodies (cycles) | Drain median | Drain p95 | Core clock median |
|---|---|---|---|---|
| A, quiet | 30,000 to 60,000 (7 bodies) | 0.40 us at every body | 0.44 to 0.60 us; 78.5 us at 60,000 | 3218 to 3226 MHz |
| B, 2 / 8 / 32 groups streaming GDDR6 | 30,000, 43,000, 60,000 | 0.12 to 0.16 us | 0.16 to 0.20 us | 3212 to 3224 MHz |
| B, 512 groups | 30,000, 43,000, 60,000 | 0.16, 0.24, 1.08 us | 2.9 ms | 3360 to 3570 MHz |
| D, poke every ~10 us | 43,000, 60,000 | 0.08 us | 0.16 us | 3364 to 3380 MHz |

Background streams: 31, 135, 536 and 701 GB/s at 2, 8, 32 and 512 groups. Memory clock mode 96 MHz for arms A and
D, 1408 MHz under B512.

## Not planned: a rare late group of about 79 us (MEASURED, read after the verdicts)
The medians hide a small late group. Counting dispatches whose drain is over 4 us (the median is 0.40 us), from the
per-dispatch ticks in `A/A-chain-quiet_*.csv` (10 ns per tick, which matches the 0.40 us median of 40 ticks):

| Body (cycles) | Late dispatches of 4,000 | Their drain |
|---|---|---|
| 30,000 | 0 | - |
| 34,000 | 20 (0.5 %) | 79.7 to 81.0 us |
| 38,000 | 92 (2.3 %) | 78.3 to 80.8 us |
| 43,000 | 110 (2.8 %) | 77.8 to 80.8 us |
| 49,000 | 109 (2.7 %) | 77.6 to 80.3 us |
| 54,000 | 110 (2.8 %) | 78.0 to 80.2 us |
| 60,000 | 222 (5.5 %) | 77.6 to 99.5 us, median 79.2 |

So the same threshold shows (none at 30,000, some from 34,000 up), but the late group is rare and about 79 us
instead of 18 us. This was not preregistered and does not change any verdict. Whether it is the same mechanism
with a different wake time is not known (INFERRED at most).

## Verdicts
- X1 FAIL (60,000: 0.40 us, want 17 to 19; 30,000: 0.40 us, want under 3).
- X2 FAIL (no step: every body Low).
- X3 and X4 NOT INTERPRETED (X1 did not pass).
- SAMPLE PASS, VKGAME PASS, STOPPED none.

## What this does not show
- Whether the 18 us group is gone for good on this setup, or needs a condition this run did not have. The earlier
  study measured it at 1.8 and 3.2 GHz (`gaming-probes.md`, Surprise 2), so the core clock alone does not explain
  its absence.
- Whether host load brings it back. A quiet run and a loaded run, preregistered as a pair, would test that.
