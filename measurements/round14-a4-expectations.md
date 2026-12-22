# Round 14 A4: the 18 us late group after a quiet spell, preregistered expectations

Drafted: 2026-12-01 23:48 PST (committed then; the time first written here, 2026-12-02 00:40, was wrong), BEFORE any A4 run. Card: RX 9070 XT (gfx1201), Mesa RADV (ACO), unpinned (`auto`).
Labels: MEASURED (cited), READ (source), INFERRED (prediction before running).

Scope of this slot: A4-p2 arms A (quiet), B (memory kept busy by a second process) and D (a load every ~10 us
inside the body). Arm C (descriptor from a push constant) and A4-p1 (DIRECT end timestamp) need new driver code
and are left for a later slot (lead's reading of the plan under the AFK rules; see the run sheet).

## Known
- In lists whose waves spin 60,000 cycles or more without touching memory, one group of a dispatch ends about 18 us
  after the others (drain 17.9 to 18.0 us at the median, `p1-size`, `p1-body`). Its only extra work is a scalar
  descriptor load and one store (READ, `asm/gchain_l64.s`). A 30,000-cycle body (16.8 us) shows no late group.
  The same 18 us at 1.8 and 3.2 GHz (MEASURED, `gaming-probes.md` Surprise 2).
- The memory explanation (the memory path sleeps after about 17 us without traffic and needs about 18 us to wake) is
  INFERRED. Its stated test, the 18 us with another process keeping memory busy, was not run (READ, same file, "Not
  measured").

## Method
`vkgame chain` (unchanged source, built into `build/round14/`), graphics queue, barrier b2, grid 64, 5 dispatches per
list, 40 lists per condition. The metric is the existing `drain_us(last_exit_minus_first_exit)` distribution.
- Arm A: body 30,000, 34,000, 38,000, 43,000, 49,000, 54,000 and 60,000 cycles (about 17 to 33 us at 1.8 GHz).
- Arm B: the bodies 30,000, 43,000 and 60,000 while `r9_bgread` (unchanged) streams GDDR6 beside them with 2, 8, 32
  and 512 work-groups. Its own GB/s is recorded. 2 to 32 groups are light (under 10 % of 700 GB/s). 512 is the
  heavy arm.
- Arm D: bodies 43,000 and 60,000 with `gchain_poke.comp`, a copy of `gchain.comp` whose spin loop also reads one
  word from the check buffer every 18,000 cycles (about 10 us at 1.8 GHz). The push constants and stores are the same.
- Every job runs under `thermal_guard` (95 C hotspot / 100 C memory) and the shared GPU lock. The memory clock is
  recorded per job (`pp_dpm_mclk` before and after, and vkgame's own 5 ms sampler).

## Expectations (INFERRED)
- X1 (known answer, arm A): body 60,000 reproduces a drain of 17 to 19 us at the median. Body 30,000 shows no late
  group (drain under 3 us).
- X2 (arm A): the threshold lies between 30,000 and 60,000 cycles. The drain is a step, under 3 us below the
  threshold and 17 to 19 us above it, not a ramp. The step's position in microseconds is about 17 us.
- X3 (arm B): at 32 and 512 groups the late group is gone at every body (drain under 3 us). At 2 groups it may
  remain, since about 0.5 GB/s of traffic might still leave gaps over 17 us. No prediction for 8 groups.
- X4 (arm D): no confident prediction. The check buffer is 16 KiB (grid 64 x 64 invocations x 4 bytes, READ,
  `vkgame_chain.c` line 154), so the poke loads most likely hit L2 and never reach the memory fabric (INFERRED). Read
  the two outcomes this way:
  - The late group disappears in arm D. The wake-up then sits at L2 or closer to the core, not in the fabric or DRAM.
  - It stays in arm D but goes in arm B. The wake-up is then behind L2.
  Arm D's listing (`vkgame listing`) must show a vector memory load inside the spin loop, or the arm is void.

## Contradiction
- Arm B at 512 groups keeps a drain of 17 to 19 us at body 60,000. Then the memory-wake explanation is wrong, or the
  late access does not share the path the second process keeps awake.
- Arms B and D both keep the late group. Then neither fabric traffic nor L2 traffic keeps the path awake, which points
  at something other than idle memory, for example the scalar cache or the descriptor path itself.
- The step sits outside 30,000 to 60,000 cycles, or arm A at 60,000 does not reproduce 17 to 19 us. If so, the cell is
  not timed further and the run is checked for a changed driver or clock state first.

## Check, break, control
- Check: arm A at 60,000 must reproduce the known drain (X1). If it does not, arms B and D are not interpreted.
- Break: arm A at 30,000 must show no late group. A late group there fails the job. As an analysis break, the
  analysis is rerun with the 30,000 cell relabelled as the 60,000 cell (`a4_drain analyse RUN --relabel
  quiet_30000=quiet_60000`); its X1 check must fail.
- Control: arm B at 32 and 512 groups, and arm D, are the "effect absent" cases if the explanation holds. Arm A at
  60,000 is the "effect present" case.

## Amendment 1 (2026-12-02 00:09 PST, committed before any A4 run; from review round 1)
Two reviewers (Sonnet 5.5 and Gemini 4 Neon) read the runner, the analysis and this file. Changes:
- Method: the runner uses vkgame's defaults, 20 dispatches per list and 200 lists per condition (as `p1-body` did),
  not 5 and 40 as written above.
- Memory clock: vkgame's sampler does not read the memory clock (READ, `src/vk/vkgame.c`). The runner instead polls
  `pp_dpm_mclk` every 20 ms during each job into `RUN/<job>/mclk.txt`, plus the before and after lines in
  `state.txt`.
- Arm B confound: the reader may raise the memory clock as well as keep the path busy, so a vanished late group alone
  cannot separate "traffic keeps it awake" from "a higher clock wakes faster". X3 at 32 and 512 groups is PASS or
  FAIL only when the job's most common memory clock equals arm A's. Otherwise it is CONFOUNDED, and both clocks are
  reported.
- Arm B validity: X3 needs all three bodies (30,000, 43,000, 60,000), a reader rate from `bg.out`, and the reader still
  running when the chain ended (`RUN/<job>/window.txt`). Otherwise it is INVALID.
- X2: a late group already at 30,000 cycles is not a step inside the range; X2 fails. The step's position in
  microseconds is reported, not tested.
- Arms B and D are NOT INTERPRETED unless X1 passes (as "Check" above says).
- Arm D is not run in this slot. `gchain_poke.comp` reads the check buffer inside the spin loop in every group, which
  moves group 0's post-spin descriptor load (its only extra work, see Known) into the loop. A vanished late group in
  arm D could then mean "the descriptor path" as well as "L2 or closer", the two readings arm D was meant to
  separate. A later version must poke a separate buffer and show in the listing that group 0's post-spin descriptor
  load is still there.
- A job the thermal guard stopped is left out of the analysis and reported. vkgame's own FAIL lines are reported.

## Amendment 2 (2026-12-02 00:25 PST, before any A4 run; from review round 2)
- Correction: "2 to 32 groups are light (under 10 % of 700 GB/s)" above is wrong. Round 9 measured `r9_bgread` at
  about 30 GB/s with 2 groups, 140 with 8 and 550 with 32 (MEASURED, run `20261124T223006Z-r9E2`, the `bg.out`
  files). Only 2 groups is light. X3's predictions do not change: 32 and 512 groups are both heavy.
- Arm B validity adds a least reader rate, half of those figures: 15 GB/s at 2 groups, 70 at 8, 275 at 32, and 300 at
  512 (half of the about 600 GB/s expected; not measured before). Below it X3 is INVALID.
- The memory clock compared in X3 is the most common `pp_dpm_mclk` reading inside the chain's own window
  (`window.txt`, chain start to chain end), not over the whole job. No sample inside the window means CONFOUNDED.
- Every condition must have the planned 200 lists; a shorter sample (vkgame stopped early) is left out and reported.
  X2 needs all seven arm-A bodies. A job log with any vkgame FAIL line is left out whole.
- Runner: a job whose process group survives KILL ends the slot without unlocking (the survivor keeps the lock); the
  reader runs under its own time limit.

## Amendment 3 (2026-12-02 00:42 PST, before any A4 run; from review round 3)
- Sample size: vkgame's DIST lines count dispatches, not lists (READ, `src/vk/vkgame_chain.c`, `nd = done * n`; the
  `dist` function counts finite samples). A full condition is 20 x 200 = 4,000 samples. A condition with fewer than
  3,800 (95 %) is left out as a short sample. Amendment 2's "200 lists" check was wrong and would have left out every
  condition.
- Memory clock: `pp_dpm_mclk` marks only its listed levels and shows nothing at 1408 MHz (MEASURED,
  `scheduling-and-clocks.md`, the memory-clock item). The runner now polls `gpu_metrics` current_uclk instead, as
  `r9_lat` does. A job whose chain window has more than 10 % unreadable clock samples has an unknown clock, so X3 is
  CONFOUNDED.
- A short sample, a vkgame FAIL line or a thermal stop now makes the analysis exit 1, so the slot's exit code shows it.

## Amendment 4 (2026-12-02 00:54 PST, before any A4 run; from review round 4)
- Sample size: the 3,800 to 4,000 rule applies to the drain and clock lines only. vkgame's per-list lines count lists
  (n=200) and its gap lines n-1 per list (3,800), by design (READ, `src/vk/vkgame_chain.c`, the `dist` calls).
  Amendment 3 applied the rule to every line, which would have left out every condition of a healthy run. A drain or
  clock line with no finite sample (n=0) is a short sample.
- Memory clock: a failed read now writes "none" (before, under `set -e`, it ended the poller and the rest of the chain
  went unrecorded). A job whose poll has a hole longer than 200 ms (ten polls), at either end of its chain window or
  inside it, has an unknown clock, so X3 is CONFOUNDED.
- Also from review round 4 (Neon), 01:00 PST: a clock reading of 0 or 65535 (gpu_metrics' "not available" values)
  counts as unreadable, and the runner reads the clock only when `gpu_metrics` is format 1.3 (bytes 2-3, as
  `r9_sampler` checks); any other format reads as "none".

## Amendment 5 (2026-12-02 11:38 PST): arm D with a separate poke buffer, before any arm D run
- Owner's word (2026-12-02, P9): make the vkgame change for arm D and run it if its review passes.
- First A4 run, 2026-12-02 11:27 PST (`runs/20261202T192708Z-a4`, arms A and B only): no verdict. Jobs A and B512
  failed vkgame's own 5 ms sampler check (A: p95 10.63 ms, largest 38.55 ms; B512: largest 25.11 ms), so the analysis
  left them out, and X1, X2 and X3 are NOT ENOUGH DATA or NOT INTERPRETED (MEASURED, its `analysis.txt`). The CPU load
  average was 25 to 30 at the time (seen in `uptime` right after; the output was not kept). The next slot repeats arms A and B once, with arm D.
- Change: `gchain_poke.comp` now reads a separate buffer, bound at binding 3, inside its spin loop, instead of the
  check buffer. `vkgame chain` allocates it (the check buffer's size, zero-filled) and binds it for every condition;
  `gchain.comp` does not declare binding 3, so arms A and B run the same machine code as before (their listing,
  compiled on RADV's null device, matches the first run's listing instruction for instruction; READ).
- Listing (READ, RADV null device for gfx1201, `build/round14/armD/out-null/asm/`): gchain has 1 vector load and 3
  scalar loads of the check buffer's descriptor (`s_load_b128 ..., 0x10`), the last of them group 0's post-spin load.
  The new poke shader has 2 vector loads, the same 3 check-buffer descriptor loads, the last still after the loop, and
  1 load of the poke buffer's descriptor (offset 0x30) inside the loop. The first poke shader had 4 check-buffer
  descriptor loads (one inside the loop) and none at 0x30.
- Arm D's validity (replaces "must show a vector memory load inside the spin loop"): the run's own poke listing must
  have more vector loads than gchain's, the same number of check-buffer descriptor loads, and at least one poke-buffer
  descriptor load. Otherwise X4 is VOID. The analysis checks this from the listings vkgame writes during the run.
- Limit, stated before the run: the poke buffer's descriptor sits 32 bytes after the check buffer's in the same
  descriptor set, so the loop's scalar load most likely touches the same 64-byte line that group 0's post-spin load
  reads (INFERRED; the line size and the set's alignment were not checked). If the late group disappears in arm D,
  "the scalar descriptor path stays warm" therefore remains an explanation beside "L2 or closer". If it stays, the
  pokes were issued without keeping the late group away; how far they travelled (L0, L2 or further) was not
  measured, so a "stays" says nothing about levels they did not reach. X4 stays informational.

## Amendment 6 (2026-12-02 11:58 PST): review round 7, before any arm D run
- Arm D's listing check now reads where the loads sit, not only how many there are. A loop is a branch back to a
  label above it. The run's poke listing must have: a loop; more vector loads than gchain's; the same number of
  check-buffer descriptor loads (`0x10`) as gchain's, none of them inside a loop, and as many after the last loop as
  gchain has (group 0's post-spin load stays after the spin loop); and at least one poke-buffer descriptor load
  (`0x30`) inside a loop. The offset is read as the load's third operand, so trailing modifiers do not hide it.
  Otherwise X4 is VOID. On the null-device listings (READ): the new poke shader passes (3 check-buffer loads against
  3, 0 in the loop, 2 after it against 2; 1 poke-buffer load in the loop); the first poke shader is VOID.
- X4's clock rules (new): both poke bodies, 43,000 and 60,000, must be present, else NOT ENOUGH DATA. Arm D's
  memory-clock mode must equal arm A's, else CONFOUNDED (job D runs about 2 s after the 512-group reader, which left
  the memory clock at 1408 MHz in the first run). Bodies are cycles, so a poke body informs only if it lasts at least
  as long, in time, as the shortest quiet body that showed a late group (each converted with its own measured core
  clock). With no informing body, X4 is NOT ENOUGH DATA. At the 3.22 GHz the first run reached, 43,000 cycles is
  13.4 us, too short to show a late group with or without pokes; only 60,000 can inform there. The X4 line prints
  both memory clocks, the threshold in microseconds and which bodies informed.
- In-place corrections to amendment 5: its time is the commit time, 11:38 (it said 11:40); the load-average figure
  was seen and not kept (it said READ); the "stays" reading no longer claims the memory path was kept busy. The
  shader's header comment says the same (5.6 us between pokes at 3.2 GHz; how far the loads travel is not measured).
  The compiled shader is byte-identical.
- The runner now saves `/proc/loadavg` at the start of the slot (`loadavg-start.txt`).
- Proven by `a4_drain selftest` (47 checks), including cases for each clock rule and each listing rule; each listing
  and clock rule was removed in turn and the selftest went red.

## Amendment 7 (2026-12-02 12:08 PST): review round 8, before any arm D run
- X4's time test has a 1 % tolerance: a poke body informs if it lasts at least 0.99 times the first late quiet body's
  time. Without it, when the first late quiet body is 60,000 cycles (likely at about 3.22 GHz), poke_60000 is the same
  body and the test came down to which job's measured core clock was 1 MHz higher (the first run's 60,000 bodies
  read 3213 to 3224 MHz in jobs A, B2, B8 and B32, and 3570 MHz in B512 beside the reader; MEASURED, their logs). The tolerance still refuses 43,000 against 54,000 or 60,000, and 3600 MHz against 3220.
- The listing check now counts vector loads inside a loop: the poke listing must have more there than gchain (which
  has none). A poke load placed after the loop no longer passes.
- Correction (an older sentence, in the earlier amendment that held arm D back, and in the shader comment): the first poke shader
  did not move group 0's post-spin descriptor load into the loop. Its listing (`out-old`) has a fourth load of the
  check buffer's descriptor inside the loop, and both post-spin loads still after it. A load was added, none moved.
- `a4_drain selftest` (56 checks) adds cases for: poke clock 1 MHz above the quiet clock (informs, both outcomes),
  3600 MHz against 3220 (does not), informing bodies that disagree, both memory clocks unknown, a vector load after
  the loop, no post-spin load in either listing, and one of two post-spin loads hoisted above the loop. Its scratch
  folder is now next to its binary, not in /tmp. Mutations: `build/round14/mutations-r8.txt`.
- Also from review round 8 (Neon), 12:14 PST: the threshold is the shortest late quiet body in time, not the first in cycles.
  The core clock can change inside the sweep (1890 MHz at 38,000 and 3220 MHz from 43,000 in the first run), so the
  first late body in cycles need not be the shortest in time. A poke-buffer descriptor load outside the loop does not
  count. Selftest cases added for both (58 checks).
- From review round 9 (Sonnet, PASS), 12:19 PST: a poke body also informs only if the quiet body of the same cycle
  count showed a late group, so a sweep that is not a step cannot make a body with nothing to lose count. A
  `global_load` in the loop counts like a `buffer_load` (selftest case added; 60 checks).

