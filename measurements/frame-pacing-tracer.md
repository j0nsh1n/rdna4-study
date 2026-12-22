# Frame pacing tracer and test client

Card: RX 9070 XT. Main screen: DP-1 at 2560x1440, 360 Hz, variable refresh on. A second screen on HDMI. Kernel 7.3.8.
Labels: MEASURED (a run on the card or a tool run, with its file), READ (taken from source code, documentation or a
log), INFERRED (reasoning from the first two). Run folders (`runs/...`) are not part of the public repository.

## In short
- The tracer's kernel frame times matched the test client's presented times frame by frame in all six check runs
  (MEASURED, `runs/f2/c2/score.txt`). This does not check scanout timing independently (see the limits below).
- The planned alternating cadence was met in only 2 of 6 runs. The study's notes put that down to the compositor,
  not the tracer.
- From the end of flip programming to the next frame start the median was 0.470 to 0.471 ms, with 3 late flips of 1400
  in the alternating run. The cause of the late flips is not identified.

## The tools (READ)
`src/frametrace` (Rust) records kernel display trace events and scores frame pacing. `record` switches the events on,
copies their output to a folder and switches them off again. It runs as root. `analyse` prints frame-interval
statistics for one screen. `flipgap` prints the time from flip programming to the next frame start. `flipq` scores a
run of the [flip queue prototype](flip-queue-prototype.md).

`src/flipclient` (C) is a Vulkan and Wayland test client. It presents frames on a planned schedule: an alternating
phase (A, B, A, B) and then a steady phase. It writes one CSV row per frame.

**Before you record:** `record` uses the kernel's one shared trace buffer. It clears that buffer when it starts and
reads it empty while it runs. When it ends it stops tracing for a moment to read the rest, then puts the earlier
settings back. Records it cleared are lost. Save any trace you still need first, and run no other tracing tool at
the same time. `trace.txt` in the output folder can name other programs running on the machine, so
read it before you share it.

Build the tracer with `cargo build --release` in `src/frametrace`. Build the client with `src/flipclient/build.sh`
(optional argument: the output folder). The programs land in `src/frametrace/target/release/` and
`build/flipclient/`. Then, for example:

```
sudo frametrace record --out DIR --seconds 50 --connector DP-1
flipclient --alt 8,12 --alt-seconds 20 --steady 10 --steady-seconds 20
frametrace analyse DIR
```

Start the client while `record` is running, from a second terminal. `flipgap` needs a recording made with
`--flip-events`. `frametrace <subcommand> --help` gives the full options.

`cargo test` in `src/frametrace` passes 97 tests on this tree (MEASURED, 2026-12-21).

## Check 1: tracer against the test client (2026-12-16)
Six runs: two with the desktop as used, two with HDR off on DP-1, two with the second screen off. Each had 20 s
alternating 8 and 12 ms (planned neighbour difference 4.000 ms) and 20 s steady at 10 ms. The "neighbour difference"
is the change in length from one frame interval to the next. Source: `runs/f2/c2/score.txt`.

**Frame-by-frame match (MEASURED):** 22,800 of 22,800 client presented times were within 0.1 ms of a kernel vblank
time, at most 1.0 us apart. No sequence gaps and no immediate (tearing) flips. Variable refresh was on in 3800 of
3800 to 3803 atomic checks per window; 4 steady windows had 2 or 3 checks without it.

Limits on the match:
- The client's presentation clock and the kernel's vblank event come from one kernel source. The match shows that the
  plumbing works and that the right display controller was read. It is not an independent check of scanout timing.
- The matching takes the nearest vblank for each client frame. It does not penalize extra kernel events, and it
  leaves out frames that were not presented.
- Other CPU jobs (4 cores, no GPU) ran during these runs.

**Neighbour difference, kernel side (MEASURED):**

| Desktop setup | Run | Alternating median | Steady median | Steady p95 |
|---|---|---|---|---|
| As used | 1 | 4.306 ms | 0.276 ms | 0.822 ms |
| As used | 2 | 4.333 ms | 0.322 ms | 1.409 ms |
| HDR off on DP-1 | 1 | 3.978 ms | 0.450 ms | 2.612 ms |
| HDR off on DP-1 | 2 | 4.466 ms | 0.673 ms | 3.218 ms |
| Second screen off | 1 | 4.001 ms | 1.019 ms | 3.371 ms |
| Second screen off | 2 | 4.878 ms | 0.722 ms | 2.081 ms |

**Marks (READ, study notes):**
- The tracer passed its own mark, the frame-by-frame match.
- The planned alternation mark (median 4.0 +- 0.3 ms) was met in 2 of 6 runs. The study's notes attribute the miss to the
  compositor compositing the fullscreen window (the client never got a zero-copy presentation), not to the tracer.
- HDR and the second screen are not shown to be the cause: both variants were worse in the steady phase. Run order and
  load are not excluded.

**Compositor present-to-shown latency (READ, study notes):** median 1.8 to 2.7 ms, p95 2.1 to
4.3 ms, maximum up to 22 ms, varying from frame to frame.

One trace setting did not return to its exact old value: the trace buffer size read 1408 KB (expanded) before and
1410 KB after (kernel page rounding, according to the study's notes).

## Check 2: flip programming to frame start (2026-12-16)
Two runs of 15 s: steady 100 Hz, and alternating 8 and 12 ms. The "gap" is the time from the unlock that ends flip
programming to the next frame start as the kernel reports it. Source: `runs/f5/score.txt`.

| Run | Marks used | Gap median | p1 to p99 spread | Min to max |
|---|---|---|---|---|
| Steady 10 ms | 1400 | 0.470 ms | 5.0 us | 467 to 480 us |
| Alternating 8 / 12 ms | 1400 | 0.471 ms | 4.5 us | 467 to 779 us |

The medians and spreads are MEASURED. The min to max values are MEASURED from the per-flip files
`runs/f5/steady-1-flipgap.csv` and `runs/f5/alt-1-flipgap.csv`.

**The late flips (MEASURED):** in the alternating run, 3 of 1400 flips had gaps of 775.7, 776.3 and 779.1 us, about
306 us above the median. The other 1397 lay between 467.0 and 482.1 us. The study's notes record that all three were on frames of about 12 ms that
came right after frames of about 8 ms, and that the frame interval grew by 300 us and the next one shrank by 300 us
(READ). One more such flip fell in the first second, which is left out.

**Cause: not identified.** Two candidates (INFERRED): a memory or fabric clock switch held in a long blank, or a step
boundary of variable refresh. Neither was tested.

**Interrupt cross-check (MEASURED, `runs/f5/irq-check.txt`):** the frame time reported by the kernel was compared with
the CPU time stamp of the vblank interrupt.

| Run | Unlock to interrupt, median (min to max) | Interrupt to reported frame time, min to max |
|---|---|---|
| Steady | 76.0 us (25.0 to 94.0 us) | 380.8 to 445.1 us |
| Alternating | 99.0 us (26.0 to 347.0 us) | 340.3 to 445.6 us |

In the steady run the two parts move against each other. Their sum is the gap, which spans 5.0 us from p1 to p99 and
12.6 us from minimum to maximum (MEASURED, the per-flip file). One late
flip's interrupt also came late (332 us after the unlock), so that late frame start is taken as real and not a parsing
error (INFERRED).

**What this measurement shows and does not show:**
- It times the unlock to the start of the fixed blank after the front porch. The kernel works that time out from the
  display controller's line counter. It is not light on the panel.
- The firmware flip path (FAMS2) was never hit in these runs, so nothing here describes it.
- Variable refresh was on and no flip was immediate on all 2,800 commits in the two windows (READ, study notes).
- A second display controller, the processor's integrated graphics, also emitted unlock events with the same instance
  number. The tool now separates the two streams. The numbers above are from the rescore, and they did not change.
- The CPU load average was 15 when the run was started, with other jobs on the machine. The study's notes
  record this as possible noise (READ).

The study's notes read the planned mark (gap constant within 100 us on the path used) as passed on the steady run. On a
strict worst-case reading, the alternating run does not meet it, because of the 3 late flips.

## Not run
- Wider frame steps (6 and 14 ms, 5 and 18 ms) with memory-clock logging: not run, no data.
- The in-game pacing test: not run, no data.
