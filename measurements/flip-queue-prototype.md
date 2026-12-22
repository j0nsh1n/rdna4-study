# Flip queue prototype, one frame ahead (test only)

**The prototype has been built and compile-checked but has never been booted on the card, so nothing here is a
measurement of the flip queue.**

Target: RX 9070 XT, Linux 7.3.8. Labels: MEASURED (a run on the card or a tool run, with its file), READ (taken from
source code, documentation or a log), INFERRED (reasoning from the first two).

## What it is (READ)
A program says "show this frame at time T". The driver sets the length of the frame now on screen so that it ends at
T. The pieces:

- **Kernel patch**, `patches/linux/0001-drm-amd-display-test-only-FLIPQ_TARGET_NS-show-at-ti.patch`. Off unless booted
  with `amdgpu.flipq=1`. It adds a one-shot `FLIPQ_TARGET_NS` property to each display controller (CRTC). A flip that
  carries a target makes the current frame's minimum and maximum length the same value. The next frame-start
  interrupt puts the normal variable refresh range back. Every commit with a target leaves one `amdgpu_dm_flipq` trace
  event saying what was done.
- **Test client**, `src/kmsflip` (C). It runs on a text console with no compositor, takes the display with variable
  refresh on, flips between two plain buffers and puts the display back on exit.
- **Scorer**, `frametrace flipq` (Rust), which checks a `kmsflip` run against a trace.

The patch guards the write. It gives up if a frame boundary could fall between its checks and the write, if the
scanout position disagrees with the frame start time, or if the frame is too far along or would end too soon. The
write is made with a kernel lock held and interrupts off.

## Why a prototype
In the 7.3.8 tree the study read, the AMD display driver had no flip queue that a program could call, and its firmware
interface had no command with a show time (READ). That tree carried a distribution's patches, and mainline was not
compared.

The open question the prototype is built to answer (READ, design plan): does a frame-length write made in the middle of
a frame change the frame on screen, or only the next one? The source code reads both ways. There are four
possibilities:

| Case | The write ... | What it means for the design |
|---|---|---|
| H0 | acts on the frame on screen | holds |
| H1 | takes effect at the next frame start | breaks; a fallback design is described |
| H2 | is ignored or overridden by firmware | breaks on that route |
| H3 | acts on this frame only if made before some line | holds, with a limit on how late a program may commit |

Numbers the plan works from, none confirmed by a run:

- READ from the DP-1 monitor's EDID: the 360 Hz mode has 2720 pixel clocks per line at a 1690 MHz pixel clock, and
  1726 lines per frame with 3 lines of front porch.
- INFERRED from those: one line is 1609.5 ns; the shortest frame is 1726 lines or 2.778 ms; the longest (48 Hz) is
  about 12,944 lines or 20.8 ms.
- The prototype skips a request once scanout has reached line 1701, about 2.28 ms after the picture starts. This
  cut-off is the prototype's own default, not a measured firmware limit: 1726 lines, minus the 3 lines of front
  porch, minus 22 lines for a 35 us allowance. The allowance is the patch parameter `flipq_keepout_us`, and 35 us
  is the programming delay AMD's display code uses in its own timing sums (READ, driver source). Whether the
  firmware observes the same line is open; hypothesis H3 covers it.

## Planned tests (none run)
Three arms:

- `early`: commit 1 ms after the frame start with no target. The control for "target ignored".
- `hw`: the same commit time, with a target.
- `sw`: sleep until the target minus a lead, then commit with no target. This is today's method.

First a gate stage answers H0 to H3: a single long request among plain flips, then every frame requested with five
different lengths. Only if the answer is H0 (or H3 with a workable cut-off) do five scoring patterns follow, from
steady frames near the shortest length to frames near the longest. Two boots are planned: one in the normal firmware
state and one with a debug mask that makes the writes go straight to the registers.

Planned pass marks for the `hw` arm (not results):

1. At least 99 % of expected frames within 20 us of the requested length.
2. Median absolute show-time error at most 20 us.
3. No early frame start from any source.
4. No display hang, no stop rule tripped, and a complete run.

The scorer's exact hit conditions and its allowance for an early start are in the `flipq` help text in
`src/frametrace/src/main.rs`.

The gate is undecided, not passed, with fewer than 50 requested frames, more than 3 % ties, or no single outcome at
95 %. A late or ignored write means stop and report.

## State of the work (READ, study log)
- The patched kernel (release 7.3.8-flipq) builds with no warnings. The patch changes six driver files.
- The built image boots in QEMU with the planned kernel options, and the trace event there carries the 23 fields the
  scorer expects. QEMU has no AMD display hardware, so the flip queue path itself did not run.
- Never booted on the card. `kmsflip`, the property and the scorer have not run on real hardware or on a real trace.
- Outside review: the review gate is not passed. The kernel patch went through four rounds and two objections stand:
  the timing write waits with interrupts off under the event lock, and a failed first restore leaves one more frame at
  the fixed length. The scorer went through five rounds; the fixes for the last round's six findings were checked by
  the author only. The client had one round.
- The scorer's early-start limit is half a scanline plus 1 us, which one review called tight. The scorer also reports
  the earliest show error so a near miss is visible.
- The scorer is not hardened against a hand-edited trace.
- The install and run scripts are specific to one machine and are not published.

## Known risks
- A display driver hang or a black screen. The firmware command waits with interrupts off, up to 100 ms.
- A kernel that hangs at boot.
- Damage to the file system after a hard reset.
- Display settings (variable refresh, HDR, mode) that differ after a run.
- A second graphics device also emits frame-start events. The scorer splits the streams; the plan says to check the
  first real trace for stray lines before trusting a score.

Not covered even by the planned tests: real light on the panel (no sensor), compositors, games and Wayland clients,
the firmware flip path, other monitors and modes, suspend and resume, long runs.

## How to try it

> **Warning.** This is a test-only patch for a display driver. It is not for upstream and it is untested on hardware.
> A wrong timing write can leave a black screen until a reboot. The study plans to install its test kernel as extra
> one-time boot entries next to the normal kernel, with the normal kernel staying the default.

1. Apply the patch to Linux 7.3.8 and build. It was made against a 7.3.8 tree carrying a distribution's patches; it
   was not tried on a plain upstream tree.
2. Boot with `amdgpu.flipq=1`.
3. Build the client with `src/kmsflip/build.sh`. `kmsflip --self-test` checks the scheduling rules without opening a
   device.
4. Run it from a text console, for example `kmsflip --arm hw --card /dev/dri/card1 --connector DP-1`. Check your card
   and connector names first. `kmsflip --help` lists the options.
5. To score a run, record it and then score the recording. `record` clears the kernel's shared trace buffer, so
   read the warning on the [tracer page](frame-pacing-tracer.md) first. Then record with
   `frametrace record --out DIR --flipq-event` (as root) and run
   `frametrace flipq DIR --kmsflip FILE --mode gate` or `--mode score`.
