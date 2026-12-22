#!/usr/bin/env bash
# Round 14 A4-p2, arms A, B and D (measurements/round14-a4-expectations.md): the 18 us late group after a quiet spell.
#   A  vkgame chain, body swept 30,000 to 60,000 cycles (the known answer is the 60,000 cell, about 18 us of drain)
#   B  bodies 30,000 / 43,000 / 60,000 with r9_bgread streaming GDDR6 beside them at 2, 8, 32 and 512 work-groups
#   D  bodies 43,000 / 60,000 with gchain_poke.comp, whose spin loop reads a separate poke buffer (binding 3) every
#      ~10 us; the analysis voids arm D unless its listing keeps gchain's check-buffer descriptor loads (amendment 5)
# Every job runs in its own process group under thermal_guard (95 C hotspot / 100 C memory); the slot holds the shared
# GPU lock. vkgame is built from src/vk (since amendment 5 it binds the poke buffer at binding 3 in chain mode, which
# no other shader declares); r9_bgread comes from scripts/round9/build.sh.
#
# Usage: scripts/round14/run_a4.sh [--dry-run]
#   --dry-run  build everything and print the job list; no lock, no GPU.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DRY=0
case "$#:${1:-}" in
    0:) ;;
    1:--dry-run) DRY=1 ;;
    *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac
# shellcheck source=/dev/null
[[ -r $ROOT/local.env ]] && . "$ROOT/local.env"   # machine settings, git-ignored; see local.env.example
LOCK=${STUDY_GPU_LOCK:-$ROOT/runs/gpu.lock}
[[ $LOCK == /* ]] || LOCK=$ROOT/$LOCK   # a relative path is taken from the checkout, as in the other runners
B14=$ROOT/build/round14
BIN=$B14/bin
SPV=$B14/spv
R9BIN=$ROOT/build/round9/bin
export CARGO_TARGET_DIR=$B14/target
GUARD=$CARGO_TARGET_DIR/release/thermal_guard
ANA=$CARGO_TARGET_DIR/release/a4_drain
# Copied from scripts/round13/run_probes.sh (same list, same fault pattern).
GAME_PROCS=(helldivers2.exe HTGame.exe Client-Win64-Sh Cyberpunk2077.e)
FAULT_RE='(amdgpu|\[drm|gfxhub|mmhub).*(page fault|GPU reset|ring [A-Za-z0-9_.]+ timeout|VM_L2_PROTECTION|hang|gpu_recover|\*ERROR\*)|amdgpu.*(timeout|fault)'

build() {
    mkdir -p "$BIN" "$SPV"
    nice -n 10 glslc --target-env=vulkan1.3 -O "$ROOT/src/vk/shaders/gchain.comp" -o "$SPV/gchain.spv"
    spirv-val --target-env vulkan1.3 "$SPV/gchain.spv"
    nice -n 10 glslc --target-env=vulkan1.3 -O -I "$ROOT/src/vk/shaders" "$ROOT/src/round14/shaders/gchain_poke.comp" -o "$SPV/gchain_poke.spv"
    spirv-val --target-env vulkan1.3 "$SPV/gchain_poke.spv"
    nice -n 10 cc -O2 -std=c11 -Wall -Wextra -Wno-missing-field-initializers -I"$ROOT/src/vk" -o "$BIN/vkgame" \
        "$ROOT/src/vk/vkgame.c" "$ROOT/src/vk/vkgame_chain.c" "$ROOT/src/vk/vkgame_share.c" \
        "$ROOT/src/vk/vkgame_burst.c" -lvulkan -lpthread -lm
    (cd "$ROOT/src/round14/thermal_guard" && nice -n 10 cargo build --release -q)
    (cd "$ROOT/src/round14/a4_drain" && nice -n 10 cargo build --release -q)
    [[ -x $R9BIN/r9_bgread ]] || { echo "no $R9BIN/r9_bgread: run scripts/round9/build.sh first" >&2; exit 2; }
}

# One chain condition per body. n and reps are vkgame's defaults (20 dispatches, 200 lists), as p1-body used.
specs() { # specs <prefix> <spv> <body...>
    local pre=$1 spv=$2 b out=""
    shift 2
    for b in "$@"; do out+=" name=${pre}_$b,q=g,bar=b2,body=$b,spv=$spv"; done
    echo "$out"
}

# JOBS lines: name|bg blocks (0 = none)|chain specs
JOBS=(
    "A|0|$(specs quiet gchain.spv 30000 34000 38000 43000 49000 54000 60000)"
    "B2|2|$(specs bg2 gchain.spv 30000 43000 60000)"
    "B8|8|$(specs bg8 gchain.spv 30000 43000 60000)"
    "B32|32|$(specs bg32 gchain.spv 30000 43000 60000)"
    "B512|512|$(specs bg512 gchain.spv 30000 43000 60000)"
    "D|0|$(specs poke gchain_poke.spv 43000 60000)"
)

build
if ((DRY)); then
    printf '%s\n' "${JOBS[@]}"
    "$ANA" selftest
    echo "dry run: built, job list printed, analysis selftest passed; no lock taken, no GPU used"
    exit 0
fi

DRM_DEVICE=
for c in /sys/class/drm/card*; do
    [[ $(cat "$c/device/vendor" 2>/dev/null) == 0x1002 && $(cat "$c/device/device" 2>/dev/null) == 0x7550 ]] && DRM_DEVICE=$c/device && break
done
[[ -n $DRM_DEVICE ]] || { echo "no 1002:7550 card" >&2; exit 2; }
for g in "${GAME_PROCS[@]}"; do
    pgrep -x "$g" >/dev/null 2>&1 && { echo "refused: game process $g is running" >&2; exit 3; }
done
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
((avail_kb >= 8 * 1024 * 1024)) || { echo "refused: $((avail_kb / 1024)) MiB available, floor 8 GiB" >&2; exit 3; }
"$GUARD" --once

RUN=$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)-a4
mkdir -p "$RUN"
exec 9>"$LOCK"
echo "waiting for the GPU lock $LOCK"
flock -w 600 9 || { echo "lock not free after 600 s" >&2; exit 3; }
# Up to 10 minutes may have passed: a game may have started, memory or temperatures may have changed.
for g in "${GAME_PROCS[@]}"; do
    pgrep -x "$g" >/dev/null 2>&1 && { echo "refused after the lock wait: game process $g is running" >&2; exit 3; }
done
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
((avail_kb >= 8 * 1024 * 1024)) || { echo "refused after the lock wait: $((avail_kb / 1024)) MiB available" >&2; exit 3; }
"$GUARD" --once || { echo "refused after the lock wait: thermal_guard --once failed" >&2; exit 4; }
T_START=$(date '+%Y-%m-%d %H:%M:%S')
# The memory clock comes from gpu_metrics current_uclk (bytes 58-59, as r9_lat reads it): pp_dpm_mclk marks only its
# listed levels and shows nothing at 1408 MHz (scheduling-and-clocks.md, the memory-clock item).
# Never fails: under set -e a failed read inside the poller would end the poller instead of writing "none". Bytes 58-59
# hold current_uclk only in gpu_metrics format 1.3 (bytes 2-3, as r9_sampler checks); any other format reads as "none".
uclk() {
    local fmt
    fmt=$(od -An -tu1 -j2 -N2 "$DRM_DEVICE/gpu_metrics" 2>/dev/null | tr -s ' ' || true)
    [[ $fmt == ' 1 3' ]] || return 0
    od -An -tu2 -j58 -N2 "$DRM_DEVICE/gpu_metrics" 2>/dev/null | tr -dc '0-9' || true
}
state() { echo "$1 $(date -Is) level=$(cat "$DRM_DEVICE/power_dpm_force_performance_level") uclk=$(uclk)" >>"$RUN/state.txt"; }
state start
cat /proc/loadavg >"$RUN/loadavg-start.txt"

group_left() { pgrep -g "$1" >/dev/null 2>&1; }
# Stops a job's whole process group: TERM, a grace period, then KILL. Returns non-zero if anything survives.
stop_group() {
    local g=$1
    group_left "$g" || return 0
    kill -TERM -- "-$g" 2>/dev/null
    for _ in $(seq 1 50); do group_left "$g" || return 0; sleep 0.1; done
    kill -KILL -- "-$g" 2>/dev/null
    for _ in $(seq 1 30); do group_left "$g" || return 0; sleep 0.1; done
    echo "process group $g still running after KILL" >&2
    return 1
}
jpid='' mpid=''
# shellcheck disable=SC2329  # run by the EXIT trap
on_exit() {
    if [[ -n $mpid ]]; then kill "$mpid" 2>/dev/null || true; fi
    if [[ -n $jpid ]] && group_left "$jpid"; then
        echo "runner ending with job group $jpid still running: stopping it" >&2
        stop_group "$jpid"
    fi
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

rc=0
for job in "${JOBS[@]}"; do
    IFS='|' read -r name blocks spec <<<"$job"
    mkdir -p "$RUN/$name"
    state "before $name"
    # The memory clock during the job, every 20 ms: arm B must show whether the reader also raised it. A failed read
    # writes "<ns> none", which the analysis counts against the job. It holds no lock fd, so a runner killed outright
    # does not leave the lock with this endless loop.
    (while :; do u=$(uclk); echo "$(date +%s%N) ${u:-none}"; sleep 0.02; done) >"$RUN/$name/mclk.txt" 2>/dev/null 8>&- 9>&- &
    mpid=$!
    # The job and its background reader share one process group (timeout --foreground stays in it), so the guard's
    # TERM and KILL reach every process. The job keeps the lock fd: a GPU process that survives every stop keeps the
    # lock until it exits, so no other GPU job can start beside it.
    # shellcheck disable=SC2016
    setsid bash -c '
        set -u
        run=$1 name=$2 blocks=$3 spec=$4 bin=$5 spv=$6 r9=$7
        bgpid=
        if ((blocks > 0)); then
            # Bounded too: the reader only sets a flag on TERM, and a stuck driver call never reads it.
            timeout --foreground -k 10 70 "$r9/r9_bgread" 60 "$run/$name/bg.ready" "$blocks" >"$run/$name/bg.out" 2>&1 &
            bgpid=$!
            for _ in $(seq 1 100); do [[ -e $run/$name/bg.ready ]] && break; sleep 0.05; done
            [[ -e $run/$name/bg.ready ]] || { echo "background reader never became ready" >&2; kill "$bgpid"; exit 7; }
        fi
        echo "chain_start_ns=$(date +%s%N)" >"$run/$name/window.txt"
        # shellcheck disable=SC2086
        VKG_OUT=$run/$name VKG_SPV=$spv VKG_TAG=$name timeout --foreground -k 10 120 "$bin/vkgame" chain $spec
        r=$?
        echo "chain_end_ns=$(date +%s%N)" >>"$run/$name/window.txt"
        if [[ -n $bgpid ]]; then
            # The reader must still be streaming when the chain ends, or part of the chain ran without it.
            if kill -0 "$bgpid" 2>/dev/null; then echo "bg_alive_at_end=1"; else echo "bg_alive_at_end=0"; fi >>"$run/$name/window.txt"
            kill -TERM "$bgpid" 2>/dev/null
            wait "$bgpid"
            echo "bg_rc=$?" >>"$run/$name/window.txt"
        fi
        exit $r
    ' _ "$RUN" "$name" "$blocks" "$spec" "$BIN" "$SPV" "$R9BIN" >"$RUN/$name.log" 2>&1 &
    jpid=$!
    grc=0
    "$GUARD" --pid "$jpid" --group --run-dir "$RUN/$name" --log "$RUN/$name/temps.csv" --interval-ms 100 || grc=$?
    survivor=0
    if ((grc != 0)); then
        # A thermal stop, or a guard that failed: either way nothing of this job may keep running.
        stop_group "$jpid" || survivor=1
    fi
    jrc=0
    ((survivor)) || wait "$jpid" || jrc=$?
    if ((!survivor)) && group_left "$jpid"; then
        echo "job $name: group still has members after the leader ended; stopping them" | tee -a "$RUN/jobs.txt"
        stop_group "$jpid" || survivor=1
    fi
    if ((survivor)); then
        # Something survived KILL (a hung driver call). Start nothing more and leave without unlocking: the survivor
        # still holds the lock fd, so the lock stays taken until it is gone.
        echo "job $name: process group $jpid survived KILL; ending the slot with the lock still held by it" | tee -a "$RUN/jobs.txt"
        ps -o pid,stat,wchan:32,args -g "$jpid" >>"$RUN/jobs.txt" 2>&1 || true
        state "survivor $name"
        jpid=''
        exit 4
    fi
    # A poller that ended early leaves a hole in mclk.txt, which the analysis treats as an unknown clock; say so here too.
    [[ $(ps -o stat= -p "$mpid" 2>/dev/null) == [^Z]* ]] || state "mclk poller ended early in $name"
    # set -e: a killed poller and its exit status are expected here.
    kill "$mpid" 2>/dev/null || true
    wait "$mpid" 2>/dev/null || true
    mpid=''
    jpid=''
    state "after $name"
    echo "JOB $name exit=$jrc guard=$grc" | tee -a "$RUN/jobs.txt"
    if ((grc != 0)); then
        echo "guard exit $grc in $name (4 = thermal stop or unreadable sensor): ending the slot" | tee -a "$RUN/jobs.txt"
        rc=4
        break
    fi
    ((jrc == 0)) || rc=1
    sleep 2
done
state end
# The lock is not unlocked by hand (flock -u would free it for every holder of this description). It goes when the
# last process holding fd 9 exits: this script, after every job group was checked empty.
exec 9>&-

journalctl -k --since "$T_START" --no-pager >"$RUN/kern_full.log" 2>&1 || true
grep -Ei "$FAULT_RE" "$RUN/kern_full.log" >"$RUN/faults.log" || true
if [[ -s $RUN/faults.log ]]; then
    echo "kernel faults during the slot:" && cat "$RUN/faults.log"
    rc=5
fi
# A thermal stop (4) or a kernel fault (5) outranks an analysis failure, so rc only moves from 0 to 1 here.
"$ANA" analyse "$RUN" | tee "$RUN/analysis.txt" || { ((rc != 0)) || rc=1; }
"$ANA" analyse "$RUN" --relabel quiet_30000=quiet_60000 >"$RUN/analysis-break.txt" || { ((rc != 0)) || rc=1; }
# The break only counts as caught if the unbroken analysis passed X1 in the first place.
if grep -q "^VERDICT X1 PASS" "$RUN/analysis.txt" && grep -q "^VERDICT X1 FAIL" "$RUN/analysis-break.txt"; then
    echo "analysis break caught: X1 fails with the 30,000 cell relabelled"
else
    echo "analysis break NOT caught, or X1 did not pass unbroken (see analysis.txt and analysis-break.txt)"
    ((rc != 0)) || rc=1
fi
echo "run folder: $RUN (exit $rc)"
exit "$rc"
