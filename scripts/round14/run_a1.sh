#!/usr/bin/env bash
# Round 14 A1 slot: the memory-clock ladder (measurements/round14-a1-expectations.md).
#   scripts/round14/run_a1.sh            the real run: GPU, under the shared lock and the thermal guard
#   scripts/round14/run_a1.sh --dry-run  everything with stub programs and a fake sysfs: no lock, no GPU
#   add --b2b to either: follow-up F (expectations amendment 2), Part A's command and the single-size chase back to back
#   --repeats N (1 to 20, default 3): how many times each rung (ladder) or command (b2b) runs in the real run
# Needs build/round9/bin/{r9_lat,r9_bw,r9_sampler}; build them with scripts/round9/build.sh (not done here).
# Exit: 0 done, 2 refused or setup error, 4 thermal guard stop or kernel faults, 6 lock timeout, else the ladder's or the analysis's code.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export CARGO_TARGET_DIR="$ROOT/build/round14/target"
# shellcheck source=/dev/null
[[ -r $ROOT/local.env ]] && . "$ROOT/local.env"   # machine settings, git-ignored; see local.env.example
LOCK="${STUDY_GPU_LOCK:-$ROOT/runs/gpu.lock}"
BIN="$ROOT/build/round9/bin"
FAULT_RE='(amdgpu|\[drm|gfxhub|mmhub).*(page fault|GPU reset|ring [A-Za-z0-9_.]+ timeout|VM_L2_PROTECTION|hang|gpu_recover|\*ERROR\*)|amdgpu.*(timeout|fault)'
GAME_PROCS=(helldivers2.exe HTGame.exe Client-Win64-Sh Cyberpunk2077.e)
MIN_AVAIL_KB=$((8 * 1024 * 1024))

DRY=0
PLAN=ladder
REPEATS=3
usage() { echo "usage: $0 [--dry-run] [--b2b] [--repeats N]" >&2; exit 2; }
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --b2b) PLAN=b2b ;;
        --repeats) [ $# -ge 2 ] || usage; REPEATS=$2; shift ;;
        *) usage ;;
    esac
    shift
done
[[ "$REPEATS" =~ ^[1-9][0-9]?$ ]] && [ "$REPEATS" -le 20 ] || usage
# The ladder's analysis and Break 2, or follow-up F's analysis and its informational break.
ANALYSE=analyse
BREAK_RE='^BREAK2 .*: PASS'
if [ "$PLAN" = b2b ]; then
    ANALYSE=analyse-b2b
    BREAK_RE='^BREAK '
fi

nice cargo build --release --quiet -j6 --manifest-path src/round14/thermal_guard/Cargo.toml
nice cargo build --release --quiet -j6 --manifest-path src/round14/a1_ladder/Cargo.toml
GUARD="$CARGO_TARGET_DIR/release/thermal_guard"
LADDER="$CARGO_TARGET_DIR/release/a1_ladder"

avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if [ "$avail_kb" -lt "$MIN_AVAIL_KB" ]; then
    echo "ABORT: only $((avail_kb / 1024)) MiB available, need $((MIN_AVAIL_KB / 1024)) MiB" >&2
    exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN="$ROOT/runs/$STAMP-a1"

if [ "$DRY" -eq 1 ]; then
    A1_GUARD="$GUARD" "$LADDER" selftest
    "$LADDER" run --dry-run --plan "$PLAN" --bin "$BIN" --guard "$GUARD" --out "$RUN" --repeats 2
    # b2b: the stub's 250 cycles fail the control on purpose, which the analysis reports with exit 0.
    "$LADDER" "$ANALYSE" "$RUN"
    "$LADDER" "$ANALYSE" "$RUN" --shift-sampler-ms 2000 | grep "$BREAK_RE"
    echo "dry-run done: $RUN"
    exit 0
fi

for g in "${GAME_PROCS[@]}"; do
    if pgrep -x "$g" >/dev/null 2>&1; then
        echo "ABORT: active game process detected ($g)" >&2
        exit 2
    fi
done
for b in r9_lat r9_bw r9_sampler; do
    if [ ! -x "$BIN/$b" ]; then
        echo "ABORT: $BIN/$b is missing; build it with scripts/round9/build.sh" >&2
        exit 2
    fi
done

"$GUARD" --once

mkdir -p "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock -w 600 9 || { echo "ABORT: timed out waiting 600s for GPU lock $LOCK" >&2; exit 6; }
# Up to 10 minutes may have passed: a game may have started, memory or temperatures may have changed.
for g in "${GAME_PROCS[@]}"; do
    pgrep -x "$g" >/dev/null 2>&1 && { echo "ABORT after the lock wait: game process $g is running" >&2; exit 2; }
done
avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
[ "$avail_kb" -ge "$MIN_AVAIL_KB" ] || { echo "ABORT after the lock wait: $((avail_kb / 1024)) MiB available" >&2; exit 2; }
"$GUARD" --once || { echo "ABORT after the lock wait: thermal_guard --once failed" >&2; exit 2; }

mkdir -p "$RUN"
echo "T_START=$(date '+%Y-%m-%d %H:%M:%S')" | tee "$RUN/meta.txt"
echo "r9_lat sha256 $(sha256sum "$BIN/r9_lat" | cut -d' ' -f1)" | tee -a "$RUN/meta.txt"
echo "loadavg at start: $(cat /proc/loadavg)" | tee -a "$RUN/meta.txt"
echo "plan $PLAN repeats $REPEATS" | tee -a "$RUN/meta.txt"
fault_count() { journalctl -k -b --no-pager 2>/dev/null | grep -Eic "$FAULT_RE" || true; }
faults_before=$(fault_count)
echo "kernel fault lines before: $faults_before" | tee -a "$RUN/meta.txt"

rc=0
"$LADDER" run --plan "$PLAN" --bin "$BIN" --guard "$GUARD" --out "$RUN" --repeats "$REPEATS" || rc=$?

journalctl -k -b --no-pager >"$RUN/kern_full.log" 2>&1 || true
grep -Ei "$FAULT_RE" "$RUN/kern_full.log" >"$RUN/faults.log" || true
faults_after=$(fault_count)
echo "kernel fault lines after: $faults_after" | tee -a "$RUN/meta.txt"
if [ "$faults_after" -gt "$faults_before" ]; then
    echo "AMDGPU_FAULTS_FOUND ($faults_before -> $faults_after), see $RUN/faults.log" | tee -a "$RUN/meta.txt" >&2
    [ "$rc" -eq 0 ] && rc=4
fi

arc=0
"$LADDER" "$ANALYSE" "$RUN" >"$RUN/analysis.txt" 2>&1 || arc=$?
cat "$RUN/analysis.txt"
# Break 2 (expectations): the sampler shifted by 2 s must change point labels, or the labelling does not read its window.
# For b2b (amendment 2) the line is informational and only has to be printed.
"$LADDER" "$ANALYSE" "$RUN" --shift-sampler-ms 2000 >"$RUN/analysis-break2.txt" 2>&1 || true
if grep -q "$BREAK_RE" "$RUN/analysis-break2.txt"; then
    grep '^BREAK' "$RUN/analysis-break2.txt"
else
    echo "Break 2 not caught (see analysis-break2.txt)"
    [ "$arc" -eq 0 ] && arc=1
fi
echo "run folder $RUN (ladder exit $rc, analysis exit $arc)"
[ "$rc" -ne 0 ] && exit "$rc"
exit "$arc"
