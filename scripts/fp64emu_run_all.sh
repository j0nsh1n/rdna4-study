#!/bin/bash
# Runs the fp64emu test plan; each job takes the shared GPU lock on its own.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO" || exit 2
[[ -r $REPO/local.env ]] && . "$REPO/local.env"   # machine settings, git-ignored; see local.env.example
export PATH=${ROCM_PATH:-$HOME/.local/opt/rocm}/bin:$PATH
LK=${STUDY_GPU_LOCK:-$REPO/runs/gpu.lock}
[[ -x build/fp64emu/fp64emu ]] || { echo "build/fp64emu/fp64emu is missing: build it first (measurements/fp64-emulation.md)" >&2; exit 2; }
mkdir -p runs/fp64emu
OUT=runs/fp64emu
BAD=0
job() { # name args...
  local name=$1 rc; shift
  echo "=== $(date +%T) $name: $*" | tee -a $OUT/all.log
  HIP_VISIBLE_DEVICES=0 flock -w 7200 "$LK" timeout 900 nice -n 5 build/fp64emu/fp64emu "$@" > $OUT/$name.log 2>&1
  rc=$?
  echo "rc=$rc" >> $OUT/$name.log
  tail -n 1 $OUT/$name.log | tee -a $OUT/all.log
  grep -E "VERDICT" $OUT/$name.log | tee -a $OUT/all.log
  # The break job must exit 1 with the caught verdict; every other job must exit 0 and print no failing verdict.
  if [[ $name == break_* ]]; then
    [[ $rc -eq 1 ]] && grep -qxF "VERDICT: FAIL (perturbation caught)" $OUT/$name.log ||
      { BAD=$((BAD + 1)); echo "BAD $name: rc=$rc, the break was not caught cleanly" | tee -a $OUT/all.log; }
  elif [[ $rc -ne 0 ]] || grep -q "VERDICT: FAIL" $OUT/$name.log; then
    BAD=$((BAD + 1)); echo "BAD $name: rc=$rc" | tee -a $OUT/all.log
  fi
}
for s in 512 1024; do for n in 8 12 14 16; do for inp in uniform skew8 skew24 skew48; do
  job check_${s}_n${n}_${inp} $s $s $s $n $inp --check --reps 3
done; done; done
job break_n16_uniform_512 512 512 512 16 uniform --break --reps 3
for n in 14 16; do for K in 256 512 1024 2048 4096; do
  job speed_4096_K${K}_n${n} 4096 4096 $K $n uniform --reps 15
done; done
echo "=== done $(date +%T), $BAD bad job(s)" | tee -a $OUT/all.log
[[ $BAD -eq 0 ]]
