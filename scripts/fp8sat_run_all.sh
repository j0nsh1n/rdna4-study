#!/bin/bash
# N17: run every shader on one driver, each job under the shared GPU lock. Usage: fp8sat_run_all.sh <tag> [env assignments...]
# tag names the output folder runs/fp8sat/<tag>. Refuses to start while a game (wine/proton/gamescope/.exe) runs.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
usage() { echo "usage: $0 <tag> [NAME=value...]   (tag: letters, digits, dot, dash, underscore)" >&2; exit 2; }
[[ ${1:-} =~ ^[A-Za-z0-9_][A-Za-z0-9._-]*$ ]] || usage
# A bare word would become the command that env runs in place of the benchmark.
for a in "${@:2}"; do [[ $a =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || usage; done
# shellcheck source=/dev/null
[[ -r local.env ]] && . ./local.env   # machine settings, git-ignored; see local.env.example
[[ -x build/fp8sat/fp8sat_run ]] || { echo "build/fp8sat/fp8sat_run is missing: build it first" >&2; exit 2; }
want=$(python3 -I -c 'import sys; sys.path.insert(0, "scripts"); import fp8sat_lib as L; print(" ".join(n + o for n in L.SHADERS for o in ("", "_O")))') || exit 2
for s in $want; do
  [[ -s src/study/fp8sat/$s.spv ]] || { echo "src/study/fp8sat/$s.spv is missing: run scripts/gen_fp8sat.py first" >&2; exit 2; }
done
[[ -s src/study/fp8sat/input.bin ]] || { echo "src/study/fp8sat/input.bin is missing: run scripts/gen_fp8sat.py first" >&2; exit 2; }
tag=$1; shift
out=runs/fp8sat/$tag; mkdir -p $out
failed=0
if ps -eo comm | grep -qiE '^(wine|wineserver|wine64|gamescope|.*\.exe)'; then echo "game running, not starting"; exit 9; fi
for s in $(ls src/study/fp8sat/*.spv | xargs -n1 basename | sed 's/\.spv$//'); do
  flock -w 7200 "${STUDY_GPU_LOCK:-runs/gpu.lock}" env "$@" \
    timeout 120 build/fp8sat/fp8sat_run --spv src/study/fp8sat/$s.spv --in src/study/fp8sat/input.bin --dev 9070 --isa $out/$s.isa.txt $EXTRA > $out/$s.out 2> $out/$s.err
  rc=$?
  echo "$s exit $rc"
  [[ $rc -eq 0 ]] || failed=$((failed + 1))
done
[[ $failed -eq 0 ]] || { echo "$failed job(s) did not exit 0" >&2; exit 1; }
