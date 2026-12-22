#!/bin/bash
# N17b: compile the fp8sat shaders with the offline LLPC bundled in Radeon GPU Analyzer and list, per shader, the
# order of FP16_OVFL mode writes (HW_REG_WAVE_MODE bit 23), clamps and FP8 conversions. Static ISA only; nothing runs.
# Usage: scripts/fp8sat_rga.sh <rga folder, e.g. toolchains/rga/rga-2.15.0.30> [out=build/fp8sat/rga]
set -euo pipefail
RGA=${1:?rga folder}; OUT=${2:-build/fp8sat/rga}
SPV=build/fp8sat/spv
mkdir -p "$OUT" "$SPV"
python3 scripts/gen_fp8sat.py "$SPV" >/dev/null
for f in "$SPV"/*.spv; do
  n=$(basename "$f" .spv)
  "$RGA/rga" -s vk-offline -c gfx1201 --comp "$f" --isa "$OUT/$n.isa" >/dev/null
  printf '%s: ' "$n"
  sed 's#//.*##' "$OUT/gfx1201_${n}_comp.isa" \
    | grep -o -E 'hwreg\(HW_REG_WAVE_MODE, 23, 1\), [01]|v_cvt_pk_fp8_f32 v[0-9]+|v_maxmin_num_f32|s_cbranch_[a-z0-9]+|s_branch|^L[0-9]+:|s_and_not1_saveexec|s_or_b64 exec' \
    | sed -e 's/hwreg(HW_REG_WAVE_MODE, 23, 1), /OVFL=/' -e 's/v_cvt_pk_fp8_f32 /CVT(/' -e 's/^CVT(\(.*\)/CVT(\1)/' -e 's/v_maxmin_num_f32/CLAMP/' | tr '\n' ' '
  echo
done
