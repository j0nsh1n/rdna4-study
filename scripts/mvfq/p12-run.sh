#!/usr/bin/env bash
# Build p12_net1 (CU mode, as in the P13 build line) and run the strict listing check (no GPU) on the
# device code object extracted from this build. For each double-buffered kernel: at least (d+1)*b*2
# global_load_b128 before the first v_wmma, no s_wait_loadcnt(_dscnt)? 0 drain before that WMMA, and
# no wait0 at/after the first WMMA with more than one batch's worth (b*W) of WMMAs after it (the
# compiler's final-batch wait, and the mode-2 epilogue drain, have at most one batch after them). Every
# kernel symbol in the code object is also scanned whole-kernel for scratch_load/scratch_store.
# Exits non-zero on any failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROCM="${ROCM:-$HOME/.local/opt/rocm-10.2.0}"
HIPCC="${HIPCC:-$ROCM/bin/hipcc}"
OBJDUMP="${OBJDUMP:-$ROCM/llvm/bin/llvm-objdump}"
OUT=runs/mvfq/p12
mkdir -p "$OUT"
echo "build: $HIPCC -isystem $ROCM/include --offload-arch=gfx1201 -mcumode -O3 -std=c++17 src/study/p12_net1.hip -o $OUT/p12_net1"
"$HIPCC" -isystem "$ROCM/include" --offload-arch=gfx1201 -mcumode -O3 -std=c++17 -Wall -DHARNESS_ARCH='"gfx1201"' \
    src/study/p12_net1.hip -o "$OUT/p12_net1" 2> "$OUT/build.log" || { cat "$OUT/build.log"; exit 1; }
if [ -s "$OUT/build.log" ]; then echo "compiler output:"; cat "$OUT/build.log"; fi
rm -f "$OUT"/p12_net1*.hip-amdgcn-amd-amdhsa--gfx1201 "$OUT"/p12_net1*.host-*
"$OBJDUMP" --offloading "$OUT/p12_net1" >/dev/null
CO="$(ls "$OUT"/p12_net1*.hip-amdgcn-amd-amdhsa--gfx1201 2>/dev/null | head -1)"
if [ -z "$CO" ] || [ ! -f "$CO" ] || [ "$CO" -ot "$OUT/p12_net1" ]; then
    echo "LISTING FAIL: no fresh device code object from this build (CO='$CO')"
    exit 1
fi
"$OBJDUMP" -d --mcpu=gfx1201 "$CO" > "$OUT/listing.txt"
python3 -I - "$OUT/listing.txt" <<'PYEOF'
import re, sys
text = open(sys.argv[1]).read().splitlines()
kernels = []
cur = None
for line in text:
    m = re.match(r"^[0-9a-f]+ <(.+)>:\s*$", line)
    if m:
        cur = (m.group(1), [])
        kernels.append(cur)
    elif cur is not None:
        cur[1].append(line)

def find(base):
    for name, lines in kernels:
        if base in name:
            return name, lines
    return None, []

LOAD = re.compile(r"\bglobal_load_b128\b")
WAIT0 = re.compile(r"\bs_wait_loadcnt(?:_dscnt)?\s+(?:0x)?0\b")
SCRATCH = re.compile(r"\bscratch_(?:load|store)_")
WMMA = re.compile(r"\bv_wmma")
failures = 0

# Prove the scratch regex matches real instruction spellings (underscore is a word char, so a trailing
# \b after load/store would never match scratch_load_b32).
for sample in ("scratch_load_b32 v1, v2, s0", "scratch_store_b64 v1, v2, s0"):
    hit = bool(SCRATCH.search(sample))
    print(f"LISTING regex_selftest {sample.split()[0]} {'MATCH' if hit else 'NOMATCH'}")
    if not hit:
        failures += 1

def scan(lines, batch_wmma):
    widx = [i for i, ln in enumerate(lines) if WMMA.search(ln)]
    scratch = sum(1 for ln in lines if SCRATCH.search(ln))
    if not widx:
        return 0, 0, 0, -1, scratch, False
    before = lines[:widx[0]]
    loads = sum(1 for ln in before if LOAD.search(ln))
    wait0_before = sum(1 for ln in before if WAIT0.search(ln))
    drains = 0
    max_after = -1
    for i in range(widx[0], len(lines)):
        if WAIT0.search(lines[i]):
            after = sum(1 for j in widx if j > i)
            max_after = max(max_after, after)
            if after > batch_wmma:
                drains += 1
    return loads, wait0_before, drains, max_after, scratch, True

for base, b, d, w in [
    ("k_db_b2d1", 2, 1, 2), ("k_db_b2d2", 2, 2, 2), ("k_db_b4d1", 4, 1, 2), ("k_db_b4d2", 4, 2, 2),
    ("k_dbm2_b4d1", 4, 1, 2), ("k_dbpf_b4d1", 4, 1, 2), ("k_dbm2pf_b4d1", 4, 1, 2),
    ("k_dbw16_b4d1", 4, 1, 16), ("k_dbw16_b4d2", 4, 2, 16), ("k_dbw32_b4d1", 4, 1, 32), ("k_dbw32_b4d2", 4, 2, 32),
]:
    for n in (16, 32):
        name, lines = find(f"{base}_n{n}")
        if name is None:
            print(f"LISTING {base}_n{n} notfound")
            failures += 1
            continue
        loads, wait0_before, drains, max_after, scratch, has_wmma = scan(lines, b * w)
        need = (d + 1) * b * 2
        ok = has_wmma and loads >= need and wait0_before == 0 and drains == 0 and scratch == 0
        if not ok:
            failures += 1
        print(f"LISTING {base}_n{n} loads_b128_before_first_wmma {loads} need {need} "
              f"wait0_before_first_wmma {wait0_before} drains {drains} "
              f"max_wmma_after_wait0 {max_after} batch_wmma {b * w} scratch {scratch} "
              f"{'yes' if ok else 'no'}")

# Every device kernel symbol in the code object, scanned whole-kernel for scratch.
for name, lines in kernels:
    m = re.match(r"^_Z\d+(k_[A-Za-z0-9_]*)", name)
    if not m:
        continue
    scratch = sum(1 for ln in lines if SCRATCH.search(ln))
    ok = scratch == 0
    if not ok:
        failures += 1
    print(f"LISTING kernel {m.group(1)} scratch {scratch} {'yes' if ok else 'no'}")

print(f"LISTING failures {failures}")
sys.exit(1 if failures else 0)
PYEOF
