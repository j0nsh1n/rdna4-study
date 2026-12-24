#!/usr/bin/env bash
# P13: build p13_srcsched with --save-temps into runs/mvfq/p13/, disassemble the gfx1201 code object,
# and print per-variant loop counts (v_wmma, each load kind, v_add_co, every non-WMMA vector instruction,
# s_wait_loadcnt immediates with their loop positions) plus whether every load of step k+S-1 sits before
# the first WMMA of step k (early_loads yes/no). The WMMA loop is the smallest backward branch whose body
# contains v_wmma; if there is none, this script fails instead of falling back to the whole kernel.
# early_loads is checked on the loop body in register terms: for each load, the next WMMA group that
# reads its destination register must be S-1 groups after the load (S = register sets of that kernel);
# a load sunk behind its own step's WMMA group gives S-2, and a load inside a WMMA group fails.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=runs/mvfq/p13
mkdir -p "$OUT"

# Heavy-job floor: wait until at least 8 GB is available, then abort rather than build below it.
avail_gb() { free -g | awk '/^Mem:/ {print $7}'; }
tries=0
while [ "$(avail_gb)" -lt 8 ] && [ "$tries" -lt 60 ]; do
    sleep 10
    tries=$((tries + 1))
done
if [ "$(avail_gb)" -lt 8 ]; then
    echo "ERROR: only $(avail_gb) GB available after waiting; below the 8 GB floor, aborting build" >&2
    exit 1
fi
rm -f "$OUT"/p13_srcsched.hip-*.gfx1201.img

(cd "$OUT" && ~/.local/opt/rocm-10.2.0/bin/hipcc -isystem ~/.local/opt/rocm-10.2.0/include \
    --offload-arch=gfx1201 -mcumode -O3 -std=c++17 \
    -DHARNESS_ARCH='"gfx1201"' --save-temps -o p13_srcsched ../../../src/study/p13_srcsched.hip) \
    2> "$OUT/build.log"
if [ -s "$OUT/build.log" ]; then
    echo "BUILD LOG (warnings/errors):"
    cat "$OUT/build.log"
fi

set -- "$OUT"/p13_srcsched.hip-*.gfx1201.img
if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    echo "ERROR: expected exactly one gfx1201 code object from this build, found $# candidate(s)" >&2
    exit 1
fi
IMG=$1
~/.local/opt/rocm-10.2.0/llvm/bin/llvm-objdump -d --mcpu=gfx1201 "$IMG" > "$OUT/p13.dis"
echo "disassembly: $OUT/p13.dis (from $IMG)"

python3 - "$OUT/p13.dis" <<'PY'
import re, sys

path = sys.argv[1]
lines = open(path).read().splitlines()

# Split into kernel sections by "<symbol>:" label lines.
sections = []  # (symbol, [lines])
cur = None
for ln in lines:
    m = re.match(r'^[0-9a-f]+ <([^>]+)>:\s*$', ln)
    if m:
        cur = (m.group(1), [])
        sections.append(cur)
    elif cur is not None:
        cur[1].append(ln)

addr_re = re.compile(r'//\s*([0-9a-fA-F]{8,}):')
branch_re = re.compile(r'<[^>]+?\+0x([0-9a-fA-F]+)>')

def regstart(tok):
    m = re.search(r'v\[(\d+)', tok)
    if m:
        return int(m.group(1))
    m = re.search(r'[, ]v(\d+)\b', tok)
    return int(m.group(1)) if m else None

failures = 0
for sym, body in sections:
    m = re.search(r'p13_v(\d+)ILi(\d+)EE', sym)
    if not m:
        continue
    V, S = int(m.group(1)), int(m.group(2))
    instrs = []  # (addr, text, raw line; branch targets live in the trailing comment)
    for ln in body:
        a = addr_re.search(ln)
        if a:
            text = ln.split('//')[0].strip()
            instrs.append((int(a.group(1), 16), text, ln))
    if not instrs:
        print("LISTING p13 V%d S %d FAIL no instructions parsed" % (V, S))
        failures += 1
        continue

    # WMMA loop: the smallest backward branch whose body (target..branch) contains v_wmma.
    # No such branch is a hard failure: never fall back to whole-kernel counts.
    loop = None
    best_len = None
    for i, (a, t, raw) in enumerate(instrs):
        if 's_cbranch' not in t and not t.startswith('s_branch '):
            continue
        bm = branch_re.search(raw)
        if not bm:
            continue
        tgt = instrs[0][0] + int(bm.group(1), 16)
        if tgt >= a:
            continue
        cand = [(x, y) for x, y, _ in instrs[: i + 1] if x >= tgt]
        if not any('v_wmma' in y for _, y in cand):
            continue
        if best_len is None or len(cand) < best_len:
            best_len = len(cand)
            loop = cand
    if loop is None:
        print("LISTING p13 V%d S %d FAIL no backward branch containing v_wmma found" % (V, S))
        failures += 1
        continue

    def cnt(pat):
        return sum(1 for _, t in loop if pat in t)

    def mnem_of(t):
        return t.split()[0] if t.split() else ''

    def nvec():
        n = 0
        for _, t in loop:
            mn = mnem_of(t)
            if mn.startswith('v_') and not mn.startswith('v_wmma'):
                n += 1
        return n

    # s_wait_loadcnt / s_wait_loadcnt_dscnt immediates with loop-relative positions.
    waits = {k: [] for k in ('s_wait_loadcnt', 's_wait_loadcnt_dscnt')}
    for pos, (_, t) in enumerate(loop):
        mn = mnem_of(t)
        if mn in waits:
            imm = t[len(mn):].strip().split()[0] if t[len(mn):].strip() else '?'
            waits[mn].append('%s@%d' % (imm, pos))
    def fmt_waits(lst):
        return ','.join(lst) if lst else '-'

    # early_loads check on load/WMMA events (global and flat b128 loads both count as loads).
    events = []  # ('L', dest) or ('W', src1, src2)
    ok = True
    for _, t in loop:
        mnem = t.split()[0] if t.split() else ''
        ops = t[len(mnem):].strip()
        if mnem in ('global_load_b128', 'flat_load_b128', 'buffer_load_b128'):
            events.append(('L', regstart(ops.split(',')[0])))
        elif mnem.startswith('v_wmma'):
            parts = [p.strip() for p in ops.split(',')]
            events.append(('W', regstart(parts[1]) if len(parts) > 1 else None,
                           regstart(parts[2]) if len(parts) > 2 else None))
    nwmma = sum(1 for e in events if e[0] == 'W')
    nloads = sum(1 for e in events if e[0] == 'L')
    if nwmma == 0 or nwmma % 4 != 0 or nloads == 0 or nloads != nwmma:
        ok = False
    if ok:
        ev2 = events + events  # cyclic: a load's user may be in the next iteration
        # WMMA ordinals in ev2 and their group indices.
        for idx, e in enumerate(ev2[: len(events)]):
            if e[0] != 'L':
                continue
            wb = sum(1 for x in ev2[:idx] if x[0] == 'W')
            if wb % 4 != 0:
                ok = False
                break
            seen = 0
            dist = None
            for x in ev2[idx + 1:]:
                if x[0] != 'W':
                    continue
                if e[1] is not None and e[1] in (x[1], x[2]):
                    dist = seen // 4
                    break
                seen += 1
            if dist is None or dist != S - 1:
                ok = False
                break

    print("LISTING p13 V%d S %d v_wmma=%d global_load_b128=%d flat_load_b128=%d buffer_load_b128=%d v_add_co=%d nonwmma_vec=%d s_wait_loadcnt=[%s] s_wait_loadcnt_dscnt=[%s] early_loads=%s" % (
        V, S, cnt('v_wmma'), cnt('global_load_b128'), cnt('flat_load_b128'), cnt('buffer_load_b128'),
        cnt('v_add_co'), nvec(), fmt_waits(waits['s_wait_loadcnt']), fmt_waits(waits['s_wait_loadcnt_dscnt']),
        'yes' if ok else 'no'))
sys.exit(1 if failures else 0)
PY
