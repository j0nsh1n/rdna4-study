# For a rocprofv3 ATT capture of `coissue_pair --one A B`: the two running waves of the traced SIMD (slots 0 and 1),
# their timed regions (between the SHADER_CYCLES reads), and how their instructions interleave.
# Usage: python3 att_pair.py <rocprofv3 output dir>
import json, sys, os, glob, collections
out = sys.argv[1]
d = max(glob.glob(os.path.join(out, 'ui_output_agent_*_dispatch_*')), key=lambda p: len(os.listdir(p)))
code = json.load(open(os.path.join(d, 'code.json')))['code']
asm = {e[2]: e[0] for e in code}
fn = json.load(open(os.path.join(d, 'filenames.json')))['wave_filenames']
files = {}
for se in fn.values():
    for sm in se.values():
        for sl, wvs in sm.items():
            for f, b, e in wvs.values():
                files[int(sl)] = f
rows, region = [], {}
for sl in (0, 1):
    ins = json.load(open(os.path.join(d, files[sl])))['wave']['instructions']
    marks = [t for t, typ, st, du, i in ins if 'SHADER_CYCLES' in asm.get(i, '')]
    region[sl] = (marks[0], marks[-1])
    for t, typ, st, du, i in ins:
        rows.append((t, sl, st, du, asm.get(i, '?')))
rows.sort()
def kind(a):
    a = a.split()[0]
    return 'WMMA' if a.startswith('v_wmma') else a
print('dispatch', os.path.basename(d))
for sl in (0, 1):
    r0, r1 = region[sl]
    k = collections.Counter(kind(a) for t, s, st, du, a in rows if s == sl and r0 < t < r1)
    print(f'slot {sl} region {r0}..{r1} ({r1 - r0} cycles) {dict(k.most_common(3))}')
# matrix slot = the one with WMMAs
ms = 0 if any(s == 0 and kind(a) == 'WMMA' for t, s, st, du, a in rows) else 1
os_ = 1 - ms
w = [(t, st, du) for t, s, st, du, a in rows if s == ms and kind(a) == 'WMMA']
gaps = [w[i + 1][0] - w[i][0] for i in range(len(w) - 1)]
burst = 1
while burst < len(gaps) + 1 and gaps[burst - 1] == 1:
    burst += 1
print(f'matrix slot {ms}: {len(w)} WMMAs; first burst of back-to-back issue: {burst}; gap histogram {collections.Counter(gaps).most_common(6)}')
print('matrix WMMA (stall, duration) histogram', collections.Counter((st, du) for t, st, du in w).most_common(6))
m0, m1 = region[ms]
oth = [(t, st, du, a) for t, s, st, du, a in rows if s == os_ and m0 < t < m1]
print(f'other slot {os_}: {len(oth)} instructions inside the matrix region; kinds {collections.Counter(kind(a) for *_, a in oth).most_common(4)}')
big = [(t, st, kind(a)) for t, st, du, a in oth if st > 2]
print('  other-slot instructions with stall > 2 (time, stall, kind), first 12:', big[:12])
# interleave runs inside the matrix region
seq, last = [], None
for t, s, st, du, a in rows:
    if m0 < t < m1:
        key = (s, kind(a))
        if key != last:
            seq.append([key, 1, t])
            last = key
        else:
            seq[-1][1] += 1
print('  runs (slot, kind) x count @first time, first 30:', [(k[0], k[1], n, t) for k, n, t in seq[:30]])
