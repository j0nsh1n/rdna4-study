#!/usr/bin/env python3
# N17: compare a runner output (fp8sat_run stdout) with the expected values. Usage: fp8sat_check.py <shader> <runner-output> [--md]
# Prints, per input class and per output slot, how many results match the model, match only the alternative reading, or differ (with examples).
import os, struct, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp8sat_lib as L

def load(path):
    res = {}; meta = []
    for line in open(path):
        t = line.split()
        if len(t) == 4 and t[0].isdigit():
            res[int(t[0])] = (int(t[1], 16), int(t[2], 16), int(t[3], 16))
        else:
            meta.append(line.rstrip())
    return res, meta

def check(shader, path):
    res, meta = load(path)
    kinds = L.kinds_of(shader)
    xs = L.inputs()
    stats = collections.defaultdict(lambda: collections.Counter())
    ex = collections.defaultdict(list)
    for i, x in enumerate(xs):
        if i not in res: continue
        xb, r0, r1 = res[i]
        for slot, (kind, got) in enumerate(zip(kinds(i), (r0, r1))):
            e, alt = L.exp_for(kind, x)
            ok = got == e or (L.is_nan_code(e) and L.is_nan_code(got))
            if ok: verdict = "match"
            elif alt is not None and (got == alt or (L.is_nan_code(alt) and L.is_nan_code(got))): verdict = "alt-reading"
            else: verdict = "DIFF"
            key = (slot, kind, L.input_class(x))
            stats[key][verdict] += 1
            if verdict == "DIFF" and len(ex[key]) < 3: ex[key].append((x, got, e))
    return meta, stats, ex, len(res)

if __name__ == "__main__":
    meta, stats, ex, n = check(sys.argv[1], sys.argv[2])
    print("\n".join(meta)); print("results:", n)
    for key in sorted(stats):
        c = stats[key]
        print("slot %d kind %-2s %-18s match %5d alt %4d DIFF %4d" % (key[0], key[1], key[2], c["match"], c["alt-reading"], c["DIFF"]), "" if not ex[key] else "  e.g. " + "; ".join("x=%r got %02x want %02x" % e for e in ex[key]))
