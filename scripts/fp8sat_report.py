#!/usr/bin/env python3
# N17: markdown tables from runs/fp8sat/<tag>/*.out. Usage: fp8sat_report.py <tag>
import glob, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp8sat_lib as L, fp8sat_check as C
tag = sys.argv[1]
classes = ["in range (<=448)", "(448,464]", ">464 finite", "inf", "NaN"]
print("| shader | " + " | ".join(classes) + " |\n|---|" + "---|" * len(classes))
for f in sorted(glob.glob("runs/fp8sat/%s/*.out" % tag)):
    s = os.path.basename(f)[:-4]
    base = s[:-2] if s.endswith("_O") else s
    meta, stats, ex, n = C.check(base, f)
    cells = []
    for cl in classes:
        ok = bad = alt = 0
        for (slot, kind, c), v in stats.items():
            if c == cl: ok += v["match"]; bad += v["DIFF"]; alt += v["alt-reading"]
        cells.append("%d ok" % ok + ("" if not alt else ", %d alt" % alt) + ("" if not bad else ", **%d WRONG**" % bad))
    print("| %s | %s |" % (s, " | ".join(cells)))
