#!/usr/bin/env python3
"""Fit T = F + n(c + L/b) to the plain p12 points and report double-buffering's hidden share.

Reads RESULT lines from p12_net1 (see src/study/p12_net1.hip) and an optional CLOCK line.
Standard library only. Usage: python3 -I scripts/mvfq/p12_fit.py runs/mvfq/p12/run.log

At fixed n only A = F + n*c and L are identifiable, so the per-n fit has 2 parameters; F, c, L
separately come from the joint least-squares fit over both n (shared F, c, L).
"""
import re
import sys

RESULT = re.compile(
    r"RESULT p12 (\S+) n (\d+) b (\d+) d (\d+): cycles median ([\d.]+) "
    r"\(min ([\d.]+) p90 ([\d.]+)\) us median ([\d.]+) checksum (\S+)( CHECKSUM MISMATCH)?( INF_OR_NAN)?")
CLOCK = re.compile(r"CLOCK p12 mhz ([\d.]+)")


def solve(a, y):
    # Gaussian elimination with partial pivoting for a small dense system.
    k = len(y)
    m = [row[:] + [y[i]] for i, row in enumerate(a)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular fit")
        m[col], m[piv] = m[piv], m[col]
        for r in range(k):
            if r != col:
                f = m[r][col] / m[col][col]
                for cc in range(col, k + 1):
                    m[r][cc] -= f * m[col][cc]
    return [m[i][k] / m[i][i] for i in range(k)]


def lsq(rows):
    # rows: list of (x vector, y). Returns least-squares coefficients.
    k = len(rows[0][0])
    ata = [[0.0] * k for _ in range(k)]
    aty = [0.0] * k
    for x, y in rows:
        for i in range(k):
            aty[i] += x[i] * y
            for j in range(k):
                ata[i][j] += x[i] * x[j]
    return solve(ata, aty)


def w_of(variant):
    m = re.match(r"^(?:plain|db)w(16|32)$", variant)
    return int(m.group(1)) if m else 2


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    rows = []
    clock_mhz = None
    for line in open(sys.argv[1]):
        m = RESULT.search(line)
        if m:
            rows.append({
                "variant": m.group(1), "n": int(m.group(2)), "b": int(m.group(3)), "d": int(m.group(4)),
                "cycles": float(m.group(5)), "us": float(m.group(8)),
                "checksum": m.group(9), "mismatch": bool(m.group(10)), "bad": bool(m.group(11)),
            })
            continue
        cm = CLOCK.search(line)
        if cm:
            clock_mhz = float(cm.group(1))
    if not rows:
        print("no RESULT p12 lines found")
        return 1
    if clock_mhz is None:
        print("error: no CLOCK line in log; event-time-derived clocks are not used, refusing to fit")
        return 1
    print(f"clock: {clock_mhz:.1f} MHz (CLOCK line)")

    by_key = {(r["variant"], r["n"], r["b"], r["d"]): r for r in rows}
    ns = sorted({r["n"] for r in rows})
    fail = False

    def plain_cycles(w, n, b):
        name = "plain" if w == 2 else f"plainw{w}"
        r = by_key.get((name, n, b, 0))
        return r["cycles"] if r else None

    def db_cycles(w, n, b, d):
        name = "db" if w == 2 else f"dbw{w}"
        r = by_key.get((name, n, b, d))
        return r["cycles"] if r else None

    # Joint fit per W (needs both n values).
    for w in (2, 16, 32):
        if not any(w_of(r["variant"]) == w for r in rows):
            continue
        fit_pts = [(n, b) for n in ns for b in (1, 2, 4) if plain_cycles(w, n, b) is not None]
        if len({n for n, _ in fit_pts}) < 2 or len(fit_pts) < 3:
            print(f"\njoint fit W={w} skipped: needs plain b=1,2,4 points at two or more n values")
            continue
        try:
            f, c, l = lsq([([1.0, float(n), n / b], plain_cycles(w, n, b)) for n, b in fit_pts])
        except ValueError:
            print(f"\njoint fit W={w} refused: singular system (collinear points); per-n fits below")
            continue
        bad_params = [nm for nm, v in (("F", f), ("c", c), ("L", l)) if v <= 0]
        if bad_params:
            print(f"\njoint fit W={w} refused: F={f:.1f} cyc, c={c:.1f} cyc, L={l:.1f} cyc gives a "
                  f"non-positive {'/'.join(bad_params)}; per-n fits below are the usable result")
            continue
        print(f"\njoint fit W={w} plain b=1,2,4 (both n): F={f:.1f} cyc ({f/clock_mhz:.3f} us)  "
              f"c={c:.1f} cyc ({c/clock_mhz:.3f} us)  L={l:.1f} cyc ({l/clock_mhz:.3f} us)")
        for n, b in fit_pts + [(n, 8) for n in ns if plain_cycles(w, n, 8) is not None]:
            t = plain_cycles(w, n, b)
            pp = f + n * (c + l / b)
            tag = "fit" if b in (1, 2, 4) else "held-out"
            err = 100.0 * (pp - t) / t
            print(f"  n={n} plain b={b} ({tag}): measured {t:.0f} cyc, predicted {pp:.0f} cyc, "
                  f"error {err:+.1f} %")
            if tag == "held-out" and abs(err) > 5.0:
                print(f"  HELD-OUT FAIL W={w} n={n}: |error| {abs(err):.1f} % exceeds 5 % bound")
                fail = True

    for w in (2, 16, 32):
        if not any(w_of(r["variant"]) == w for r in rows):
            continue
        for n in ns:
            pts = [(b, plain_cycles(w, n, b)) for b in (1, 2, 4)]
            if any(t is None for _, t in pts):
                print(f"\nW={w} n={n}: need plain b=1,2,4 points, found {[b for b, t in pts if t is not None]}")
                continue
            try:
                a_n, l_n = lsq([([1.0, n / b], t) for b, t in pts])
            except ValueError:
                print(f"\nW={w} n={n} fit refused: singular system (collinear points)")
                continue
            if a_n <= 0:
                print(f"\nW={w} n={n} fit refused: F+n*c={a_n:.1f} cyc is not positive")
                continue
            if l_n <= 0:
                print(f"\nW={w} n={n} fit refused: L={l_n:.1f} cyc is not positive")
                continue
            print(f"\nW={w} n={n} fit: F+n*c={a_n:.1f} cyc ({a_n/clock_mhz:.3f} us)  "
                  f"L={l_n:.1f} cyc ({l_n/clock_mhz:.3f} us)")
            for b, t in pts:
                pp = a_n + n * l_n / b
                print(f"  plain b={b}: measured {t:.0f} cyc, predicted {pp:.0f} cyc, error {100.0*(pp-t)/t:+.1f} %")
            t8 = plain_cycles(w, n, 8)
            if t8 is not None:
                p8 = a_n + n * l_n / 8
                err8 = 100.0 * (p8 - t8) / t8
                print(f"  plain b=8 (held-out): measured {t8:.0f} cyc, predicted {p8:.0f} cyc, "
                      f"error {err8:+.1f} %")
                if abs(err8) > 5.0:
                    print(f"  HELD-OUT FAIL W={w} n={n}: |error| {abs(err8):.1f} % exceeds 5 % bound")
                    fail = True
            else:
                print(f"  no held-out b=8 point for W={w} n={n}")
            for d in (1, 2):
                db = db_cycles(w, n, 4, d)
                if db is None:
                    continue
                plain4 = plain_cycles(w, n, 4)
                denom = plain4 - a_n
                hidden = (plain4 - db) / denom if denom > 0 else float("nan")
                print(f"  db b=4 d={d}: measured {db:.0f} cyc; hidden share of exposed latency "
                      f"= {100.0*hidden:.1f} %  ((plain_b4-db_b4)/(plain_b4-(F+n*c)))")
    for n in ns:
        warm = by_key.get(("warm", n, 1, 0))
        if warm is not None:
            print(f"warm control n={n} b=1: {warm['cycles']:.0f} cyc vs cold plain b=1 "
                  f"{plain_cycles(2, n, 1)} cyc")
    for w in (2, 16, 32):
        for n in ns:
            grp = [r for r in rows if r["n"] == n and w_of(r["variant"]) == w]
            if not grp:
                continue
            sums = {r["checksum"] for r in grp}
            bad = any(r["mismatch"] for r in grp)
            print(f"checksum W={w} n={n}: {len(sums)} distinct value(s), "
                  f"{'MISMATCH flagged' if bad else 'all equal'}")
            if len(sums) > 1:
                fail = True
    flagged = [r for r in rows if r["mismatch"] or r["bad"]]
    if flagged:
        print(f"error: {len(flagged)} RESULT line(s) carry CHECKSUM MISMATCH or INF_OR_NAN")
        fail = True
    if fail:
        print("error: fit refused or a check failed (see above)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
