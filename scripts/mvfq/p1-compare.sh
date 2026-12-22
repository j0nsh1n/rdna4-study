#!/usr/bin/env bash
# Byte-compare two P1 output folders.
# Usage: p1-compare.sh DIR_A DIR_B
# Prints IDENTICAL / DIFFER (first differing byte, 1-based as cmp reports it) /
# MISSING per .bin file, a COUNTS line from both manifest.txt files, then a
# SUMMARY line. Exits non-zero on any difference, missing file, count
# mismatch, missing manifest, or cmp trouble (exit 2); 2 is also usage error.
set -uo pipefail
export LC_ALL=C

if [ $# -ne 2 ]; then
    echo "usage: $0 DIR_A DIR_B" >&2
    exit 2
fi
A=$1
B=$2
if [ ! -d "$A" ] || [ ! -d "$B" ]; then
    echo "p1-compare: both arguments must be directories" >&2
    exit 2
fi

identical=0
differ=0
missing=0
cmp_errors=0
count_mismatch=0

manifest_count() {
    # $1 = folder; prints expected file count, or empty if no manifest
    if [ -f "$1/manifest.txt" ]; then
        awk 'NF {n++} END {print n+0}' "$1/manifest.txt"
    fi
}
exp_a=$(manifest_count "$A")
exp_b=$(manifest_count "$B")
shopt -s nullglob
files_a=("$A"/*.bin)
files_b=("$B"/*.bin)
actual_a=${#files_a[@]}
actual_b=${#files_b[@]}
if [ -z "$exp_a" ] || [ -z "$exp_b" ]; then
    echo "COUNT-MISMATCH manifest.txt missing in one or both folders"
    count_mismatch=1
else
    if [ "$exp_a" != "$exp_b" ] || [ "$actual_a" != "$exp_a" ] || [ "$actual_b" != "$exp_b" ]; then
        echo "COUNT-MISMATCH manifest_a=$exp_a manifest_b=$exp_b files_a=$actual_a files_b=$actual_b"
        count_mismatch=1
    fi
fi
echo "COUNTS manifest_a=${exp_a:-none} manifest_b=${exp_b:-none} files_a=$actual_a files_b=$actual_b"

for fa in "${files_a[@]}"; do
    f=$(basename "$fa")
    fb="$B/$f"
    if [ ! -f "$fb" ]; then
        echo "MISSING $f"
        missing=$((missing + 1))
        continue
    fi
    cmp -s "$fa" "$fb"
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "IDENTICAL $f"
        identical=$((identical + 1))
        continue
    fi
    if [ "$rc" -ne 1 ]; then
        echo "CMP-ERROR $f (cmp exit $rc)"
        cmp_errors=$((cmp_errors + 1))
        continue
    fi
    msg=$(cmp "$fa" "$fb" 2>&1 || true)
    # cmp prints "... differ: byte N, line L" (char under LC_ALL=C); size mismatches print an EOF note.
    off=$(printf '%s' "$msg" | sed -n 's/.*\(byte\|char\) \([0-9][0-9]*\).*/\2/p' | head -n 1)
    if [ -z "$off" ]; then
        sa=$(stat -c%s "$fa")
        sb=$(stat -c%s "$fb")
        if [ "$sa" -le "$sb" ]; then
            off=$((sa + 1))
        else
            off=$((sb + 1))
        fi
    fi
    echo "DIFFER $f (first differing byte $off)"
    differ=$((differ + 1))
done
for fb in "${files_b[@]}"; do
    f=$(basename "$fb")
    if [ ! -f "$A/$f" ]; then
        echo "MISSING $f"
        missing=$((missing + 1))
    fi
done

echo "SUMMARY identical $identical differ $differ missing $missing"
if [ "$differ" -gt 0 ] || [ "$missing" -gt 0 ] || [ "$cmp_errors" -gt 0 ] || [ "$count_mismatch" -gt 0 ]; then
    exit 1
fi
exit 0
