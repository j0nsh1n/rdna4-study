# P1: exact-output comparer for the FP8 route b3 kernel
`p1_fp8cmp.hip` runs `mul_mat_fp8_wmma<true>` (cut from a given `fp8.cu`
by `extract.py`, RDNA4 branch) on fixed inputs and writes raw outputs;
`scripts/mvfq/p1-compare.sh` byte-compares two folders with `cmp` and
exits non-zero on any difference, missing file or count mismatch.
Build (same clang/codegen flags as llama.cpp, from compile_commands.json;
fails if the kernel ISA differs from the llama object):
    bash scripts/mvfq/p1-build.sh FP8CU OUTBIN [--compile-commands JSON]
        [--llama-object OBJ] [--reorder] [--nanflip]
- `--reorder`: K-block walk reversed in the extracted RDNA4 branch (ISA
  check skipped for this control). Must DIFFER on finite files.
- `--nanflip` (build or run): flips only the nan-nan scale's NaN sign bit
  (0x7FC00000 baseline -> 0xFFC00000); baseline nan-nan outputs carry the
  positive quiet NaN bits in dst. Must DIFFER on nan-nan files only.
Run (shared GPU lock; --out must be a fresh empty folder):
    runs/mvfq/p1/b3 --out OUTDIR [--filter SUBSTR ...]
Files `<set>-<M>x<K>-N<n>.bin` plus `manifest.txt` (sha256 per file):
finite at scales 1 and 0.3 (`-s03`), nan at +1/-1/quiet-NaN
(`-pos`/`-neg`/`-nan`), allbytes at 1. Shapes are the 8B/3B Llama
matrices; N = 9, 64, 128, 512, 1536, 77, 513, 1537. Input sets:
1. `finite`: weights cover all 254 finite E4M3 bytes; activations mix
   normal, tiny, large, cancelling values (above-FP16-range only in
   row 0, else FP16 inf poisons every row). Row 4 (+0.0) and row 5
   (-0.0) against weight rows 20 (all 0x80) and 21 (all 0x00) give
   exact signed-zero dots; row 6 is small-magnitude only.
2. `nan`: 0x7F/0xFF weights at known spots, quiet/signalling NaNs (both
   signs) at known activations. Row 3 has no NaN activations and zeros
   at k=0,1, so dst[3][0..1] NaNs come solely from NaN-weight x 0.0.
3. `allbytes`: row 0 cycles the 254 finite bytes (observable in dst);
   row 1 cycles all 256 bytes (NaN bytes in their own row).
Dst carries 16384 canary floats past N*M, refilled per launch; y is
BN-rounded rows plus a canary guard. Prints CANARY/YCANARY ok|BROKEN.
