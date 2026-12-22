# Round 14 E2: rocjitsu cross-check of the two 4-bit sparse forms, preregistered expectations

Drafted: 2026-12-01 23:41 PST (committed then; the time first written here, 23:55, was wrong and was corrected on 2026-12-02), BEFORE the comparison was built or run. CPU only, no card.
Labels: MEASURED (cited from earlier study files), READ (source), INFERRED (prediction before running).

## What is compared
The study's model of `v_swmmac_i32_16x16x32_iu4` (index_key 0 and 1) and `v_swmmac_i32_16x16x64_iu4`, against AMD's
rocjitsu `rj_arith_v_swmmac_i32_16x16x32_iu4_w32` and `rj_arith_v_swmmac_i32_16x16x64_iu4_w32` (READ: both are declared in
`rj_arith/detail/rj_arith_wmma.h` at commit 09ba9dce, the same download as Check 2 in `ext-review-checks.md`). Every sign
setting with and without clamp (8 settings), the same register images fed to both, study generators and layouts
reused from `src/study/left_mat.hip` rather than rewritten.

Known before the run:
- The study's 4-bit sparse model matched the card on random data and random index words for both forms, every setting
  (MEASURED, `matrix-arithmetic.md` section 10a, `runs/20261117T165116Z-leftmat/`).
- The other 9 sparse forms and all 11 dense forms agree with rocjitsu bit for bit with valid indices (MEASURED,
  `ext-review-checks.md` Check 2). With invalid indices, AMD's SIMD paths of the 8-bit integer sparse form disagree on
  almost every output while its scalar path agrees (MEASURED, same section).

## Expectations
- X1 (valid indices: each group of four names two increasing positions), at least 1,000,000 outputs per form and key:
  0 disagreements at every AMD CPU level (baseline, v3, v4, zen4) (INFERRED from the 9 other sparse forms).
- X2 (random index words, as the card run used): the scalar path (baseline) agrees with the study on every output; the
  SIMD levels may disagree on most outputs, as for iu8 (INFERRED from the iu8 row; low confidence, since the 4-bit
  path may be written differently).
- Contradiction: any disagreement with valid indices at the baseline level. Then the study's model, rocjitsu, or the
  harness's register mapping is wrong for that form, and the first disagreeing case is reported with its inputs.

## Check, break, control
- Known-answer control: the study's own 4-bit sparse model against the card outputs recorded by `left_mat s4`, when
  the run folder holds raw outputs; otherwise the six-case style spot values are not available and this is reported.
- Break: the harness's `--break` path for these forms (the other index key for K = 32; the index halves swapped for
  K = 64, as `s4_rule` does) must produce disagreements on most outputs. A break that agrees fails the check.
- Control for the break: the 9 existing sparse forms keep their earlier counts (0 valid-index disagreements).
