# Round 14 E2: rocjitsu cross-check of the two 4-bit sparse forms, result

Run `20261202T074346-extcheck-s4` (raw logs in `runs/20261202T074346-extcheck-s4/`, git-ignored). CPU only, no GPU.
Labels: MEASURED (a program run here, log named), READ (from a source file), INFERRED (reasoning).
The expectations this answers are in `round14-e2-expectations.md`, written before the build; they are unchanged.

## Plain summary

1. With valid indices, AMD's rocjitsu and the study's model agree on every output of all three 4-bit sparse cases
   (K=32 key 0, K=32 key 1, K=64), every sign/clamp setting, at all four AMD CPU levels: 0 disagreements in
   1,024,000 outputs per case per level. With these three, all 11 sparse forms are now covered.
2. With random index words, the scalar level (baseline) also agrees on every output (266,240 per case). The SIMD levels
   (v3, v4, zen4) disagree on about 95 percent of outputs, the same shape as the 8-bit integer sparse form.
3. The break (other key for K=32, index halves swapped for K=64) disagrees on about 97 percent of outputs, so the
   comparison can fail.
4. The card run's raw inputs and outputs were not kept, so the control regenerates the card run's inputs from its seeds
   and compares the log's recorded counts. All 24 rows match exactly, for both models.

## What was built (READ)

- `scripts/extcheck/c2_extract.py` now also cuts `NPos`, `npos`, `put_nib`, `get_nib`, `cd_lane`, `S4Kind`, `s4_nstored`,
  `s4_nslots`, `set_sa`, `set_sb`, `s4_rule`, `s4_model`, `s4_fill` out of `src/study/left_mat.hip` by name, unchanged.
  Only `struct Img` is written by hand (marked as a wrapper in the generated header): `left_mat.hip`'s own `Img` holds the
  HIP launch, while `s4_fill` and `s4_model` need only its register-image vectors.
- `src/extcheck/rj_vs_model.cpp`: `mode_sparse4` runs after the existing sparse forms in `sparse`; `s4card` is the control mode.
  The register images from `s4_fill` go to both models unchanged. The study reads them with `s4_model` (its own
  nibble positions and `s4_rule`); AMD reads them through its own layout. Nothing is translated.
- AMD's layout, READ in `src/wmma/sparse_layout.h` and `swmmac_integer_impl.h`: A is 1 VGPR (K=32) or 2 (K=64), B is 2 or 4,
  index is 1 VGPR; K=32 key 1 sets `RJ_ARITH_SWMMAC_INDEX_KEY_1` (bank shift 16); K=64 uses all 32 index bits and rejects the
  key flag. D is the accumulator and carries C, so it cannot be poisoned before the call; the unused A, B and index
  registers are filled with 0xEE bytes instead (a read of them would show).
- Valid index: every 4-bit nibble of every lane's index word is one of the six increasing pairs (first < second), so both
  halves (both keys) are valid. Random index: `s4_fill`'s random words, as the card run used.
- Sizes per form and key: valid 8 settings x 500 problems x 256 = 1,024,000 outputs; random 8 x 130 x 256 = 266,240.

## Results (MEASURED, `sparse-<level>.log`)

Disagreements / outputs compared, summed over the 8 settings (per-setting lines are in the logs).

| Form | Key | Index | baseline | v3 | v4 | zen4 |
|---|---|---|---|---|---|---|
| IU4 K=32 | 0 | valid | 0 / 1,024,000 | 0 / 1,024,000 | 0 / 1,024,000 | 0 / 1,024,000 |
| IU4 K=32 | 1 | valid | 0 / 1,024,000 | 0 / 1,024,000 | 0 / 1,024,000 | 0 / 1,024,000 |
| IU4 K=64 | - | valid | 0 / 1,024,000 | 0 / 1,024,000 | 0 / 1,024,000 | 0 / 1,024,000 |
| IU4 K=32 | 0 | random | 0 / 266,240 | 252,353 | 252,353 | 252,353 |
| IU4 K=32 | 1 | random | 0 / 266,240 | 252,564 | 252,564 | 252,564 |
| IU4 K=64 | - | random | 0 / 266,240 | 256,895 | 256,895 | 256,895 |

The v3, v4 and zen4 random-index rows each have 266,240 outputs; v4 and zen4 give the same counts as v3 (INFERRED: one SIMD
path serves all three). The 9 existing sparse forms keep `SPARSE_TOTAL_DISAGREEMENTS_VALID 0` at every level (the control
for the break line in the expectations). No call returned an error. First disagreeing case with valid indices: none.
For the random-index SIMD rows the first case is in `sparse-v3.log` (`FIRST swmmac_iu4_k64 #01`, row 0 col 0, study
0x8029715d, AMD 0x802970ef, with its A, B, C and index words).

## Break (MEASURED, `sparse-break-baseline.log`)

| Form | Key | valid-index disagreements | random-index disagreements |
|---|---|---|---|
| IU4 K=32 (other key read) | 0 | 994,436 / 1,024,000 | 259,853 / 266,240 |
| IU4 K=32 (other key read) | 1 | 994,535 / 1,024,000 | 259,832 / 266,240 |
| IU4 K=64 (index halves swapped) | - | 990,959 / 1,024,000 | 258,238 / 266,240 |

The existing forms break as before (for example iu8: 1,023,907 of 1,024,000). The K=32 break reads the other key's half of
the index word through `s4_model` (`keyuse` = key ^ 1); the K=64 break uses `s4_rule(..., brk = true)` with the same
`model_int`. Both are the card run's own controls ("other index half").

## Dense (MEASURED, `dense-baseline.log`)

`DENSE_TOTAL_DISAGREEMENTS 0` at baseline: all 11 dense forms, 1,000,960 to 1,024,000 outputs each, unchanged.

## Known-answer control (MEASURED, `s4card-baseline.log`, `s4card-v3.log`)

`runs/20261117T165116Z-leftmat/` holds only text logs and `summary.md` (no raw inputs or outputs of `s4`). Its `s4.log` gives,
per form and setting, the card's count of outputs at a 32-bit limit and three control counts. The card run's inputs are a pure
function of seed `5000 + kind*64 + key*16 + setting`, n = 500000 (1954 waves) and `s4_fill`, so `s4card` regenerates them
and recomputes the four counts from AMD's outputs and from the study's model. 24 of 24 rows match the log exactly for the
study (`STUDY_MATCH 24`) and for AMD at baseline (`AMD_MATCH 24`), for example K=64 sAB clamp: limit 13749, end 3508,
quarter 4509, other half 487623 in all three. At v3, AMD matches 0 of 24 (random indices, as in the table above).
Limit: this compares counts, not individual card outputs; the card log's own "model_mismatches 0" (500,224 per setting)
carries the output-level check.

## Verdict on the expectations

- X1 (valid indices, 0 disagreements at every level, at least 1,000,000 outputs per form and key): HELD. 0 of 1,024,000
  for all three cases at baseline, v3, v4 and zen4.
- X2 (random indices: baseline agrees, SIMD may disagree on most): HELD in both parts. Baseline 0 of 266,240 per case; SIMD
  levels 94.8 to 96.5 percent disagree. The low-confidence guess that the 4-bit path might be written differently was
  not borne out: it behaves like iu8.
- Contradiction (any valid-index disagreement at baseline): did not occur.
- Break: disagrees on 96.8 to 97.1 percent of valid-index outputs. Did not agree, so the check can fail.
- Control: 9 existing sparse forms 0 valid-index disagreements; known-answer counts match 24 of 24 (above).
- INFERRED, not measured: the study's 4-bit sparse model matches rocjitsu's scalar and SIMD code on valid indices; the card
  agreement was measured earlier (`matrix-arithmetic.md` section 10a). This run did not touch the card.

## Rerun commands (from the repository root)

```
RUN=runs/<UTC stamp>-extcheck-s4
RJ_ARITH_SRC=<ext-sources>/rocjitsu-arith bash scripts/extcheck/c2_build.sh $RUN
for L in baseline v3 v4 zen4; do EXTCHECK_CPU=$L nice -n 10 $RUN/c2/rj_vs_model sparse $RUN > $RUN/sparse-$L.log; done
EXTCHECK_CPU=baseline nice -n 10 $RUN/c2/rj_vs_model sparse $RUN --break > $RUN/sparse-break-baseline.log
EXTCHECK_CPU=baseline nice -n 10 $RUN/c2/rj_vs_model dense $RUN > $RUN/dense-baseline.log
EXTCHECK_CPU=baseline nice -n 10 $RUN/c2/rj_vs_model s4card runs/20261117T165116Z-leftmat/s4.log > $RUN/s4card-baseline.log
```
(The card run folder lives in the main checkout's `runs/`.) The build reused a copy of the
earlier `rjbuild` library folder rather than rebuilding it. AMD's source is the same download as Check 2.
