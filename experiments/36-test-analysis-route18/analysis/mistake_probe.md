# 36 · mistake probe: can a classical model refine Pipeline 1's answer boundaries? (written by mistake_probe.py report)

Analysis only, not a submission. Pre-registration: `mistake_probe_prereg.md`. Score = (EM+F1)/2.

## Question

Pipeline 1 loses 10.44 points on test to boundary errors (answer overlaps the gold but is not exact). Could a rule-based or classical model, fitted only on pre-gold data (val_tune, val_report, shift_dev_tune, shift_dev_report), re-choose the boundary of Pipeline 1's non-empty answers using features tied to the IDK-MRC vs student annotation differences, how much of the loss would it recover, and which features carry the gain?

## Rebuild check

Pipeline 1 rebuilt from the frozen selections of experiments 11, 12, 17 and 18 reproduces 1935/1935 submitted test answers. Rebuilt pre-gold scores (the experiment 18 chooser and the experiment 17 selections are in-sample on val_tune):

| split | part | n | EM | F1 | score |
|---|---|---|---|---|---|
| val_tune | all | 991 | 77.40 | 85.00 | 81.20 |
| val_tune | idk | 945 | 79.05 | 86.35 | 82.70 |
| val_tune | new | 46 | 43.48 | 57.15 | 50.32 |
| val_report | all | 1012 | 79.15 | 86.72 | 82.93 |
| val_report | idk | 962 | 80.56 | 87.95 | 84.26 |
| val_report | new | 50 | 52.00 | 62.96 | 57.48 |
| shift_dev_tune | all | 103 | 79.61 | 92.24 | 85.92 |
| shift_dev_tune | new | 103 | 79.61 | 92.24 | 85.92 |
| shift_dev_report | all | 100 | 79.00 | 93.93 | 86.46 |
| shift_dev_report | new | 100 | 79.00 | 93.93 | 86.46 |

## Candidate set

Pool: 1396 pre-gold questions with a non-empty Pipeline 1 answer and answerable gold, 24743 candidates (mean 17.72, median 18). Test: 1509 non-empty answers, mean 16.18 candidates; 0 test answers and 0 pool answers could not be located in the passage. Generators: keep, remove or add 1 to 2 words at either edge (no crossing of a sentence end), Gemma's matched and trimmed spans, and overlapping span-extraction top-20 candidates (details in the pre-registration).

## Features

94 features in 11 groups: length (8), edit_type (8), approx (6), unit (6), lead (6), other_edge (24), list (5), question (15), reader (6), agreement (9), segment (1). Edge-word groups flag whether a word added or removed at each edge (and the candidate's and current answer's outer words) is an approximation word, a unit word, a lead word or preposition, or another class (function word, number, capitalised word, punctuation).

## Out-of-fold results (pre-gold pool)

| probe | θ | C | all: diff [95% CI] | IDK-MRC passages | student passages | ShiftDev only |
|---|---|---|---|---|---|---|
| lgbm (primary) | 0.05 | None | +0.23 [-0.16, 0.63] | +0.21 [-0.18, 0.64] | +0.27 [-0.87, 1.46] | +0.29 [-0.73, 1.32] |
| tree | 0.3 | None | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] |
| logreg | 0.0 | 0.1 | +0.04 [-0.38, 0.47] | +0.09 [-0.37, 0.53] | -0.16 [-1.24, 0.89] | +0.73 [0.00, 1.85] |
| logreg_seg | 0.0 | 0.1 | -0.09 [-0.52, 0.34] | +0.18 [-0.22, 0.59] | -1.38 [-3.09, -0.05] | -0.04 [-1.15, 1.03] |

Primary probe (lgbm) in detail:

| part | n | Pipeline 1 | probe | diff [95% CI] | EM diff | F1 diff | changed | EM gained | EM lost |
|---|---|---|---|---|---|---|---|---|---|
| all | 1396 | 80.65 | 80.88 | +0.23 [-0.16, 0.63] | +0.29 | +0.16 | 21 | 10 | 6 |
| IDK-MRC passages | 1154 | 80.33 | 80.55 | +0.21 [-0.18, 0.64] | +0.26 | +0.17 | 16 | 7 | 4 |
| student passages (new) | 242 | 82.17 | 82.44 | +0.27 [-0.87, 1.46] | +0.41 | +0.14 | 5 | 3 | 2 |
| ShiftDev | 174 | 84.46 | 84.75 | +0.29 [-0.73, 1.32] | +0.57 | -0.00 | 3 | 2 | 1 |

Pool Pipeline 1 score 80.65; oracle over the candidate set 91.63.

## Test results

Pipeline 1: all 82.17 (EM 77.16, F1 87.18), IDK-MRC passages 79.64, student passages 84.10.

| system | subset | score | EM | F1 | diff [95% CI] | changed | became exact | lost exact | F1 only | share of boundary loss |
|---|---|---|---|---|---|---|---|---|---|---|
| lgbm (primary) | all | 82.41 | 77.57 | 87.25 | +0.24 [0.04, 0.47] | 17 | 9 | 1 | 7 | 2.31% |
| lgbm (primary) | IDK-MRC passages | 79.94 | 75.42 | 84.47 | +0.30 [-0.08, 0.77] | 11 | 5 | 1 | 5 | 2.99% |
| lgbm (primary) | student passages | 84.30 | 79.22 | 89.38 | +0.20 [0.01, 0.43] | 6 | 4 | 0 | 2 | 1.83% |
| tree | all | 82.17 | 77.16 | 87.18 | +0.00 [0.00, 0.00] | 0 | 0 | 0 | 0 | 0.00% |
| tree | IDK-MRC passages | 79.64 | 74.94 | 84.34 | +0.00 [0.00, 0.00] | 0 | 0 | 0 | 0 | 0.00% |
| tree | student passages | 84.10 | 78.85 | 89.35 | +0.00 [0.00, 0.00] | 0 | 0 | 0 | 0 | 0.00% |
| logreg | all | 82.30 | 77.36 | 87.24 | +0.13 [-0.09, 0.37] | 30 | 7 | 3 | 20 | 1.26% |
| logreg | IDK-MRC passages | 79.79 | 75.18 | 84.41 | +0.15 [-0.30, 0.61] | 21 | 5 | 3 | 13 | 1.50% |
| logreg | student passages | 84.22 | 79.03 | 89.41 | +0.12 [-0.05, 0.35] | 9 | 2 | 0 | 7 | 1.09% |
| logreg_seg | all | 82.26 | 77.42 | 87.11 | +0.09 [-0.25, 0.44] | 53 | 15 | 10 | 28 | 0.88% |
| logreg_seg | IDK-MRC passages | 80.02 | 75.42 | 84.62 | +0.37 [-0.08, 0.88] | 25 | 7 | 3 | 15 | 3.71% |
| logreg_seg | student passages | 83.98 | 78.94 | 89.02 | -0.12 [-0.62, 0.36] | 28 | 8 | 7 | 13 | -1.15% |
| oracle (uses gold, upper bound) | all | 90.13 | 88.48 | 91.78 | +7.96 [6.94, 8.98] | 316 | 219 | 0 | 97 | 76.22% |
| oracle (uses gold, upper bound) | IDK-MRC passages | 87.44 | 85.44 | 89.44 | +7.80 [6.17, 9.59] | 140 | 88 | 0 | 52 | 77.26% |
| oracle (uses gold, upper bound) | student passages | 92.18 | 90.79 | 93.57 | +8.08 [6.87, 9.35] | 176 | 131 | 0 | 45 | 75.47% |

Share of boundary loss = points gained on the leaderboard scale ÷ the boundary loss (10.44 all, 4.37 IDK-MRC passages, 6.07 student passages, from `error_impact.md`).

### Error types before and after (all 1,935 questions)

| error type | Pipeline 1 | lgbm | tree | logreg | logreg_seg | oracle |
|---|---|---|---|---|---|---|
| exact | 1493 | 1501 | 1493 | 1497 | 1498 | 1712 |
| too long (contains gold) | 173 | 171 | 173 | 172 | 165 | 48 |
| too short (inside gold) | 101 | 95 | 101 | 97 | 101 | 38 |
| shifted (partial overlap) | 25 | 25 | 25 | 26 | 26 | 19 |
| wrong span | 69 | 69 | 69 | 69 | 71 | 44 |
| abstained on answerable | 45 | 45 | 45 | 45 | 45 | 45 |
| answered unanswerable | 29 | 29 | 29 | 29 | 29 | 29 |

The two abstention-type error counts cannot change (empty and non-empty answers are never swapped). Wrong-span counts can move in both directions: an overlapping candidate may reach the gold from a wrong span, and a boundary edit may lose all overlap with the gold.

## Oracle

Choosing the best candidate per question with gold gives 90.13 on test (+7.96, 76.22% of the boundary loss).

## Feature importance and gain attribution

OOF permutation importance (drop in pool score, points, mean ± SD over 10 repeats):

| group | lgbm | tree | logreg | logreg_seg |
|---|---|---|---|---|
| reader | 9.29 ± 0.42 | 0.00 ± 0.00 | 31.77 ± 0.61 | 25.12 ± 0.76 |
| agreement | 1.38 ± 0.21 | 5.57 ± 0.31 | 1.37 ± 0.23 | 1.84 ± 0.25 |
| edit_type | 1.31 ± 0.17 | 23.11 ± 0.86 | 2.92 ± 0.21 | 1.70 ± 0.33 |
| length | 0.48 ± 0.14 | 0.00 ± 0.00 | 0.27 ± 0.20 | 0.21 ± 0.17 |
| question | 0.26 ± 0.07 | 0.00 ± 0.00 | 0.05 ± 0.08 | -0.02 ± 0.13 |
| other_edge | 0.06 ± 0.10 | 0.00 ± 0.00 | 0.79 ± 0.37 | 1.08 ± 0.32 |
| segment | 0.06 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.26 ± 0.11 |
| unit | 0.06 ± 0.04 | 0.00 ± 0.00 | 0.04 ± 0.15 | 0.10 ± 0.10 |
| list | 0.03 ± 0.06 | 0.00 ± 0.00 | 0.13 ± 0.07 | -0.06 ± 0.10 |
| approx | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.08 | -0.00 ± 0.08 |
| lead | -0.02 ± 0.04 | 0.00 ± 0.00 | 0.16 ± 0.08 | 0.09 ± 0.10 |

Logistic regression, largest standardised coefficients (whole pool): rank_cand -1.18, gen_reader-candidate -0.63, p_cand +0.47, add_r_punct -0.47, rem_l_num -0.45, p_diff +0.42, cand_last_num +0.41, cand_first_num +0.40, add_l_unit -0.40, keep_eq_gmatch -0.39, add_l_approx -0.36, gen_keep +0.35.

LightGBM, largest gain importances: gen_keep 52183, rank_cand 8023, p_cand 7286, f1_graw 2776, p_keep 1677, p_null 1520, len_cand 1493, p_diff 1098, f1_rbest 801, qov_frac 780, p_best 639, len_diff 452.

Test gain attribution for the primary probe (lgbm; refit without one group, same C and θ): full refit gain +0.24 points.

| dropped group | Δ test score |
|---|---|
| list | -0.17 |
| lead | -0.13 |
| reader | -0.08 |
| approx | -0.08 |
| segment | -0.07 |
| edit_type | -0.07 |
| agreement | -0.07 |
| other_edge | -0.06 |
| question | -0.05 |
| unit | -0.05 |
| length | +0.06 |

Changed test answers of lgbm by edit type and edge words (count, became exact, lost exactness, score points on the leaderboard scale):

| edit | n | became exact | lost exact | points |
|---|---|---|---|---|
| reader-candidate | 5 | 3 | 0 | +0.10 |
| trim-left | 5 | 3 | 0 | +0.10 |
| gemma-raw | 2 | 1 | 1 | -0.00 |
| trim-right | 2 | 0 | 0 | -0.02 |
| extend-left | 2 | 2 | 0 | +0.06 |
| extend-right | 1 | 0 | 0 | +0.00 |
| removed right: punct | 4 | 1 | 0 | +0.03 |
| added left: content word | 3 | 1 | 0 | +0.03 |
| cut list tail | 3 | 1 | 0 | +0.02 |
| removed left: cap | 3 | 2 | 0 | +0.07 |
| removed left: lead | 2 | 1 | 0 | +0.03 |
| added left: approx | 2 | 2 | 0 | +0.06 |
| added left: lead | 1 | 1 | 0 | +0.03 |
| added right: punct | 1 | 0 | 0 | +0.00 |
| added right: lead | 1 | 1 | 0 | +0.04 |
| removed right: content word | 1 | 0 | 0 | -0.01 |
| removed right: approx | 1 | 1 | 0 | +0.03 |
| added right: approx | 1 | 0 | 1 | -0.03 |

Changed test answers of oracle by edit type and edge words (count, became exact, lost exactness, score points on the leaderboard scale):

| edit | n | became exact | lost exact | points |
|---|---|---|---|---|
| reader-candidate | 140 | 82 | 0 | +3.47 |
| trim-left | 84 | 71 | 0 | +2.31 |
| extend-left | 41 | 37 | 0 | +1.14 |
| trim-right | 36 | 22 | 0 | +0.78 |
| extend-right | 13 | 6 | 0 | +0.22 |
| gemma-raw | 2 | 1 | 0 | +0.03 |
| removed left: content word | 58 | 45 | 0 | +1.54 |
| removed right: lead | 30 | 20 | 0 | +0.79 |
| added left: lead | 30 | 15 | 0 | +0.57 |
| cut list tail | 29 | 24 | 0 | +0.91 |
| removed right: content word | 26 | 12 | 0 | +0.50 |
| removed left: cap | 21 | 17 | 0 | +0.58 |
| added left: content word | 18 | 17 | 0 | +0.52 |
| added right: lead | 17 | 7 | 0 | +0.38 |
| removed right: punct | 14 | 11 | 0 | +0.40 |
| removed right: func | 14 | 11 | 0 | +0.43 |
| added left: func | 13 | 12 | 0 | +0.38 |
| added right: punct | 11 | 2 | 0 | +0.09 |
| removed right: unit | 10 | 6 | 0 | +0.26 |
| added right: unit | 10 | 4 | 0 | +0.19 |
| added left: approx | 10 | 8 | 0 | +0.28 |
| removed left: func | 9 | 7 | 0 | +0.21 |
| removed left: lead | 9 | 4 | 0 | +0.19 |
| removed right: num | 7 | 7 | 0 | +0.29 |
| added left: num | 5 | 2 | 0 | +0.10 |
| removed left: num | 5 | 4 | 0 | +0.14 |
| removed left: unit | 4 | 4 | 0 | +0.15 |
| removed right: cap | 4 | 1 | 0 | +0.04 |
| added left: cap | 4 | 3 | 0 | +0.10 |
| added left: punct | 4 | 3 | 0 | +0.11 |
| added right: func | 3 | 2 | 0 | +0.09 |
| added right: content word | 3 | 3 | 0 | +0.11 |
| added left: unit | 3 | 0 | 0 | +0.01 |
| added right: num | 3 | 2 | 0 | +0.06 |
| removed left: approx | 2 | 2 | 0 | +0.08 |
| removed right: approx | 2 | 0 | 0 | +0.01 |
| added right: cap | 1 | 0 | 0 | +0.00 |
| removed left: punct | 1 | 1 | 0 | +0.03 |

Rules tree (whole pool; class weights per leaf = [not exact, exact]):

```
|--- gen_keep <= 0.50
|   |--- p_cand <= 0.02
|   |   |--- gen_gemma-raw <= 0.50
|   |   |   |--- weights: [22180.00, 91.00] class: 0
|   |   |--- gen_gemma-raw >  0.50
|   |   |   |--- weights: [159.00, 20.00] class: 0
|   |--- p_cand >  0.02
|   |   |--- f1_graw <= 0.99
|   |   |   |--- weights: [715.00, 76.00] class: 0
|   |   |--- f1_graw >  0.99
|   |   |   |--- weights: [75.00, 31.00] class: 0
|--- gen_keep >  0.50
|   |--- p_keep <= 0.99
|   |   |--- len_keep <= 3.50
|   |   |   |--- weights: [120.00, 317.00] class: 1
|   |   |--- len_keep >  3.50
|   |   |   |--- weights: [180.00, 147.00] class: 0
|   |--- p_keep >  0.99
|   |   |--- f1_graw <= 0.64
|   |   |   |--- weights: [19.00, 34.00] class: 1
|   |   |--- f1_graw >  0.64
|   |   |   |--- weights: [41.00, 538.00] class: 1

```

In plain words: every non-keep candidate falls into a leaf with an exact-match rate of at most 0.29 (the best is a candidate the span-extraction model gives probability above 0.02 that also equals Gemma's answer, 31 of 106 exact). The current answer falls into leaves with exact-match rates from 0.45 (answers longer than 3 words with span-extraction probability at most 0.99) to 0.93 (answers the span-extraction model is almost certain of and that agree with Gemma). The best switch leaf is below the worst keep leaf, so the tree keeps every answer at every θ.

## Limitations

- The student part of the pre-gold pool is small (242 questions; ShiftDev 174 questions from 41 passages), so out-of-fold CIs on student passages span about 2 to 3 points. ShiftDev questions and golds were produced by a generator model and checked by a verifier model, so they only approximate the student annotation convention seen on test.
- On val_tune the experiment 18 chooser and the experiment 17 selections are in-sample, so Pipeline 1's pool answers there are slightly better than on unseen data.
- θ was selected on the same out-of-fold scores that are reported, so those are mildly optimistic.
- On test the primary probe changes 17 answers; one question is worth about 0.05 points, so the drop-one-group attributions (0.05 to 0.17 points) correspond to one to three questions and are within noise.
- The label is exact match only, and candidates are limited to 1 to 2 word edits, Gemma's two spans and the span-extraction top-20.
- Absolute errors are not fully invariant: the abstention-type counts are fixed by construction, but wrong-span counts can change (here 69 stays 69 for the primary probe and moves to 71 for logreg_seg).

## Conclusion

The candidate set contains the exact gold boundary for most boundary errors: the oracle reaches 90.13 on test (+7.96, 76.22% of the 10.44-point boundary loss), so the bottleneck is the selector, not the candidate generator. Fitted only on pre-gold data, the primary probe (LightGBM, θ = 0.05) changes 17 test answers and gains 0.24 points [0.04, 0.47] (EM +0.41, 9 answers became exact, 1 lost exactness), which recovers 2.31% of the boundary loss (2.99% on IDK-MRC passages, 1.83% on student passages). The rules tree never switches, and the logistic probes gain 0.13 and 0.09 points with CIs that include zero; the segment-interaction variant loses 0.12 points on student passages. The probes rank candidates mainly by span-extraction evidence (candidate rank and probability) and agreement with Gemma, while the convention features (approximation, unit and lead words, list structure) carry little out-of-fold importance. With about 240 student-style training questions, a classical model cannot learn the student convention well enough to undo the losses of the experiment 17 trim rule.
