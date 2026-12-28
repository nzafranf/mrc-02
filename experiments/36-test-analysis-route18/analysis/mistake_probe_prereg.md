# 36 · mistake probe: pre-registration (written by mistake_probe.py fit before any test scoring)

Written 2026-12-28 20:26 WIB. Analysis only, not a submission. Test gold has not been read by this script.

## Population and candidates

- Pool: questions of val_tune, val_report, shift_dev_tune, shift_dev_report whose Pipeline 1 answer is non-empty and whose gold is answerable: 1396 questions, 24743 candidates (mean 17.72 per question, median 18, max 28); 0 answers could not be located in the passage (keep only).
- Candidates (overlapping the current answer, substrings of the passage): keep; remove 1 or 2 words left or right; extend 1 or 2 words left or right without crossing a sentence end ('.', '?', '!' followed by space, or a newline); Gemma's matched (untrimmed) span and its trimmed form (on IDK-MRC passages without a Gemma answer, the trimmed span-extraction answer of experiment 18); every span-extraction top-20 candidate whose character range overlaps the answer. Edges are stripped of spaces and ',;:' (and '.!?' on the right). Deduplicated by character offsets, then by normalized text (generators merged; normalized duplicates of keep merge into keep).
- Locating the current answer: exact match, else whitespace-flexible, else case-insensitive; among several occurrences, the one closest to the span-extraction model's best span (span-extraction answers) or to Gemma's matched span, itself located closest to the model's best span (Gemma answers).
- Generator counts over non-keep candidates (multi-labelled): {'extend-left': 2533, 'reader-candidate': 20796, 'trim-right': 1690, 'trim-left': 1688, 'extend-right': 1881, 'gemma-raw': 284, 'gemma-trimmed': 20}.

## Features

94 features in 11 groups (no gold at prediction time):

- length: len_cand, len_keep, len_diff, len_absdiff, n_add_l, n_rem_l, n_add_r, n_rem_r
- edit_type: gen_keep, gen_trim-left, gen_trim-right, gen_extend-left, gen_extend-right, gen_reader-candidate, gen_gemma-raw, gen_gemma-trimmed
- approx: add_l_approx, rem_l_approx, add_r_approx, rem_r_approx, cand_first_approx, keep_first_approx
- unit: add_l_unit, rem_l_unit, add_r_unit, rem_r_unit, cand_last_unit, keep_last_unit
- lead: add_l_lead, rem_l_lead, add_r_lead, rem_r_lead, cand_first_lead, keep_first_lead
- other_edge: add_l_func, add_l_num, add_l_cap, add_l_punct, rem_l_func, rem_l_num, rem_l_cap, rem_l_punct, add_r_func, add_r_num, add_r_cap, add_r_punct, rem_r_func, rem_r_num, rem_r_cap, rem_r_punct, cand_first_num, cand_first_cap, cand_last_num, cand_last_punct, keep_first_num, keep_first_cap, keep_last_num, keep_last_punct
- list: cand_comma, cand_danatau, cand_items, keep_items, items_diff
- question: qt_what, qt_who, qt_when, qt_where, qt_num, qt_why, qt_how, qt_other, q_berapa, q_kapan, q_tahun, q_kali, qov_frac, qov_added, qov_removed
- reader: p_cand, p_keep, p_diff, p_best, p_null, rank_cand
- agreement: eq_rbest, eq_gmatch, eq_gtrim, keep_eq_rbest, keep_eq_gmatch, f1_keep, f1_rbest, f1_graw, keep_from_gemma
- segment: seg_new

Label: 1 if the candidate is an exact match to any gold answer.

## Models and selection

- tree: rules probe: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
- logreg: classical probe: StandardScaler + LogisticRegression(C from {0.01, 0.1, 1} by inner 3-fold grouped CV log loss, max_iter=5000)
- lgbm: classical probe 2: LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, random_state=0, n_jobs=1, deterministic=True)
- logreg_seg: segment-interaction variant: logreg on [features, features x seg_new], C chosen as for logreg
- Decision: switch from keep to the highest-scoring other candidate only if its probability exceeds keep's by more than θ, θ from [0.0, 0.05, 0.1, 0.2, 0.3] by out-of-fold mean question score over all pool questions (ties: larger θ).
- Out-of-fold: GroupKFold(5, shuffle=True, random_state=0) grouped by passage text; C chosen inside each training fold (inner GroupKFold(3), same seed). Final models refit on the whole pool with C chosen by the same inner procedure on the whole pool.
- Primary probe rule (fixed before test): the probe with the highest out-of-fold score gain on the student (new-segment) part of the pool (ShiftDev plus the student passages of the validation halves); ties go to the simpler probe (tree, logreg, logreg_seg, lgbm).

## Selected values

| probe | θ | C (final) | OOF score by θ |
|---|---|---|---|
| tree | 0.3 | None | 0.0: 80.65, 0.05: 80.65, 0.1: 80.65, 0.2: 80.65, 0.3: 80.65 |
| logreg | 0.0 | 0.1 | 0.0: 80.70, 0.05: 80.57, 0.1: 80.62, 0.2: 80.57, 0.3: 80.54 |
| lgbm | 0.05 | None | 0.0: 80.84, 0.05: 80.88, 0.1: 80.83, 0.2: 80.78, 0.3: 80.71 |
| logreg_seg | 0.0 | 0.1 | 0.0: 80.57, 0.05: 80.49, 0.1: 80.51, 0.2: 80.38, 0.3: 80.42 |

**Primary probe: lgbm** (OOF gain on student passages: tree +0.00, logreg -0.16, lgbm +0.27, logreg_seg -1.38).

## Out-of-fold results (pool; θ selected on the same OOF scores, so mildly optimistic)

### tree (θ = 0.3)

| part | n | Pipeline 1 | probe | diff [95% CI] | EM diff | F1 diff | changed | EM gained | EM lost |
|---|---|---|---|---|---|---|---|---|---|
| all | 1396 | 80.65 | 80.65 | +0.00 [0.00, 0.00] | +0.00 | +0.00 | 0 | 0 | 0 |
| IDK-MRC passages | 1154 | 80.33 | 80.33 | +0.00 [0.00, 0.00] | +0.00 | +0.00 | 0 | 0 | 0 |
| student passages (new) | 242 | 82.17 | 82.17 | +0.00 [0.00, 0.00] | +0.00 | +0.00 | 0 | 0 | 0 |
| ShiftDev | 174 | 84.46 | 84.46 | +0.00 [0.00, 0.00] | +0.00 | +0.00 | 0 | 0 | 0 |

### logreg (θ = 0.0)

| part | n | Pipeline 1 | probe | diff [95% CI] | EM diff | F1 diff | changed | EM gained | EM lost |
|---|---|---|---|---|---|---|---|---|---|
| all | 1396 | 80.65 | 80.70 | +0.04 [-0.38, 0.47] | +0.14 | -0.05 | 32 | 11 | 9 |
| IDK-MRC passages | 1154 | 80.33 | 80.42 | +0.09 [-0.37, 0.53] | +0.26 | -0.09 | 27 | 9 | 6 |
| student passages (new) | 242 | 82.17 | 82.01 | -0.16 [-1.24, 0.89] | -0.41 | +0.10 | 5 | 2 | 3 |
| ShiftDev | 174 | 84.46 | 85.19 | +0.73 [0.00, 1.85] | +1.15 | +0.31 | 2 | 2 | 0 |

### lgbm (θ = 0.05)

| part | n | Pipeline 1 | probe | diff [95% CI] | EM diff | F1 diff | changed | EM gained | EM lost |
|---|---|---|---|---|---|---|---|---|---|
| all | 1396 | 80.65 | 80.88 | +0.23 [-0.16, 0.63] | +0.29 | +0.16 | 21 | 10 | 6 |
| IDK-MRC passages | 1154 | 80.33 | 80.55 | +0.21 [-0.18, 0.64] | +0.26 | +0.17 | 16 | 7 | 4 |
| student passages (new) | 242 | 82.17 | 82.44 | +0.27 [-0.87, 1.46] | +0.41 | +0.14 | 5 | 3 | 2 |
| ShiftDev | 174 | 84.46 | 84.75 | +0.29 [-0.73, 1.32] | +0.57 | -0.00 | 3 | 2 | 1 |

### logreg_seg (θ = 0.0)

| part | n | Pipeline 1 | probe | diff [95% CI] | EM diff | F1 diff | changed | EM gained | EM lost |
|---|---|---|---|---|---|---|---|---|---|
| all | 1396 | 80.65 | 80.57 | -0.09 [-0.52, 0.34] | +0.00 | -0.17 | 27 | 9 | 9 |
| IDK-MRC passages | 1154 | 80.33 | 80.52 | +0.18 [-0.22, 0.59] | +0.35 | +0.02 | 20 | 8 | 4 |
| student passages (new) | 242 | 82.17 | 80.79 | -1.38 [-3.09, -0.05] | -1.65 | -1.10 | 7 | 1 | 5 |
| ShiftDev | 174 | 84.46 | 84.43 | -0.04 [-1.15, 1.03] | +0.00 | -0.08 | 2 | 1 | 1 |

Oracle on the pool (best candidate per question by gold): 91.63, Pipeline 1 80.65.

## Test scoring (run once, after this file)

```sh
PYTHONIOENCODING=utf-8 python experiments/36-test-analysis-route18/mistake_probe.py score-test
PYTHONIOENCODING=utf-8 python experiments/36-test-analysis-route18/mistake_probe.py importance
```

score-test applies each frozen probe (models and θ above) to Pipeline 1's non-empty test answers and scores against test gold with the official scorer; it also reports an oracle over the same candidate set. importance computes OOF permutation importance per feature group and, for the primary probe, a drop-one-group refit on the pool with the same C and θ (no re-selection) re-scored on test.
