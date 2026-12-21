# 18 results (written by run.py evaluate)

IDK-MRC-segment questions. Paired contrasts, 10000 passage-clustered resamples.

## Selection on val_tune (5-fold grouped CV)

| system | CV score |
|---|---|
| K | 81.47 |
| T | 81.24 |
| A | 81.68 |
| I0 (reader) | 79.49 |

Primary: **A**. T types (all of val_tune): what, when, who.

## val_report (962 questions)

| system | score | diff vs I0 [95% CI] | p | questions given g |
|---|---|---|---|---|
| I0 (reader) | 82.60 | | | 0 |
| K | 84.27 | +1.67 [0.29, 3.06] | 0.0158 | 83 |
| T | 83.50 | +0.91 [-0.95, 2.79] | 0.3356 | 673 |
| A (primary) | 84.26 | +1.66 [0.16, 3.18] | 0.0292 | 82 |
| g everywhere | 82.32 | | | 962 |
| oracle max(r, g) | 88.78 | | | |

## g − r by question type on val_report

| qtype | n | reader | Gemma + S | diff [95% CI] |
|---|---|---|---|---|
| what | 319 | 78.7 | 81.6 | +2.89 [-1.10, 7.07] |
| who | 151 | 79.5 | 84.6 | +5.10 [0.77, 9.70] |
| when | 203 | 88.9 | 84.8 | -4.05 [-9.05, 0.71] |
| where | 97 | 78.2 | 74.7 | -3.44 [-9.61, 2.63] |
| num | 160 | 87.7 | 86.6 | -1.11 [-5.49, 2.85] |
| why | 10 | 84.6 | 64.6 | -20.00 [-50.00, 0.00] |
| how | 7 | 85.7 | 46.7 | -39.05 [-83.33, -2.50] |
| other | 15 | 84.2 | 74.2 | -10.02 [-27.16, 2.42] |

A coefficients (fit on all of val_tune): type=what +0.13, type=who +0.72, type=when +0.28, type=where -0.67, type=num -0.39, type=how -0.34, type=other +0.28, p_best -0.73, p_null -1.60, r empty -0.23, g empty -0.68, log len r -0.64, log len g +0.20, F1(r, g) +0.03

## Expectations (PREREG.md)

- F1 (primary A beats I0, CI above 0): held (+1.66 [0.16, 3.18], p 0.0292).
- F2 (g not worse than r on 'when', point estimate ≥ 0): failed (-4.05 [-9.13, 0.70], n 203).
- F3 (T, K, A all above 0): held (K +1.67, T +0.91, A +1.66).
- Submission rule (F1): call Gemma on the test IDK-MRC passages and build #4.
