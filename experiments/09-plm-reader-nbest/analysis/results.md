# 09 results (written by compare.py)

Official score = (EM + F1) / 2, organizers' normalization. val_tune: 991 questions; val_report: 1012 questions, 483 passages, 361 unanswerable. Threshold chosen on val_tune, applied unchanged to val_report. 'oracle' = val_report's own best threshold (upper bound, not a result).

## Per run

| model | seed | epoch | NA thr | val_tune score | val_report score | EM | F1 | HasAns F1 | NoAns acc | pred NA % | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xlmr_large | 13 | 6 | -4.56 | 77.15 | 79.78 | 76.19 | 83.38 | 76.78 | 95.29 | 39.6 | 80.71 |
| xlmr_large | 42 | 6 | -0.33 | 77.17 | 80.66 | 77.37 | 83.94 | 77.96 | 94.74 | 38.0 | 80.72 |
| xlmr_large | 87 | 6 | -0.30 | 77.49 | 80.64 | 76.88 | 84.40 | 78.35 | 95.29 | 38.5 | 80.74 |
| mdeberta_v3_base | 13 | 6 | -5.58 | 75.66 | 77.24 | 73.81 | 80.66 | 71.94 | 96.40 | 41.1 | 77.34 |
| mdeberta_v3_base | 42 | 6 | -4.58 | 74.89 | 77.16 | 73.72 | 80.60 | 72.60 | 95.01 | 40.3 | 77.86 |
| mdeberta_v3_base | 87 | 3 | -0.14 | 75.48 | 76.85 | 73.02 | 80.67 | 75.79 | 89.47 | 36.3 | 77.73 |

## Per model (val_report, 3 seeds)

| model | val_tune mean | val_report mean ± sd | seed range | report - tune |
|---|---|---|---|---|
| xlmr_large | 77.27 | 80.36 ± 0.50 | 0.87 | +3.09 |
| mdeberta_v3_base | 75.34 | 77.08 ± 0.21 | 0.39 | +1.74 |

## Paired bootstrap on val_report (10000 resamples of passages)

| comparison | mean diff | 95% CI | p (two-sided) | diff HasAns | diff NoAns |
|---|---|---|---|---|---|
| xlmr_large - mdeberta_v3_base (3-seed mean per question) | +3.28 | [1.97, 4.64] | 0.0001 | +4.28 | +1.48 |

| seed pair | mean diff | 95% CI | p |
|---|---|---|---|
| xlmr seed13 - seed42 | -0.87 | [-2.36, 0.58] | 0.2424 |
| xlmr seed13 - seed87 | -0.85 | [-2.33, 0.61] | 0.2528 |
| xlmr seed42 - seed87 | +0.02 | [-1.44, 1.50] | 0.9700 |

## Expectations (PREREG.md)

- E1 (XLM-R ahead of mDeBERTa, CI above 0): held.
- E2 (XLM-R seed range at most 1 point): held (0.87).
- E3 (val_report below val_tune for every run): failed.
