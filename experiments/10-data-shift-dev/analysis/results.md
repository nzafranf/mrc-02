# 10 results: 09 readers on shift-dev (written by compare.py)

shift_dev_tune 103 questions, shift_dev_report 100, val_report 1012 (from 09). Threshold: each run's val_tune threshold. 'never abstain' = always answer the best span; 'oracle' = the split's own best threshold (upper bound, not a result).

## Per model (mean ± sd over 3 seeds)

| model | split | score | HasAns F1 | pred NA % | never abstain | oracle |
|---|---|---|---|---|---|---|
| xlmr_large | shift_dev_tune | 52.90 ± 10.84 | 52.35 ± 12.47 | 46.60 ± 11.20 | 60.52 | 66.06 |
| xlmr_large | shift_dev_report | 43.76 ± 5.12 | 44.68 ± 8.75 | 50.00 ± 10.82 | 49.32 | 54.01 |
| xlmr_large | val_report | 80.36 ± 0.50 | 77.70 ± 0.82 | 38.74 ± 0.81 | 50.16 | 80.72 |
| mdeberta_v3_base | shift_dev_tune | 39.54 ± 4.64 | 37.49 ± 7.99 | 60.19 ± 11.03 | 60.11 | 63.34 |
| mdeberta_v3_base | shift_dev_report | 34.67 ± 4.11 | 28.57 ± 5.00 | 69.33 ± 4.51 | 47.16 | 52.91 |
| mdeberta_v3_base | val_report | 77.08 ± 0.21 | 73.44 ± 2.06 | 39.23 ± 2.60 | 46.44 | 77.64 |

## S1: XLM-R, val_report minus shift_dev_report

Gap 36.60 points (3-seed mean per question), 95% CI [28.57, 44.45] from independent passage bootstraps of each set (10000). S1 (gap at least 10): held.

## Per run

| model | seed | split | score | EM | F1 | HasAns F1 | NoAns acc | pred NA % | never abstain | oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| xlmr_large | 13 | shift_dev_tune | 45.14 | 40.78 | 49.51 | 42.85 | 100.00 | 55.3 | 59.78 | 67.47 |
| xlmr_large | 13 | shift_dev_report | 42.12 | 37.00 | 47.24 | 39.57 | 87.50 | 59.0 | 49.37 | 53.36 |
| xlmr_large | 13 | val_report | 79.78 | 76.19 | 83.38 | 76.78 | 95.29 | 39.6 | 49.46 | 80.71 |
| xlmr_large | 42 | shift_dev_tune | 65.29 | 60.19 | 70.38 | 66.47 | 100.00 | 34.0 | 61.88 | 67.63 |
| xlmr_large | 42 | shift_dev_report | 49.51 | 42.00 | 57.01 | 54.78 | 68.75 | 38.0 | 49.51 | 57.28 |
| xlmr_large | 42 | val_report | 80.66 | 77.37 | 83.94 | 77.96 | 94.74 | 38.0 | 50.09 | 80.72 |
| xlmr_large | 87 | shift_dev_tune | 48.27 | 42.72 | 53.82 | 47.73 | 100.00 | 50.5 | 59.90 | 63.09 |
| xlmr_large | 87 | shift_dev_report | 39.66 | 35.00 | 44.33 | 39.68 | 68.75 | 53.0 | 49.06 | 51.37 |
| xlmr_large | 87 | val_report | 80.64 | 76.88 | 84.40 | 78.35 | 95.29 | 38.5 | 50.93 | 80.74 |
| mdeberta_v3_base | 13 | shift_dev_tune | 37.30 | 33.98 | 40.63 | 33.90 | 91.67 | 65.0 | 56.54 | 60.43 |
| mdeberta_v3_base | 13 | shift_dev_report | 35.68 | 32.00 | 39.36 | 30.19 | 87.50 | 69.0 | 46.79 | 53.60 |
| mdeberta_v3_base | 13 | val_report | 77.24 | 73.81 | 80.66 | 71.94 | 96.40 | 41.1 | 45.68 | 77.34 |
| mdeberta_v3_base | 42 | shift_dev_tune | 36.43 | 33.01 | 39.86 | 31.93 | 100.00 | 68.0 | 62.83 | 66.71 |
| mdeberta_v3_base | 42 | shift_dev_report | 30.15 | 27.00 | 33.30 | 22.97 | 87.50 | 74.0 | 46.33 | 50.33 |
| mdeberta_v3_base | 42 | val_report | 77.16 | 73.72 | 80.60 | 72.60 | 95.01 | 40.3 | 46.63 | 77.86 |
| mdeberta_v3_base | 87 | shift_dev_tune | 44.88 | 39.81 | 49.95 | 46.65 | 75.00 | 47.6 | 60.95 | 62.89 |
| mdeberta_v3_base | 87 | shift_dev_report | 38.18 | 35.00 | 41.36 | 32.57 | 87.50 | 65.0 | 48.35 | 54.79 |
| mdeberta_v3_base | 87 | val_report | 76.85 | 73.02 | 80.67 | 75.79 | 89.47 | 36.3 | 47.02 | 77.73 |
