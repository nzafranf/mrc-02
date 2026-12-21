# 11 results (written by run.py)

Thresholds: idk from val_tune, new from shift_dev_tune (seg) or val_tune (global). Proxy = test-weighted mix of val_report idk questions and shift_dev_report. Test NA % = share of test questions left unanswered (no gold).

| system | thr idk | thr new | val_report | VR HasAns F1 | VR NoAns acc | shift_report | SR HasAns F1 | SR pred NA % | proxy | test NA % idk | test NA % new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S87 | -0.302 | -0.302 | 80.64 | 78.35 | 95.29 | 39.66 | 39.68 | 53.0 | 57.99 | 33.3 | 64.2 |
| S87+seg | -0.302 | 15.490 | 80.92 | 78.93 | 95.29 | 50.18 | 63.53 | 17.0 | 63.95 | 33.3 | 31.8 |
| ENS | -0.192 | -0.192 | 81.23 | 78.83 | 95.57 | 45.40 | 47.38 | 48.0 | 61.51 | 34.6 | 65.5 |
| ENS+seg | -0.192 | 0.999 | 81.53 | 79.45 | 95.57 | 55.77 | 66.13 | 20.0 | 67.39 | 34.6 | 37.5 |
| seed13 | -4.563 | -4.563 | 79.78 | 76.78 | 95.29 | 42.12 | 39.57 | 59.0 | 59.00 | 35.6 | 70.5 |
| seed42 | -0.331 | -0.331 | 80.66 | 77.96 | 94.74 | 49.51 | 54.78 | 38.0 | 63.71 | 32.8 | 55.2 |
| seed87 | -0.302 | -0.302 | 80.64 | 78.35 | 95.29 | 39.66 | 39.68 | 53.0 | 57.99 | 33.3 | 64.2 |

Mean single seed (global threshold): val_report 80.36, shift_dev_report 43.76.

## Paired bootstrap (10000 passage resamples)

| comparison | split | mean diff | 95% CI | p |
|---|---|---|---|---|
| ENS - S87 | val_report | +0.60 | [-0.40, 1.59] | 0.2450 |
| ENS - S87 | shift_dev_report | +5.74 | [-1.99, 13.33] | 0.1478 |
| S87+seg - S87 | val_report | +0.28 | [0.04, 0.62] | 0.0092 |
| S87+seg - S87 | shift_dev_report | +10.52 | [4.22, 16.68] | 0.0010 |
| ENS+seg - ENS | val_report | +0.30 | [0.05, 0.63] | 0.0038 |
| ENS+seg - ENS | shift_dev_report | +10.37 | [3.75, 16.88] | 0.0024 |
| ENS+seg - S87 | val_report | +0.90 | [-0.10, 1.91] | 0.0834 |
| ENS+seg - S87 | shift_dev_report | +16.11 | [8.92, 23.39] | 0.0001 |

## Expectations (PREREG.md)

- H1 (ENS at least mean single seed on both report splits): held.
- H2 (segment threshold adds at least 3 to ENS on shift_dev_report, CI above 0): held (+10.37).
- H3 (ENS+seg has the best proxy): held.
