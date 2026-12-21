# 12 results (written by router.py evaluate)

LLM: gemma-4-31b-it (gemini). ENS+seg thresholds: idk -0.192, new 0.999. All shift-dev questions are new-segment. t = ENS best-span probability below which a question is routed.

| system | t | shift_dev_tune | shift_dev_report | SR HasAns F1 | SR NoAns acc | SR pred NA % |
|---|---|---|---|---|---|---|
| R0 |  | 69.95 | 55.77 | 66.13 | 56.25 | 20.0 |
| R-all |  | 86.65 | 86.00 | 92.85 | 100.00 | 16.0 |
| R-unc | 0.1 | 81.35 | 69.37 | 83.02 | 56.25 | 9.0 |
| R-unc | 0.2 | 81.35 | 70.30 | 84.05 | 56.25 | 9.0 |
| R-unc | 0.3 | 81.93 | 71.15 | 84.87 | 56.25 | 9.0 |
| R-unc | 0.4 | 82.09 | 76.13 | 87.21 | 68.75 | 11.0 |
| R-unc | 0.5 | 83.53 | 78.53 | 88.16 | 81.25 | 13.0 |
| R-unc | 0.6 | 83.72 | 79.68 | 88.52 | 87.50 | 14.0 |
| R-unc | 0.7 | 83.66 | 81.26 | 89.91 | 87.50 | 14.0 |
| R-unc | 0.8 | 84.31 | 81.86 | 90.15 | 87.50 | 14.0 |
| R-unc | 0.9 | 84.31 | 83.53 | 90.55 | 93.75 | 15.0 |
| R-cand | 0.1 | 78.43 | 65.22 | 79.09 | 56.25 | 11.0 |
| R-cand | 0.2 | 78.43 | 65.93 | 79.60 | 56.25 | 11.0 |
| R-cand | 0.3 | 79.02 | 66.77 | 80.41 | 56.25 | 11.0 |
| R-cand | 0.4 | 79.18 | 71.76 | 82.75 | 68.75 | 13.0 |
| R-cand | 0.5 | 80.62 | 73.76 | 82.75 | 81.25 | 15.0 |
| R-cand | 0.6 | 80.81 | 74.91 | 83.11 | 87.50 | 16.0 |
| R-cand | 0.7 | 80.75 | 76.49 | 84.51 | 87.50 | 16.0 |
| R-cand | 0.8 | 81.39 | 77.09 | 84.74 | 87.50 | 16.0 |
| R-cand | 0.9 | 81.39 | 78.76 | 85.14 | 93.75 | 17.0 |

Selected on shift_dev_tune: **R-all** t=None (tune 86.65).

## Against R0 on shift_dev_report (10000 passage resamples; each at its tune-chosen t)

| system | mean diff | 95% CI | p |
|---|---|---|---|
| R-all | +30.22 | [22.67, 38.01] | 0.0001 |
| R-unc | +26.09 | [19.06, 33.62] | 0.0001 |
| R-cand | +21.32 | [13.33, 29.24] | 0.0001 |

## Expectations (PREREG.md)

- L1 (selected router beats R0 by at least 3, CI above 0): held (+30.22, [22.67, 38.01]).
- L2 (LLM answers at least half of the answerable questions R0 abstains on, F1 >= 0.5): held (20 of 23).
- L3 (at least 95% of non-empty LLM answers grounded, exact or snap F1 >= 0.8): held (174 of 174).
- Grounding outcomes, both halves: {'exact': 174, 'noans': 29}.
