# 16 results (written by run.py evaluate)

IDK-MRC-segment questions only; score / EM / F1; contrasts paired, 10000 passage-clustered resamples.

## By question type (Gemma − reader)

| qtype | val_tune n | val_tune diff | val_report n | val_report reader | val_report Gemma | val_report diff | 95% CI |
|---|---|---|---|---|---|---|---|
| what | 319 | +0.19 | 319 | 78.7 | 79.6 | +0.87 | [-3.78, 5.90] |
| who | 166 | +7.24 | 151 | 79.5 | 84.2 | +4.72 | [-0.19, 9.79] |
| when | 169 | -13.12 | 203 | 88.9 | 74.2 | -14.66 | [-20.35, -9.24] |
| where | 110 | -5.61 | 97 | 78.2 | 73.8 | -4.37 | [-11.64, 2.48] |
| num | 141 | -5.79 | 160 | 87.7 | 78.5 | -9.19 | [-15.08, -3.82] |
| why | 15 | +5.45 | 10 | 84.6 | 64.6 | -20.00 | [-50.00, 0.00] |
| how | 21 | -25.35 | 7 | 85.7 | 47.0 | -38.71 | [-83.33, -1.61] |
| other | 4 | -29.17 | 15 | 84.2 | 78.9 | -5.33 | [-24.89, 11.56] |

## Systems on val_report IDK-MRC questions

| system | score / EM / F1 |
|---|---|
| I0 (#2) | 82.60 / 79.21 / 85.98 |
| T-who | 83.34 / 79.73 / 86.95 |
| T-sel (what, who) | 83.63 / 79.63 / 87.63 |

## Expectations (PREREG.md)

- Y1 (T-who beats I0 on the 151 'who' questions, CI above 0): failed (+4.72 [-0.12, 9.79], p 0.0570).
- Y2 (T-who beats I0 on all 962 IDK-MRC questions, point estimate above 0): held (+0.74 [-0.03, 1.56], p 0.0596).
- Y3 (T-sel not better than T-who): held (+0.29 [-1.32, 1.95]); T-sel vs I0 +1.03 [-0.75, 2.86].
- Submission rule (Y1 and Y2 point estimate above 0): no submission.
