# 17 results (written by run.py evaluate)

Population: questions with a non-empty Gemma answer. Score / EM / F1. 10000 passage-clustered resamples.

## Selection on val_tune

τ (containment snap): None: 67.56, 0.01: 69.81, 0.05: 72.33, 0.1: 72.57, 0.2: 73.23, 0.3: 73.63, 0.5: 74.05 → **0.5**

| rule (after C) | changed | wins | losses | mean change | kept |
|---|---|---|---|---|---|
| cite | 2 | 1 | 0 | +0.00 | yes |
| paren | 3 | 1 | 0 | +0.00 | yes |
| lead | 9 | 4 | 2 | +0.17 | yes |
| list | 70 | 8 | 56 | -4.65 | no |

S = C(0.5) + [cite, paren, lead]

## val_report

| part | n | baseline | S | diff [95% CI] | p | changed | wins / losses |
|---|---|---|---|---|---|---|---|
| all | 635 | 70.12 / 60.47 / 79.77 | 77.56 / 71.81 / 83.32 | +7.44 [5.19, 9.78] | 0.0001 | 140 | 98 / 32 |
| idk | 600 | 70.36 / 61.00 / 79.71 | 77.30 / 71.67 / 82.93 | +6.94 [4.64, 9.31] | 0.0001 | 130 | 89 / 31 |
| new | 35 | 66.10 / 51.43 / 80.78 | 82.11 / 74.29 / 89.94 | +16.01 [4.26, 28.62] | 0.0082 | 10 | 9 / 1 |

Convention profile on val_report (each operation alone on the untrimmed answer; exact sign test):

| operation | part | changed | wins | losses | sign p | mean change |
|---|---|---|---|---|---|---|
| C(0.5) | idk | 118 | 85 | 26 | 0.0000 | +6.76 |
| C(0.5) | new | 8 | 7 | 1 | 0.0703 | +12.39 |
| cite | idk | 5 | 2 | 3 | 1.0000 | -0.17 |
| cite | new | 1 | 1 | 0 | 1.0000 | +0.10 |
| paren | idk | 13 | 8 | 4 | 0.3877 | +0.57 |
| paren | new | 1 | 1 | 0 | 1.0000 | +2.04 |
| lead | idk | 41 | 34 | 2 | 0.0000 | +3.56 |
| lead | new | 2 | 2 | 0 | 0.5000 | +3.62 |
| list | idk | 61 | 8 | 47 | 0.0000 | -4.29 |
| list | new | 6 | 1 | 5 | 0.2188 | -5.20 |
| rules only (kept) | idk | 59 | 44 | 9 | 0.0000 | +3.97 |
| rules only (kept) | new | 4 | 4 | 0 | 0.1250 | +5.76 |

lead words removed on val_report: {'tahun': 26, 'sekitar': 7, 'di': 4, 'pada': 3, 'sebagai': 1, 'kira-kira': 1, 'alm.': 1}

## shift_dev_tune

| part | n | baseline | S | diff [95% CI] | p | changed | wins / losses |
|---|---|---|---|---|---|---|---|
| all | 90 | 85.84 / 78.89 / 92.78 | 85.00 / 77.78 / 92.23 | -0.83 [-4.73, 2.92] | 0.6850 | 8 | 3 / 5 |
| new | 90 | 85.84 / 78.89 / 92.78 | 85.00 / 77.78 / 92.23 | -0.83 [-4.66, 2.90] | 0.6600 | 8 | 3 / 5 |

## shift_dev_report

| part | n | baseline | S | diff [95% CI] | p | changed | wins / losses |
|---|---|---|---|---|---|---|---|
| all | 84 | 83.33 / 73.81 / 92.85 | 83.89 / 75.00 / 92.77 | +0.56 [-1.80, 2.86] | 0.7708 | 5 | 2 / 2 |
| new | 84 | 83.33 / 73.81 / 92.85 | 83.89 / 75.00 / 92.77 | +0.56 [-1.83, 2.86] | 0.7710 | 5 | 2 / 2 |

## Expectations (PREREG.md)

- E1 (S beats baseline on val_report IDK-MRC segment, CI above 0): held (+6.94 [4.64, 9.31], p 0.0001).
- E2 (val_report new segment, point estimate ≥ 0): held (+16.01 [4.26, 28.62]).
- E3 (EM gain larger than F1 loss on all of P): held (EM +11.34, F1 +3.54).
- Submission rule (E1 and E2): build #2 + S on new-segment Gemma answers.
