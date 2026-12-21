# 13 results (written by run.py evaluate)

Scores are official score | EM | F1. LLM: gemma-4-31b-it, 12 prompt and grounding.

## Part A: boundary module on the LLM's non-empty answers

| module | rules | val_tune score / EM / F1 | | | val_report score / EM / F1 | | |
|---|---|---|---|---|---|---|---|
| B0 | 0 | 67.56 | 57.56 | 77.56 | 70.12 | 60.47 | 79.77 |
| B-snap(0.5) | 0 | 72.73 | 65.37 | 80.09 | 76.00 | 69.29 | 82.71 |
| B-snap(0.6) | 0 | 73.00 | 65.85 | 80.16 | 74.84 | 67.56 | 82.12 |
| B-snap(0.7) | 0 | 69.10 | 60.16 | 78.04 | 70.52 | 61.10 | 79.94 |
| B-snap(0.8) | 0 | 68.85 | 59.67 | 78.03 | 70.37 | 60.79 | 79.96 |
| B-rules | 6 | 71.43 | 63.41 | 79.44 | 73.35 | 65.35 | 81.35 |
| B-snap(0.5)+B-rules | 2 | 72.93 | 65.69 | 80.17 | 76.00 | 69.29 | 82.72 |
| B-snap(0.6)+B-rules | 3 | 73.43 | 66.50 | 80.35 | 75.05 | 67.87 | 82.23 |
| B-snap(0.7)+B-rules | 3 | 72.44 | 65.20 | 79.67 | 72.94 | 64.72 | 81.15 |
| B-snap(0.8)+B-rules | 3 | 72.19 | 64.72 | 79.67 | 72.79 | 64.41 | 81.17 |

Rules mined (edge, token), by snap r: None: [('L', 'tahun'), ('L', 'sekitar'), ('L', 'di'), ('L', 'sebuah'), ('L', 'lebih'), ('L', 'dari')]; 0.5: [('L', 'luas'), ('L', 'di')]; 0.6: [('L', 'tahun'), ('L', 'luas'), ('L', 'di')]; 0.7: [('L', 'tahun'), ('L', 'luas'), ('L', 'di')]; 0.8: [('L', 'tahun'), ('L', 'luas'), ('L', 'di')]

Selected on val_tune: **B-snap(0.6)+B-rules**. val_report vs B0: score +4.93 [2.46, 7.30], EM +7.40.

## Part B: routing IDK-MRC questions (idk questions only; selected module on LLM answers)

| system | val_tune score / EM / F1 | | | val_report score / EM / F1 | | | VR NoAns acc | VR HasAns F1 |
|---|---|---|---|---|---|---|---|---|
| I0 | 79.49 | 75.87 | 83.10 | 82.60 | 79.21 | 85.98 | 95.57 | 80.23 |
| I-all | 80.23 | 76.19 | 84.28 | 81.14 | 76.92 | 85.37 | 90.86 | 82.07 |
| I-unc(0.1) | 78.51 | 74.71 | 82.31 | 80.98 | 77.44 | 84.52 | 89.20 | 81.71 |
| I-unc(0.2) | 78.74 | 74.81 | 82.66 | 80.90 | 77.34 | 84.47 | 88.37 | 82.13 |
| I-unc(0.3) | 78.86 | 74.81 | 82.91 | 81.12 | 77.55 | 84.69 | 88.37 | 82.49 |
| I-unc(0.4) | 79.04 | 75.03 | 83.06 | 81.88 | 78.17 | 85.60 | 87.53 | 84.43 |
| I-unc(0.5) | 79.30 | 75.24 | 83.36 | 82.35 | 78.69 | 86.01 | 87.53 | 85.09 |
| I-unc(0.6) | 79.98 | 75.98 | 83.97 | 81.95 | 78.17 | 85.72 | 87.26 | 84.80 |
| I-unc(0.7) | 80.47 | 76.51 | 84.42 | 82.50 | 78.69 | 86.32 | 88.37 | 85.08 |
| I-unc(0.8) | 80.71 | 76.72 | 84.69 | 82.29 | 78.48 | 86.10 | 88.37 | 84.74 |
| I-unc(0.9) | 80.89 | 76.93 | 84.85 | 81.86 | 77.96 | 85.75 | 88.92 | 83.85 |

Selected on val_tune: **I-unc(0.9)**. val_report vs I0: -0.74 [-2.61, 1.08].

## Whole val_report

| system | score / EM / F1 | | |
|---|---|---|---|
| 12 (#2) | 80.80 | 77.08 | 84.53 |
| #3 (+ boundary) | 80.90 | 77.17 | 84.62 |
| #4 (+ IDK routing) | 80.20 | 75.99 | 84.41 |

## Expectations (PREREG.md)

- M1 (module raises LLM answers' score, CI above 0, and EM by at least 2): held.
- M2 (I-all below I0 on idk questions): held.
- M3 (selected IDK routing beats I0, CI above 0): failed.
