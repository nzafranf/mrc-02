# 36 · score impact of each error type (written by error_impact.py)

Points lost = gain in the score if every question of that type were exact, all else unchanged. Columns 'of total' are on the leaderboard scale (all 1,935 questions; they add up to 100 − score). Columns 'within subset' are on that subset's own scale. Score = (EM+F1)/2. EM and F1 losses are shown for the total.

## #1 span-extraction model only: score 57.04 (EM 52.71, F1 61.36)

| error type | n | EM lost (total) | F1 lost (total) | score lost (total) | IDK-MRC: of total | student: of total | IDK-MRC: within subset | student: within subset |
|---|---|---|---|---|---|---|---|---|
| Boundary: too long | 163 | 8.42 | 3.60 | 6.01 | 1.61 | 4.40 | 3.72 | 7.76 |
| Boundary: too short | 89 | 4.60 | 1.61 | 3.11 | 1.86 | 1.25 | 4.29 | 2.20 |
| Boundary: shifted | 48 | 2.48 | 1.64 | 2.06 | 0.54 | 1.52 | 1.25 | 2.68 |
| Wrong span | 154 | 7.96 | 7.96 | 7.96 | 2.12 | 5.84 | 4.89 | 10.30 |
| Abstained on answerable | 376 | 19.43 | 19.43 | 19.43 | 2.69 | 16.74 | 6.21 | 29.54 |
| Answered unanswerable | 85 | 4.39 | 4.39 | 4.39 | 0.62 | 3.77 | 1.43 | 6.65 |
| **All boundary** | 300 | 15.50 | 6.85 | 11.18 | 4.01 | 7.17 | 9.26 | 12.65 |
| **All absolute** | 615 | 31.78 | 31.78 | 31.78 | 5.43 | 26.36 | 12.53 | 46.49 |
| **All errors** | 915 | 47.29 | 38.64 | 42.96 | 9.44 | 33.53 | 21.79 | 59.14 |

## #2 + Gemma on student passages: score 81.32 (EM 76.49, F1 86.15)

| error type | n | EM lost (total) | F1 lost (total) | score lost (total) | IDK-MRC: of total | student: of total | IDK-MRC: within subset | student: within subset |
|---|---|---|---|---|---|---|---|---|
| Boundary: too long | 192 | 9.92 | 3.32 | 6.62 | 1.61 | 5.01 | 3.72 | 8.84 |
| Boundary: too short | 75 | 3.88 | 1.28 | 2.58 | 1.86 | 0.72 | 4.29 | 1.27 |
| Boundary: shifted | 26 | 1.34 | 0.88 | 1.11 | 0.54 | 0.57 | 1.25 | 1.01 |
| Wrong span | 72 | 3.72 | 3.72 | 3.72 | 2.12 | 1.60 | 4.89 | 2.83 |
| Abstained on answerable | 70 | 3.62 | 3.62 | 3.62 | 2.69 | 0.93 | 6.21 | 1.64 |
| Answered unanswerable | 20 | 1.03 | 1.03 | 1.03 | 0.62 | 0.41 | 1.43 | 0.73 |
| **All boundary** | 293 | 15.14 | 5.48 | 10.31 | 4.01 | 6.30 | 9.26 | 11.12 |
| **All absolute** | 162 | 8.37 | 8.37 | 8.37 | 5.43 | 2.95 | 12.53 | 5.20 |
| **All errors** | 455 | 23.51 | 13.85 | 18.68 | 9.44 | 9.25 | 21.79 | 16.31 |

## #4 Pipeline 1: score 82.17 (EM 77.16, F1 87.18)

| error type | n | EM lost (total) | F1 lost (total) | score lost (total) | IDK-MRC: of total | student: of total | IDK-MRC: within subset | student: within subset |
|---|---|---|---|---|---|---|---|---|
| Boundary: too long | 173 | 8.94 | 3.03 | 5.99 | 1.79 | 4.19 | 4.14 | 7.40 |
| Boundary: too short | 101 | 5.22 | 1.56 | 3.39 | 2.09 | 1.30 | 4.82 | 2.30 |
| Boundary: shifted | 25 | 1.29 | 0.83 | 1.06 | 0.49 | 0.57 | 1.13 | 1.01 |
| Wrong span | 69 | 3.57 | 3.57 | 3.57 | 1.96 | 1.60 | 4.53 | 2.83 |
| Abstained on answerable | 45 | 2.33 | 2.33 | 2.33 | 1.40 | 0.93 | 3.22 | 1.64 |
| Answered unanswerable | 29 | 1.50 | 1.50 | 1.50 | 1.09 | 0.41 | 2.51 | 0.73 |
| **All boundary** | 299 | 15.45 | 5.42 | 10.44 | 4.37 | 6.07 | 10.09 | 10.70 |
| **All absolute** | 143 | 7.39 | 7.39 | 7.39 | 4.44 | 2.95 | 10.26 | 5.20 |
| **All errors** | 442 | 22.84 | 12.82 | 17.83 | 8.82 | 9.01 | 20.36 | 15.90 |

