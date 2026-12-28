# 36 · error types by test subset (written by error_types.py)

All test questions (IDK-MRC n = 838, student n = 1,097). Percentages of the subset. Boundary errors overlap the gold (F1 > 0, not exact); absolute errors do not.

## #1 span-extraction model only

| outcome | IDK-MRC | student |
|---|---|---|
| Exact (incl. correct abstention) | 74.2% (622) | 36.3% (398) |
| Boundary: too long | 5.5% (46) | 10.7% (117) |
| Boundary: too short | 6.2% (52) | 3.4% (37) |
| Boundary: shifted | 1.6% (13) | 3.2% (35) |
| Wrong span | 4.9% (41) | 10.3% (113) |
| Abstained on answerable | 6.2% (52) | 29.5% (324) |
| Answered unanswerable | 1.4% (12) | 6.7% (73) |
| **All boundary errors** | 13.2% (111) | 17.2% (189) |
| **All absolute errors** | 12.5% (105) | 46.5% (510) |

## #2 + Gemma on student passages

| outcome | IDK-MRC | student |
|---|---|---|
| Exact (incl. correct abstention) | 74.2% (622) | 78.2% (858) |
| Boundary: too long | 5.5% (46) | 13.3% (146) |
| Boundary: too short | 6.2% (52) | 2.1% (23) |
| Boundary: shifted | 1.6% (13) | 1.2% (13) |
| Wrong span | 4.9% (41) | 2.8% (31) |
| Abstained on answerable | 6.2% (52) | 1.6% (18) |
| Answered unanswerable | 1.4% (12) | 0.7% (8) |
| **All boundary errors** | 13.2% (111) | 16.6% (182) |
| **All absolute errors** | 12.5% (105) | 5.2% (57) |

## #4 Pipeline 1

| outcome | IDK-MRC | student |
|---|---|---|
| Exact (incl. correct abstention) | 74.9% (628) | 78.9% (865) |
| Boundary: too long | 6.2% (52) | 11.0% (121) |
| Boundary: too short | 7.2% (60) | 3.7% (41) |
| Boundary: shifted | 1.4% (12) | 1.2% (13) |
| Wrong span | 4.5% (38) | 2.8% (31) |
| Abstained on answerable | 3.2% (27) | 1.6% (18) |
| Answered unanswerable | 2.5% (21) | 0.7% (8) |
| **All boundary errors** | 14.8% (124) | 16.0% (175) |
| **All absolute errors** | 10.3% (86) | 5.2% (57) |

