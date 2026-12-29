# 36 · candidate rank: where is the gold among the boundary candidates? (written by candidate_rank.py)

Analysis only, not a submission. Candidates are the mistake probe's (see `mistake_probe.md`); test gold is read for analysis only. Questions: non-empty Pipeline 1 answer and answerable gold (unanswerable-gold questions have no gold span to rank).

Orderings: **probe** = frozen LightGBM probability that a candidate is exact (test) or its out-of-fold probability (pool); **reader** = span-extraction model probability, candidates outside its top-20 last; **cos_to_P1** = token cosine to Pipeline 1's own answer (keep ranks first); **generator** = keep, then candidates sorted by offset. Rank = position of the first exact candidate. Cosine is over the scorer's normalised text: token counts and character trigrams, maximum over gold answers.

## Test

### Test (1480 questions)

**all** (n = 1480; Pipeline 1 already exact 1112 = 75.1%; gold among candidates 1331 = 89.9%; mean candidates 16.2)

| ordering | rank 1 | rank 2 | rank 3 | rank 4-5 | rank 6-10 | rank >10 | absent | mean rank (present) |
|---|---|---|---|---|---|---|---|---|
| probe | 1121 (75.7%) | 124 (8.4%) | 30 (2.0%) | 24 (1.6%) | 23 (1.6%) | 9 (0.6%) | 149 (10.1%) | 1.39 |
| reader | 864 (58.4%) | 184 (12.4%) | 94 (6.4%) | 69 (4.7%) | 83 (5.6%) | 37 (2.5%) | 149 (10.1%) | 2.23 |
| cos_to_P1 | 1112 (75.1%) | 32 (2.2%) | 9 (0.6%) | 47 (3.2%) | 64 (4.3%) | 67 (4.5%) | 149 (10.1%) | 2.16 |
| generator (keep first) | 1112 (75.1%) | 2 (0.1%) | 8 (0.5%) | 25 (1.7%) | 71 (4.8%) | 113 (7.6%) | 149 (10.1%) | 2.64 |

**IDK-MRC passages** (n = 561; Pipeline 1 already exact 399 = 71.1%; gold among candidates 487 = 86.8%; mean candidates 17.9)

| ordering | rank 1 | rank 2 | rank 3 | rank 4-5 | rank 6-10 | rank >10 | absent | mean rank (present) |
|---|---|---|---|---|---|---|---|---|
| probe | 403 (71.8%) | 57 (10.2%) | 11 (2.0%) | 6 (1.1%) | 7 (1.2%) | 3 (0.5%) | 74 (13.2%) | 1.37 |
| reader | 393 (70.1%) | 56 (10.0%) | 10 (1.8%) | 9 (1.6%) | 13 (2.3%) | 6 (1.1%) | 74 (13.2%) | 1.61 |
| cos_to_P1 | 399 (71.1%) | 11 (2.0%) | 3 (0.5%) | 15 (2.7%) | 25 (4.5%) | 34 (6.1%) | 74 (13.2%) | 2.44 |
| generator (keep first) | 399 (71.1%) | 1 (0.2%) | 3 (0.5%) | 12 (2.1%) | 32 (5.7%) | 40 (7.1%) | 74 (13.2%) | 2.73 |

**student passages** (n = 919; Pipeline 1 already exact 713 = 77.6%; gold among candidates 844 = 91.8%; mean candidates 15.1)

| ordering | rank 1 | rank 2 | rank 3 | rank 4-5 | rank 6-10 | rank >10 | absent | mean rank (present) |
|---|---|---|---|---|---|---|---|---|
| probe | 718 (78.1%) | 67 (7.3%) | 19 (2.1%) | 18 (2.0%) | 16 (1.7%) | 6 (0.7%) | 75 (8.2%) | 1.40 |
| reader | 471 (51.3%) | 128 (13.9%) | 84 (9.1%) | 60 (6.5%) | 70 (7.6%) | 31 (3.4%) | 75 (8.2%) | 2.58 |
| cos_to_P1 | 713 (77.6%) | 21 (2.3%) | 6 (0.7%) | 32 (3.5%) | 39 (4.2%) | 33 (3.6%) | 75 (8.2%) | 2.00 |
| generator (keep first) | 713 (77.6%) | 1 (0.1%) | 5 (0.5%) | 13 (1.4%) | 39 (4.2%) | 73 (7.9%) | 75 (8.2%) | 2.58 |

Cosine to the closest gold answer, questions where Pipeline 1's answer is not exact (mean / median):

| subset | n | P1 answer: token | P1 answer: char-3 | best candidate: token | best: char-3 | other candidates: token | others: char-3 | P1 answer is the closest candidate |
|---|---|---|---|---|---|---|---|---|
| all | 368 | 0.563 / 0.702 | 0.592 / 0.693 | 0.783 / 1.000 | 0.797 / 1.000 | 0.408 / 0.436 | 0.450 / 0.465 | 54 (14.7%) |
| IDK-MRC passages | 162 | 0.523 / 0.596 | 0.579 / 0.696 | 0.770 / 1.000 | 0.790 / 1.000 | 0.417 / 0.447 | 0.473 / 0.500 | 23 (14.2%) |
| student passages | 206 | 0.595 / 0.707 | 0.602 / 0.689 | 0.793 / 1.000 | 0.802 / 1.000 | 0.399 / 0.426 | 0.430 / 0.436 | 31 (15.0%) |

Pipeline 1 answer's token cosine to the gold, non-exact answers, by whether the gold is among the candidates:

| cosine | [0.0, 0.2) | [0.2, 0.4) | [0.4, 0.6) | [0.6, 0.8) | [0.8, 0.9) | [0.9, 1.0] |
|---|---|---|---|---|---|---|
| gold present (n = 219) | 3 | 7 | 45 | 73 | 56 | 35 |
| gold absent (n = 149) | 74 | 9 | 20 | 31 | 11 | 4 |

## Pre-gold pool (val_tune, val_report, ShiftDev)

### Pool (1396 questions)

**all** (n = 1396; Pipeline 1 already exact 1036 = 74.2%; gold among candidates 1243 = 89.0%; mean candidates 17.7)

| ordering | rank 1 | rank 2 | rank 3 | rank 4-5 | rank 6-10 | rank >10 | absent | mean rank (present) |
|---|---|---|---|---|---|---|---|---|
| probe | 1040 (74.5%) | 120 (8.6%) | 35 (2.5%) | 23 (1.6%) | 15 (1.1%) | 10 (0.7%) | 153 (11.0%) | 1.41 |
| reader | 985 (70.6%) | 124 (8.9%) | 39 (2.8%) | 37 (2.7%) | 37 (2.7%) | 21 (1.5%) | 153 (11.0%) | 1.75 |
| cos_to_P1 | 1036 (74.2%) | 21 (1.5%) | 11 (0.8%) | 44 (3.2%) | 61 (4.4%) | 70 (5.0%) | 153 (11.0%) | 2.26 |
| generator (keep first) | 1036 (74.2%) | 3 (0.2%) | 3 (0.2%) | 13 (0.9%) | 73 (5.2%) | 115 (8.2%) | 153 (11.0%) | 2.80 |

**IDK-MRC passages** (n = 1154; Pipeline 1 already exact 857 = 74.3%; gold among candidates 1013 = 87.8%; mean candidates 17.7)

| ordering | rank 1 | rank 2 | rank 3 | rank 4-5 | rank 6-10 | rank >10 | absent | mean rank (present) |
|---|---|---|---|---|---|---|---|---|
| probe | 860 (74.5%) | 86 (7.5%) | 26 (2.3%) | 21 (1.8%) | 13 (1.1%) | 7 (0.6%) | 141 (12.2%) | 1.38 |
| reader | 836 (72.4%) | 86 (7.5%) | 29 (2.5%) | 26 (2.3%) | 20 (1.7%) | 16 (1.4%) | 141 (12.2%) | 1.65 |
| cos_to_P1 | 857 (74.3%) | 14 (1.2%) | 8 (0.7%) | 29 (2.5%) | 49 (4.2%) | 56 (4.9%) | 141 (12.2%) | 2.23 |
| generator (keep first) | 857 (74.3%) | 3 (0.3%) | 3 (0.3%) | 11 (1.0%) | 62 (5.4%) | 77 (6.7%) | 141 (12.2%) | 2.57 |

**student passages** (n = 242; Pipeline 1 already exact 179 = 74.0%; gold among candidates 230 = 95.0%; mean candidates 17.8)

| ordering | rank 1 | rank 2 | rank 3 | rank 4-5 | rank 6-10 | rank >10 | absent | mean rank (present) |
|---|---|---|---|---|---|---|---|---|
| probe | 180 (74.4%) | 34 (14.0%) | 9 (3.7%) | 2 (0.8%) | 2 (0.8%) | 3 (1.2%) | 12 (5.0%) | 1.54 |
| reader | 149 (61.6%) | 38 (15.7%) | 10 (4.1%) | 11 (4.5%) | 17 (7.0%) | 5 (2.1%) | 12 (5.0%) | 2.22 |
| cos_to_P1 | 179 (74.0%) | 7 (2.9%) | 3 (1.2%) | 15 (6.2%) | 12 (5.0%) | 14 (5.8%) | 12 (5.0%) | 2.39 |
| generator (keep first) | 179 (74.0%) | 0 (0.0%) | 0 (0.0%) | 2 (0.8%) | 11 (4.5%) | 38 (15.7%) | 12 (5.0%) | 3.83 |

Cosine to the closest gold answer, questions where Pipeline 1's answer is not exact (mean / median):

| subset | n | P1 answer: token | P1 answer: char-3 | best candidate: token | best: char-3 | other candidates: token | others: char-3 | P1 answer is the closest candidate |
|---|---|---|---|---|---|---|---|---|
| all | 360 | 0.548 / 0.674 | 0.571 / 0.659 | 0.799 / 1.000 | 0.812 / 1.000 | 0.433 / 0.447 | 0.471 / 0.487 | 35 (9.7%) |
| IDK-MRC passages | 297 | 0.519 / 0.588 | 0.545 / 0.620 | 0.773 / 1.000 | 0.788 / 1.000 | 0.428 / 0.447 | 0.466 / 0.475 | 33 (11.1%) |
| student passages | 63 | 0.683 / 0.707 | 0.697 / 0.750 | 0.925 / 1.000 | 0.928 / 1.000 | 0.454 / 0.500 | 0.490 / 0.520 | 2 (3.2%) |

Pipeline 1 answer's token cosine to the gold, non-exact answers, by whether the gold is among the candidates:

| cosine | [0.0, 0.2) | [0.2, 0.4) | [0.4, 0.6) | [0.6, 0.8) | [0.8, 0.9) | [0.9, 1.0] |
|---|---|---|---|---|---|---|
| gold present (n = 207) | 3 | 8 | 43 | 70 | 50 | 33 |
| gold absent (n = 153) | 75 | 14 | 28 | 18 | 11 | 7 |
