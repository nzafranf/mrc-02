# 36 · EM-F1 gap by test subset (written by em_f1_gap.py)

Analysis only. Gap = F1 - EM in score points over all 1,935 test questions; a subset's share is its questions' (F1 - EM) summed and divided by 1,935, so shares add up to the total gap. Within-subset gap is the same quantity averaged over that subset only.

## 1. Total gap and its split by subset

| submission | EM | F1 | gap | IDK-MRC share | student share | gap within IDK-MRC | gap within student |
|---|---|---|---|---|---|---|---|
| reader, 1 seed | 49.77 | 56.54 | 6.77 | 3.43 | 3.34 | 7.92 | 5.90 |
| #1 reader ensemble (1108781) | 52.71 | 61.36 | 8.65 | 3.45 | 5.20 | 7.98 | 9.17 |
| #2 + Gemma on student (1108980) | 76.49 | 86.15 | 9.66 | 3.45 | 6.21 | 7.98 | 10.95 |
| 13 boundary snap (rejected) | 71.99 | 84.69 | 12.70 | 3.45 | 9.24 | 7.98 | 16.30 |
| #3 + trim (1132602) | 76.85 | 86.26 | 9.41 | 3.45 | 5.95 | 7.98 | 10.50 |
| #4 Pipeline 1 (1133063) | 77.16 | 87.18 | 10.03 | 4.07 | 5.95 | 9.40 | 10.50 |

## 2. #3 + trim (1132602): gap by error type

Points of the total gap (out of the 'gap' column above) and count of questions.

| error type | IDK-MRC points (n) | student points (n) |
|---|---|---|
| too long (contains gold) | 1.53 (46) | 4.12 (121) |
| too short (inside gold) | 1.66 (52) | 1.63 (41) |
| shifted (partial overlap) | 0.26 (13) | 0.20 (13) |
| wrong span | 0.00 (41) | 0.00 (31) |

## 2. #4 Pipeline 1 (1133063): gap by error type

Points of the total gap (out of the 'gap' column above) and count of questions.

| error type | IDK-MRC points (n) | student points (n) |
|---|---|---|
| too long (contains gold) | 1.79 (52) | 4.12 (121) |
| too short (inside gold) | 2.03 (60) | 1.63 (41) |
| shifted (partial overlap) | 0.26 (12) | 0.20 (13) |
| wrong span | 0.00 (38) | 0.00 (31) |

## 2. #1 reader ensemble (1108781): gap by error type

Points of the total gap (out of the 'gap' column above) and count of questions.

| error type | IDK-MRC points (n) | student points (n) |
|---|---|---|
| too long (contains gold) | 1.53 (46) | 3.29 (117) |
| too short (inside gold) | 1.66 (52) | 1.33 (37) |
| shifted (partial overlap) | 0.26 (13) | 0.57 (35) |
| wrong span | 0.00 (41) | 0.00 (113) |

## 3. Pipeline 1: gap by gold-span category

Categories overlap, so rows do not add up. 'points' = that category's share of the total gap.

| id | category | IDK-MRC points (n non-exact / n) | student points (n non-exact / n) |
|---|---|---|---|
| G1 | Gold starts with a lead word (tahun, sekitar, di, pada, ke, dari, oleh, sebagai, yaitu, adalah ...) | 0.18 (4 / 4) | 0.46 (11 / 13) |
| G2 | Gold keeps an approximation word (sekitar, kira-kira, kurang lebih, hampir, lebih dari ...) | 0.09 (2 / 3) | 0.36 (9 / 14) |
| G3 | Gold includes a parenthesis | 0.49 (17 / 22) | 0.11 (3 / 12) |
| G4 | Gold is an enumeration (comma or ' dan ' / ' serta ') | 1.94 (68 / 150) | 0.84 (29 / 103) |
| G5 | Gold is a number with its unit or noun (e.g. '3 kali', '20 persen') | 0.11 (4 / 65) | 0.24 (7 / 40) |
| G6 | Gold is a bare 4-digit year | 0.09 (10 / 43) | 0.06 (4 / 17) |
| G7 | Gold is long (8+ words) | 1.83 (58 / 115) | 1.05 (32 / 77) |
| G8 | Gold is one word | 0.47 (45 / 176) | 1.16 (60 / 233) |
| G9 | Question has 2+ distinct gold answers (alternatives) | 0.10 (2 / 6) | 0.55 (17 / 92) |

## 4. Effect of alternative gold answers (Pipeline 1)

Score using only the first gold reference vs all references (the scorer takes the best match).

| subset | EM first only | EM all refs | F1 first only | F1 all refs |
|---|---|---|---|---|
| IDK-MRC | 74.58 | 74.94 | 84.20 | 84.34 |
| student | 76.57 | 78.85 | 88.32 | 89.35 |
