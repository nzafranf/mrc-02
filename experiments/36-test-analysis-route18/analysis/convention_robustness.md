# 36 · convention taxonomy vs alternative gold answers (written by convention_robustness.py)

Answerable test questions. 'all' = every distinct gold reference has the property; 'mixed' = at least one reference has it and another does not. Strict share = 'all' / answerable questions in the subset. P1 EM = Pipeline 1 exact match (best over all references).

| id | category | IDK-MRC all / mixed (strict share) | student all / mixed (strict share) | P1 EM IDK-MRC all / mixed | P1 EM student all / mixed |
|---|---|---|---|---|---|
| G1 | Gold starts with a lead word (tahun, sekitar, di, pada, ke, dari, oleh, sebagai, yaitu, adalah ...) | 3 / 1 (0.5%) | 10 / 5 (1.1%) | 0.0 / 0.0 | 0.0 / 80.0 |
| G2 | Gold keeps an approximation word (sekitar, kira-kira, kurang lebih, hampir, lebih dari ...) | 2 / 1 (0.3%) | 12 / 3 (1.3%) | 50.0 / 0.0 | 25.0 / 100.0 |
| G3 | Gold includes a parenthesis | 22 / 0 (3.7%) | 7 / 7 (0.7%) | 22.7 / - | 57.1 / 100.0 |
| G4 | Gold is an enumeration (comma or ' dan ' / ' serta ') | 149 / 1 (25.3%) | 102 / 2 (10.9%) | 55.0 / 0.0 | 71.6 / 100.0 |
| G5 | Gold is a number with its unit or noun (e.g. '3 kali', '20 persen') | 65 / 0 (11.1%) | 37 / 3 (3.9%) | 93.8 / - | 83.8 / 66.7 |
| G6 | Gold is a bare 4-digit year | 43 / 0 (7.3%) | 17 / 0 (1.8%) | 76.7 / - | 76.5 / - |
| G7 | Gold is long (8+ words) | 114 / 1 (19.4%) | 71 / 8 (7.6%) | 50.0 / 0.0 | 59.2 / 37.5 |
| G8 | Gold is one word | 176 / 2 (29.9%) | 224 / 38 (23.9%) | 74.4 / 100.0 | 73.7 / 84.2 |
