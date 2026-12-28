# 36 · span convention by passage source (written by convention.py)

Analysis only. Test gold used only to score; Model 1 rebuilt by ablate.pipeline, chooser refit on val_tune.

## Gold-span profile (first reference of each answerable question)

| answerable questions | train (n=4491) | validation (n=1282) | test IDK-MRC (n=588) | test student (n=937) |
|---|---|---|---|---|
| mean words | 4.91 | 4.99 | 5.10 | 3.26 |
| 1 word | 31.1% | 30.3% | 29.9% | 24.9% |
| 5+ words | 26.4% | 27.9% | 28.1% | 18.8% |
| bare 4-digit year | 8.0% | 8.9% | 7.3% | 1.8% |
| starts with a lead word (tahun, sekitar, di, pada, oleh, ...) | 0.8% | 0.9% | 0.7% | 1.4% |
| contains sekitar / kira-kira / kurang lebih | 0.3% | 0.5% | 0.3% | 1.2% |
| contains a parenthesis | 3.5% | 3.5% | 3.6% | 1.3% |
| contains a citation [n] | 0.4% | 0.5% | 0.0% | 0.0% |
| list (comma or ' dan ') | 23.5% | 25.0% | 25.2% | 10.6% |
| question has 2+ distinct gold answers | 1.4% | 1.6% | 1.0% | 9.8% |

## Each trim operation alone vs no trim, per test subset

Δ = variant − no trim, score points on that subset; 95% CI from 10,000 passage-clustered paired resamples.

| variant | IDK-MRC Δ [95% CI] | changed | student Δ [95% CI] | changed |
|---|---|---|---|---|
| containment snap only | +0.00 [+0.00, +0.00] | 0 | +0.63 [-0.03, +1.30] | 44 |
| lead-word rule only | +0.03 [-0.26, +0.33] | 4 | -0.09 [-0.47, +0.30] | 16 |
| parenthesis rule only | +0.01 [-0.19, +0.22] | 3 | +0.14 [-0.08, +0.39] | 10 |
| citation rule only | +0.00 [+0.00, +0.00] | 0 | +0.05 [+0.00, +0.15] | 1 |
| list rule only (rejected on validation) | -0.00 [-0.14, +0.19] | 5 | -0.48 [-0.89, -0.11] | 18 |
| submitted trim (containment + cite, paren, lead) | +0.10 [-0.21, +0.43] | 6 | +0.42 [-0.29, +1.14] | 56 |
