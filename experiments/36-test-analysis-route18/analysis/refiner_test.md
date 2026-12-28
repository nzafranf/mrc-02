# 36 · span refiner (19) on the test set (written by refiner_test.py)

Analysis only: 19 was rejected on validation and never submitted. R(θ) replaces Pipeline 1's trimmed Gemma answer on student-passage questions, as 19's pre-registered rule specified. θ = 0.9 was chosen on val_tune; other θ are sensitivity, not selection.

| θ | student Δ score vs Pipeline 1 [95% CI] | EM Δ | F1 Δ | changed | better / worse | overall score |
|---|---|---|---|---|---|---|
| 0.9 | +0.21 [-0.30, +0.72] | +0.27 | +0.14 | 28 | 12 / 9 | 82.29 |
| 0.7 | +0.41 [-0.21, +1.05] | +0.55 | +0.28 | 41 | 19 / 13 | 82.40 |
| 0.5 | +0.38 [-0.32, +1.09] | +0.46 | +0.31 | 55 | 25 / 19 | 82.39 |
| 0.3 | +0.24 [-0.49, +0.97] | +0.27 | +0.21 | 57 | 25 / 21 | 82.31 |
| 0.0 | +0.23 [-0.51, +0.97] | +0.27 | +0.20 | 58 | 25 / 22 | 82.30 |

## Error types on student-passage answerable questions: Pipeline 1 vs refiner at θ = 0

| error type | Pipeline 1 | refiner θ = 0 |
|---|---|---|
| exact | 713 | 716 |
| too long (contains gold) | 121 | 116 |
| too short (inside gold) | 41 | 42 |
| shifted (partial overlap) | 13 | 13 |
| wrong span | 31 | 32 |
| abstained on answerable | 18 | 18 |

Of 121 student answers where Pipeline 1 is too long, the refiner at θ = 0 makes 13 exact.
