# 14 results (written by run.py evaluate)

LLM: gemma-4-31b-it. Systems and contrasts as in PREREG.md. Score / EM / F1; contrasts are paired, 10000 passage-clustered resamples (CI on the score).

## shift_dev_report (100 questions, 20 passages)

| system | score | EM | F1 | unanswered % | exact-substring share of non-empty raw answers |
|---|---|---|---|---|---|
| R0 (reader) | 55.77 | 47.00 | 64.55 | 20.0 |  |
| N | 83.01 | 74.00 | 92.02 | 16.0 | 90% (76/84) |
| N+G | 85.49 | 78.00 | 92.98 | 16.0 |  |
| C | 86.52 | 78.00 | 95.04 | 16.0 | 100% (84/84) |
| C+G | 86.52 | 78.00 | 95.04 | 16.0 |  |
| F-raw | 86.00 | 78.00 | 93.99 | 16.0 | 100% (84/84) |
| F | 86.00 | 78.00 | 93.99 | 16.0 |  |

| contrast | systems | score diff | 95% CI | p | EM diff | F1 diff |
|---|---|---|---|---|---|---|
| D1 whole design | F − N | +2.99 | [-2.00, 7.87] | 0.2396 | +4.00 | +1.97 |
| D2 grounding, naive | N+G − N | +2.48 | [0.57, 4.85] | 0.0090 | +4.00 | +0.96 |
| D2 grounding, copy | C+G − C | +0.00 | [0.00, 0.00] | 2.0000 | +0.00 | +0.00 |
| D2 grounding, 12 | F − F-raw | +0.00 | [0.00, 0.00] | 2.0000 | +0.00 | +0.00 |
| D3 copy instruction | C+G − N+G | +1.03 | [-3.81, 6.22] | 0.7232 | +0.00 | +2.06 |
| D4 candidates | F − C+G | -0.52 | [-5.37, 4.23] | 0.8194 | +0.00 | -1.05 |

## val_new (96 questions, 82 passages)

| system | score | EM | F1 | unanswered % | exact-substring share of non-empty raw answers |
|---|---|---|---|---|---|
| R0 (reader) | 57.75 | 47.92 | 67.58 | 9.4 |  |
| N | 36.14 | 26.04 | 46.24 | 41.7 | 86% (48/56) |
| N+G | 36.83 | 27.08 | 46.58 | 41.7 |  |
| C | 41.57 | 31.25 | 51.89 | 32.3 | 100% (65/65) |
| C+G | 41.57 | 31.25 | 51.89 | 32.3 |  |
| F-raw | 45.92 | 36.46 | 55.39 | 30.2 | 99% (66/67) |
| F | 46.93 | 37.50 | 56.36 | 29.2 |  |

| contrast | systems | score diff | 95% CI | p | EM diff | F1 diff |
|---|---|---|---|---|---|---|
| D1 whole design | F − N | +10.79 | [3.58, 19.09] | 0.0014 | +11.46 | +10.13 |
| D2 grounding, naive | N+G − N | +0.69 | [-0.23, 2.26] | 0.3820 | +1.04 | +0.35 |
| D2 grounding, copy | C+G − C | +0.00 | [0.00, 0.00] | 2.0000 | +0.00 | +0.00 |
| D2 grounding, 12 | F − F-raw | +1.01 | [-0.10, 3.30] | 0.7344 | +1.04 | +0.97 |
| D3 copy instruction | C+G − N+G | +4.74 | [-1.54, 12.48] | 0.1680 | +4.17 | +5.30 |
| D4 candidates | F − C+G | +5.36 | [0.41, 10.94] | 0.0340 | +6.25 | +4.48 |

## shift_dev_tune (103 questions, 21 passages)

| system | score | EM | F1 | unanswered % | exact-substring share of non-empty raw answers |
|---|---|---|---|---|---|
| R0 (reader) | 69.95 | 63.11 | 76.79 | 22.3 |  |
| N | 87.56 | 80.58 | 94.55 | 11.7 | 95% (86/91) |
| N+G | 88.40 | 82.52 | 94.28 | 11.7 |  |
| C | 87.92 | 81.55 | 94.28 | 11.7 | 100% (91/91) |
| C+G | 87.92 | 81.55 | 94.28 | 11.7 |  |
| F-raw | 86.65 | 80.58 | 92.72 | 12.6 | 100% (90/90) |
| F | 86.65 | 80.58 | 92.72 | 12.6 |  |

| contrast | systems | score diff | 95% CI | p | EM diff | F1 diff |
|---|---|---|---|---|---|---|
| D1 whole design | F − N | -0.91 | [-5.61, 3.40] | 0.7216 | +0.00 | -1.82 |
| D2 grounding, naive | N+G − N | +0.84 | [-0.61, 2.58] | 0.4022 | +1.94 | -0.27 |
| D2 grounding, copy | C+G − C | +0.00 | [0.00, 0.00] | 2.0000 | +0.00 | +0.00 |
| D2 grounding, 12 | F − F-raw | +0.00 | [0.00, 0.00] | 2.0000 | +0.00 | +0.00 |
| D3 copy instruction | C+G − N+G | -0.48 | [-3.98, 2.88] | 0.7678 | -0.97 | +0.01 |
| D4 candidates | F − C+G | -1.27 | [-6.80, 3.87] | 0.6488 | -0.97 | -1.56 |

## Expectations (PREREG.md, on shift_dev_report)

- Z1 (F beats N, CI above 0, EM gap larger than F1 gap): failed (+2.99 [-2.00, 7.87]; EM +4.00, F1 +1.97).
- Z2 (grounding adds at least +1 to the naive call): held (+2.48).
- Z3 (candidates, exploratory): -0.52 [-5.37, 4.23].
