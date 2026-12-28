# 36 · single seeds vs the three-seed ensemble on test (written by seed_ensemble.py)

Pipeline 1's span-extraction model (XLM-R large, seeds 13/42/87, experiment 09) and its equal logit mean (experiment 11). Thresholds per passage source chosen on val_tune / shift_dev_tune, as in submission #1; none on test. Score = (EM+F1)/2.

| reader | all (1,935) | IDK-MRC (838) | student (1,097) | threshold IDK-MRC | threshold student |
|---|---|---|---|---|---|
| seed 13 | 56.79 | 77.93 | 40.63 | -4.563 | 12.395 |
| seed 42 | 54.87 | 77.21 | 37.80 | -0.331 | 6.236 |
| seed 87 | 56.20 | 77.83 | 39.68 | -0.302 | 15.490 |
| 3-seed ensemble | 57.04 | 78.21 | 40.86 | -0.192 | 0.999 |

| quantity | all | IDK-MRC | student |
|---|---|---|---|
| mean single seed | 55.95 | 77.66 | 39.37 |
| seed SD | 0.98 | 0.39 | 1.44 |
| seed range | 1.92 | 0.72 | 2.83 |
| ensemble | 57.04 | 78.21 | 40.86 |
| ensemble − mean single (variance removed) | 1.09 | 0.55 | 1.49 |
| loss of ensemble (bias proxy, 100 − score) | 42.96 | 21.79 | 59.14 |
| % questions where seeds' answers differ | 33.39 | 19.69 | 43.85 |
| % where seeds split answer vs abstain | 15.81 | 7.04 | 22.52 |
| best-of-3 seeds per question (oracle) | 64.41 | 83.72 | 49.65 |

