# 36 results: test-gold analysis of the submitted 18_route chain (written by analyze.py)

Released gold, 1935 questions (838 on IDK-MRC passages, 1097 on student passages; 410 unanswerable). Organizers' scorer. Paired differences: 10000 passage-clustered resamples.

## Ablation ladder (each stage was a Codabench submission)

| stage | system | EM | F1 | score | leaderboard | IDK-MRC | student | answerable | unanswerable |
|---|---|---|---|---|---|---|---|---|---|
| 11_ens_seg | #1 reader ensemble, threshold per segment | 52.71 | 61.36 | 57.04 | 57.04 | 78.21 | 40.86 | 51.06 | 79.27 |
| 12_router | #2 + Gemma on student passages | 76.49 | 86.15 | 81.32 | 81.32 | 78.21 | 83.69 | 77.60 | 95.12 |
| 17_trim | #3 + trim to the gold span convention | 76.85 | 86.26 | 81.55 | 81.55 | 78.21 | 84.10 | 77.90 | 95.12 |
| 18_route | #4 + reader/Gemma chooser on IDK-MRC passages | 77.16 | 87.18 | 82.17 | 82.17 | 79.64 | 84.10 | 79.28 | 92.93 |

## What each stage changed

| step | answers changed | better | worse | gain, all questions [95% CI] | gain where changed |
|---|---|---|---|---|---|
| 11_ens_seg → 12_router | 701 | 604 | 51 | +24.28 [+22.03, +26.65] | +67.0 |
| 12_router → 17_trim | 56 | 24 | 18 | +0.24 [-0.18, +0.65] | +8.2 |
| 17_trim → 18_route | 99 | 60 | 33 | +0.62 [-0.15, +1.40] | +12.1 |

## 18_route by segment and answerability

| segment | answerable | n | EM | F1 | score |
|---|---|---|---|---|---|
| IDK-MRC | yes | 588 | 67.9 | 81.3 | 74.6 |
| IDK-MRC | no | 250 | 91.6 | 91.6 | 91.6 |
| student | yes | 937 | 76.1 | 88.4 | 82.2 |
| student | no | 160 | 95.0 | 95.0 | 95.0 |

## 18_route errors by type

| outcome | IDK-MRC | student | all |
|---|---|---|---|
| correct | 628 (74.9%) | 865 (78.9%) | 1493 (77.2%) |
| boundary: too long | 52 (6.2%) | 121 (11.0%) | 173 (8.9%) |
| boundary: too short | 60 (7.2%) | 41 (3.7%) | 101 (5.2%) |
| boundary: shifted | 12 (1.4%) | 13 (1.2%) | 25 (1.3%) |
| wrong span | 38 (4.5%) | 31 (2.8%) | 69 (3.6%) |
| abstained on an answerable question | 27 (3.2%) | 18 (1.6%) | 45 (2.3%) |
| answered an unanswerable question | 21 (2.5%) | 8 (0.7%) | 29 (1.5%) |

## Score by question type (18_route, and the reader alone for comparison)

| type | n IDK-MRC | reader | 18_route | n student | reader | 18_route |
|---|---|---|---|---|---|---|
| what | 286 | 75.0 | 76.5 | 440 | 42.0 | 83.4 |
| who | 154 | 76.0 | 80.5 | 193 | 37.9 | 87.4 |
| when | 174 | 89.2 | 90.0 | 24 | 40.1 | 73.3 |
| where | 104 | 73.6 | 73.2 | 211 | 30.8 | 84.1 |
| num | 102 | 78.1 | 79.8 | 175 | 56.2 | 86.8 |
| why | 1 | 0.0 | 12.1 | 33 | 34.3 | 75.0 |
| how | 7 | 75.4 | 46.8 | 15 | 24.0 | 65.3 |
| other | 10 | 72.5 | 72.5 | 6 | 36.7 | 88.9 |

## Validation estimates against test

Pre-registered validation estimates (summaries 11, 12, 17, 18 and the submission log) vs the test result.

| step | validation estimate | test |
|---|---|---|
| 18 chooser on IDK-MRC questions | +1.66 [0.16, 3.18] on val_report | +1.43 |
| 11 reader, student passages (shift_dev_report) | 55.8 | 40.86 |
| 12 Gemma, student passages (shift_dev_report) | 86.0 | 83.69 |
