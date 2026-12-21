# 15 step 1: error analysis (exploratory; val_tune and shift_dev_tune only)

Systems: **reader** = 11 ENS+seg (XLM-R large, 3 seeds); **router** = 12 R-all (Gemma 4 31B grounded, reader fallback); **LLM** = the same Gemma answers applied to IDK-MRC questions (not a submitted system). Scores per question are max over gold answers, official normalization. new = shift_dev_tune (103, Sonnet-written gold) + val_tune new-segment (46, human gold).

## 1. Where the points are lost

### Reader on IDK-MRC questions (val_tune) (945 questions; score 79.5, EM 75.9, F1 83.1)

| category | questions | % of questions | points lost (of 100) | share of all lost points |
|---|---|---|---|---|
| correct | 717 | 75.9 | 0.00 | 0.0% |
| NA false answer | 24 | 2.5 | 2.54 | 12.4% |
| NA false abstain | 43 | 4.6 | 4.55 | 22.2% |
| wrong span | 45 | 4.8 | 4.76 | 23.2% |
| boundary: too long | 47 | 5.0 | 3.32 | 16.2% |
| boundary: too short | 53 | 5.6 | 3.97 | 19.3% |
| boundary: shifted | 16 | 1.7 | 1.37 | 6.7% |

### Router on new-segment questions (149 questions; score 74.6, EM 67.8, F1 81.4)

| category | questions | % of questions | points lost (of 100) | share of all lost points |
|---|---|---|---|---|
| correct | 101 | 67.8 | 0.00 | 0.0% |
| NA false answer | 0 | 0.0 | 0.00 | 0.0% |
| NA false abstain | 14 | 9.4 | 9.40 | 37.0% |
| wrong span | 3 | 2.0 | 2.01 | 7.9% |
| boundary: too long | 30 | 20.1 | 13.58 | 53.5% |
| boundary: too short | 1 | 0.7 | 0.40 | 1.6% |
| boundary: shifted | 0 | 0.0 | 0.00 | 0.0% |

### LLM on IDK-MRC questions (val_tune), for comparison (945 questions; score 76.4, EM 70.3, F1 82.5)

| category | questions | % of questions | points lost (of 100) | share of all lost points |
|---|---|---|---|---|
| correct | 664 | 70.3 | 0.00 | 0.0% |
| NA false answer | 36 | 3.8 | 3.81 | 16.1% |
| NA false abstain | 34 | 3.6 | 3.60 | 15.2% |
| wrong span | 25 | 2.6 | 2.65 | 11.2% |
| boundary: too long | 133 | 14.1 | 9.39 | 39.7% |
| boundary: too short | 37 | 3.9 | 2.81 | 11.9% |
| boundary: shifted | 16 | 1.7 | 1.39 | 5.9% |

## 2. Rerank headroom (reader candidates)

### Reader, IDK-MRC questions (val_tune)

- Answerable questions: 585. An exact gold span is the reader's top-1 in 67.9%, in its top 5 in 84.4%, in its top 20 in 87.7%.
- Boundary errors with the exact gold span somewhere in the top 20: 82 of 116 (70.7%).
- Score now 79.49; oracle choice among top 20 + no-answer 94.54 (the most any reranker over these candidates could reach).

### Reader, new-segment questions

- Answerable questions: 137. An exact gold span is the reader's top-1 in 57.7%, in its top 5 in 83.9%, in its top 20 in 93.4%.
- Boundary errors with the exact gold span somewhere in the top 20: 35 of 38 (92.1%).
- Score now 65.07; oracle choice among top 20 + no-answer 95.05 (the most any reranker over these candidates could reach).

## 3. By question type

### IDK-MRC questions (val_tune): reader vs LLM, same questions

| qtype | reader n | reader score / EM / F1 | LLM n | LLM score / EM / F1 |
|---|---|---|---|---|
| what | 319 | 74.6 / 69.6 / 79.7 | 319 | 74.8 / 67.7 / 82.0 |
| who | 166 | 79.4 / 76.5 / 82.3 | 166 | 86.6 / 84.9 / 88.3 |
| when | 169 | 89.7 / 88.2 / 91.1 | 169 | 76.5 / 68.0 / 85.0 |
| where | 110 | 75.1 / 70.9 / 79.3 | 110 | 69.5 / 63.6 / 75.4 |
| num | 141 | 84.0 / 80.1 / 87.9 | 141 | 78.2 / 73.0 / 83.4 |
| why | 15 | 66.7 / 66.7 / 66.7 | 15 | 72.1 / 66.7 / 77.6 |
| how | 21 | 77.6 / 76.2 / 79.0 | 21 | 52.2 / 42.9 / 61.6 |
| other | 4 | 58.3 / 50.0 / 66.7 | 4 | 29.2 / 0.0 / 58.3 |

### New-segment questions: reader vs router, same questions

| qtype | reader n | reader score / EM / F1 | router n | router score / EM / F1 |
|---|---|---|---|---|
| what | 39 | 49.0 / 35.9 / 62.1 | 39 | 64.7 / 53.8 / 75.6 |
| who | 48 | 78.6 / 75.0 / 82.2 | 48 | 84.1 / 81.2 / 86.9 |
| when | 9 | 67.4 / 55.6 / 79.3 | 9 | 47.7 / 33.3 / 62.0 |
| where | 14 | 56.0 / 50.0 / 61.9 | 14 | 82.7 / 78.6 / 86.9 |
| num | 30 | 76.4 / 70.0 / 82.9 | 30 | 81.9 / 76.7 / 87.1 |
| why | 6 | 35.5 / 16.7 / 54.3 | 6 | 65.0 / 50.0 / 80.0 |
| how | 3 | 38.5 / 33.3 / 43.6 | 3 | 41.0 / 33.3 / 48.7 |
| other | 0 | - | 0 | - |

## 4. Boundary errors: first extra / missing edge token

### Reader, IDK-MRC questions

| edge | token | count |
|---|---|---|
| missing-L | bahasa | 3 |
| extra-R | fahrenheit | 2 |
| missing-R | roket | 2 |
| missing-L | diberbagai | 2 |
| missing-R | utamanya | 2 |
| missing-L | sebuah | 2 |
| extra-L | luas | 2 |
| extra-L | wilayah | 2 |
| extra-L | sebagai | 2 |
| missing-L | ogilvy | 1 |
| missing-L | tony | 1 |
| extra-R | 2 | 1 |

### Router, new-segment questions

| edge | token | count |
|---|---|---|
| extra-L | tahun | 3 |
| extra-R | taruhan | 2 |
| extra-R | ibunya | 2 |
| extra-L | kota | 1 |
| extra-L | beberapa | 1 |
| extra-L | sejak | 1 |
| extra-L | angkatan | 1 |
| extra-L | perempuan | 1 |
| extra-L | karena | 1 |
| extra-R | babi | 1 |
| extra-R | garam | 1 |
| extra-L | untuk | 1 |
