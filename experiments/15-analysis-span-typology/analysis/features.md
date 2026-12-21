# 15 step 3: span features and significance (exploratory, val_tune / shift_dev_tune only)

NER labels seen: {'GPE': 1415, 'PRD': 1060, 'PER': 973, 'ORG': 586, 'DAT': 574, 'LOC': 378, 'CRD': 351, 'QTY': 311, 'NOR': 220, 'REG': 215, 'WOA': 208, 'ORD': 205, 'EVT': 142, 'MON': 58, 'LAN': 45, 'FAC': 38, 'LAW': 37, 'PRC': 33, 'TIM': 3}

POS tags seen: {'NNO': 11179, 'NNP': 10797, 'SYM': 4710, 'PPO': 4321, 'NUM': 3426, 'CCN': 1565, 'VBP': 1251, 'VBT': 1230, 'ADJ': 1084, 'PRR': 1062, 'VBI': 991, 'VBL': 841, 'ADV': 649, 'ART': 621, 'CSN': 547, 'PRN': 319, 'KUA': 285, 'ADK': 214, 'NEG': 156, 'UNS': 57, 'PRI': 41, 'VBE': 40, 'PAR': 19, '$$$': 3, 'PRK': 3}

Function-word POS set: ['ART', 'CCN', 'CSN', 'NEG', 'PAR', 'PPO', 'PRR']. Expected entity types: {'who': ['NOR', 'ORG', 'PER'], 'where': ['FAC', 'GPE', 'LOC', 'REG'], 'when': ['DAT', 'TIM'], 'num': ['CRD', 'MON', 'ORD', 'PRC', 'QTY']}.

## A. Which candidate features predict the exact gold span (conditional logit, reader top 20)

605 answerable IDK-MRC questions with an exact gold span in the top 20 (12100 candidates). Coefficients are per unit (binary features: 0/1); odds ratio = exp(coef), all other features held fixed. CI and p from 500 passage resamples.

| feature | group | mean on gold spans | mean on other candidates | coef | odds ratio | 95% CI (coef) | p |
|---|---|---|---|---|---|---|---|
| logp | reader | -7.483 | -13.759 | +0.51 | 1.66 | [+0.44, +0.59] | 0.002 |
| rank1 | reader | 0.457 | 0.017 | +0.02 | 1.02 | [-0.38, +0.42] | 0.940 |
| loglen | surface | 1.136 | 1.769 | -1.59 | 0.20 | [-1.88, -1.33] | 0.002 |
| ent_exact | NER | 0.394 | 0.051 | -0.18 | 0.84 | [-0.65, +0.32] | 0.480 |
| ent_cut | NER | 0.086 | 0.287 | -1.23 | 0.29 | [-2.05, -0.55] | 0.002 |
| type_match | NER | 0.454 | 0.393 | -0.10 | 0.91 | [-0.73, +0.48] | 0.720 |
| first_func | POS | 0.011 | 0.097 | -0.40 | 0.67 | [-1.41, +0.26] | 0.200 |
| last_func | POS | 0.002 | 0.068 | -2.55 | 0.08 | [-5.22, -1.33] | 0.002 |
| inner_punct | surface | 0.107 | 0.294 | +0.06 | 1.06 | [-0.38, +0.52] | 0.828 |
| clause_end | surface | 0.336 | 0.328 | +0.46 | 1.58 | [+0.04, +0.88] | 0.032 |
| q_overlap | surface | 0.047 | 0.087 | -1.28 | 0.28 | [-2.40, -0.47] | 0.002 |

## B. Reranking effect (5-fold passage-grouped CV on val_tune IDK-MRC questions)

The reranker re-picks the span among the top 20 only where the reader answers; abstentions are unchanged. Reader alone: 79.49. Paired against the reader, 10000 passage resamples.

| features | CV score | diff vs reader | 95% CI | p | answers changed |
|---|---|---|---|---|---|
| reader only (logp, rank1) | 79.49 | +0.00 | [0.00, 0.00] | 2.0000 | 0 |
| + surface | 78.62 | -0.87 | [-1.78, 0.05] | 0.0606 | 59 |
| + NER | 79.10 | -0.39 | [-1.07, 0.27] | 0.2420 | 27 |
| + POS | 79.35 | -0.13 | [-0.37, 0.00] | 0.0958 | 3 |
| all | 78.35 | -1.14 | [-2.02, -0.26] | 0.0124 | 57 |

## C. Typology: Gemma minus reader by question type (val_tune IDK-MRC questions)

Positive = Gemma better. Same questions; 10000 passage resamples. With 8 types, about 0.4 types are expected to reach p < 0.05 by chance.

| qtype | n | reader | Gemma | diff | 95% CI | p |
|---|---|---|---|---|---|---|
| what | 319 | 74.6 | 74.8 | +0.19 | [-3.74, 4.09] | 0.9318 |
| who | 166 | 79.4 | 86.6 | +7.24 | [1.36, 13.43] | 0.0134 |
| when | 169 | 89.7 | 76.5 | -13.12 | [-19.20, -6.84] | 0.0006 |
| where | 110 | 75.1 | 69.5 | -5.61 | [-12.76, 1.38] | 0.1146 |
| num | 141 | 84.0 | 78.2 | -5.79 | [-13.29, 0.81] | 0.0912 |
| why | 15 | 66.7 | 72.1 | +5.45 | [-16.67, 21.93] | 0.5932 |
| how | 21 | 77.6 | 52.2 | -25.35 | [-48.26, -5.55] | 0.0102 |

## D. Router answers on new-segment questions (shift_dev_tune + val_tune new)

POS tag of the first and last word of the answer (top 6 each):

| answers | edge | tags |
|---|---|---|
| correct (89) | first | NNO 45%, NNP 27%, NUM 22%, ADV 2%, PPO 2%, VBT 1% |
| correct (89) | last | NNP 64%, NNO 18%, NUM 9%, ADJ 2%, UNS 2%, CSN 1% |
| too long (30) | first | NNO 47%, NUM 13%, PPO 10%, VBT 10%, NNP 7%, KUA 3% |
| too long (30) | last | NNP 67%, NUM 20%, NNO 13% |

Trimming a leading function word (POS in the set above): 6 answers change score; +0.78 points [-1.08, 2.59], p 0.4088.
