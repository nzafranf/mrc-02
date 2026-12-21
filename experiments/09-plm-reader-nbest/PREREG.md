# 09 · plm · reader · nbest: pre-registration

Written 2026-12-13, before any 09 run.

## Why this experiment
The official test set (released 2026-12-12, 1935 questions) has two parts: 853 questions on IDK-MRC passages, like
our train and validation, and 1082 new questions written by students for the course's individual task (one
paragraph of 5 to 12 sentences, at least 80% answerable, paraphrase and multi-hop questions favoured, distractors and
lexical-overlap traps). 08 saved no checkpoints and no candidate spans, so it can neither predict the test set nor
feed an ensemble or a router. 09 retrains the two best 08 readers to provide both, under a cleaner protocol.

## Protocol (changes from 08)
- Train: `data/raw/train.jsonl` (8042), as 08. Extra IDK-MRC data: none. After removing questions already in our
  train and every passage that also occurs in validation or test, nothing is left (`mrc.prepare_external`), so any
  further IDK-MRC question would be validation or test gold.
- Selection: `val_tune` (991 questions, half of official_val by passage). Report: `val_report` (1012, the other
  half; nothing is tuned on it). 08's scores were tuned and reported on the same 2003 questions.
- Metric: the leaderboard's, (EM + F1) / 2 with the organizers' normalization (`mrc.official_metric`, verified equal
  to `data/raw/scoring_script.py`). Epoch and threshold are chosen for it on val_tune.
- 6 epochs (08: XLM-R-large and mDeBERTa-v3-base both peaked at epoch 6, flat after). Seeds 13, 42, 87. Same
  learning rates as 08 (large 1.5e-5, base 3e-5).
- Outputs per run: top 20 candidate character spans and the null score for val_tune, val_report and test; checkpoint
  kept in the Kaggle output.

## Expectations (checked on val_report)
- E1. XLM-R-large stays ahead of mDeBERTa-v3-base on the official score, averaged over 3 seeds (08: +2.1 F1, one seed).
- E2. Seed spread of XLM-R-large on val_report is at most 1 point of official score.
- E3. Each model's val_report score is lower than its val_tune score (val_tune is selection-optimistic); the gap is
  reported as the size of 08's optimism.

## Not claimed here
Nothing about the 1082 student-written test questions: no labelled data in train or validation resembles them.
Ensembling, routing and heuristics are separate experiments that start from these runs.
