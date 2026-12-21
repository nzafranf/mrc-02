# 11 · Selecting grounded answers for token F1

Goal: maximize token F1 under the released course scorer. Use the dev and validation
predictions of the same three IndoBERT checkpoints as experiment 09. Train the
question-only probe only on internal train, all selection and calibration only on
internal dev. Score official validation after freezing a decision rule. Never expose
test labels, infer a label from the other questions in a passage or use public
IDK-MRC / TyDiQA-ID checkpoints or records.

Compare the existing exact-match consensus with a weighted logistic verifier.
Give each candidate its actual token F1 for the positive vote and the F1 of
abstaining for the negative vote. A span that would receive no credit either way
has zero weight. Choose the span with highest score, abstain at a fixed logit of 0.
Ablate the explicit typography cues and the question-only TF-IDF probe. Select by
five-fold out-of-fold F1 grouped by passage on dev (C = 0.01, 0.1, 1).
Report validation F1, EM, answerable F1, abstention accuracy, and a passage-paired
95% bootstrap interval for F1 vs 09. Also report the oracle over the same candidates.
The internal dev set previously guided encoder checkpoint selection, so the fold
scores are for tuning, not a generalization estimate.
