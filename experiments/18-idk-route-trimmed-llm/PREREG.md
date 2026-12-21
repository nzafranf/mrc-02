# 18 · route IDK-MRC questions between the reader and trimmed Gemma: pre-registration

Written 2026-12-19, before run.py exists and before any val_report number for these systems is computed.

## Question
16 routed IDK-MRC-segment questions by type using Gemma's untrimmed answers and found Gemma far worse on "when"
(−14.7 on val_report). 17's trim (S) removes the leading "tahun" and similar markers. An exploratory check on
val_tune (IDK-MRC segment, 945 questions) after 17:

| | reader | Gemma | Gemma + S |
|---|---|---|---|
| all | 79.49 | 76.36 | 80.57 |
| when | 89.7 | 76.5 | 91.4 |
| who | 79.4 | 86.6 | 87.0 |
| what | 74.6 | 74.8 | 75.9 |

Routing by type (Gemma + S for what / when / who) gave 81.55 and routing by reader confidence (Gemma + S when the
two disagree and 0.3 ≤ p_best < 0.9) gave 81.47, both in-sample. Picking the better of the two per question gives
86.68. Does routing hold up on held-out questions?

## Fixed parts
- Reader answer r: 11's 3-seed XLM-R ensemble with the IDK-MRC threshold (#2 and #3 use it on this segment).
- Gemma answer: 12's prompt and grounding (reader top-5 candidates, one call per passage), from
  12/work/llm_<split>.jsonl on val; an ungrounded answer falls back to r, as in 16.
- Trim S: 17's selected operations (work/selected.json there: containment snap τ = 0.5, cite, paren, lead), applied
  to non-empty Gemma answers. g = S(Gemma answer).
- Question type: 15's typology. New-segment questions are not touched by anything here.

## Systems (IDK-MRC-segment questions only)
- **I0**: r for every question (= #3 on this segment).
- **T** (type): g for question types whose val_tune mean (g − r) is > 0 with n ≥ 20, else r. The script recomputes
  the set and asserts {what, when, who}.
- **K** (confidence): g when normalize(g) ≠ normalize(r) and 0.3 ≤ p_best < 0.9, else r. Bins fixed as above.
- **A** (arbiter): logistic regression (scikit-learn, C = 1, class weights balanced) on val_tune questions where g
  and r differ, predicting whether g scores higher than r; features: question type one-hot (types with n < 20 merged
  into "other"), p_best, p_null, r empty, g empty, log(1 + words) of r and of g, token F1 between r and g. Output g
  when the predicted probability is > 0.5.

## Selection (val_tune only)
5-fold cross-validation grouped by passage (seed 0); in each fold T's type set and A are refit on the training
folds. The system with the highest cross-validated mean score is selected as **primary** (ties: the simpler one, in
the order K, T, A). It is then refit on all of val_tune.

## Expectations (val_report IDK-MRC segment, 962 questions; paired, 10000 passage-clustered resamples)
- **F1 (primary)**: the selected system beats I0, 95% CI above 0.
- **F2**: on "when" questions, g is not worse than r (point estimate ≥ 0), i.e. 16's "when" deficit was the
  boundary convention, not content.
- **F3**: T, K and A each have a point estimate above 0 against I0.
- Reported: g vs r by question type on val_report (compare 16's table), the per-question oracle, A's coefficients.

## Test submission rule
If F1 holds: Gemma is called (12's prompt and candidates, one call per passage, all its questions) on the 424 test
passages of the IDK-MRC segment, S is applied, and #4 = #3 with this segment's answers chosen by the selected system
is built and offered for submission. The script prints the number of changed answers k and the bound
100 x sqrt(k) / 1935. Expected: about +2 on the segment, +0.7 to +1.0 overall. If F1 fails, no calls are made.
