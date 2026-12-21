# 17 · answer trim to the student span convention: pre-registration

Written 2026-12-19, before run.py exists and before any val_report number for these variants is computed.

## Question
#2 (12_router) has the largest EM-F1 gap on the leaderboard: EM 76.49, F1 86.15 (gap 9.7), against 78.97 / 85.46
(gap 6.5) for the top team. Its answers overlap the gold but are not exact. Can Gemma's answers be trimmed to the
gold span convention (shortest core span) without losing content, so that partial matches become exact matches?

## What was looked at before writing this (disclosure)
- 15 (val_tune, shift_dev_tune): the router's lost points on new-segment questions are 53.5% "too long".
- A scratch check on the 96 val "new" questions (val_tune + val_report, the only gold from the student population
  of the test's new segment): Gemma answered 67, 35 exact, 29 partial; in 24 of the 29 the answer is longer than
  the gold and in 26 the gold is inside the answer. The patterns seen there (leading "tahun", "kira-kira",
  "Alm."; trailing "[2]" and parentheticals; a second list item after a comma) motivated the rules below.
  **So the 96 val-new questions are not clean held-out data for the rules.** Their val_report half is reported,
  but the clean confirmation is val_report's IDK-MRC-segment questions, which no one has inspected for this purpose.
- 13 evaluated a different boundary module (snap to the best-F1 reader candidate, which can leave Gemma's answer,
  plus mined edge-token rules) on val_report and then withheld it because it hurt on Sonnet-written shift-dev.
  val_report has therefore been used once for a related module; this is stated in the write-up.
- Gold-length profile: train (IDK-MRC) and val gold have median 2 words for who / when / where / num; the 96
  val-new golds have median 2 words, mean 4.7; Gemma's val-new answers median 3, mean 5.9.

## Fixed parts
- Answers trimmed: Gemma's grounded answers from 12 (12/work/llm_<split>.jsonl), only when non-empty. Empty
  answers (abstentions) and reader answers are never changed.
- Reader candidates: 3-seed XLM-R large ensemble, top 20 spans with probabilities (`ensemble(..., keep=20)`).
- Question type: 15's rule-based typology (`errors.py: qtype`).
- Metric: official (EM+F1)/2 with the organizers' normalization.

## Operations (applied in this order)
1. **C(τ), containment snap.** Among the reader's top-20 spans whose normalized tokens form a contiguous,
   strictly shorter part of the normalized answer, take the most probable one; output it if its probability is
   at least τ. Unlike 13's snap it never leaves Gemma's answer: the LLM chooses the content, the reader the edges.
   τ ∈ {off, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5}, chosen on val_tune.
2. **Rules**, each tested on its own:
   - **cite**: delete bracketed citation markers `[n]`.
   - **paren**: delete a trailing parenthetical `( ... )` at the end of the answer.
   - **lead**: delete leading modifiers, repeatedly: tahun (only before a token with a digit), sekitar,
     kira-kira, kurang lebih, alm., almarhum, almarhumah, sejenis, pada, di, oleh, sebagai.
   - **list**: for who / where / num questions, cut at the first comma or semicolon.
   A rule never produces an empty answer (it then leaves the answer as it was).

## Selection (val_tune only)
- τ: the value that maximizes the mean score over val_tune questions with a non-empty Gemma answer (all segments).
- Rules: after C(τ), a rule is kept if, on the val_tune questions where it changes the answer, wins > losses and the
  mean change is > 0. The kept rules are applied together, in the order listed. System **S** = C(τ) + kept rules.

## Expectations (val_report; paired, 10000 passage-clustered resamples)
Population P = val_report questions with a non-empty Gemma answer. Baseline = Gemma's untrimmed answer.
- **E1 (primary)**: S beats the baseline on P's IDK-MRC-segment questions, 95% CI above 0.
- **E2**: S does not lose on P's new-segment questions (val-new, student population; seen during design):
  point estimate ≥ 0.
- **E3**: on P, S raises EM by more than it lowers F1 (the change in score comes from EM).
- Reported, not gates: each operation's wins / losses / exact sign-test p on val_report (the "convention profile");
  the change on shift_dev_tune / shift_dev_report (Sonnet-written gold, a different convention; 13 saw its snap hurt
  there); C alone vs rules alone.

## Test submission rule
If E1 holds and E2's point estimate is ≥ 0, #3 = #2 with S applied to the non-empty Gemma answers of new-segment
test questions (IDK-MRC-segment answers, from the reader, are unchanged) is built and offered for submission
(the user submits). The script prints the number of changed answers k and the noise bound 100 x sqrt(k) / 1935.
No API calls. Otherwise nothing is submitted and the result is reported as is.
