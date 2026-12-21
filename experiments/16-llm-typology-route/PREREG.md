# 16 · llm · typology route: pre-registration

Written 2026-12-14, after the exploratory analysis in 15 (val_tune only) and before val_report is scored for any
system in this experiment.

## Question
13 found that sending every IDK-MRC-segment question to Gemma does not help (M3 failed). 15 (val_tune) found the
reason: the gap depends on question type. Gemma is better on "who" (+7.2, p 0.013) and worse on "when" (−13.1,
p 0.0006), so the two cancel out. Does routing by question type help on held-out questions?

## Fixed parts
- Question type: the rule-based wh-word typology of 15 (`errors.py: qtype`), on the question text only.
- Gemma answers: 12's prompt and grounding (reader top-5 candidates, one call per passage with all its questions;
  answer = grounded span, else the reader's answer). On val they already exist (13); nothing is re-called.
- Base system I0 = #2 (12_router): the reader (11 ENS+seg) on IDK-MRC-segment questions, Gemma on new-segment ones.
  New-segment questions are not changed by anything here.

## Variants (IDK-MRC-segment questions only)
- **T-who** (primary): Gemma's answer for "who" questions, reader for all others.
- **T-sel** (secondary): Gemma for every question type whose val_tune difference (Gemma − reader) is > 0 with n ≥ 20.
  On val_tune that is "what" and "who"; the script recomputes it and asserts this.

## Expectations (val_report, 10000 passage-clustered resamples)
- **Y1**: T-who beats I0 on val_report's IDK-MRC "who" questions (151), 95% CI above 0.
- **Y2**: T-who beats I0 on all val_report IDK-MRC questions (962), point estimate above 0 (the expected size,
  about +1, may not reach significance; the CI is reported).
- **Y3**: T-sel is not better than T-who on val_report (the "what" gain on val_tune, +0.19, was noise).

## Test submission rule
If Y1 holds and Y2's point estimate is above 0, Gemma is called on the 85 test passages containing an IDK-MRC
"who" question (all questions of each passage in one call, as on val), and #3 = #2 + T-who is submitted. Expected
test change: about +0.5 overall on about 154 changed answers, against a noise bound of 100 x sqrt(154) / 1935 = 0.64.
The test cannot resolve an effect this size, so val_report is the confirmation and the test score is a sanity check
(no drop larger than about 1.3, twice the bound). Otherwise, nothing is submitted.
