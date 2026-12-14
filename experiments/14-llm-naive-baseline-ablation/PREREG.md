# 14 · llm · naive baseline ablation: pre-registration

Written 2026-12-14, before any call in this experiment.

## Question
12 claims its gain comes from a *grounded, reader-assisted* LLM, not from a bare API call. This was never measured.
14 runs the same model (`gemma-4-31b-it`, Gemini API, thinking on, temperature 0, one call per passage with all its
questions, same JSON output format) with the pipeline's parts removed one at a time.

## Prompts
- **P-bare** (naive call): "answer each question based on the passage; if the passage does not contain the answer,
  give an empty string" + the JSON format. No copy instruction, no candidates.
- **P-copy**: 12's prompt with the candidate lines and the sentence about candidates removed (answer copied exactly
  from the passage, as short as possible but complete).
- **P-12**: 12's prompt (existing answers from `experiments/12-llm-router-new-segment/work/`, not re-called).

## Systems
Every question on these sets is new-segment, so 12's R-all sends all of them to the LLM.
- **N**: P-bare answer as returned (an unparsed response = no answer). This is the "pure API call".
- **N+G**: P-bare answer through 12's grounding (exact substring, else snap to the best passage span with F1 ≥ 0.5),
  falling back to the reader (11, ENS+seg) when ungrounded or unparsed, exactly as 12.
- **C**, **C+G**: the same for P-copy.
- **F-raw**: P-12 answer as returned. **F**: 12's R-all (P-12 + grounding + fallback).

## Sets
- Primary: **shift_dev_report** (100 questions, 20 passages), as in 12.
- Secondary: **val_new**, the 96 new-segment questions of val_tune + val_report (82 passages, human-written gold, all
  answerable). It is small, but its gold is not LLM-written.
- shift_dev_tune is also called and reported, but nothing is selected on it: no variant has a free parameter.

## Contrasts (paired, 10000 passage-clustered bootstrap resamples, score / EM / F1)
- D1 whole design: F − N.
- D2 grounding: N+G − N, C+G − C, F − F-raw.
- D3 copy instruction: C+G − N+G.
- D4 candidates (reader assistance): F − C+G.

## Expectations
- **Z1**: F beats N on shift_dev_report with the 95% CI above 0, with the EM difference larger than the F1 difference
  (a naive call paraphrases or overruns spans).
- **Z2**: grounding helps the naive call: N+G − N ≥ +1 point on shift_dev_report.
- **Z3**: D4 is exploratory: no direction is predicted for the candidates' contribution.

A failed Z1 is reported as such: it would mean 12's gain comes from the model, not the design.

## Not done
No test submission is planned. A pure API call does not count for the leaderboard (TA), and the test score of the
design is already known (#2).
