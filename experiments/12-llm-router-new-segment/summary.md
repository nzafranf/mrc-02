# 12 · llm · router new segment

**Scope** llm · **Name** router new segment · **Variants** R0, R-all, R-unc(t), R-cand(t) · **Status** done;
test submission #2 (2026-12-13)

**Differentiating point.** Not a bare LLM call: questions are first segmented by passage source; only those on
passages outside IDK-MRC go to the LLM, which sees the reader ensemble's top 5 candidates, must copy its answer from
the passage, and is checked against the passage before its answer is used (exact substring, else snapped to the
closest span, else the reader's answer). Questions on IDK-MRC passages keep the 11 reader system. Fixed beforehand in
[PREREG.md](PREREG.md).

**Verdict (shift-dev).** Every routing variant beats the reader by a wide margin. The one selected on shift_dev_tune,
R-all (LLM answers every new-segment question), scores 86.0 on shift_dev_report against 55.8 for R0 (+30.2, 95% CI
[22.7, 38.0]). L1, L2 (20 of 23 reader abstentions recovered) and L3 (174 of 174 answers exact substrings) held.
On the test the router scored 81.32 against 57.04 for 11 (identical answers on the IDK-MRC questions, 701 of 1097
new answers changed, standard error of the difference at most 1.37): about +43 points on the new questions, more
than shift-dev's +30. The feared LLM bias of shift-dev did not inflate the gain; shift-dev understated how hard
student questions are for the span reader.

## Pipeline
| Step | Command | Output |
|---|---|---|
| LLM on shift-dev (41 calls) | `python experiments/12-llm-router-new-segment/router.py call --split shift_dev_tune shift_dev_report` | `work/llm_shift_dev_*.jsonl`, raw responses with reasoning in `work/cache/` (gitignored) |
| Score and select | `router.py evaluate` | [analysis/results.md](analysis/results.md), `work/selected.json` |
| LLM on routed test questions | `router.py call --split official_test --workers 6 --rpm 15` | `work/llm_official_test.jsonl` (gitignored) |
| Test decisions | `router.py test-file`, then `mrc.make_submission --as-is` | `runs/<system>/`, `experiments/global/submissions/official_test/` |

LLM: `gemma-4-31b-it` on the Gemini API free tier, thinking on (its `<thought>` block is kept in every cached
response), temperature 0, one call per passage with all its routed questions.

## Results (shift-dev; full grid in analysis/results.md)
| system | t | shift_dev_tune | shift_dev_report |
|---|---|---|---|
| R0 (11, no LLM) | | 69.95 | 55.77 |
| R-unc | 0.9 | 84.31 | 83.53 |
| R-cand | 0.9 | 81.39 | 78.76 |
| **R-all** | | **86.65** | **86.00** |

- More routing is better at every t; restricting the LLM to the reader's candidates (R-cand) costs 3 to 5 points:
  the right answer is often not among them.
- The LLM abstains on 16% of shift_dev_report (true 16%), with every unanswerable question correct.

## Limits
- shift-dev bias toward LLM readers (above); Gemma is a Google model and the shift-dev verifiers were Gemini.
- IDK-MRC questions are not routed: not tested here, and the reader is at 81.5 on them.
