# Span boundary refinement: results and what goes in the report

As of 2026-12-28. For Naufal's review before the discussion with Aldo. Test numbers are analysis only: none of
these components was selected on test, and the span refiner was never submitted.

## Storyline

The largest remaining error after routing was the span boundary, not the answer content. Pipeline 1 had the
largest EM-F1 gap of every leaderboard submission scoring at least 80 (10.02 points). So we tried several ways to
correct boundaries. They came from different modelling families, in line with the brief's requirement to cover both
traditional machine learning with feature engineering and neural or PLM models:

| Family | Approach | Experiment |
|---|---|---|
| Rules from an inferred convention | Trim: containment snap plus cite, paren and lead rules | 17 (in Pipeline 1) |
| Traditional ML, linguistic features | Conditional logit over the top-20 spans with NER, POS and surface features | 15 |
| Traditional ML, tabular | Classifier over expanded and shortened literal spans, trained for EM | 27 (Aldo) |
| Traditional ML, gradient boosting | 77-feature reranker over every candidate answer | 26 (Aldo) |
| Neural | Span refiner: XLM-R large trained to cut an over-long marked span back to the gold span | 19 |

## Results

| Experiment | Selection result (validation) | Decision | Test (analysis only) |
|---|---|---|---|
| 17 trim | +6.94 [4.64, 9.31] on IDK-MRC val_report; +16.01 on 35 student questions | Submitted (#3) | +0.24 overall; student passages +0.42 [−0.29, 1.14] |
| 15 NER/POS rerank | Features significant (cutting an entity ×0.29, function-word end ×0.08, clause boundary ×1.58) but reranking −1.14 [−2.02, −0.26] | Rejected | Not run (no test predictions) |
| 27 EM boundaries | EM 80.63 → 80.83 (11 spans), uncertain | Not submitted | Needs Aldo |
| 26 reranker | −0.71 vs Pipeline 3 | Rejected | Needs Aldo |
| 19 span refiner | IDK-MRC +0.14 [−0.90, 1.22]; student −6.44 [−14.66, −0.23] on 35 questions; G1 failed | Rejected, not submitted | Student +0.21 [−0.30, 0.72] at the pre-registered θ = 0.9 |

**Span refiner on test** (`analysis/refiner_test.md`, `refiner_test.py`). R(θ) replaces Pipeline 1's trimmed
Gemma answer on student passages, as the pre-registered rule would have done.

| θ | Student Δ vs Pipeline 1 [95% CI] | Changed | Better / worse | Overall score |
|---|---|---|---|---|
| **0.9 (selected on val_tune)** | +0.21 [−0.30, +0.72] | 28 | 12 / 9 | 82.29 |
| 0.7 | +0.41 [−0.21, +1.05] | 41 | 19 / 13 | 82.40 |
| 0.5 | +0.38 [−0.32, +1.09] | 55 | 25 / 19 | 82.39 |
| 0.0 | +0.23 [−0.51, +0.97] | 58 | 25 / 22 | 82.30 |

Rows other than 0.9 are sensitivity only. Of the 121 student answers where Pipeline 1 is too long, the refiner
makes only 13 exact.

## What the results say

1. **The validation verdict on the refiner was too harsh for student passages, but rejecting it cost little.** The
   −6.44 came from 35 questions; on the 1,097 student test questions the effect is +0.21 with an interval around
   zero. Submitting it would have moved the score from 82.17 to about 82.29, within noise.
2. **It cannot fix what it never learned.** The refiner was trained by widening IDK-MRC gold spans, so it learned
   the IDK-MRC convention. Student gold spans are shorter and rarely enumerations (`backlog_findings.md`, section
   2b). It removes only 13 of 121 over-long student answers. The bottleneck is the training signal for the student
   convention, not the model family.
3. **Feature engineering confirms the cues and adds nothing.** The NER, POS and surface cues are real and
   statistically significant. A fine-tuned span-extraction model already encodes them, so reranking with them
   lowers the score.
4. **All five approaches point the same way.** Boundary errors are where the points are, and the right content is
   usually already among the candidates (oracle +2.75). Neither rules, features nor a second neural model learned
   the student convention from IDK-MRC-style data.

## Proposal for the report

- **In:** one subsection, "Span boundary refinement" (about half a page), placed after the pipelines:
  - motivation in one sentence (largest EM-F1 gap);
  - the family table above, with the selection result and decision columns;
  - the refiner's test result as analysis: the pre-registered θ only, with its interval, plus findings 2 and 3.
- **In, short:** finding 4 as the closing sentence, tied to the oracle bound.
- **Out:** the θ sensitivity rows (selection on test would be implied), raw feature coefficients beyond the three
  quoted above, and experiments 26 and 27 unless Aldo confirms the numbers and test predictions.
- **Wording:** follow the writing rules in `backlog_findings.md`. State the approaches and results as facts;
  no framing about why we report them. Define every technique where it first appears (decision 15).

## Sketch of how the subsection reads (outline, not final text)

Status: content and placement approved by Naufal (2026-12-28); final wording comes in the single revision after
the discussion with Aldo converges.

1. One sentence: after routing, most remaining loss is in span boundaries (Pipeline 1's EM-F1 gap of 10.0 points),
   so we tested boundary correction from several modelling families.
2. Table: family, method (one line each, defined), validation result, decision.
3. Two or three sentences per finding, in this order: the rules (17) help on IDK-MRC validation but transfer
   weakly to student passages; linguistic features (15) are significant cues that the span-extraction model
   already uses; the neural span refiner (19) learns the IDK-MRC convention it was trained on.
4. The refiner's test result at θ = 0.9 as post-hoc analysis, in one sentence with its interval.
5. Closing sentence linking to the oracle bound: the right content is usually among the candidates, and what is
   missing is a signal for the student span convention.

