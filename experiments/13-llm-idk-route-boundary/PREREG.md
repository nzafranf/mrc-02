# 13 · llm · idk route boundary: pre-registration

Written 2026-12-13 while the Gemma calls on val_tune / val_report were running, before any 13 number was computed.
Known at this point: test #1 (11, reader only) 57.04; test #2 (12, Gemma on new-segment questions) 81.32 with EM
76.49 and F1 86.15.

## Why this experiment
Two open points after 12.
1. **Boundaries.** EM trails F1 by 9.7 points on the test. With the IDK-MRC part estimated from val_report (EM 76.8,
   F1 83.9), the new part is at about EM 76 and F1 88, a 12-point gap: the LLM's answers overlap the gold but often
   start or end elsewhere. Answer lengths do not show a one-sided bias (LLM median 3 words, human IDK-MRC gold median
   3), so the fix has to learn where human annotators put boundaries. shift-dev cannot teach that: its gold is
   Sonnet's (median 2 words). The only human span annotations we may use are IDK-MRC train and validation.
2. **IDK-MRC questions** (838 of the test) are still reader-only. Whether the LLM helps there, and on which
   questions, needs labelled data of that kind: validation.

## Data and LLM
Gemma 4 31B with the 12 prompt, parameters and grounding, called on every question of val_tune (991) and val_report
(1012), one call per passage. Selection on val_tune only; report on val_report; paired passage bootstrap (10000).
Segments as in 11: val_tune 945 idk / 46 new, val_report 962 / 50.

## Part A: boundary module (non-LLM, applied to the LLM's non-empty answers)
- B0: the grounded LLM span as is (12).
- B-snap(r): among the reader ensemble's top 20 candidate spans whose token F1 with the LLM span is at least r, take
  the one with the highest ensemble probability; none, keep the LLM span. r in {0.5, 0.6, 0.7, 0.8}. The reader was
  trained on human IDK-MRC spans, so it carries their boundary convention.
- B-rules: edge-token rules mined from val_tune: for LLM answers with EM 0 and F1 above 0, count the tokens the answer
  has in excess at its left or right edge; every such token seen at least 3 times is a candidate rule "drop this
  token at this edge". Rules are added greedily in order of val_tune gain, while a rule gains at least 2 questions.
  The rules only strip edge tokens, so the answer stays a passage span.
- B-snap(r)+B-rules: snap first, then rules.
The module with the best val_tune score on LLM answers (all val_tune questions answered by the LLM) is selected.

## Part B: routing IDK-MRC questions (boundary module from Part A applied to LLM answers)
- I0: reader ensemble with the 11 threshold (current).
- I-all: the LLM answers every IDK-MRC question.
- I-unc(t): the LLM answers where the ensemble's best-span probability is below t, t in {0.1, ..., 0.9}.
Selected on val_tune's idk questions.

## Expectations (val_report)
- M1. The selected boundary module raises the official score of LLM answers on val_report, 95% CI above 0, and
  raises their EM by at least 2 points.
- M2. I-all scores below I0 on val_report's idk questions (the reader is at about 95% on IDK-MRC's unanswerable
  questions, which are built as lexical-overlap traps).
- M3. The selected IDK routing beats I0 on val_report's idk questions, 95% CI above 0.

## Test submissions (one change each)
- #3: #2 plus the selected boundary module on the new-segment LLM answers. The IDK-MRC answers are unchanged, so the
  difference to #2 measures the boundary module on student-written gold.
- #4: #3 plus the selected IDK routing (only if M3 held). The new-segment answers are unchanged from #3.

## Limits
Boundaries are learned from IDK-MRC annotators; student annotators of the new part may follow other conventions.
#3 checks that directly.
