# 18 · route IDK-MRC questions between the reader and trimmed Gemma: summary

## Question
16 found Gemma far worse than the reader on IDK-MRC "when" questions and did not route. 17's trim (S) removes
boundary markers such as a leading "tahun". With trimmed Gemma (g), does routing IDK-MRC questions between the reader
(r) and g help on held-out questions?

## Method (PREREG.md, written before run.py)
Three routers, selected by 5-fold passage-grouped CV on val_tune and confirmed on val_report (962 questions,
10000 passage-clustered resamples):
- **T**: g for question types where g beat r on val_tune (what, when, who).
- **K**: g when g and r differ and the reader's p_best is in [0.3, 0.9).
- **A**: a logistic chooser on disagreements (question type, p_best, p_null, emptiness, lengths, F1(r, g)).

## Results
CV on val_tune: K 81.47, T 81.24, **A 81.68** (selected), reader 79.49.

| val_report system | score | diff vs reader [95% CI] | given g |
|---|---|---|---|
| reader (I0, = #3 here) | 82.60 | | 0 |
| **A (primary)** | 84.26 | **+1.66 [0.16, 3.18]**, p 0.029 | 82 |
| K | 84.27 | +1.67 [0.29, 3.06] | 83 |
| T | 83.50 | +0.91 [−0.95, 2.79] | 673 |
| g everywhere | 82.32 | | 962 |
| oracle max(r, g) | 88.78 | | |

- **F1 held**: the selected chooser beats the reader on held-out questions.
- **F2 failed**: on "when", g is still −4.05 [−9.1, 0.7] below r. The trim closed most of 16's −14.7 gap (the
  boundary part), but not all of it.
- **F3 held**: all three routers are above 0; type routing alone is weakest and not significant.
- What the chooser learned: it trusts Gemma less when the reader is confident (p_null −1.60, p_best −0.73), more for
  "who" (+0.72), less for "where" and "num". Confidence routing (K) does as well as the learned chooser, so the
  practical lesson is "use the LLM where the reader is unsure", not "use the LLM for type X".
- Where it acts: the chooser overrides the reader on about 9% of questions. The oracle (88.78) shows most of the
  disagreement value is still unclaimed.

## Test
F1 held, so Gemma was called on the 424 test IDK-MRC passages (838 questions; several reruns to fill passages lost
to HTTP 503s; 558 grounded exact, 279 "no answer", 1 unparsed). #4 = **18_route** =
#3 with the chooser on the IDK-MRC segment: `experiments/global/submissions/official_test/18_route/` (gitignored).
It changes 99 answers vs #3 (51 answer → other answer, 41 no answer → answer, 7 answer → no answer); noise bound 0.51.
Expected from val (+1.66 on the segment, about 0.2 per changed answer): +0.7 to +1.0 overall.

**Test score (#4, 2026-12-19): 82.17 / EM 77.16 / F1 87.18**, +0.62 over #3, above the 0.51 bound. On the IDK-MRC
segment that is +0.62 x 1935 / 838 = +1.43, close to val_report's +1.66: the validation estimate transferred, as
expected for a segment from the same source as val (17's student-segment estimate did not).

## Limitations
- val_report has now been used by 13, 16, 17 and 18; it is still unseen for each specific system, but repeated use
  of one held-out half inflates the chance that one of the successes is luck.
- The selected system (A) and the simpler K are indistinguishable on val_report.
