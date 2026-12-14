# 12 · llm · router new segment: pre-registration

Written 2026-12-13, after 11 and before any 12 LLM call.

## Why this experiment
After 11 (ENS+seg), questions on passages outside IDK-MRC ("new": 1097 of the 1935 test questions, student-written)
are the weak part: 55.8 on shift_dev_report against 81.5 on val_report, and the reader still leaves 37.5% of the new
test questions unanswered although the brief allows at most 20% unanswerable. A reasoning LLM reads long paragraphs
and paraphrase/multi-hop questions better than a span reader trained on short IDK-MRC passages. 12 routes new-segment
questions to an API LLM inside the pipeline: the LLM sees the reader's candidates, must answer with text from the
passage, and its answer is checked and snapped to a passage span before use. Questions on IDK-MRC passages keep
ENS+seg (the reader is at 81 there; out of scope).

## LLM
`gemma-4-31b-it` through the Gemini API (free tier, thinking on; its reasoning is stored with every response in
the cache). Temperature 0. One call per passage, covering all routed questions of that passage. Same model, prompt and
parameters for shift-dev and test.

## Prompt and grounding
Input: the passage, then each question with the top 5 ENS candidate spans (no scores) and the option "TIDAK ADA".
The model must return JSON, one item per question: the answer copied from the passage (shortest span that answers),
or "" when the passage does not answer it. Grounding, in order: exact substring of the passage (case and spacing
ignored) is kept; otherwise it is snapped to the passage span with the highest official F1 to it, kept if that F1 is
at least 0.5; otherwise the reader's answer is used. Unparseable output also falls back to the reader.

## Systems (new segment only)
- R0: ENS+seg from 11, no LLM.
- R-all: every new question takes the LLM's grounded answer (including "no answer").
- R-unc(t): the LLM's answer only where ENS is unsure (best-span probability below t), else R0.
- R-cand(t): as R-unc, but the LLM's answer is mapped to the ENS candidate with the highest F1 to it (kept if F1 at
  least 0.5, else R0's answer); an LLM "no answer" is kept.
t is chosen on shift_dev_tune from {0.1, 0.2, ..., 0.9}; the system to submit (R-all, R-unc or R-cand) is the one
with the best shift_dev_tune score. Every LLM call is made on all 203 shift-dev questions once, so all systems and
every t are scored from the same responses.

## Expectations (shift_dev_report, paired passage bootstrap, 10000)
- L1. The selected router beats R0 by at least 3 points, 95% CI above 0.
- L2. On answerable shift-dev questions that R0 leaves unanswered, the LLM gives an answer with F1 at least 0.5 for
  at least half of them.
- L3. At least 95% of the LLM's non-empty answers are passage substrings or snap with F1 at least 0.8.
Reported, no expectation: the share of new test questions unanswered after routing; calls and tokens used.

## Limits
- shift-dev was confirmed by Gemini models (10); Gemma is a different model from the same company, so shift-dev may
  favour it. The test score is the independent check.
- 100 report questions on 20 passages: wide intervals.
- The free tier's daily request cap limits how many test questions can be routed per day; routing is done before
  submission, never after seeing a test score.
