# Experiment 23 · Comparing candidate answers in both orders

Aldo · aldo/23-evidence-review · 21 December 2026

## Plan before scoring

Use the same frozen Gemma 4 31B Q4_K_M and llama.cpp runtime as experiment 22.
Instead of generating more text, ask the model to pick a letter corresponding
to a literal answer or abstention. Hide the source of each answer. Shuffle
the candidates deterministically (seed 42) and repeat with the list reversed.
Map both choices back to their spans. This tests whether a second look at
a small set of alternatives can resolve boundaries without inventing text.

For official validation, use the Qwen first pass, both Gemma reviews where
available, the XLM-R ensemble and the best nonempty spans of its three seeds.
Review prior disagreements and reader agreements with absolute null margin
at most five. Use the original reader elsewhere. For synthetic questions use
only the three decoder outputs and abstention. Drop invalid and normalized
duplicate choices. Skip singleton lists. No model receives IDs or labels.

The primary comparison adds mean choice probability, order agreement and
a log probability contrast for the two proposals to experiment 22's binary
logistic selector, with C = 0.1 and the same score weights. Compare with
its exact five-fold predictions on 2,003 questions and reproduce every fold.
Also check the original val_tune to val_report split. Save paired 95% intervals
from 10,000 bootstrap draws by passage. Use the released course scorer.

Secondary comparisons include taking the top choice directly when both
orders agree, limiting these overrides to nonempty proposals, and fitting
a compact pairwise ranker with and without evidence from both orders.
For synthetic questions retain the direct experiment 22 review as reference
and measure the two override rules separately. These experiments reuse
development labels and are exploratory. Keep all test information outside
this experiment.

## Scope and limits

On the original 2,003 questions, 244 predictions from 22 have positive
token overlap but miss exact match. Allowing an oracle with the answer key
to pick among all available candidates and abstention on every row gives
about 91.66. Restricting that oracle to today's reviewed rows reduces the
upper bound to 90.25. The unreviewed rows retain the experiment 22 answer.
These are diagnostics only. No gold answer is used to select a question,
generate options or decide a model prediction at evaluation time.

The actual batch contains 615 official questions and 175 synthetic
questions. Each question is presented twice, once per order. The score
for each letter is the probability among returned option tokens, with a
one-hot fallback if alternatives are unavailable. No source or reliability
indicator appears in the prompt.

The first 300 choices returned multiple option scores in only 33 cases.
Before opening predictions, add an agreement-only binary comparison
(votes). It uses a single signed feature recording agreement in both
orders for the review versus the reader. This removes any dependence on
how many alternative scores the server returned. Treat single-choice
outputs as votes, never as calibrated probabilities. Report the four
fixed subgroups from ceiling.py separately.

## Follow-up on nonempty answers

The broad binary comparison did not beat 22. After those results we split
the problem into choosing between two spans and deciding when to abstain.
The factor.py analysis fits regularized logistic models for each task
using stored XLM-R logits, seed support, agreement, length, and optionally
the two-order Gemma features. Blend the prior probability and both
specialists equally. Try the blend on each task separately and on both.
Replaying just the span blend scored 83.9898 on grouped validation,
+0.0353 [−0.4030, 0.4792]. This is an exploratory result.

The second private validation batch uses the same checkpoint and runtime.
Both XLM-R and the fallback reviewer must have different, valid, nonempty
answers. Show only these two spans, with new instructions and four invented
examples illustrating boundaries. Keep the first pass and the decisions
about abstention fixed. Use both orders on 249 official questions and 25
synthetic disagreements with Qwen.

Primary follow-up is the same span blend using the two-option choice
evidence. Secondary checks replace the span when both orders agree, when
all four orders across runs agree, or when both new orders agree and the
original selector assigns 0.4 to 0.6 probability to the generated option.
Also report the span specialist alone. Use no fitted model on synthetic
questions. Reuse the same held-out folds and disclose all results.
