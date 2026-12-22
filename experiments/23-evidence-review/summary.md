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

## Results

The best follow-up reached **84.18**, up **0.22 points** from experiment 22
on all 2,003 official validation questions. The paired 95% interval spans
−0.19 to +0.64. This result is worth retaining for further validation, but
the effect is too small and uncertain to recommend replacing the existing
system. No test inference or competition submission was made for 23.

| Method | EM | Token F1 | Mean | val_report mean |
|---|---:|---:|---:|---:|
| 22 fallback | 80.28 | 87.63 | 83.95 | 84.94 |
| All options, binary selector | 80.33 | 87.42 | 83.88 | 85.29 |
| All options, agreement only | 80.38 | 87.37 | 83.88 | 85.29 |
| All options, direct override | 75.59 | 83.27 | 79.43 | 80.34 |
| All options, override nonempty spans only | 79.18 | 87.27 | 83.22 | 84.72 |
| All options, ranker with evidence | 79.98 | 87.14 | 83.56 | 85.00 |
| All options, ranker without evidence | 79.68 | 86.93 | 83.31 | 84.77 |
| Two spans, blend | **80.63** | **87.72** | **84.18** | 85.76 |
| Two spans, specialist alone | 80.43 | 87.72 | 84.07 | 85.91 |
| Two spans, direct override | 80.33 | 87.66 | 84.00 | 85.51 |
| Two spans, agreement across both prompts | 80.18 | 87.53 | 83.86 | 85.40 |
| Two spans, override uncertain decisions | 80.13 | 87.35 | 83.74 | 85.22 |

The main columns use the same five held-out passage groups as 22. The final
column uses a single split of 991 training and 1,012 evaluation questions.
Those 1,012 questions also appear in the full evaluation. They are not
independent confirmation of the gain.

The broad reviewer changed its answer after order reversal on 75 of 615
official questions. Direct overrides increased abstentions from 728 to 804
and scored 32.02 on the 159 answerability disagreements, down from 62.99.
The binary selector's gain was −0.08 [−0.51, +0.35]. We therefore kept
the original answerability decision. The second prompt changed both the
available choices and the wording of instructions, so the effect of these
two changes cannot be isolated.

For the two-span prompt, order reversal changed 17 of 249 official decisions.
The blend averages three probabilities assigned to the reviewer's span by
the original chooser, the span specialist without choice evidence and the
same specialist with it. All three are trained within each fold. The blend
changed 42 answers, with 24 improvements, 15 regressions and 3 ties. It
preserved the exact set of empty answers. Gains by fold were +0.16, +0.73,
+0.54, −0.57 and +0.24. The standalone organizer score was 0.84176584596.

On 100 synthetic report questions, direct broad review scored 92.97 vs
92.69 for the reference. It lost 1.35 on synthetic tune. Direct two-option
review scored 92.03 on synthetic report and lost 1.27 on tune. Retain
the 22 procedure for new passages. The largest unresolved issue is producing
better candidates, including for questions where every model agrees on an
incorrect span. A better selector alone has limited room to help.

## Reproduction

Use experiment 22's environment, validation artifacts and scorer. The private
[Kaggle script](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-evidence23)
used two T4s. Versions 1–7 and 9 were canceled while queued. Version 8
completed 1,580 choices in 2,292 inference seconds. Version 10 completed 548
in 965 seconds. The server returned multiple option scores in 791 and 264
responses respectively. Rebuild both input digests before using the outputs.

~~~sh
p=.venv/bin/python
d=experiments/23-evidence-review
k=aldofhrzy/pbm-mrc-aldo-evidence23
mkdir -p "$d/out"
$p -B "$d/test_evidence.py"
$p -B "$d/stage23.py"
$p -B "$d/duel23.py"
kaggle kernels output "$k/8" -p "$d/out/verified8"
kaggle kernels output "$k/10" -p "$d/out/verified10"
$p -B "$d/ceiling.py"
$p -B "$d/assess23.py" verified8
$p -B "$d/factor.py" verified8
$p -B "$d/assess_duel.py" verified10 verified8
cmp "$d/out/scores.json" "$d/review_scores.json"
cmp "$d/out/factor.json" "$d/factor_scores.json"
cmp "$d/out/duel.json" "$d/duel_scores.json"
$p -B experiments/global/run.py mrc.make_submission --split-file data/processed/official_val.jsonl --pred "$d/out/duel_blend_oof.jsonl" --as-is --out "$d/out/duel_blend_validation.csv"
$p -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/duel_blend_validation.csv"
~~~

The aggregate files include [candidate ceilings](ceiling.json), [initial
comparison](review_scores.json), [separate tasks](factor_scores.json) and
[two-option review](duel_scores.json). The workers and raw results stay
private. A fresh GPU run requires a new reservation and private inputs.

## Private inference

On 22 December 2026 the owner requested a local test archive using the
two-span blend. Private Kaggle final23-run v1 reused the frozen model
and prompts. The original 22 procedure remains unchanged on new passages
and on all blank decisions. For the IDK segment, use the cached outputs
of 22. Reconstruct missing dense reviewer votes on 82 original packets
and compare 116 pairs of nonempty answers in both orders. Only input
passages, questions and grounded suggestions go to the private worker.

The local selector was fitted on all 2,003 validation questions after
reproducing the original held-out predictions and fold assignments.
The original selector matched 22 on all 116 affected cases. The blend
changed 32 nonempty answers. The organizer's CSV reader verified the
local archive, including the expected header. Additional checks verified
all 1,935 IDs in order, literal spans, unchanged abstentions and one
file named submission.csv. No competition submission was made.
