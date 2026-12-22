# Experiment 27 · Exact match boundary correction

Aldo, 22 December 2026, aldo/27-em-boundaries

## Decision rule fixed before scoring

Keep the blank answers of experiment 23. Of its 388 validation misses,
103 spans were too long and 96 were too short. Experiment 26 had
exact alternatives for only 94 of those 199. Generate both expansions
and contractions and train on exact match alone. Experiment 19 trimmed
marked spans with XLM-R. Here a tabular classifier scores individual
literal spans, including spans extending beyond every reader proposal.

Use the same 2,003 official validation questions and the same five
held-out folds over 968 passage groups as experiment 23. Reuse its
predictions only in local postprocessing. Never use another fold's
fitted predictions as training inputs. The training targets for the
second model come from four validation folds, so these results are
exploratory. No internal holdout, test inference or competition submission.

## Representation and training

Start from the nonempty frozen proposals of 26. Take the first literal
occurrence of each, which may miss the intended occurrence for repeated
strings. Generate variants by moving one edge one or two words at a
time. Keep the original punctuation inside the span. Block expansions
across periods, exclamation marks, question marks, semicolons and
line breaks. Group variants by the organizer's normalized text. This
expands 3,457 nonempty candidates to 21,539. Each candidate is positive
only if it matches at least one accepted alias after normalization.

Fit an auxiliary boundary classifier on 4,415 groups from course train.
For each group, generate edits around the first annotated span at the
provided offset. Exclude repeated validation questions, normalized
passage matches and shared eight-word sequences. Drop groups without
both a positive and a negative. The 212 features include capitalization,
numbers, spacing and punctuation, question overlap and Indonesian
function words around both endpoints.

For each held-out fold, train a second classifier on the other four.
Combine the auxiliary probability and boundary features with 38
features from frozen models, including XLM-R start/end logit gaps across
three seeds, Qwen and Gemma votes and two-order review evidence.
The control omits the auxiliary probability. Both stages use histogram
gradient boosting with 140 iterations, learning rate 0.065, nine leaves,
minimum leaf size 24, L2 of 2, feature fraction 0.8, no early stopping
and equal total weight per question. Average probabilities across seeds
13, 42 and 87. Training runs on private Kaggle CPU with internet disabled.
The payload contains only numeric features, targets and grouping indices.
Texts, the ID mapping and baseline decisions stay local.

Only consider a nonempty variant if it contains the old answer as a
normalized word sequence or vice versa, with pairwise token F1 at least
0.5. Change the answer only if the best probability exceeds the existing
one by more than 0.20. This fixed margin favors keeping the prior span
when evidence is weak. Report comparisons without the auxiliary score,
without generated variants at selection time and with zero margin.
The primary endpoint is change in EM from 80.6291. Check F1 and the
combined score against 87.7241 and 84.1766 respectively. Report 95%
paired intervals on EM and combined score from 10,000 passage bootstrap
draws with seed 42. Report seeds separately from the ensemble.

## Reproduction and handoff

Use the ignored validation caches from experiments 18 and 20–25.
Run from the repository root. The original input and worker digests
are `24a6e2f512e4cf10b708fe488ba8a41e0e6f2d13ef71de097d6bf8988f95a6b3`
and `e846dc1652c566378feaadcd9a3ed42dd9b7442f1ad28c4ef26be2b2593bb0db` respectively.

~~~sh
p=.venv/bin/python
d=experiments/27-em-boundaries
k=aldofhrzy/pbm-mrc-aldo-boundary27
"$p" -B "$d/stage27.py"
"$p" -B -m unittest discover -s "$d"
~~~

The launch commands were `kaggle datasets create --keep-tabular -p "$d/build/data"`
and `kaggle kernels push -p "$d/build/kernel"`. Reuse the existing
[private run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-boundary27).
Once version 1 finishes, retrieve and validate its scores locally.

~~~sh
kaggle kernels status "$k/1"
kaggle kernels output "$k/1" -p "$d/out/v1" --file-pattern '.*\.json$' -q
"$p" -B "$d/assess27.py" v1
"$p" -B experiments/global/run.py mrc.make_submission \
  --split-file data/processed/official_val.jsonl --pred "$d/out/v1/em_oof.jsonl" \
  --as-is --out "$d/out/v1/em_validation.csv"
"$p" -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/v1/em_validation.csv"
~~~

The last two commands format and score a local validation CSV. No
leaderboard action is part of this workflow.

## Verified results, 22 December 2026

Private Kaggle version 1 completed. All 2,003 questions were scored in
their held-out passage folds. The organizer script reproduced EM, token
F1 and their mean for all seven exported variants to four decimal places.
Scores in the table are percentage points. See [scores.json](scores.json)
for seed results, counts and paired intervals.

| Decision | EM | F1 | Mean | Changes | Exact gains / losses |
|---|---:|---:|---:|---:|---:|
| Reference 23 | 80.63 | 87.72 | 84.18 | 0 | 0 / 0 |
| EM correction, primary | 80.83 | 87.81 | 84.32 | 11 | 7 / 3 |
| Without auxiliary probability | 80.88 | 87.79 | 84.33 | 9 | 6 / 1 |
| Original candidates at inference | 80.83 | 87.81 | 84.32 | 11 | 7 / 3 |
| Zero probability margin | 80.68 | 87.66 | 84.17 | 55 | 18 / 17 |

The primary policy extended six answers and shortened five. It gained
0.20 EM points (paired 95% interval −0.10 to +0.51) and 0.14 combined
points (−0.06 to +0.35). One change affected F1 only. The score over
individual seeds was 84.34 ± 0.01 and EM 80.88 ± 0.00. The ensemble
is the prespecified comparison. The simpler control's combined gain
also has an interval spanning zero.

The original-only and expanded predictions were byte-identical. New
candidates did not contribute directly at inference at the chosen margin.
This comparison retains all training candidates and cannot identify the
effect of training on extra spans. There is little evidence for the
additional auxiliary model. Keep 23 as the test reference and treat
27 as an exploratory refinement. No test inference or submission for 27.
