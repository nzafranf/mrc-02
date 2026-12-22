# Experiment 25 · Extracting answers with retrieved demonstrations

Aldo, 22 December 2026, aldo/25-retrieved-examples

## Plan before scoring

Experiment 24 changed the loss used by the reader and cost 0.23 points.
Experiment 23 could only select from existing spans. Here Gemma gets a
fresh chance to extract a span even on questions where every earlier
model agreed. The hypothesis is that the boundaries used in similar
training questions teach it which words to include. Experiment 07 used
fixed examples and a different decoder. Experiment 22 supplied proposed
answers. Neither is a matched control for the retrieval effect.

Use the private experiment 22 runtime with Gemma 4 31B IT Q4_K_M
(revision c1ac76e99d5513b141e8adde7288b85c3f9c32ec), llama.cpp b13543,
two T4 GPUs, greedy constrained JSON generation, seed 42 and no weight
updates. Fit two TF-IDF indexes on eligible course training questions
only. Average cosine similarities over words and word pairs and over
character 3–5 grams within words. Filter out questions repeated on
validation, passages with identical normalized letters and digits or
a shared eight-word sequence, and unusable gold excerpts. This leaves
7,775 of 8,042 training examples. No external example collection.

Each group has one target passage and up to three questions. For each
question retrieve one answered and one unanswered example. Include one
extra answered example for the first question. Require distinct training
passages within a group. Use up to 320 characters around the annotated
span or the most lexically similar sentence for a negative. The model
sees examples and the target passage and questions, with no validation
labels, IDs or prior predictions. Retry a failed group one question at
a time with the first two examples. Check literal spans with experiment
20's grounding function. Invalid outputs count as blanks for the standalone
score and keep the prior answer in a cascade.

## Comparison

Use the organizer score, 100 × (EM + token F1) / 2, on 2,003 official
validation questions. Verify every prediction and fold of experiment
23. The primary method chooses between 23 and the newly extracted answer
on normalized disagreements. Within each of the five outer training folds,
make three inner passage-grouped folds to generate training predictions
for 23. Fit standardized logistic regression with C = 0.1 and weight each
non-tied comparison by the absolute score difference. Use the two spans,
length, question overlap, agreement with previous readers and generators,
reader confidence and evidence from experiment 23. Switch above 0.5.
No training decision uses a prediction fitted with the outer held-out
passage labels.

Also evaluate the new answers alone, changes restricted to pairs of
nonempty spans, and adding retrieval agreement features to experiment
23's span comparison while preserving its abstentions. For context,
measure an oracle allowed to choose the better of 23 and the retrieved
answer using reference labels. This is a diagnostic upper bound only.
Use 10,000 paired passage bootstrap draws with seed 42. Repeat the
comparison from val_tune to val_report as a secondary diagnostic.
All scores are exploratory because validation has been studied repeatedly.
No test inference or competition submission.

## Results and recommendation

Keep experiment 23. The primary selector scored **84.13**, down 0.04
points from 84.18 using the full-precision scores. The paired 95%
interval for the change was −0.52 to +0.41. The selector changed 44
answers. Of those, 21 improved, 21 became worse and two tied. Two
of five folds improved. The small difference does not establish that
either system is better. All five local validation CSVs matched the
standalone organizer script. See [aggregate metrics](scores.json).

| Method | EM | Token F1 | Mean | val_report mean |
|---|---:|---:|---:|---:|
| Experiment 23 | 80.63 | 87.72 | 84.18 | 85.76 |
| Gemma with retrieved examples alone | 72.89 | 82.35 | 77.62 | 78.07 |
| Choose between 23 and retrieval | 80.53 | 87.73 | 84.13 | 85.53 |
| Change nonempty answers only | 80.43 | 87.57 | 84.00 | 85.69 |
| Retrieval agreement in span comparison | 80.38 | 87.59 | 83.98 | 85.81 |

The first three metrics pool the five held-out folds. The last column
uses the 991/1,012 split on the same questions. The primary selector
correctly abstained on 686 of 721 unanswerable questions, up from 684.
Exact matches on 1,282 answerable questions fell from 931 to 927.

The [private Kaggle run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-retrieval25)
completed version 1 on 22 December with two T4 GPUs. Inference took
6,591 seconds for 1,093 groups. No groups needed retries. Gemma produced
1,209 literal spans, 790 blanks, two recoverable spans and two invalid
outputs. The downloaded input digest matched the local packet file and
the remote worker matched the staged script. All 2,003 IDs, predictions
from 23 and fold assignments were verified.

## What would it take to reach 90?

Even with the reference answers, choosing between the final answer of
23 and a valid new answer reaches only **88.64**. A separate
[coverage check](coverage.json) looks at all earlier options in the
experiment 23 ceiling analysis, including abstention, Qwen, both Gemma
reviews and the nonempty spans of the three XLM-R seeds. Adding the new
Gemma proposals raises that upper bound from 91.66 to **92.54**.
These figures require an answer key. They are diagnostic limits, never
model scores or test estimates.

There were 250 nonempty proposals distinct from the two original
finalists after normalization. Of these, 82 improved on the final
prediction of 23. Against the entire candidate pool, 178 proposals were
new, 37 beat every older option and 21 supplied a previously missing
exact match. For a follow-up, train a verifier on out-of-fold training
examples with multiple competing spans, including a blank. Evaluate
whether it recovers those missed answers on held-out passages before
paying for more generation. No test inference or submission was made.

## Reproduction

Use the repository environment, the private review caches for 18 and
20–23, and the verified experiment 22 worker. Run from the repo root.
The original private dataset was created with
`kaggle datasets create --keep-tabular -p "$d/build/data"` and the
worker ran via `kaggle kernels push -p "$d/build/kernel" --accelerator NvidiaTeslaT4`.
The saved version suffices to reproduce the analysis.

~~~sh
d=experiments/25-retrieved-examples
p=.venv/bin/python
k=aldofhrzy/pbm-mrc-aldo-retrieval25/1
"$p" -B "$d/stage25.py"
"$p" -B -m unittest discover -s "$d"
kaggle kernels status "$k"
kaggle kernels output "$k" -p "$d/out/v1" --file-pattern '.*\.jsonl$' -q
"$p" -B "$d/assess25.py" v1
cmp "$d/scores.json" "$d/out/v1/scores.json"
"$p" -B "$d/coverage25.py" v1 > "$d/out/v1/coverage.json"
cmp "$d/coverage.json" "$d/out/v1/coverage.json"
for key in previous retrieval switch spans vote; do
  "$p" -B experiments/global/run.py mrc.make_submission \
    --split-file data/processed/official_val.jsonl \
    --pred "$d/out/v1/${key}_oof.jsonl" --as-is --out "$d/out/v1/${key}_val.csv"
  "$p" -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/v1/${key}_val.csv"
done
~~~

The final loop formats and scores validation files locally. Raw predictions,
example packets, manifests and CSVs stay in Git-ignored directories.
