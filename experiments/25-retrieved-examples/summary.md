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
