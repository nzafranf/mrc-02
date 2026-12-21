# Experiment 24 · Fine-tuning XLM-R with a joint span loss

Aldo · 22 December 2026 · aldo/24-boundary-loss

## Plan fixed before scoring

Experiment 23 showed that picking from the same set of proposals leaves
little room to improve. Train a different reader to generate proposals.
Unlike the marked-span task in 19, this model sees the complete question
and unmarked passage. It can lengthen an answer, shorten it, relocate it
or abstain. No LLM is used in training.

Repeat the seed 42 SQuAD2 run in [14](../14-xlmr-full/summary.md) with one
change to the loss. The encoder is deepset/xlm-roberta-large-squad2 at
dafe59921a75cdffc06ed3ad6e45c581b22b85cc. Contextual subword vectors are
projected to start and end logits. For each window, sum the logits for
each valid contiguous context span of up to 30 subwords and add one null
choice (both endpoints at CLS). Softmax over those scores. The auxiliary
loss is the expected error under that distribution. A nonempty target
gives equal credit to exact boundary match and F1 over overlapping token
positions. For a null target, only the null choice earns credit. Ignore
the auxiliary term on gold spans longer than 30. The ordinary start and
end cross entropy still applies to every window. Add the auxiliary term
with weight 0.5. It is a differentiable proxy for the course score,
which uses normalized words, allows aliases and does not require the same
occurrence in the passage.

Fine-tune all layers on 8,042 course training examples using the first
gold answer or CLS. Use 384-token windows, stride 128, AdamW at 1.5e-5,
weight decay 0.01, warmup 10%, linear decay, FP16, batch 8 with two
accumulation steps, ten epochs and the parameter mean of epochs 4–10.
The private job logs validation metrics each epoch. Always evaluate the
fixed average, ignoring the best epoch and its threshold. No training on
validation, no internal holdout evaluation and no test inference.

## Comparisons

Use the organizer scorer over 2,003 official validation questions. The
primary comparison is the new reader versus the old seed 42 at the same
zero null threshold. Secondary comparisons use the old three-seed logit
mean and a four-reader mean including this run. Also calibrate the null
threshold on four folds and predict the fifth, grouping the same normalized
passage prefixes as experiments 18–23. Use 10,000 paired passage bootstrap
draws (seed 42). Interpret differences as exploratory.

Separately check whether the new spans complement experiment 23.
Keep its cached generative reviews fixed. Compare a selector between the
four-reader mean and the existing review, and a conservative intervention
that changes a nonempty experiment 23 answer only if the new reader and
four-reader mean agree on a different reviewed candidate. Reproduce the
reference IDs and folds before interpreting gains. Do not infer a test
score from any validation comparison.
