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

## Results and decision

Keep experiment 23. The new loss did not improve the matched single
reader. Adding a fourth reader gained only 0.03 points over the three
readers, with no change in exact match. Neither way of combining it with
the existing generative reviews beat experiment 23.

The [private Kaggle run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-boundary24)
completed on the first attempt, version 1. It queued at 00:09 WIB on
22 December, started around 00:13 and was confirmed complete at 01:36.
The training loop logged 5,140 steps in 4,737 seconds including epoch
evaluation. It trained all 558,842,882 parameters on 8,223 windows.
As in the original seed 42 run, PyTorch warned that the learning-rate
scheduler advanced before the first optimizer update. FP16 scaling can
skip updates. The logs do not count skipped updates, so scheduled steps
should not be interpreted as guaranteed parameter updates.

Course scores on official validation, in percentage points. Intervals
cover the paired difference from the named reference. The grouped
policies use five folds across 968 passage groups.

| Policy | EM | F1 | Mean | Change and 95% interval |
|---|---:|---:|---:|---|
| Original seed 42 | 77.53 | 85.03 | 81.28 | Reference |
| New seed 42 | 77.33 | 84.78 | 81.06 | −0.23 [−1.10, +0.66] vs original |
| Original three readers | 78.28 | 85.50 | 81.89 | Reference |
| Four readers | 78.28 | 85.56 | 81.92 | +0.03 [−0.40, +0.47] vs three |
| Experiment 23 | 80.63 | 87.72 | 84.18 | Reference |
| Four readers with review selector | 80.28 | 87.54 | 83.91 | −0.27 [−0.79, +0.26] vs 23 |
| Conservative changes to 23 | 80.18 | 87.01 | 83.59 | −0.58 [−1.20, +0.02] vs 23 |

Of 177 changed answers, 73 improved, 83 regressed and 21 tied.
The new reader changed 130 nonempty spans to other nonempty spans.
These edits cost 0.32 points overall. Switching between an answer and
a blank recovered 0.09. Both single readers correctly abstained on
680 of 721 unanswerable items. Calibrating the null threshold yielded
80.83 for both single readers and 81.72 versus 81.80 for the three
and four readers. See [scores.json](scores.json) for comparisons
to four decimals, thresholds and counts.

All 2,036 windows aligned across the four readers. A tied maximum
changed one raw proposal between the local and Kaggle decoders. Both
abstained on that question, so all 2,003 final single-reader answers
matched. The saved experiment 23 predictions and fold assignments
reproduced exactly. The selector reuses reviews requested under the old
reader's disagreement rule. No new reviews were generated. This is one
seed on a repeatedly studied validation set. The intervals do not account
for prior model selection. No test inference or competition submission.

## Reproduction

Use the repository environment and the private caches from 18 and 20–23,
including verified8 and verified10 in experiment 23. Run from the repository
root. The staged script uses the existing private course data. The SHA-256
of the version 1 script is
`02468716bd9d5bb93aed5993489b9aeabbdefae5d244682be83e88b367f6725f`.
The saved version suffices for rescoring. The command for the original
training run was `kaggle kernels push -p "$d/build" --accelerator NvidiaTeslaT4`.

```sh
d=experiments/24-boundary-loss
k=aldofhrzy/pbm-mrc-aldo-boundary24/1
.venv/bin/python -B -m unittest discover -s "$d"
.venv/bin/python -B "$d/stage24.py"
kaggle kernels status "$k"
kaggle kernels output "$k" -p "$d/out/v1" \
  --file-pattern '.*(official_val\.npz|preds_official_val\.jsonl|config\.json|preds_average\.jsonl|metrics_official_val\.json|log\.txt)$' -q
.venv/bin/python -B "$d/decode24.py" v1
.venv/bin/python -B "$d/assess24.py"
.venv/bin/python -B experiments/global/run.py mrc.make_submission \
  --split-file data/processed/official_val.jsonl --pred "$d/out/risk_oof.jsonl" \
  --as-is --out "$d/out/risk_validation.csv"
.venv/bin/python -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/risk_validation.csv"
```

The last two commands format and score a local validation CSV. Large
checkpoints remain in the private Kaggle outputs. Raw predictions and
generated scripts are ignored by Git.
