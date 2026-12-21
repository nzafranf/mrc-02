# Experiment 13 · Cross-reader scoring

## Question

Does a multilingual QA model assign high probability to a span from another reader even when
it prefers a different answer? [Zhu et al.'s answer aggregation work](https://aclanthology.org/2022.findings-emnlp.457/)
motivates scoring proposed answers with a separate QA model. We adapt the idea to reader predictions.
The frozen model supplies start and end logits for candidate strings already obtained in experiment 12.

## Design

Use [deepset XLM-R-base](https://huggingface.co/deepset/xlm-roberta-base-squad2/tree/a5fab9908c8d856e8c583fd41ba6d92444e46477)
and [deepset XLM-R-large](https://huggingface.co/deepset/xlm-roberta-large-squad2/tree/dafe59921a75cdffc06ed3ad6e45c581b22b85cc).
Both model cards list English SQuAD 2.0 training and CC BY 4.0 terms.
See [the SQuAD overlap check](../11-f1-verifier/transfer_audit.json) for its scope and limits.
The large model is frozen here. The XLM-R-large job in experiment 10 fine-tunes a pretrained encoder
on course data and has a different initialization.

1. Cache both token logits and offsets for all windows. Locate each proposed span at its own original
   character offset. Both endpoints must belong to a single window. For overlapping windows use the
   strongest sum. Expand partial tokens outwards for scoring only and record an exact-alignment flag.
2. Add three features for each scoring reader. Use the difference against its top span, the exact-alignment
   flag and the clipped difference against the minimum null score. Missing spans receive a low score.
3. Keep the candidate strings unchanged. On the same five grouped dev folds compare the experiment 11
   verifier, experiment 12 style ranker and adding token evidence to the gate, ranker or both.
   Fix C at 0.1. Only the top grouped dev variant proceeds to validation within each reader pool.

## Reproduction

Use the reader files prepared by [experiment 12](../12-answerability-probe/summary.md).
Run these commands at the repository root. The private kernel uses dev and validation only.
The local smoke check used 16 dev examples. The complete base run uses batch size 12 to reproduce 11.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
e=experiments/13-span-scoring
k=experiments/10-aldo-kaggle
uv run --no-sync --with protobuf python -B "$e/extract.py" --reader zero \
  --device mps --batch 12 --out "$e/out/zero"
.venv/bin/python -B "$e/score_spans.py" --dev-only
.venv/bin/python -B "$e/score_spans.py"
.venv/bin/python -B "$k/push.py" large
# Retrieve completed private kernel v1
kaggle kernels output aldofhrzy/pbm-mrc-aldo-large -p "$k/out"
.venv/bin/python -B "$e/score_spans.py" --extra large --dev-only
.venv/bin/python -B "$e/score_spans.py" --extra large
~~~

## Results

On the 803 development questions, the new extractor reproduced every original XLM-R-base span
and its score exactly. Cross-scoring the four proposals in the ranker gave 78.31 F1, versus 78.32
with the style features alone. Adding evidence to just the gate gave 78.08 and adding it to both
gave 78.20. Dev selection keeps the experiment 12 ranker.

## XLM-R-large benchmark

The [08 metrics](../08-plm-encoder-screen/runs/xlmr_large/seed13/metrics_official_val.json) record
**82.4092 F1**, 74.3884 EM, 76.4943 HasAns F1 and 92.9265 NoAns accuracy for seed 13, epoch 6.
The team used 8,042 training examples, selected the epoch and threshold on official validation and
disabled checkpoint saving. The old scorer drops wiki citations and deletes punctuation. The released
scorer uses Unicode normalization, replaces punctuation with spaces and handles thousands dots separately.
The original 08 prediction file was unavailable, so the released score for 08 is unknown.

For the same 2,003 [ranker outputs](comparison_rank.json), the repository scorer gives 74.0575 F1
and the released scorer gives 74.2330 F1. The 8.3517-point shortfall relative to 08 is a historical
comparison with different training and selection protocols. It cannot be explained by switching scorers
on the ranker. We keep the sealed internal split excluded. The [adaptation run](adapt_run.py)
starts from the English SQuAD2 QA model, updating the last eight XLM-R-large blocks and span head
on 6,435 examples with seed 42, effective batch 16, four epochs and peak learning rate 1.5e-5.
This tests whether prior QA training helps when the lower blocks remain fixed. In contrast, the
independent GPU job in experiment 10 updates all blocks from the general pretrained encoder.

~~~sh
.venv/bin/python -B "$e/compare.py"
.venv/bin/python -B "$k/push.py" adapt
# After the private CPU training run finishes
kaggle kernels output aldofhrzy/pbm-mrc-aldo-adapt -p "$k/out"
.venv/bin/python -B experiments/11-f1-verifier/transfer_eval.py adapt
.venv/bin/python -B "$e/compare.py" --reader adapt
.venv/bin/python -B "$e/score_spans.py" --extra adapt --dev-only
.venv/bin/python -B "$e/score_spans.py" --extra adapt
.venv/bin/python -B "$e/compare.py" --selected "$e/out/zero_adapt_official_val.jsonl"
~~~

Private Kaggle CLI scripts, all version 1, with their SHA-256 digests

| Kernel | SHA-256 |
|---|---|
| [Large, frozen](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-large/version/1) | e885e1fd8cc480152dc99dc17460a4aa61d462d60f480ac6cc92eee23964cdce |
| [Large, adapted](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-adapt/version/1) | ba8f13b93ef1ca3dfb9c2919daf02ef7c432779d4870176205d4450f9ae5a76a |

Using the old metric on both sides, answerable cases account for 8.20 points of the gap
(63.68 vs 76.49 HasAns F1 on 1,282 questions). No-answer accuracy accounts for 0.15 points
(92.51 vs 92.93 on 721 questions). This decomposition includes mistaken abstentions on
answerable questions. It does not isolate the effect of architecture or training size.

## Minimum Bayes risk decoding

Following [minimum Bayes risk decoding](https://aclanthology.org/2024.emnlp-main.1255/),
we let each nonempty selection compete with up to 20 distinct normalized spans from the frozen
reader. Each candidate maximizes expected token F1 under a mixture of the original answer and
a softmax over logit sums of the alternatives. Search over temperatures 1 and 2 and alternative
weights 0.25, 0.5 and 0.75 on grouped dev. A blank stays blank. Inputs are the cached logits
from the earlier steps. Raw strings always come from the context.

~~~sh
.venv/bin/python -B "$e/mbr.py" --dev-only
.venv/bin/python -B "$e/mbr.py"
~~~

The [base-model run](mbr_zero.json) raised the theoretical dev ceiling from 93.08 to 97.74
if a perfect selector could choose among all proposals and the empty answer. With temperature
1 and weight 0.5, actual grouped dev F1 rose from 78.32 to 78.38. Validation F1 was 74.21
versus 74.23, with 3 improvements and 13 regressions. The 95% paired interval for the
difference spans −0.12 to +0.11 points. Keep the original ranker as the simpler reference.

## Frozen XLM-R-large results

[Large alone](comparison_large.json) with a threshold selected on dev scored 70.11 validation F1.
Adding large to the three IndoBERT readers in [the experiment 11 verifier](../11-f1-verifier/fusion_large.json)
gave 76.97 F1. With both XLM-R models and three IndoBERT seeds, five grouped dev folds favored
token evidence for both abstention and ranking. Each decision is specific to a question and its passage.

| Method | Grouped dev F1 | Released validation F1 | EM | Mean | Repository F1 |
|---|---:|---:|---:|---:|---:|
| Four readers, experiment 12 | 78.32 | 74.23 | 66.70 | 70.47 | 74.06 |
| [Five readers](metrics_zero_large.json) | 82.58 | 78.64 | **71.34** | **74.99** | 78.40 |
| [Five plus MBR](mbr_zero_large.json) | **82.72** | **78.66** | 71.04 | 74.85 | 78.42 |

Adding the larger model and cross-scoring brought +4.40 F1 relative to experiment 12
(95% paired passage bootstrap +3.08 to +5.76). Of 2,003 validation questions, 221 improved
and 109 worsened. False abstentions fell from 188 to 137. Wrong nonempty spans on answerable
questions fell from 148 to 110. F1 on answerable questions rose to 71.15 while NoAns accuracy
fell to 91.96. For the date when Gugghiermu I's reign began, 1154 replaced 7 Mei 1166.
For the Geneva Convention question, the model lost the correct answer Henry Dunant by abstaining.

MBR picked the same temperature 1 and weight 0.5 on dev. The extra 0.02 validation F1
(95% interval −0.08 to +0.15) came with lower EM, so we retain both variants for comparison.
The highest F1 variant still trails the 08 historical number by 3.99 points on the
[same scorer](comparison_mbr_zero_large.json). The 82.72 development score uses a different
set of questions and is not a win against the 82.41 validation result.

~~~sh
.venv/bin/python -B "$e/compare.py" --reader large
.venv/bin/python -B experiments/11-f1-verifier/fusion.py large --dev-only
.venv/bin/python -B experiments/11-f1-verifier/fusion.py large
.venv/bin/python -B "$e/mbr.py" --reader large --dev-only
.venv/bin/python -B "$e/mbr.py" --reader large
.venv/bin/python -B "$e/compare.py" --selected "$e/out/zero_large_official_val.jsonl"
.venv/bin/python -B "$e/compare.py" --selected "$e/out/mbr_zero_large_official_val.jsonl"
~~~

## Local inference only

The following uses the experiment 11 IndoBERT and base XLM-R raw outputs already on disk.
Only pretrained weights are downloaded. The unlabeled course test file remains local.

~~~sh
set -e
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
e=experiments/13-span-scoring
o=experiments/global/submissions/official_test/aldo
for reader in zero large; do
  batch=12
  if [ "$reader" = large ]; then batch=4; fi
  uv run --no-sync --with protobuf python -B "$e/extract.py" --reader "$reader" --device mps --batch "$batch" --out "$e/out/$reader" --splits test
done
cp "$e/out/large/preds_test.jsonl" "$o/raw/large.jsonl"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B "$e/score_spans.py" --extra large --test
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file ../test.jsonl --pred "$e/out/zero_large_test.jsonl" --as-is --zip --out "$o/indobert_xlmr_large.csv"
.venv/bin/python -B experiments/10-aldo-kaggle/check_submission.py "$o/indobert_xlmr_large.zip"
.venv/bin/python -B "$e/mbr.py" --reader large --test
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file ../test.jsonl --pred "$e/out/mbr_zero_large_test.jsonl" --as-is --zip --out "$o/indobert_xlmr_large_mbr.csv"
.venv/bin/python -B experiments/10-aldo-kaggle/check_submission.py "$o/indobert_xlmr_large_mbr.zip"
~~~

## Adding an adapted SQuAD2 reader

The [private Kaggle CPU run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-transfer/version/1)
fine-tuned the top six blocks and span head (42,528,770 parameters) of XLM-R-base SQuAD2
on 6,435 examples. Dev selected epoch 3. The [single reader](comparison_transfer.json) reached
75.35 validation F1, compared with 63.38 for the same frozen reader, with a separate dev
threshold in each case. Both figures use the released scorer.

Keep the five earlier readers and add the adapted one. Five passage-grouped dev folds
selected the pairwise ranker with cross-reader evidence and an unaugmented verifier,
at 82.97 dev F1. Across 2,003 official validation examples [the combination](metrics_zero_large_transfer.json)
scored 73.34 EM, 80.59 token F1 and 76.96 mean. The [original scorer](comparison_zero_large_transfer.json)
gave 80.39 F1. Compared with the earlier five-reader MBR system, the paired change was
[+1.93 F1, 95% CI +0.93 to +2.87](paired_transfer.json). This compares two selected
systems. It does not isolate a causal effect of adding the reader, as the decoding rule
also changed. Repeated use of validation for research limits inference.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
e=experiments/13-span-scoring
k=experiments/10-aldo-kaggle
o=experiments/global/submissions/official_test/aldo
kaggle kernels output aldofhrzy/pbm-mrc-aldo-transfer -p "$k/out"
.venv/bin/python -B experiments/11-f1-verifier/transfer_eval.py transfer
.venv/bin/python -B "$e/compare.py" --reader transfer
.venv/bin/python -B "$e/score_spans.py" --extra large transfer --dev-only
.venv/bin/python -B "$e/score_spans.py" --extra large transfer
.venv/bin/python -B "$e/compare.py" --selected "$e/out/zero_large_transfer_official_val.jsonl"
.venv/bin/python -B experiments/11-f1-verifier/fusion.py transfer large zero
uv run --no-sync --with protobuf python -B experiments/04-plm-indobert/plm_qa.py --predict-only --device mps --eval-batch-size 4 --checkpoint "$k/out/transfer/checkpoint.pt" --split-file ../test.jsonl --out "$o/raw/transfer.jsonl"
.venv/bin/python -B "$e/score_spans.py" --extra large transfer --test
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file ../test.jsonl --pred "$e/out/zero_large_transfer_test.jsonl" --as-is --zip --out "$o/indobert_xlmr_large_transfer.csv"
.venv/bin/python -B "$k/check_submission.py" "$o/indobert_xlmr_large_transfer.zip"
~~~

All 1,935 local predictions passed the released parser, order and grounding checks.
There are 934 empty answers. No score is available on the unlabeled file.

## Additional readers on the internal split

For [mmBERT-base](../11-f1-verifier/metrics_mmbert.json) we updated the last 16 blocks
and QA head (80.8M of 307.5M parameters) on Kaggle CPU. Four epochs of AdamW at 3e-5
and effective batch 16 gave 79.78 released validation F1 with the dev threshold. This
adds a different multilingual token representation to the XLM-R and IndoBERT pool.
The three-epoch general XLM-R-large from experiment 10 scored 80.57 alone. Adding it to
the six-reader pool gave [81.74](comparison_zero_large_transfer_xlmr.json). Including
mmBERT as well reached [82.81](comparison_zero_large_transfer_xlmr_mmbert.json), with
74.79 EM and 78.80 mean. These are exploratory comparisons of independently calibrated
systems. Method selection used the same grouped internal dev folds each time.

~~~sh
e=experiments/13-span-scoring
.venv/bin/python -B experiments/11-f1-verifier/transfer_eval.py mmbert
.venv/bin/python -B "$e/compare.py" --reader mmbert
.venv/bin/python -B "$e/compare.py" --reader xlmr
for pool in 'large transfer xlmr' 'large transfer xlmr mmbert'; do
    # In bash, pass one argument per reader
    read -ra extra <<< "$pool"
    .venv/bin/python -B "$e/score_spans.py" --extra "${extra[@]}" --dev-only
    .venv/bin/python -B "$e/score_spans.py" --extra "${extra[@]}"
    .venv/bin/python -B "$e/compare.py" --selected "$e/out/zero_${pool// /_}_official_val.jsonl"
done
~~~

## Partial fine-tuning of the large QA reader

[Private CPU run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-adapt)
completed four epochs. The best dev epoch was the fourth. The [individual model](comparison_adapt.json)
reached 81.84 released validation F1. Combining it with three IndoBERTs and the
two frozen readers gave [83.26](comparison_zero_large_adapt.json). Adding it to
the full eight-reader configuration above gave [83.93 F1 and 76.14 EM](comparison_zero_large_transfer_xlmr_mmbert_adapt.json).
The dev folds chose cross-reader support for ranking with the original answerability gate. This is our best observed
result with thresholds and verifier weights fitted entirely on internal dev. The
architecture comparisons still reuse official validation. The nine-reader procedure
reaches 83.74 on the repository scorer. It is expensive to deploy compared with
the full-data reader in experiment 14.

~~~sh
e=experiments/13-span-scoring
.venv/bin/python -B "$e/score_spans.py" --extra large transfer xlmr mmbert adapt --dev-only
.venv/bin/python -B "$e/score_spans.py" --extra large transfer xlmr mmbert adapt
.venv/bin/python -B "$e/compare.py" --selected "$e/out/zero_large_transfer_xlmr_mmbert_adapt_official_val.jsonl"
~~~
