# 11 · Optimizing token F1 for extractive QA

The reference is experiment 09, using seeds 13, 42 and 87 of experiment 04. These experiments use the same
saved candidates and then test the additional BiDAF candidates from Aldo's Kaggle run. No test answers are
used for training or selection. The official validation set has been used repeatedly for analysis in this
project. The official test set remains the external measure.

## 1. Literature and hypotheses

- [Retrospective Reader](https://arxiv.org/abs/2001.09694) separates span extraction from answer verification.
  [Selective QA under domain shift](https://aclanthology.org/2020.acl-main.503/) trains a calibrator to detect
  likely reader failures. Here we use a small logistic verifier weighted by the course scorer's partial F1
  credit and the competing reward for abstention. This is our adaptation of those ideas.
- [Answer span correction](https://aclanthology.org/2020.findings-emnlp.226/) motivates distinguishing
  a partially right boundary from an entirely wrong answer. We first restrict predictions to supplied
  literal spans. Their oracle quantifies the remaining room for extracting new spans.
- [IDK-MRC, Table 5](https://aclanthology.org/2022.emnlp-main.465/) compares training sources for Indonesian QA.
  Translation alone performed poorly relative to in-language training. Our transfer run starts with
  [deepset's English SQuAD 2.0 weights](https://huggingface.co/deepset/xlm-roberta-base-squad2/tree/a5fab9908c8d856e8c583fd41ba6d92444e46477)
  (CC BY 4.0) and updates the QA head and top six blocks on the course train split. We use no public IDK-MRC
  or TyDiQA-ID records or QA weights trained on them. The declared English training set has no exact
  normalized question, context or 120-character context-prefix matches in the checked splits.
  This check cannot detect translated paraphrases or establish the entire pretraining history.
- [mmBERT, Table 3](https://arxiv.org/pdf/2509.06888) reports 77.6, 66.0 and 74.5 on XQuAD, MLQA and TyDiQA
  versus 73.4, 62.1 and 70.5 for XLM-R-base. The tasks differ from course QA. We start from
  [the pretrained masked-language model](https://huggingface.co/jhu-clsp/mmBERT-base/tree/c5955035435e2bf121cde7f3c8863ef52ff35d82)
  and train a QA head, the last 16 blocks and final normalization on course examples.
  Both new kernels use private Kaggle CPU sessions, dynamic padding and length buckets.

## 2. Reproduction

Run from the repo root with the released scorer and unlabeled test file in its parent. Download 04 predictions
using the same folder as in the [runbook](../../miscellaneous/docs/final_submission.md), then run the
[BiDAF steps](../10-aldo-kaggle/summary.md). Reuse the resulting raw test predictions in the runbook.
The first verifier pools confidence features across seeds. The follow-up keeps one set of features per reader.

```sh
e=experiments/11-f1-verifier
k=experiments/10-aldo-kaggle
o=experiments/global/submissions/official_test/aldo
mkdir -p "$e/out" "$o/raw"
kaggle kernels output aldofhrzy/pbm-mrc-indobert-full \
  --file-pattern 'seed(13|42|87)/preds_(dev|official_val)\.jsonl$' \
  -p experiments/04-plm-indobert/kaggle/out/aldo-existing
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B "$e/verify_f1.py" official_val
.venv/bin/python -B "$e/verify_f1.py" test
.venv/bin/python -B "$e/fusion.py" bidaf
.venv/bin/python -B "$e/fusion.py" bidaf --predict-test
for variant in base style attention
do
  .venv/bin/python experiments/03-nn-bidaf/bidaf.py --predict-only \
    --checkpoint "$k/out/bidaf/$variant/model.pt" --split-file ../test.jsonl \
    --out "$o/raw/bidaf_$variant.jsonl"
done
.venv/bin/python -B "$e/fusion.py" bidaf --extra-only --predict-test
.venv/bin/python experiments/global/run.py mrc.make_submission --split-file ../test.jsonl \
  --pred "$e/out/fusion_bidaf_test.jsonl" --as-is --zip --out "$o/indobert_f1_per_seed.csv"
.venv/bin/python experiments/global/run.py mrc.make_submission --split-file ../test.jsonl \
  --pred "$e/out/fusion_bidaf_only_test.jsonl" --as-is --zip --out "$o/bidaf_f1.csv"
.venv/bin/python -B "$k/check_submission.py" "$o"/*.zip
```

The file name fusion_bidaf_test identifies the comparison. Internal dev selected the IndoBERT-only
variant in that comparison, so its test inputs come only from the three IndoBERT checkpoints.
The separate BiDAF export restricts selection to BiDAF. Both keep the same literal spans and ID order.

## 3. Selection and validation

Five-fold out-of-fold estimates group questions by normalized passage prefix. Each fold fits its own
scaler and logistic coefficients. The earlier checkpoints used dev for epoch selection, so the fold
results guide parameter selection. The validation columns use the 2,003 official questions and released scorer.

| Selector | Dev OOF F1 | Validation F1 | EM | Mean |
|---|---:|---:|---:|---:|
| Exact consensus (09) | n/a | 69.53 | 63.31 | 66.42 |
| Pooled features | 73.02 | 69.65 | 63.01 | 66.33 |
| Pooled + typography | 75.75 | 71.32 | 64.55 | 67.94 |
| Pooled + typography + question probe | 75.11 | 71.50 | 64.75 | 68.13 |
| Separate IndoBERT seed features | **76.65** | **71.77** | 64.50 | **68.14** |
| BiDAF features with IndoBERT spans | 74.98 | 71.07 | 64.05 | 67.56 |
| All six readers and spans | 75.12 | 71.28 | 63.70 | 67.49 |
| Three BiDAF readers only | 61.76 | 52.03 | 45.93 | 48.98 |

[First verifier](metrics_validation.json) · [Per-reader comparison](fusion_bidaf.json)

The best dev configuration uses C=0.1 and per-seed IndoBERT features. It improves F1 on 117 questions
and degrades it on 59 compared with 09, a paired gain of 2.24 points (95% passage bootstrap interval
1.29 to 3.26). Its 0.45-point advantage over the pooled typography verifier has an interval of
−0.35 to 1.25. BiDAF expands the gold-assisted ceiling from 84.48 to 87.28 F1, but the fitted selector
cannot yet convert the extra candidates into a validation improvement.

Examples on validation include restoring “Agustus” in “Agustus 1997” for the manga release question,
recovering “Berlin” instead of abstaining for the German capital, and incorrectly replacing “100 juta”
with “1.350cc” for the nerve-count question. The last error suggests a mismatch between the requested
quantity and the units of the answer.

## 4. Transfer and multilingual runs

The SQuAD download is for the overlap audit only. Do not rerun a successful kernel to fetch its output.
The two private jobs are [transfer](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-transfer)
and [mmBERT](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-mmbert).

```sh
curl -fsSL https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json -o "$e/out/squad-train.json"
.venv/bin/python -B "$e/audit_transfer.py"
.venv/bin/python "$k/push.py" transfer --push
.venv/bin/python "$k/push.py" mmbert --push
uv run --no-sync --with protobuf python -B "$e/transfer_eval.py" zero --device mps --predict-zero
# Run each download after its kernel reaches COMPLETE
for job in transfer mmbert
do
  kaggle kernels output "aldofhrzy/pbm-mrc-aldo-$job" -p "$k/out"
  .venv/bin/python -B "$e/transfer_eval.py" "$job"
  .venv/bin/python -B "$e/fusion.py" "$job"
done
```

The zero-shot control uses frozen English QA weights and only calibrates its abstention threshold on
Indonesian dev. The post-training evaluation uses the same course-F1 threshold procedure. The Kaggle
run selects its epoch by the original repo's dev evaluator. See the [overlap audit](transfer_audit.json).

## 5. Combining IndoBERT with the frozen English QA reader

The [single reader](metrics_zero.json) reached 71.31 dev F1 and 63.38 validation F1 after threshold
calibration. Five-fold dev selection favored including all four candidate spans before validation scoring.
The [fusion comparison](fusion_zero.json) shows that adding only the XLM-R signals yields 72.45 validation F1.
Allowing its spans as well gives **73.93 validation F1**, 66.60 EM, 70.26 mean, 63.48 HasAns F1 and 92.51
NoAns accuracy. The change from the per-seed IndoBERT system is +2.16 F1 (95% passage bootstrap interval
+1.01 to +3.33). Of 116 selected strings proposed only by XLM-R, 36 matched a reference exactly after
normalization. For example, the answer to the Zhang Liang question changed from “186” to “186 SM”.
The Majapahit answer regressed from “1293 hingga 1500 M” to “1350 hingga 1389”.

```sh
.venv/bin/python -B "$e/fusion.py" zero --dev-only
.venv/bin/python -B "$e/fusion.py" zero
uv run --no-sync --with protobuf python -B "$e/transfer_eval.py" zero --device mps --predict-zero-test
.venv/bin/python -B "$e/fusion.py" zero --predict-test
.venv/bin/python experiments/global/run.py mrc.make_submission --split-file ../test.jsonl \
  --pred "$e/out/fusion_zero_test.jsonl" --as-is --zip --out "$o/indobert_xlmr_squad.csv"
.venv/bin/python -B "$k/check_submission.py" "$o/indobert_xlmr_squad.zip"
```

All exports are local. No experiment command submits to a competition.
