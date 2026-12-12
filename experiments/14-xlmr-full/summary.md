# Experiment 14 · Full-data XLM-R-large comparison

## Protocol fixed before training

Follow the [24 November decision](../../miscellaneous/docs/decisions.md) and
[08 protocol](../08-plm-encoder-screen/PREREG.md) for the historical comparison only.
Use all 8,042 official training examples, including questions that served as development and
internal evaluation examples in earlier experiments. No score on those internal splits is
meaningful for either full-data reader. Training and official validation have disjoint IDs
and no identical contexts. No official test records are mounted on Kaggle. The new private
Kaggle dataset contains one file, the original training file, renamed course_train.jsonl.

Compare two starting points for the same 559M-parameter architecture. The first is
[general XLM-R-large](https://huggingface.co/FacebookAI/xlm-roberta-large/tree/c23d21b0620b635a76227c604d44e43a9f0ee389).
The other is [SQuAD2 XLM-R-large](https://huggingface.co/deepset/xlm-roberta-large-squad2/tree/dafe59921a75cdffc06ed3ad6e45c581b22b85cc)
from deepset, CC BY 4.0. [Phang et al.](https://aclanthology.org/2020.aacl-main.56/) report
moderate QA improvements from intermediate training in their cross-lingual setting. Our
hypothesis is that prior English span extraction and abstention help Indonesian QA. We do
not use public IDK-MRC or TyDiQA-ID labels or models specifically trained on those labels.

- Fine-tune all layers of each model for ten epochs using seed 42, effective batch 16,
  learning rate 1.5e-5, weight decay 0.01, 10% warmup and linear decay. Run the two models
  sequentially in one private GPU kernel. Keep predictions from each epoch.
- Adapt [Schmidt et al.](https://aclanthology.org/2023.acl-long.314/) with an online arithmetic
  average of parameter states at epochs 4 through 10. The start was chosen from the older
  08 trajectory, whose F1 first exceeded 81 at epoch 4. No new validation results informed it.
- Report both the historical protocol (epoch and threshold optimized on all 2,003 validation
  questions using the repository scorer) and a more conservative five-fold comparison.
  For the latter, group by normalized context prefix. For each held-out fold, choose the epoch
  and margin threshold using only the other folds and the released token F1 scorer. Compare
  against a fixed average with a fold-specific threshold. For the two-reader combination
  fit experiment 11's F1 verifier on the other folds, using only fixed averaged checkpoints.
  Never combine an epoch selected on the whole validation set into this estimate.
- Compute paired passage bootstrap intervals against the general single-epoch reader.
  Report both evaluators for the same held-out predictions. Comparing many alternatives on
  the same course validation sample is still exploratory. The historical 82.41 result has
  no per-ID file available for paired inference. No official test score is assumed.

## Reproduction

~~~sh
e=experiments/14-xlmr-full
HF_HUB_OFFLINE=1 .venv/bin/python -B "$e/smoke.py"
.venv/bin/python -B "$e/stage.py"
# Only when the owner's private training dataset does not yet exist
.venv/bin/python -B "$e/stage.py" --stage-train
# Requires a free Kaggle GPU slot
.venv/bin/python -B "$e/stage.py" --push
kaggle kernels status aldofhrzy/pbm-mrc-aldo-full
# After completion download just the evidence first
kaggle kernels output aldofhrzy/pbm-mrc-aldo-full --file-pattern '.*\.(json|jsonl|txt)$' -p "$e/out"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B "$e/evaluate.py"
~~~

The offline check uses a tiny random BERT to verify arithmetic averaging, per-epoch predictions
and exact prediction recovery for both saved checkpoints. It does not test GPU memory or
predict XLM-R-large quality. The launcher checks input hashes before training. No command
sends predictions to any competition.
