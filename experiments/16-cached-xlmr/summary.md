# Experiment 16 · Updating the top six layers of XLM-R-large

## Design fixed before training

Experiment 08 used all 8,042 course training examples. Its XLM-R-large run reached
82.4092 F1 on 2,003 official validation questions, with the threshold and epoch selected
on those same questions using the original repository scorer. Experiment 13 improved after
adding the frozen SQuAD2 model. This experiment tests whether adapting just the upper
layers of that reader on the full course training file improves the results. It also allows
local training on an 8 GB computer while the GPU jobs in experiments 10 and 14 wait.

The split policy follows [experiment 14](../14-xlmr-full/summary.md). No metric from an
internal split can be used for the full-data model. Only the course validation set is
scored. It has already informed earlier research. Official test labels are never used.
The source model is [deepset XLM-R-large SQuAD2](https://huggingface.co/deepset/xlm-roberta-large-squad2/tree/dafe59921a75cdffc06ed3ad6e45c581b22b85cc),
CC BY 4.0, with the same external-data caveats as [experiment 13](../13-span-scoring/summary.md).

1. Split the reader after layer 18. Compare recombined output with the intact reader
   before caching. Compute frozen representations once in evaluation mode. Store only
   real tokens as FP16 on disk, with no padding. Verify revision, file and input ID hashes.
2. Fine-tune the upper six transformer blocks and the original QA head in FP32. Train
   five epochs, seed 42, effective batch 16, peak learning rate 1.5e-5, 10% linear warmup
   and linear decay. Use the course training labels, marking windows without a complete
   answer by the first token. Exclude padding from the start and end distributions.
3. Compare an epoch selected inside each calibration fold, a fixed average of epochs
   2 through 5 and the frozen reader. Estimate held-out F1 in five folds grouping
   normalized passage prefixes. Select a margin threshold on the other four folds.
   Record the in-sample score separately for comparison to the historical 08 protocol.
4. Test the averaged reader together with the frozen XLM-R models and IndoBERT seeds.
   Compare the five-reader reference and fixed average, an F1-weighted verifier,
   and the pairwise ranker from experiment 13. Fit every selector on other passage groups.
   Report paired bootstrap intervals grouped by exact context. Validation analyses remain
   exploratory, even with out-of-fold threshold fitting.

Use the local cache of the pinned model from experiment 13. Run from the repository root.

~~~sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
e=experiments/16-cached-xlmr
uv run --no-sync --with protobuf python -Bu "$e/encoder.py" --limit 32
uv run --no-sync --with protobuf python -Bu "$e/encoder.py" --batch 6
uv run --no-sync --with protobuf python -Bu "$e/train.py" --smoke
uv run --no-sync --with protobuf python -Bu "$e/train.py"
~~~


## Evaluation

The average checkpoint never uses validation labels during gradient updates. The score
for each official validation question comes from a classifier fit on the other passage
groups. Model selection within each outer fold uses four inner folds. Candidate selector
options are the experiment 11 verifier or the verifier with cross-reader features and the
experiment 12 pairwise ranker. Both use C = 0.1. The control runs the identical procedure
without the adapted reader. Only the historical calculation searches all validation
examples for the best epoch and threshold, and its results are labeled in-sample.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B "$e/assess.py" --check-only
.venv/bin/python -B "$e/assess.py" --historical
~~~

## Local pilot and CUDA replication

The local MPS run completed epoch 1 (514 updates), then slowed under memory pressure
and was stopped in epoch 2. The saved epoch 1 checkpoint reached 80.08 F1 on the
released scorer and 79.94 on the repository scorer using passage-held-out thresholds.
The paired change from experiment 13 MBR was +1.42 points (95% CI −0.10 to +2.93).
The pilot was not used to change the declared schedule. Retain the local checkpoint
separately. The complete Kaggle run starts from the pinned model again with seed 42.
GPU results need not match MPS exactly.

The private runner also performs experiment 17 on validation. Inputs are restricted
to the two existing private datasets and the frozen reader output required to verify
offsets. The bundle contains no test data. Keep the interrupted MPS files separate
when reading back the actual CUDA run.

~~~sh
.venv/bin/python -B experiments/16-cached-xlmr/prepare_gpu.py
# Launch manually only if the GPU queue manager is not already handling this job.
kaggle kernels push -p experiments/16-cached-xlmr/build
~~~

## Completed GPU run

[Private job](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-cached) and
[metrics](metrics.json). The frozen reader scored 70.85 F1. Selecting one epoch inside
each calibration fold yielded 82.02 and averaging weights yielded 81.36. In this run the
last epoch still improved, so averaging in earlier checkpoints may hurt. The original
historical procedure selected epoch 5 with repository F1 82.20 on its calibration data.

The nested combination scored 83.05, compared with 79.16 for the corresponding five-reader
control. The paired increase is 3.89 points (95% interval 2.69 to 5.07). It still falls
short of experiment 14 with all layers updated. The two training schedules also differ
in duration, so this is an operational comparison.

~~~sh
e=experiments/16-cached-xlmr
kaggle kernels output aldofhrzy/pbm-mrc-aldo-cached --page-size 100 --file-pattern '.*\.(json|jsonl|npz|txt)$' -p "$e/out/replication"
.venv/bin/python -B "$e/assess.py" --run-dir "$e/out/replication/cached" --historical
~~~
