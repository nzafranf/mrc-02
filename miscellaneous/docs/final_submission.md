# Local test predictions · 13 December 2026

The teaching team's 11 December announcement sets the Codabench Test Phase deadline at **24 December 2026,
12:00 WIB**. Test scores determine the evaluation component and competition bonus. The original brief lists
30 December for the report and source. The final deliverable format is pending Addendum 2.

**Local preparation only. Do not submit to Codabench or any other competition.** Each ZIP contains one file named `submission.csv` at its root.

## Recommended local prediction

[Experiment 18](../../experiments/18-xlmr-seeds/summary.md) combines three independent
XLM-R-large SQuAD2 runs using the mean start and end logits. Use the local archive
`experiments/global/submissions/official_test/aldo/xlmr_squad_mean.zip`. The course parser
accepted all 1,935 ordered IDs. There are 1,317 literal answers and 618 blanks. The
seed 42 fallback is `xlmr_squad_seed42.zip`, with 676 blanks. The ensemble counts as
one family. The individual runs used private Kaggle GPUs and test inference stayed local.

| Validation protocol on 2,003 questions | EM (%) | F1 (%) | Mean (%) |
|---|---:|---:|---:|
| Nine readers, internal dev calibration | 76.14 | 83.93 | 80.03 |
| XLM-R-large SQuAD2, seed 42, grouped calibration | 77.28 | 84.78 | 81.03 |
| Three-seed mean, fixed zero threshold | 78.28 | 85.50 | 81.89 |
| Three-seed mean, grouped calibration | 78.23 | 85.55 | 81.89 |

These are released-scorer validation results. For grouped calibration, thresholds
were fitted on four folds and scored on the fifth. The threshold used on unlabeled
data was refitted to the full validation set. The architecture comparisons used the
same validation questions multiple times. Test performance is unknown.

## Earlier family-specific candidates

The three single-family candidates are `lightgbm.zip` (02), `bidaf_f1.zip` (10 + 11), and
`indobert_f1_per_seed.zip` (04 + 11). Each represents a different family. The latter two are selected
using grouped internal dev token F1. See [experiment 11](../../experiments/11-f1-verifier/summary.md)
for the final combination commands after preparing the individual reader predictions below.
The [pairwise ranker](../../experiments/12-answerability-probe/summary.md) combines IndoBERT with frozen XLM-R-base.
Its local archive is indobert_xlmr_rank.zip. It uses the same abstention rule as the four-reader verifier.
The original BiDAF and consensus exports remain available for comparison. The 10 December clarification allows an LLM
to count toward the model minimum and excludes API-only calls from leaderboard competition. External data
is allowed subject to leakage checks. These three runs use the course splits and the project's existing models.

## Reproduce test inference

Use Bash or Zsh at the repository root. Keep the course files `test.jsonl` and `scoring_script.py` one directory
above the checkout. The BiDAF checkpoint is in Git LFS. The three full IndoBERT checkpoints are in the team's
Kaggle output. The download step needs an authenticated Kaggle CLI with access to that output.

```sh
uv sync --locked --no-dev
git lfs install --local
git lfs pull --include 'experiments/03-nn-bidaf/runs/bidaf/seed13/model.pt'
kaggle kernels output aldofhrzy/pbm-mrc-indobert-full \
  --file-pattern 'seed(13|42|87)/checkpoint\.pt$' \
  -p experiments/04-plm-indobert/kaggle/out/aldo-existing
```

Run the models below. Use `cpu` for a CPU-only host or `cuda` for a CUDA-enabled PyTorch installation.
IndoBERT needs its Hugging Face model configuration and tokenizer in cache or available to download.

```sh
set -e
pbm_test=../test.jsonl
pbm_out=experiments/global/submissions/official_test/aldo
pbm_raw="$pbm_out/raw"
pbm_bidaf=experiments/03-nn-bidaf/runs/bidaf/seed13
pbm_bert=experiments/04-plm-indobert/kaggle/out/aldo-existing/runs/plm_indobert_full
pbm_device=mps
mkdir -p "$pbm_raw"

uv run --no-sync python experiments/02-classical-pipeline-lgbm/classical_pipeline.py \
  --seed 13 --predict-only --split-file "$pbm_test" --out "$pbm_raw/classical.jsonl"
uv run --no-sync python experiments/03-nn-bidaf/bidaf.py \
  --predict-only --checkpoint "$pbm_bidaf/model.pt" --split-file "$pbm_test" --out "$pbm_raw/bidaf.jsonl"
for seed in 13 42 87
do
  PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-sync python experiments/04-plm-indobert/plm_qa.py \
    --predict-only --checkpoint "$pbm_bert/seed$seed/checkpoint.pt" --device "$pbm_device" \
    --eval-batch-size 16 --split-file "$pbm_test" --out "$pbm_raw/indobert_seed$seed.jsonl"
done
uv run --no-sync python experiments/09-plm-seed-consensus/consensus.py \
  --split "$pbm_test" --preds "$pbm_raw"/indobert_seed{13,42,87}.jsonl \
  --predict-only --out-dir "$pbm_raw/consensus"

uv run --no-sync python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_raw/classical.jsonl" --as-is --zip --out "$pbm_out/lightgbm.csv"
uv run --no-sync python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_raw/bidaf.jsonl" --dev-metrics "$pbm_bidaf/metrics_dev.json" --zip --out "$pbm_out/bidaf.csv"
uv run --no-sync python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_raw/consensus/preds_test_learned.jsonl" --as-is --zip --out "$pbm_out/indobert_consensus.csv"
```

The LightGBM pipeline fits its own dev threshold. BiDAF uses its saved dev threshold. The ensemble learns
candidate selection and abstention from internal dev predictions. All three exporters preserve input order
and reject missing, duplicate, extra, or ungrounded predictions. Keep prediction files and ZIPs local.

## Use the new private Kaggle runs

Follow [experiment 10](../../experiments/10-aldo-kaggle/summary.md) to train and download the models.
Continue in the same shell as above. The typography checkpoint uses its own dev threshold.

```sh
pbm_kaggle=experiments/10-aldo-kaggle/out
pbm_style="$pbm_kaggle/bidaf/style"
.venv/bin/python experiments/03-nn-bidaf/bidaf.py --predict-only --checkpoint "$pbm_style/model.pt" \
  --split-file "$pbm_test" --out "$pbm_raw/bidaf_style.jsonl"
.venv/bin/python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_raw/bidaf_style.jsonl" --dev-metrics "$pbm_style/metrics_dev.json" --zip --out "$pbm_out/bidaf_style.csv"
.venv/bin/python -B experiments/10-aldo-kaggle/check_submission.py "$pbm_out"/*.zip
```

Each archive has 1,935 predictions. Blank answers are a model decision. There are 1,417 for LightGBM,
1,614 for the original BiDAF, 1,554 for BiDAF with typography, and 1,399 for IndoBERT consensus.
No test labels were used to set the thresholds. The F1-selected combinations abstain on 1,509
(BiDAF) and 1,337 (IndoBERT) questions. Use only one variant of a family toward the model minimum.

## Validate with the course scorer

Use the labeled validation set for scoring. The official test file contains only IDs, passages and questions.
With the previously generated validation CSVs available, the following commands reproduce the course scores.

```sh
for model in aldo_lightgbm aldo_bidaf aldo_indobert_consensus
do
  uv run --no-sync python ../scoring_script.py data/processed/official_val.jsonl \
    "experiments/global/submissions/official_val/$model/submission.csv"
done
```

| Model | EM (%) | Token F1 (%) | Mean (%) |
|---|---:|---:|---:|
| LightGBM, seed 13 | 43.83 | 47.36 | 45.60 |
| BiDAF-lite, seed 13 | 41.49 | 45.00 | 43.24 |
| BiDAF + typography, seed 42 | 42.79 | 47.47 | 45.13 |
| BiDAF, three variants | 45.93 | 52.03 | 48.98 |
| IndoBERT, learned consensus | 63.31 | 69.53 | 66.42 |
| IndoBERT, per-seed F1 verifier | 64.50 | 71.77 | 68.14 |
| IndoBERT + XLM-R-base, F1 verifier | 66.60 | 73.93 | 70.26 |
| IndoBERT + XLM-R-base, pairwise ranking | 66.70 | 74.23 | 70.47 |
| Five readers, cross-scoring | 71.34 | 78.64 | 74.99 |
| Five readers, cross-scoring and minimum Bayes risk | 71.04 | 78.66 | 74.85 |
| Five readers, MBR and learned boundaries | 70.99 | 78.68 | 74.84 |
| Six readers including adapted XLM-R-base | 73.34 | 80.59 | 76.96 |

The six-reader file is indobert_xlmr_large_transfer.zip. Its 1,935 predictions include 934 empty answers.
See [experiment 13](../../experiments/13-span-scoring/summary.md) for the five-reader commands and [experiment 15](../../experiments/15-confidence/summary.md) for the boundary ablation.
The course scorer returns fractions. The table multiplies scores by 100 and rounds only at display time.
[Detailed validation metrics and hashes](../../experiments/09-plm-seed-consensus/runs/indobert_seed_consensus/metrics_course_validation.json)

## Remaining course deliverables

Record the team's Codabench results in the [report](../../report/latex/main.tex) once available. Check the
final packaging instructions and confirm the team's AI disclosure. Each member maintains their own log,
reflection and peer review.
