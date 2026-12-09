# Final submission

The course requires model predictions from at least three models, reproducible source code, and a report. The
three-family set below is LightGBM (traditional pipeline), BiDAF-lite (neural end-to-end), and IndoBERT
(pretrained transformer). Each Codabench upload is one ZIP with a single root-level `submission.csv`, with
`id,answer` columns and an empty answer for abstention. Upload using the team organization.

The live Codabench phase starts on **12 December 2026 at 00:00 WIB** and closes on **23 December 2026 at 23:59 WIB**.
The course brief lists **30 December 2026** for the report and source. Codabench ranks by the mean of EM and Token
F1, then by EM and Token F1. The local evaluator uses different punctuation normalization; its results are
labeled local in the report.

## Reproduce the three official-test prediction files

Run from the repository root using Bash or Zsh. Put the unlabeled course file at `data/test/test.jsonl` and the
course sample, if supplied, at `data/test/sample_submission.csv`.

```sh
uv sync --locked --no-dev
git lfs install --local
git lfs pull --include 'experiments/03-nn-bidaf/runs/bidaf/seed13/model.pt'
kaggle kernels output aldofhrzy/pbm-mrc-indobert-full \
  --file-pattern 'seed13/checkpoint\.pt$' \
  -p experiments/04-plm-indobert/kaggle/out/aldo-existing

pbm_test=data/test/test.jsonl
pbm_out=experiments/global/submissions/official_test/three_models
pbm_bidaf=experiments/03-nn-bidaf/runs/bidaf/seed13
pbm_bert=experiments/04-plm-indobert/runs/plm_indobert_full/seed13
pbm_checkpoint=experiments/04-plm-indobert/kaggle/out/aldo-existing/runs/plm_indobert_full/seed13/checkpoint.pt
pbm_device=mps  # use cpu on a machine without an Apple GPU, or cuda with PyTorch CUDA
mkdir -p "$pbm_out"
pbm_sample=()
if [[ -f data/test/sample_submission.csv ]]; then
  pbm_sample=(--sample data/test/sample_submission.csv)
fi

uv run --no-sync python experiments/02-classical-pipeline-lgbm/classical_pipeline.py \
  --seed 13 --predict-only --split-file "$pbm_test" --out "$pbm_out/preds_official_test_classical.jsonl"
uv run --no-sync python experiments/03-nn-bidaf/bidaf.py \
  --predict-only --checkpoint "$pbm_bidaf/model.pt" --split-file "$pbm_test" \
  --out "$pbm_out/preds_official_test_bidaf.jsonl"
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-sync python experiments/04-plm-indobert/plm_qa.py \
  --predict-only --checkpoint "$pbm_checkpoint" --device "$pbm_device" --eval-batch-size 16 \
  --split-file "$pbm_test" --out "$pbm_out/preds_official_test_indobert.jsonl"

uv run --no-sync python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_out/preds_official_test_classical.jsonl" --as-is --zip "${pbm_sample[@]}" \
  --out "$pbm_out/classical.csv"
uv run --no-sync python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_out/preds_official_test_bidaf.jsonl" --dev-metrics "$pbm_bidaf/metrics_dev.json" \
  --zip "${pbm_sample[@]}" --out "$pbm_out/bidaf.csv"
uv run --no-sync python experiments/global/run.py mrc.make_submission --split-file "$pbm_test" \
  --pred "$pbm_out/preds_official_test_indobert.jsonl" --dev-metrics "$pbm_bert/metrics_dev.json" \
  --zip "${pbm_sample[@]}" --out "$pbm_out/indobert.csv"
```

The exporters check complete ID coverage and literal grounding. The optional sample check also validates ID order.
Each method uses an abstention threshold estimated on internal dev. Test labels are unnecessary.

## Report and individual work

The report sources are in [`report/latex`](../../report/latex) and the independent consensus experiment is
[experiment 09](../../experiments/09-plm-seed-consensus/summary.md). The report records local validation scores and
the scope of Codex assistance. Complete the test section after the team's Codabench scores are available, and
reconcile the AI disclosure with the rest of the team's work.

The individual log should record the actual calibration fit, model and seed dependencies, held-out result,
comparison with voting, and the reviewed error cases. The course requires each member to write their own
reflection and peer review.
