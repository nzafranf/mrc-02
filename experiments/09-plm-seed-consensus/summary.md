# 09 · IndoBERT seed consensus

**Run:** Aldo's project branch, executed locally with Codex on 2026-12-09.
**Question:** Can agreement across IndoBERT seeds reduce span and abstention errors on held-out passages?

## Design

Use the frozen three seed models (13, 42, 87) from experiment 04. The candidate pool contains the distinct top spans
under local evaluator normalization and an empty answer. Choose the literal span from the lowest no-answer margin if
multiple seeds propose equivalent spans.

Compare three decisions on the same examples:
- **Single seed:** seed 13, fixed before comparison.
- **Vote:** choose the most frequent normalized span, breaking ties by mean supporting no-answer margin. Use the mean
  of all seed margins for the abstention decision.
- **Learned consensus:** fit an L2 logistic regression (C=1) to predict whether each candidate exactly matches an
  accepted answer. Features are candidate type, vote share, mean seed margin, margin among supporting seeds, span
  length, and mean margin interacted with candidate type. Give the candidates of each question a total weight of one,
  then choose the highest-scoring candidate.

Fit both baseline abstention thresholds for local EM and all regression coefficients on the 803 internal dev
questions. The official validation labels are used for scoring only. Report EM, F1, HasAns F1, NoAns accuracy, and
paired 95% intervals for changes in EM and F1, resampling whole passages. The base encoders already used internal
dev for checkpoint selection. No new encoder training is involved.

## Reproduce

Download the validation predictions from the existing
[IndoBERT Kaggle run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-indobert-full). Its dev predictions match the
tracked files byte for byte. Run from the repository root using Bash or Zsh.

```sh
kaggle kernels output aldofhrzy/pbm-mrc-indobert-full \
  --file-pattern 'preds_(official_val|dev)\.jsonl$' \
  -p experiments/04-plm-indobert/kaggle/out/aldo-preds
pbm_runs=experiments/04-plm-indobert/kaggle/out/aldo-preds/runs/plm_indobert_full
uv run python experiments/09-plm-seed-consensus/consensus.py \
  --split data/processed/official_val.jsonl \
  --preds "$pbm_runs"/seed{13,42,87}/preds_official_val.jsonl --evaluate \
  --out-dir experiments/09-plm-seed-consensus/runs/indobert_seed_consensus
```

For unlabeled inference, pass predictions for that split in the same seed order and use `--predict-only` with a
fresh output directory.

## Results

Official validation, 2,003 questions in 968 passages. Scores use the repository evaluator.

| Decision | EM | F1 | HasAns F1 | NoAns accuracy |
|---|---:|---:|---:|---:|
| Seed 13, dev EM threshold | 61.36 | 67.94 | 54.04 | 92.65 |
| Three-seed vote, dev EM threshold | 62.91 | 69.40 | 56.40 | 92.51 |
| Learned consensus | 63.31 | 69.32 | 56.59 | 91.96 |

Learned consensus vs seed 13 gave **+1.95 EM [0.80, 3.10]** and **+1.39 F1 [0.38, 2.44]**. Against voting the
differences were +0.40 EM [−0.30, 1.11] and −0.08 F1 [−0.80, 0.66]. Both learned-vs-vote intervals include
zero. The learned decision abstained on 48.93% of validation cases, compared with a 36.0% unanswerable rate.

[Metrics and confidence intervals](runs/indobert_seed_consensus/metrics_official_val.json) ·
[Fitted coefficients and input hashes](runs/indobert_seed_consensus/config.json)

## Error analysis

| Validation question | Gold | Vote | Learned | Interpretation |
|---|---|---|---|---|
| kapankah chealsea FC didirikan? | 1905 | 1905 | 1905 | Seed 13 abstained. The ensemble recovered the year despite the misspelling in the question. |
| Apakah sistem politik Afrika Selatan? | demokrasi konstitusional | demokrasi konstitusional dengan sistem tiga tingkat dan institusi kehakiman yang bebas | demokrasi konstitusional | The learned decision recovered the exact boundary from the candidate pool. |
| Berapa lama Yustinus II menjadi kaisar ? | 565 hingga 578 | 565 hingga 578 | Abstain | The learned decision declined a correct span in the candidate pool. |
| apakah warna makara Universitas Indonesia? | Abstain | Abstain | kuning terang | The model attached the jacket's color to the emblem. |

The ensemble can select only top spans supplied by its members and requires three encoder inference passes.

## Course scorer · 12 December 2026

The newly released `scoring_script.py` scores the existing predictions on the same 2,003 validation questions.
The learned model and the two dev EM thresholds are frozen. Scores below use the course normalization and are
shown as percentages. The confidence intervals above refer to the original repository evaluator.

| Decision | EM | Token F1 | (EM + F1) / 2 |
|---|---:|---:|---:|
| Seed 13, dev EM threshold | 61.36 | 68.14 | 64.75 |
| Vote | 62.91 | 69.59 | 66.25 |
| Learned consensus | 63.31 | 69.53 | 66.42 |

The learned model gained 0.17 points over voting on the combined measure. Voting scored slightly higher on F1.
The separate seed 13 run with the original dev F1 threshold scored 65.59 overall.
[Full scoring results](runs/indobert_seed_consensus/metrics_course_validation.json) ·
[Test inference commands](../../miscellaneous/docs/final_submission.md)
