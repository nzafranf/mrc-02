# 09 · plm · reader · nbest

**Scope** plm · **Name** reader nbest · **Variants** `runs/{xlmr_large,mdeberta_v3_base}/seed{13,42,87}/` ·
**Status** done (Kaggle T4, 2026-12-13)

**Differentiating point.** The two best 08 readers retrained with a stricter protocol: the leaderboard metric
((EM + F1) / 2, organizers' normalization), selection on one half of official_val (`val_tune`) and reporting on the
other (`val_report`), three seeds, and saved outputs the later experiments need: the top 20 candidate character spans
and null score per question, plus a checkpoint. Expectations were fixed before any run in [PREREG.md](PREREG.md).

**Verdict.** XLM-R-large is the reader: 80.4 ± 0.5 official score on val_report against 77.1 ± 0.2 for
mDeBERTa-v3-base (+3.3, 95% CI [2.0, 4.6], passage bootstrap). Seeds of XLM-R differ by under 1 point and no pair is
significantly different. The val_tune threshold transfers: it is within 0.9 points of val_report's own best threshold.
On the test set the same reader abstains on 64% of the student-written questions, which the task brief says are at
least 80% answerable; that is the problem 10 and the following experiments address.

## 1. Where it starts
- Train: `data/raw/train.jsonl` (8042). No extra IDK-MRC data: after decontamination none is left
  (`mrc.prepare_external`, see `miscellaneous/docs/decisions.md`).
- Select: `data/processed/val_tune.jsonl` (991, 484 passages). Report: `data/processed/val_report.jsonl` (1012, 482
  passages), split by passage from official_val, nothing shared.
- Code: `experiments/04-plm-indobert/plm_qa.py` with two additions made here: `--save-nbest K` and
  `--select-metric official` (uses `experiments/global/mrc/official_metric.py`, verified equal to
  `data/raw/scoring_script.py` on the 08 submission).

## 2. Pipeline, end to end
| Step | Command | Output |
|---|---|---|
| Split validation | `python experiments/global/run.py mrc.prepare_external` | val_tune / val_report and their id lists |
| Stage the Kaggle dataset | `python experiments/04-plm-indobert/kaggle/make_dataset.py`, upload as `pbm-mrc-proj` | code, train, val halves, test questions (no gold) |
| Push the kernels | `python experiments/09-plm-reader-nbest/kaggle/push.py --only smoke` then `--only xlmr mdeberta` | CPU smoke, then one T4 kernel per reader |
| Pull | `python -m kaggle kernels output <owner>/pbm-mrc-09-<name> -p .../kaggle/out/<name> --file-pattern '.*\.(jsonl\|json\|txt\|log)$'` | copy to `runs/` (checkpoints stay on Kaggle) |
| Results | `python experiments/09-plm-reader-nbest/compare.py` | [analysis/results.md](analysis/results.md) |
| Test segments | `python experiments/global/run.py mrc.test_segments` | `data/processed/official_test_segments.jsonl` |
| Test file (local only) | `python experiments/global/run.py mrc.make_submission --name 09_xlmr_large_seed87 --split-file data/processed/official_test.jsonl --pred .../seed87/preds_official_test.jsonl --na-threshold <val_tune thr>` | `experiments/global/submissions/official_test/` |

All `preds_*.jsonl` are gitignored (val halves are official_val; test predictions are submissions).

## 3. Design
6 epochs (both 08 winners peaked at 6), warmup 10%, effective batch 16, max_len 384, stride 128, fp16. Learning
rate: large 1.5e-5 (batch 8 x 2), base 3e-5. Epoch and NA threshold chosen on val_tune for the official score.

## 4. Results (val_report, threshold from val_tune)
| model | val_tune | val_report mean ± sd | seed range | EM | F1 |
|---|---|---|---|---|---|
| xlmr_large | 77.27 | **80.36 ± 0.50** | 0.87 | 76.8 | 83.9 |
| mdeberta_v3_base | 75.34 | 77.08 ± 0.21 | 0.39 | 73.5 | 80.6 |

Paired, passage-clustered bootstrap (10000): XLM-R minus mDeBERTa +3.28 [1.97, 4.64], p < 0.001; +4.3 on
answerable, +1.5 on unanswerable. Full per-run table in [analysis/results.md](analysis/results.md).

## 5. Expectations
- E1 held: XLM-R ahead, CI above zero.
- E2 held: XLM-R seed range 0.87 points.
- E3 failed: every run scores higher on val_report than on val_tune (+3.1 XLM-R, +1.7 mDeBERTa). The threshold is not
  the cause (val_tune's threshold is 0.1 to 0.9 points from val_report's own best), so the halves simply differ in
  difficulty. With about 480 passages per half, the split itself moves the score by a few points, larger than the
  selection optimism we meant to measure. Consequence: differences are always compared on the same half, paired.

## 6. On the test set (no gold; descriptive only)
`mrc.test_segments` tags each test question by passage source (passage text only, no IDK-MRC answers): 838 on
IDK-MRC passages, 1097 on new student-written passages. (An earlier scratch count gave 853 / 1082 with a looser
match; this file is the one used from now on.) XLM-R seed 87 at its val_tune threshold abstains on 33.3% of the IDK
part (validation: about 36% unanswerable) and on **64.2% of the new part**, where the brief allows at most 20%
unanswerable. Every wrong abstention on an answerable question scores 0, so this is the largest visible loss.

## 7. Files
`compare.py`, `analysis/results.md`, `kaggle/{runner,push}.py`, `runs/<model>/kernel.log`, `runs/<model>/seed<k>/{config.json, log.txt,
metrics_val_tune.json}`; local only: `preds_{val_tune,val_report,official_test}.jsonl`.
