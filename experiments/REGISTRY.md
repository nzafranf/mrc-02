# Shared experiment registry

[Live board on GitHub](https://github.com/nzafranf/mrc-02/blob/main/experiments/REGISTRY.md)
· [Reservation and handoff instructions](../AGENTS.md)

## Active work

| ID / variant | Owner / branch | Question and change from prior work | Split, schedule and seeds | Kernel / shared files | State / updated WIB | Next action |
|---|---|---|---|---|---|---|
| 28 | Aldo, `aldo/28-gemma-qlora` | Can NF4 QLoRA on Gemma 3 4B IT (unsloth bf46152) improve exact span copying and abstention over the same frozen model? | 8,042 training questions, 1 epoch, seed 42, greedy extraction on 2,003 official validation questions | `aldofhrzy/pbm-mrc-aldo-qlora28`, experiments/28-gemma-qlora, report/latex | queued, v1, 22 Dec 14:42 WIB | Private T4 job requested, no results yet. Check v1 before retry, score frozen and adapted outputs locally |
| 29 | Naufal / `exp/29-opus-pipeline` | Does Claude Opus 5.5 in place of Gemma 4 31B, with nothing else changed, improve #4 (`18_route`)? Parent: 12, 17 and 18 in the second series | val_tune, val_report, shift-dev (1,009 Anthropic API calls); test only if the pre-registered rule holds | Anthropic API, no Kaggle; no shared files | reserved 2026-12-23 06:30 WIB | Score validation, then decide on test calls |
| 36 / interp | Naufal / `report/review` | Interpretability of Pipeline 1's span-extraction model (XLM-R-large, experiment 09 checkpoints): logit lens over layers and integrated-gradients word attribution, compared for culture-salient vs other words. Analysis only (Addendum 2), inference only, no training or selection. Parent: 09, 36 | official test questions without gold on Kaggle (gold joined locally); seeds 13, 42, 87 for logits, seed 13 for attribution | `naufalzafranfadil/pbm-mrc-36-interp` (private T4), experiments/36-test-analysis-route18/kaggle_interp; no shared files | reserved 2026-12-29 07:36 WIB | Launch after this row is visible on main; pull outputs, join gold locally |

Use one row per claim. States are `reserved`, `queued`, `running`, `blocked` or `handoff`.
An empty table means no claims have been recorded here. Check the team's current branches
and live jobs before assuming a run is available. Never put credentials or private data here.

## Completed work

The starting inventory covers work known on 13 December 2026. Each link opens the
corresponding experiment notes. Scores below are validation token F1 in percent unless
otherwise stated. Compare only rows with compatible splits, scorer and calibration.

| ID | Owner | Scope already covered | Outcome or reuse |
|---|---|---|---|
| 35 (stopped) | Aldo | Joint span plus synthetic QA, private Kaggle reader35 v1 uploaded after leaderboard close | Run failed before training B–D because no generated pair passed filtering. Addendum 2 disallows new model development after 24 Dec 12:00 WIB. No leaderboard submission. Local notes on `aldo/35-contrastive-reader` |
| [01](01-baseline-trivial/summary.md)–[02](02-classical-pipeline-lgbm/summary.md) | Team | Trivial, sliding window and LightGBM baselines | Reuse retrieval and ranking controls |
| [03](03-nn-bidaf/summary.md)–[04](04-plm-indobert/summary.md) | Team | BiDAF with and without attention, IndoBERT fine-tuning | Seeds 13, 42, 87. IndoBERT outputs reused in 09 |
| [05](05-llm-local-qwen/summary.md), [06](06-llm-api-offtheshelf/summary.md), [07](07-llm-offtheshelf-fewshot/summary.md) | Team | Local Qwen, limited API trials and few-shot inference | Different sample sizes. Check IDs before comparing |
| [08](08-plm-encoder-screen/summary.md) | Team | Full-data encoder screen, general XLM-R-large seed 13 | 82.41 with repository scorer and in-sample selection |
| [09](09-plm-seed-consensus/summary.md) | Aldo | Combine three existing IndoBERT runs | Voting and learned abstention. No new encoder training |
| [10](10-aldo-kaggle/summary.md) | Aldo | BiDAF typography and residual attention, general XLM-R-large, SeaLLMs and SEA-LION | XLM-R 80.57 on 2,003 questions. Regional LLMs on 1,000 |
| [11](11-f1-verifier/summary.md) | Aldo | F1-weighted verification, frozen and partially tuned multilingual readers | Reuse dev calibration and per-reader features |
| [12](12-answerability-probe/summary.md) | Aldo | Question-only controls, layer probes and pairwise span ranking | 74.23 with the pairwise ranker |
| [13](13-span-scoring/summary.md) | Aldo | Cross-reader span scoring, minimum Bayes risk, XLM-R transfer and mmBERT | Nine readers 83.93 with internal dev calibration |
| [14](14-xlmr-full/summary.md) | Aldo | Full 8,042 examples, general vs SQuAD2 XLM-R-large, seed 42, ten epochs | 84.78 with SQuAD2 and weight averaging over epochs 4–10 |
| [15](15-confidence/summary.md) | Aldo | Confidence and boundary features | Small gains with intervals covering zero |
| [16](16-cached-xlmr/summary.md) | Aldo | Cache 18 blocks, train top six, full data, seed 42, five epochs | 82.02 selected epoch, 83.05 combined |
| [17](17-robustness/summary.md) | Aldo | Case, spacing, prefix perturbations and verifier augmentation on 16 | 78.48 on prefixed questions with augmentation |
| [18](18-xlmr-seeds/summary.md) | Aldo | Repeat SQuAD2 arm of 14 with seeds 13 and 87, reuse seed 42 | **85.55** equal logit mean, grouped calibration. Zero threshold 85.50 |
| [20](20-mrc-transfer/summary.md) | Aldo | Qwen3.6-35B-A3B reviews candidate spans from 18, then logistic selection. Private Kaggle transfer20 v5 and v6 complete on 21 Dec | Grouped validation on 2,003 questions, F1 86.68, EM 79.13, course score 82.91 (+1.02 vs 18). No submission |
| [21](21-gemma-review/summary.md) | Aldo | Gemma 4 26B A4B reviews experiment 20 disagreements. Private Kaggle gemma21 v1 and v2 completed on 21 Dec | Grouped validation on 2,003 questions, F1 87.13, EM 80.03, score 83.58 (+0.68 vs 20). Additional review on agreements scored 83.01. No submission |
| [22](22-dense-review/summary.md) | Aldo | Gemma 31B Q4 fills missing 26B review spans. Private Kaggle dense22 v1 completed 21 Dec | Grouped validation on 2,003 questions, F1 87.63, EM 80.28, score 83.95 (+0.37 vs 21). Dense alone scored 83.72. No submission |
| [22 inference](22-dense-review/summary.md#private-test-inference) | Aldo | Private Kaggle pbm-mrc-aldo-final22-{q,s,d}-run v1 completed 21 Dec at 15:50 WIB | Archive verified locally for all 1,935 IDs. No submission or test score |
| [23](23-evidence-review/summary.md) | Aldo | Gemma 31B choices in two orders, private evidence23 v8 and v10 complete 21 Dec | Grouped validation on 2,003 questions. Broad selector 83.88, two-span blend 84.18 (+0.22 vs 22, interval includes zero). No test inference |
| [23 inference](23-evidence-review/summary.md#private-inference) | Aldo | Private Kaggle final23-run v1 completed 22 Dec | ZIP verified locally on 1,935 IDs. No competition submission |
| [24](24-boundary-loss/summary.md) | Aldo | XLM-R-large seed 42 with joint span loss, private Kaggle boundary24 v1 complete 22 Dec | Validation on 2,003 questions. Single 81.06 vs 81.28, four readers 81.92 vs 81.89, review selector 83.91. Keep 23 at 84.18. No test inference |
| [25](25-retrieved-examples/summary.md) | Aldo | Gemma 31B with retrieved course training examples. Private Kaggle retrieval25 v1 completed 22 Dec | Grouped validation on 2,003 questions. Standalone 77.62, selector 84.13 vs 84.18 for 23. Keep 23. No test inference |
| [26](26-candidate-reranker/summary.md) | Aldo | Multi-candidate ranking on private Kaggle rerank26 v1, complete 22 Dec | Grouped validation on 2,003 questions. Pairwise boosting EM 79.68, score 83.47. Conservative edits at best tie 23 on EM (80.63). No test inference |
| [27](27-em-boundaries/summary.md) | Aldo | Exact match boundary correction, private Kaggle boundary27 v1 completed 22 Dec | Validation EM 80.83 vs 80.63 for 23. Score 84.32 (+0.14, interval includes zero). Eleven edits, all from existing candidates. No test inference |
| 30 | Aldo | Passage contrast over 23, [private Kaggle contrast30 v1](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-contrast30) ran 23 Dec 14:36–14:37 WIB | Five passage folds on 2,003 questions. EM 81.88, F1 89.18, score 85.53 vs 84.18 for 23 (paired gain +1.35, 95% CI +0.80 to +1.95). Local IDK candidate verified. Notes on local branch aldo/30-passage-contrast. No submission |
| 31 | Aldo | Independent Qwen3.8-27B Q6_K and two-order checks on [private Kaggle](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-qwen38-31), v21 complete 23 Dec WIB | 2,003 validation questions. EM 79.23, F1 88.40, score 83.81 vs 85.53 for 30. Expanded spans lost 73 exact matches. Both checks failed. Keep 30. Local notes on aldo/31-qwen38. No test inference or submission |
| [32](32-route-audit/summary.md) | Aldo | Single-task, staged and joint validation on [private Kaggle CPU](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-route32), v1 complete 24 Dec WIB | Five passage folds on 2,003 questions. Joint 84.66 vs 85.53 for 30. Staged with margin 0.15 reached 85.90 (+0.37, paired 95% CI −0.23 to +0.99). Keep 30. No test inference or submission |
| 33 | Aldo | Frozen BGE reranker v2-m3 on the same candidates as 32. [Private Kaggle T4 v1](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-cross33) complete 24 Dec WIB | 2,003 held-out validation answers. EM 81.98, F1 89.65, score 85.82 vs 85.90 for 32 (paired difference −0.08, 95% CI −0.51 to +0.34). Keep 32 for this comparison. Notes on local branch `aldo/33-semantic-cross-encoder`. No test inference or submission |
| 34 | Aldo | Pairwise BGE v2-m3 fine-tuning with hard negatives. [Private Kaggle T4×2 v13](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-pair34) complete 24 Dec WIB | 2,003 validation questions. EM 81.88, F1 89.18, score 85.53. No changes to 30 at margin 0.15. Below 32 (85.90) and 33 (85.82). Exploratory blend 86.10 vs 32 at margin 0.20 (86.08). Keep 32 for this comparison. Local notes on `aldo/34-pairwise-cross-encoder`. No test inference or submission |

### Second series using numbers 09–19

This work ran in parallel on `report/submission-antara` before the board existed, so 09–18 repeat numbers used above.
Cite these by folder name. Scores are (EM + F1) / 2 from the course scorer, on val_report (1,012 questions),
shift-dev or the public test. See the [submission log](../miscellaneous/docs/test_submissions.md).

| Folder | Owner | Scope already covered | Outcome or reuse |
|---|---|---|---|
| [09-plm-reader-nbest](09-plm-reader-nbest/summary.md) | Naufal | XLM-R-large and mDeBERTa-v3-base, seeds 13, 42, 87, top-20 spans saved | XLM-R 80.4 ± 0.5 on val_report. Reader for 11–19 |
| [10-data-shift-dev](10-data-shift-dev/summary.md) | Naufal | 203 labelled questions in the student style of the test | Reader drops to 43.8 on shift_dev_report |
| [11-ens-seed-segment-threshold](11-ens-seed-segment-threshold/summary.md) | Naufal | Three-seed ensemble with thresholds per test segment | Submission #1, test 57.04 |
| [12-llm-router-new-segment](12-llm-router-new-segment/summary.md) | Naufal | Gemma 4 31B (Gemini API) answers all new-segment questions | Submission #2, test 81.32 |
| [13-llm-idk-route-boundary](13-llm-idk-route-boundary/summary.md) | Naufal | Snap Gemma answers to reader spans, route IDK-MRC questions | +4.93 on val_report but harmful on shift-dev. No submission |
| [14-llm-naive-baseline-ablation](14-llm-naive-baseline-ablation/summary.md) | Naufal | Remove parts of the 12 prompt one at a time | Full design +2.99 on shift_dev_report, interval covers zero. No submission |
| [15-analysis-span-typology](15-analysis-span-typology/summary.md) | Naufal | Lost points, NER and POS features, question types | Reranking features lower the score (−1.14). Analysis only |
| [16-llm-typology-route](16-llm-typology-route/summary.md) | Naufal | Route by question type | "who" +4.72, interval touches zero. No submission |
| [17-answer-trim-student-convention](17-answer-trim-student-convention/summary.md) | Naufal | Trim Gemma answers to the gold span convention | Submission #3, test 81.55 |
| [18-idk-route-trimmed-llm](18-idk-route-trimmed-llm/summary.md) | Naufal | Logistic chooser between reader and trimmed Gemma on IDK-MRC questions | Submission #4, **test 82.17** (EM 77.16, F1 87.18). Best submitted |
| [19-span-refiner](19-span-refiner/summary.md) | Naufal | XLM-R-large trained to cut widened spans back to gold | +0.14 on val_report, interval covers zero. No submission |

## Handing off existing results

Aldo's private Kaggle jobs use `aldofhrzy/pbm-mrc-aldo-*`. The full-data training jobs
`full`, `seed13` and `seed87` completed on version 2. See [18](18-xlmr-seeds/summary.md)
for retrieval and checks before retraining. The original test set has no public score
in these records. The [local export notes](../miscellaneous/docs/final_submission.md)
identify the selected archive and validation procedure.
