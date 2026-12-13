# Requirements checklist (from the brief)

| # | Requirement (brief section) | Where satisfied | Status |
|---|---|---|---|
| 1 | At least 3 distinct models (2.3) | 02-classical-pipeline-lgbm, 03-nn-bidaf, 04-plm-indobert, 05/06 LLM | done (dev) |
| 2 | At least 1 end-to-end model (2.3.1a) | 03-nn-bidaf, 04-plm-indobert, 05-llm-local-qwen | done (dev) |
| 3 | At least 1 pipeline model (2.3.1b) | 02-classical-pipeline-lgbm (answerability, retriever, span ranker) | done (dev) |
| 4 | At least 1 traditional ML with feature engineering (2.3.2a) | 02-classical-pipeline-lgbm | done (dev) |
| 5 | At least 1 NN/PLM/LLM (2.3.2b) | 03-nn-bidaf (NN), 04-plm-indobert (PLM), 05/06 (LLM) | done (dev) |
| 6 | Model design and selection (2.3) | Report, model selection table and sections 3–4 | documented |
| 7 | Submission antara: short report + models (2.4), 25 Nov | `report/latex/` (or a short version of it) | todo |
| 8 | Official test predictions from at least 3 models (2.5) | [Submission runbook](final_submission.md), 1,935 rows per ZIP | generated locally, Codabench submission pending |
| 9 | Reproducible code (2.5) | README, experiment summaries and [Kaggle commands](../../experiments/10-aldo-kaggle/summary.md) | available, private checkpoints required |
| 10 | Final report (2.5, 4.4) | report/latex/main.tex and report/main.pdf | drafted, pending final format and test results |
| 11 | Per-person log, reflection, peer review (2.5) | each member, outside this repo or `miscellaneous/docs/personal_logs/` | todo, human only |
| 12 | EDA: passage, question, answer stats (4.2.1) | `eda/` (README, notebooks, scripts), `miscellaneous/docs/data_card.md` | done |
| 13 | Model comparison (4.2.2) | `mrc.analysis.compare` -> `report/assets/tables`; `eda/notebooks/model_errors.ipynb` | done (dev) |
| 14 | Ablation or tuning (4.2.2) | Experiments 02, 03, 08, 10 | documented |
| 15 | Additional evaluation (4.2.2) | HasAns/NoAns, calibration, paired bootstrap, error slices | documented |
| 16 | Qualitative examples and error analysis (4.2.3) | Report error analysis, appendices, experiment 10 | documented, review as a team |
| 17 | No test annotation or test label access (5) | Local inference and schema checks only | enforced |
| 18 | Document external resources (5) | Report bibliography, external sources and experiment summaries | documented |
| 19 | AI use declaration (5) | Report appendix | drafted, each member should verify their own use |
