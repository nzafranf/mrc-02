# Experiment 32 · Single-task, staged and joint prediction

Aldo, 24 December 2026. Private CPU validation with no internet, competition sources, test inference or submission.

## Question and rule fixed before the run

An earlier audit of frozen validation predictions found that protecting the decision to abstain helped a vote of five readers. The five could propose an exact span for only 107 of 205 length errors in 30. Test whether shared supervision improves the ranking of both reader proposals and boundary changes under identical constraints. This is a second-stage learner trained on validation folds. It does not update any language model.

| Comparison | Training | Decision at inference |
|---|---|---|
| Single-task | Predict expected organizer score | Highest score over every option, including blank |
| Multi-stage | Reuse exactly the single-task scores | Keep 30's blank decision, choose the highest-scoring nonempty option if answering |
| Multi-task | Jointly predict score, EM, F1, start and end accuracy and answerability | Apply exactly the same blank rule as multi-stage |

The single-task to multi-stage comparison measures the effect of reusing the answerability policy of 30. The multi-stage to multi-task comparison changes only supervision. Also measure joint prediction with free abstention and, as secondary controls, both constrained systems requiring more than 0.15 absolute gain over the previous option. Primary decisions have no margin. Do not tune on these outputs.

Score by the course script, 100 times the mean of normalized EM and token F1, including aliases and abstentions. Use 10,000 paired passage bootstrap resamples with seed 42. Retain 30 unless the joint system beats both 30 and multi-stage on EM, F1 and mean with a positive lower 95% bound on mean improvement, and all three metrics are at least tied on the report replay. Validation has been inspected previously and both evaluations share data. No inference about the new-source test distribution follows from this audit.

## Inputs and safeguards

* Use the original five grouped folds over 2,003 official validation questions, 968 passages. Replay the passage-disjoint 991-question fit and 1,012-question report check separately. No internal test data. The local stage verifies the held-out course scores of 30 (85.5288 and 86.8981) before export.
* Start from raw candidates of the three XLM-R seeds, the Qwen3.6 read, Gemma 4 reviews and retrieved demonstrations. Add the one-sided changes from [27](../27-em-boundaries/summary.md), independent Qwen3.8 output before verification, Gemma 3 QLoRA and five saved encoder configurations. Deduplicate by official normalization, retaining one literal span per option. Each question also has exactly one blank.
* There are 24,128 options, including 6,315 direct choices and blanks. The 276 span features describe boundaries, typography, lexical overlap, votes, frozen endpoint logits and evidence from 23. There are 116 frozen question and passage features from the passage contrast system (30). No fitted abstention predictions, group or fold numbers, IDs or reference labels are features. Anchor indices from 30 are opened only after all models have predicted.
* Only numeric arrays with features, supervised targets, partition indices, candidate offsets and held-out anchor indices leave the machine. The worker verifies the input digest and the separation of all six partitions. Cached examples, identifiers and per-question output maps remain local.
* Both fits use exactly the same architecture, initialization, minibatch ordering, standardization from each training partition, and seeds 13, 42 and 87. A 32-unit question layer feeds a shared 96/48-unit network with GELU and dropout 0.15. AdamW uses learning rate 0.002 and weight decay 0.01 for 26 epochs with batches of 512 and gradient norm clipping at one. No early stopping or model selection. Each question has equal total weight. Direct proposals and blank share 80% when generated edits exist and 100% otherwise.
* Binary cross-entropy accepts fractional score and F1 targets. The joint loss adds weight 0.20 per auxiliary objective. Endpoint correctness uses character offsets after trimming edge punctuation and spaces. Exact normalized aliases receive credit at both ends. Endpoint losses only apply to nonempty candidates on answerable questions. The question branch predicts answerability. Only the main score decides the rank. Average the three seeds' probabilities, also report each seed.

## Reproduction

From the repository root, run `.venv/bin/python -B experiments/32-route-audit/test32.py` for the unit tests. The package test skips when private files are absent. See the [report section](../../report/latex/sections/route_audit.tex) for the table. No private artifacts are needed to compile the report.

To reproduce the validation run, use the cached reader outputs from experiments 18, 20–23 and 25 as in [27](../27-em-boundaries/summary.md). The private `out/frozen32.jsonl` snapshot contains the other frozen inputs in official validation order. It replaces imports from unpublished experiments, and rebuilding from it reproduced the original Kaggle input and manifest byte for byte.

* Each record contains `id`, `fold`, the 116 numeric question features `q`, the out-of-fold answer `old` from 30 and the separate 991-to-1,012 fit's answer `report` (null outside the report split).
* `readers` contains the independent Qwen3.8 answer from 31, the adapted Gemma 3 answer from 28 and five encoder proposals from 10, keyed by `EXTRA` in `stage32.py`. Null means invalid and an empty string means abstention.
* `stage32.py` checks the snapshot digest, fold membership, report split, span grounding and both baseline scores. The v1 numeric package has SHA-256 `7261a77085f495c23eddcbb71f7bc79f0d6402b5cc03a67995d191acc78aa30d`. Only the approved numeric package and metadata belong in the private dataset.

~~~sh
d=experiments/32-route-audit
p=.venv/bin/python
k=aldofhrzy/pbm-mrc-aldo-route32
$p -B "$d/stage32.py"
$p -B "$d/stage32.py" kernel
$p -B "$d/test32.py"
# For an authorized first launch only, after verifying the shared reservation
kaggle -W datasets create -p "$d/build/data" --keep-tabular -q
kaggle -W datasets status aldofhrzy/pbm-mrc-route32
kaggle -W kernels push -p "$d/build/kernel"
~~~

Keep the digest-matched manifest and dataset. For a completed run set v to its actual version, download its three seed folders and metric summary and verify against the official scorer locally.

~~~sh
v=1
kaggle -W kernels status "$k/$v"
kaggle -W kernels output "$k/$v" -p "$d/out/v$v" -q
$p -B "$d/assess32.py" --version "$v"
~~~

For a saved v1 run, reuse the original package and its matching local manifest instead of staging again. The assessor checks all saved seed scores, held-out coverage, literal spans, blank preservation and the organizer metrics. It writes the paired intervals and decision to `out/v1/paired32.json` for version 1.

## Verified results and decision, 24 December

[Private version 1](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-route32) completed all 36 fits in 18 matched pairs. All three score archives agreed with the input digest, expected partitions and seed metrics. The local scorer reproduced all four-decimal aggregate EM, token F1 and score values. The baseline matches every original prediction and fold of 30. No new inference was run.

| Policy | EM | Token F1 | OOF score | 95% CI on difference from 30 | Report score |
|---|---:|---:|---:|---:|---:|
| 30 | 81.88 | 89.18 | 85.53 | — | 86.90 |
| Single-task | 80.53 | 88.98 | 84.75 | −1.74 to +0.17 | 85.89 |
| Multi-stage | 80.23 | 88.95 | 84.59 | −1.80 to −0.11 | 86.26 |
| Multi-task | 80.18 | 89.14 | 84.66 | −1.74 to −0.01 | 85.82 |
| Joint without the blank restriction | 80.33 | 88.98 | 84.65 | −1.92 to +0.16 | 85.25 |
| Multi-stage with 0.15 margin | **82.18** | **89.62** | **85.90** | −0.23 to +0.99 | 87.15 |
| Multi-task with 0.15 margin | 82.13 | 89.61 | 85.87 | −0.31 to +1.00 | **87.16** |

**Retain 30.** The planned joint comparison failed. Against multi-stage, joint supervision gained 0.07 points (−0.50 to +0.65), with one fewer exact match, and lost 0.44 points on the overlapping report replay. Against 30, the joint model gained 49 exact matches and lost 83. Adding the 30 abstention decision to single-task changed 38 decisions for a net loss of six exact matches. The earlier benefit of the same restriction under a five-reader voting rule did not transfer to this learned ranker.

**Margin analysis.** The controls were prespecified. The following error breakdown is post hoc. Requiring a predicted gain above 0.15 prevented 115 of the 227 multi-stage edits. These rejected edits would have gained 14 and lost 53 exact matches. Sixty were expansions, accounting for 0.82 points of the avoided loss. Of the 112 remaining edits, 33 gained and 27 lost EM. The margin improved the staged model by 1.31 points (paired interval +0.77 to +1.87). The version with joint supervision showed the same pattern, gaining 1.21 points (+0.69 to +1.76) over its unfiltered counterpart.

The highest observed OOF score comes from averaging three seeds of the staged model before applying the margin. The individual scores were 85.41, 85.34 and 85.08. Fold differences of the combined system against 30 were −0.45, +0.87, +0.41, +1.06 and −0.04 points. Both margin controls tie the 83.50 EM of 30 on the 1,012 report questions. There the score gains come entirely from F1. The two controls differ by only 0.03 OOF points and the ordering reverses on the report replay. Neither control has a positive lower paired bound versus 30. There is no test result for this experiment.

After running the assessor, reproduce the edit attribution and fold differences locally with
`.venv/bin/python -B experiments/32-route-audit/diagnose32.py`. The script checks that the margin only removes changes. It writes aggregates to the ignored `out/v1/breakdown32.json`.
