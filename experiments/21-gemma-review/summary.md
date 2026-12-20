# Experiment 21 · A second reviewer for XLM-R and Qwen

Aldo • 21 December 2026 • aldo/21-gemma-review

## Question

Does a reviewer from a different model family correct enough mistakes to improve
experiment 20? The [reference](../20-mrc-transfer/summary.md) scored 82.9067
on all 2,003 official validation questions with five-fold grouped calibration.
The labels have informed several rounds of development. Treat this comparison as
exploratory. It cannot establish a competition rank or test score.

## Protocol fixed before seeing results

The private [Kaggle run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-gemma21)
uses [Gemma 4 26B A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/c099eb48e663fd284577b04978a94ffccb261841)
as a frozen mixture-of-experts decoder. The Q5 quantization fits the planned
two-T4 allocation on paper. Its weight file has a similar size to the Q4 Qwen
file in experiment 20. The comparison changes both checkpoint and quantization.
The prompt, greedy decoding, seed 42, server version, grounded output checks
and all 512 groups are identical to experiment 20 version 6.

Reuse the original Qwen first pass and the three fine-tuned XLM-R-large
readers (seeds 13, 42 and 87). Send the same 592 official validation
disagreements to Gemma. Use XLM-R for the other 1,411 questions. All 203
synthetic paraphrases have only first-pass Qwen suggestions. No new labeled
data, external answer keys or test questions are uploaded.

**Primary comparison.** Substitute Gemma for Qwen in experiment 20's
second pass and refit the fixed C = 0.1 logistic selector. Compare with the
original selector on the same five folds, with normalized 120-character
passage prefixes as groups. Report paired changes in the mean of EM and token
F1 using the released scorer, with 10,000 passage bootstrap draws. Verify the
original predictions match experiment 20 before reporting gains.

**Secondary comparisons.** Fit a pairwise logistic ranker on distinct spans
from the reader and both reviewers. Invalid outputs contribute no candidate.
Use differences between features for candidate support, reader confidence,
question overlap and span shape. Weight pairs by the absolute official
score difference, dividing by the number of pairs per question. Use C = 0.1
without an intercept, add each pair in both directions and break ties in
favor of the reader. Fit only on the training part of each fold.

As in experiment 20, also fit each selector on val_tune and score val_report.
On synthetic questions compare the direct review and a fixed alternative that
uses Gemma when Qwen's review abstains. Keep this result separate. The 100
synthetic report questions cover only 20 passages.

## Matched review results

Version 1 completed all 512 groups in about 965 seconds including setup.
Twenty Gemma outputs did not align to literal spans on official validation.
All 203 synthetic outputs were grounded. The experiment 20 replay matched
every original prediction and fold assignment.

| Validation set | System | EM | F1 | Mean | Difference from Qwen and 95% interval |
|---|---|---:|---:|---:|---|
| Five folds, 2,003 | Qwen review | 79.13 | 86.68 | 82.91 | Reference |
| Five folds | Gemma review | 80.03 | 87.13 | 83.58 | +0.68 [0.05, 1.31] |
| Five folds | Pairwise ranker | 79.73 | 87.13 | 83.43 | +0.52 [−0.23, 1.30] |
| val_report, 1,012 | Qwen review | 80.53 | 87.58 | 84.06 | Reference |
| val_report | Gemma review | 80.63 | 87.57 | 84.10 | +0.05 [−0.84, 0.92] |
| val_report | Pairwise ranker | 80.83 | 87.92 | 84.38 | +0.32 [−0.97, 1.58] |
| Synthetic report, 100 | Qwen review | 83.00 | 91.99 | 87.50 | Reference |
| Synthetic report | Gemma review | 90.00 | 95.39 | 92.69 | +5.20 [2.03, 8.58] |
| Synthetic report | Fill Qwen blanks from Gemma | 85.00 | 94.92 | 89.96 | +2.46 [0.00, 5.46] |

The primary change affected 110 answers, with 60 better, 37 worse and 13 tied.
Gains by fold were −0.26, +1.71, +1.42, −0.46 and +0.96. The smaller gain
on val_report and two negative folds argue for caution. The paraphrase result
covers 20 synthetic passages, so its transfer to human questions is unknown.

## Follow-up fixed before scoring version 2

The first pass left 1,411 agreements between XLM-R and first-pass Qwen
unexamined. Run the same Gemma checkpoint on all 2,206 questions without
suggestions, using the first-pass prompt and packets from experiment 20.
The main comparison keeps reviewed Gemma on the 592 original disagreements
and adds blind Gemma on the 1,411 agreements. Refit the same C = 0.1 selector
on the same five folds and compare directly with version 1. Report the
changes on the two subsets separately.

Secondary comparisons replace both passes with blind Gemma or rank spans
from XLM-R, blind Gemma and the original reviewed answers with the fixed
pairwise model. On paraphrases, compare direct blind Gemma against the
reviewed output. No choice relies on the labels of a held-out question.
