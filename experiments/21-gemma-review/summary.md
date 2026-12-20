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
