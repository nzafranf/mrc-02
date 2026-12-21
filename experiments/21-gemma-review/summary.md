# Experiment 21 · A second reviewer for XLM-R and Qwen

Aldo • 21 December 2026 • aldo/21-gemma-review

## Recommendation

Keep version 1. Use XLM-R where the first Qwen pass agrees with the reader.
On disagreements, ask Gemma to check the proposed spans and use the fitted
logistic selector to decide between XLM-R and Gemma. This scored **83.58**
across 2,003 official validation questions, up from **82.91** for experiment 20.
A second run without suggestions did not improve the result. On the separate
100 synthetic paraphrases the Gemma review scored **92.69**. Neither number
is a competition score.

## Question

Does a reviewer from a different model family correct enough mistakes to improve
experiment 20? The [reference](../20-mrc-transfer/summary.md) scored 82.9067
on all 2,003 official validation questions with five-fold grouped calibration.
The labels have informed several rounds of development. Treat this comparison as
exploratory. It cannot establish a competition rank or test score.

## Protocol fixed before seeing results

The private [Kaggle run](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-gemma21)
uses [Gemma 4 26B A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/c099eb48e663fd284577b04978a94ffccb261841)
as a frozen mixture-of-experts decoder. The Q5 quantization fit on the
two T4s. Its weight file has a similar size to the Q4 Qwen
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

The matched review left 1,411 agreements between XLM-R and first-pass Qwen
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

## Blind review results

Version 2 completed in about 1,258 seconds including setup, with 1,040 groups
and 2,206 questions. It produced 10 unalignable outputs on official validation
and none on the paraphrases. None of the additional approaches beat the
matched review on the primary five-fold comparison.

| Five-fold system | EM | F1 | Mean | Paired difference from v1 and 95% interval |
|---|---:|---:|---:|---|
| Matched review on disagreements only | 80.03 | 87.13 | 83.58 | Reference |
| Extend review to agreements | 79.33 | 86.68 | 83.01 | −0.57 [−1.23, 0.07] |
| Replace reviews with direct blind answers | 78.88 | 86.24 | 82.56 | −1.02 [−1.94, −0.14] |
| Pairwise ranker with both Gemma passes | 79.33 | 86.74 | 83.03 | −0.55 [−1.19, 0.07] |

For the 1,411 agreements, extending review changed 27 decisions. Seven
improved and 18 worsened, with two ties. Accuracy by the combined score
fell from 92.25 to 91.70. Refitting the selector also changed 50 decisions
on the 592 disagreements, lowering their combined score from 62.91 to 62.29.
The extended selector gained just 0.13 on val_report, with an interval
of −0.79 to 1.04. Blind Gemma scored 85.73 on synthetic report, down 6.97
[−11.66, −2.26] compared with review. This changes both the instructions
and the available suggestions, so it does not isolate the effect of hints.

## Reproduction and checks

Use the repository environment and run from its root. Follow experiment 20
first to restore the data, private outputs, seeded reader predictions and
review_oof.jsonl. The first pass comes from the owner's private Kaggle jobs.
The original organizer scorer belongs one directory above the repository.
The following steps reproduce the results from completed runs without new
inference or any competition calls.

~~~sh
p=.venv/bin/python
d=experiments/21-gemma-review
e=experiments/20-mrc-transfer
k=aldofhrzy/pbm-mrc-aldo-gemma21
$p -B "$e/stage.py"
$p -B "$e/review.py"
$p -B "$d/test_compare.py"
$p -B "$d/bundle.py"
$p -B "$d/bundle.py" --blind
kaggle kernels output "$k/1" -p "$d/out/v1"
kaggle kernels output "$k/2" -p "$d/out/v2"
$p -B "$d/compare.py"
$p -B "$d/blind.py"
cmp "$d/out/scores.json" "$d/review_scores.json"
cmp "$d/out/blind_scores.json" "$d/blind_scores.json"
$p -B experiments/global/run.py mrc.make_submission --split-file data/processed/official_val.jsonl --pred "$d/out/gemma_oof.jsonl" --as-is --out "$d/out/gemma_validation.csv"
$p -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/gemma_validation.csv"
~~~

The last two commands format and score a local validation file. The organizer's
scorer returned 0.8358185973. For an authorized replication, reserve compute
before using kaggle kernels push with --accelerator NvidiaTeslaT4 and the
appropriate directory under build (review for v1, validation for v2). Both
scripts use private validation-only inputs and no competition sources. No
test inference or competition submission was made.

[Matched review scores](review_scores.json) and [blind review scores](blind_scores.json)
contain only aggregate metrics. The bundle checks the source and inputs
before replacing the model package. Model revision c099eb48e663fd284577b04978a94ffccb261841
was used for both runs. Validation examples, predictions and weights stay
outside Git.
