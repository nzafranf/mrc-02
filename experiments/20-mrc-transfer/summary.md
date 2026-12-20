# Experiment 20 · Combining an open-weight reader with the XLM-R ensemble

Aldo · aldo/20-mrc-transfer · 20 December 2026

## Result

Across all 2,003 official validation questions the two-pass selector scored
**82.91** compared with **81.89** for experiment 18. The paired gain was
1.02 points (passage bootstrap 95% interval 0.07 to 2.03). The validation
questions informed previous choices. This comparison is exploratory.
There is no new test score or leaderboard rank.

## Question and protocol

Can an instruction model answer passage paraphrases while the trained span reader
protects accuracy on the original validation distribution? The team recorded 82.17
on test for a different system on the report branch. Its private test and validation
predictions are unavailable. This experiment makes no estimate of test score or rank.

* Reuse experiment 18's fixed three-seed XLM-R-large SQuAD2 mean at margin zero.
  The encoder represents each question and passage as contextual subword vectors.
  Start and end projections give logits for literal spans and a null answer.
  Seeds 13, 42 and 87 were fine-tuned on the full course training set, averaging
  epochs 4–10. Earlier work used official validation for exploration.
* Candidate [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c)
  uses a mixture-of-experts decoder to generate one JSON object per passage group.
  Use greedy decoding with reasoning disabled, seed 42 and four slots on two T4s.
  The 4-bit weights make the model a candidate for a two-GPU run. This is frozen
  inference. A local llama.cpp server hosts the model inside the private kernel.
  No external generation service receives questions. The model sees neither
  reference answers nor IDs. Each response must be a substring or empty.
* For ordinary validation, fit a logistic chooser only on non-tied disagreements
  from val_tune, weighting by absolute change in official score. Fix C at 0.1.
  Features include reader confidence, overlap, length, capitalization, digits
  and question type. Unalignable answers fall back to the span reader.
  Evaluate the chooser against XLM-R on all 1,012 val_report questions.
  This differs from the team's 962-question IDK-only comparison.
* For the paraphrase proxy compare grounded Qwen alone to the team's full Gemma
  prompt on shift_dev_report. Invalid outputs count as blanks. Compare both
  models on the same 100 questions from 20 passages. This small synthetic set
  cannot establish performance on student-written questions.
* Use the organizer's scoring_script.py for EM, F1 and their mean. Resample
  entire passages 10,000 times with seed 42 for paired 95% intervals.
  Tune and report have disjoint IDs and exact passages within each dataset.
  Keep data, prompts with passage text, predictions and models outside Git.

## Baselines and cached prompt check

Recover the validation partitions, synthetic questions and archived Gemma
outputs from [the report branch snapshot](https://github.com/nzafranf/mrc-02/tree/62c5fa2eb211467ddca8fb63bbc63f459b59a03f).
The cached outputs are Zafran's. Aldo's contribution here is the independent
reader, comparison and scoring code. No new Gemma calls were made.

| Set | Questions | System | EM | F1 | Course score |
|---|---:|---|---:|---:|---:|
| val_tune | 991 | XLM-R mean | 76.99 | 84.24 | 80.62 |
| val_report | 1,012 | XLM-R mean | 79.55 | 86.73 | 83.14 |
| shift_dev_tune | 103 | Gemma full | 80.58 | 92.72 | 86.65 |
| shift_dev_tune | 103 | Prompt consensus | 84.47 | 95.44 | 89.95 |
| shift_dev_report | 100 | Gemma full | 78.00 | 93.99 | 86.00 |
| shift_dev_report | 100 | Prompt consensus | 76.00 | 93.97 | 84.98 |

The replay chooses the grounded answer with highest mean pairwise course score
against three cached variants (full, copy, bare), breaking ties in that order.
It gains 3.30 points on tune but loses 1.01 on report (95% interval −4.21 to
+1.68). We keep the full prompt as the reference. No model was retrained.

## Shortening answers when the question supplies part of the wording

On shift_dev_tune, 19 of the 20 exact-match misses had a nonempty prediction.
We checked whether words already present in the question can be removed, such
as the counted noun after a quantity, a category before a proper name, a year
marker or the conjunction introducing a reason. The rules also handle name
appositives and a small set of quantifiers. The result must be a nonempty
substring of the prediction. Blank answers remain blank. This uses no model
fit or additional inference.

Aldo fixed the rules on tune examples before applying them to report predictions
in commit f84fa24. This is exploratory because earlier comparisons have already
used these report partitions. The table uses all questions, including blanks.
Each paired interval compares a shortened variant with its own original answers.

| Report set and archived system | Original | Shortened | EM | F1 | Changed | Better / worse | Difference and 95% interval |
|---|---:|---:|---:|---:|---:|---:|---|
| Paraphrases · full Gemma | 86.00 | 88.17 | 82.00 | 94.33 | 9 | 7 / 2 | +2.17 [−0.19, 4.75] |
| Paraphrases · copy Gemma | 86.52 | 88.15 | 81.00 | 95.31 | 7 | 5 / 2 | +1.63 [−0.64, 4.03] |
| Paraphrases · bare Gemma after grounding | 85.49 | 87.09 | 81.00 | 93.18 | 8 | 6 / 2 | +1.60 [−0.76, 4.02] |
| Official validation · XLM-R mean | 83.14 | 82.89 | 79.15 | 86.63 | 9 | 1 / 5 | −0.25 [−0.57, 0.03] |

The full prompt gains 7.65 points on tune, much larger than the 2.17 on report.
All three Gemma variants use the same passages, so the three gains do not
constitute independent replications. Each interval includes zero. Retain the
XLM-R spans unchanged. Evaluate the rule as a secondary comparison on Qwen's
paraphrase predictions when available. The reference here is experiment 12's
cached full prompt. It predates Zafran's experiment 17 trimming and experiment
18 routing, whose full predictions are unavailable. The observed gain cannot
be added to the team's test score.

## Reproduction

Use the repo environment, the organizer's scorer one directory above the repo,
the report snapshot in Git and experiment 18's cached validation predictions.

~~~sh
e=experiments/20-mrc-transfer
p=.venv/bin/python
$p -B "$e/test_transfer.py"
$p -B "$e/stage.py"
$p -B "$e/evaluate.py"
$p -B "$e/replay.py"
~~~

The two GPU passes have already finished. Restore the private artifacts with
the CLI to reproduce the results without consuming additional GPU time.
Version labels matter because both runs used the same kernel. The seed-level
validation files and logit archives come from experiment 18. Keep the original
course scoring script one directory above the repository.

~~~sh
k=aldofhrzy/pbm-mrc-aldo-transfer20
kaggle kernels output "$k/5" -p "$e/out/v5"
kaggle kernels output "$k/6" -p "$e/out/v6"
$p -B "$e/evaluate.py" "$e"/out/v5/*.jsonl
$p -B "$e/review.py"
for script in review confidence policy crossfit; do
    $p -B "$e/$script.py" "$e"/out/v6/*.jsonl
done
$p -B experiments/global/run.py mrc.make_submission --split-file data/processed/official_val.jsonl --pred "$e/out/review_oof.jsonl" --as-is --out "$e/out/review_validation.csv"
$p -B ../scoring_script.py data/processed/official_val.jsonl "$e/out/review_validation.csv"
~~~

The launch commands used the private validation and review datasets respectively.
Each dataset was created with kaggle datasets create --keep-tabular -p on the
matching build directory. Check the live registry and kernel status before
replication. Version 5 used the script from commit 4a41999, version 6 from 058a9d9.

~~~sh
kaggle kernels push -p "$e/build/kernel-validation" --accelerator NvidiaTeslaT4
# For a separate review run after restoring the first outputs and staging review
kaggle kernels push -p "$e/build/kernel-review" --accelerator NvidiaTeslaT4
~~~

## Execution status

[PR 4](https://github.com/nzafranf/mrc-02/pull/4) merged the reservation into
main at fe4e790 on 20 December 2026 at 19:49 WIB. The [private Kaggle script](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-transfer20)
mounts only the validation dataset. Versions 1–4 were cancelled while queued,
with cancellation confirmed before each retry. Version 5 was pushed at 19:55 WIB
requesting GPU T4 x2 and completed successfully.
The remote script matches the staged SHA-256 digest
3fd1fe9ff374b7a044ae349f14170552cf184c8695fef7e56cce9a83498eceba.
No test data or competition submissions were sent. Nine unit tests passed.
The verified Linux CUDA archive imports GLIBC_2.38. On older hosts the worker
builds the same llama.cpp revision for the installed GPU architecture. Unit tests
cover both selection paths with mocked commands. Kaggle used glibc 2.39 and the prebuilt server with its bundled CUDA libraries.
A local smoke check using Qwen2.5-0.5B with a fictional passage verified that the
pinned llama.cpp build accepted the JSON schema and returned three keyed answers.
Two echoed the questions and failed the span requirement. This checks the interface
only and says nothing about the accuracy or GPU compatibility of the 35B model.

## First GPU pass and candidate review

Version 5 finished on two T4 GPUs in 1,201 seconds including setup. Inference took
794 seconds for 1,040 groups. The local manifest matched every question. Six
generated answers could not be aligned to a literal span, all on official validation.
The selector falls back to the reader for those cases. Standalone Qwen counts
unaligned answers as blanks. All report comparisons below are exploratory.

| Report set | Method | EM | F1 | Course score | Difference and paired 95% interval |
|---|---|---:|---:|---:|---|
| Official, 1,012 | XLM-R | 79.55 | 86.73 | 83.14 | Reference |
| Official | Qwen v5 | 70.75 | 78.41 | 74.58 | −8.55 [−11.29, −5.82] |
| Official | XLM-R or Qwen v5 via logistic selector | 79.64 | 86.87 | 83.26 | +0.12 [−0.97, 1.21] |
| Paraphrases, 100 | Gemma full | 78.00 | 93.99 | 86.00 | Reference |
| Paraphrases | Qwen v5 | 78.00 | 90.54 | 84.27 | −1.73 [−7.97, 4.43] |
| Paraphrases | Qwen v5 with shortening | 78.00 | 90.14 | 84.07 | −0.20 [−1.90, 1.60] vs Qwen v5 |

The logistic model learned from 264 non-tied tune examples and switched 59
official report decisions. Qwen abstained on 101 questions where the reader
answered. In that subset its score was 12.9 against 58.7 for the reader. The
shortening rule for paraphrases improved seven answers on tune but improved
three and harmed three on report. It does not reliably transfer from Gemma.

### Second pass protocol, fixed before downloading version 6

Version 6 uses the same private model, quantization and decoding settings.
It revisits 284 tune and 308 report disagreements on official validation,
plus all 203 synthetic questions. The input has 512 groups, totalling 795
questions. Suggestions are literal nonempty answers sorted alphabetically.
Official questions include the first Qwen output and the best non-null spans
from XLM-R's three seeds and mean. Paraphrases receive only the first Qwen
output. The revised Indonesian instructions include a fictional worked example.
The model can ignore all suggestions. This measures the combined change to
prompt and suggestions. It does not isolate their contributions.

Primary comparisons are the second-pass selector versus the original selector
on official validation and reviewed versus original Qwen on paraphrases.
Additional exploratory comparisons use the following rules.

* **Confidence** uses five passage-grouped folds on val_tune. Choose among
  leaving the reader alone and L2 logistic models with C of 0.01, 0.1 or 1.
  Use the original 19 features, add eight features describing competing
  start/end scores and variation across seeds, or also use five agreement
  features between Qwen passes. Compare each alternative with XLM-R and keep
  the strongest positive margin. Without the review, tune selected the
  original features at C = 1. Its 82.35 tune CV score led to 83.09 on report,
  −0.04 against the reader. Extra complexity showed no clear benefit.
* **Answerability** follows the second pass only if both valid Qwen passes
  agree on whether to answer, disagree with the reader on that decision and
  the absolute reader null margin is below 6. The threshold was informed by
  inspecting only tune disagreements.
* **Paraphrases** choose on shift_dev_tune among the original pass, review,
  preferring a nonempty answer with either pass first, and shortened review.
  Compare the choice with original Qwen and the archived shortened Gemma on
  shift_dev_report. All alternatives use only Aldo's models for predictions.
  Gemma is an offline reference.


## Review results

On 21 December 2026 Kaggle version 6 completed in 871 seconds, of which
444 seconds were inference. All 512 groups and 795 answers matched the
manifest. Seven outputs across the official partitions could not be aligned
to passage text. The standalone comparison retained the previous prediction
for those cases and the selector fell back to XLM-R. All 203 paraphrase
outputs passed grounding.

| Report set | Method | EM | F1 | Score | Paired difference and 95% interval |
|---|---|---:|---:|---:|---|
| Official, 1,012 | Qwen v6 including unchanged agreements | 75.40 | 82.09 | 78.74 | +4.16 [2.87, 5.57] vs Qwen v5 |
| Official | **XLM-R or reviewed Qwen, logistic** | **80.53** | **87.58** | **84.06** | +0.80 [−0.23, 1.99] vs first selector |
| Official | Cross-validated multi-candidate selector | 79.64 | 86.88 | 83.26 | +0.13 [−1.00, 1.27] vs reader |
| Official | Answerability overrides only | 79.84 | 86.88 | 83.36 | +0.23 [−0.43, 0.89] vs reader |
| Paraphrases, 100 | **Reviewed Qwen** | **83.00** | **91.99** | **87.50** | +3.23 [−0.83, 7.42] vs Qwen v5 |
| Paraphrases | Reviewed Qwen with shortening | 81.00 | 91.19 | 86.10 | +1.83 [−2.30, 6.27] vs Qwen v5 |

The revised logistic selector used 196 non-tied tune disagreements and gained
0.92 [−0.46, 2.51] over the reader on val_report. The larger candidate set
and added confidence features did not help. The separate paraphrase rule
selected on tune favored shortening (94.05 vs 92.26), but on report the
prespecified review alone scored higher. Keep the two-pass selector for
official validation and the untrimmed review as a candidate for further
paraphrase testing. Its 87.50 remains below the earlier 88.17 for trimmed
archived Gemma on those 100 synthetic questions.

## Five-fold robustness check

After the report comparison, refit only the fixed C = 0.1 selector inside
each of experiment 18's five grouped folds. Each question is evaluated once,
with its whole passage group excluded from fitting. Both generation passes
are frozen. The grouping removes citations, folds case and whitespace and
compares the first 120 characters, giving 968 groups. Use the same groups
for 10,000 paired bootstrap samples. The official scorer also read back the
exported validation CSV and reproduced 0.8290672189.

| Official validation, 2,003 | EM | F1 | Score | Gain over experiment 18 |
|---|---:|---:|---:|---:|
| Experiment 18, calibrated reader | 78.23 | 85.55 | 81.89 | Reference |
| First-pass selector | 78.88 | 86.34 | 82.61 | +0.72 [−0.06, 1.49] |
| Reviewed selector | 79.13 | 86.68 | 82.91 | +1.02 [0.07, 2.03] |

The reviewed selector changed 150 predictions relative to experiment 18.
83 improved, 53 worsened and 14 tied. Gains by fold were 1.35, 0.12, 0.45,
2.51 and 0.66. The difference between the two selectors was only +0.30
[−0.41, 1.06], so the extra pass has uncertain incremental value. The test
distribution contains more student-written questions and may behave differently.
All values here are validation results. No test inference or competition entry
was made in experiment 20.
