# Experiment 22 · Dense Gemma for candidate review

Aldo • aldo/22-dense-review • 21 December 2026

## Decision rule fixed before scoring

Compare the frozen [Gemma 4 31B Q4_K_M](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/c1ac76e99d5513b141e8adde7288b85c3f9c32ec)
with [experiment 21](../21-gemma-review/summary.md), which used the sparse
Gemma 4 26B A4B at Q5. The dense decoder uses more parameters per token
and could make better judgments on ambiguous proposals. Quantization
differs, so the comparison cannot isolate architecture. Both are private
GPU runs of open weights. No external completion API is used.

Hold the input packets, llama.cpp version, prompt, greedy seed 42, Qwen
first pass, XLM-R suggestions from 13/42/87 and logistic selector constant.
Each reviewer sees 795 questions in 512 groups. Of these, 592 are
disagreements on official validation and 203 are synthetic paraphrases.
Use the existing reader on all 1,411 agreements in official validation.
For synthetic questions the only hint is the first Qwen answer.

The primary comparison is the five-fold official score across all 2,003
questions, using identical held-out groups and a fixed C = 0.1 selector.
Reject the run if the baseline does not reproduce every experiment 21
prediction and fold. Use 10,000 paired bootstrap draws over passage groups.
Compare the two official selectors and the pairwise ranker on the original
val_tune and val_report split as secondary diagnostics. Exclude invalid
candidates. The pairwise model uses experiment 21's features and schedule,
substituting the two Gemma outputs for the two reviewer slots.

A second fixed alternative retains the sparse reviewer's proposal unless it
was invalid or blank and the dense reviewer produced a literal nonempty span.
Refit the original logistic chooser on those alternatives within each fold.
This checks whether extra coverage helps when the first reviewer abstains.
On synthetic questions compare the dense answer with the sparse answer and
evaluate the same nonempty fallback. If a response cannot be grounded, fall
back to Qwen for this synthetic comparison. All results are exploratory.

An additional exploratory ranker retains the same group splits, loss and C.
On disagreements it also considers the first Qwen span and XLM-R's best
nonempty span before abstention. It adds Qwen agreement, support across
three XLM-R seeds, token overlap, unbalanced quotes and parentheses, and
trailing punctuation. Agreement cases still use the original reader.

## Results and recommendation

Use **fill** as the next candidate. Ask Gemma 26B to review XLM-R and
Qwen disagreements. If Gemma 26B abstains or fails the literal span check,
use a grounded nonempty 31B answer when available. The logistic selector
can still retain XLM-R, including its empty answer. Both Gemma checkpoints
are frozen. The only new fitting is the selector inside each training fold.

[Private Kaggle version 1](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-dense22)
completed on two T4 GPUs on 21 December. It processed all 512 groups in
1,798 seconds of inference. Four dense proposals failed span checks, all
in official validation. All 1,411 first-pass agreements kept the reader.
The baseline replay matched all 2,003 predictions and fold assignments.

| Five grouped folds | EM | Token F1 | Mean | Difference vs 21 and paired 95% interval |
|---|---:|---:|---:|---|
| 21 sparse | 80.03 | 87.13 | 83.58 | Reference |
| Dense alone | 80.08 | 87.35 | 83.72 | +0.13 [−0.46, 0.75] |
| Pairwise | 79.73 | 86.98 | 83.35 | −0.23 [−0.95, 0.48] |
| Fill | 80.28 | 87.63 | **83.95** | +0.37 [−0.09, 0.85] |
| Pairwise with seed support | 79.98 | 87.21 | 83.59 | +0.01 [−0.74, 0.76] |

Of 152 blank or invalid sparse suggestions, 54 gained a nonempty proposal.
After refitting the chooser, 40 predictions changed. Of those, 23 improved,
13 got worse and 4 tied. Fold differences were +0.47, +0.44, −0.27, +0.15
and +1.09 points. The interval includes zero and repeated experiments have
used these validation labels. The higher score may not transfer to test.

On the original 1,012-question val_report split, fill scored 84.94 vs 84.10
for experiment 21. Seed support scored 85.04 here but added only 0.01 on
the full grouped evaluation, so we prefer fill. On the separate 100 synthetic
report questions, fill matched 21 at 92.69. Dense alone scored 91.81.
No synthetic answers changed with fill across tune and report.

The full run used 471 official groups and 41 synthetic groups. Replaying
only complete groups containing blank or invalid sparse proposals needed
136 official groups (190 questions) and 28 synthetic groups (139 questions).
This matched every full-run proposal and final held-out prediction. It is a
replay of saved outputs. Timing gains and fresh inference have not been
verified for this shortcut. Keep neighboring questions in their original
order to avoid changing the prompt.

## Reproduction

Follow [experiment 21](../21-gemma-review/summary.md) through compare.py
to restore the private outputs and the reference folds. From the repo root
use the original course scoring_script.py in the parent directory.

~~~sh
p=.venv/bin/python
d=experiments/22-dense-review
$p -B "$d/test_assess22.py"
$p -B "$d/stage22.py"
kaggle kernels output aldofhrzy/pbm-mrc-aldo-dense22/1 -p "$d/out/v1"
$p -B "$d/assess22.py"
cmp "$d/out/scores.json" "$d/scores.json"
$p -B "$d/cascade.py"
$p -B experiments/global/run.py mrc.make_submission --split-file data/processed/official_val.jsonl --pred "$d/out/fill_oof.jsonl" --as-is --out "$d/out/fill_validation.csv"
$p -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/fill_validation.csv"
~~~

The standalone course scorer returned 0.8395448579455018. The private job
was launched with `kaggle kernels push -p "$d/build/review" --accelerator NvidiaTeslaT4`.
Reserve a run before repeating it. The source hash for the staged run.py
was dd2733a17dfb3fcecf28b65d7a3d299f228edf61ca97b29d3df541099d53e7bf.
The [aggregate results](scores.json) exclude all questions and predictions.
No test inference or competition submission was performed.

## Private test inference

After the validation comparison, the owner authorized a separate private
inference run on 21 December 2026. The three private Kaggle jobs used the
same frozen checkpoints, prompts, and seed as the validation runs. Only
passages, questions and literal candidate spans were staged. Question IDs,
the segment map, the trained selector and the archive stayed local.

1. Run Qwen on every question. Use the team's existing passage classification
   from the report branch at 62c5fa2 to distinguish IDK from new passages.
2. For the 838 IDK questions, retain XLM-R on normalized agreements. Review
   the 262 disagreements with Gemma 26B using Qwen and reader suggestions.
   For the 1,097 questions on new passages, use the paraphrase protocol with
   only Qwen suggestions and review every question.
3. Keep the original group intact whenever Gemma 26B abstains or its answer
   cannot be aligned. Gemma 31B processed 246 of 1,114 groups. Use its
   grounded nonempty outputs only for missing proposals.
4. Fit the fixed selector on official validation only, then apply it to IDK.
   For new passages, use the reviewed answer, retaining empty answers and
   falling back to Qwen for invalid spans.

The organizer's parser and the local ZIP check verified 1,935 unique IDs in
the original order and literal or empty answers. The archive stays outside
Git. The 83.95 score covers the original grouped validation protocol.
The combined routing policy has no measured test score. Nothing was
submitted to the competition.
