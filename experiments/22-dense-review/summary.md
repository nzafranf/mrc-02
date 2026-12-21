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
