# Experiment 26 · Ranking every available answer

Aldo, 22 December 2026, aldo/26-candidate-reranker

## Plan fixed before evaluating

Experiment 25 found 21 new exact matches. Even with the answer key,
picking between its standalone answer and the final prediction of 23
reached only 88.64. Consider every option from 25's coverage check,
including a blank answer. The upper bound of 92.5438 uses reference
labels and measures candidate coverage only.

Reuse the private validation outputs of 18, 20, 21, 22, 23 and 25.
Coalesce answers with identical organizer normalization, retaining the
reader's literal spelling first. Include the three XLM-R seeds and mean,
Qwen, both Gemma reviews when available, the retrieved answer and
abstention. Experiment 24's alternative fine-tuned reader is outside
the frozen pool. No new LLM inference is needed. The 2,003 questions
have between two and seven options. The distribution by option count
is 1,018 / 627 / 257 / 93 / 6 / 2.

Represent each answer with 77 numerical features. Use reader logits and
support across seeds, source agreement, token overlap, typography,
question words, and Gemma's two-order judgments from 23. Missing model
outputs are marked separately from blank answers. Candidate features
use frozen model outputs. Neither the gold scores nor the fitted
decisions from earlier cross-validation enter the feature matrix.

Train on private Kaggle CPU with internet disabled. The small feature
matrix fits in memory. Only arrays of numbers, integer passage and
fold assignments and the per-candidate course targets are uploaded.
Question IDs, passages, questions, candidate strings and mappings stay
local. The test split and its predictions play no role.

## Scoring protocol

Use the same five folds as experiment 23 across 968 passage groups.
For each fold fit on the other four. Compare candidates only within
the same question. The target is the official mean of exact match
and token F1, maximizing each metric across accepted aliases. Skip
tied pairs. Include both orders with opposite labels. Weight by the
absolute target difference divided by the number of non-tied pairs
for that question. Normalize weights to mean one in training.

The primary model is a histogram gradient boosting classifier on
feature differences. Use 120 iterations, learning rate 0.055, nine
leaves, at least 25 samples per leaf, L2 of 3, feature fraction 0.75,
no early stopping and seeds 13, 42, 87. Average the forward probability
and the complement of the reverse probability, then average over
rivals and seeds. Choose the highest score, breaking ties by candidate
order. The model can select a blank even if every reader gave a span.

Controls are a standardized pairwise logistic model (C = 0.05) and a
boosted regression model predicting expected course score directly,
with equal total weight per question. Report the individual seeds,
seed mean and sample standard deviation separately from each ensemble.
Retain all variants. Compare with experiment 23's 84.1766 from the
same held-out folds using 10,000 paired passage bootstrap samples
with seed 42. Repeated use of official validation makes this exploratory.
No test inference for 26 and no competition submission.

## Commands

Use the previous experiments' ignored caches, including the verified
version 1 retrieval responses and the experiment 23 choice responses.
From the repository root, stage and check the private inputs.

~~~sh
d=experiments/26-candidate-reranker
p=.venv/bin/python
k=aldofhrzy/pbm-mrc-aldo-rerank26
"$p" -B "$d/stage26.py"
"$p" -B -m unittest discover -s "$d"
~~~

The original launch uses `kaggle datasets create --keep-tabular -p "$d/build/data"`
and `kaggle kernels push -p "$d/build/kernel"`. Reuse the existing run for
analysis. Once the job completes, run the following checks locally.

~~~sh
kaggle kernels status "$k/1"
kaggle kernels output "$k/1" -p "$d/out/v1" --file-pattern '.*\.json$' -q
"$p" -B "$d/assess26.py" v1
"$p" -B experiments/global/run.py mrc.make_submission \
  --split-file data/processed/official_val.jsonl --pred "$d/out/v1/pair_oof.jsonl" \
  --as-is --out "$d/out/v1/pair_validation.csv"
"$p" -B ../scoring_script.py data/processed/official_val.jsonl "$d/out/v1/pair_validation.csv"
~~~

The last two commands format and score a local validation CSV. Model
scores and raw predictions are kept in the ignored output directory
pending verification.
