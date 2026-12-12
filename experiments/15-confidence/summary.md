# Experiment 15 · Estimating when to answer

## Question and evidence

Can a train-only classifier detect answerability better than a decision learned only from
803 dev questions? The [diagnostic](diagnostics.json) uses the five-reader MBR predictions
from experiment 13. The official validation set has already informed this research question.
The table shows an upper bound assuming perfect selection among the five original proposals,
the existing decision and the empty answer. It does not predict the likely gain.

| Error on validation | Count | F1 points lost | Recoverable points |
|---|---:|---:|---:|
| Answerable question left blank | 137 | 6.84 | 5.58 |
| Partial span | 277 | 6.21 | 3.80 |
| Wrong nonempty span | 108 | 5.39 | 2.79 |
| Answered an impossible question | 58 | 2.90 | 2.90 |

Among the 137 false abstentions, 87 have a full-credit proposal. We isolate the answering
decision and hold both the ranker and the minimum Bayes risk settings fixed.

## Design

[Selective Question Answering under Domain Shift](https://aclanthology.org/2020.acl-main.503/)
motivates calibrating with reader confidence, and
[How Can We Know When Language Models Know?](https://aclanthology.org/2021.tacl-1.57/)
motivates examining probability distributed across alternative answers. Our features
include the softmax entropy of up to 20 normalized proposals, mass on the best three,
margin to the runner-up, and the mass and expected F1 of overlapping spans.
The 34 total features also include positions and lengths, reader agreement, question
typography, missing words and numbers. All features are specific to a single question.

1. In the direct control, add twelve distribution features to the experiment 13 verifier.
2. In the two learned variants, first use only the 6,435 training questions to fit a
   standardized logistic regression or histogram gradient boosted trees. Supply one
   logit per question from the fitted model to the verifier. Only frozen English
   SQuAD2 readers provide features to these classifiers. This avoids using predictions
   on examples that were used to fine-tune IndoBERT.
3. Choose among the direct control, two learned variants and original verifier by
   five-fold passage-grouped dev F1. Keep hyperparameters fixed. Skip validation if
   the original verifier wins. No official test labels are used.

## Commands

Use the files from [experiment 13](../13-span-scoring/summary.md). Kernel
[confidence v1](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-confidence/version/1)
runs the two frozen readers on the training file. The SHA-256 of its script is
4f21f14c73ead19a9bfd9230cda879db8ed1fcfaf77e01c2e6fc159a5814b8b9.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
e=experiments/15-confidence
k=experiments/10-aldo-kaggle
.venv/bin/python -B "$e/diagnose.py"
.venv/bin/python -B "$e/calibrate.py" --distribution-only --dev-only
.venv/bin/python -B "$e/calibrate.py" --distribution-only
.venv/bin/python -B "$k/push.py" confidence
# After completion
kaggle kernels output aldofhrzy/pbm-mrc-aldo-confidence -p "$k/out"
.venv/bin/python -B "$e/calibrate.py" --dev-only
.venv/bin/python -B "$e/calibrate.py"
~~~

## Findings

The [direct control](distribution.json) gave 82.59 grouped dev F1 versus the reproduced
82.72 for the experiment 13 gate. It did not proceed to validation.

## Boundary ranking ablation

The [training-only boundary model](boundaries.py) tests whether annotated span edges form
predictable patterns. For every annotated answer, perturb one endpoint toward four nearby
word or punctuation boundaries. Reject aliases and answers that normalize to empty. Each
question contributes equal total positive and negative weight. The logistic model with
C = 0.5 uses the characters and words at both edges, token shapes, punctuation balance,
length and question-type interactions. Its training data contain 3,662 positive spans
and 24,777 shifted negatives.

Append this model's logit to the pairwise ranker. The second variant adds position, overlap
between adjacent context and the question, and flags for edges inside a word. The gate and
MBR parameters remain fixed. Grouped dev F1 was 82.72 for the reference, 83.01 for the
learned boundary score and 82.97 with additional context. The selected boundary model reached
[78.68 validation F1](boundaries.json), 70.99 EM and 74.84 mean. Nineteen answers improved and
21 regressed relative to experiment 13, giving +0.02 points with a 95% passage bootstrap
interval from −0.32 to +0.36. Its [repository F1](comparison_boundaries.json) was 78.46.
The small observed gain does not establish an improvement over the simpler reference.

~~~sh
.venv/bin/python -B "$e/boundaries.py" --dev-only
.venv/bin/python -B "$e/boundaries.py"
.venv/bin/python -B experiments/13-span-scoring/compare.py --selected "$e/out/boundaries_official_val.jsonl"
mv experiments/13-span-scoring/comparison_boundaries.json "$e/"
~~~

## Local test inference for the boundary ablation

Start after both experiment 13 test exports have passed validation. The three variants
preserve the same 861 blank answers across 1,935 test questions. Grounding and format checks
passed for all three. The official test labels are unavailable and no score is inferred.

~~~sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
e=experiments/15-confidence
o=experiments/global/submissions/official_test/aldo
.venv/bin/python -B "$e/boundaries.py" --test
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file ../test.jsonl --pred "$e/out/boundaries_test.jsonl" --as-is --zip --out "$o/indobert_xlmr_edges.csv"
.venv/bin/python -B experiments/10-aldo-kaggle/check_submission.py "$o/indobert_xlmr_edges.zip"
~~~

## Confidence classifier results

The [completed comparison](calibration.json) selected gradient boosted trees at
83.06 grouped dev F1, ahead of the linear model (82.73), baseline (82.72) and direct
distribution features (82.59). Validation F1 reached 78.79 and EM 71.09. Thirteen answers
improved and ten worsened over experiment 13 MBR. The paired delta was +0.14 points
(95% CI −0.29 to +0.59). This small change did not establish a benefit. The six-reader
transfer system was stronger overall, so we did not export a test file for this ablation.
