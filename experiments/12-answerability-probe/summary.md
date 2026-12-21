# Experiment 12 · When to answer and which span to return

## 1. Motivation

[Experiment 11](../11-f1-verifier/summary.md) reached 73.93 F1 with three IndoBERT readers and
a frozen English SQuAD2 XLM-R-base reader. Of 2,003 validation questions, 188 answerable questions
received a blank and 165 received a nonempty span with zero overlap. The first error group costs
9.39 F1 points. Changing the abstention decision alone cannot recover the full loss because some
questions lack a good proposal. Repeated analysis of this validation set makes the results exploratory.

## 2. Method

- [Probe plan](plan.md) and [Krause et al.](https://aclanthology.org/2026.wmt-main.129/).
  Compare a training-only word and character TF-IDF classifier to first-token hidden states from the
  frozen reader. Only the training data supply probe labels. All 3,608 answerable training questions
  have at least one aligned window among 6,584 training windows.
- [Answer Span Correction](https://aclanthology.org/2020.findings-emnlp.226/) motivated separating
  the span decision from abstention. Our ranker can only select existing reader spans.
  It uses a linear version of the [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)
  pairwise logistic objective. For every pair of nonempty spans with unequal reference F1, orient the
  feature difference toward the better span. Fit both orientations with opposite labels, weighting
  by the absolute F1 gap and giving every informative question total weight one. This yielded 235
  informative questions out of 803. A standardizer and the ranker are fit inside each passage fold.
- The reader features are those of experiment 11. The style variant adds capitalization, digits, terminal
  punctuation, bracket and quote balance, average word length, common leading function words, and
  interactions of digits and capitals with question type. Only differences between candidates affect rank.
  The gate remains experiment 11 with C = 0.1. Select a ranker by five-fold grouped dev token F1.
- The [separate utility model](utility.json) estimates the probability of an answer and the expected
  token F1 conditional on an answer. It predicts a span only when the product exceeds the estimated
  probability of no answer. Its best dev F1 was 78.27. The original gate plus ranker won at 78.32,
  so the utility alternative was dropped before validation.

## 3. Reproduce

Start from the four reader outputs of [experiment 11](../11-f1-verifier/summary.md). All paths are
relative to the repository root. The private kernel extracts features only on train, dev and validation.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
e=experiments/12-answerability-probe
k=experiments/10-aldo-kaggle
o=experiments/global/submissions/official_test/aldo
.venv/bin/python -B "$e/probe.py" --lexical-only
.venv/bin/python -B "$e/rank.py" --dev-only
.venv/bin/python -B "$e/rank.py"
.venv/bin/python -B "$e/utility.py"
.venv/bin/python -B "$e/rank.py" --test
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file ../test.jsonl \
  --pred "$e/out/rank_test.jsonl" --as-is --zip --out "$o/indobert_xlmr_rank.csv"
.venv/bin/python -B "$k/check_submission.py" "$o/indobert_xlmr_rank.zip"
uv run --no-sync --with protobuf python -B "$e/probe_features.py" --check-only
.venv/bin/python -B "$k/push.py" probe
# Retrieve completed private kernel v1
kaggle kernels output aldofhrzy/pbm-mrc-aldo-probe -p "$k/out"
.venv/bin/python -B "$e/probe.py" --dev-only
.venv/bin/python -B "$e/probe.py"
~~~

## 4. Results

| Variant | Dev grouped F1 | Validation F1 | False blanks | Wrong nonempty spans on answerable questions |
|---|---:|---:|---:|---:|
| Experiment 11 | 77.70 | 73.93 | 188 | 165 |
| [Question-only feature](lexical.json) | 77.88 | 73.49 | 221 | 142 |
| Pairwise, reader features | 77.85 | — | — | — |
| [Pairwise, reader and style features](rank.json) | **78.32** | **74.23** | 188 | 148 |

The lexical probe has dev AUC 0.8945 but adds 33 false abstentions on validation. The pairwise
model selects C = 0.1. It changes 172 strings, with higher F1 on 79 and lower F1 on 61.
The gain is 0.30 points, with a paired 5,000-draw passage bootstrap interval of [−0.36, +0.99].
The validation difference bundles ranking and style. The isolated style comparison is on dev only.
The selected ranker reaches 66.70 EM, 70.47 mean, 63.95 HasAns F1 and 92.51 NoAns accuracy.

| Validation question | Previous answer | New answer | Interpretation |
|---|---|---|---|
| Apa itu pura? | Pura Besakih | istilah untuk tempat ibadah agama Hindu di Indonesia | Recovers the definition instead of an instance. |
| Siapakah pendiri Al-Jami' al-Aqsha? | bangunan berkubah abu-abu | Umar bin Khaththab | Recovers the person named in the reference. |
| berapakah jumlah ayat di dalam Bible? | 31.171 | 23.214 | Loses the correct total. Both spans have the same numeric form. |
| Apa maksud kata shogun? | jenderal | istilah bahasa Jepang yang berarti jenderal | Keeps the gold word but loses precision. |

All 1,935 local test outputs passed ID, order, archive and literal-context checks. There are
1,224 blanks, as for experiment 11. No test score is known. Nothing was submitted.

## 5. Hidden-state probe outcome

Private [feature extraction v1](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-probe/version/1)
completed on 13 December. Script SHA-256 was
17eed1043e14c271f51c6128e7a6f2d0039b04e8e324d0e6f79615dfacc83544.
The local evaluator checked the pinned revision, ordered IDs, complete window coverage and
feature dimensions before fitting. [Metrics](metrics.json) compare signals added to the
four-reader verifier, before the separate pairwise ranking experiment.

| Additional signal | Dev probe AUC | Grouped dev F1 | Validation F1 | False abstentions |
|---|---:|---:|---:|---:|
| None | — | 77.70 | **73.93** | 188 |
| Question only | 0.8945 | 77.88 | 73.49 | 221 |
| Layer 7 | 0.8630 | 77.60 | 73.20 | 232 |
| Layer 12 | **0.9425** | **78.07** | 73.20 | 225 |
| Both layers | — | 77.87 | 73.19 | 229 |

Layer 12 won the dev comparison, yet relative to the baseline it produced 37 more false
abstentions with the same 54 false answers. Its validation change was −0.73 F1 points
(95% paired interval −1.53 to +0.04). The AUC measures ranking of answerability on dev.
It does not show that the fixed answering threshold transfers to another distribution.
We did not generate a separate local test archive for the probe.
