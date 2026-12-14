# 11 · ens · seed segment threshold

**Scope** ens · **Name** seed segment threshold · **Variants** S87, S87+seg, ENS, ENS+seg · **Status** done
(2026-12-13, CPU, no inference)

**Differentiating point.** Two fixes for the problems 10 found, neither needs training: average the three XLM-R
seeds over their top-20 candidate spans (ENS), and give questions on passages outside IDK-MRC their own no-answer
threshold, chosen on shift_dev_tune (+seg). Fixed beforehand in [PREREG.md](PREREG.md).

**Verdict.** ENS+seg is the best system: 81.5 on val_report (+0.9 over seed 87, CI [-0.1, 1.9]) and 55.8 on
shift_dev_report (+16.1, CI [8.9, 23.4]); test proxy 67.4 against 58.0. Almost all of the shift-dev gain is the
threshold (+10.4 on top of ENS, CI [3.8, 16.9]); ENS alone helps less there and not significantly (+5.7). H1, H2 and
H3 held. ENS+seg is the first test submission.

## Pipeline
| Step | Command | Output |
|---|---|---|
| Inputs | 09 `runs/xlmr_large/seed*/preds_{val_tune,val_report,official_test}.jsonl`, 10 `kaggle/out/runs/xlmr_large/seed*/preds_shift_dev_*.jsonl` | local |
| Run | `python experiments/11-ens-seed-segment-threshold/run.py` | [analysis/results.md](analysis/results.md), `runs/<system>/preds_official_test.jsonl` (gitignored) |
| Test file | `python experiments/global/run.py mrc.make_submission --name 11_ens_seg --split-file data/processed/official_test.jsonl --pred experiments/11-ens-seed-segment-threshold/runs/ENS_seg/preds_official_test.jsonl --as-is` | `experiments/global/submissions/official_test/11_ens_seg/` |

## Results
| system | val_report | shift_dev_report | proxy | test unanswered, idk / new |
|---|---|---|---|---|
| S87 | 80.64 | 39.66 | 57.99 | 33.3% / 64.2% |
| S87+seg | 80.92 | 50.18 | 63.95 | 33.3% / 31.8% |
| ENS | 81.23 | 45.40 | 61.51 | 34.6% / 65.5% |
| **ENS+seg** | **81.53** | **55.77** | **67.39** | 34.6% / 37.5% |

The new-segment threshold lands at the top of the range for both sources (ENS: 0.999 on a -1 to 1 scale): on
shift-dev the best rule is to abstain only when every seed is nearly certain there is no answer. val_report gains a
little too, from its 50 answerable questions on non-IDK passages.

## Reading
- The new threshold leaves 20% of shift_dev_report unanswered, close to its true 16%, but 37.5% of the test's new
  questions: on those the reader is confidently negative far more often than on shift-dev. Either the student
  questions really contain more unanswerable items than the brief's floor implies, or they are harder for the reader
  than shift-dev in a way the threshold cannot fix. The test score of this submission is the check.
- Seed averaging mainly removes luck: on shift_dev_report single seeds range 39.7 to 49.5 and ENS sits at 45.4,
  without having to pick a seed. Whether a single seed with its own segment threshold matches ENS+seg was not
  pre-registered and is not claimed.
