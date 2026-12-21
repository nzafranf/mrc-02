# 14 · llm · naive baseline ablation

**Scope** llm · **Name** naive baseline ablation · **Variants** N, N+G, C, C+G, F-raw, F (PREREG.md) · **Status** done;
no test submission

**Question.** How much of 12's gain comes from the design (copy instruction, reader candidates, grounding) and how
much from the model itself? Same Gemma 4 31B, same per-passage calls, parts removed one at a time. Fixed beforehand in
[PREREG.md](PREREG.md).

**Verdict.**
- **Z1 failed.** On the primary set (shift_dev_report), the full design beats the naive call by +2.99
  [−2.00, 7.87] (EM +4.0, F1 +2.0). The direction is as predicted, but the CI includes 0. Most of 12's +30 over the
  reader comes from the model: the bare naive call already scores 83.0 against the reader's 55.8.
- **Z2 held.** Grounding the naive call's answers adds +2.48 [0.57, 4.85], almost all of it in EM (+4.0): 10% of
  naive answers are not exact passage substrings, and snapping fixes their wording. With the copy instruction, 100%
  of answers are already exact substrings, so grounding does nothing there. It is a safety net, not a source of gain.
- **Z3 (candidates, exploratory).** −0.52 [−5.37, 4.23] on shift_dev_report.
- **Secondary set, human gold (val_new, 96 questions): the design matters.** Full design vs naive is +10.79
  [3.58, 19.09], p 0.001, with the gain in both EM (+11.5) and F1 (+10.1). The reader's candidates add +5.36
  [0.41, 10.94], p 0.03. The naive call abstains on 42% of these (all answerable) questions, against 29% for the full
  design. Caveats: these golds are noisy (step 1 of 15), and on this set every LLM variant scores below the reader
  (57.8), which was trained on the same annotation style.
- **Reading.** On easy, LLM-written questions any prompt works; on harder human questions, giving the LLM the reader's
  candidates and a copy instruction makes it answer more often and more exactly. The honest claim for the report is:
  the model supplies most of the gain; the design adds a smaller gain that is significant on human gold and not on
  shift-dev, and it guarantees the answers are passage spans.

## Pipeline
| Step | Command | Output |
|---|---|---|
| Calls, P-bare and P-copy (~250, reruns fill passages skipped on 503) | `python experiments/14-llm-naive-baseline-ablation/run.py call --workers 6 --rpm 15` | `work/llm_{bare,copy}_<split>.jsonl`; cache gitignored |
| Score | `run.py evaluate` | [analysis/results.md](analysis/results.md) |

## Results (score / EM / F1)
| system | shift_dev_report | val_new (human gold) | shift_dev_tune |
|---|---|---|---|
| R0 reader | 55.77 / 47.00 / 64.55 | 57.75 / 47.92 / 67.58 | 69.95 / 63.11 / 76.79 |
| N naive call | 83.01 / 74.00 / 92.02 | 36.14 / 26.04 / 46.24 | 87.56 / 80.58 / 94.55 |
| N+G | 85.49 / 78.00 / 92.98 | 36.83 / 27.08 / 46.58 | 88.40 / 82.52 / 94.28 |
| C+G (copy, no candidates) | 86.52 / 78.00 / 95.04 | 41.57 / 31.25 / 51.89 | 87.92 / 81.55 / 94.28 |
| F (12 as submitted) | 86.00 / 78.00 / 93.99 | 46.93 / 37.50 / 56.36 | 86.65 / 80.58 / 92.72 |
