# 16 · llm · typology route

**Scope** llm · **Name** typology route · **Variants** I0, T-who, T-sel · **Status** done; no test submission
(pre-registered rule not met)

**Question.** 15 (val_tune, exploratory) found that Gemma beats the reader on IDK-MRC "who" questions and loses on
"when" questions, so routing every question (13, M3) cancels out. Does routing by question type help on held-out
questions? Fixed beforehand in [PREREG.md](PREREG.md); val_report was scored once, no API calls.

**Verdict.**
- **Y1 failed, narrowly.** On val_report's 151 "who" questions, Gemma beats the reader by +4.72 [−0.12, 9.79],
  p 0.057. The direction replicates val_tune's +7.24, but the CI touches 0.
- **Y2 held** (point estimate): T-who lifts all 962 IDK-MRC questions by +0.74 [−0.03, 1.56], p 0.06.
- **Y3 held.** Adding "what" questions (T-sel) is not better: +0.29 [−1.32, 1.95].
- **Submission rule not met (it needed Y1), so nothing was submitted** and no test calls were made. The expected test
  gain (about +0.5) would have been below the test's noise bound (0.64) in any case.
- **The robust finding is the other direction.** Gemma's losses replicate strongly on held-out questions:
  - "when": −14.66 [−20.35, −9.24] (val_tune −13.12);
  - "num": −9.19 [−15.08, −3.82] (val_tune −5.79);
  - "how": negative on both halves, though the samples are small.

  The span reader is the better model for dates, numbers and manner questions on IDK-MRC-style annotation. Gemma's
  edge on entity questions ("who") is consistent but small. This is the typology result for the report: which model
  is better depends on the question type, and the depth of the gap does too.

## Pipeline
| Step | Command | Output |
|---|---|---|
| Score on val (no API) | `python experiments/16-llm-typology-route/run.py evaluate` | [analysis/results.md](analysis/results.md), `work/selected.json` |
| Test calls and file (only if the rule passes) | `run.py call`, `run.py test-file` | not run |

## Results (val_report, IDK-MRC-segment questions, score / EM / F1)
| system | score / EM / F1 |
|---|---|
| I0 (#2) | 82.60 / 79.21 / 85.98 |
| T-who | 83.34 / 79.73 / 86.95 |
| T-sel (what, who) | 83.63 / 79.63 / 87.63 |

## Note
Pooling val_tune and val_report would likely make the "who" gain significant. That pooling was not pre-registered
and is not used for any decision. It is mentioned only so the report does not overstate the null.
