# 13 · llm · idk route boundary

**Scope** llm · **Name** idk route boundary · **Variants** Part A: B0, B-snap(r), B-rules, B-snap(r)+B-rules;
Part B: I0, I-all, I-unc(t) · **Status** done; no test submission (planned #3 and #4 withheld, see Verdict)

**Question.** On #2 (12_router), EM trails F1 by about 10 points. Can a deterministic, non-LLM module fix the LLM's
answer boundaries (Part A)? And should questions on IDK-MRC passages also go to the LLM (Part B)? Fixed beforehand
in [PREREG.md](PREREG.md). Both parts are selected on val_tune and reported on val_report (human IDK-MRC questions).
For this, Gemma answered every val question (2003 questions, ~970 calls, same prompt and grounding as 12).

**Verdict.**
- **M1 held in-distribution.** The selected module, B-snap(0.6)+B-rules (snap the LLM answer to the most likely
  reader top-20 span with F1 ≥ 0.6, then strip a leading "tahun", "luas" or "di"), lifts the LLM's non-empty answers
  on val_report from 70.12 to 75.05 (+4.93, 95% CI [2.46, 7.30]; EM +7.40).
- **It reverses on new-segment questions.** A post-hoc check, not pre-registered, applied the same module to the
  LLM's shift-dev answers. It lowers them: shift_dev_tune 85.84 → 81.42, shift_dev_report 83.33 → 78.31 (EM −7.1).
  Snapping alone causes the drop. The rules alone are neutral to slightly positive (+1.5 on tune, 0 on report).
- **Mechanism.** Snapping treats the reader as the authority on boundaries. On IDK-MRC questions the reader is
  better than the LLM (~80 vs 70 on these answers), so snapping helps. On student-style questions the LLM is far
  better (86 vs 56 on shift-dev), so snapping drags good LLM spans toward worse reader spans. On the test the module
  changes 258 of the 1097 new-segment answers (24%, as on shift-dev's 21%), all on the segment where it hurts. #3 was
  therefore not submitted. Its only effect would be on the new segment, where the expected change is about −2 points
  overall.
- **Part B: M2 held, M3 failed.** Sending IDK-MRC questions to the LLM does not help. I-all is below I0 on val_report
  (81.14 vs 82.60): Gemma abstains less well (no-answer accuracy 90.9 vs 95.6). The selected I-unc(0.9) gives −0.74
  [−2.61, 1.08]. Per the pre-registration, #4 was not built and the test's IDK-MRC questions were not sent.
- **Reading.** The test's EM–F1 gap sits on the new segment, and the only boundary evidence we have there
  (shift-dev) says the LLM's spans are already closer than the reader's. Closing the gap would need student-style
  human gold to learn the annotators' boundary conventions. We do not have that and must not use test gold. The
  remaining gap is reported as a limit, not tuned further.

## Pipeline
| Step | Command | Output |
|---|---|---|
| LLM on all val questions | `python experiments/12-llm-router-new-segment/router.py call --split val_report val_tune --workers 6 --rpm 15` (rerun once to fill passages skipped on persistent 503) | `experiments/12-llm-router-new-segment/work/llm_val_*.jsonl` |
| Select and report | `python experiments/13-llm-idk-route-boundary/run.py evaluate` | [analysis/results.md](analysis/results.md), `work/selected.json` |
| Test file (built, not submitted) | `run.py test-file --with-idk-routing no`, then `mrc.make_submission --name 13_boundary --as-is` | `runs/boundary/` (gitignored), `experiments/global/submissions/official_test/13_boundary/` |

## Results (val; full grid in analysis/results.md)
Part A, LLM non-empty answers only (score / EM / F1):

| module | val_tune | val_report | shift_dev_tune (post hoc) | shift_dev_report (post hoc) |
|---|---|---|---|---|
| B0 | 67.56 / 57.56 / 77.56 | 70.12 / 60.47 / 79.77 | 85.84 / 78.89 / 92.78 | 83.33 / 73.81 / 92.85 |
| B-snap(0.6) | 73.00 / 65.85 / 80.16 | 74.84 / 67.56 / 82.12 | 82.16 / 73.33 / 90.99 | 78.31 / 66.67 / 89.95 |
| B-rules (selected's 3 rules) | | | 87.32 / 81.11 / 93.52 | 83.33 / 73.81 / 92.85 |
| **B-snap(0.6)+B-rules (selected)** | 73.43 / 66.50 / 80.35 | 75.05 / 67.87 / 82.23 | 81.42 / 72.22 / 90.62 | 78.31 / 66.67 / 89.95 |

Part B, idk-segment questions, val_report: I0 82.60, I-all 81.14, I-unc(0.9) (selected) 81.86.

Whole val_report: #2 80.80, #3 80.90, #4 80.20. Val holds only 96 new-segment questions, so #3 barely moves it.

## Caveats
- shift-dev gold is Sonnet-written and may share the LLM's boundary habits, which flatters B0 there. The direction of
  the reversal (the reader is the worse boundary authority on student-style questions) also follows from the #1/#2
  test scores, so we do not rely on shift-dev alone.
- The transfer check was run after selection and is labeled post hoc. It was used only to withhold a submission,
  never to pick a new variant.
