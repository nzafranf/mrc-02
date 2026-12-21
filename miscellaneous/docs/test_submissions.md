# Test-phase submissions (Codabench, until 2026-12-24 12:00 WIB)

Budget: 5 per day, 50 in total; we plan to use about 12 to 15. Each submission is one pre-registered system, chosen
on val_tune / shift_dev_tune and reported on val_report / shift_dev_report before it is sent. The files themselves
stay local (`experiments/global/submissions/official_test/<name>/`, gitignored).

| # | date | name | system | proxy (internal) | test score | EM | F1 |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-13 | 11_ens_seg | XLM-R 3-seed ensemble, segment thresholds (11) | 67.39 | 57.04 | 52.71 | 61.36 |
| 2 | 2026-12-13 | 12_router | 11 + Gemma 4 31B answers all 1097 new-segment questions (12, R-all) | 86.0 on shift_dev_report | 81.32 | 76.49 | 86.15 |
| 3 | 2026-12-19 | 17_trim | 12 + trim of Gemma answers to the gold span convention (17, S) | +6.94 on val_report IDK-MRC Gemma answers | 81.55 | 76.85 | 86.26 |
| 4 | 2026-12-19 | 18_route | 17 + logistic chooser between the reader and trimmed Gemma on the IDK-MRC segment (18, A) | +1.66 on val_report IDK-MRC | 82.17 | 77.16 | 87.18 |

## Reading the scores
Each score covers all 1935 test questions (no private part). Two of our submissions that answer k questions
differently have a score difference whose standard error is at most 100 x sqrt(k) / 1935 points (per-question scores
lie in [0, 1]), so differences are judged against that bound.

**#1 11_ens_seg: 57.04.** The internal proxy (67.39) was 10.4 points too high. If the 838 IDK-MRC questions score
as on val_report's IDK part (78 to 83), the 1097 new questions score about (1935 x 57.04 - 838 x [78, 83]) / 1097 =
37 to 41, against 55.8 on shift_dev_report: shift-dev overestimates the reader on student questions by about 15 to
19 points, matching the abstention gap (37.5% of new test questions unanswered vs 20% on shift-dev).

**#2 12_router vs #1.** Same answers on all 838 IDK-MRC questions; different on 701 of the 1097 new ones, so the
standard error of the difference is at most 1.37 points. Unanswered: 15.5% of new questions (11: 37.5%).
Result: 81.32, +24.28 over #1 (about 18 times the 1.37 bound). Since the IDK-MRC answers are identical, the gain
is entirely on the new questions: +24.28 x 1935 / 1097 = +42.8 points there, from about 37 to 41 up to about 80 to
84. shift-dev underestimated the router's gain (+30.2) as it overestimated the reader: the student questions are
hard for the span reader and not for the LLM. The IDK-MRC part (78 to 83 by the val_report estimate) is now the
weaker segment.

**13 (withheld, not a submission).** The boundary module (13, M1 held on val_report: +4.93 on LLM answers) would
change 258 new-segment answers vs #2 (bound 0.83). A post-hoc shift-dev check showed it lowers the LLM's answers
there by about 4 to 5 points (snapping to reader spans helps only where the reader is the better model), so it was
not sent. The IDK-MRC routing (#4) failed M3 and was not built. See experiments/13-llm-idk-route-boundary/summary.md.

**#3 17_trim vs #2.** #2 with 17's trim S (containment snap C(0.5) + cite, paren, lead
rules) on non-empty Gemma answers of new-segment questions; IDK-MRC answers unchanged. All pre-registered
expectations held on val_report (E1 +6.94 [4.64, 9.31] on the clean IDK-MRC part). Changes 56 test answers (bound
0.39). Expected from val's gain per changed answer (0.32 to 0.56): about +0.9 to +1.6. See
experiments/17-answer-trim-student-convention/summary.md.
Result: 81.55, +0.23 over #2 (EM +0.36, F1 +0.11), below the 0.39 bound and below the expected +0.9 to +1.6: about
+0.08 per changed answer against 0.32 to 0.56 on val. The direction matches val and the gain is in EM, but the
test cannot confirm it; the student convention on the test's new segment may differ from IDK-MRC's, or the 56 changed
answers include losses that val did not predict.

**#4 18_route vs #3.** #3 with 18's logistic chooser between the reader and 17-trimmed
Gemma on the IDK-MRC segment (new-segment answers unchanged). val_report IDK-MRC: +1.66 [0.16, 3.18] (F1 held; F2,
Gemma not worse on "when", failed). Changes 99 test answers vs #3 (bound 0.51). Expected +0.7 to +1.0. See
experiments/18-idk-route-trimmed-llm/summary.md.
Result: 82.17, +0.62 over #3 (EM +0.31, F1 +0.92), above the 0.51 bound and inside the expected +0.7 to +1.0 range's
lower end: about +0.12 per changed answer (val: about 0.2). Unlike 17, the val estimate transferred, as expected for
the IDK-MRC segment (same source as val). Since the IDK-MRC part changed by +0.62 x 1935 / 838 = +1.43, close to
val_report's +1.66.

**19 (not submitted).** The span refiner (XLM-R large trained to cut widened gold spans back) failed its rule:
val_report IDK-MRC +0.14 [−0.90, 1.22], student questions −6.44 on 4 changes. Where it differs from 17's trim it
mostly restores articles and head nouns, which the gold keeps or drops inconsistently. See
experiments/19-span-refiner/summary.md.
