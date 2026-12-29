# Post-gold findings and report backlog

As of 2026-12-28 (Part II, sections 10–13: 2026-12-29, not yet in the report). Analysis only: no training, no API calls, and no tuning on test gold.
Test passages are split by our pre-gold segmenter ("idk" = IDK-MRC passage, "new" = student passage).

## Summary

- **Data construction differs by source.** About 75% of IDK-MRC unanswerable questions are light edits of an
  answerable question on the same passage. In student passages this happens for 1 of 160.
- **The twin pattern shows up in the reader's mistakes.** On IDK-MRC test passages, the reader alone wrongly
  abstains more often on answerable questions that have an unanswerable twin: 86.8% answered vs 93.2%
  (difference −6.4, 95% CI [−12.0, −1.3]). Model 1's chooser reduces the gap to 93.7% vs 96.2%, CI [−6.7, 1.2].
- **The reader's answer/abstain decision does not transfer to student passages.** It abstains correctly on
  only 54.4% of student unanswerable questions and answers only 65.4% of student answerable ones. Gemma
  routing raises these to 95.0% and 98.1%.
- **Feature-based and structural span selection did not help on validation** (experiments 15, 19, 11–13, 26,
  27). Neither draft reports this in detail.

## 1. Answerable and unanswerable twins

A twin is a question on the same passage with the opposite answerability and word overlap of at least 0.5
(Jaccard over lowercased word tokens). The 0.5 cut-off is our choice and was not tuned.

| Set | Questions | Unanswerable | Passages with both kinds | Unanswerable with an answerable twin | Answerable with an unanswerable twin |
|---|---|---|---|---|---|
| Train | 8,042 | 44.2% | 77.4% | 73.4% (2,606 / 3,551) | 55.4% |
| Validation | 2,003 | 36.0% | 58.9% | 74.3% (536 / 721) | 40.6% |
| Test, IDK-MRC passages | 838 | 29.8% | 50.2% | 75.2% (188 / 250) | 32.1% |
| Test, student passages | 1,097 | 14.6% | 4.2% | 0.6% (1 / 160) | 0.1% |

Student unanswerable questions stand alone, usually one per passage. That is one reason the unanswerable share
falls from 44% in train to 15% on student passages.

## 2. Answer/abstain decisions, IDK-MRC vs student

Share of questions where the system made the right call: abstain on unanswerable, answer on answerable.
Stages are the Model 1 submissions. Trim (#3) changes no abstain decision, so it matches #2.

| Test cell | n | #1 reader only (1108781) | #2 + Gemma on student passages (1108980) | #4 Model 1 (1133063) |
|---|---|---|---|---|
| IDK-MRC, unanswerable, with twin | 188 | 95.2% | 95.2% | 91.5% |
| IDK-MRC, unanswerable, no twin | 62 | 95.2% | 95.2% | 91.9% |
| IDK-MRC, answerable, with twin | 189 | 86.8% | 86.8% | 93.7% |
| IDK-MRC, answerable, no twin | 399 | 93.2% | 93.2% | 96.2% |
| Student, unanswerable | 160 | 54.4% | 95.0% | 95.0% |
| Student, answerable | 937 | 65.4% | 98.1% | 98.1% |

Passage-clustered bootstrap (10,000 resamples, seed 42), answered-rate difference with twin minus without twin,
IDK-MRC answerable questions:

- Reader only: −6.4 [−12.0, −1.3].
- Model 1: −2.5 [−6.7, 1.2].
- Model 1, IDK-MRC unanswerable questions (correct abstention, twin minus no twin): −0.4 [−7.9, 8.0].

What this supports:

1. The reader learned the IDK-MRC construction. An answerable question whose near-copy is unanswerable looks
   suspicious to it, so it abstains too often there.
2. On student passages, where the twin structure is absent, the reader's decision collapses in both directions
   (54.4% and 65.4%). The thresholds and the training distribution do not transfer.
3. Model 1's chooser moves IDK-MRC decisions toward answering. It gains on answerable questions and loses about
   3.6 points on unanswerable ones.

What it does not support: a causal claim about the twin feature alone. The twin and no-twin cells differ in
other ways (question type, passage), and the unanswerable comparison is small. A suggestion for future data
work, not a result: train or augment with standalone unanswerable questions, as students wrote them.

Pending: Model 2/3 test CSVs are in Aldo's private Kaggle notebooks, which our CLI cannot read. Ask Aldo for
the same six cells.

## 2b. Gold-span convention: IDK-MRC test vs student test

The IDK-MRC part of the test follows the same gold-span convention as train and validation; the student part does
not. Full tables and script: `analysis/convention.md`, `convention.py` (analysis only; gold used only to score).

| Answerable questions, first reference | Train | Validation | Test IDK-MRC | Test student |
|---|---|---|---|---|
| Mean answer length (words) | 4.91 | 4.99 | 5.10 | 3.26 |
| 5+ words | 26.4% | 27.9% | 28.1% | 18.8% |
| List (comma or " dan ") | 23.5% | 25.0% | 25.2% | 10.6% |
| Bare 4-digit year | 8.0% | 8.9% | 7.3% | 1.8% |
| Starts with a lead word (tahun, sekitar, di, pada, oleh, ...) | 0.8% | 0.9% | 0.7% | 1.4% |
| Contains a parenthesis | 3.5% | 3.5% | 3.6% | 1.3% |
| 2+ distinct gold answers | 1.4% | 1.6% | 1.0% | 9.8% |

Each trim operation alone vs no trim on Model 1 (passage-clustered 95% CI):

| Operation | IDK-MRC test Δ (changed) | Student test Δ (changed) |
|---|---|---|
| Containment snap | +0.00 (0) | +0.63 [−0.03, +1.30] (44) |
| Lead-word rule | +0.03 (4) | −0.09 [−0.47, +0.30] (16) |
| Parenthesis rule | +0.01 (3) | +0.14 [−0.08, +0.39] (10) |
| Citation rule | +0.00 (0) | +0.05 (1) |
| List rule (rejected on validation) | −0.00 (5) | −0.48 [−0.89, −0.11] (18) |
| Submitted trim | +0.10 [−0.21, +0.43] (6) | +0.42 [−0.29, +1.14] (56) |

Reading:

1. Students marked shorter spans with fewer enumerations, and gave alternative answers ten times as often. The
   rule that helped most on validation (lead words, +3.56 there) does nothing on student passages, where gold
   keeps lead words slightly more often. The validation estimate (+0.9 to +1.6) could not foresee this.
2. On IDK-MRC test passages the trim barely acts (6 changes) because Model 1 mostly keeps the span-extraction
   model's answer there, which already follows the IDK-MRC convention.
3. Part of the score is outside our control: the convention a subset's annotators used, and how many alternative
   answers they wrote (more alternatives raise scores, since the scorer takes the best match).
4. Caveat: length and list rates also depend on question type and passage, so this is a convention difference
   plus a question-mix difference, not convention alone.

**Taxonomy with group sizes (answerable test questions; P1 = Pipeline 1).** Categories can overlap.

| id | Gold-span category | IDK-MRC n (%) | Student n (%) | P1 EM IDK-MRC / student |
|---|---|---|---|---|
| G1 | Starts with a lead word (tahun, sekitar, di, pada, ke, dari, oleh, ...) | 4 (0.7%) | 13 (1.4%) | 0.0 / 15.4 |
| G2 | Keeps an approximation word (sekitar, kurang lebih, hampir, ...) | 3 (0.5%) | 14 (1.5%) | 33.3 / 35.7 |
| G3 | Includes a parenthesis | 22 (3.7%) | 12 (1.3%) | 22.7 / 75.0 |
| G4 | Enumeration (comma, dan, serta) | 150 (25.5%) | 103 (11.0%) | 54.7 / 71.8 |
| G5 | Number with its unit or noun | 65 (11.1%) | 40 (4.3%) | 93.8 / 82.5 |
| G6 | Bare 4-digit year | 43 (7.3%) | 17 (1.8%) | 76.7 / 76.5 |
| G7 | Long (8+ words) | 115 (19.6%) | 77 (8.2%) | 49.6 / 58.4 |
| G8 | One word | 176 (29.9%) | 233 (24.9%) | 74.4 / 74.2 |
| G9 | 2+ distinct gold answers | 6 (1.0%) | 92 (9.8%) | 66.7 / 81.5 |
| all | All answerable | 588 | 937 | 67.9 / 76.1 |

Pipeline 1 error types on answerable questions:

| Error type | IDK-MRC | Student |
|---|---|---|
| Exact | 399 (67.9%) | 713 (76.1%) |
| Too long (contains gold) | 52 (8.8%) | 121 (12.9%) |
| Too short (inside gold) | 60 (10.2%) | 41 (4.4%) |
| Shifted (partial overlap) | 12 (2.0%) | 13 (1.4%) |
| Wrong span | 38 (6.5%) | 31 (3.3%) |
| Abstained on answerable | 27 (4.6%) | 18 (1.9%) |

**Lead words and alternative answers (G1, any gold reference).** The scorer does not strip lead words (its
normalization only casefolds and removes punctuation), so "sekitar 70 persen" and "70 persen" differ.

| Subset | Questions with a lead-word gold | Also have a lead-free alternative | Pipeline 1 EM on those | Lead word in every gold | Pipeline 1 EM on those |
|---|---|---|---|---|---|
| IDK-MRC | 4 | 1 | 0 | 3 | 0 |
| Student | 15 | 5 | 4 | 10 | 0 |

Where annotators also wrote a lead-free alternative, Pipeline 1 matched it in 4 of 5 student cases. Where every
gold keeps the lead word (mostly "sekitar" and "di"), Pipeline 1 dropped it in 9 of 10 and lost EM each time. The
answers are in `work/convention_instances.md` (local only).

**Robustness to alternative gold answers** (`analysis/convention_robustness.md`). Recomputed with the strict
definition: a question counts only if *every* distinct gold reference has the property, so no alternative lets a
model escape it. Strict shares, IDK-MRC vs student: enumeration 25.3% vs 10.9%, long 19.4% vs 7.6%, number with
unit 11.1% vs 3.9%, bare year 7.3% vs 1.8%, parenthesis 3.7% vs 0.7%, lead word 0.5% vs 1.1%, approximation 0.3%
vs 1.3%. Every difference survives. Mixed cases (some references have the property, some do not) are few except
one-word answers on student passages (38), and there Pipeline 1 usually matches the alternative (EM 84.2). Where
every reference keeps a lead word or approximation, Pipeline 1's EM is 0.0 and 25.0 on student passages, so those
losses are not rescued by alternatives. The error-type and gap attribution (section 2c) already score against the
best-matching reference, and the twin analysis depends only on answerability, so neither is affected.

Lead words and approximations are rare in both subsets (under 2%) but Pipeline 1 almost never matches them
exactly: the trim deletes words that student annotators kept. Enumerations and long spans are where IDK-MRC loses
most. On student passages the dominant error is a span that contains the gold plus extra words.

**Every instance, per category and per error type** (question, all gold answers, Pipeline 1 prediction, error type,
passage excerpt): `experiments/36-test-analysis-route18/work/convention_instances.md`, generated by
`convention_instances.py`. It holds test questions, gold and predictions, so it is gitignored and stays local;
share it only privately within the team.

## 2c. Where the EM-F1 gap comes from

Pipeline 1's gap (F1 87.18 − EM 77.16 = 10.03 points) splits into 4.07 from IDK-MRC passages and 5.95 from
student passages. Full tables for all six local submissions: `analysis/em_f1_gap.md` (`em_f1_gap.py`).

| Pipeline 1, share of the 10.03-point gap | IDK-MRC points (n) | Student points (n) |
|---|---|---|
| Too long (gold plus extra words) | 1.79 (52) | **4.12 (121)** |
| Too short (inside gold) | 2.03 (60) | 1.63 (41) |
| Shifted (partial overlap) | 0.26 (12) | 0.20 (13) |

1. On student passages, 69% of the gap is answers that contain the gold plus extra words: Gemma's span is longer
   than the students' shorter convention (section 2b). The trim removed only 0.26 of it (student share 6.21 →
   5.95 from stage #2 to #3).
2. On IDK-MRC passages the gap is split between too short and too long; enumerations (1.94 points) and long gold
   spans (1.83) carry most of it, the categories where IDK-MRC annotators mark long spans.
3. The rejected boundary snap (13) widened the student gap to 9.24, which is why validation on shift-dev caught it.
4. Alternative gold answers raise Pipeline 1 on student passages by 2.28 EM (76.57 → 78.85) and 1.03 F1; on
   IDK-MRC by 0.36 EM. This part of the score depends on how many alternatives annotators wrote.

**Against the leaderboard** (300 test submissions, 20 teams; `analysis/em_f1_leaderboard.md`, other teams
anonymized). Only totals exist for other teams, so their gaps cannot be split by subset.

| Submission | Score | EM | F1 | Gap | Gap rank among the 77 submissions ≥ 80 (1 = smallest) |
|---|---|---|---|---|---|
| Best team (T1) | 86.13 | 83.36 | 88.91 | 5.55 | 2 |
| Pipeline 3 | 84.23 | 80.47 | 87.99 | 7.52 | 36 |
| Pipeline 2 | 83.90 | 80.10 | 87.70 | 7.60 | 44 |
| Pipeline 1 | 82.17 | 77.16 | 87.18 | 10.02 | **77 (largest)** |

5. Pipeline 1 has the largest EM-F1 gap of every submission scoring ≥ 80 (median 7.54). Its F1 is within 1.7
   points of the best team, but its EM is 6.2 lower: it finds the right content and misses the boundary. At the
   median gap, the same F1 would give EM 79.64 and score 83.41.
6. The best team leads us mainly on EM (+2.89 over Pipeline 3) rather than F1 (+0.92). Matching the gold span
   convention, not finding the answer, separates the top of the leaderboard.

## 2d. Error types by subset

Proportions over all test questions (`analysis/error_types.md`, `error_types.py`). Boundary errors overlap the
gold; absolute errors do not (wrong span, false abstention, answering an unanswerable question).

| Outcome | #1 model only, IDK-MRC | #1, student | Pipeline 1, IDK-MRC | Pipeline 1, student |
|---|---|---|---|---|
| Exact (incl. correct abstention) | 74.2% | 36.3% | 74.9% | 78.9% |
| Boundary: too long | 5.5% | 10.7% | 6.2% | 11.0% |
| Boundary: too short | 6.2% | 3.4% | 7.2% | 3.7% |
| Boundary: shifted | 1.6% | 3.2% | 1.4% | 1.2% |
| Wrong span | 4.9% | 10.3% | 4.5% | 2.8% |
| Abstained on answerable | 6.2% | 29.5% | 3.2% | 1.6% |
| Answered unanswerable | 1.4% | 6.7% | 2.5% | 0.7% |
| **All boundary** | 13.2% | 17.2% | 14.8% | 16.0% |
| **All absolute** | 12.5% | 46.5% | 10.3% | 5.2% |

Routing removed most absolute errors on student passages (46.5% → 5.2%) but left boundary errors almost unchanged
(17.2% → 16.0%), now mostly too long. On IDK-MRC passages, absolute and boundary errors are about equal.

**Figure for the report** (decision 24): `report/assets/figures/error_types.pdf` (`plot_error_types.py`), a heatmap
of the same proportions, rows = error type (boundary above the dashed line, absolute below), columns = subset ×
stage (span-extraction model, + LLM on student passages, Pipeline 1).

**Score impact of each error type** (`analysis/error_impact.md`, `error_impact.py`). Points lost = what the test
score would gain if every question of that type were exact, everything else unchanged. On the leaderboard scale the
rows add up to 100 − score.

| Pipeline 1 (82.17) | n | EM lost | F1 lost | Score lost | of which IDK-MRC | of which student |
|---|---|---|---|---|---|---|
| Boundary: too long | 173 | 8.94 | 3.03 | **5.99** | 1.79 | 4.19 |
| Boundary: too short | 101 | 5.22 | 1.56 | 3.39 | 2.09 | 1.30 |
| Boundary: shifted | 25 | 1.29 | 0.83 | 1.06 | 0.49 | 0.57 |
| Wrong span | 69 | 3.57 | 3.57 | 3.57 | 1.96 | 1.60 |
| Abstained on answerable | 45 | 2.33 | 2.33 | 2.33 | 1.40 | 0.93 |
| Answered unanswerable | 29 | 1.50 | 1.50 | 1.50 | 1.09 | 0.41 |
| **All boundary** | 299 | 15.45 | 5.42 | **10.44** | 4.37 | 6.07 |
| **All absolute** | 143 | 7.39 | 7.39 | **7.39** | 4.44 | 2.95 |

What this says about what is still missing:
- Boundary errors cost more than absolute errors (10.44 vs 7.39 points), although they are partly credited by F1.
  They cost 15.45 EM points but only 5.42 F1 points, so they are what makes the EM-F1 gap (section 2c).
- The single largest loss is answers that are too long (5.99 points, 4.19 of them on student passages). This is the
  convention mismatch of section 2b. The span refiner fixed 13 of those 121 student cases (section 4), so most of
  this ceiling is untouched.
- A perfect boundary fixer would give at most about 92.6; fixing only too-long student answers at most about 86.4,
  roughly the best team (86.13). The rest of the gap to the top is absolute errors, now spread evenly between the
  two subsets (4.44 vs 2.95), with wrong spans and false abstentions on IDK-MRC passages the largest.
- Routing (#1 → #2) removed 23.4 points of absolute loss but added 0.6 points of too-long loss: the LLM answers the
  question, then copies a longer span than the annotators marked.
- Small words decide EM. Three student questions show it (proposed as the report's illustration of boundary errors,
  decision 26; quoting test items is fine since every team has the gold). EM / F1 per prediction:

  | Question | Gold | Span-extraction model | + LLM | Pipeline 1 |
  |---|---|---|---|---|
  | Berapa lama penenun senior menyelesaikan satu lembar songket dengan motif yang paling dihormati di Dusun Ende? | hampir tiga bulan | tiga bulan (0 / 0.80) | hampir tiga bulan (1 / 1.00) | tiga bulan (0 / 0.80) |
  | Dalam satu tahun, berapa kali pedaran yang berisi tawasulan dan shalawatan diselenggarakan? | enam kali | enam (0 / 0.67) | enam kali dalam setahun (0 / 0.67) | enam (0 / 0.67) |
  | Bagaimana cara sate ayam dibakar dibanding dengan sate kambing? | lebih sederhana ‖ tidak memerlukan proses pembakaran sekompleks sate kambing | sate kambing (0 / 0.44) | lebih sederhana dan tidak memerlukan proses pembakaran sekompleks sate kambing (0 / 0.82) | same as + LLM (0 / 0.82) |

  - "hampir": the LLM answered exactly, and Pipeline 1's trim rule that drops approximation words ("hampir",
    "sekitar") cut it to the bare duration.
  - "kali": the LLM answer was too long, and the trim overshot to the bare number.
  - Sate: the gold splits one sentence into two alternative spans; every stage returns one part or both joined, so
    none is exact.
  Across student passages, the trim and chooser changed 53 LLM answers: 24 EM gained, 17 lost, net +0.24 points. In
  6 of the 17 losses the removed word was "sekitar". The approximation rule was inferred from validation gold, where
  it helped; student annotators often kept the word.
- For future work this ranks the probes: (1) a boundary model aimed at over-long student spans, (2) answer/abstain
  calibration on IDK-MRC passages, (3) wrong-span selection. The mistake-probing backlog (section 4) should report
  its gains against these ceilings.

## 2e. Single seeds vs the three-seed ensemble (bias vs variance)

Pipeline 1's span-extraction model (XLM-R large, seeds 13/42/87) on test (`analysis/seed_ensemble.md`,
`seed_ensemble.py`). Thresholds are the ones chosen on validation and ShiftDev for submission #1; the ensemble row
reproduces that submission's 57.04.

| | all | IDK-MRC | student |
|---|---|---|---|
| Single seeds (13 / 42 / 87) | 56.79 / 54.87 / 56.20 | 77.93 / 77.21 / 77.83 | 40.63 / 37.80 / 39.68 |
| Mean single seed ± SD | 55.95 ± 0.98 | 77.66 ± 0.39 | 39.37 ± 1.44 |
| 3-seed ensemble | 57.04 | 78.21 | 40.86 |
| Removed by averaging (variance) | +1.09 | +0.55 | +1.49 |
| Remaining loss of the ensemble (bias) | 42.96 | 21.79 | 59.14 |
| Questions where the seeds' answers differ | 33.4% | 19.7% | 43.9% |
| Best seed per question (oracle) | 64.41 | 83.72 | 49.65 |

- Averaging three seeds removes about 1 point; the remaining loss is about 40 times larger. The ensemble reduces
  variance, but bias dominates: on student passages every seed fails in the same direction (over-abstention, section
  2d), which no amount of seed averaging fixes. This is the quantitative case for routing student passages to an LLM
  instead of adding seeds.
- Variance is largest on student passages (SD 1.44 vs 0.39), mostly through the no-answer threshold: the thresholds
  chosen on ShiftDev range from 6.2 to 15.5 across seeds, and the seeds split answer vs abstain on 22.5% of student
  questions.
- Validation agrees in size: experiment 18 (the reader of Pipelines 2/3) gains +0.86 from the equal logit mean
  (singles 80.77–81.23, ensemble 81.89, CI −0.01 to +1.59); experiment 09 reports a seed range of 0.87.
- Not yet done: the same table on test for the Pipeline 2/3 reader (experiment 18). Its per-seed test logits are on
  Aldo's machine; `seed_ensemble.py` can be pointed at them.

## 2f. Mistake probe: can a classical model fix Pipeline 1's boundaries?

Full write-up: `mistake_probe.md`; pre-registration: `mistake_probe_prereg.md` (written and models frozen before
test gold was read; test scored once). Candidates are boundary edits of Pipeline 1's answer (add or drop words at
either end, undo the trim, reader and LLM alternatives). Probes are fitted only on validation and ShiftDev
(1,396 questions, 24,743 candidates), with grouped 5-fold CV. Features: span-extraction model rank and
probability, agreement between stages, edit type, and convention cues (approximation words such as "hampir",
"sekitar"; unit words such as "kali"; lead words; list structure).

| Probe | Test score | Change vs 82.17 |
|---|---|---|
| LightGBM (primary, pre-registered) | 82.41 | +0.24 [0.04, 0.47]; 17 answers changed, 9 became exact, 1 lost |
| Logistic regression | 82.30 | +0.13 [−0.09, 0.37] |
| Logistic regression, separate weights per passage source | 82.26 | +0.09 (−0.12 on student passages) |
| Decision tree | 82.17 | 0, never switches |
| Oracle (best candidate per question, uses gold) | 90.13 | +7.96, 76% of the 10.44 boundary loss |

- The correct boundary is usually among the candidates; the selector is the bottleneck. The probe recovers 2.3%
  of the boundary loss.
- Importance is dominated by the span-extraction model's own evidence (permutation 9.29), then agreement (1.38) and
  edit type (1.31). Convention cues carry ≤ 0.06; dropping any one group changes the test gain by ≤ 0.17.
- Likely cause: only about 240 student-style questions exist before the test gold, and ShiftDev is model-written.
- For the report: one ablation row or short paragraph in Hasil/Analisis, with the oracle as the ceiling for future
  work (a better selector, not more rules).

## 3. Feature-based and structural span selection

| Exp. | Owner | Method | Validation result | Our draft | Aldo v1 |
|---|---|---|---|---|---|
| 15 span typology | Naufal | Indonesian NER and POS tags; conditional logit over the reader's top 20 with length, cut entity, function-word end, clause boundary, entity-type match | Features significant (cut entity ×0.29, function-word end ×0.08, clause boundary ×1.58), but reranking lowers the score −1.14 [−2.02, −0.26] | No | No |
| 19 span refiner | Naufal | Second XLM-R trained to cut an over-long marked span to the gold convention; used when p ≥ 0.9 | +0.14 [−0.90, 1.22] on IDK-MRC; −6.44 [−14.66, −0.23] on 35 student questions | One table row | No |
| 11–13 verifier, gate, ranker | Aldo | Logistic F1 verifier, answerability gate plus pairwise span ranker, cross-reader scores | Original gate plus ranker stayed best (78.32 dev F1) | No | No |
| 26 candidate reranker | Aldo | Boosted model, 77 features over all candidates (seeds, Qwen and Gemma votes, review evidence) | −0.71 vs Model 3 | No | No |
| 27 EM boundaries | Aldo | Tabular classifier over expanded or shortened literal spans | EM 80.63 → 80.83 (11 spans); uncertain | No | No |

Shared lesson: structural cues are real but the fine-tuned reader or LLM already encodes them. The remaining
headroom is choosing between existing candidates (oracle +2.75 on Model 1).

## 4. Backlog

| Item | Cost | Allowed under Addendum 2 | Note |
|---|---|---|---|
| Score the span refiner's saved test predictions at θ = 0.9 | Seconds, CPU | Yes, as analysis | File: `experiments/19-span-refiner/kaggle/out/.../preds_official_test_refine.jsonl`. No retuning on test; "more tuning may help" only as future work |
| Same for 15, 26, 27 if they left test outputs | Seconds | Yes, as analysis | Check which saved test predictions exist |
| Model 2/3 cells for section 2 | None for us | Yes | Ask Aldo |
| Mistake probing with an external classical model: train a rule-based or classical model on features tied to the IDK-MRC vs student differences (span length, enumeration, lead words, alternatives, twins) to refine Pipeline answers, score on test gold, then feature importance to locate the gain. Separate absolute errors (distant spans, false abstention or false answer) from boundary errors the probe could fix (section 2d) | CPU, minutes | Analysis only: fit on validation or train, never on test; test gold only to score | Done: section 2f, `mistake_probe.md` |
| Mechanistic interpretability on cultural entities and concepts (XLM-R vs IndoBERT vs LLMs) | GPU runs, plus labelling which tokens are cultural | Yes, as analysis | Likely future work given the 31 Dec 12:00 deadline |

## 5. Proposed report changes

1. Data section: one paragraph and the twin table (section 1).
2. Analysis section: the abstain-decision table (section 2) with the cautious reading above.
3. Experiment design: half-page subsection on feature-based span selection (section 3).
4. Limitations or future work: interpretability on cultural content and standalone unanswerable augmentation.

All of this depends on the master-draft decision on issue #38 and Aldo's agreement.

## 6. Phrasing for discussion with Aldo

Terminology (Naufal's review, PR #19 and voice notes, 2026-12-28):

- **Replace "pembaca" / "reader" with "span-extraction model"** (Indonesian text: *span-extraction model*, in
  English per the PR #19 rule on technical terms). Reason: "reader" comes from retriever-reader systems, where
  the reader is the stage after retrieval: DrQA's Document Reader
  ([Chen et al., 2017](https://aclanthology.org/P17-1171/)) and the survey's extractive vs generative readers
  ([Zhu et al., 2021](https://arxiv.org/abs/2101.00774)). Our task has no retriever, so the term adds a concept
  the report never uses. Retrospective Reader ([Zhang et al., 2020](https://arxiv.org/abs/2001.09694), cited in
  Aldo's experiment 11) is a specific architecture modelled on human reading, not a definition of the term.
- Call the three submitted end-to-end setups **pipelines** (Pipeline 1, 2, 3), never "sistem" or "Model 1/2/3"; "model" names only a component inside a pipeline (decision 17).
- Keep "span-extraction model" distinct from the generative LLMs (Gemma, Qwen) and the logistic chooser or
  selector, since all three are "models". Proposed names to settle in the glossary:
  - span-extraction model: the fine-tuned XLM-R (one seed) or its 3-seed ensemble;
  - generative model / LLM: Gemma 4 31B, Gemma 4 26B, Qwen3.6-35B-A3B;
  - chooser: the logistic regression that picks between candidate answers (Model 1: chooser; Models 2/3:
    selector; pick one word for both).
- Glossary with notation (PR #19): $\mathcal{R}$ for the span-extraction model, $c_\text{model}$ for a candidate
  answer, and split names train (internal train/dev/itest), val (val_tune, val_report), test.
- `\nama` macro (`\textbf{\texttt{}}`) for every named method, model, pipeline and mathematical object that the
  report highlights.
- One noun per object: pick "soal" or "pertanyaan" for a question-passage instance and use it everywhere; do
  not mix with "data" or "instance".
- Name the passage sources once and keep them: "IDK-MRC passages" and "student passages" (not "new", "baru",
  "mahasiswa" interchangeably). The segmenter labels "idk"/"new" appear only where the segmenter is described.
- Expand or drop "pembanding bersama"; explain the two experiment series that both use numbers 09–18 once, or
  name experiments by folder (e.g. 18-route vs 18-xlmr-seeds).
- No authorship or bookkeeping in the body. Drop who built what ("(Naufal)", "(Aldo)"), internal run names
  ("18\_route", "eksperimen 22") and Codabench IDs from headings and prose; it reads like a run log. Name each
  system by what it does. Keep the Codabench IDs once, in the main results table, because Addendum 2 names the
  notebooks by ID. Contributions per member belong only where the addendum asks for them.
- Span-scoring notation in the span-extraction model description (our draft section 3.1, decision 27). State the
  type and range of every symbol. Current text: "Dua proyeksi linear di atas representasi tiap token memberi logit
  awal $s_i$ dan akhir $e_j$." Proposed:
  "Untuk tiap posisi token $i \in \{0, 1, \dots, 383\}$ (bilangan bulat; posisi 0 adalah token \texttt{<s>}),
  representasi $h_i \in \mathbb{R}^{1024}$ diproyeksikan menjadi logit awal $s_i = w_s^\top h_i + b_s$ dan logit
  akhir $e_i = w_e^\top h_i + b_e$. Logit adalah bilangan real tak terbatas ($s_i, e_j \in \mathbb{R}$), bukan
  peluang; softmax atas posisi mengubahnya menjadi peluang dalam $(0,1)$. Rentang $(i, j)$ dengan $i \le j \le i+29$
  hanya diambil dari token paragraf, dengan skor $s_i + e_j$."
  Also fix "jendela 384 token dengan langkah 128": in our code (`doc_stride=128`, Hugging Face semantics) 128 is the
  **overlap** between consecutive windows, not the step. Write "jendela 384 token yang saling tumpang tindih 128
  token".
- "Top-20" and the seed ensemble (decision 29). Figure 1 says only "XLM-R-large, 3 seed, top-20", which reads as
  "average the logits, then take the top 20". That is true for Pipelines 2/3 but not for Pipeline 1. Describe both:
  - **Pipeline 1 (combine after decoding).** Each seed decodes alone. In every window it takes the 20 positions with
    the highest start logit and the 20 with the highest end logit, scores each valid pair (i ≤ j ≤ i+29, passage
    tokens only) by $s_i + e_j$, maps it to character offsets, keeps the best score per distinct character span
    across windows, and saves the 20 best spans plus the null score (the lowest $s_0 + e_0$ over windows). Per seed,
    a softmax over [null, 20 span scores] turns these into probabilities. The ensemble averages the probability of
    each identical character span over the three seeds (a span missing from a seed's list counts as 0), answers with
    the span of highest average probability, and abstains when average null probability minus that span's
    probability exceeds the threshold (so the no-answer score lies in [−1, 1]).
  - **Pipelines 2/3 (combine before decoding).** The three seeds share a tokenizer and window layout, so their start
    and end logits are averaged per aligned token first; the averaged logits are then decoded once with the same
    top-20 start × top-20 end search and 30-token limit.
  - Say why they differ: combining on character spans works even when tokenizations differ (it was built so XLM-R
    and mDeBERTa could be combined); averaging logits is simpler when the windows align.
- "Penanda sumber (shingle)" (Figure 1 node, and the paragraph "Penandaan sumber bacaan", decision 30). Rename the
  step **klasifikasi bacaan IDK-MRC/mahasiswa** and drop the terms "shingle" and "n-gram" entirely; describe the
  rule in plain words. Proposed paragraph:
  "**Klasifikasi bacaan IDK-MRC/mahasiswa.** Untuk setiap bacaan uji kami memeriksa apakah bacaan itu berasal dari
  IDK-MRC publik. Teks dinormalisasi lebih dulu (huruf kecil, hanya huruf dan angka). Bacaan dianggap berasal dari
  IDK-MRC jika teksnya sama persis dengan satu bacaan IDK-MRC, atau jika minimal separuh dari urutan delapan kata
  berturut-turut di dalamnya juga muncul dalam satu bacaan IDK-MRC yang sama. Bacaan lain dianggap ditulis
  mahasiswa. Aturan ini hanya membaca teks bacaan, tidak pernah jawabannya, sehingga dapat dipakai sebelum kunci
  uji dirilis. Hasilnya 838 soal pada bacaan IDK-MRC dan 1.097 pada bacaan mahasiswa."
  Figure 1 node: "klasifikasi bacaan IDK-MRC/mahasiswa" (no parenthetical). Use "IDK-MRC" / "mahasiswa" for the two
  labels instead of "idk" / "new".
- Figure 1 labels pipelines only on the student branch (M1, M2/M3) and none on the IDK-MRC branch, which suggests
  the IDK-MRC branch is shared. It is not (decision 31):

  | | Pipeline 1 | Pipeline 2 | Pipeline 3 |
  |---|---|---|---|
  | Seed ensemble | decode each seed, average span probabilities | average logits, decode once | same as 2 |
  | Student passages | Gemma 4 31B (API), grounded to a literal span, then trimmed | Gemma 4 26B reviews with Qwen's suggestion; Gemma 31B fills empty/invalid | same as 2 |
  | IDK-MRC passages | Gemma 4 31B answer vs reader; logistic regression (C = 1; question type, reader confidence, emptiness and length of both answers, their F1) picks one when they differ | Qwen answers; Gemma 26B reviews 262 disagreements; Gemma 31B fills empty/invalid; logistic regression (C = 0.1) over span pairs | as 2, plus a two-order Gemma 31B duel on 116 pairs; average of three selectors |
  | Trim to annotation convention | yes | no | no |

  Proposal: keep Figure 1 as the shared skeleton with **no** pipeline labels on either branch (reader ensemble →
  klasifikasi bacaan IDK-MRC/mahasiswa → LLM answer on student passages / LLM answer + chooser on IDK-MRC
  passages), and put the differences in this table right below it. This also removes the ambiguity of decision 29.

  **Replacement figure (approved by Naufal):** `report/assets/figures/pipelines_side_by_side.pdf` (source `.tex`,
  preview `.png` alongside). One vertical column per pipeline, each a third of the width, with its test score. The
  span-extraction model and the klasifikasi bacaan IDK-MRC/mahasiswa step on top, then each column forks into a
  "bacaan mahasiswa" and a "bacaan IDK-MRC" branch side by side. White = same as Pipeline 1, grey = differs from
  Pipeline 1, thick border = differs from Pipeline 2, dashed = module absent. It replaces Figure 1 and the table above,
  and covers decisions 29 and 31.
- Matching the LLM answer to the passage (our draft section 3.2, point 2, decision 32). Say "dicocokkan", not
  "dikunci". Keep it short; it is a small detail. Only two texts are involved, the LLM's answer and the passage; the
  gold and the top-20 list play no part. Proposed:
  "Jawaban LLM dicocokkan ke paragraf. Jika jawaban itu muncul persis di paragraf, potongan itu dipakai; jika tidak,
  dipakai potongan paragraf (paling banyak lima kata lebih panjang) yang F1 katanya terhadap jawaban LLM tertinggi,
  asalkan minimal 0,5. Jika tidak ada, dipakai jawaban model ekstraksi rentang. Contoh: jawaban LLM ``pada tahun
  1945'' tidak ada di paragraf ``... diproklamasikan pada 17 Agustus tahun 1945 ...'', sehingga dipakai ``tahun
  1945'' (F1 0,80)."
  F1 here is the evaluation formula (define it once where the metric is introduced). The 0.5 was fixed before any
  run. Pipelines 2/3 accept only an exact match; anything else is marked invalid and replaced.

  **Consistency across the report** (our `final.tex`; the `sections/*.tex` files are an older draft and are not
  included). One term for the process, **dicocokkan ke paragraf / pencocokan ke paragraf**, and one for the result,
  **rentang paragraf**. Drop "dikunci", "grounding", "dipadankan", "sepadan" and "rentang literal":

  | Line | Current | Proposed |
  |---|---|---|
  | 36 (overview) | "Jawaban model itu dikunci ke rentang literal" | "Jawaban model itu dicocokkan ke paragraf" |
  | 88 (Figure 1) | "kunci ke rentang literal, pangkas (M1)" | "cocokkan ke paragraf" (figure redrawn per decision 31) |
  | 101 (Pipeline 1) | "Jawaban kemudian dikunci ke paragraf: ..." | the paragraph above |
  | 108 (Pipelines 2/3) | "satu rentang literal dari bacaan ... tidak dapat dipadankan dengan bacaan ditandai tidak valid" | "satu rentang dari paragraf ... yang tidak dapat dicocokkan persis ke paragraf (setelah normalisasi) ditandai tidak valid" |
  | 110 | "dipertahankan jika sepadan setelah normalisasi" | "dipertahankan jika sama setelah normalisasi" |
  | 228 (ablation) | "\textit{grounding}" | "pencocokan ke paragraf" |
  | 269 (conclusion) | "LLM yang menjawab dengan rentang literal" | "LLM yang jawabannya dicocokkan ke paragraf" |

  This supersedes the "rentang literal" wording in decision 14: define the process once (above) instead.
- "(\#1)" to "(\#4)" after Pipeline 1's stages (our draft lines 100–103, decision 33) are the order of Pipeline 1's
  four leaderboard submissions; they point to the rows of the ablation table (Tabel ladder: "\#1 (1108781)" ...),
  since each stage was submitted and so doubles as an ablation step. The link is useful, but "\#n" is unexplained and
  reads like a submission log, and the table repeats Codabench IDs that belong only in the main results table
  (decision 6). Proposed: call them **Tahap 1–4** in both the list and the table ("Tahap 2: + LLM pada bacaan
  mahasiswa"), and drop the IDs from the ablation table. Instead of explaining inline, put a dagger on the list
  intro ("Pipeline 1 dibangun dalam empat tahap.$^\dagger$") with the footnote "$^\dagger$Setiap tahap dikirim ke
  leaderboard, sehingga tahap-tahap ini sekaligus menjadi ablasi; hasilnya ada di Bagian~\ref{sec:results},
  Tabel~\ref{tab:ladder}." (Naufal's suggestion.)
- **"Normalisasi" and "tidak valid" (section 3.3, Pipelines 2/3).** Both terms are undefined where they appear.
  In the code (`experiments/20-mrc-transfer/evaluate.py`), "normalisasi" is the official scorer's
  `normalize_answer`, the same one used for EM and F1: NFKC, remove invisible characters, lowercase, remove
  thousands dots ("1.000" → "1000"), replace every punctuation mark or symbol with a space, collapse spaces.
  "Tidak valid" means the LLM output is not in the passage, even after allowing differences in case,
  punctuation and spacing. It is never turned into an empty answer. On IDK-MRC passages the reader's answer is
  kept; on student passages the Gemma 26B review falls back to Qwen. Proposed: define normalisation once, in the
  introduction sentence that already mentions it (final.tex line 41): "Kecuali dinyatakan lain, *normalisasi*
  dalam laporan ini adalah normalisasi skrip resmi: huruf kecil, tanda baca dan simbol diganti spasi, titik
  pemisah ribuan dihapus, dan spasi berlebih dirapikan." In section 3.3, replace the invalid sentence with
  "Keluaran yang tidak ditemukan di paragraf, bahkan setelah normalisasi, ditandai tidak valid dan tidak dipakai;
  penggantinya disebut pada tiap jalur di bawah." The list items then say what replaces it (reader on IDK-MRC
  passages, Qwen on student passages). (Naufal's suggestion.)
- **Why only 262 and 116 questions (section 3.3, Pipelines 2/3).** The draft gives both numbers without a reason,
  so they read as tuned cut-offs. Both are counts that follow from a rule; neither is a chosen hyperparameter.
  - *262 (review only where Qwen and the reader disagree).* Of the 838 IDK-MRC test questions, Qwen's blind
    answer equals the reader's answer after normalisation on 576; only the other 262 are reviewed. Reason: two
    systems that answer independently and agree are usually right. On validation the 1,411 agreements score
    92.25 and the 592 disagreements 62.91 (experiment 21). Reviewing the agreements as well was tested and did
    not help: −0.57 [−1.23, 0.07]; of 27 changed answers, 7 improved and 18 got worse (experiment 21, version 2).
  - *116 (duel only between two different, filled spans).* The duel runs only where the reader and the reviewer
    both give a valid, non-empty answer and the two answers differ; 116 IDK-MRC test questions meet that. Reason:
    the duel is meant to choose a boundary, not to decide whether to answer. An earlier version that also offered
    "no answer" as an option made answerability worse: abstentions rose from 728 to 804 and the score on the
    159 answerability disagreements fell from 62.99 to 32.02 (experiment 23). So empty decisions stay fixed, and
    questions where both spans are the same have nothing to compare. Student passages are not dueled because
    the duel lost 1.27 on ShiftDev-tune.
  - Honest caveat for the text: the duel's validation gain is small (+0.22 [−0.19, 0.64]), so Model 3 tests
    whether a duel helps rather than shows that it does.
  - Proposed wording, IDK-MRC item: "Jika jawaban Qwen sama dengan jawaban pembaca setelah normalisasi (576
    soal), jawaban pembaca dipakai tanpa tinjauan, karena dua sistem yang menjawab secara terpisah dan sepakat
    jarang salah: pada validasi kelompok ini memperoleh 92,25, sedangkan soal yang tidak sepakat 62,91.
    Meninjau juga soal yang sepakat menurunkan skor validasi ($-0{,}57$). Sisanya, 262 soal, ditinjau Gemma 26B."
    Duel item: "Duel hanya dijalankan jika pembaca dan peninjau sama-sama memberi rentang terisi yang berbeda
    (116 soal), karena tujuannya memilih batas rentang. Versi yang juga menawarkan jawaban kosong membuat model
    terlalu sering abstain (skor pada soal yang berbeda keputusan jawab/abstain turun dari 62,99 menjadi 32,02),
    sehingga keputusan kosong tidak diubah." (Naufal's request: every subset in the pipeline needs a reason.)
- **Rewrite of the "Duel dua rentang" item (section 3.3).** The draft names the parts (116 pairs, two orders,
  "pemilih khusus", three selectors) without saying what is compared or why. Proposed replacement for the whole
  item (Naufal approved the explanation; wording to confirm):

  > \item \textbf{Duel dua rentang (Model 3, eksperimen 23).} Duel adalah perbandingan langsung antara dua
  > jawaban untuk soal yang sama: jawaban pembaca dan jawaban peninjau (Gemma 26B, dilengkapi Gemma 31B). Duel
  > hanya dijalankan pada 262 soal bacaan IDK-MRC yang ditinjau, dan hanya jika kedua jawaban sah, terisi, dan
  > berbeda; syarat ini dipenuhi 116 soal. Jika salah satu jawaban kosong atau tidak valid, duel dilewati dan
  > keputusan sebelumnya tetap berlaku. Gemma 31B hanya diberi kedua rentang, tanpa keterangan asalnya, dan
  > diminta memilih yang lebih tepat. Pertanyaan diajukan dua kali dengan urutan dibalik agar urutan tidak
  > memengaruhi pilihan. Hasil kedua urutan, yaitu apakah pilihannya sama dan peluang tiap pilihan, menjadi
  > fitur tambahan. Jawaban akhir ditentukan oleh rata-rata tiga peluang bahwa rentang peninjau lebih baik: dari
  > pemilih Model 2, dari pemilih yang hanya membandingkan dua rentang terisi tanpa hasil duel, dan dari pemilih
  > yang sama dengan hasil duel. Duel hanya memilih batas rentang; keputusan menjawab atau abstain tidak diubah,
  > karena versi yang juga menawarkan jawaban kosong membuat model terlalu sering abstain. Pada validasi, duel
  > menambah 0,22 poin (interval 95\% $[-0{,}19; 0{,}64]$).

  Source: `experiments/23-evidence-review/summary.md` (two-span prompt, hidden sources, both orders, blend of
  three probabilities, empty decisions preserved). Replaces the duel wording proposed under decision 36.
- **Rewrite of the "Bacaan baru" item (section 3.3, Pipelines 2/3).** The draft says "ditinjau Gemma 26B dengan
  saran Qwen" without saying what the suggestion is or how Gemma uses it. From the code
  (`experiments/20-mrc-transfer/kernel.py`, `review_prompt.py`, `review.py`; `experiments/22-dense-review/summary.md`):
  Qwen answers all questions of a passage in one prompt; Gemma 26B then gets one prompt with the passage, each
  question and Qwen's answer under the key "saran" (only if non-empty and found in the passage). The prompt calls
  it an automatic suggestion that may be imprecise, too long or wrong, never names its source, and lets Gemma
  fix it, ignore it or answer empty; it includes one invented worked example. There is no back-and-forth: one
  call, and Gemma's answer replaces Qwen's. The reader's candidates are **not** shown on student passages (this
  answers the open question to Aldo). Gemma 31B fills only empty or invalid 26B answers; invalid answers fall
  back to Qwen; no logistic selector. Proposed replacement:

  > \item \textbf{Bacaan baru.} Jalur ini tidak memakai pembaca, karena pembaca terlalu sering abstain pada
  > bacaan mahasiswa. (1) Qwen menjawab semua pertanyaan dari satu paragraf dalam satu permintaan: salin satu
  > rentang dari paragraf, atau kembalikan string kosong. (2) Gemma 26B menerima paragraf yang sama, setiap
  > pertanyaan, dan jawaban Qwen sebagai ``saran otomatis'' tanpa keterangan asalnya. Instruksi menyatakan bahwa
  > saran bisa kurang tepat, terlalu panjang, atau keliru, dan Gemma boleh memperbaikinya, mengabaikannya, atau
  > menjawab kosong; instruksi juga memuat satu contoh rekaan. Tidak ada diskusi bolak-balik: Gemma menjawab
  > sekali, dan jawabannya menggantikan jawaban Qwen. (3) Jika jawaban Gemma 26B kosong atau tidak valid, Gemma
  > 31B menjawab dengan masukan yang sama, dan hanya rentang terisi yang sah dari Gemma 31B yang dipakai.
  > Jawaban kosong yang tersisa dipertahankan, sedangkan jawaban yang masih tidak valid kembali ke jawaban Qwen.
  > Jalur ini tidak memakai pemilih regresi logistik. Tinjauan Gemma 26B dipilih pada 100 soal
  > ShiftDev-\textit{report}, tempat skornya 92,69 dibanding Qwen 87,50.
- **One worked example for section 3.3 (Pipelines 2/3).** The three list items (IDK-MRC, duel, student
  passages) are easier to follow with one sentence traced through them. Qwen's real outputs are only in Aldo's
  private Kaggle files, so the example is invented and labelled as such; it reuses the sentence from the review
  prompt itself. Proposed text, placed after the list:

  > \paragraph{Contoh (rekaan).} Paragraf: ``Rina menanam cabai di kebun karena harga tomat turun pada tahun
  > 2017.'' Pertanyaan: ``Mengapa Rina memilih cabai?'' Qwen menjawab tanpa melihat pembaca: ``karena harga tomat
  > turun''. \emph{Bacaan IDK-MRC:} pembaca menjawab ``harga tomat turun pada tahun 2017''. Setelah normalisasi
  > keduanya berbeda, sehingga soal ditinjau. Gemma 26B menerima kedua jawaban sebagai saran, tanpa keterangan
  > asal, dan menjawab ``harga tomat turun''. Jawaban pembaca dan peninjau sama-sama terisi dan berbeda, sehingga
  > soal ini masuk duel: Gemma 31B diberi ``harga tomat turun pada tahun 2017'' dan ``harga tomat turun'' dalam
  > dua urutan, dan hasilnya menjadi fitur bagi pemilih. \emph{Bacaan baru:} hanya jawaban Qwen yang menjadi saran.
  > Gemma 26B menjawab ``harga tomat turun'', dan jawaban ini langsung dipakai tanpa pemilih.

- **What to write and not write about implementation (whole report).** The method sections mix the method with
  details of how each run was executed. A reader needs what each step does and why; the run details are
  reproducibility material that already lives in the Kaggle notebooks and the links file. Proposed rule:
  - *Keep:* model names and sizes; what each step receives and returns; the rule that selects which questions
    reach a step and why (decision 36); training data, epochs, learning rate, seeds, selection split; decoding
    that changes behaviour (temperature 0); Track classification; one sentence that all model outputs are saved
    so the submissions can be rebuilt without calling a model, with the notebooks in the links file.
  - *Drop or move out:* GPU type (T4, 2×T4, Apple MPS), fp16, quantisation file formats (GGUF, Q4_K_M),
    runtime (llama.cpp), JSON schema and token limits, notebook names and versions, "identik byte demi byte"
    checks, request counts (2.335 permintaan), "free tier", where CSVs were assembled.
  - Affected lines in final.tex: 75 (fp16, T4), 105 (Kaggle Dataset, byte-identical, free tier), 108 (GGUF,
    Kaggle 2×T4, llama.cpp, seed 42), 114 (Apple MPS, local assembly, notebook names v1/v2, byte-identical).
  - Prompts are method, not run detail, but they are too long for 12 pages; describe them in one sentence each
    (what the model is told to do) and leave the verbatim text in the repository.
- **Where "$100\sqrt{k}/1935$" comes from (section 4, Protokol).** It is our own bound, first written in the
  experiment 17 pre-registration and `miscellaneous/docs/test_submissions.md`, not taken from a paper. The draft
  states it without a reason. Derivation: two submissions differ on $k$ of the $N = 1935$ test questions. Their
  score difference is $\Delta = \frac{100}{N}\sum_{i} d_i$, where $d_i$ is the difference in the per-question
  score ($\frac{1}{2}(\text{EM}+\text{F1})$, in $[0,1]$), so $d_i \in [-1, 1]$ and $d_i = 0$ on unchanged questions.
  Treating questions as independent, $\mathrm{Var}(d_i) \le 1$, so $\mathrm{SE}(\Delta) \le 100\sqrt{k}/N$.
  Examples: $k = 100$ gives 0.52 points, $k = 701$ (Pipeline 1, stage 2) gives 1.37. It is an upper bound because
  most changed answers differ by less than a full point; it ignores correlation within a passage, which the
  paired bootstrap handles. Naufal: write it with named variables in monospace so each factor explains itself.
  Proposed wording: "Sebelum submisi, kami menghitung batas atas galat standar untuk selisih skor uji dua submisi:
  $\texttt{max\_score} \cdot \sqrt{k} / \texttt{num\_test\_data}$, dengan $\texttt{max\_score} = 100$ (skala skor),
  $\texttt{num\_test\_data} = 1935$ (jumlah soal uji), dan $k$ jumlah jawaban yang berbeda. Satu soal menyumbang
  paling banyak $\texttt{max\_score}/\texttt{num\_test\_data} \approx 0{,}05$ poin. Jika $k$ perubahan dianggap
  saling bebas, sebagian saling meniadakan, sehingga galatnya tumbuh sebanding $\sqrt{k}$, bukan $k$. Contoh:
  $k = 100$ memberi 0,52 poin. Batas ini konservatif dan mengabaikan korelasi antarsoal dalam satu paragraf.
  Kenaikan leaderboard yang lebih kecil dari batas ini kami anggap belum bermakna, karena kenaikan sebesar itu
  masih dapat diharapkan dari \textit{noise} saja." This replaces the draft's last sentence, "Dengan ini, kenaikan kecil di leaderboard tidak
  langsung dianggap nyata", which is vague about what "kecil" and "nyata" mean (Naufal).
- **"LambdaRank memilih rentang maksimal delapan kata" (Drive draft, section 4.1, LightGBM baseline).** "Maksimal"
  reads as "the span with the highest score". It means a length cap: candidates are every word n-gram of at most
  8 words in the two best sentences (`MAX_WORDS = 8` in `experiments/02-classical-pipeline-lgbm/classical_pipeline.py`),
  and LambdaRank picks the highest-scoring candidate. The cap is a real limit: 17.4% of answerable training
  answers (780 of 4,491) and 17.6% of validation answers are longer than 8 words (shortest alias, counting
  words with a letter or digit); on test, 16.8% on IDK-MRC passages and 5.9% on student passages. Those answers
  can never be matched exactly. Naufal: LightGBM is a baseline, not a model we present, so drop the length detail
  from the report. Proposed wording: "Dari dua kalimat teratas, LambdaRank memilih rentang dengan skor tertinggi
  berdasarkan 56 fitur." The 8-word cap and its cost stay here only, for reference.
- **Terminology: keep established English terms instead of forced Indonesian translations (whole report).**
  Naufal: terms that readers know in English read badly when translated literally. Rule: use the English term in
  italics (`\textit{...}`) for techniques, settings and data-split names; keep ordinary Indonesian words for
  everything else; one term per concept throughout. Scan of the Drive draft ("udah bener itu kok.pdf"):

  | Draft | Replace with | Where (examples) |
  |---|---|---|
  | ambang, ambang abstain, ambang jawaban kosong | *threshold* | 3.1, 3.2 item 1, 4.1 |
  | ansambel | *ensemble* | 3.2 item 1 |
  | disetel (pada val\_tune) | di-*tune* | 3.1 |
  | `segmen "idk" disetel pada ...: segmen "new" ...` with a colon | "per segmen, dengan segmen ``idk'' di-*tune* pada ..." (no colon) | 3.1 |
  | campuran pakar / padat | *mixture of experts* / *dense* | 3.3 |
  | suhu nol | *temperature* 0 | 3.3 |
  | lima lipatan berkelompok bacaan | *5-fold cross-validation* yang dikelompokkan per paragraf (*grouped*): semua pertanyaan dari satu paragraf masuk lipatan (*fold*) yang sama | 2, 3.3, table 2 |
  | lipatan pelatihan / lipatan yang ditahan | *training fold* / *held-out fold* | 4 |
  | data pengembangan, set pengembangan | *dev set* | 2, 4.1, Dampak keputusan kosong |
  | data latih / validasi | *train set* / *validation set* | throughout |
  | berjawaban, terjawab / takterjawab, tak terjawab, tidak berjawaban | *answerable* / *unanswerable* | table 1, 2, 4.1, 6.1 |
  | pembanding | *baseline* | 1, 4.1 title and text |
  | rentang emas, acuan, kunci uji, kunci jawaban | *gold* (rentang *gold*, *test gold*) | throughout |
  | galat standar | *standard error* | 4 |
  | bootstrap berpasangan | *paired bootstrap* | 4 |
  | laju belajar / perataan bobot | *learning rate* / *weight averaging* | 3.1, 3.3, 4.1 |
  | dilatih awal, pralatih | *pretrained* | 3.1, 4.1 |
  | pengklasifikasi / pemeringkat | *classifier* / *ranker* | 4.1 |
  | vektor kata | *word embedding* | 4.1 BiDAF |
  | lapisan highway | *highway network* (BiDAF paper's term) | 4.1 BiDAF |
  | BiLSTM dengan ukuran tersembunyi 64 | BiLSTM dengan *hidden size* 64 (the paper: "hidden state size d") | 4.1 BiDAF |
  | perhatian dua arah | *bidirectional attention flow* (the paper's "attention flow layer") | 4.1 BiDAF |
  | dua BiLSTM pemodelan | dua BiLSTM pada *modeling layer* | 4.1 BiDAF |
  | logit awal / akhir | *start logit* / *end logit* | 3.1 |

  One term for the unit of data. The draft mixes "soal", "pertanyaan" and "data". Naufal decided: *question*
  (italic) everywhere, for one item (a question with its passage) and for counts ("838 *question*"); drop "soal",
  "pertanyaan" and "data" as names for items.
  Keep as is (already common in Indonesian ML writing): regresi logistik, token, rentang, paragraf, fitur,
  epoch, seed, batch.
- Executive summary instead of an abstract, built around the best pipeline (pending agreement on framing,
  since both drafts present three parallel models).

## 7. Decisions to settle with Aldo before the overhaul

The report is revised once, after these are agreed on issue #38. Until then neither draft is edited.

| # | Decision | Naufal's position | Aldo |
|---|---|---|---|
| 1 | Master draft | Aldo's merged v1 (8 pages), if 2–4 below go in | Proposed v1 |
| 2 | AI declaration names Claude Opus (experiment 29) | Required | Open |
| 3 | Protocol sentence on plans written before scoring | Restore | Open |
| 4 | Rationale for routing by passage source | Restore paragraph | Open |
| 5 | Framing: executive summary around one best pipeline vs three parallel models | Executive summary, best pipeline | Open |
| 6 | Terminology and style (section 6): span-extraction model, glossary, `\nama`, one noun per object, no authorship/run names/IDs in body | Adopt all | Open |
| 7 | Twin and abstain analysis (sections 1–2) in Data and Analysis | Add | Open; needs Model 2/3 cells |
| 8 | Feature-based span selection subsection (section 3) | Add, half page | Open |
| 9 | Negative-results table (13, 19, 24, 25, 29) | Keep or fold into 8 | Open |
| 10 | Span refiner test scoring, analysis only (section 4) | Do it | Open |
| 11 | Cultural interpretability | Future work only | Open |
| 12 | Track for Models 2/3 | Wait for TA; no claim | Agreed |
| 13 | Who applies the overhaul, and one shared final.tex | One editor, one file | Proposed one file in Drive |
| 14 | Define "rentang literal" (grounding: exact match, else best-F1 span with F1 ≥ 0.5, else fallback) and the annotation convention (inferred from validation gold: core noun phrase or number, drop "tahun" before a year, approximations and leading prepositions, keep lists whole), and say it was inferred, not given | Required | Open |
| 15 | Every term, technique and sub-technique in the report is defined where first used and shown how it is done (formula, rule or short example) | Required, whole report | Open |
| 16 | Add the convention comparison (section 2b) to Analysis as a factor outside our control | Add | Open |
| 17 | One word for the three submitted pipelines: **pipeline** (Pipeline 1, 2, 3). Replace "sistem pertama/kedua/ketiga", "ketiga sistem" and "Model 1/2/3" everywhere, including the abstract's last sentence ("Pada Model 1, 15,4% keluaran ..." → "Pada Pipeline 1, ..."). "Model" is kept only for components inside a pipeline (span-extraction model, LLM, chooser); state this once in the glossary | Required | Open |
| 18 | Use a standard single-column arXiv-style layout instead of the custom preamble in both drafts (its coloured sans-serif headings and section rules clash with the text). Plain `article` class, 11pt, A4, standard margins, black serif headings with no rules, `natbib` author-year or numeric citations; drop `titlesec` and the `inkblue` colour. Addendum 2 allows single column and requires 11/12pt. Re-check the 12-page limit after switching | Required (Naufal chose one column, 2026-12-28) | Open |
| 19 | Call LightGBM and BiDAF-lite **baselines**, not "pembanding" (comparison): the classical and the end-to-end neural baseline the pipelines are measured against. Rename the section "Pembanding tradisional dan end-to-end" and the table rows accordingly; links file and dependency graph (NB1/NB2 "pembanding") too | Required | Open |
| 20 | Motivate the split by passage source with the evidence we had **before** the test gold, in order (section 8) | Required | Open |
| 21 | Drop "pergeseran distribusi yang menjadi pusat pekerjaan kami" (Data section): the shift is one finding among several. Describe the full arc and the selection practices as plain facts of the method (section 9), without any meta-commentary about how the report wants to be read | Required | Open |
| 22 | Add a half-page "Span boundary refinement" subsection covering rules (17), feature-based models (15, 27, 26) and the neural span refiner (19), with the refiner's test result as analysis at its pre-registered θ only. Review file: `analysis/span_refinement.md` | Approved by Naufal | Open |
| 23 | Define "ShiftDev" (a development **dataset**, not a pipeline: 203 questions on 41 Indonesian passages written in the style of the students' individual assignment, built before the test gold to measure behaviour on student-style passages) and "tugas" / "tugas individu" (the course's individual assignment in which each student wrote a passage and its questions; these items form the student part of the test) where each first appears | Required | Open |
| 24 | Add the error-type heatmap (`report/assets/figures/error_types.pdf`, section 2d) to the Analysis section, replacing the earlier error table: error type × subset × stage, showing routing removed absolute errors on student passages but not boundary errors | Required (Naufal asked for it) | Open |
| 25 | Add the score-impact table (section 2d, Pipeline 1 rows) to Analysis and use it to order future work: boundary errors cost 10.44 points (too long alone 5.99), absolute errors 7.39 | Required | Open |
| 26 | Illustrate boundary errors with the three student examples of section 2d ("hampir" dropped, "kali" dropped, a split conjoined gold) and state that the approximation trim rule, inferred from validation gold, removed correct words on student passages (17 EM lost vs 24 gained). Quote the items verbatim (every team has the gold) | Required (Naufal chose the examples and to quote them) | Open |
| 27 | In the span-extraction model description, state each symbol's type and range: $i, j$ are integer token positions in a 384-token window (0 = \texttt{<s>}), $s_i, e_j$ are unbounded real logits (softmax gives probabilities in (0,1)), spans satisfy $i \le j \le i+29$; and correct "langkah 128" to an overlap of 128 tokens (section 6) | Required (Naufal) | Open |
| 28 | Add the seed-vs-ensemble analysis (section 2e) to Analysis: averaging removes about 1 point of variance while the bias left is about 43 points, concentrated on student passages, which motivates routing over more seeds. Fill in the Pipeline 2/3 reader rows from experiment 18's per-seed test logits | Required | Open; needs Aldo's experiment 18 test logits |
| 29 | Explain "top-20" and the seed ensemble step by step for each pipeline (section 6): Pipeline 1 decodes each seed to its 20 best character spans, softmaxes them with the null score and averages span probabilities over seeds; Pipelines 2/3 average start/end logits per token first and decode once. Update the Figure 1 label so it does not imply one order for both | Required (Naufal) | Open |
| 30 | Rename "penanda sumber (shingle)" to **klasifikasi bacaan IDK-MRC/mahasiswa** in the text and Figure 1; no "shingle" or "n-gram" terms, rule described in plain words (section 6); labels "IDK-MRC" / "mahasiswa" instead of "idk" / "new" | Required (Naufal) | Open |
| 31 | Replace Figure 1 with the side-by-side pipeline figure `report/assets/figures/pipelines_side_by_side.pdf` (section 6): one column per pipeline, branches for student and IDK-MRC passages, shading for what differs from Pipeline 1 and Pipeline 2. Also settles the top-20 order of decision 29 | Approved by Naufal | Open |
| 32 | Replace "dikunci ke paragraf" with "dicocokkan ke paragraf" and use that term everywhere (7 places, table in section 6; supersedes "rentang literal" in decision 14). Explain the F1 step: same formula as the metric, LLM answer vs each candidate passage span (never the gold), highest F1 kept if ≥ 0.5 (fixed before any run), worked example; Pipelines 2/3 accept only exact matches after normalisation | Required (Naufal) | Open |
| 33 | Replace "(\#1)"–"(\#4)" in Pipeline 1's stage list with "Tahap 1–4", same names as row labels in the ablation table; a dagger footnote on the list says each stage was submitted and points to the ablation results (Bagian Hasil, Tabel ladder); drop Codabench IDs from that table (section 6) | Required (Naufal) | Open |
| 34 | Define *normalisasi* once in the introduction as the official scorer's normalisation ("kecuali dinyatakan lain"), and in section 3.3 say what "tidak valid" means (output not found in the passage after normalisation) and what replaces it: reader answer on IDK-MRC passages, Qwen on student passages (section 6) | Required (Naufal) | Open |
| 35 | Report the mistake probe (section 2f) as an ablation: pre-registered LightGBM +0.24 [0.04, 0.47] on test, oracle 90.13, so the selector, not the candidate set, limits boundary fixes; convention features add little | Approved by Naufal | Open |
| 36 | Justify the two subsets in section 3.3 (section 6): review only the 262 Qwen/reader disagreements (agreements 92.25 vs 62.91 on validation; reviewing agreements too −0.57), duel only the 116 pairs of different filled spans (duel is for boundaries; offering "no answer" cut the answerability score from 62.99 to 32.02). State the duel gain is small (+0.22 [−0.19, 0.64]) | Required (Naufal) | Open |
| 37 | Replace the "Duel dua rentang" item in section 3.3 with the rewrite in section 6: what the pair is (reader vs reviewer answer), when the duel runs (both valid, filled, different: 116 of 262), what Gemma 31B sees (two spans, sources hidden, both orders), how the result is used (feature in one of three averaged selectors), empty decisions unchanged, validation gain +0.22 [−0.19, 0.64] | Required (Naufal) | Open |
| 38 | Replace the "Bacaan baru" item in section 3.3 with the rewrite in section 6: no reader on this branch; Qwen answers per passage; Gemma 26B sees Qwen's answer as an unlabelled "saran otomatis" it may fix or ignore, one call, no discussion; Gemma 31B fills only empty or invalid answers; invalid falls back to Qwen; no selector. Aldo to confirm the 31B input on student passages | Required (Naufal) | Open |
| 39 | Add one invented worked example (labelled "rekaan") after the section 3.3 list, traced through the IDK-MRC review, the duel and the student branch (text in section 6) | Required (Naufal) | Open |
| 40 | Report-wide rule on implementation detail (section 6): keep what each step does, why, and settings that change behaviour; drop hardware, quantisation formats, runtime, notebook names and versions, byte-identical checks, request counts and free tier (final.tex lines 75, 105, 108, 114); one reproducibility sentence pointing to the links file; prompts summarised in one sentence each | Required (Naufal) | Open |
| 41 | Explain the bound in section 4 as `max_score · √k / num_test_data` with named monospace variables (section 6): per-question score difference in [−1, 1], variance ≤ 1, independent questions, so SE ≤ 100√k/N; one example; say it is an upper bound and ignores passage correlation | Required (Naufal) | Open |
| 42 | Section 4.1: remove the sentence saying both CSVs were reproduced on Kaggle without the test key and therefore have no verified leaderboard ID ("... mereproduksi kedua CSV di Kaggle tanpa kunci uji ... tidak memiliki ID leaderboard terverifikasi"). Found in the newer draft "udah bener itu kok.pdf" on Google Drive (page 4, subsection 4.1 "Pembanding tradisional dan end-to-end"); its source is not in the repo. Keep the sentence before it, which says the baseline test scores were computed from the local archive after the test key was released | Required (Naufal) | Open |
| 43 | Drive draft section 4.1 (LightGBM): drop "maksimal delapan kata" and the length detail; write "Dari dua kalimat teratas, LambdaRank memilih rentang dengan skor tertinggi berdasarkan 56 fitur" (baseline, not a presented model; section 6) | Required (Naufal) | Open |
| 44 | Use established English terms in italics instead of literal translations, one term per concept, across the whole report (glossary table in section 6: threshold, ensemble, di-tune, mixture of experts, temperature, 5-fold grouped cross-validation, training/held-out fold, dev/train/validation set, answerable/unanswerable, baseline, gold, BiDAF terms from the paper). Unit of data: *question* everywhere, replacing soal/pertanyaan/data (decided by Naufal) | Required (Naufal) | Open |
| 45 | **Part II, not yet in the report.** Add one corroborating reason from the model papers next to each component choice, in the paragraph that introduces it (section 10), without the nuance (seed luck, overlapping intervals). Needs ~6 lines cut elsewhere to stay at 12 pages | Approved by Naufal | Open |

## 8. Why the pipelines split by passage source (evidence available before the test gold)

The report currently states the split almost as a given. The decision rested on five pieces of evidence, all
available before the gold release on 24 Dec; the report should present them in this order.

1. **Where the student passages are.** Train and validation are about 95% IDK-MRC passages (train 95.5%,
   validation 95.2%; matched by passage text). The test is only about 44% IDK-MRC: 853 of 1,935 questions by
   passage matching on release day (12 Dec, `miscellaneous/docs/decisions.md`), 838 by our segmenter. The other
   ~1,082 are the students' individual-task instances, which appear only in the test. So the student population is
   effectively unseen in training and selection: validation holds 96 non-IDK-MRC questions, 50 in val_report.
2. **What the brief says about them.** The individual-task brief asks for one culturally Indonesian paragraph,
   paraphrase and multi-hop questions, and at most 20% unanswerable questions written as lexical-overlap traps.
   Train has 44% unanswerable, so the answerability prior differs by design.
3. **Model behaviour on the unlabelled test** (no gold needed). The span-extraction model abstained on 64% of the
   student-passage test questions, against a brief that allows at most 20% unanswerable (experiment 09).
4. **First leaderboard result.** The span-extraction model alone scored 57.04, far below its validation estimate.
5. **A development set in the students' style.** ShiftDev (experiment 10, built from the brief without seeing any
   student instance) reproduced the drop: 80.4 on val_report vs 43.8 on ShiftDev, gap 36.6 [28.6, 44.5], with
   the same over-abstention.

Only after these did we route student passages to an LLM. Test-gold analysis afterwards (sections 1, 2, 2b)
confirmed the split: different answerability construction (twins), different span conventions, and a decision rule
that collapses on student passages (54.4% / 65.4% correct decisions).

Wording to fix: "student passages are only in the test" is true for the student-written instances; train and
validation hold a small non-IDK-MRC remainder (about 5%) that is not student-written.

## 9. Framing the project as a process, not leaderboard climbing

The distribution shift is one finding that shaped the final pipelines, not the centre of the project. The report
should show the full arc and how decisions were made.

**Writing rule (Naufal, 2026-12-28):** present this as our work and findings, in plain flowing prose. Do not argue
for it, and do not carry this discussion into the report: no sentences like "to show we did not climb the
leaderboard", "so the reader does not think...", or "this is our only motivation". Describe the steps and
practices as facts of the method (e.g. "Each component was selected on validation before submission.") and let
them speak for themselves. The same applies to every decision in this file: the report states outcomes, never the
reasoning about how to present them.

**Arc (each step motivated by the previous one):**

1. Baselines: trivial, LightGBM (classical) and BiDAF-lite (end-to-end neural) set the floor around 45.
2. Data analysis: train/validation/test statistics, IDK-MRC overlap, the answerable/unanswerable construction.
3. Encoder screening: IndoBERT, mBERT, mDeBERTa, XLM-R; XLM-R large chosen on validation.
4. Error analysis on validation: abstention errors vs boundary errors (the two error sources the pipelines target).
5. Shift diagnosis (section 8): test composition, the brief, over-abstention, ShiftDev.
6. Targeted components, each from a diagnosed error: routing student passages to an LLM, grounding to a literal
   span, trimming to the inferred convention, a chooser for IDK-MRC passages, LLM candidate review (Pipelines 2/3).
7. Post-gold analysis and ablations of the submitted pipelines only.

**Practices to describe as part of the method (already in the record):**

- Plans and expected outcomes written before scoring (PREREG.md files).
- Every component selected on validation, ShiftDev or cross-validation folds, then submitted; the leaderboard
  confirmed, it did not select.
- A standard-error bound per submission (100·√k/1935 for k changed answers) before reading a leaderboard gain.
- Passage-clustered paired bootstrap for every comparison.
- Changes rejected on development data even when they might have looked good on the leaderboard: the boundary
  snap (13) helped validation by +4.93 but hurt ShiftDev, so it was not submitted; the list rule was rejected on
  validation; Claude Opus replacing Gemma (29) was not submitted.
- Negative results reported (feature-based span selection, span refiner, reranker).


---

# Part II: after the overhaul (not yet in the report)

Everything above (sections 1–9, decisions 1–44) is already in the overhauled report
(`report/overhaul/udah_bener_itu_kok.tex`, commits 6f5dae0 and 0aba284; Aldo's final version is
`report/scele-final` 5c010bf). Everything below was written on 2026-12-29 and has **not** been compiled into
the LaTeX or the PDF.

## 10. Why each component: justification next to the text it supports (decision 45)

Naufal's decision: each component gets the reason from its paper or technical report that agrees with what we
measured, placed in the paragraph that introduces that component, not in a separate justification section. The
caveats (single-seed screens, overlapping intervals, proposed advantages that do not always hold) are left out;
the report has no room for that discussion, and every choice was made on validation results anyway.

Each entry below names the report location (section and the sentence it follows), our evidence, the reason from
the paper, and the sentence to add.

### 10a. Model › Span-extraction model: XLM-RoBERTa large (first paragraph, after "... *pretrained* pada teks 100 bahasa.")

- Evidence: best in the encoder screen, +2.1 F1 over mDeBERTa-v3-base and +10.7 over IndoBERT-base, most of the
  gain on answerable questions (experiment 08).
- Paper: pretrained on 2.5 TB of filtered CommonCrawl (CC-100) in 100 languages, Indonesian among the largest; model
  capacity and data scale offset the cost of covering many languages, and XLM-R beats mBERT and approaches
  monolingual models (Conneau et al., 2020).

```latex
XLM-R dilatih pada 2,5 TB teks CommonCrawl dalam 100 bahasa, dengan bahasa Indonesia sebagai salah satu bahasa
terbesar, dan kapasitas model yang besar mengimbangi biaya mencakup banyak bahasa~\citep{conneau2020unsupervised}.
```

### 10b. Rancangan Eksperimen › Urutan pekerjaan (after "... sehingga XLM-R-large menjadi \sem{} bersama.")

- Evidence: mDeBERTa-v3-base +3.0 over mBERT, mBERT +5.6 over IndoBERT-base; ALBERT (IndoBERT-lite-large) did not
  learn the task under the shared configuration (experiment 08).
- Paper: mDeBERTa-v3 uses disentangled attention with ELECTRA-style replaced-token detection and beats XLM-R-base on
  XNLI (He et al., 2023). ALBERT shares parameters across layers, so ALBERT-large has 18M parameters and scores below
  BERT-large in its own paper (Lan et al., 2019).

```latex
Hasil ini sejalan dengan laporan teknis masing-masing: mDeBERTa-v3 memakai \textit{disentangled attention} dan
\textit{replaced token detection} dan mengungguli XLM-R-base pada XNLI~\citep{he2023debertav3}, sedangkan ALBERT
berbagi parameter antarlapis sehingga ALBERT-large hanya memiliki 18 juta parameter dan berada di bawah
BERT-large~\citep{Lan2019}.
```

### 10c. Model › Span-extraction model of Pipeline 1 (after "Tiga \textit{seed} (13, 42, 87) digabung setelah dekode.")

- Evidence: the three-seed ensemble removes +1.09 points of seed variance on test (section 2e).
- Paper: averaging independently trained networks reduces variance (Lakshminarayanan et al., 2017).

```latex
\textit{Ensemble} model yang dilatih terpisah mengurangi variansi prediksi~\citep{lakshminarayanan2017simple}.
```

### 10d. Model › Span-extraction model of Pipelines 2 and 3 (after "... bobot \textit{epoch} 4--10 dirata-ratakan (\textit{weight averaging}).")

- Evidence: SQuAD 2.0 checkpoint +1.78 F1 [0.64, 2.91] over the general checkpoint with the same schedule; weight
  averaging +1.04 F1 [0.25, 1.82] over the selected epoch (experiment 14).
- Paper: SQuAD 2.0 adds over 50,000 unanswerable questions written to look answerable (Rajpurkar et al., 2018), the
  structure of IDK-MRC; English intermediate-task training, with SQuAD among the most useful tasks, improves
  XLM-R-large on other languages (Phang et al., 2020). Averaging weights finds wider optima that generalise better
  (Izmailov et al., 2018) at no inference cost (Wortsman et al., 2022).

```latex
SQuAD~2.0 memuat lebih dari 50.000 \q{} \unans{} yang ditulis agar tampak dapat dijawab~\citep{rajpurkar2018know},
struktur yang sama dengan IDK-MRC, dan pelatihan antara pada tugas bahasa Inggris seperti SQuAD meningkatkan
XLM-R-large pada bahasa lain~\citep{phang2020english}. Rata-rata bobot di sepanjang pelatihan menghasilkan optimum
yang lebih lebar dan generalisasi yang lebih baik tanpa biaya inferensi
tambahan~\citep{izmailov2018averaging,wortsman2022soups}.
```

### 10e. Model › Pipeline 1, Tahap 2: LLM pada bacaan mahasiswa (after the first sentence)

- Evidence: span-extraction model alone 40.9 on student passages, routing to the LLM +24.3; the span-extraction
  model loses 6.7 points on answers with culture-salient words (section 12; with the curated list Gemma is also
  slightly lower, section 12b).
- Paper: larger, more diversely pretrained models are more robust out of distribution (Hendrycks et al., 2020).
  The matching step exists because the metric scores exact spans and generative models paraphrase.

```latex
Model dengan \textit{pretraining} yang lebih besar dan beragam lebih tahan terhadap data di luar distribusi
pelatihan~\citep{hendrycks2020pretrained}; bacaan mahasiswa berada di luar distribusi data \textit{fine-tuning} \sem.
```

### 10f. Model › Pipelines 2/3, Duel dua rentang (after "... diajukan dua kali dengan urutan dibalik")

- Evidence: the choice changed on 17 of 249 validation pairs when the order was reversed.
- Paper: LLM judges favour one position; the recommended remedy is to swap the order and hide identities
  (Zheng et al., 2023).

```latex
... karena LLM sebagai penilai cenderung memihak salah satu posisi~\citep{zheng2023judging} ...
```

### 10g. New bib entries

rajpurkar2018know, phang2020english, conneau2020unsupervised, Lan2019, putri2022idk and wilie2020indonlu are already
in `references.bib`. Before merging, check two figures against the papers: Indonesian's size in CC-100 (Conneau et
al., 2020, appendix) and ALBERT-large vs BERT-large (Lan et al., 2019, Table 2).

```bibtex
@inproceedings{he2023debertav3,
  title = {{DeBERTaV3}: Improving {DeBERTa} using {ELECTRA}-Style Pre-Training with Gradient-Disentangled Embedding Sharing},
  author = {He, Pengcheng and Gao, Jianfeng and Chen, Weizhu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2023},
  url = {https://arxiv.org/abs/2111.09543}
}
@inproceedings{izmailov2018averaging,
  title = {Averaging Weights Leads to Wider Optima and Better Generalization},
  author = {Izmailov, Pavel and Podoprikhin, Dmitrii and Garipov, Timur and Vetrov, Dmitry and Wilson, Andrew Gordon},
  booktitle = {Proceedings of the Conference on Uncertainty in Artificial Intelligence (UAI)},
  year = {2018},
  url = {https://arxiv.org/abs/1803.05407}
}
@inproceedings{wortsman2022soups,
  title = {Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy without Increasing Inference Time},
  author = {Wortsman, Mitchell and Ilharco, Gabriel and Gadre, Samir Yitzhak and Roelofs, Rebecca and Gontijo-Lopes, Raphael and Morcos, Ari S. and Namkoong, Hongseok and Farhadi, Ali and Carmon, Yair and Kornblith, Simon and Schmidt, Ludwig},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  year = {2022},
  url = {https://arxiv.org/abs/2203.05482}
}
@inproceedings{lakshminarayanan2017simple,
  title = {Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles},
  author = {Lakshminarayanan, Balaji and Pritzel, Alexander and Blundell, Charles},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2017},
  url = {https://arxiv.org/abs/1612.01474}
}
@inproceedings{hendrycks2020pretrained,
  title = {Pretrained Transformers Improve Out-of-Distribution Robustness},
  author = {Hendrycks, Dan and Liu, Xiaoyuan and Wallace, Eric and Dziedzic, Adam and Krishnan, Rishabh and Song, Dawn},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year = {2020},
  doi = {10.18653/v1/2020.acl-main.244},
  url = {https://aclanthology.org/2020.acl-main.244/}
}
@inproceedings{zheng2023judging,
  title = {Judging {LLM}-as-a-Judge with {MT}-Bench and Chatbot Arena},
  author = {Zheng, Lianmin and Chiang, Wei-Lin and Sheng, Ying and Zhuang, Siyuan and Wu, Zhanghao and Zhuang, Yonghao and Lin, Zi and Li, Zhuohan and Li, Dacheng and Xing, Eric P. and Zhang, Hao and Gonzalez, Joseph E. and Stoica, Ion},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year = {2023},
  url = {https://arxiv.org/abs/2306.05685}
}
```

## 11. Where is the gold among the boundary candidates?

Full tables: [candidate_rank.md](candidate_rank.md) (script `candidate_rank.py`). Candidates are the mistake probe's
(section 2f); test gold read for analysis only. 1,480 test questions with a non-empty Pipeline 1 answer and
answerable gold.

- The gold is among the candidates for **89.9%**; Pipeline 1's answer is already exact for 75.1%.
- Rank of the gold under the probe: 1st 75.7%, **2nd 8.4%**, 3rd–10th 5.2%, absent 10.1%. Under the
  span-extraction model's probability: 1st 58.4%, 2nd 12.4%. The probe moves only 9 more questions to rank 1;
  the gold usually sits one place below, so the probe finds the region but cannot pick between the two nearest
  boundaries. This is why the oracle reaches 90.13 while the probe gains +0.24.
- Token cosine to the gold on wrong answers: Pipeline 1's answer 0.56, best candidate 0.78, other candidates
  0.41. Pipeline 1's answer is the closest candidate in only 14.7% of wrong cases.
- When the gold is absent (149), the answer is usually elsewhere in the passage (74 have cosine below 0.2): content
  errors, not boundary errors.
- The pre-gold pool shows the same pattern (gold present 89.0%, probe rank 1 for 74.5%).

## 12. Culture-salient tokens

Full tables: [culture_tokens.md](culture_tokens.md) (script `culture_tokens.py`).

- Lexicon: weighted log-odds (informative Dirichlet prior) of student passages vs IDK-MRC training passages,
  546 words with z ≥ 3. Top: adat, desa, warga, kayu, tradisi, upacara, kain, perahu, nasi, motif, batik, bumbu,
  tempe. The TF-IDF top 100 overlaps by 75. A lexical proxy: it also catches register words (sedangkan, sementara).
- Student passages, gold answer contains a culture-salient word: span-extraction model **−6.69** [−12.47, −0.93]
  and lower confidence (0.31 vs 0.38); Gemma +2.64 [−1.56, 6.88]; Pipeline 1 final +0.36. The weakness is the
  encoder's, and routing to the LLM removes it. *(Revised in 12b: with a curated list Gemma is also lower.)*
- IDK-MRC passages, same split: span-extraction model −16.21, Pipeline 1 final −11.00, where Pipeline 1 still
  relies on the span-extraction model.
- Caveat: answers with culture-salient words are about twice as long, so part of the gap is length (section 13).
- XLM-R tokenisation is not the cause: at matched training-corpus frequency, culture-salient words are split into
  fewer pieces than other content words.

### 12b. Curated culture list (2026-12-29)

Most of the 546 words are not cultural. A review sorted them into tiers
([culture_tiers_review.md](culture_tiers_review.md)): T1 specific concept 20, T2 culture-generic 54, T3 place or
ethnic name 17, T4 everyday or register word 455 (memakai, air, mencatat, menjelang). The 546-word list measures the
shift from Wikipedia-style to student writing, not culture as such. The review also picked 133 T1/T3 words from the
full student vocabulary that the z cut-off missed (songket, ulos, ngaben, subak, pempek, tongkonan).

Curated list: T1 and T3 seed words kept if in ≥ 3 student passages and in IDK-MRC passages at most a third as often.
This gives 65 T1 (batik, gamelan, reog, tumpeng, ...) and 24 T3 (bali, betawi, sasak, nias, ...). Rerun with
`culture_tokens.py --tiers T1` (also `T1,T3` and `T1,T2,T3`); tables in
[culture_tokens_T1.md](culture_tokens_T1.md), [culture_tokens_T1_T3.md](culture_tokens_T1_T3.md),
[culture_tokens_T1_T2_T3.md](culture_tokens_T1_T2_T3.md).

| list | student answers with such a word | span-extraction model gap | Gemma gap | Pipeline 1 gap |
|---|---|---|---|---|
| T1 (65) | 24 of 937 | −12.02 [−26.11, +3.33] | −4.54 [−20.08, +9.59] | −7.80 [−22.86, +6.25] |
| T1+T3 (89) | 36 | −0.89 [−14.54, +12.85] | −1.79 [−14.72, +9.52] | −4.17 [−16.32, +7.51] |
| T1+T2+T3 (143) | 72 | −3.17 [−12.99, +6.82] | −2.16 [−10.34, +5.65] | −2.81 [−10.88, +4.99] |

- Few answers contain such words (IDK-MRC: 2 to 14), so no score gap is significant.
- Gemma is lower too on every curated list. The earlier "Gemma +2.64" came from the broad list. Defensible: the LLM is
  hurt less than the span-extraction model on the T1 list, as a pattern only.

## 13. Interpretability of the span-extraction model (Kaggle, done)

Full tables: [interp.md](interp.md) (local join `interp_analysis.py`; kernel `naufalzafranfadil/pbm-mrc-36-interp` v1,
private T4, inference only, about 14 minutes; `kaggle_interp/run.py`). The kernel mounted the three Pipeline 1
checkpoints from `pbm-mrc-09-xlmr` and the test questions without gold; gold and the lexicon were joined locally.
Re-decoding reproduces experiment 09's top span for 99.5–99.8% of questions per seed.

- **Attribution (integrated gradients, seed 13).** Per word, culture-salient passage words get less attribution
  than other content words: ratio 0.77 on IDK-MRC passages, 0.86 on student passages. This holds inside the gold
  span too (student: 0.0130 vs 0.0176 per word). When the model picks a span, it relies less on the culture words
  in it. The question gets about 19% of the attribution in both segments.
- **Logit lens.** The answer forms only in the last layers: the gold start's probability stays near uniform until
  layer 18 and rises at layers 20–24. Culture answers are lower at every late layer (student, layer 24: 0.32 vs
  0.42; IDK-MRC: 0.63 vs 0.75) and settle slightly later (layer 21.6 vs 21.2 on student passages; 20.1 vs 19.4 on
  IDK-MRC). On student passages the model settles later than on IDK-MRC passages.
- **Same in all three seeds.** Probability of the exact gold span, culture minus other: −0.11, −0.09, −0.10 on
  student passages and −0.18, −0.19, −0.18 on IDK-MRC passages, all with CIs below zero. It is not seed noise.
- **Length is part of it.** Answers with a culture-salient word are about twice as long (student 4.7 vs 2.3
  words; IDK-MRC 13.9 vs 3.6). Matched on length, the gap stays for short student answers (1 word −0.16, 2–3
  words −0.13, n = 33/192 and 189/275) and mostly disappears at 4–6 words (−0.01). The same caveat applies to the
  behaviour gap in section 12.

Reading: on short answers the span-extraction model is less sure of where culture-specific answers start and end,
weights the culture words less, and decides later in the network. The LLM on student passages does not show this
gap (section 12), which supports routing student passages to the LLM. *(Revised in 13b.)*

### 13b. Same analysis with the curated list (2026-12-29)

`interp_analysis.py --tiers ...`, same Kaggle outputs, local CPU only. Tables in [interp_T1.md](interp_T1.md),
[interp_T1_T3.md](interp_T1_T3.md), [interp_T1_T2_T3.md](interp_T1_T2_T3.md).

| list | probability of exact gold span, culture − other, student (seeds 13 / 42 / 87) | mean answer words, culture / other | IG per-word ratio, culture / content (student; IDK-MRC) |
|---|---|---|---|
| T1 | −0.19 [−0.28, −0.07] / −0.14 [−0.25, +0.00] / −0.11 [−0.22, +0.01] | 3.4 / 3.3 | 0.88; 0.78 |
| T1+T3 | −0.11 / −0.05 / −0.05 (CIs cross 0) | 3.9 / 3.3 | 1.11; 1.12 |
| T1+T2+T3 | −0.14 / −0.12 / −0.09 (all CIs below 0) | 4.4 / 3.2 | 1.00; 0.76 |

- With T1 the answers are as long as the others (3.4 vs 3.3 words) and the gap is larger than with the broad list,
  so length does not explain it. By length (T1, student): 1 word −0.31 (n = 3), 2–3 words −0.13 (n = 15).
- Specific cultural concepts get less attribution per word (0.88 student, 0.78 IDK-MRC). Place names get average or
  more, which lifts the ratio for T1+T3.
- Revised reading: the span-extraction model is consistently less sure of exact boundaries when the answer contains
  a specific cultural concept, in all three seeds and not because of length. Score gaps on so few questions are too
  uncertain to call, and the LLM is hurt less, not unaffected.

## 14. Report edits for Part II (drafted 2026-12-29, in the report 2026-12-30)

**Name: Overhaul 2** (git tag `overhaul-2`). Decided 2026-12-30 as the final report; all later changes start from it.

Applied to `report/overhaul/udah_bener_itu_kok.tex` (12 pages plus references, checked locally); the separate
`_partII.tex` draft was removed. The six new bib entries from 10g are in `report/overhaul/references.bib`. The
submitted-version baseline agreed in #38 is commit 0aba284; diff against it to review.

Also fixed while applying: the duel item said Gemma 31B sees only the two spans. Per Aldo's review (#38), Gemma
reads the passage, the question and the two spans without their source.

Added:
- 10a, 10b, 10d, 10e, 10f as one sentence each, shortened from the drafts above.
- Probe paragraph: the vague "Kandidat yang benar biasanya sudah ada" becomes the numbers from section 11 (gold
  among candidates 89.9%, probe rank 1 75.7%, rank 2 8.4%).
- New paragraph "Kata budaya" after the probe (section 12b/13b, T1 list): 24 questions, lower exact-span
  probability in all three seeds (0.11–0.19) at equal answer length, IG weight 0.88, score gaps not significant,
  Gemma also slightly lower.
- Conclusion: interpretability of culture tokens is no longer future work; "interpretabilitas LLM" is.
- AI declaration: Claude Sonnet also grouped the culture words.

Cut to stay at 12 pages (page 12 is bounded by a table on page 11, so only some cuts count; each cut below was
tested and is needed, others were put back):
- 10c (ensemble citation) left out: the seed table in 7.4 already shows the variance reduction.
- Tahap 2: the "pada tahun 1945" matching example.
- Hasil negatif: Opus sentence shortened (drops "Opus lebih baik tanpa selector ... 83,39 vs 82,32").
- Ablation paragraph: "Aturan daftar yang ditolak validation set memang merugikan di uji."
- Probe paragraph: examples of convention features ("hampir", "kali") and "kedua" dropped.
- Figure widths: pipelines 0.9 → 0.8, error-type heatmap 0.72 → 0.56 (labels still legible, but small; keeping 0.72
  needs about two lines cut elsewhere on pages 9–12, not tested).

### 14b. More technical justification (2026-12-30, in the report)

Added at the text each supports (citations checked against arXiv, the Hugging Face card or Crossref):
- Urutan pekerjaan: mDeBERTa-v3's design (disentangled attention, ELECTRA-style replaced token detection,
  gradient-disentangled embedding sharing), +3.6% over XLM-R-base on XNLI (He et al., 2023), but an 86M-parameter
  backbone (model card), far below XLM-R-large.
- Section 3 (routing): softmax-based abstention is unreliable out of domain, and calibration that sees
  out-of-domain behaviour helps (Kamath et al., 2020); ShiftDev plays that role.
- Pipelines 2/3 intro: LLMs answer better and more factually when given other models' outputs, even weaker ones
  (Mixture-of-Agents, Wang et al., 2024; multiagent debate, Du et al., 2023).
- Agreement skip (576 questions): like LLM cascades that only escalate inconsistent answers to the stronger model
  (Yue et al., ICLR 2024).
- Tahap 4 selector: choosing between models' outputs with a second model is stacking (Wolpert, 1992).
- Model-weight footnotes (Hugging Face) at first body mention; deepset citation fixed to the large checkpoint;
  Aldo's vertical margin (2.05 cm).

Cut to fit: BiDAF hyperparameters, the causal caveat in the abstain paragraph shortened, the "larger LLM did not
help" sentence in the conclusion, boundary-feature encoder clause (as in Aldo's version), refiner and probe
wording, API limitation shortened, "24.743 kandidat".
- Tahap 4 selector and mistake probe: like the calibrator in selective QA, a small classifier over the QA model's
  softmax probabilities and answer length (Kamath et al., 2020, a scikit-learn random forest; logistic regression and an
  MLP were slightly worse). Hidden-state probing papers (Alain and Bengio; Belinkov) are not cited: our probe reads
  outputs, not representations. Cut to fit: "membatalkan pemangkasan" from the probe's list of edits.
