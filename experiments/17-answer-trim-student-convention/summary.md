# 17 · answer trim to the student span convention: summary

## Question
#2 has the leaderboard's largest EM-F1 gap (76.49 / 86.15; top team 78.97 / 85.46). On the 96 val questions from
the test's student population, Gemma's partial matches are almost all too long (24 of 29), with the gold inside the
answer in 26. Can Gemma's answers be trimmed to the gold convention so partial matches become exact?

## Method (PREREG.md, written before run.py)
- **C(τ), containment snap**: if one of the reader's top-20 spans lies strictly inside Gemma's answer with
  probability ≥ τ, output the most probable such span. Gemma picks the content, the reader picks the edges (the
  reader was trained on IDK-MRC gold, which uses the minimal-span convention).
- **Rules**, each tested on its own: cite (delete `[n]`), paren (delete a trailing parenthetical), lead (delete
  leading tahun+number, sekitar, kira-kira, kurang lebih, alm., sejenis, pada, di, oleh, sebagai), list (first item
  for who / where / num).
- τ and the rules were selected on val_tune; confirmed on val_report (10000 passage-clustered resamples).

## Results
Selected on val_tune: τ = 0.5 (the largest value on the grid; see limitations), rules cite, paren, lead; list
rejected (8 wins, 56 losses).

| set (non-empty Gemma answers) | n | baseline score / EM / F1 | S score / EM / F1 | diff [95% CI] |
|---|---|---|---|---|
| val_report IDK-MRC segment (clean) | 600 | 70.36 / 61.00 / 79.71 | 77.30 / 71.67 / 82.93 | **+6.94 [4.64, 9.31]** |
| val_report new segment (student, seen in design) | 35 | 66.10 / 51.43 / 80.78 | 82.11 / 74.29 / 89.94 | +16.01 [4.26, 28.62] |
| shift_dev_tune (Sonnet gold) | 90 | 85.84 | 85.00 | −0.83 [−4.73, 2.92] |
| shift_dev_report (Sonnet gold) | 84 | 83.33 | 83.89 | +0.56 [−1.80, 2.86] |

E1, E2 and E3 held. The gain is mostly EM (+11.34 EM, +3.54 F1 on all of val_report's population).

**Convention profile on val_report, IDK-MRC part (each operation alone, exact sign test):**

| operation | changed | wins / losses | p | mean change |
|---|---|---|---|---|
| containment snap C(0.5) | 118 | 85 / 26 | < 0.0001 | +6.76 |
| lead | 41 | 34 / 2 | < 0.0001 | +3.56 |
| paren | 13 | 8 / 4 | 0.39 | +0.57 |
| cite | 5 | 2 / 3 | 1.00 | −0.17 |
| list | 61 | 8 / 47 | < 0.0001 | −4.29 |

The words "lead" removes are mostly "tahun" before a year (26) and "sekitar" (7). Gold spans keep the core noun
phrase or number and drop the year marker, approximations and leading prepositions. They do **not** reduce a list
to its first item: "list" is significantly harmful, so annotators keep enumerations whole.

**Unlike 13**, the trim does not hurt on shift-dev. 13's snap could jump to a reader span outside Gemma's answer;
containment never leaves it, and the τ gate keeps it off where the reader is unsure.

## Test
Pre-registered rule met, so 17_trim (#3) was built: `experiments/global/submissions/official_test/17_trim/`
(gitignored). Only 56 of 927 non-empty new-segment answers change (44 by C, 12 by rules): on student passages the
reader is rarely confident (median probability of a contained span 0.001), so the τ = 0.5 gate seldom fires. At val's
gain per changed answer (0.32 to 0.56) the expected test change is about +0.9 to +1.6, against a noise bound of 0.39.

**Test score (#3, 2026-12-19): 81.55 / EM 76.85 / F1 86.26**, +0.23 over #2 (EM +0.36, F1 +0.11). Positive and
mostly EM, as on val, but below the 0.39 noise bound and well below the +0.9 to +1.6 expected: about +0.08 per
changed answer against 0.32 to 0.56 on val. Val's per-answer gain does not transfer fully to the student segment.

## Limitations
- τ landed on the edge of its grid (0.5), so a higher value might be better; it was not extended after the fact.
- The val-new half used as E2 was inspected while designing the rules, so it is not clean held-out data.
- val_report had been used once before for 13's related boundary module.
- The test's new segment changes far less than val (6% vs 22%), so most too-long answers there remain. A reader
  adapted to student passages, or a Gemma "shortest span" re-ask, would be the next step.
