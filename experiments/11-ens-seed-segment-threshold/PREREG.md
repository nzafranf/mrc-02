# 11 · ens · seed segment threshold: pre-registration

Written 2026-12-13, after 09 and 10 were scored and before any 11 number was computed.

## Why this experiment
10 showed two problems with the 09 XLM-R reader on student-style questions (shift-dev): it abstains on about half of
them although 84 to 88% are answerable, and its three seeds, within 0.9 points of each other on validation, differ by
up to 20 points there. On the test set the same reader abstains on 64% of the questions on new passages. 11 tests
two cheap fixes that need no training: averaging the seeds, and a separate no-answer threshold for new passages.

## Segments
`mrc.test_segments.segmenter()` tags a question "idk" when its passage is in public IDK-MRC, else "new". It reads
passages only, never answers. Counts: test 838 idk / 1097 new; val_tune 945 / 46; val_report 962 / 50;
shift_dev_tune 0 / 103; shift_dev_report 0 / 100. (All 96 "new" validation questions are answerable.)

## Methods
- Single: one XLM-R-large seed from 09; seed 87 is the one with the best val_tune score.
- Ensemble (ENS): per seed and question, softmax over the null score and the top 20 span scores; average the
  probabilities of identical character spans over the 3 seeds (a span missing from a seed's list counts 0); answer =
  span with the highest average; no-answer score = average null probability minus that span's average probability.
- Thresholds. Global: one threshold chosen on val_tune (all of it). Segment: "idk" questions use the global
  threshold; "new" questions use a threshold chosen on shift_dev_tune. Both maximise the official score.
- Four systems: S87, S87+seg, ENS, ENS+seg. No other variant is tried before the report numbers are read.

## Evaluation
- val_report (1012) and shift_dev_report (100); nothing is chosen on them.
- Test proxy = (838 x score on val_report's idk questions + 1097 x score on shift_dev_report) / 1935, weighting each
  segment by its share of the test.
- Paired, passage-clustered bootstrap (10000) for each comparison below.

## Expectations
- H1. ENS scores at least the mean of the three single seeds on both val_report and shift_dev_report.
- H2. The segment threshold raises ENS on shift_dev_report by at least 3 points, with the 95% CI above 0.
- H3. ENS+seg has the highest test proxy of the four systems; it then becomes the first test submission.
Reported descriptively, no expectation: the share of test "new" questions each system leaves unanswered (the brief
caps unanswerable at 20%).

## Limits
The new-segment threshold is set on 103 Sonnet-written questions; it may not transfer to student-written ones.
The test score from one submission is the only check of that, and it is reported whatever it is.
