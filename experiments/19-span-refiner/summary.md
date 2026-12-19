# 19 · span refiner: summary

## Question
17's trim needs the passage-level reader to be confident, so it barely acts on student passages (56 test changes,
+0.23). Can a model trained only to cut an over-long marked span back to the gold convention do better, including
where the reader is unsure?

## Method (PREREG.md, written before training)
- XLM-R large fine-tuned (04's plm_qa.py, 3 epochs, seed 13, one Kaggle GPU kernel) on 8982 examples built from
  the 4491 answerable raw-train questions: the gold span widened by random token counts or to the nearest comma or
  sentence end (27% left unwidened), marked « ... » in the passage, with the gold as target.
- Inference: Gemma's grounded answer marked in its passage; output = best top-20 span inside the marks.
- R(θ): the refiner's span when its probability ≥ θ, else 17's S. θ chosen on val_tune.

## Results
val_tune: S 74.23; R(θ) 73.07 (θ = 0) to 74.17 (θ = 0.9). θ = 0.9 was selected, so the refiner acts only where it is
very sure. On its own (θ = 0) it lifts raw Gemma answers from 67.56 to 73.07: it does learn to trim, but not better
than S.

| val_report part | n | S (#4) | R(0.9) | R − S [95% CI] |
|---|---|---|---|---|
| IDK-MRC | 600 | 77.30 | 77.44 | +0.14 [−0.90, 1.22] |
| new (student) | 35 | 82.11 | 75.68 | −6.44 [−14.66, −0.23] |
| where 17's snap does not fire | 509 | 77.24 | 77.51 | +0.27 [−0.37, 0.95] |

Shift-dev: +0.74 and −0.79, 2 changes each. **G1 failed, G2 failed, G3 held (point estimate only). No submission.**

## What it shows
The examples where R and S differ are mostly the refiner restoring an article or head noun that S's snap removed:
"suatu bidang ..." , "seorang imam ...", "gereja-gereja Afrika-Amerika", "pertengahan Juni 1945". The gold goes both
ways on exactly these patterns: "seorang imam misionaris ..." keeps the article, "bidang yang meneliti ..." drops
"suatu"; "gereja-gereja Afrika-Amerika" keeps the head noun, "Trisuci Waisak" drops "Hari Raya". A model trained on
IDK-MRC learns the average convention and becomes cautious (θ = 0.9) because the individual cases are not
predictable from the text. So the remaining partial matches after S are largely annotation variance, not a
systematic boundary error that a better model could learn. This bounds what further span work can recover with
IDK-MRC-style supervision.

## Limitations
- One seed and one training-set design (widening by tokens and clause edges); a refiner trained on real LLM
  over-long answers (e.g. Gemma on train passages) might learn other patterns, at API cost.
- The 35 val-new questions behind G2 are few; the −6.44 rests on 4 changed answers, all losses.
