# 19 · span refiner: pre-registration

Written 2026-12-19, before any refiner is trained and before any val number for it exists.

## Question
After #4 (82.17; EM 77.16, F1 87.18) the EM-F1 gap is 10.0 points, the largest on the leaderboard. 17's trim fixed
too-long LLM answers on val (+6.94) but changed only 56 test answers (+0.23), because its containment snap needs the
passage-level reader to be confident, and on student passages it is not (median probability 0.001). Can a model
trained only to cut an over-long span back to the gold convention, given the question, the passage and the marked
region the LLM chose, fix boundaries where the reader is unsure?

## Refiner
- Data: raw train (IDK-MRC-derived, 4491 answerable questions; already used to train the 09 readers; no val or
  test gold). For each question, two training examples, seed 0:
  - 25%: the region is the gold span itself (the model must learn to keep correct answers);
  - 75%: the gold span widened by whitespace tokens of its own passage: half of these by random counts on the left
    and right (each from {0, 1, 2, 3, 5}, not both 0), half by extending one or both sides to the nearest comma,
    semicolon or sentence end; at most 40 tokens in total.
  The region is marked in the passage with « and » and the gold answer stays the target.
- Model: XLM-R large fine-tuned with 04's plm_qa.py (lr 1.5e-5, batch 8 x 2, 3 epochs, seed 13), epoch chosen on
  val_tune's marked Gemma answers with the official score. One Kaggle GPU kernel.
- Inference: the passage with Gemma's grounded answer marked; the output is the highest-scoring of the top-20 spans
  that lies inside the marks; its probability is the softmax over the null score and the top-20 scores.

## Systems (on non-empty Gemma answers)
- **S**: 17's trim (the current system, #3 and #4).
- **R(θ)**: the refiner's span when its probability is ≥ θ, else S. θ ∈ {0, 0.3, 0.5, 0.7, 0.9}, chosen on val_tune.

## Expectations (val_report non-empty Gemma answers; paired, 10000 passage-clustered resamples)
- **G1 (primary)**: R(θ) beats S on the IDK-MRC-segment questions, 95% CI above 0.
- **G2**: R(θ) does not lose on the new-segment (student) questions: point estimate ≥ 0 (35 questions; seen during
  17's design).
- **G3**: on questions where 17's containment snap does not fire (the situation of most test student answers),
  R(θ) beats S: point estimate > 0.
- Reported: EM and F1 separately; shift_dev_tune / shift_dev_report (Sonnet-written gold); the refiner on raw
  Gemma answers vs on S's output.

## Test submission rule
If G1 holds and G2's and G3's point estimates are as stated, #5 = #4 with R(θ) replacing S on the non-empty Gemma
answers of new-segment test questions (the IDK-MRC segment stays as in #4) is built and offered for submission.
The script prints the number of changed answers k and the bound 100 x sqrt(k) / 1935. Otherwise nothing is submitted.
