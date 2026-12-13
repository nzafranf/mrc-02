# Experiment 17 · How robust is the decision to leave a question blank?

The median question has 38 characters in validation and 60 in the unlabeled test set.
Only 169/2,003 validation questions have 60 or more characters, against 976/1,935 on test.
This prompted a robustness analysis. We do not estimate a test F1, infer a target blank
rate or train a classifier on the test file. No other question is used to answer a question.
As in [Kamath et al.](https://aclanthology.org/2020.acl-main.503/), we examine whether
a reader's confidence is reliable under a change of domain. Our task and metric differ.

## Plan before scoring

1. Summarize the differences in length, capitalization, spacing and blank rates locally.
   Report on the original validation set and the subset of naturally longer questions.
2. Preserve references and paragraphs. For the first intervention capitalize the first
   character, trim whitespace, and remove spaces before the final question mark. For the
   second, add “Berdasarkan informasi dalam teks, jawab pertanyaan berikut. ” to the
   first intervention. This tests sensitivity to extra tokens. It cannot reproduce the
   semantics or the frequency of missing answers in another domain.
3. Compare the fixed average of experiment 16, the frozen English SQuAD2 reader, and a
   fixed mixture of their start and end logits (75% adapted and 25% frozen). They share
   the first 18 layers. Check whether a linear verifier over the two readers and their
   mixture benefits from direct typography inputs. Compare to dropping both style bits
   and to training the latter verifier with all three views per training question at
   one third weight each. Use the same C = 0.1 as in experiment 16.
4. Use five grouped folds. All versions of a given passage belong to the same fold.
   Fit thresholds on original questions in the four training folds only. Estimate the
   model selection procedure on held-out folds, choosing among the alternatives on four
   inner folds by mean token F1 over the three views. Compare to unmodified validation
   F1 separately. Results are exploratory because of prior validation analysis. All
   models use only original text when applied to the unlabeled file.

## Observations

Use the GPU output downloaded in [experiment 16](../16-cached-xlmr/summary.md).

~~~sh
.venv/bin/python -B experiments/17-robustness/evaluate_views.py --val-dir experiments/16-cached-xlmr/out/replication/robust
~~~

[Held-out F1](metrics.json) in percent. Flips count changes between a blank and
a nonempty answer when adding the prefix and normalizing the question.

| System | Original | Normalized | With prefix | Flips |
|---|---:|---:|---:|---:|
| Frozen | 70.85 | 70.29 | 69.46 | 100 |
| Adapted | 81.36 | 80.46 | 72.26 | 373 |
| Mixed logits | 80.98 | 79.98 | 75.68 | 238 |
| Verifier with typography | 81.29 | 80.13 | 71.82 | 375 |
| Verifier without typography | 81.50 | 80.41 | 72.32 | 361 |
| Augmented verifier without typography | 80.91 | 80.20 | 78.48 | 195 |

The inner procedure chose augmentation in all five folds. It recovered 6.17 F1 points
relative to the plain verifier under the prefix intervention but lost 0.60 on the original
questions. The extra style indicators did not improve the plain verifier here. A fixed
prefix probes one perturbation and does not establish performance on unseen questions.
