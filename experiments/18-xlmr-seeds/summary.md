# Experiment 18 · Replicating the strongest XLM-R-large reader

## Fixed before the additional training runs

Experiment 14 yielded 84.785 released F1 for the fixed average of epochs 4 through 10
of the SQuAD2-initialized reader. This result informed the choice of architecture and
training schedule for replication, so all validation comparisons remain exploratory.
We use seeds 13, 42 and 87, consistent with experiment 04. Seed 42 is reused directly
from experiment 14. Each other seed gets a fresh private Kaggle job, the same full 8,042
training questions, validation for evaluation only, and the same model revision and
optimizer settings. The published Indonesian data and test labels are never training inputs.
No competition data is mounted from Kaggle and no unlabeled test question leaves the Mac.

Compare individual averages, a uniform arithmetic average of aligned start and end
logits, and an F1 verifier over the readers' proposals. Use the same five grouped
validation folds as experiment 14. Calibrate thresholds separately inside each fold and
report clustered paired differences from seed 42. Keep all three seeds even if an
individual validation score is lower. The primary comparison is the equal logit mean.
Use the original course scorer. Show the repository scorer separately. Report original
epoch-averaged predictions as well as any numerical differences from inference with
the reduced-precision deployment checkpoint. Refit only the decision rule on validation
after model selection, for local inference on the unlabeled split.
