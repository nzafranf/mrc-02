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

## Reproduction

Run at repository root after experiment 14. Use the same pinned tokenizer revision
throughout. The source script stages only training and validation files. Check that
the CLI account owns both private Kaggle datasets before starting a new training job.
Download the existing outputs to skip retraining. The folder name encodes the seed.

~~~sh
e=experiments/18-xlmr-seeds
p=.venv/bin/python
$p -B "$e/test_alignment.py"
$p -B "$e/stage_seeds.py"
# To retrain in separate private GPU sessions
for s in seed13 seed87; do
  kaggle kernels push -p "$e/build/$s"
  kaggle kernels status "aldofhrzy/pbm-mrc-aldo-$s"
done
~~~

After the private GPU jobs finish, retain only the inference weights, configuration,
logs, validation predictions and logits. Keep all test processing local.

~~~sh
e=experiments/18-xlmr-seeds
p=.venv/bin/python
mkdir -p "$e/out/seed42"
kaggle kernels output aldofhrzy/pbm-mrc-aldo-full --page-size 100 --file-pattern 'full/squad/average\.pt$' -p experiments/14-xlmr-full/out
ln -s "$PWD/experiments/14-xlmr-full/out/full/squad/average.pt" "$e/out/seed42/average.pt"
for s in seed13 seed87; do
  kaggle kernels output "aldofhrzy/pbm-mrc-aldo-$s" --page-size 100 --file-pattern '.*(\.json|\.jsonl|\.npz|\.txt|deploy\.pt)$' -p "$e/out"
done
export TOKENIZERS_PARALLELISM=false VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-sync --with protobuf python -B "$e/logits.py" --folder "$e/out/seed42" --device mps --save-half
$p -B "$e/compare_seeds.py" --recheck
$p -B "$e/compare_seeds.py"
~~~

The three archives must agree on the checkpoint revision, IDs, padding mask, window
order and context offsets. The script checks the decoded spans against each reader's
raw predictions. For the primary method, average the three start scores and the
three end scores at each aligned token. Decode with the original top 20 boundary
positions and maximum length of 30 subwords. Keep a separate threshold per held-out
fold. The alternative verifier receives three proposals, with the same C = 0.1 as
experiment 14. Its ablation removes the initial lowercase and space-before-? features.

## Seed 42 precision check

[Validation recheck](recheck.json). The averaged weights from experiment 14 were
converted to FP16 for local inference. Nine raw best spans differed from the original
CUDA run, but all 2,003 final answers agreed after fold-specific calibration. Both
scored 84.78 F1. The threshold refitted on all validation examples shifted from
0.8020172 to 0.7707825. Use each model's own threshold. The tokenizer library printed
a Mistral regex warning. XLM-R's validation window order and offsets were identical
to the archived frozen reader. Local test inference with this model produced
1,935 rows, of which 676 are blank. The course parser accepted the archive.
