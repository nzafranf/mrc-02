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

## Replication results

[Seed 13](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-seed13/version/2) and
[seed 87](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-seed87/version/2) ran on
private Kaggle GPUs after a single restart of each queued first version. No running
job was cancelled. For seed 42 we used local Apple MPS inference. For both new seeds
we used the validation logits produced on CUDA with the FP16 weights. In one example
for seed 13, the local decoder broke a tie differently. The code checks both the null
margin and score and independently verifies that the archived span attains that score.

[Results on held-out validation passages](metrics.json) in percent. The first three
scores are from the course script. The last applies the repository scorer to the
same answers. The primary comparison was fixed in commit 4b0487b before training.

| FP16 reader | EM | F1 | Mean | Repository F1 |
|---|---:|---:|---:|---:|
| Seed 13 | 77.48 | 84.98 | 81.23 | 84.83 |
| Seed 42 | 77.28 | 84.78 | 81.03 | 84.53 |
| Seed 87 | 77.13 | 84.41 | 80.77 | 84.15 |
| Verifier without typography | 77.28 | 84.92 | 81.10 | 84.66 |
| Verifier with typography | 77.43 | 85.02 | 81.23 | 84.76 |
| Equal logit mean | **78.23** | **85.55** | **81.89** | **85.30** |

Before FP16 packaging the original validation F1 scores were 84.98, 84.78, 84.46
for seeds 13, 42, 87 respectively. Recalibrating changed three final predictions
for seed 87 and none for either other seed. The three-seed mean gains 0.76 F1
over seed 42 (95% paired context bootstrap interval −0.01 to +1.59, 67 improved,
51 worse). The interval includes no change. On questions with answers, F1 goes
from 79.89 to 81.32. False abstentions fall from 69 to 47. On unanswerable
questions accuracy drops from 93.48 to 93.07. The verifier adds little from
explicit typography. Our preferred local model is the equal logit mean.

[Secondary diagnostics](diagnostics.json) compare a fixed zero margin with calibration.
The former reaches 85.50 F1 and 78.28 EM. Calibration changes 20 predictions and
increases F1 by 0.05 points. For local use, refitting the threshold on all validation
examples yields 4.3996377 and in-sample F1 85.71. The held-out result above uses
the actual fold choices. The 1,935 unlabeled questions play no part in calibration.

~~~sh
.venv/bin/python -B experiments/18-xlmr-seeds/diagnostics.py
e=experiments/18-xlmr-seeds
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file data/processed/official_val.jsonl --pred "$e/out/mean_oof.jsonl" --as-is --out "$e/out/held_out.csv" >/dev/null
.venv/bin/python -B ../scoring_script.py data/processed/official_val.jsonl "$e/out/held_out.csv"
~~~

## Local predictions

After validation, use the same FP16 weights for sequential inference. Test logits remain
on the local computer. The instructions below assume that the tokenizer files are cached.

~~~sh
e=experiments/18-xlmr-seeds
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
for s in seed42 seed13 seed87; do
  uv run --no-sync --with protobuf python -B "$e/logits.py" --folder "$e/out/$s" --device mps --batch 4 --splits test
done
.venv/bin/python -B "$e/compare_seeds.py" --export mean
e=experiments/18-xlmr-seeds; o=experiments/global/submissions/official_test/aldo
.venv/bin/python -B experiments/global/run.py mrc.make_submission --split-file ../test.jsonl --pred "$e/out/mean_test.jsonl" --as-is --zip --out "$o/xlmr_squad_mean.csv"
.venv/bin/python -B experiments/10-aldo-kaggle/check_submission.py "$o/xlmr_squad_mean.zip"
~~~
