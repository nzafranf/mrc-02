# 10 · Aldo’s Kaggle experiments

The team’s earlier screen (08) informed the choice of XLM-R-large. These runs are separate from that screen.
All three private scripts run under `aldofhrzy` and mount `aldofhrzy/pbm-mrc-proj`.
The kernels verify SHA-256 against the local train, dev and official validation splits. No test split is bundled.
The original IndoBERT weights for the local calibration comparison are from experiment 04.

## 1. Questions and design

- Do spaces before a final question mark and initial lowercase letters change abstention?
  The two indicators are deliberately surface-level. Their value may change with editorial conventions.
- Can residual self-attention connect evidence across a paragraph? This is a four-head adaptation of
  [Clark and Gardner](https://aclanthology.org/P18-1078/) on the [BiDAF](https://arxiv.org/abs/1611.01603)
  implementation from 03. The three variants differ only in the indicated model options. They all use seed 42,
  eight epochs, batch 32 and Adam at 0.002. We pick the epoch at dev threshold 0.5, then search for the dev F1
  threshold using all raw candidate spans. The older 03 model blanked some spans before threshold selection.
- Does XLM-R-large perform well after three epochs with internal dev selection? Train all weights on 6,435
  questions. Select epoch and threshold on 803 dev questions. The official validation set was previously used
  in the 08 model screen. Treat it as development evidence.
- Can smaller regional chat models return exact substrings? Compare
  [SeaLLMs](https://huggingface.co/SeaLLMs/SeaLLMs-v3-1.5B-Chat) and
  [SEA-LION](https://huggingface.co/aisingapore/Qwen-SEA-LION-v4-4B-VL) on the same fixed 1,000 IDs as
  experiment 07. Both use a text-only zero-shot Indonesian prompt, greedy decoding and a 32-token cap.
  Invalid outputs become empty predictions and count separately from explicit abstentions.

## 2. Reproduce from the repo root

Use the authenticated Kaggle CLI on PATH and the locked environment. The existing private dataset must have
the three matching processed splits. Keep the released `scoring_script.py` in the directory above the repo.
Calling push.py without `--push` only builds the single-file Python script and metadata locally.
Run up to two GPU jobs concurrently on this account. Wait for a free slot before starting the third.

```sh
e=experiments/10-aldo-kaggle
.venv/bin/python "$e/push.py" xlmr --push
.venv/bin/python "$e/push.py" bidaf --push
# After one job finishes
.venv/bin/python "$e/push.py" sea --push
```

For each job, set `job` to `bidaf`, `xlmr` or `sea`. Pull the output only after COMPLETE.
The Kaggle log, raw predictions and weights stay under the ignored out directory. The scoring step checks
the exact sample order and passage grounding. It stores aggregate results in `runs/`.

```sh
job=bidaf
kaggle kernels status "aldofhrzy/pbm-mrc-aldo-$job"
kaggle kernels output "aldofhrzy/pbm-mrc-aldo-$job" -p "$e/out"
.venv/bin/python -B "$e/score.py" "$job"
```

For the calibration ablation, use the seed 13 prediction files from 04 and the new XLM-R output.
Both logistic regressions use L2 regularization, C=1 and a fixed 0.5 cutoff after fitting to internal dev.
The text candidate stays fixed between the two conditions.

```sh
kaggle kernels output aldofhrzy/pbm-mrc-indobert-full \
  --file-pattern 'seed13/preds_(dev|official_val)\.jsonl$' -p experiments/04-plm-indobert/kaggle/out/aldo-existing
.venv/bin/python -B "$e/calibrate.py" indobert
.venv/bin/python -B "$e/calibrate.py" xlmr
```

## 3. Evidence

The course score is 100 times the mean of exact match and token F1. Differences use 5,000 paired bootstrap
samples of validation passages with seed 42. These intervals describe sampling variation within a single run.
The dev F1 column uses the original repository evaluator after threshold selection.

| Model | Best epoch | Dev F1 | Validation EM | Validation F1 | Course score | HasAns F1 | NoAns acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiDAF control | 8 | 54.99 | 41.19 | 44.39 | 42.79 | 16.16 | 94.59 |
| BiDAF + typography | 8 | 58.73 | 42.79 | 47.47 | **45.13** | 22.53 | 91.82 |
| BiDAF + self-attention | 6 | 56.79 | 41.84 | 45.84 | 43.84 | 22.71 | 86.96 |
| IndoBERT margin | — | — | 61.56 | 69.40 | 65.48 | 60.37 | 85.44 |
| IndoBERT margin + typography | — | — | 62.41 | 70.35 | 66.38 | 60.85 | 87.24 |

[BiDAF metrics and training histories](runs/bidaf/metrics.json) · [IndoBERT calibration](runs/indobert/calibration.json)

The BiDAF typography advantage over the matched control was +2.34 points (95% CI +1.03 to +3.68).
Self-attention gained 1.05 points (−0.26 to +2.37). All 2,003 local CPU decisions of the typography model
matched the Kaggle GPU decisions. Disabling the two explicit indicators on the trained model changed 211
answers and reduced the score to 42.46. Character inputs still encode capitalization.
IndoBERT gained 0.90 points (−0.03 to +1.80). Its interval includes zero.

## 4. Qualitative checks

- “Apa warna bendera Italia ?” has the reference “merah, putih, dan hijau”. The control abstained.
  The typography model copied the exact answer. Masking the space cue restored abstention.
- “Kapan Perang Dunia I terjadi?” received “28 Juli 1914” from the control and typography models.
  The attention model captured the full reference “28 Juli 1914 sampai 11 November 1918”.
- “berapakah luas provinsi Aceh?” has the reference “5.677.081 ha”. Typography selected industrial land
  (3.928 ha) and attention selected plantations (800.553 ha). All three quantities have the same unit.
- “Hari apa Telegrafi dibuat pertama kali?” is unanswerable. The typography model copied “Baron Schilling”
  near the verb about making the telegraph, though the passage gives no day. Neither cue is active here.


## 5. Completing the remaining kernels

Once the CLI has downloaded all files, these commands score the remaining jobs, write the LaTeX results
tables for the next report build, and export the XLM-R test archive locally. Use the same root and Python
environment as above. Set the device to cpu on hosts without an Apple GPU. The optional --wait-download flag
expects a separate CLI downloader and waits for the local log file written at the end of the download.

```sh
.venv/bin/python -B experiments/10-aldo-kaggle/finish.py sea
.venv/bin/python -B experiments/10-aldo-kaggle/finish.py xlmr --device mps
.venv/bin/python -B experiments/10-aldo-kaggle/check_submission.py experiments/global/submissions/official_test/aldo/*.zip
(cd report/latex && tectonic -X compile --keep-logs --outdir build main.tex)
cp report/latex/build/main.pdf report/main.pdf
```

The retained private runs are [BiDAF](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-bidaf/version/1),
[XLM-R](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-xlmr/version/4) and
[SEA models](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-sea/version/3).
Earlier XLM-R versions 1–3 and SEA versions 1–2 were canceled in the queue before training.
The GPU runs used the same scripts after restart.

## Southeast Asian language models

[Results on the same 1,000 questions](runs/sea/metrics.json) include 640 with answers and 360
without. SeaLLMs achieved 35.90 EM and 39.69 F1. SEA-LION reached 52.70 EM and 66.42 F1.
The [matched comparison](runs/sea/matched.json) gives 73.40 EM and 80.35 F1 for experiment 13
with the adapted base reader. Run sea_compare.py after generating all three sets of predictions.

Of the 773 invalid SeaLLMs generations, 285 were for unanswerable questions and earned full
credit after being mapped to the empty answer. Only one generation explicitly abstained.
SEA-LION produced 57 invalid outputs, including 11 on unanswerable questions. It explicitly
abstained 285 times. Invalid generations confound interpretation of no-answer accuracy.
Neither generative model replaces our extractive readers under this prompt and decoding policy.

## Collecting private evaluation files

The collector polls only the specified private kernels and downloads predictions, metrics
and feature arrays on completion. It skips model weights. The optional --start-full-on-slot
flag takes the SHA-256 of the reviewed experiment 14 script. It makes a single private
kernel launch attempt when either existing GPU job finishes, only if the target kernel is
absent. Leave the flag out for read-only monitoring.

~~~sh
.venv/bin/python -Bu experiments/10-aldo-kaggle/collect.py transfer mmbert adapt confidence xlmr sea
~~~

## Completed XLM-R-large run

[GPU version 4](https://www.kaggle.com/code/aldofhrzy/pbm-mrc-aldo-xlmr/version/4)
trained all layers on the 6,435 internal training questions. Epoch 3 was selected
on internal dev. The [validation scores](runs/xlmr/metrics.json) on 2,003 questions
are 72.79 EM and 80.57 F1. [Logistic calibration](runs/xlmr/calibration.json)
using the span margin alone scored 80.55 F1. Adding typography yielded 80.80.
The gain is small. Experiment 17 shows why style changes deserve separate testing.
