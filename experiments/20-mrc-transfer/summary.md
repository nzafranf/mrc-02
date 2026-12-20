# Experiment 20 · Combining an open-weight reader with the XLM-R ensemble

Aldo · aldo/20-mrc-transfer · 20 December 2026

## Question and protocol

Can an instruction model answer passage paraphrases while the trained span reader
protects accuracy on the original validation distribution? The team recorded 82.17
on test for a different system on the report branch. Its private test and validation
predictions are unavailable. This experiment makes no estimate of test score or rank.

* Reuse experiment 18's fixed three-seed XLM-R-large SQuAD2 mean at margin zero.
  The encoder represents each question and passage as contextual subword vectors.
  Start and end projections give logits for literal spans and a null answer.
  Seeds 13, 42 and 87 were fine-tuned on the full course training set, averaging
  epochs 4–10. Earlier work used official validation for exploration.
* Candidate [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c)
  uses a mixture-of-experts decoder to generate one JSON object per passage group.
  Use greedy decoding with reasoning disabled, seed 42 and four slots on two T4s.
  The 4-bit weights make the model a candidate for a two-GPU run. This is frozen
  inference. A local llama.cpp server hosts the model inside the private kernel.
  No external generation service receives questions. The model sees neither
  reference answers nor IDs. Each response must be a substring or empty.
* For ordinary validation, fit a logistic chooser only on non-tied disagreements
  from val_tune, weighting by absolute change in official score. Fix C at 0.1.
  Features include reader confidence, overlap, length, capitalization, digits
  and question type. Unalignable answers fall back to the span reader.
  Evaluate the chooser against XLM-R on all 1,012 val_report questions.
  This differs from the team's 962-question IDK-only comparison.
* For the paraphrase proxy compare grounded Qwen alone to the team's full Gemma
  prompt on shift_dev_report. Invalid outputs count as blanks. Compare both
  models on the same 100 questions from 20 passages. This small synthetic set
  cannot establish performance on student-written questions.
* Use the organizer's scoring_script.py for EM, F1 and their mean. Resample
  entire passages 10,000 times with seed 42 for paired 95% intervals.
  Tune and report have disjoint IDs and exact passages within each dataset.
  Keep data, prompts with passage text, predictions and models outside Git.

## Baselines and cached prompt check

Recover the validation partitions, synthetic questions and archived Gemma
outputs from [the report branch snapshot](https://github.com/nzafranf/mrc-02/tree/62c5fa2eb211467ddca8fb63bbc63f459b59a03f).
The cached outputs are Zafran's. Aldo's contribution here is the independent
reader, comparison and scoring code. No new Gemma calls were made.

| Set | Questions | System | EM | F1 | Course score |
|---|---:|---|---:|---:|---:|
| val_tune | 991 | XLM-R mean | 76.99 | 84.24 | 80.62 |
| val_report | 1,012 | XLM-R mean | 79.55 | 86.73 | 83.14 |
| shift_dev_tune | 103 | Gemma full | 80.58 | 92.72 | 86.65 |
| shift_dev_tune | 103 | Prompt consensus | 84.47 | 95.44 | 89.95 |
| shift_dev_report | 100 | Gemma full | 78.00 | 93.99 | 86.00 |
| shift_dev_report | 100 | Prompt consensus | 76.00 | 93.97 | 84.98 |

The replay chooses the grounded answer with highest mean pairwise course score
against three cached variants (full, copy, bare), breaking ties in that order.
It gains 3.30 points on tune but loses 1.01 on report (95% interval −4.21 to
+1.68). We keep the full prompt as the reference. No model was retrained.

## Reproduction

Use the repo environment, the organizer's scorer one directory above the repo,
the report snapshot in Git and experiment 18's cached validation predictions.

~~~sh
e=experiments/20-mrc-transfer
p=.venv/bin/python
$p -B "$e/test_transfer.py"
$p -B "$e/stage.py"
$p -B "$e/evaluate.py"
$p -B "$e/replay.py"
~~~

The private validation dataset aldofhrzy/pbm-mrc-transfer20-validation is staged.
It contains 1,040 groups of questions and passages only. Input digest
5c6918b77ef4f62b2c116eaf89e2b3dd2bdb50f8e9ece2f62372a2183b599727.
Verify the reservation on main and check kernel owner and status before launch.

~~~sh
kaggle datasets status aldofhrzy/pbm-mrc-transfer20-validation
kaggle kernels push -p "$e/build/kernel-validation" --accelerator NvidiaTeslaT4
kaggle kernels status aldofhrzy/pbm-mrc-aldo-transfer20
# After completion
kaggle kernels output aldofhrzy/pbm-mrc-aldo-transfer20 -p "$e/out/results"
$p -B "$e/evaluate.py" "$e"/out/results/*.jsonl
~~~

## Execution status

The validation dataset is private and ready. The registry entry remains pending locally.
No new GPU job or competition submission has been made. Four unit tests passed.
A local smoke check using Qwen2.5-0.5B with a fictional passage verified that the
pinned llama.cpp build accepted the JSON schema and returned three keyed answers.
Two echoed the questions and failed the span requirement. This checks the interface
only and says nothing about the accuracy or GPU compatibility of the 35B model.
