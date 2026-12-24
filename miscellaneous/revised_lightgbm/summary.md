# Track 1 · Revised LightGBM

Fernando Lawrence · 24 December 2026 · Prepared with Codex assistance

This record identifies the revised LightGBM run. Its original output name is `T1_Bukti.zip`. The planned filename for the identical archive is `03_lightbgm.zip`. The spelling is intentional. Renaming the file preserves its contents. Keep the original receipt.

## Version and validation

The pipeline models candidate answer spans with engineered Indonesian text features and checks whether the passage supports an answer. The revision changes when the system uses the longer-question reader and when it abstains. This reduced errors on ordinary validation questions. Evidence checks can still miss paraphrases.

The revised notebook completed a local replay over 1,935 unlabeled test questions. The two local runs gave byte-identical archives. On the previously examined 1,012-question validation split the official scorer gave 60.57 EM, 67.72 token F1 and 64.15 mean on a 0–100 scale. These are exploratory validation results. No leaderboard score, submission ID or completed Kaggle version is asserted here.

## Check a private copy

Use Python 3.10+ from this directory. Replace the paths with private files outside the repository.

```sh
python3 -B verify.py --notebook /private/T1_Tradisional_Bukti.ipynb
python3 -B verify.py --archive /private/03_lightbgm.zip --receipt /private/checks/T1_Bukti.json
```

The verifier accepts the original output filename as well. It checks the ordered code cells against the recorded revision and compares the archive, CSV and input fingerprints with the run receipt. A mismatch is a reason to recheck the version. It does not validate Kaggle execution, competition ownership or scoring.

## Reproduction and privacy

Use the team's private version of the notebook with its pinned OriginalDataset. Run all stages on CPU using Save & Run All. Retain the completed version, output, receipt, environment and model files privately. Use only the ZIP from that completed version for any eligible submission. This public directory contains the revision identifiers and offline checks. Keep the notebook, private inputs, training artifacts, run logs and predictions out of Git.
