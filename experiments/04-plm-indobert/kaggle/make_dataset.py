"""Stage the private Kaggle dataset for the GPU kernels: shared code, plm_qa.py, train/dev/validation splits, and the
released official test questions (no gold, for leaderboard predictions).

  python experiments/04-plm-indobert/kaggle/make_dataset.py [--out DIR]
The internal test split (itest) is never copied, and official_test.jsonl is checked to hold no answers. See
kaggle/README.md for upload steps.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=HERE / "build")
ap.add_argument("--owner", default=None,
                help="Kaggle username to run under; rewrites the dataset and kernel ids in build/ and stages the kernel "
                     "in build_kernel/ (push that folder instead of kaggle/)")
a = ap.parse_args()
proj = a.out / "proj"
if proj.exists():
    shutil.rmtree(proj)
ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
shutil.copytree(ROOT / "experiments/global/mrc", proj / "experiments/global/mrc", ignore=ignore)
shutil.copytree(ROOT / "experiments/global/configs", proj / "experiments/global/configs")
(proj / "experiments/04-plm-indobert").mkdir(parents=True)
shutil.copy(ROOT / "experiments/04-plm-indobert/plm_qa.py", proj / "experiments/04-plm-indobert/")
(proj / "data/processed").mkdir(parents=True)
# official_val: 2026-11-24, for validation predictions; val_tune/val_report: 2026-12-13, 09 selection/report halves;
# official_test: 2026-12-13, the released test questions (no gold), for leaderboard predictions;
# shift_dev_tune/report: 2026-12-13, 10 synthetic student-style questions (our own, not test data)
for f in ("train.jsonl", "dev.jsonl", "official_val.jsonl", "val_tune.jsonl", "val_report.jsonl",
          "official_test.jsonl", "shift_dev_tune.jsonl", "shift_dev_report.jsonl"):
    shutil.copy(ROOT / "data/processed" / f, proj / "data/processed" / f)
(proj / "data/raw").mkdir(parents=True)  # 2026-11-24: full train (8042) for 08, which selects on official_val
shutil.copy(ROOT / "data/raw/train.jsonl", proj / "data/raw/train.jsonl")
shutil.copy(HERE / "dataset-metadata.json", a.out / "dataset-metadata.json")
if a.owner:
    import json
    def reown(ref):
        return f"{a.owner}/{ref.split('/', 1)[1]}"
    dmeta = json.loads((HERE / "dataset-metadata.json").read_text())
    dmeta["id"] = reown(dmeta["id"])
    (a.out / "dataset-metadata.json").write_text(json.dumps(dmeta))
    kdir = HERE / "build_kernel"
    kdir.mkdir(exist_ok=True)
    kmeta = json.loads((HERE / "kernel-metadata.json").read_text())
    kmeta["id"] = reown(kmeta["id"])
    kmeta["dataset_sources"] = [reown(d) for d in kmeta["dataset_sources"]]
    (kdir / "kernel-metadata.json").write_text(json.dumps(kmeta))
    shutil.copy(HERE / "run.py", kdir / "run.py")
    print(f"ids rewritten to owner {a.owner}; push the kernel from {kdir}")
assert not list(proj.rglob("*itest*")), "the internal test split must not be uploaded"
leaky = [p.name for p in proj.rglob("*test*.jsonl") if p.name != "official_test.jsonl"]
assert not leaky, f"unexpected test files: {leaky}"
with open(proj / "data/processed/official_test.jsonl", encoding="utf-8") as f:  # questions only, never gold
    assert not any("answers" in json.loads(l) for l in f), "official_test.jsonl must not contain answers"
print(f"staged {sum(1 for _ in proj.rglob('*') if _.is_file())} files in {a.out}")
