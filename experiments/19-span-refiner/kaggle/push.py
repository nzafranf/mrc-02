"""Upload the marked inputs as a private dataset and push the 19 refiner kernel (GPU, about 1 hour).

  python experiments/19-span-refiner/build_data.py
  python experiments/19-span-refiner/kaggle/push.py [--dataset-only | --kernel-only] [--dry-run]
  python -m kaggle kernels output <owner>/pbm-mrc-19-refiner -p experiments/19-span-refiner/kaggle/out \
      --file-pattern '.*\\.(jsonl|json|log|txt)$'
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--owner", default="naufalzafranfadil")
ap.add_argument("--dataset-only", action="store_true")
ap.add_argument("--kernel-only", action="store_true")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
run = (lambda c: print(" ".join(c))) if a.dry_run else (lambda c: subprocess.run(c, check=True))
if not a.kernel_only:
    d = HERE / "data"
    (d / "dataset-metadata.json").write_text(json.dumps({"title": "pbm-mrc-19-refine", "id": f"{a.owner}/pbm-mrc-19-refine",
                                                         "licenses": [{"name": "other"}], "isPrivate": True}))
    run([sys.executable, "-m", "kaggle", "datasets", "create", "-p", str(d)])
if not a.dataset_only:
    b = HERE / "build"
    b.mkdir(exist_ok=True)
    shutil.copy(HERE / "kernel.py", b / "run.py")
    meta = {"id": f"{a.owner}/pbm-mrc-19-refiner", "title": "pbm-mrc-19-refiner", "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "dataset_sources": [f"{a.owner}/pbm-mrc-proj", f"{a.owner}/pbm-mrc-19-refine"],
            "competition_sources": [], "kernel_sources": []}
    (b / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(b)])
