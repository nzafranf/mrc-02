"""Push the shift-dev prediction kernel (GPU, a few minutes): every 09 checkpoint on shift_dev_tune/report.

  python experiments/10-data-shift-dev/kaggle/push.py [--dry-run]
  python -m kaggle kernels output <owner>/pbm-mrc-10-shiftdev-predict -p experiments/10-data-shift-dev/kaggle/out \
      --file-pattern '.*\\.(jsonl|json|log)$'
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
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
d = HERE / "build"
d.mkdir(exist_ok=True)
shutil.copy(HERE / "predict.py", d / "run.py")
meta = {"id": f"{a.owner}/pbm-mrc-10-shiftdev-predict", "title": "pbm-mrc-10-shiftdev-predict", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{a.owner}/pbm-mrc-proj"], "competition_sources": [],
        "kernel_sources": [f"{a.owner}/pbm-mrc-09-xlmr", f"{a.owner}/pbm-mrc-09-mdeberta"]}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"built {d}")
if not a.dry_run:
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(d)], check=True)
