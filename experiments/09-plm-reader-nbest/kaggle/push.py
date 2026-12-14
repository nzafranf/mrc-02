"""Build and push the 09 Kaggle kernels: one CPU smoke kernel, then one GPU kernel per reader (3 seeds each).

  python experiments/09-plm-reader-nbest/kaggle/push.py --only smoke      # free CPU check of the whole path
  python experiments/09-plm-reader-nbest/kaggle/push.py --only xlmr mdeberta
Data: the private dataset pbm-mrc-proj staged by experiments/04-plm-indobert/kaggle/make_dataset.py (raw train,
val_tune, val_report, official test questions; no gold of any test). Pull outputs:
  python -m kaggle kernels output <owner>/pbm-mrc-09-<name> -p experiments/09-plm-reader-nbest/kaggle/out/<name>
Checkpoints stay in the Kaggle output (about 2.2 GB per XLM-R-large seed); only preds, metrics, logs come back.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = "09-plm-reader-nbest"
KERNELS = {  # name: (jobs, seeds, gpu, smoke)
    "smoke": ([(EXP, "smoke_indobert", "indobenchmark/indobert-base-p1", "base")], (13,), False, True),
    "xlmr": ([(EXP, "xlmr_large", "FacebookAI/xlm-roberta-large", "large")], (13, 42, 87), True, False),
    "mdeberta": ([(EXP, "mdeberta_v3_base", "microsoft/mdeberta-v3-base", "base")], (13, 42, 87), True, False),
}

ap = argparse.ArgumentParser()
ap.add_argument("--owner", default="naufalzafranfadil")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--only", nargs="*", help="kernel names to build/push (default all)")
a = ap.parse_args()
runner = (HERE / "runner.py").read_text(encoding="utf-8")
for name, (jobs, seeds, gpu, smoke) in KERNELS.items():
    if a.only and name not in a.only:
        continue
    d = HERE / "build" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(f"{runner}\n\nJOBS = {json.dumps(jobs, indent=1)}\n"
                              f"main([tuple(j) for j in JOBS], seeds={tuple(seeds)}, smoke={smoke})\n", encoding="utf-8")
    meta = {"id": f"{a.owner}/pbm-mrc-09-{name}", "title": f"pbm-mrc-09-{name}", "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": gpu,
            "enable_internet": True, "dataset_sources": [f"{a.owner}/pbm-mrc-proj"], "competition_sources": [],
            "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"built {d}")
    if not a.dry_run:
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(d)], check=True)
