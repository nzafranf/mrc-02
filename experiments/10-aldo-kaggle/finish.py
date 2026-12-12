"""Finish a downloaded Kaggle job locally. Never send test data to Kaggle."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
TEST = ROOT.parent / "test.jsonl"
SUB = ROOT / "experiments/global/submissions/official_test/aldo"


def python(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def wait_for_download(job):
    """Wait for the existing CLI downloader to finish all remote files before scoring."""
    ref = f"aldofhrzy/pbm-mrc-aldo-{job}"
    files = ([OUT / "xlmr/checkpoint.pt", OUT / "xlmr/metrics_dev.json", OUT / "xlmr/preds_official_val.jsonl"]
             if job == "xlmr" else [OUT / k / "preds_official_val.jsonl" for k in ("seallms", "sealion")])
    log = OUT / f"pbm-mrc-aldo-{job}.log"
    while not log.exists():
        status = subprocess.run(["kaggle", "kernels", "status", ref], capture_output=True, text=True)
        if any(s in status.stdout for s in [".ERROR", ".CANCEL"]):
            raise SystemExit(status.stdout)
        time.sleep(90)
    if not all(f.is_file() for f in files):
        raise SystemExit(f"Incomplete Kaggle output. Inspect {log} and any *_failure.txt files.")


def make_xlmr_test(device):
    checkpoint = OUT / "xlmr/checkpoint.pt"
    raw = SUB / "raw/xlmr.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    python("experiments/04-plm-indobert/plm_qa.py", "--predict-only", "--checkpoint", checkpoint,
           "--device", device, "--eval-batch-size", "4", "--split-file", TEST, "--out", raw)
    python("experiments/global/run.py", "mrc.make_submission", "--split-file", TEST, "--pred", raw,
           "--dev-metrics", OUT / "xlmr/metrics_dev.json", "--zip", "--out", SUB / "xlmr.csv")
    python(HERE / "check_submission.py", SUB / "xlmr.zip")


def write_table(job):
    """Produce a LaTeX fragment from complete scored runs for the next report build."""
    folder = HERE / "runs" / job
    metrics = json.loads((folder / "metrics.json").read_text())
    models = metrics["models"]
    labels = {"xlmr": "XLM-R-large", "seallms": "SeaLLMs", "sealion": "SEA-LION"}
    lines = [r"\begin{center}\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & EM & F1 & Skor & F1 berjawab & Akurasi kosong \\", r"\midrule"]
    entries = [(labels[k], v["official_validation"]) for k, v in models.items()]
    if job == "xlmr":
        calibration = json.loads((folder / "calibration.json").read_text())
        entries.extend([("XLM-R, margin", calibration["margin"]["validation"]),
                        ("XLM-R, margin + tipografi", calibration["typography"]["validation"])])
    keys = ["exact_match", "token_f1", "score", "has_ans_token_f1", "no_ans_exact_match"]
    for name, v in entries:
        cells = [f"{v[k]*100:.2f}".replace(".", ",") for k in keys]
        lines.append(" & ".join([name] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    if job == "sea":
        for k, v in models.items():
            counts = v["generation"]
            lines.append(f"{labels[k]} menghasilkan {counts.get('literal', 0)} jawaban literal, "
                         f"{counts.get('abstain', 0)} penolakan eksplisit, dan "
                         f"{counts.get('invalid', 0)} keluaran tidak valid.")
    (folder / "results.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["xlmr", "sea"])
    parser.add_argument("--wait-download", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    if args.wait_download:
        wait_for_download(args.job)
    python(HERE / "score.py", args.job)
    if args.job == "xlmr":
        python(HERE / "calibrate.py", "xlmr")
    write_table(args.job)
    if args.job == "xlmr":
        make_xlmr_test(args.device)
