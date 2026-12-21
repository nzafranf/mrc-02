"""Kaggle runner. stage.py prepends source, pinned revisions and input hashes."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
out = Path("/kaggle/working/full")
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name, source in SOURCES.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(source)
    for name, digest in HASHES.items():
        original, = Path("/kaggle/input").rglob(name)
        if sha256(original.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input hash mismatch for {name}")
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).symlink_to(original)
    for key in ("squad", "general"):
        model, revision = MODELS[key]
        folder = out / key
        print("Starting", key, model, revision, flush=True)
        subprocess.run([
            sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--device", "cuda", "--fp16",
            "--model-name", model, "--revision", revision, "--seed", "42",
            "--run-name", f"full_{key}", "--out-dir", str(folder),
            "--train-file", "course_train.jsonl", "--dev-file", "data/processed/official_val.jsonl",
            "--epochs", "10", "--average-from", "4", "--lr", "1.5e-5", "--batch-size", "8",
            "--grad-accum", "2", "--eval-batch-size", "16", "--save-checkpoint"
        ], cwd=root, check=True)
        (folder / "preds_dev.jsonl").rename(folder / "preds_official_val.jsonl")
        (folder / "metrics_dev.json").rename(folder / "metrics_official_val.json")
