"""Isolated Kaggle GPU runner. Staged by prepare_gpu.py."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
from huggingface_hub import snapshot_download
snapshot_download(MODEL[0], revision=MODEL[1], allow_patterns=[
    "config.json", "tokenizer*.json", "special_tokens_map.json", "sentencepiece.bpe.model",
    "added_tokens.json", "model.safetensors"])
os.environ["HF_HUB_OFFLINE"] = "1"

with TemporaryDirectory() as temp:
    root = Path(temp)
    for name, source in SOURCES.items():
        p = root / "experiments" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(source)
    for name, (pattern, digest) in INPUTS.items():
        original, = Path("/kaggle/input").rglob(pattern)
        if sha256(original.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected private input " + name)
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.symlink_to(original)

    model = root / "experiments/16-cached-xlmr"
    stress = root / "experiments/17-robustness"
    for script in ("encoder.py", "train.py"):
        subprocess.run([sys.executable, "-Bu", str(model / script), "--device", "cuda"], cwd=root, check=True)
    target = Path("/kaggle/working/cached")
    target.mkdir(exist_ok=True)
    for p in (model / "out").iterdir():
        if p.suffix in {".json", ".jsonl", ".pt"} and p.name != "resume.pt":
            shutil.copyfile(p, target / p.name)
    sys.path.insert(0, str(stress))
    from views import read, write_variants, VAL
    write_variants(read(VAL))
    subprocess.run([sys.executable, "-Bu", str(stress / "infer.py"), "--device", "cuda"], cwd=root, check=True)
    for model_name in ("frozen", "adapted", "mixture"):
        shutil.copytree(stress / "out" / model_name, Path("/kaggle/working/robust") / model_name)
    print("Complete. Training and validation only.", flush=True)
