"""Kaggle bootstrap. push.py prepends SOURCES and HASHES."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

work = Path(tempfile.mkdtemp())
out = Path("/kaggle/working")
for name, source in SOURCES.items():
    path = work / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(source)
for split, digest in HASHES.items():
    name = f"data/processed/{split}.jsonl"
    source, = Path("/kaggle/input").rglob(name)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Split mismatch: {split}")
    (work / name).parent.mkdir(exist_ok=True, parents=True)
    (work / name).symlink_to(source)
os.chdir(work)
import shutil
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
