"""Prepare the isolated 08 protocol. Only the official course training file is staged."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = "aldofhrzy"
DATASET = f"{OWNER}/pbm-mrc-course-train"
TRAIN = ROOT / "data/raw/train.jsonl"
VAL = ROOT / "data/processed/official_val.jsonl"
MODELS = {"general": ["FacebookAI/xlm-roberta-large", "c23d21b0620b635a76227c604d44e43a9f0ee389"],
          "squad": ["deepset/xlm-roberta-large-squad2", "dafe59921a75cdffc06ed3ad6e45c581b22b85cc"]}


def check():
    train, val = [[json.loads(line) for line in f.read_text().splitlines()] for f in (TRAIN, VAL)]
    for rows, n in ((train, 8042), (val, 2003)):
        if len(rows) != n or len({r["id"] for r in rows}) != n:
            raise ValueError("Unexpected split size or duplicated IDs")
    for key in ["id", "context"]:
        if {r[key] for r in train} & {r[key] for r in val}:
            raise ValueError(f"Overlap on {key}")
    print("Training and validation IDs and exact contexts disjoint", flush=True)


def stage_train():
    with TemporaryDirectory() as d:
        path = Path(d)
        shutil.copyfile(TRAIN, path / "course_train.jsonl")
        info = dict(id=DATASET, title=DATASET.split("/")[1], isPrivate=True, licenses=[{"name": "other"}])
        (path / "dataset-metadata.json").write_text(json.dumps(info))
        subprocess.run(["kaggle", "datasets", "create", "--keep-tabular", "-p", d], check=True)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--stage-train", action="store_true", help="create the private training dataset once")
    mode.add_argument("--push", action="store_true", help="run the private GPU experiment")
    args = ap.parse_args()
    check()
    if args.stage_train:
        stage_train()
        return
    source = {name: (ROOT / name).read_text() for name in
              ["experiments/global/mrc/__init__.py", "experiments/global/mrc/paths.py",
               "experiments/global/mrc/evaluate.py", "experiments/04-plm-indobert/plm_qa.py"]}
    hashes = {"course_train.jsonl": sha256(TRAIN.read_bytes()).hexdigest(),
              "data/processed/official_val.jsonl": sha256(VAL.read_bytes()).hexdigest()}
    code = f"SOURCES = {source!r}\nHASHES = {hashes!r}\nMODELS = {MODELS!r}\n" + (HERE / "run.py").read_text()
    compile(code, "run.py", "exec")
    slug = "pbm-mrc-aldo-full"
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[DATASET, f"{OWNER}/pbm-mrc-proj"], competition_sources=[], kernel_sources=[])
    dest = HERE / "build"
    dest.mkdir(exist_ok=True)
    (dest / "run.py").write_text(code)
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], sha256(code.encode()).hexdigest(), flush=True)
    if args.push:
        result = subprocess.run(["kaggle", "kernels", "push", "-p", str(dest)], capture_output=True, text=True)
        print(result.stdout, result.stderr)
        if result.returncode or "successfully pushed" not in result.stdout.lower():
            raise SystemExit("Check kernel status before retrying")


if __name__ == "__main__":
    main()
