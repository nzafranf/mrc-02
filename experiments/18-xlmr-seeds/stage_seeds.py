"""Reproduce the SQuAD2 arm of experiment 14, changing only the seed and output paths."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "14-xlmr-full"))
from stage import check, DATASET, MODELS, OWNER, ROOT, TRAIN, VAL


def build(seed):
    names = ["global/mrc/__init__.py", "global/mrc/paths.py", "global/mrc/evaluate.py",
             "04-plm-indobert/plm_qa.py", "13-span-scoring/extract.py", "18-xlmr-seeds/logits.py"]
    sources = {"experiments/"+name: (ROOT / "experiments" / name).read_text() for name in names}
    hashes = {"course_train.jsonl": sha256(TRAIN.read_bytes()).hexdigest(),
              "data/processed/official_val.jsonl": sha256(VAL.read_bytes()).hexdigest()}
    code = f"SOURCES = {sources!r}\nHASHES = {hashes!r}\nMODELS = {MODELS!r}\n"
    runner = (HERE.parent / "14-xlmr-full/run.py").read_text()
    for old, new in [('/kaggle/working/full', '/kaggle/working'),
                     ('("squad", "general")', '("squad",)'),
                     ('folder = out / key', f'folder = out / "seed{seed}"'),
                     ('"--seed", "42"', f'"--seed", "{seed}"')]:
        if runner.count(old) != 1:
            raise ValueError("Full training script changed")
        runner = runner.replace(old, new)
    code += runner + '''
        subprocess.run([sys.executable, "-Bu", "experiments/18-xlmr-seeds/logits.py",
                        "--folder", str(folder), "--device", "cuda", "--save-half"],
                       cwd=root, check=True)
'''
    compile(code, "run.py", "exec")
    slug = f"pbm-mrc-aldo-seed{seed}"
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[DATASET, f"{OWNER}/pbm-mrc-proj"], competition_sources=[], kernel_sources=[])
    folder = HERE / f"build/seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_text(code)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(slug, sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    check()
    for seed in (13, 87):
        build(seed)
