"""Stage the complete CUDA replication and validation stress test using private Kaggle inputs."""
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "14-xlmr-full"))
from stage import check, TRAIN, VAL, MODELS, DATASET, OWNER


def main():
    check()
    source = {k: (ROOT / "experiments" / k).read_text() for k in [
        "global/mrc/__init__.py", "global/mrc/paths.py", "global/mrc/evaluate.py",
        "04-plm-indobert/plm_qa.py", "16-cached-xlmr/train.py", "16-cached-xlmr/encoder.py",
        "17-robustness/views.py", "17-robustness/infer.py"]}
    archive = "10-aldo-kaggle/out/large/official_val.npz"
    inputs = {"data/raw/train.jsonl": ("course_train.jsonl", sha256(TRAIN.read_bytes()).hexdigest()),
              "data/processed/official_val.jsonl": ("data/processed/official_val.jsonl", sha256(VAL.read_bytes()).hexdigest()),
              "experiments/" + archive: ("large/official_val.npz", sha256((ROOT/"experiments"/archive).read_bytes()).hexdigest())}
    code = f"SOURCES = {source!r}\nINPUTS = {inputs!r}\nMODEL = {MODELS['squad']!r}\n"
    code += (HERE / "run.py").read_text()
    compile(code, "run.py", "exec")
    slug = "pbm-mrc-aldo-cached"
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[DATASET, f"{OWNER}/pbm-mrc-proj"], competition_sources=[],
                kernel_sources=[f"{OWNER}/pbm-mrc-aldo-large"])
    dest = HERE / "build"
    dest.mkdir(exist_ok=True)
    (dest / "run.py").write_text(code)
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], sha256(code.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
