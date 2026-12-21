"""Stage a private experiment 14 replication with a joint span objective."""
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
# Several experiments export a module named stage.
parent = run_path(str(EXP / "14-xlmr-full/stage.py"))
ROOT, TRAIN, VAL = parent["ROOT"], parent["TRAIN"], parent["VAL"]
OWNER, MODELS, DATASET = parent["OWNER"], parent["MODELS"], parent["DATASET"]

SLUG = "pbm-mrc-aldo-boundary24"
QA = "experiments/04-plm-indobert/plm_qa.py"


def edit(code, old, new):
    if code.count(old) != 1:
        raise ValueError("Unexpected upstream code: " + old)
    return code.replace(old, new)


def patch(code):
    code = edit(code, "import torch\n", "import torch\nfrom span_loss import boundary_risk\n")
    code = edit(code, '"start_positions": sp, "end_positions": ep}',
                '"start_positions": sp, "end_positions": ep, "context_mask": [int(t == 1) for t in seq]}')
    code = edit(code, '"start_positions", "end_positions")):', '"start_positions", "end_positions", "context_mask")):')
    code = edit(code, "                loss = model(**batch).loss", """                context_mask = batch.pop("context_mask")
                output = model(**batch)
            risk = boundary_risk(output.start_logits, output.end_logits, context_mask,
                                 batch["start_positions"], batch["end_positions"], args.max_answer_len)
            loss = output.loss.float() + 0.5 * risk
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite QA loss")""")
    code = edit(code, '"n_train_windows": len(feats),', '"n_train_windows": len(feats), "boundary_weight": 0.5,')
    compile(code, QA, "exec")
    return code


def stage():
    parent["check"]()
    files = ["global/mrc/__init__.py", "global/mrc/paths.py", "global/mrc/evaluate.py",
             "04-plm-indobert/plm_qa.py", "13-span-scoring/extract.py", "18-xlmr-seeds/logits.py"]
    sources = {"experiments/" + f: (EXP / f).read_text() for f in files}
    sources[QA] = patch(sources[QA])
    sources["experiments/04-plm-indobert/span_loss.py"] = (HERE/"span_loss.py").read_text()
    hashes = {"course_train.jsonl": sha256(TRAIN.read_bytes()).hexdigest(),
              "data/processed/official_val.jsonl": sha256(VAL.read_bytes()).hexdigest()}
    runner = (EXP/"14-xlmr-full/run.py").read_text()
    runner = edit(runner, "/kaggle/working/full", "/kaggle/working")
    runner = edit(runner, '("squad", "general")', '("squad",)')
    runner = edit(runner, "folder = out / key", 'folder = out / "seed42"')
    runner = edit(runner, 'f"full_{key}"', '"boundary24"')
    runner += '''
        subprocess.run([sys.executable, "-Bu", "experiments/18-xlmr-seeds/logits.py",
                        "--folder", str(folder), "--device", "cuda", "--save-half"],
                       cwd=root, check=True)
        print("Averaged reader exported", flush=True)
'''
    code = f"SOURCES = {sources!r}\nHASHES = {hashes!r}\nMODELS = {MODELS!r}\n" + runner
    compile(code, "run.py", "exec")
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[DATASET, f"{OWNER}/pbm-mrc-proj"], competition_sources=[], kernel_sources=[])
    target = HERE / "build"
    target.mkdir(exist_ok=True)
    if target.is_symlink() or any(t.is_symlink() or t.name not in {"run.py","kernel-metadata.json"}
                                  for t in target.iterdir()):
        raise ValueError("Unexpected upload files")
    (target/"run.py").write_text(code)
    (target/"kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], sha256(code.encode()).hexdigest(), hashes)


if __name__ == "__main__":
    stage()
