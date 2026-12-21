"""Bundle local source only for a private Kaggle CLI script. No course records in this bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = ["global/mrc/paths.py", "global/mrc/__init__.py", "global/mrc/evaluate.py"]
FILES = {
    "xlmr": SHARED + ["04-plm-indobert/plm_qa.py"],
    "bidaf": SHARED + ["03-nn-bidaf/bidaf.py", "03-nn-bidaf/nn_common.py"],
    "adapt": SHARED + ["04-plm-indobert/plm_qa.py"],
    "confidence": SHARED + ["04-plm-indobert/plm_qa.py", "13-span-scoring/extract.py"],
    "large": SHARED + ["04-plm-indobert/plm_qa.py", "13-span-scoring/extract.py"],
    "probe": SHARED + ["04-plm-indobert/plm_qa.py", "12-answerability-probe/probe_features.py"],
    "mmbert": SHARED + ["04-plm-indobert/plm_qa.py"],
    "transfer": SHARED + ["04-plm-indobert/plm_qa.py"],
    "sea": SHARED + ["global/mrc/eval_order.py"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=FILES)
    parser.add_argument("--owner", default="aldofhrzy")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    target = HERE / "build" / args.job
    target.mkdir(parents=True, exist_ok=True)
    slug = "pbm-mrc-aldo-" + args.job
    meta = dict(id=f"{args.owner}/{slug}", title=slug, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=args.job not in ("transfer", "mmbert", "probe", "large", "adapt", "confidence"), enable_internet=args.job != "bidaf",
                dataset_sources=[f"{args.owner}/pbm-mrc-proj"], competition_sources=[], kernel_sources=[])
    sources = {"experiments/" + f: (ROOT / "experiments" / f).read_text() for f in FILES[args.job]}
    hashes = {s: hashlib.sha256((ROOT / f"data/processed/{s}.jsonl").read_bytes()).hexdigest()
              for s in ("train", "dev", "official_val")}
    code = f"SOURCES = {sources!r}\nHASHES = {hashes!r}\n"
    runner = HERE / f"{args.job}_run.py"
    if args.job in ("transfer", "mmbert"):
        runner = HERE.parent / "11-f1-verifier" / f"{args.job}_run.py"
    if args.job in ("large", "adapt"):
        runner = HERE.parent / "13-span-scoring" / f"{args.job}_run.py"
    if args.job == "confidence":
        runner = HERE.parent / "15-confidence/confidence_run.py"
    if args.job == "probe":
        runner = HERE.parent / "12-answerability-probe/probe_run.py"
    code += (HERE / "setup_kernel.py").read_text() + "\n" + runner.read_text()
    compile(code, str(target / "run.py"), "exec")
    (target / "run.py").write_text(code)
    (target / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], hashlib.sha256(code.encode()).hexdigest(), flush=True)
    if args.push:
        result = subprocess.run(["kaggle", "kernels", "push", "-p", str(target)],
                                check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(result.stdout)
        if "push error" in result.stdout.lower():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
