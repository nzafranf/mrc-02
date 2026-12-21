"""Poll the named private kernels and retrieve evaluation outputs without model weights."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "14-xlmr-full"
PREFIX = "aldofhrzy/pbm-mrc-aldo-"
JOBS = ["transfer", "mmbert", "adapt", "confidence", "xlmr", "sea", "full"]
END = {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}


def status(job):
    try:
        result = subprocess.run(["kaggle", "kernels", "status", PREFIX+job], capture_output=True,
                                text=True, timeout=45)
    except subprocess.TimeoutExpired:
        return "UNKNOWN"
    msg = result.stdout + result.stderr
    if "404 Client Error" in msg:
        return "ABSENT"
    match = re.search(r"KernelWorkerStatus\.(\w+)", msg)
    return match[1] if match and result.returncode == 0 else "UNKNOWN"


def start_full(digest):
    path = FULL / "build"
    meta = json.loads((path / "kernel-metadata.json").read_text())
    if (meta["id"] != PREFIX+"full" or meta["is_private"] is not True or meta["competition_sources"]
            or meta["kernel_sources"] or meta["code_file"] != "run.py"
            or hashlib.sha256((path / "run.py").read_bytes()).hexdigest() != digest):
        raise ValueError("Unexpected full kernel bundle")
    if status("full") != "ABSENT":
        return
    res = subprocess.run(["kaggle", "kernels", "push", "-p", str(path)], capture_output=True, text=True)
    print(res.stdout, res.stderr, flush=True)
    if res.returncode or "successfully pushed" not in res.stdout.lower():
        raise RuntimeError("Inspect private kernel status and slot availability before any retry")


def collect(job):
    dest = (FULL if job == "full" else HERE) / "out"
    dest.mkdir(exist_ok=True)
    pat = r".*\.(jsonl|json|txt|npz)$"
    subprocess.run(["kaggle", "kernels", "output", PREFIX+job, "--file-pattern", pat,
                    "-p", str(dest)], check=True)
    paths = ({"confidence": ["confidence/large/train.npz", "confidence/zero/train.npz",
                             "confidence/large/preds_train.jsonl", "confidence/zero/preds_train.jsonl"],
              "sea": ["seallms/preds_official_val.jsonl", "sealion/preds_official_val.jsonl"],
              "full": [f"full/{k}/preds_average.jsonl" for k in ("general", "squad")]}
             .get(job, [f"{job}/preds_dev.jsonl", f"{job}/preds_official_val.jsonl"]))
    for name in paths:
        p = dest / name
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"Incomplete download. Inspect {dest / (PREFIX+job+'.log')}")
    print(time.strftime("%T"), job, "evaluation outputs ready", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", choices=JOBS, nargs="+")
    parser.add_argument("--start-full-on-slot", metavar="SHA256", help="one private launch when a GPU job finishes")
    cfg = parser.parse_args()
    pending = set(cfg.jobs)
    if cfg.start_full_on_slot and not {"xlmr", "sea", "full"} <= pending:
        parser.error("Slot check needs xlmr, sea, and full")
    (HERE / "out").mkdir(exist_ok=True)
    with (HERE / "out/collect.lock").open("a") as lock, concurrent.futures.ThreadPoolExecutor(7) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = {}
        while pending:
            jobs = sorted(pending)
            states = dict(zip(jobs, pool.map(status, jobs)))
            for name, state in states.items():
                if previous.get(name) != state:
                    print(time.strftime("%T"), name, state, flush=True)
                    previous[name] = state
            if cfg.start_full_on_slot:
                if states["full"] not in ("ABSENT", "UNKNOWN"):
                    cfg.start_full_on_slot = None
                elif states["full"] == "ABSENT" and any(previous[k] in END for k in ["xlmr", "sea"]):
                    digest, cfg.start_full_on_slot = cfg.start_full_on_slot, None
                    try:
                        start_full(digest)
                    except Exception as exc:
                        print("Launch problem", exc, flush=True)
                        pending.discard("full")
            for name, state in states.items():
                if state not in END:
                    continue
                if state == "COMPLETE":
                    try:
                        collect(name)
                    except Exception as exc:
                        print("Collection problem", name, exc, flush=True)
                pending.remove(name)
            if pending:
                time.sleep(90)


if __name__ == "__main__":
    main()
