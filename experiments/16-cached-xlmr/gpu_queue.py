"""Launch one private GPU experiment per free slot. Never cancel running sessions."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "10-aldo-kaggle"))
from collect import PREFIX, END, FULL, collect, status, start_full

BUNDLES = {
    "full": "faee107edcf3303f3ac20eee66b83c18e4e08221acb8f82017d047bcf7b4f222",
    "cached": "b9d410d47eafd66cbc38227eb493ff3aa8ac639fb3a5020eacec3e3b4b9d43dc",
}


def start_cached():
    path = HERE / "build"
    info = json.loads((path / "kernel-metadata.json").read_text())
    if (info["id"] != PREFIX+"cached" or info["is_private"] is not True or info["competition_sources"]
            or info["kernel_sources"] != [PREFIX+"large"] or info["code_file"] != "run.py"
            or info["dataset_sources"] != ["aldofhrzy/pbm-mrc-course-train", "aldofhrzy/pbm-mrc-proj"]
            or sha256((path / "run.py").read_bytes()).hexdigest() != BUNDLES["cached"]):
        raise ValueError("Unexpected cached kernel bundle")
    if status("cached") != "ABSENT":
        return
    result = subprocess.run(["kaggle", "kernels", "push", "-p", str(path)], capture_output=True, text=True)
    print(result.stdout, result.stderr, flush=True)
    if result.returncode or "successfully pushed" not in result.stdout.lower():
        raise RuntimeError("Check slot availability")


def fetch_cached():
    path = HERE / "out/replication"
    subprocess.run(["kaggle", "kernels", "output", PREFIX+"cached", "--file-pattern", r".*\.(jsonl|json)$",
                    "-p", str(path)], check=True)
    for name in ["cached/preds_average.jsonl", "cached/config.json", "robust/mixture/preds_prefixed.jsonl"]:
        if not (path / name).is_file():
            raise RuntimeError("Incomplete GPU output")


def main():
    pending = ["sea", "xlmr", *BUNDLES]
    prev = {}
    (HERE/"out").mkdir(exist_ok=True)
    with (HERE/"out/gpu.lock").open("a") as lock, ThreadPoolExecutor(4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while pending:
            states = dict(zip(pending, pool.map(status, pending)))
            for job, state in states.items():
                if prev.get(job) != state:
                    print(time.strftime("%T"), job, state, flush=True)
                    prev[job] = state
                if state in END:
                    if state == "COMPLETE":
                        try:
                            fetch_cached() if job == "cached" else collect(job)
                        except Exception as exc:
                            print("Check download", job, exc, flush=True)
                    pending.remove(job)
            # A user-requested retry passing through CANCEL_ACKNOWLEDGED reserves its slot.
            active = sum(states[j] != "ABSENT" for j in pending)
            if active < 2 and "UNKNOWN" not in states.values():
                for job in BUNDLES:
                    if states.get(job) == "ABSENT":
                        if prev.get(job+"_attempt"):
                            raise RuntimeError(f"Inspect status before retrying {job}")
                        prev[job+"_attempt"] = True
                        start_full(BUNDLES["full"]) if job == "full" else start_cached()
                        break
            if pending:
                time.sleep(75)


if __name__ == "__main__":
    main()
