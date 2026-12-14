# Shared body of the 09 Kaggle kernels (push.py appends the job list; a Kaggle script kernel is a single file).
# Trains with experiments/04-plm-indobert/plm_qa.py on the full raw train (8042), chooses epoch and no-answer
# threshold on val_tune (half of official_val, by passage) with the leaderboard score, and predicts val_report (the
# other half, never tuned on) and the official test set, saving the top 20 candidate spans per question.
# SMOKE = True runs the same path on CPU with a tiny subset (free Kaggle CPU kernel), to check code before GPU time.
import glob, json, os, shutil, subprocess, sys, time

TRAIN, SELECT = "data/raw/train.jsonl", "data/processed/val_tune.jsonl"
PREDICT = ["data/processed/val_report.jsonl", "data/processed/official_test.jsonl"]
BASE = dict(epochs=6, warmup=0.1, nbest=20)  # 6: both 08 winners peaked at epoch 6 and were flat after
SIZE = {"base": dict(lr="3e-5", bs=16, accum=1), "large": dict(lr="1.5e-5", bs=8, accum=2)}


def subset(path, n):
    """Smoke only: first n questions of a split, written next to it."""
    dst = path.replace(".jsonl", f"_first{n}.jsonl")
    with open(path, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i >= n:
                break
            g.write(line)
    return dst


def main(jobs, seeds=(13,), smoke=False, save_checkpoint=True):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0", "sentencepiece", "protobuf"],
                   check=True)
    hit = glob.glob("/kaggle/input/**/experiments/global/mrc/official_metric.py", recursive=True)
    assert hit, "dataset not mounted or outdated: " + str(os.listdir("/kaggle/input"))
    proj = hit[0].split("/experiments/global/")[0]
    work = "/kaggle/working/proj"
    shutil.copytree(proj, work, dirs_exist_ok=True)
    os.chdir(work)
    subprocess.run([sys.executable, "-c", "import torch,transformers;print(torch.__version__,transformers.__version__,"
                    "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"], check=True)
    predict = [subset(p, 30) for p in PREDICT] if smoke else PREDICT
    status = {}
    for exp, run, model, size in jobs:
        hp = SIZE[size]
        for seed in seeds:
            out = f"/kaggle/working/runs/{exp}/{run}/seed{seed}"
            cmd = [sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--run-name", run, "--model-name", model,
                   "--seed", str(seed), "--epochs", str(1 if smoke else BASE["epochs"]),
                   "--warmup-ratio", str(BASE["warmup"]), "--lr", hp["lr"], "--batch-size", str(hp["bs"]),
                   "--grad-accum", str(hp["accum"]), "--out-dir", out, "--train-file", TRAIN, "--dev-file", SELECT,
                   "--save-nbest", str(BASE["nbest"]), "--select-metric", "official", "--also-predict", *predict]
            cmd += ["--device", "cpu", "--max-train-samples", "24", "--max-eval-samples", "24"] if smoke else \
                   ["--device", "cuda", "--fp16"]
            if save_checkpoint and not smoke:
                cmd.append("--save-checkpoint")
            print(" ".join(cmd), flush=True)
            t0 = time.time()
            rc = subprocess.run(cmd).returncode  # one failed job must not stop the others
            for a, b in (("preds_dev.jsonl", "preds_val_tune.jsonl"), ("metrics_dev.json", "metrics_val_tune.json")):
                if os.path.exists(f"{out}/{a}"):
                    os.replace(f"{out}/{a}", f"{out}/{b}")
            m = f"{out}/metrics_val_tune.json"
            met = json.load(open(m)) if os.path.exists(m) else {}
            status[f"{run}/seed{seed}"] = {
                "rc": rc, "val_tune_score": (met.get("official_at_best_threshold") or {}).get("score"),
                "best_epoch": met.get("best_epoch"), "minutes": round((time.time() - t0) / 60, 1),
                "files": sorted(os.listdir(out)) if os.path.isdir(out) else []}
            print("STATUS", json.dumps(status[f"{run}/seed{seed}"]), flush=True)
            json.dump(status, open("/kaggle/working/status.json", "w"), indent=1)
    shutil.rmtree(work)
    print(json.dumps(status, indent=1))
