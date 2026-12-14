# Kaggle kernel: predict shift_dev_tune/report with every saved 09 checkpoint (no training).
# Mounts: dataset pbm-mrc-proj (code + shift-dev files) and the outputs of kernels pbm-mrc-09-xlmr / -mdeberta
# (checkpoint.pt per seed). Writes /kaggle/working/runs/<run>/seed<k>/preds_shift_dev_{tune,report}.jsonl.
# Push: python experiments/10-data-shift-dev/kaggle/push.py
import glob, json, os, shutil, subprocess, sys, time

SPLITS = ["data/processed/shift_dev_tune.jsonl", "data/processed/shift_dev_report.jsonl"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0", "sentencepiece", "protobuf"],
               check=True)
hit = glob.glob("/kaggle/input/**/experiments/global/mrc/official_metric.py", recursive=True)
assert hit, "dataset not mounted: " + str(os.listdir("/kaggle/input"))
proj = hit[0].split("/experiments/global/")[0]
assert all(os.path.exists(f"{proj}/{s}") for s in SPLITS), "dataset version without shift-dev files"
work = "/kaggle/working/proj"
shutil.copytree(proj, work, dirs_exist_ok=True)
os.chdir(work)
cks = sorted(glob.glob("/kaggle/input/**/runs/09-plm-reader-nbest/*/seed*/checkpoint.pt", recursive=True))
print("checkpoints:", cks, flush=True)
assert len(cks) == 6, cks
status = {}
for ck in cks:
    run, seed = ck.split("/")[-3], ck.split("/")[-2]
    out = f"/kaggle/working/runs/{run}/{seed}"
    os.makedirs(out, exist_ok=True)
    for s in SPLITS:
        t0 = time.time()
        stem = os.path.basename(s)[:-6]
        rc = subprocess.run([sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--predict-only",
                             "--checkpoint", ck, "--split-file", s, "--out", f"{out}/preds_{stem}.jsonl",
                             "--save-nbest", "20", "--device", "cuda"]).returncode
        status[f"{run}/{seed}/{stem}"] = {"rc": rc, "minutes": round((time.time() - t0) / 60, 1)}
        print("STATUS", json.dumps(status), flush=True)
json.dump(status, open("/kaggle/working/status.json", "w"), indent=1)
shutil.rmtree(work)
