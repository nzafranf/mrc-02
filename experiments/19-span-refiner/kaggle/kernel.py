# 19 span refiner, Kaggle GPU kernel. Mounts pbm-mrc-proj (code: 04's plm_qa.py) and pbm-mrc-19-refine (marked inputs
# built by experiments/19-span-refiner/build_data.py; no test gold). Trains XLM-R large on train_refine, selects the
# epoch on val_tune_refine (official score), predicts the other marked splits with the top 20 spans.
import glob, json, os, shutil, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0", "sentencepiece", "protobuf"],
               check=True)
hit = glob.glob("/kaggle/input/**/experiments/04-plm-indobert/plm_qa.py", recursive=True)
assert hit, "pbm-mrc-proj not mounted: " + str(os.listdir("/kaggle/input"))
proj = hit[0].split("/experiments/04-plm-indobert/")[0]
dat = glob.glob("/kaggle/input/**/train_refine.jsonl", recursive=True)
assert dat, "pbm-mrc-19-refine not mounted"
work = "/kaggle/working/proj"
shutil.copytree(proj, work, dirs_exist_ok=True)
os.makedirs(f"{work}/data/refine", exist_ok=True)
for f in glob.glob(os.path.dirname(dat[0]) + "/*.jsonl"):
    shutil.copy(f, f"{work}/data/refine/")
os.chdir(work)
out = "/kaggle/working/runs/19-span-refiner/xlmr_large_refine/seed13"
pred = [f"data/refine/{s}_refine.jsonl" for s in ("val_report", "shift_dev_tune", "shift_dev_report", "official_test")]
cmd = [sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--run-name", "xlmr_large_refine",
       "--model-name", "FacebookAI/xlm-roberta-large", "--seed", "13", "--epochs", "3", "--warmup-ratio", "0.1",
       "--lr", "1.5e-5", "--batch-size", "8", "--grad-accum", "2", "--out-dir", out,
       "--train-file", "data/refine/train_refine.jsonl", "--dev-file", "data/refine/val_tune_refine.jsonl",
       "--save-nbest", "20", "--select-metric", "official", "--also-predict", *pred, "--device", "cuda", "--fp16"]
print(" ".join(cmd), flush=True)
t0 = time.time()
rc = subprocess.run(cmd).returncode
for a, b in (("preds_dev.jsonl", "preds_val_tune_refine.jsonl"), ("metrics_dev.json", "metrics_val_tune_refine.json")):
    if os.path.exists(f"{out}/{a}"):
        os.replace(f"{out}/{a}", f"{out}/{b}")
print("STATUS", json.dumps({"rc": rc, "minutes": round((time.time() - t0) / 60, 1),
                            "files": sorted(os.listdir(out)) if os.path.isdir(out) else []}), flush=True)
shutil.rmtree(work)
