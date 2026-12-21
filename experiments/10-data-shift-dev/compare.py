"""Score the 09 readers on shift-dev and check PREREG.md S1 (no inference).

  python experiments/10-data-shift-dev/compare.py [--n-boot 10000]
Predictions come from the Kaggle kernel pbm-mrc-10-shiftdev-predict (kaggle/out/runs/<model>/seed<k>/). Each run
uses the NA threshold it chose on val_tune (09), unchanged. S1 compares XLM-R on shift_dev_report with XLM-R on
val_report (09). Writes analysis/results.md.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R09 = ROOT / "experiments/09-plm-reader-nbest/runs"
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.official_metric import aggregate, best_threshold, per_example  # noqa: E402

MODELS, SEEDS = ["xlmr_large", "mdeberta_v3_base"], [13, 42, 87]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


ap = argparse.ArgumentParser()
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()
data = {s: jl(ROOT / f"data/processed/{s}.jsonl") for s in ("shift_dev_tune", "shift_dev_report", "val_report")}

rows, res = [], defaultdict(dict)
for m in MODELS:
    for s in SEEDS:
        thr = json.load(open(R09 / m / f"seed{s}" / "metrics_val_tune.json"))["official_best_threshold"]
        for split, gold in data.items():
            pf = (R09 / m / f"seed{s}" / "preds_val_report.jsonl" if split == "val_report"
                  else HERE / "kaggle/out/runs" / m / f"seed{s}" / f"preds_{split}.jsonl")
            preds = {p["id"]: p for p in jl(pf)}
            sc = per_example(gold, preds, thr)
            r = aggregate(sc)
            nothr = aggregate(per_example(gold, preds, 1e9))  # never abstain
            res[(m, split)][s] = (r, sc, nothr["score"], best_threshold(gold, preds)[1])
            rows.append(f"| {m} | {s} | {split} | {r['score']:.2f} | {r['exact']:.2f} | {r['f1']:.2f} | "
                        f"{r['HasAns_f1']:.2f} | {r['NoAns_acc']:.2f} | {r['pred_noans_rate']:.1f} | "
                        f"{nothr['score']:.2f} | {res[(m, split)][s][3]:.2f} |")


def mean_sd(m, split, k):
    v = np.array([res[(m, split)][s][0][k] for s in SEEDS])
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


summ = [f"| {m} | {split} | {mean_sd(m, split, 'score')} | {mean_sd(m, split, 'HasAns_f1')} | "
        f"{mean_sd(m, split, 'pred_noans_rate')} | "
        f"{np.mean([res[(m, split)][s][2] for s in SEEDS]):.2f} | {np.mean([res[(m, split)][s][3] for s in SEEDS]):.2f} |"
        for m in MODELS for split in data]

# S1: XLM-R, shift_dev_report vs val_report (independent samples): bootstrap passages within each set
rng = np.random.default_rng(0)


def boot_means(split):
    gold = data[split]
    per_q = np.mean([[res[("xlmr_large", split)][s][1][g["id"]]["score"] for g in gold] for s in SEEDS], 0) * 100
    grp = defaultdict(list)
    for i, g in enumerate(gold):
        grp[g["context"]].append(i)
    sums = np.array([per_q[ix].sum() for ix in grp.values()])
    sizes = np.array([len(ix) for ix in grp.values()])
    k = rng.integers(0, len(sums), size=(a.n_boot, len(sums)))
    return per_q.mean(), sums[k].sum(1) / sizes[k].sum(1)


mv, bv = boot_means("val_report")
ms, bs = boot_means("shift_dev_report")
gap = mv - ms
lo, hi = np.percentile(bv - bs, [2.5, 97.5])
s1 = gap >= 10

out = HERE / "analysis/results.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join([
    "# 10 results: 09 readers on shift-dev (written by compare.py)", "",
    f"shift_dev_tune {len(data['shift_dev_tune'])} questions, shift_dev_report {len(data['shift_dev_report'])}, "
    f"val_report {len(data['val_report'])} (from 09). Threshold: each run's val_tune threshold. 'never abstain' = "
    "always answer the best span; 'oracle' = the split's own best threshold (upper bound, not a result).", "",
    "## Per model (mean ± sd over 3 seeds)", "",
    "| model | split | score | HasAns F1 | pred NA % | never abstain | oracle |", "|---|---|---|---|---|---|---|",
    *summ, "",
    "## S1: XLM-R, val_report minus shift_dev_report", "",
    f"Gap {gap:.2f} points (3-seed mean per question), 95% CI [{lo:.2f}, {hi:.2f}] from independent passage "
    f"bootstraps of each set ({a.n_boot}). S1 (gap at least 10): {'held' if s1 else 'failed'}.", "",
    "## Per run", "",
    "| model | seed | split | score | EM | F1 | HasAns F1 | NoAns acc | pred NA % | never abstain | oracle |",
    "|---|---|---|---|---|---|---|---|---|---|---|", *rows, ""]), encoding="utf-8")
print(out.read_text(encoding="utf-8"))
