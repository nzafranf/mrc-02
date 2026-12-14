"""09 results with the official metric, and the checks for PREREG.md E1 to E3 (no inference).

  python experiments/09-plm-reader-nbest/compare.py [--n-boot 10000]
Each run is scored on val_report at the NA threshold it selected on val_tune (metrics_val_tune.json). The bootstrap
resamples passages, not questions, because questions on one passage are not independent. Writes analysis/results.md.
Predictions stay local (gitignored); this script and its output are committed.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.official_metric import aggregate, best_threshold, per_example  # noqa: E402

MODELS = ["xlmr_large", "mdeberta_v3_base"]
SEEDS = [13, 42, 87]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


ap = argparse.ArgumentParser()
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()
tune, report = jl(ROOT / "data/processed/val_tune.jsonl"), jl(ROOT / "data/processed/val_report.jsonl")
ids = [g["id"] for g in report]
has = np.array([bool(g.get("answers")) for g in report])
groups = defaultdict(list)
for i, g in enumerate(report):
    groups[g["context"]].append(i)
groups = list(groups.values())

rows, per_seed, scores = [], defaultdict(dict), {}
for m in MODELS:
    for s in SEEDS:
        d = HERE / "runs" / m / f"seed{s}"
        met = json.load(open(d / "metrics_val_tune.json"))
        thr = met["official_best_threshold"]
        t = met["official_at_best_threshold"]
        rp = {p["id"]: p for p in jl(d / "preds_val_report.jsonl")}
        sc = per_example(report, rp, thr)
        r = aggregate(sc)
        _, oracle = best_threshold(report, rp)
        scores[(m, s)] = np.array([sc[i]["score"] for i in ids]) * 100
        per_seed[m][s] = (t["score"], r["score"])
        rows.append(f"| {m} | {s} | {met['best_epoch']} | {thr:.2f} | {t['score']:.2f} | {r['score']:.2f} | "
                    f"{r['exact']:.2f} | {r['f1']:.2f} | {r['HasAns_f1']:.2f} | {r['NoAns_acc']:.2f} | "
                    f"{r['pred_noans_rate']:.1f} | {oracle:.2f} |")

summ = []
for m in MODELS:
    tu = np.array([per_seed[m][s][0] for s in SEEDS])
    rp = np.array([per_seed[m][s][1] for s in SEEDS])
    summ.append(f"| {m} | {tu.mean():.2f} | {rp.mean():.2f} ± {rp.std(ddof=1):.2f} | {rp.max() - rp.min():.2f} | "
                f"{(rp - tu).mean():+.2f} |")


def boot(diff, rng):
    """Passage-clustered bootstrap of the mean of a per-question difference."""
    sums = np.array([diff[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    k = rng.integers(0, len(groups), size=(a.n_boot, len(groups)))
    bs = sums[k].sum(1) / sizes[k].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / a.n_boot)
    return lo, hi, p


rng = np.random.default_rng(0)
x = np.mean([scores[("xlmr_large", s)] for s in SEEDS], 0)
y = np.mean([scores[("mdeberta_v3_base", s)] for s in SEEDS], 0)
d = x - y
lo, hi, p = boot(d, rng)
e1 = (f"| xlmr_large - mdeberta_v3_base (3-seed mean per question) | {d.mean():+.2f} | [{lo:.2f}, {hi:.2f}] | "
      f"{p:.4f} | {d[has].mean():+.2f} | {d[~has].mean():+.2f} |")
seedpairs = []
for s1, s2 in [(13, 42), (13, 87), (42, 87)]:
    dd = scores[("xlmr_large", s1)] - scores[("xlmr_large", s2)]
    l2, h2, p2 = boot(dd, rng)
    seedpairs.append(f"| xlmr seed{s1} - seed{s2} | {dd.mean():+.2f} | [{l2:.2f}, {h2:.2f}] | {p2:.4f} |")

xr = np.array([per_seed["xlmr_large"][s][1] for s in SEEDS])
md = np.array([per_seed["mdeberta_v3_base"][s][1] for s in SEEDS])
e1_ok = xr.mean() > md.mean() and lo > 0
e2_ok = xr.max() - xr.min() <= 1.0
e3_ok = all(per_seed[m][s][1] < per_seed[m][s][0] for m in MODELS for s in SEEDS)

out = HERE / "analysis/results.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join([
    "# 09 results (written by compare.py)", "",
    f"Official score = (EM + F1) / 2, organizers' normalization. val_tune: {len(tune)} questions; val_report: "
    f"{len(report)} questions, {len(groups)} passages, {(~has).sum()} unanswerable. Threshold chosen on val_tune, "
    "applied unchanged to val_report. 'oracle' = val_report's own best threshold (upper bound, not a result).", "",
    "## Per run", "",
    "| model | seed | epoch | NA thr | val_tune score | val_report score | EM | F1 | HasAns F1 | NoAns acc | "
    "pred NA % | oracle |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|", *rows, "",
    "## Per model (val_report, 3 seeds)", "",
    "| model | val_tune mean | val_report mean ± sd | seed range | report - tune |",
    "|---|---|---|---|---|", *summ, "",
    f"## Paired bootstrap on val_report ({a.n_boot} resamples of passages)", "",
    "| comparison | mean diff | 95% CI | p (two-sided) | diff HasAns | diff NoAns |",
    "|---|---|---|---|---|---|", e1, "",
    "| seed pair | mean diff | 95% CI | p |", "|---|---|---|---|", *seedpairs, "",
    "## Expectations (PREREG.md)", "",
    f"- E1 (XLM-R ahead of mDeBERTa, CI above 0): {'held' if e1_ok else 'failed'}.",
    f"- E2 (XLM-R seed range at most 1 point): {'held' if e2_ok else 'failed'} ({xr.max() - xr.min():.2f}).",
    f"- E3 (val_report below val_tune for every run): {'held' if e3_ok else 'failed'}.", ""]), encoding="utf-8")
print(out.read_text(encoding="utf-8"))
