"""11: XLM-R seed ensemble and a no-answer threshold per passage segment (see PREREG.md). CPU only, no inference.

  python experiments/11-ens-seed-segment-threshold/run.py [--n-boot 10000]
Reads the 09 predictions (val_tune, val_report, official_test) and the 10 shift-dev predictions, all with top-20
candidate spans. Writes analysis/results.md (committed) and, for every system, runs/<system>/preds_official_test.jsonl
with the final decision in `pred` (gitignored; turn into a submission with mrc.make_submission --as-is).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.ensemble import ensemble  # noqa: E402
from mrc.official_metric import aggregate, best_threshold, per_example  # noqa: E402
from mrc.test_segments import segmenter  # noqa: E402

SEEDS, SINGLE = [13, 42, 87], 87
R09 = ROOT / "experiments/09-plm-reader-nbest/runs/xlmr_large"
R10 = ROOT / "experiments/10-data-shift-dev/kaggle/out/runs/xlmr_large"
SPLITS = ["val_tune", "val_report", "shift_dev_tune", "shift_dev_report", "official_test"]
N_TEST = {"idk": 838, "new": 1097}


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load(split, seed):
    d = (R10 if split.startswith("shift_dev") else R09) / f"seed{seed}"
    return {p["id"]: p for p in jl(d / f"preds_{split}.jsonl")}


def decide(preds, gold, seg, thr):
    """Apply the threshold of each question's segment; returns {id: {pred, na_prob}} with pred final."""
    return {g["id"]: {"pred": "" if preds[g["id"]]["na_prob"] > thr[seg(g["context"])] else preds[g["id"]]["pred"]}
            for g in gold}


ap = argparse.ArgumentParser()
ap.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()
seg = segmenter()
gold = {s: jl(ROOT / f"data/processed/{s}.jsonl") for s in SPLITS}
seeds = {s: {k: load(s, k) for k in SEEDS} for s in SPLITS}
preds = {}
for s in SPLITS:
    for k in SEEDS:
        preds[(f"seed{k}", s)] = seeds[s][k]
    preds[("ens", s)] = ensemble([seeds[s][k] for k in SEEDS])

# thresholds, chosen on the tune splits only
thr = {}
for src in [f"seed{k}" for k in SEEDS] + ["ens"]:
    g_thr = best_threshold(gold["val_tune"], preds[(src, "val_tune")])[0]
    n_thr = best_threshold(gold["shift_dev_tune"], preds[(src, "shift_dev_tune")])[0]
    thr[src] = {"global": {"idk": g_thr, "new": g_thr}, "seg": {"idk": g_thr, "new": n_thr}}

SYSTEMS = {"S87": ("seed87", "global"), "S87+seg": ("seed87", "seg"), "ENS": ("ens", "global"),
           "ENS+seg": ("ens", "seg")}
EXTRA = {f"seed{k}": (f"seed{k}", "global") for k in SEEDS}  # for H1 (mean single seed)
scores, table, test_na = {}, [], {}
for name, (src, mode) in {**SYSTEMS, **EXTRA}.items():
    t = thr[src][mode]
    for s in ("val_report", "shift_dev_report"):
        scores[(name, s)] = per_example(gold[s], decide(preds[(src, s)], gold[s], seg, t))
    idk_vr = {g["id"]: scores[(name, "val_report")][g["id"]] for g in gold["val_report"]
              if seg(g["context"]) == "idk"}
    vr, sd, vi = (aggregate(scores[(name, "val_report")]), aggregate(scores[(name, "shift_dev_report")]),
                  aggregate(idk_vr))
    proxy = (N_TEST["idk"] * vi["score"] + N_TEST["new"] * sd["score"]) / sum(N_TEST.values())
    dec = decide(preds[(src, "official_test")], gold["official_test"], seg, t)
    na = Counter((seg(g["context"]), dec[g["id"]]["pred"] == "") for g in gold["official_test"])
    test_na[name] = {sg: 100 * na[(sg, True)] / N_TEST[sg] for sg in N_TEST}
    table.append((name, t, vr, sd, proxy))
    if name in SYSTEMS:
        out = HERE / "runs" / name.replace("+", "_")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
            for g in gold["official_test"]:
                f.write(json.dumps({"id": g["id"], "pred": dec[g["id"]]["pred"], "segment": seg(g["context"])},
                                   ensure_ascii=False) + "\n")

rng = np.random.default_rng(0)


def boot(x, y, split):
    g = gold[split]
    d = np.array([scores[(x, split)][e["id"]]["score"] - scores[(y, split)][e["id"]]["score"] for e in g]) * 100
    grp = defaultdict(list)
    for i, e in enumerate(g):
        grp[e["context"]].append(i)
    sums = np.array([d[ix].sum() for ix in grp.values()])
    sizes = np.array([len(ix) for ix in grp.values()])
    k = rng.integers(0, len(sums), size=(a.n_boot, len(sums)))
    bs = sums[k].sum(1) / sizes[k].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / a.n_boot)
    return f"| {x} - {y} | {split} | {d.mean():+.2f} | [{lo:.2f}, {hi:.2f}] | {p:.4f} |"


comps = [boot(x, y, s) for x, y in [("ENS", "S87"), ("S87+seg", "S87"), ("ENS+seg", "ENS"), ("ENS+seg", "S87")]
         for s in ("val_report", "shift_dev_report")]

res = {n: (vr["score"], sd["score"], px) for n, _, vr, sd, px in table}
mean_single = [np.mean([res[f"seed{k}"][i] for k in SEEDS]) for i in (0, 1)]
h1 = res["ENS"][0] >= mean_single[0] and res["ENS"][1] >= mean_single[1]
d2 = res["ENS+seg"][1] - res["ENS"][1]
h2_line = next(c for c in comps if c.startswith("| ENS+seg - ENS | shift_dev_report"))
h2 = d2 >= 3 and float(h2_line.split("[")[1].split(",")[0]) > 0
h3 = max(SYSTEMS, key=lambda n: res[n][2]) == "ENS+seg"


def fmt(t):
    return f"{t:.3f}" if abs(t) < 1e8 else ("never" if t > 0 else "always")


rows = [f"| {n} | {fmt(t['idk'])} | {fmt(t['new'])} | {vr['score']:.2f} | {vr['HasAns_f1']:.2f} | "
        f"{vr['NoAns_acc']:.2f} | {sd['score']:.2f} | {sd['HasAns_f1']:.2f} | {sd['pred_noans_rate']:.1f} | "
        f"{px:.2f} | {test_na[n]['idk']:.1f} | {test_na[n]['new']:.1f} |" for n, t, vr, sd, px in table]
out = HERE / "analysis/results.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join([
    "# 11 results (written by run.py)", "",
    "Thresholds: idk from val_tune, new from shift_dev_tune (seg) or val_tune (global). Proxy = test-weighted mix of "
    "val_report idk questions and shift_dev_report. Test NA % = share of test questions left unanswered (no gold).",
    "", "| system | thr idk | thr new | val_report | VR HasAns F1 | VR NoAns acc | shift_report | SR HasAns F1 | "
    "SR pred NA % | proxy | test NA % idk | test NA % new |", "|---|---|---|---|---|---|---|---|---|---|---|---|",
    *rows, "", f"Mean single seed (global threshold): val_report {mean_single[0]:.2f}, shift_dev_report "
    f"{mean_single[1]:.2f}.", "",
    f"## Paired bootstrap ({a.n_boot} passage resamples)", "",
    "| comparison | split | mean diff | 95% CI | p |", "|---|---|---|---|---|", *comps, "",
    "## Expectations (PREREG.md)", "",
    f"- H1 (ENS at least mean single seed on both report splits): {'held' if h1 else 'failed'}.",
    f"- H2 (segment threshold adds at least 3 to ENS on shift_dev_report, CI above 0): {'held' if h2 else 'failed'} "
    f"({d2:+.2f}).",
    f"- H3 (ENS+seg has the best proxy): {'held' if h3 else 'failed'}.", ""]), encoding="utf-8")
print(out.read_text(encoding="utf-8"))
