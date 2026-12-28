"""Single seeds vs the three-seed logit ensemble of Pipeline 1's span-extraction model (XLM-R large, experiment 09/11),
scored on test gold. Analysis only: thresholds are the ones experiment 11 chose on val_tune (IDK-MRC passages) and
shift_dev_tune (student passages); nothing is tuned on test. Writes analysis/seed_ensemble.md.

Bias/variance view (per-question score loss 1 - (EM+F1)/2): the ensemble's loss stands in for the bias term, and the
mean single-seed loss minus the ensemble's loss is the part removed by averaging (variance across seeds).
"""
import json
import statistics as st
import sys
from pathlib import Path

import convention_instances as C

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.ensemble import ensemble  # noqa: E402
from mrc.official_metric import best_threshold  # noqa: E402
from mrc.test_segments import segmenter  # noqa: E402

SEEDS = [13, 42, 87]
R09 = ROOT / "experiments/09-plm-reader-nbest/runs/xlmr_large"
R10 = ROOT / "experiments/10-data-shift-dev/kaggle/out/runs/xlmr_large"


def jl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def load(split, k):
    d = (R10 if split.startswith("shift_dev") else R09) / f"seed{k}"
    return {p["id"]: p for p in jl(d / f"preds_{split}.jsonl")}


def qscore(p, g):
    if g["is_impossible"]:
        return 1.0 if not p else 0.0
    em, f1 = C.score(p, [a["text"] for a in g["answers"]])
    return (em + f1) / 2


def main():
    seg = segmenter()
    tune = {s: jl(ROOT / f"data/processed/{s}.jsonl") for s in ("val_tune", "shift_dev_tune")}
    test_ctx = {g["id"]: g["context"] for g in jl(ROOT / "data/processed/official_test.jsonl")}
    seeds = {s: {k: load(s, k) for k in SEEDS} for s in ("val_tune", "shift_dev_tune", "official_test")}
    systems = {f"seed {k}": {s: seeds[s][k] for s in seeds} for k in SEEDS}
    systems["3-seed ensemble"] = {s: ensemble([seeds[s][k] for k in SEEDS]) for s in seeds}
    final, thr = {}, {}
    for name, P in systems.items():
        t = {"idk": best_threshold(tune["val_tune"], P["val_tune"])[0],
             "new": best_threshold(tune["shift_dev_tune"], P["shift_dev_tune"])[0]}
        thr[name] = t
        final[name] = {i: "" if p["na_prob"] > t[seg(test_ctx[i])] else p["pred"].strip()
                       for i, p in P["official_test"].items()}
    subsets = {"all": C.gold, "IDK-MRC": [g for g in C.gold if C.seg_of[g["id"]] == "idk"],
               "student": [g for g in C.gold if C.seg_of[g["id"]] == "new"]}
    q = {n: {g["id"]: qscore(final[n][g["id"]], g) for g in C.gold} for n in final}
    sc = {n: {s: 100 * sum(q[n][g["id"]] for g in gs) / len(gs) for s, gs in subsets.items()} for n in final}
    singles = [f"seed {k}" for k in SEEDS]
    L = ["# 36 · single seeds vs the three-seed ensemble on test (written by seed_ensemble.py)", "",
         "Pipeline 1's span-extraction model (XLM-R large, seeds 13/42/87, experiment 09) and its equal logit mean "
         "(experiment 11). Thresholds per passage source chosen on val_tune / shift_dev_tune, as in submission #1; "
         "none on test. Score = (EM+F1)/2.", "",
         "| reader | all (1,935) | IDK-MRC (838) | student (1,097) | threshold IDK-MRC | threshold student |",
         "|---|---|---|---|---|---|"]
    for n in final:
        L.append(f"| {n} | {sc[n]['all']:.2f} | {sc[n]['IDK-MRC']:.2f} | {sc[n]['student']:.2f} | "
                 f"{thr[n]['idk']:.3f} | {thr[n]['new']:.3f} |")
    L += ["", "| quantity | all | IDK-MRC | student |", "|---|---|---|---|"]
    row = lambda lab, f: L.append(f"| {lab} | " + " | ".join(f"{f(s):.2f}" for s in subsets) + " |")  # noqa: E731
    row("mean single seed", lambda s: st.mean(sc[n][s] for n in singles))
    row("seed SD", lambda s: st.stdev(sc[n][s] for n in singles))
    row("seed range", lambda s: max(sc[n][s] for n in singles) - min(sc[n][s] for n in singles))
    row("ensemble", lambda s: sc["3-seed ensemble"][s])
    row("ensemble − mean single (variance removed)", lambda s: sc["3-seed ensemble"][s] - st.mean(sc[n][s] for n in singles))
    row("loss of ensemble (bias proxy, 100 − score)", lambda s: 100 - sc["3-seed ensemble"][s])

    def frac(s, cond):
        gs = subsets[s]
        return 100 * sum(cond(g["id"]) for g in gs) / len(gs)
    row("% questions where seeds' answers differ", lambda s: frac(s, lambda i: len({final[n][i] for n in singles}) > 1))
    row("% where seeds split answer vs abstain", lambda s: frac(s, lambda i: len({final[n][i] == "" for n in singles}) > 1))
    row("best-of-3 seeds per question (oracle)", lambda s: 100 * sum(max(q[n][g["id"]] for n in singles)
                                                                     for g in subsets[s]) / len(subsets[s]))
    L.append("")
    (HERE / "analysis/seed_ensemble.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
