"""Estimate expected token credit for a proposed span and for the empty answer separately."""
import argparse
import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from probe import DATA, HERE, answers, choose, course, diagnostics, load_jsonl, load_preds, paired
from rank import inputs, train_pair, rerank
from verify_f1 import fit, rewards


def probability(x, y, target, c, weight=1.0):
    """Fractional Bernoulli targets via weighted positive and negative examples."""
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    clf = LogisticRegression(C=c, max_iter=1000)
    clf.fit(np.vstack([z, z]), np.repeat([1, 0], len(z)),
            sample_weight=weight * np.r_[y, 1 - y])
    return clf.predict_proba(scaler.transform(target))[:, 1]


def predict(x, spans, gains, target, choices):
    n, k = choices.shape
    # The ranker selects a span even for low-confidence questions. The gate acts separately.
    w, _ = train_pair(x["style"], spans, gains, 0.1)
    top = rerank(np.zeros(n, dtype=int), choices, target["style"], w)
    old = choose(fit(x["reader"], gains, 0.1), target["reader"], choices)
    yield "rank", np.where(old == k, k, top)
    has = gains[:, -1] == 0
    for c in [0.01, 0.1, 1.0]:
        p = probability(x["reader"].mean(1), has.astype(float), target["reader"].mean(1), c)
        for key in ("reader", "style"):
            credit = probability(np.vstack(x[key][has]), gains[has, :-1].ravel(),
                                 np.vstack(target[key]), c, 1 / k).reshape(n, k)
            credit[choices == ""] = -1
            for action, idx in [("rank", top), ("max", credit.argmax(axis=1))]:
                prefer = p * credit[np.arange(n), idx] > 1 - p
                yield f"{key}_{action}_{c}", np.where(prefer, idx, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-only", action="store_true")
    args = ap.parse_args()
    dev = load_jsonl(DATA / "dev.jsonl")
    spans, x = inputs(dev, "dev")
    gains = rewards(dev, spans)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in dev]
    scores = {}
    for tr, va in GroupKFold(5).split(spans, groups=groups):
        models = predict({k: v[tr] for k, v in x.items()}, spans[tr], gains[tr],
                         {k: v[va] for k, v in x.items()}, spans[va])
        for name, idx in models:
            scores.setdefault(name, np.zeros(len(dev)))[va] = gains[va, idx]
    means = {k: v.mean() for k, v in scores.items()}
    best = max(means, key=means.get)
    report = dict(selected=best, oof_f1=means)
    print(json.dumps(report, indent=2), flush=True)
    if args.dev_only:
        return
    if best != "rank":
        path = DATA / "official_val.jsonl"
        rows = load_jsonl(path)
        if {r["id"] for r in dev} & {r["id"] for r in rows}:
            raise ValueError("Split overlap")
        candidates, u = inputs(rows, "official_val")
        picks = dict(predict(x, spans, gains, u, candidates))
        baseline = answers(rows, candidates, picks["rank"])
        ref = load_preds(HERE / "out/rank_official_val.jsonl")
        if baseline != {i: p["pred"] for i, p in ref.items()}:
            raise ValueError("Failed to reproduce rank baseline")
        pred = answers(rows, candidates, picks[best])
        report.update(scores=course.score_rows(course.read_reference(path), pred),
                      errors=diagnostics(rows, pred), vs_rank=paired(rows, pred, baseline))
        print(report["scores"], report["errors"], report["vs_rank"])
        with (HERE / "out/utility_official_val.jsonl").open("w") as f:
            for i, text in pred.items():
                f.write(json.dumps(dict(id=i, pred=text), ensure_ascii=False) + "\n")
    (HERE / "utility.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
