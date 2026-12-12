"""Isolate the decision to abstain while retaining the five-reader ranking and MBR."""
import argparse
import json
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import HERE, DATA, ROOT, READERS, features, load_jsonl, load_preds, course
from score_spans import INDO, inputs, fit, choose, answers, rewards, train_pair, diagnostics, paired
from mbr import top_spans, decode

BASE = HERE.parent / "13-span-scoring"
KEY = json.loads((BASE / "mbr_zero_large.json").read_text())["selected"]


def heads(x, rows):
    y = np.array([not r["is_impossible"] for r in rows])
    linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    tree = HistGradientBoostingClassifier(learning_rate=0.07, max_iter=120, max_leaf_nodes=9,
                                          l2_regularization=5., early_stopping=False, random_state=42)
    return {"linear": linear.fit(x, y), "trees": tree.fit(x, y)}


def read(rows, split, predictors):
    spans, x = inputs(rows, split, INDO + list(READERS), list(READERS))
    z = features(rows, split)
    gates = {"baseline": x["gate"]}
    def expand(extra):
        return np.concatenate([x["gate"], np.repeat(extra[:, None, :], spans.shape[1], axis=1)], axis=2)
    # Reader blocks contain 5 simple scores followed by the 6 concentration measures.
    gates["distribution"] = expand(z[:, [*range(5, 11), *range(16, 22)]])
    for name, predictor in predictors.items():
        gates[name] = expand(predictor.decision_function(z).reshape(-1, 1))
    return spans, x["support"], gates


def apply(train, hold, credit):
    spans, x, gates = train
    choices, u, inputs = hold
    coef, _ = train_pair(x, spans, credit, 0.1)
    scores = u @ coef
    scores[choices == ""] = -np.inf
    proposal = scores.argmax(axis=1)
    answer = {}
    for name, matrix in gates.items():
        fitted = fit(matrix, credit, 0.1)
        answer[name] = choose(fitted, inputs[name], choices) < choices.shape[1]
    return proposal, answer


def predict(rows, split, proposal, masks):
    proposal = decode(rows, proposal, top_spans(rows, split, "large"))[KEY]
    return {name: {r["id"]: proposal[r["id"]] if keep else ""
                   for r, keep in zip(rows, mask, strict=True)} for name, mask in masks.items()}


def subset(data, idx):
    spans, support, gates = data
    return spans[idx], support[idx], {k: v[idx] for k, v in gates.items()}


def run(args):
    dev = load_jsonl(DATA / "dev.jsonl")
    train = load_jsonl(DATA / "train.jsonl")
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        raise ValueError("Dev overlaps train")
    predictors = {} if args.distribution_only else heads(features(train, "train"), train)
    d = read(dev, "dev", predictors)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in dev]
    gains = rewards(dev, d[0])
    proposal = np.zeros(len(dev), dtype=int)
    masks = {k: np.zeros(len(dev), dtype=bool) for k in d[2]}
    for tr, hold in GroupKFold(n_splits=5).split(d[0], groups=groups):
        proposal[hold], valid = apply(subset(d, tr), subset(d, hold), gains[tr])
        for k in valid:
            masks[k][hold] = valid[k]
    oof = predict(dev, "dev", answers(dev, d[0], proposal), masks)
    gold = course.read_reference(DATA / "dev.jsonl")
    scores = {k: course.score_rows(gold, pred)["token_f1"] for k, pred in oof.items()}
    ref = json.loads((BASE / "mbr_zero_large.json").read_text())["oof_f1"][KEY]
    if abs(scores["baseline"] - ref) > 1e-8:
        raise ValueError("Experiment 13 does not reproduce on dev")
    selected = max(scores, key=scores.get)
    report = dict(oof_f1=scores, selected=selected)
    print(report, flush=True)
    if args.dev_only:
        return
    split = "test" if args.test else "official_val"
    path = ROOT.parent / "test.jsonl" if args.test else DATA / "official_val.jsonl"
    name = "distribution" if args.distribution_only else "calibration"
    metrics = HERE / f"{name}.json"
    if args.test and json.loads(metrics.read_text())["selected"] != selected:
        raise ValueError("Selection changed")
    if selected != "baseline":
        rows = load_jsonl(path)
        if {r["id"] for r in dev + train} & {r["id"] for r in rows}:
            raise ValueError("Target overlaps training")
        target = read(rows, split, predictors)
        idx, gates = apply(d, target, gains)
        preds = predict(rows, split, answers(rows, target[0], idx), gates)
        pred = preds[selected]
        ref = load_preds(BASE / f"out/mbr_zero_large_{split}.jsonl")
        baseline = {i: p["pred"] for i, p in ref.items()}
        if preds["baseline"] != baseline:
            raise ValueError("Experiment 13 does not reproduce on target")
        if not args.test:
            report.update(scores=course.score_rows(course.read_reference(path), pred),
                          errors=diagnostics(rows, pred), vs_13=paired(rows, pred, baseline))
            print(report, flush=True)
        (HERE / "out").mkdir(exist_ok=True)
        with (HERE / f"out/{name}_{split}.jsonl").open("w") as f:
            for i, t in pred.items():
                f.write(json.dumps(dict(id=i, pred=t), ensure_ascii=False) + "\n")
    if not args.test:
        metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distribution-only", action="store_true")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--dev-only", action="store_true")
    phase.add_argument("--test", action="store_true")
    run(parser.parse_args())
