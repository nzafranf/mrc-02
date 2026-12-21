"""Compare independent train-only answerability probes on frozen answer proposals."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "11-f1-verifier"))
from fusion import INDO, KAGGLE, build, load_view, tune
from verify_f1 import DATA, ROOT, answers, choose, course, load_jsonl, load_preds, paired, q_probe

READERS = INDO + ["zero"]
LAYERS = [7, 12]
REVISION = "a5fab9908c8d856e8c583fd41ba6d92444e46477"


def read_npz(path, rows):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if str(data["revision"]) != REVISION or data["ids"].tolist() != [r["id"] for r in rows]:
        raise ValueError(f"Unexpected model or ID ordering in {path}")
    idx = data["index"]
    if not np.array_equal(np.unique(idx), np.arange(len(rows))):
        raise ValueError(f"Not all examples have windows in {path}")
    if any(data[f"layer{layer}"].shape != (len(idx), 768) for layer in LAYERS):
        raise ValueError(f"Unexpected feature shape in {path}")
    return data


def train_heads(data):
    idx = data["index"]
    weights = 1.0 / np.bincount(idx)[idx]
    heads = {}
    for layer in LAYERS:
        key = f"layer{layer}"
        x = data[key].astype(float)
        scaler = StandardScaler().fit(x, sample_weight=weights)
        clf = LogisticRegression(C=0.01, max_iter=2000).fit(scaler.transform(x), data["labels"],
                                                            sample_weight=weights)
        heads[key] = scaler, clf
    return heads


def head_logits(heads, data):
    results = {}
    for key, (scaler, clf) in heads.items():
        window = clf.decision_function(scaler.transform(data[key].astype(float)))
        score = np.full(len(data["ids"]), -np.inf)
        np.maximum.at(score, data["index"], window)
        if not np.isfinite(score).all():
            raise ValueError(f"Non-finite score for {key}")
        results[key] = score
    return results


def append(x, features, keys):
    if not keys:
        return x
    z = np.column_stack([features[k] for k in keys])
    return np.concatenate([x, np.repeat(z[:, None, :], x.shape[1], axis=1)], axis=2)


def reader_inputs(rows, split):
    models = {k: load_view(k, split, rows) for k in READERS}
    return build(rows, models, READERS)


def diagnostics(rows, preds):
    values = dict(false_abstentions=0, false_answers=0, wrong_span=0, partial=0, correct=0)
    for row in rows:
        p = preds[row["id"]]
        if row["is_impossible"]:
            key = "false_answers" if p else "correct"
        elif not p:
            key = "false_abstentions"
        else:
            f = max(course.pair_scores(p, a["text"])[1] for a in row["answers"])
            key = "correct" if f == 1 else ("partial" if f > 0 else "wrong_span")
        values[key] += 1
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=KAGGLE / "probe")
    ap.add_argument("--lexical-only", action="store_true")
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test and (a.dev_only or a.lexical_only):
        ap.error("Test inference requires the complete, previously selected feature set")
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    train, dev = [load_jsonl(DATA / f"{s}.jsonl") for s in ("train", "dev")]
    split = "test" if a.test else "official_val"
    target = ROOT.parent / "test.jsonl" if a.test else DATA / "official_val.jsonl"
    rows = [] if a.dev_only else load_jsonl(target)
    if {r["id"] for r in train + dev} & {r["id"] for r in rows}:
        raise ValueError("Target IDs overlap fitting data")
    lexical = -q_probe(train, dev + rows)
    dev_signals, target_signals = {"question": lexical[:len(dev)]}, {"question": lexical[len(dev):]}
    variants = {"baseline": [], "question": ["question"]}
    if not a.lexical_only:
        heads = train_heads(read_npz(a.features / "train.npz", train))
        dev_signals.update(head_logits(heads, read_npz(a.features / "dev.npz", dev)))
        variants.update(middle=["layer7"], final=["layer12"], both=["layer7", "layer12"])
    dev_spans, x = reader_inputs(dev, "dev")
    fitted, report = {}, {"trials": {}, "dev_probe_auc": {}}
    for key, values in dev_signals.items():
        report["dev_probe_auc"][key] = roc_auc_score([not r["is_impossible"] for r in dev], values)
    for name, keys in variants.items():
        stats, fitted[name] = tune(dev, dev_spans, append(x, dev_signals, keys))
        report["trials"][name] = stats
        print(name, stats["C"], stats["dev_oof_f1"], flush=True)
    best = max(variants, key=lambda name: report["trials"][name]["dev_oof_f1"])
    report["selected"] = best
    print("Selected", best, flush=True)
    if a.dev_only:
        return
    if a.test:
        fixed = json.loads((HERE / "metrics.json").read_text())
        if fixed["selected"] != best or fixed["trials"][best]["C"] != report["trials"][best]["C"]:
            raise ValueError("Selection differs from the recorded validation run")
    if not a.lexical_only and (not a.test or best in ("middle", "final", "both")):
        path = out / "test.npz" if a.test else a.features / "official_val.npz"
        target_signals.update(head_logits(heads, read_npz(path, rows)))
    spans, u = reader_inputs(rows, split)
    if not a.test:
        gold = course.read_reference(target)
        ref = load_preds(HERE.parent / "11-f1-verifier/out/fusion_zero_official_val.jsonl")
        reference = {i: p["pred"] for i, p in ref.items()}
    for name, keys in variants.items():
        if a.test and name != best:
            continue
        predictions = answers(rows, spans, choose(fitted[name], append(u, target_signals, keys), spans))
        if not a.test:
            if name == "baseline" and reference != predictions:
                raise ValueError("Baseline must reproduce experiment 11 exactly")
            trial = report["trials"][name]
            trial["scores"] = course.score_rows(gold, predictions)
            trial["errors"] = diagnostics(rows, predictions)
            trial["vs_baseline"] = paired(rows, predictions, reference)
            print(name, trial["scores"]["token_f1"], trial["errors"], flush=True)
        if name == best:
            prefix = "lexical" if a.lexical_only else "probe"
            with (out / f"{prefix}_{split}.jsonl").open("w") as f:
                for i, t in predictions.items():
                    f.write(json.dumps(dict(id=i, pred=t), ensure_ascii=False) + "\n")
    if not a.test:
        dest = HERE / ("lexical.json" if a.lexical_only else "metrics.json")
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
