"""Fit and evaluate IndoBERT seed consensus, or predict an unlabeled split."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "global"))
from mrc.evaluate import aggregate, best_na_threshold, gold_texts, load_jsonl, normalize_answer, per_example_scores
from mrc.paths import ROOT

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DEV = ROOT / "data/processed/dev.jsonl"
PLM = ROOT / "experiments/04-plm-indobert/runs/plm_indobert_full"
SEEDS = (13, 42, 87)
FEATURES = ("empty", "vote_share", "mean_na_margin", "supporting_na_margin", "token_count", "empty_x_mean_margin")
VARIANTS = ("single_seed", "vote", "learned")


@dataclass
class Candidate:
    text: str
    start: int
    supporting_margins: list[float]


def read_runs(paths: list[Path], ids: set[str]) -> list[dict]:
    runs = []
    for path in paths:
        rows = load_jsonl(path)
        run = {p["id"]: p for p in rows}
        if len(run) != len(rows) or run.keys() != ids:
            raise ValueError(f"{path}: expected one prediction per split ID, with no extras")
        runs.append(run)
    return runs


def examples(rows: list[dict], paths: list[Path]):
    ids = {ex["id"] for ex in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("The split must contain at least one row and unique IDs")
    runs = read_runs(paths, ids)
    for ex in rows:
        preds = [run[ex["id"]] for run in runs]
        margins = [float(p["na_prob"]) for p in preds]
        if not all(math.isfinite(margin) for margin in margins):
            raise ValueError(f'{ex["id"]}: all seed margins must be finite')
        grouped = defaultdict(list)
        for p, margin in zip(preds, margins):
            text = p["pred"]
            key = normalize_answer(text)
            if key:
                start = p["start_char"]
                if start < 0 or ex["context"][start:start + len(text)] != text:
                    raise ValueError(f'{ex["id"]}: prediction is not grounded at its recorded offset')
                grouped[key].append((margin, start, text))
        overall = mean(margins)
        candidates = [Candidate("", -1, [])]
        for group in grouped.values():
            _, start, text = min(group)
            candidates.append(Candidate(text, start, [row[0] for row in group]))
        yield ex, preds[0], candidates, overall


def feature_rows(candidates: list[Candidate], overall: float) -> list[list[float]]:
    return [
        [int(not c.text), len(c.supporting_margins) / len(SEEDS), overall,
         mean(c.supporting_margins) if c.supporting_margins else 0.0,
         len(normalize_answer(c.text).split()), overall if not c.text else 0.0]
        for c in candidates
    ]


def baseline_rows(ex, first, candidates, margin):
    vote = max(candidates[1:], key=lambda c: (len(c.supporting_margins), -mean(c.supporting_margins)),
               default=candidates[0])
    return {
        "single_seed": {
            "id": ex["id"], "pred": first["pred"] if normalize_answer(first["pred"]) else "",
            "start_char": first["start_char"] if normalize_answer(first["pred"]) else -1,
            "na_prob": first["na_prob"],
        },
        "vote": {"id": ex["id"], "pred": vote.text, "start_char": vote.start, "na_prob": margin},
    }


def fit(dev, paths):
    features, targets, weights = [], [], []
    baselines = {name: {} for name in VARIANTS[:2]}
    for ex, first, candidates, overall in examples(dev, paths):
        features.extend(feature_rows(candidates, overall))
        gold = set(map(normalize_answer, gold_texts(ex)))
        targets.extend(int(normalize_answer(c.text) in gold) for c in candidates)
        weights.extend([1.0 / len(candidates)] * len(candidates))
        for name, row in baseline_rows(ex, first, candidates, overall).items():
            baselines[name][ex["id"]] = row
    thresholds = {name: best_na_threshold(dev, preds, metric="exact")[0] for name, preds in baselines.items()}
    scaler = StandardScaler().fit(features, sample_weight=weights)
    model = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(features), targets, sample_weight=weights)
    return scaler, model, thresholds


def predict(rows, paths, scaler, model, thresholds):
    predictions = {name: {} for name in VARIANTS}
    for ex, first, candidates, overall in examples(rows, paths):
        decision = baseline_rows(ex, first, candidates, overall)
        for name, row in decision.items():
            if row["na_prob"] > thresholds[name]:
                row.update(pred="", start_char=-1)
        scores = model.decision_function(scaler.transform(feature_rows(candidates, overall)))
        candidate = candidates[int(np.argmax(scores))]
        decision["learned"] = {"id": ex["id"], "pred": candidate.text, "start_char": candidate.start,
                               "score": float(np.max(scores))}
        for name, row in decision.items():
            predictions[name][ex["id"]] = row
    return predictions


def report(rows, predictions):
    per_variant = {name: per_example_scores(rows, pred) for name, pred in predictions.items()}
    metrics = {name: aggregate(scores) for name, scores in per_variant.items()}
    groups = defaultdict(list)
    for ex in rows:
        groups[ex["context"]].append(ex["id"])
    passage_ids = list(groups.values())
    rng = np.random.default_rng(13)
    samples = rng.integers(len(passage_ids), size=(4000, len(passage_ids)))
    sizes = np.array(list(map(len, passage_ids)))
    intervals = {}
    for name in VARIANTS[:2]:
        intervals[name] = {}
        for metric in ("em", "f1"):
            diffs = np.array([sum(per_variant["learned"][qid][metric] - per_variant[name][qid][metric]
                                  for qid in ids) for ids in passage_ids])
            sampled_delta = 100 * diffs[samples].sum(axis=1) / sizes[samples].sum(axis=1)
            intervals[name][metric] = {"delta": 100 * diffs.sum() / len(rows),
                                       "ci95": np.quantile(sampled_delta, [0.025, 0.975]).tolist()}
    return {"metrics": metrics, "learned_minus_baseline": intervals, "bootstrap_passages": len(groups)}


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True, help="official validation or unlabeled test JSONL")
    parser.add_argument("--preds", type=Path, nargs=3, required=True, metavar="FILE",
                        help="aligned prediction JSONL from seeds 13, 42, 87, in that order")
    parser.add_argument("--dev-preds", type=Path, nargs=3, default=[PLM / f"seed{s}/preds_dev.jsonl" for s in SEEDS],
                        metavar="FILE")
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true", help="score on a labeled held-out split")
    mode.add_argument("--predict-only", action="store_true", help="produce predictions without scoring")
    args = parser.parse_args()

    rows = load_jsonl(args.split)
    dev = load_jsonl(DEV)
    if {ex["id"] for ex in rows} & {ex["id"] for ex in dev}:
        parser.error("evaluation or prediction IDs must be disjoint from dev")
    if args.evaluate and ("test" in args.split.stem.lower() or not all("answers" in ex for ex in rows)):
        parser.error("--evaluate requires labeled validation data")

    scaler, model, thresholds = fit(dev, args.dev_preds)
    predictions = predict(rows, args.preds, scaler, model, thresholds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, pred in predictions.items():
        with (args.out_dir / f"preds_{args.split.stem}_{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in pred.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = {"created_utc": datetime.now(timezone.utc).isoformat(), "seeds": SEEDS,
              "features": FEATURES, "regularization_c": 1.0, "sklearn": sklearn.__version__,
              "dev_thresholds_em": thresholds, "intercept": model.intercept_.tolist(),
              "coefficients": model.coef_.tolist(), "scaler_mean": scaler.mean_.tolist(),
              "scaler_scale": scaler.scale_.tolist(),
              "sha256": {f"dev_seed{s}": hashlib.sha256(p.read_bytes()).hexdigest()
                         for s, p in zip(SEEDS, args.dev_preds)} |
                        {f"target_seed{s}": hashlib.sha256(p.read_bytes()).hexdigest()
                         for s, p in zip(SEEDS, args.preds)} |
                        {"dev_split": hashlib.sha256(DEV.read_bytes()).hexdigest(),
                         "target_split": hashlib.sha256(args.split.read_bytes()).hexdigest()}}
    write_json(args.out_dir / "config.json", config)
    if args.evaluate:
        metrics = report(rows, predictions)
        write_json(args.out_dir / f"metrics_{args.split.stem}.json", metrics)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
