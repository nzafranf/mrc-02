"""Reproduce Section 9 validation tables from private out-of-fold predictions."""

import argparse
import sys
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS.parent / "data/raw"))
sys.path.insert(0, str(EXPERIMENTS / "27-em-boundaries"))
from stage27 import VAL, course, groups, passage, rows

# stage27 registers the experiment 26 modules.
# isort: split
from em26 import evaluate

# Label, output relative to experiments/, paired reference in the report.
SYSTEMS = [
    ("18", "18-xlmr-seeds/out/mean", None),
    ("20", "20-mrc-transfer/out/review", "18"),
    ("21", "21-gemma-review/out/gemma", "20"),
    ("22", "22-dense-review/out/fill", "21"),
    ("23", "23-evidence-review/out/duel_blend", "22"),
    ("24", "24-boundary-loss/out/selector", "23"),
    ("25", "25-retrieved-examples/out/v1/switch", "23"),
    ("26", "26-candidate-reranker/out/v1/pair", "23"),
    ("27", "27-em-boundaries/out/v1/em", "23"),
    ("27-control", "27-em-boundaries/out/v1/control", "23"),
    ("27-no-margin", "27-em-boundaries/out/v1/no_margin", "23"),
]


# Keep the earlier report reproducible without the private experiment 32 files.
ROUTE_SYSTEMS = [
    ("30", "32-route-audit/out/v1/baseline", None),
    ("32-single", "32-route-audit/out/v1/single_task", "30"),
    ("32-staged", "32-route-audit/out/v1/multi_stage", "30"),
    ("32-joint", "32-route-audit/out/v1/multi_task", "30"),
    ("32-staged-m", "32-route-audit/out/v1/stage_margin", "30"),
    ("32-joint-m", "32-route-audit/out/v1/joint_margin", "30"),
]


def load_predictions(stem, split, folds):
    records = rows(EXPERIMENTS / f"{stem}_oof.jsonl")
    predictions = {r["id"]: r["pred"] for r in records}
    if len(records) != len(split) or predictions.keys() != folds.keys():
        raise ValueError(f"{stem}: duplicate, missing or unexpected ID")
    if any("fold" in r and r["fold"] != folds[r["id"]] for r in records):
        raise ValueError(f"{stem}: passage folds differ")
    if any(predictions[r["id"]] not in r["context"] for r in split):
        raise ValueError(f"{stem}: ungrounded answer")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment32", action="store_true", help="Check the 32 vs 30 table only")
    args = parser.parse_args()
    split = rows(VAL)
    gold = course.read_reference(VAL)
    ids = [r["id"] for r in split]
    folds = {r["id"]: j for j, (_, held) in enumerate(groups(split, 5)) for r in held}
    keys, inverse = np.unique([passage(r) for r in split], return_inverse=True)
    if len(ids) != 2003 or len(keys) != 968 or folds.keys() != gold.keys() or len(gold) != len(ids):
        raise ValueError("Expected official validation and the original passage grouping")

    predictions, scores = {}, {}

    def compare(label, ref):
        result = evaluate(gold, ids, predictions[ref], predictions[label], inverse)
        delta = scores[label]["score"] - scores[ref]["score"]
        print(f"  vs {ref}  delta {100 * delta:+.4f}  95% CI {result['score_delta_ci95']}")

    print("System          EM       F1     Mean  EM-answerable  EM-unanswerable")
    systems = ROUTE_SYSTEMS if args.experiment32 else SYSTEMS
    for label, stem, ref in systems:
        predictions[label] = load_predictions(stem, split, folds)
        scores[label] = course.score_rows(gold, predictions[label])
        fields = ("exact_match", "token_f1", "score", "has_ans_exact_match", "no_ans_exact_match")
        print(f"{label:12}", *(f"{100 * scores[label][k]:8.4f}" for k in fields))
        if ref:
            compare(label, ref)
    if args.experiment32:
        compare("32-staged-m", "32-staged")
        compare("32-joint", "32-staged")
    else:
        compare("23", "18")


if __name__ == "__main__":
    main()
