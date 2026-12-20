"""Matched experiment 18 folds, one prediction per official validation ID."""
from pathlib import Path
import json
import re
import sys

from sklearn.model_selection import GroupKFold
from evaluate import course, metrics, fit, route, load_results, HERE, OUT, ROOT
from prepare import rows
from review import prepare_review
from policy import wins


def passage(row):
    # Keep identical to 16-cached-xlmr/assess.py, also used by experiment 18.
    return re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", row["context"].lower())).strip()[:120]


def crossfit(path):
    _, subset, first, base = prepare_review()
    changes = load_results(HERE / "build/review", Path(path), subset)
    original, reviewed = {}, {}
    for k in ("val_tune", "val_report"):
        original.update(first[k])
        reviewed.update({**first[k], **changes[k]})
    split = rows(ROOT / "data/processed/official_val.jsonl")
    cluster = {r["id"]: passage(r) for r in split}
    prior = {r["id"]: r["pred"] for r in rows(HERE.parent / "18-xlmr-seeds/out/mean_oof.jsonl")}
    raw = {k: r["pred_argmax"] for k, r in base.items()}
    if not all(set(p) == set(cluster) for p in (original, reviewed, prior, raw)):
        raise ValueError("Different coverage")
    methods = {"first": original, "review": reviewed}
    preds = {method: {} for method in methods}
    fold_ids = {}
    diffs = []
    for fold, (train, hold) in enumerate(GroupKFold(5).split(split, groups=list(cluster.values()))):
        train_rows, held = [split[i] for i in train], [split[i] for i in hold]
        if set(map(passage, train_rows)) & set(map(passage, held)):
            raise ValueError("Shared validation passage")
        for method, candidates in methods.items():
            model = fit(train_rows, base, candidates)
            for row in held:
                i = row["id"]
                if i in preds[method]:
                    raise ValueError("Duplicate evaluation")
                preds[method][i] = route(model, row, base[i], candidates[i])
                fold_ids[i] = fold
        gold = {r["id"]: [a["text"] for a in r["answers"]] for r in held}
        diffs.append(round(100 * (course.score_rows(gold, preds["review"])["score"]
                                 - course.score_rows(gold, prior)["score"]), 4))
    scores = {"n": len(split), "groups": len(set(cluster.values())),
              "review_minus_18_by_fold": diffs,
              "exp18": metrics("official_val", split, prior),
              "reader_zero": metrics("official_val", split, raw)}
    for mode, pred in preds.items():
        scores[mode] = {**metrics("official_val", split, pred, prior, cluster), **wins(split, pred, prior)}
    scores["review_vs_first"] = metrics("official_val", split, preds["review"], preds["first"], cluster)
    with (OUT / "review_oof.jsonl").open("w") as f:
        for i, p in preds["review"].items():
            print(json.dumps(dict(id=i, pred=p, fold=fold_ids[i]), ensure_ascii=False), file=f)
    print(json.dumps(scores, indent=2))
    (OUT / "crossfit.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    crossfit(sys.argv[1])
