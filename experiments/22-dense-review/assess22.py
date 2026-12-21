"""Evaluate a new reviewer with the exact experiment 21 pipeline and splits."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys

from stage22 import EXP21, HERE
from compare import (ROOT, PREV, DIGEST, GroupKFold, course, design, fit, load_results,
                     metrics, passage, predict, prepare_review, route, rows, wins)

from support import build_candidates, rank, readers

OUT = HERE / "out"


def fill(sparse, dense):
    if (not sparse[0] or sparse[1] == "invalid") and dense[1] != "invalid" and dense[0]:
        return dense
    return sparse


def selectors(train, held, base, s, d, candidates, extra):
    both = predict(train, held, base, s, d, candidates)
    combined = {i: fill(v, d[i]) for i, v in s.items()}
    with redirect_stdout(StringIO()):
        model = fit(train, base, combined)
    fallback = {r["id"]: route(model, r, base[r["id"]], combined[r["id"]]) for r in held}
    return {"sparse": both["qwen"], "dense": both["gemma"], "pair": both["pair"], "fill": fallback,
            "support": rank(train, held, extra)}


def synthetic(split, first, s, d):
    result = {key: {} for key in ("sparse", "dense", "fill")}
    for row in split:
        i = row["id"]
        for key, answer in (("sparse", s[i]), ("dense", d[i]), ("fill", fill(s[i], d[i]))):
            result[key][i] = first[i][0] if answer[1] == "invalid" else answer[0]
    return result


def summarize(name, split, predictions, groups=None):
    ref = predictions["sparse"]
    return {method: {**metrics(name, split, p, ref if method != "sparse" else None, groups),
                     **wins(split, p, ref)} for method, p in predictions.items()}


def verify(preds, folds, reference):
    if (preds != {r["id"]: r["pred"] for r in reference}
            or folds != {r["id"]: r["fold"] for r in reference}):
        raise ValueError("Experiment 21 predictions or fold assignments changed")


def run(version="v1"):
    data, subset, first, base = prepare_review()
    folder = PREV / "build/review"
    s = load_results(folder, EXP21 / f"out/v1/{DIGEST}.jsonl", subset)
    d = load_results(folder, OUT / version / f"{DIGEST}.jsonl", subset)
    if sum(len(x) for x in d.values()) != 795:
        raise ValueError("Unexpected validation coverage")
    report = {"invalid": {k: sum(status == "invalid" for _, status in p.values()) for k, p in d.items()}}
    sparse, dense = {}, {}
    for k in ("val_tune", "val_report"):
        sparse.update({**first[k], **s[k]})
        dense.update({**first[k], **d[k]})
    split = rows(ROOT / "data/processed/official_val.jsonl")
    groups = {r["id"]: passage(r) for r in split}
    candidates = design(split, base, sparse, dense)
    qwen = {**first["val_tune"], **first["val_report"]}
    extra = build_candidates(split, base, qwen, sparse, dense, readers())
    oof = {key: {} for key in ("sparse", "dense", "pair", "fill", "support")}
    deltas, ids = [], {}
    for fold, (tr, te) in enumerate(GroupKFold(5).split(split, groups=list(groups.values()))):
        train, held = [split[i] for i in tr], [split[i] for i in te]
        pred = selectors(train, held, base, sparse, dense, candidates, extra)
        for method in oof:
            if set(oof[method]) & set(pred[method]):
                raise ValueError("Duplicate held-out IDs")
            oof[method].update(pred[method])
        ids.update({r["id"]: fold for r in held})
        gold = {r["id"]: [a["text"] for a in r["answers"]] for r in held}
        ref = course.score_rows(gold, pred["sparse"])["score"]
        deltas.append({k: round(100*(course.score_rows(gold, v)["score"] - ref), 4)
                       for k, v in pred.items() if k != "sparse"})
    verify(oof["sparse"], ids, rows(EXP21 / "out/gemma_oof.jsonl"))
    report["official_val"] = summarize("official_val", split, oof, groups)
    report["gain_per_fold"] = deltas
    held = data["val_report"]
    report["val_report"] = summarize("val_report", held,
        selectors(data["val_tune"], held, base, sparse, dense, candidates, extra))
    for name in ("shift_dev_tune", "shift_dev_report"):
        report[name] = summarize(name, data[name], synthetic(data[name], first[name], s[name], d[name]))
    for key, p in oof.items():
        with (OUT / f"{key}_oof.jsonl").open("w") as f:
            for i in groups:
                print(json.dumps(dict(id=i, pred=p[i], fold=ids[i]), ensure_ascii=False), file=f)
    payload = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "scores.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    run(*sys.argv[1:])
