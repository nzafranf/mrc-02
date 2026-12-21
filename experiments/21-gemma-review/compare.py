"""Paired validation only. No inference, test data, or remote actions."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bundle import DIGEST, PREV, HERE

sys.path.insert(0, str(PREV))
from crossfit import passage
from evaluate import course, value, fit, route, metrics, load_results
from policy import wins
from prepare import ROOT, rows
from review import prepare_review

OUT = HERE / "out"
N = course.normalize_answer


def candidate_set(reader, qwen, gemma):
    """Coalesce normalized answers with reader-first tie breaks."""
    opts = {}
    for text, status in ((reader, "exact"), qwen, gemma):
        if status != "invalid":
            opts.setdefault(N(text), text)
    return list(opts.values())


def vector(question, raw, q, g, text):
    a = N(text)
    r = N(raw["pred_argmax"])
    words = a.split()
    overlap = len(set(words) & set(N(question).split())) / max(1, len(set(words)))
    margin = np.clip(raw["na_prob"], -40, 40)
    x = [a == r, bool(a), a == N(raw["pred"]), abs(margin) * (a == r),
         margin * (not a), raw["score"] * (a == r), course.pair_scores(text, raw["pred"])[1],
         np.log1p(len(words)), overlap, text[:1].isupper(), any(t.isdigit() for t in text),
         "," in text, "(" in text, text.endswith("."), int(len(words) == 1)]
    for other, status in (q, g):
        valid = status != "invalid"
        x.extend([valid and a == N(other), valid and not a and not other,
                  course.pair_scores(text, other)[1] if valid else 0])
    return np.asarray(x, dtype=float)


def design(split, base, qwen, gemma):
    result = {}
    for row in split:
        i = row["id"]
        raw, q, g = base[i], qwen[i], gemma[i]
        opts = candidate_set(raw["pred_argmax"], q, g)
        if any(text not in row["context"] for text in opts):
            raise ValueError("Nonliteral candidate")
        x = np.stack([vector(row["question"], raw, q, g, t) for t in opts])
        result[i] = opts, x
    return result


def pair_fit(train, candidates):
    xs, y, weights = [], [], []
    for row in train:
        opts, x = candidates[row["id"]]
        if len(opts) < 2:
            continue
        scores = [value(row, t) for t in opts]
        pairs = list(combinations(range(len(opts)), 2))
        for i, j in pairs:
            delta = scores[i] - scores[j]
            if abs(delta) < 1e-9:
                continue
            xs.extend([x[i]-x[j], x[j]-x[i]])
            y.extend([int(delta > 0), int(delta < 0)])
            weights.extend([abs(delta) / (2 * len(pairs))] * 2)
    model = make_pipeline(StandardScaler(with_mean=False),
                          LogisticRegression(C=0.1, fit_intercept=False, max_iter=1000))
    model.fit(xs, y, logisticregression__sample_weight=weights)
    return model


def predict(train, held, base, qwen, gemma, candidates):
    if set(map(passage, train)) & set(map(passage, held)):
        raise ValueError("Passage reused in the same fold")
    out = {}
    for key, alt in (("qwen", qwen), ("gemma", gemma)):
        with redirect_stdout(StringIO()):
            model = fit(train, base, alt)
        out[key] = {r["id"]: route(model, r, base[r["id"]], alt[r["id"]]) for r in held}
    model = pair_fit(train, candidates)
    out["pair"] = {}
    for row in held:
        i = row["id"]
        opts, x = candidates[i]
        out["pair"][i] = opts[int(np.argmax(model.decision_function(x)))] if len(opts) > 1 else opts[0]
    return out


def paired(name, split, predictions, groups=None):
    ref = predictions["qwen"]
    return {k: {**metrics(name, split, p, ref if k != "qwen" else None, groups),
                **wins(split, p, ref)} for k, p in predictions.items()}


def synthetic(split, first, qwen, gemma):
    out = {"qwen": {}, "gemma": {}, "fill": {}}
    for row in split:
        i = row["id"]
        for model, alt in (("qwen", qwen), ("gemma", gemma)):
            text, status = alt[i]
            out[model][i] = text if status != "invalid" else first[i][0]
        out["fill"][i] = out["qwen"][i] or out["gemma"][i]
    return out


def main(version="v1"):
    data, subset, first, base = prepare_review()
    folder = PREV / "build/review"
    q = load_results(folder, PREV / f"out/v6/{DIGEST}.jsonl", subset)
    g = load_results(folder, OUT / version / f"{DIGEST}.jsonl", subset)
    results = {"invalid": {key: sum(a[1] == "invalid" for a in pred.values()) for key, pred in g.items()}}
    qwen, gemma = {}, {}
    for name in ("val_tune", "val_report"):
        qwen.update({**first[name], **q[name]})
        gemma.update({**first[name], **g[name]})
    split = rows(ROOT / "data/processed/official_val.jsonl")
    groups = {r["id"]: passage(r) for r in split}
    design_rows = design(split, base, qwen, gemma)
    oof = {"qwen": {}, "gemma": {}, "pair": {}}
    fold_ids = {}
    fold_deltas = []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(split, groups=list(groups.values()))):
        train, held = [split[i] for i in tr], [split[i] for i in te]
        pred = predict(train, held, base, qwen, gemma, design_rows)
        if set(fold_ids) & set(pred["qwen"]):
            raise ValueError("Duplicate evaluation")
        for method in oof:
            oof[method].update(pred[method])
        fold_ids.update({r["id"]: fold for r in held})
        gold = {r["id"]: [a["text"] for a in r["answers"]] for r in held}
        baseline = course.score_rows(gold, pred["qwen"])["score"]
        fold_deltas.append({k: round(100 * (course.score_rows(gold, v)["score"] - baseline), 4)
                            for k, v in pred.items() if k != "qwen"})
    reference = rows(PREV / "out/review_oof.jsonl")
    if (oof["qwen"] != {r["id"]: r["pred"] for r in reference}
            or fold_ids != {r["id"]: r["fold"] for r in reference}):
        raise ValueError("Failed to reproduce experiment 20 folds or predictions")
    results["official_val"] = paired("official_val", split, oof, groups)
    results["gain_per_fold"] = fold_deltas
    held = data["val_report"]
    preds = predict(data["val_tune"], held, base, qwen, gemma, design_rows)
    results["val_report"] = paired("val_report", held, preds)
    for name in ("shift_dev_tune", "shift_dev_report"):
        pred = synthetic(data[name], first[name], q[name], g[name])
        results[name] = paired(name, data[name], pred)
    for method, p in oof.items():
        with (OUT / f"{method}_oof.jsonl").open("w") as f:
            for i in groups:
                print(json.dumps(dict(id=i, pred=p[i], fold=fold_ids[i]), ensure_ascii=False), file=f)
    payload = json.dumps(results, indent=2, allow_nan=False)
    (OUT / "scores.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main(*sys.argv[1:])
