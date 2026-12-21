"""Compare original and counterfactual questions, keeping every context within one fold."""
import argparse
import json
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

from views import HERE, OUT, TEST, VAL, VIEWS, read, transform

sys.path.insert(0, str(HERE.parent / "16-cached-xlmr"))
from assess import groups_for, statistics
from evaluate import threshold
from fusion import build, choose, course, fit, load_preds, rewards

READERS = ("frozen", "adapted", "mixture")
METHODS = READERS + ("style", "plain", "augmented")


def prepare(rows, views, directory):
    spans, x, margin = [], [], []
    for view in views:
        current = [dict(r, question=transform(r["question"], view)) for r in rows]
        models = {}
        for name in READERS:
            path = directory / name / f"preds_{view}.jsonl"
            pred = load_preds(path)
            if len(pred) != len(rows) or len(read(path)) != len(rows):
                raise ValueError(f"Unexpected prediction count in {path}")
            ordered = [pred[r["id"]] for r in rows]
            candidates = []
            for r, p in zip(rows, ordered, strict=True):
                a, t = p["start_char"], p["pred"]
                if t and (a < 0 or r["context"][a:a+len(t)] != t):
                    raise ValueError(f"Bad offsets in {path}")
                candidates.append(t if course.normalize_answer(t) else "")
            models[name] = (candidates, np.asarray([p["na_prob"] for p in ordered]),
                            np.asarray([p["score"] for p in ordered]))
        cand, features = build(current, models, READERS)
        spans.append(cand)
        margin.append(np.column_stack([v[1] for v in models.values()]))
        x.append(features)
    out = np.stack(spans), np.stack(x), np.stack(margin)
    if any(not np.isfinite(arr).all() for arr in out[1:]):
        raise ValueError("Nonfinite values")
    return out


def decisions(data, credit, tr, target):
    _, x, margin = data
    spans, u, new_margins = target
    result = {}
    for j, name in enumerate(READERS):
        cutoff, _ = threshold(margin[0, tr, j], credit[0, tr, j], credit[0, tr, -1])
        result[name] = np.where(new_margins[:, :, j] <= cutoff, j, len(READERS))
    for name in ("style", "plain", "augmented"):
        n = len(VIEWS) if name == "augmented" else 1
        start = 0 if name == "style" else 2
        a = np.concatenate(x[:n, tr, :, start:])
        y = np.concatenate(credit[:n, tr])
        model = fit(a, y, .1/n)
        result[name] = np.stack([choose(model, feat[:, :, start:], texts)
                                 for feat, texts in zip(u, spans, strict=True)])
    return result


def subset(data, indices):
    return tuple(arr[:, indices] for arr in data)


def crossfit(data, credit, groups, indices, splits, nested):
    answers = {k: np.full(credit.shape[:2], -1, dtype=int) for k in METHODS}
    choices = []
    if nested:
        answers["nested"] = np.full(credit.shape[:2], -1, dtype=int)
    for a, b in GroupKFold(splits).split(indices, groups=groups[indices]):
        tr, hold = indices[a], indices[b]
        if set(groups[tr]) & set(groups[hold]):
            raise ValueError("Fold leakage")
        if nested:
            _, scores, _ = crossfit(data, credit, groups, tr, 4, False)
            choices.append(max(scores, key=scores.get))
        pred = decisions(data, credit, tr, subset(data, hold))
        for name in METHODS:
            answers[name][:, hold] = pred[name]
        if nested:
            answers["nested"][:, hold] = pred[choices[-1]]
    scores = {}
    for name, idx in answers.items():
        if np.any(idx[:, indices] < 0):
            raise ValueError("Missing decisions")
        scores[name] = float(np.take_along_axis(credit[:, indices], idx[:, indices, None], axis=-1).mean())
    return answers, scores, choices


def decode(rows, spans, picks):
    return {r["id"]: ts[i] if i < len(ts) else ""
            for r, ts, i in zip(rows, spans, picks, strict=True)}


def save(rows, pred, name):
    if len(pred) != len(rows) or any(pred[r["id"]] not in r["context"] for r in rows):
        raise ValueError("Invalid predictions")
    with (OUT / f"{name}.jsonl").open("w") as f:
        for i, t in pred.items():
            print(json.dumps(dict(id=i, pred=t), ensure_ascii=False), file=f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--val-dir", type=type(OUT), default=OUT)
    args = ap.parse_args()
    rows = read(VAL)
    data = prepare(rows, VIEWS, args.val_dir)
    credit = np.stack([rewards(rows, spans) for spans in data[0]])
    ids = np.arange(len(rows))
    if args.test:
        selected = json.loads((HERE / "metrics.json").read_text())["refit"]
        test = read(TEST)
        if set(r["id"] for r in rows) & set(r["id"] for r in test):
            raise ValueError("Test overlap")
        target = prepare(test, ["test"], OUT)
        picks = decisions(data, credit, ids, target)[selected]
        save(test, decode(test, target[0][0], picks[0]), "robust_test")
        return

    picks, scores, choices = crossfit(data, credit, groups_for(rows), ids, 5, True)
    report = dict(view_mean=scores, inner_choices=choices,
                  refit=max(METHODS, key=scores.get), results={})
    gold = course.read_reference(VAL)
    long = [r["id"] for r in rows if len(r["question"]) >= 60]
    for j, view in enumerate(VIEWS):
        answers = {k: decode(rows, data[0][j], v[j]) for k, v in picks.items()}
        if not j:
            base = answers
            save(rows, base["nested"], "robust_oof")
        report["results"][view] = {}
        for key, pred in answers.items():
            m = statistics(rows, gold, pred, answers["adapted"])
            m["vs_adapted"] = m.pop("vs_13")
            m["long_f1"] = course.score_rows({i: gold[i] for i in long},
                                               {i: pred[i] for i in long})["token_f1"]
            m["changed"] = sum(pred[i] != base[key][i] for i in pred)
            m["flipped"] = sum(bool(pred[i]) != bool(base[key][i]) for i in pred)
            report["results"][view][key] = m
            print(view, key, round(m["released"]["token_f1"]*100, 3), "flips", m["flipped"])
    (HERE / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
