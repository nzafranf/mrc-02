"""Compare selectors on tune folds, then score the selected rule on val_report."""
from collections import defaultdict
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from evaluate import course, metrics, value, features, HERE, load_results
from review import prepare_review

SEEDS = (42, 13, 87)
NORM = course.normalize_answer


def archives(base):
    zs = []
    for seed in SEEDS:
        path = HERE.parent / f"18-xlmr-seeds/out/seed{seed}/archive/official_val.npz"
        with np.load(path, allow_pickle=False) as archive:
            ids, index, off = (archive[k] for k in ("ids", "index", "offsets"))
            if archive["revision"].item() != "dafe59921a75cdffc06ed3ad6e45c581b22b85cc":
                raise ValueError("Wrong checkpoint")
            if not zs:
                if len(ids) != len(base) or set(ids) != set(base):
                    raise ValueError("Mismatched validation IDs")
                ref = ids, index, off
            elif not all(np.array_equal(x, y) for x, y in zip(ref, (ids, index, off))):
                raise ValueError("Misaligned reader seeds")
            zs.append(archive["logits"])
    windows = defaultdict(list)
    for i, ex in enumerate(index):
        windows[ids[ex]].append((off[i], np.stack([z[i] for z in zs])))
    return windows


def support(text, windows, alternative):
    # Each seed votes by the mass it assigns to a complete span. A blank uses CLS.
    records = defaultdict(list)
    for off, z in windows:
        null = z[:, 0, :].sum(1)
        records[""].append(null)
        pos = np.flatnonzero(off[:, 0] >= 0)
        if not len(pos):
            continue
        m = z.mean(axis=0)
        tops = [pos[np.argsort(m[pos, k])[-12:]] for k in range(2)]
        for s in tops[0]:
            for e in tops[1]:
                if s <= e < s + 30:
                    raw = text[off[s, 0]:off[e, 1]].strip()
                    if raw:
                        records[raw].append(z[:, s, 0] + z[:, e, 1])
    if len(records) < 2:
        raise ValueError("Missing context spans")
    null = np.min(records.pop(""), axis=0)
    scores = {t: np.max(v, axis=0) for t, v in records.items()}
    scores[""] = null
    # Collapse case/punctuation variants before comparing with proposals.
    reduced = {}
    for t, v in scores.items():
        key = NORM(t)
        if key or not t:
            reduced[key] = np.maximum(reduced.get(key, -np.inf), v)
    z = np.stack(list(reduced.values()))
    means = z.mean(axis=1)
    best, second = np.sort(means)[-2:][::-1]
    p = np.exp(means - best)
    p /= p.sum()
    z_alt = reduced.get(NORM(alternative), z.max(0)-25)
    gaps = np.minimum(25, z.max(0)-z_alt)
    return [float(best-second), float(p.max()), float(-(p*np.log(p+1e-12)).sum()),
            float(gaps.mean()), float(gaps.std()), float(gaps.min()), float((gaps < .01).sum()),
            float(null.std())]


def design(split, base, first, review, windows):
    result = []
    for row in split:
        i = row["id"]
        r = base[i]["pred_argmax"]
        a, b = first[i], review[i]
        seen = {NORM(r)}
        for ans, status in (a, b):
            if status == "invalid" or NORM(ans) in seen:
                continue
            seen.add(NORM(ans))
            f = features(row, base[i], ans)
            h = support(row["context"], windows[i], ans)
            agree = [int(NORM(x[0]) == NORM(y)) for x in (a, b) for y in (ans, r)]
            agree += [course.pair_scores(a[0], b[0])[1]]
            result.append((i, ans, f + h + agree))
    return result


def choose(train, target, base, design_rows, size, c):
    train = {r["id"]: r for r in train}
    selected = {r["id"]: base[r["id"]]["pred_argmax"] for r in target}
    if set(train) & set(selected):
        raise ValueError("Train/eval overlap")
    if size == 0:
        return selected
    xs, ys, ws, testing = [], [], [], []
    for i, alt, x in design_rows:
        if i in train:
            delta = value(train[i], alt) - value(train[i], base[i]["pred_argmax"])
            if abs(delta) > 1e-9:
                xs.append(x[:size])
                ys.append(int(delta > 0))
                ws.append(abs(delta))
        elif i in selected:
            testing.append((i, alt, x[:size]))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
    model.fit(xs, ys, logisticregression__sample_weight=ws)
    best = defaultdict(float)
    if testing:
        for (i, alt, _), margin in zip(testing, model.decision_function([x for _, _, x in testing])):
            if margin > best[i]:
                selected[i] = alt
                best[i] = margin
    return selected


def run(result=None):
    data, subset, first, base = prepare_review()
    review = first
    if result:
        extra = load_results(HERE / "build/review", Path(result), subset)
        review = {k: {**first[k], **extra[k]} for k in first}
    tune, report = data["val_tune"], data["val_report"]
    windows = archives(base)
    train = design(tune, base, first["val_tune"], review["val_tune"], windows)
    folds = list(GroupKFold(n_splits=5).split(tune, groups=[r["context"] for r in tune]))
    scores = {}
    for size in ([0, 19, 27, 32] if result else [0, 19, 27]):
        for c in ([0] if not size else [.01, .1, 1.]):
            pred = {}
            for tr, te in folds:
                pred.update(choose([tune[i] for i in tr], [tune[i] for i in te], base, train, size, c))
            scores[size, c] = metrics("val_tune", tune, pred)["score"]
    winner = max(scores, key=scores.get)
    print("Tune CV", scores, "selected", winner)
    test = design(report, base, first["val_report"], review["val_report"], windows)
    pred = choose(tune, report, base, train + test, *winner)
    ref = {r["id"]: base[r["id"]]["pred_argmax"] for r in report}
    print("Switched", sum(pred[k] != ref[k] for k in ref))
    print(json.dumps(metrics("val_report", report, pred, ref)))


if __name__ == "__main__":
    run(*sys.argv[1:])
