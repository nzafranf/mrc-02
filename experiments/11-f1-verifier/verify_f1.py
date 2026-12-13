"""Fit an F1-weighted answer verifier on internal dev, then score or export once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT / "experiments/global")]
import scoring_script as course
from mrc.evaluate import load_jsonl
from mrc.make_submission import load_preds

DATA = ROOT / "data/processed"
PLM = ROOT / "experiments/04-plm-indobert/kaggle/out/aldo-existing/runs/plm_indobert_full"
SUB = ROOT / "experiments/global/submissions"
SEEDS = (13, 42, 87)
FEATURES = ("margin", "margin_std", "score", "own_margin", "own_score", "exact_votes",
            "mean_token_f1", "length", "question_f1", "starts_lower", "space_before_q",
            "question_probe")
WIDTHS = {"reader": 9, "typography": 11, "question": 12}


def q_probe(train, target):
    """Separate train-only negative control. Preserve capitalization and whitespace."""
    vectors = [TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
               TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, lowercase=False,
                               sublinear_tf=True)]
    text = [r["question"] for r in train]
    x = hstack([v.fit_transform(text) for v in vectors], format="csr")
    model = LogisticRegression(C=2, max_iter=1000).fit(x, [r["is_impossible"] for r in train])
    return model.decision_function(hstack([v.transform([r["question"] for r in target])
                                          for v in vectors], format="csr"))


def read_runs(split, rows):
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate question IDs")
    paths = [SUB / f"official_test/aldo/raw/indobert_seed{s}.jsonl" if split == "test" else
             PLM / f"seed{s}/preds_{split}.jsonl" for s in SEEDS]
    models = [load_preds(p) for p in paths]
    if any(set(run) != ids for run in models):
        raise ValueError(f"Prediction ID mismatch in {split}")
    return [[run[r["id"]] for run in models] for r in rows]


def candidates(example, preds, probe):
    q = example["question"].strip()
    margins = [p["na_prob"] for p in preds]
    scores = [p["score"] for p in preds]
    texts, matrix = [], []
    for p in preds:
        t, start = p["pred"], p["start_char"]
        if t and (start < 0 or example["context"][start:start + len(t)] != t):
            raise ValueError("Prediction is not grounded at the reported offset")
        texts.append(t if course.normalize_answer(t) else "")
    for p, t in zip(preds, texts):
        pairs = [course.pair_scores(t, other) for other in texts]
        matrix.append([np.mean(margins), np.std(margins), np.mean(scores), p["na_prob"], p["score"],
                       np.mean([v[0] for v in pairs]), np.mean([v[1] for v in pairs]),
                       np.log1p(len(course.normalize_answer(t).split())), course.pair_scores(t, q)[1],
                       q[:1].islower(), q.endswith(" ?"), probe])
    return texts, matrix


def build(rows, split, probe):
    runs = read_runs(split, rows)
    pairs = [candidates(row, pred, z) for row, pred, z in zip(rows, runs, probe, strict=True)]
    spans, x = zip(*pairs)
    return np.array(spans, dtype=object), np.asarray(x, dtype=float)


def rewards(rows, spans):
    def credit(row, text):
        return max(course.pair_scores(text, a["text"])[1] for a in row["answers"]) if row["answers"] else float(not text)
    return np.asarray([[credit(r, t) for t in ts] + [credit(r, "")] for r, ts in zip(rows, spans, strict=True)])


def fit(x, reward, c):
    # Weighted classification compares token credit for answering and for abstention.
    flat = x.reshape(-1, x.shape[-1])
    scaler = StandardScaler().fit(flat)
    z = scaler.transform(flat)
    pos = reward[:, :-1].ravel()
    neg = np.repeat(reward[:, -1], x.shape[1])
    weights = np.r_[pos, neg] / x.shape[1]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    model = LogisticRegression(C=c, max_iter=1000).fit(np.vstack([z, z]), y, sample_weight=weights)
    return scaler, model


def choose(fitted, x, spans):
    scaler, model = fitted
    s = model.decision_function(scaler.transform(x.reshape(-1, x.shape[-1]))).reshape(spans.shape)
    s[spans == ""] = -np.inf
    return np.where(
        s.max(axis=1) > 0, s.argmax(axis=1), spans.shape[1])


def select(dev, x, spans):
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120] for r in dev]
    folds = list(GroupKFold(n_splits=5).split(x, groups=groups))
    r = rewards(dev, spans)
    trials = []
    for name, width in WIDTHS.items():
        for c in (0.01, 0.1, 1.0):
            f1 = np.zeros(len(x))
            for train, hold in folds:
                fitted = fit(x[train, :, :width], r[train], c)
                picks = choose(fitted, x[hold, :, :width], spans[hold])
                f1[hold] = r[hold, picks]
            trials.append(dict(variant=name, C=c, oof_f1=float(f1.mean())))
    return max(trials, key=lambda t: t["oof_f1"]), trials, r


def answers(rows, spans, picks):
    return {row["id"]: ts[i] if i < len(ts) else "" for row, ts, i in zip(rows, spans, picks, strict=True)}


def paired(rows, pred, baseline):
    def f1(row, p):
        aliases = [a["text"] for a in row["answers"]] or [""]
        return max(course.pair_scores(p[row["id"]], a)[1] for a in aliases)
    delta = np.asarray([f1(r, pred) - f1(r, baseline) for r in rows])
    _, cluster = np.unique([r["context"] for r in rows], return_inverse=True)
    sums, sizes = np.bincount(cluster, weights=delta), np.bincount(cluster)
    draws = np.random.default_rng(42).integers(len(sums), size=(5000, len(sums)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(delta_f1=float(delta.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist(),
                improved=int((delta > 0).sum()), worse=int((delta < 0).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["official_val", "test"])
    args = parser.parse_args()
    train, dev = [load_jsonl(DATA / f"{s}.jsonl") for s in ("train", "dev")]
    target = DATA / "official_val.jsonl" if args.split == "official_val" else ROOT.parent / "test.jsonl"
    rows = load_jsonl(target)
    if {r["id"] for r in dev + train} & {r["id"] for r in rows}:
        raise ValueError("Split overlap")
    z = q_probe(train, dev + rows)
    dev_spans, x = build(dev, "dev", z[:len(dev)])
    winner, trials, reward = select(dev, x, dev_spans)
    print("Dev choice", winner, flush=True)
    spans, u = build(rows, args.split, z[len(dev):])
    metrics = dict(trials=trials, selected=winner, n=len(rows),
                   scorer_sha256=hashlib.sha256(Path(course.__file__).read_bytes()).hexdigest())
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    if args.split == "official_val":
        gold = course.read_reference(target)
        baseline = course.read_submission(SUB / "official_val/aldo_indobert_consensus/submission.csv")
        if set(gold) != set(baseline):
            raise ValueError("Validation reference mismatch")
        metrics["baseline"] = course.score_rows(gold, baseline)
        metrics["oracle_f1"] = float(rewards(rows, spans).max(axis=1).mean())
    for name, width in WIDTHS.items():
        best = max((t for t in trials if t["variant"] == name), key=lambda t: t["oof_f1"])
        fitted = fit(x[:, :, :width], reward, best["C"])
        picks = choose(fitted, u[:, :, :width], spans)
        preds = answers(rows, spans, picks)
        if args.split == "official_val":
            scores = course.score_rows(gold, preds)
            metrics[name] = dict(scores=scores, vs_baseline=paired(rows, preds, baseline))
            print(name, scores["token_f1"], metrics[name]["vs_baseline"])
        if best == winner:
            scaler, clf = fitted
            metrics["fit"] = dict(features=FEATURES[:width], coefficients=clf.coef_[0].tolist(),
                                  intercept=clf.intercept_[0], mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
            with (out / f"preds_{args.split}.jsonl").open("w") as handle:
                for qid, answer in preds.items():
                    handle.write(json.dumps(dict(id=qid, pred=answer), ensure_ascii=False) + "\n")
    dest = HERE / "metrics_validation.json" if args.split == "official_val" else out / "test_config.json"
    dest.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
