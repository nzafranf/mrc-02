"""Hold the abstention rule fixed. Rank the four nonempty reader proposals pairwise."""
import argparse
import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from probe import DATA, HERE, ROOT, answers, choose, course, diagnostics, load_jsonl, load_preds, paired, reader_inputs
from verify_f1 import fit, rewards


def typography(rows, spans):
    def features(question, t):
        number = any(c.isdigit() for c in t)
        capital = t[:1].isupper()
        words = t.split()
        return [capital, t.isupper(), number, t.endswith((".", ",", ";", ":")),
                t.count("(") != t.count(")"), t.count('"') % 2, len(t) / max(1, len(words)),
                number and bool(re.search(r"\b(berapa\w*|kapan|tahun)\b", question)),
                capital and "siapa" in question, bool(words and words[0].lower() in
                ("di", "ke", "dari", "pada", "dan", "yang", "adalah"))]
    return np.asarray([[features(r["question"].lower(), t) for t in choices]
                       for r, choices in zip(rows, spans, strict=True)], dtype=float)


def train_pair(x, spans, gains, c):
    left, right = np.triu_indices(spans.shape[1], 1)
    diff = gains[:, left] - gains[:, right]
    ok = (spans[:, left] != "") & (spans[:, right] != "") & (diff != 0)
    i, j = np.nonzero(ok)
    # Each informative question has total weight one, even when readers agree.
    mass = np.sum(np.abs(diff) * ok, axis=1)
    w = np.abs(diff[i, j]) / mass[i]
    d = (x[i, left[j]] - x[i, right[j]]) * np.sign(diff[i, j])[:, None]
    z = np.vstack([d, -d])
    y = np.repeat([1, 0], len(d))
    weights = np.tile(w, 2) / 2
    scaler = StandardScaler(with_mean=False).fit(z, sample_weight=weights)
    model = LogisticRegression(C=c, fit_intercept=False, max_iter=1000)
    model.fit(scaler.transform(z), y, sample_weight=weights)
    return model.coef_[0] / scaler.scale_, len(np.unique(i))


def rerank(base, spans, x, coef):
    scores = x @ coef
    scores[spans == ""] = -np.inf
    return np.where(base == spans.shape[1], base, scores.argmax(axis=1))


def inputs(rows, split):
    spans, x = reader_inputs(rows, split)
    return spans, {"reader": x, "style": np.concatenate([x, typography(rows, spans)], axis=-1)}


def main():
    parser = argparse.ArgumentParser()
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--dev-only", action="store_true")
    phase.add_argument("--test", action="store_true")
    args = parser.parse_args()
    dev = load_jsonl(DATA / "dev.jsonl")
    spans, xs = inputs(dev, "dev")
    gains = rewards(dev, spans)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in dev]
    configs = {f"{key}_{c}": (key, c) for key in xs for c in (0.01, 0.1, 1.0)}
    trials = {name: np.zeros(len(dev)) for name in ["baseline", *configs]}
    for train, hold in GroupKFold(n_splits=5).split(spans, groups=groups):
        base = fit(xs["reader"][train], gains[train], 0.1)
        picks = choose(base, xs["reader"][hold], spans[hold])
        trials["baseline"][hold] = gains[hold, picks]
        for name, (key, c) in configs.items():
            x = xs[key]
            coef, _ = train_pair(x[train], spans[train], gains[train], c)
            idx = rerank(picks, spans[hold], x[hold], coef)
            trials[name][hold] = gains[hold, idx]
    scores = {key: value.mean() for key, value in trials.items()}
    selected = max(scores, key=scores.get)
    challenger = max(configs, key=scores.get)
    key, c = configs[challenger]
    coef, n = train_pair(xs[key], spans, gains, c)
    report = dict(oof_f1=scores, selected=selected, challenger=challenger, informative_dev=n)
    print(report, flush=True)
    if args.dev_only:
        return
    if args.test:
        recorded = json.loads((HERE / "rank.json").read_text())
        if selected != challenger or selected != recorded["selected"]:
            raise ValueError("Expected the same dev-selected reranker as in validation")
    path = ROOT.parent / "test.jsonl" if args.test else DATA / "official_val.jsonl"
    rows = load_jsonl(path)
    if {r["id"] for r in dev} & {r["id"] for r in rows}:
        raise ValueError("Split overlap")
    candidates, v = inputs(rows, "test" if args.test else "official_val")
    base = choose(fit(xs["reader"], gains, 0.1), v["reader"], candidates)
    baseline = answers(rows, candidates, base)
    pred = answers(rows, candidates, rerank(base, candidates, v[key], coef))
    if any(bool(pred[i]) != bool(baseline[i]) for i in pred):
        raise AssertionError("Abstention changed")
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    filename = "rank_test.jsonl" if args.test else "rank_official_val.jsonl"
    with (out / filename).open("w") as f:
        for i, text in pred.items():
            f.write(json.dumps(dict(id=i, pred=text), ensure_ascii=False) + "\n")
    if args.test:
        return
    ref = load_preds(HERE.parent / "11-f1-verifier/out/fusion_zero_official_val.jsonl")
    if baseline != {i: p["pred"] for i, p in ref.items()}:
        raise ValueError("Baseline differs from experiment 11")
    report.update(challenger_scores=course.score_rows(course.read_reference(path), pred),
                  changed=sum(pred[i] != baseline[i] for i in pred),
                  errors=diagnostics(rows, pred), vs_baseline=paired(rows, pred, baseline))
    print(report["challenger_scores"], report["vs_baseline"])
    (HERE / "rank.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
