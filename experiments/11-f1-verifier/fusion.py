"""Compare models and span pools using grouped out-of-fold token F1 for model selection."""
import argparse
import json
import re
import numpy as np
from sklearn.model_selection import GroupKFold
from verify_f1 import (DATA, HERE, SUB, SEEDS, PLM, ROOT, answers, choose, course, fit,
                       load_preds, load_jsonl, paired, rewards)

KAGGLE = HERE.parent / "10-aldo-kaggle/out"
SOURCES = {f"seed{s}": PLM / f"seed{s}" for s in SEEDS}
SOURCES.update({k: KAGGLE / "bidaf" / k for k in ["base", "style", "attention"]})
SOURCES.update({k: KAGGLE / k for k in ["xlmr", "mmbert", "transfer", "large", "adapt"]})
SOURCES["zero"] = HERE / "out/zero"
INDO = [f"seed{s}" for s in SEEDS]
BIDAF = ["base", "style", "attention"]


def load_view(key, split, rows):
    if split == "test":
        fn = "indobert_" + key if key in INDO else "bidaf_" + key if key in BIDAF else key
        path = SUB / f"official_test/aldo/raw/{fn}.jsonl"
    else:
        path = SOURCES[key] / f"preds_{split}.jsonl"
    pred = load_preds(path)
    if set(pred) != {r["id"] for r in rows} or len(pred) != len(rows):
        raise ValueError(f"Invalid ID coverage in {path}")
    data = [pred[r["id"]] for r in rows]
    texts = []
    for ex, p in zip(rows, data):
        t, start = p["pred"], p["start_char"]
        if t and (start < 0 or ex["context"][start:start + len(t)] != t):
            raise ValueError(f"Invalid offset in {path}")
        texts.append(t if course.normalize_answer(t) else "")
    margins = np.array([p["na_prob"] for p in data])
    score = np.array([p["score"] for p in data])
    if key in BIDAF:
        margins = np.log((margins + 1e-7) / (1 - margins + 1e-7))
        score = np.log(np.maximum(score, 1e-12))
    return texts, np.clip(margins, -40, 40), np.clip(score, -40, 40)


def build(rows, models, pool):
    # Keep each model's own logit scales in separate columns. Standardization is fit fold by fold.
    spans = np.array([models[k][0] for k in pool], dtype=object).T
    result = []
    for i, (row, choices) in enumerate(zip(rows, spans)):
        q = row["question"].strip()
        features = []
        for t in choices:
            norm = course.normalize_answer(t)
            x = [float(q[:1].islower()), float(q.endswith(" ?")), np.log1p(len(norm.split())),
                 course.pair_scores(t, q)[1]]
            for texts, margins, score in models.values():
                em, f1 = course.pair_scores(t, texts[i])
                x.extend([margins[i], score[i], em, f1, f1 * margins[i]])
            features.append(x)
        result.append(features)
    return spans, np.asarray(result)


def tune(rows, spans, x):
    reward = rewards(rows, spans)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in rows]
    scores = {}
    for c in (0.01, 0.1, 1.0):
        oof = np.zeros(len(rows))
        for train, hold in GroupKFold(n_splits=5).split(x, groups=groups):
            fitted = fit(x[train], reward[train], c)
            oof[hold] = reward[hold, choose(fitted, x[hold], spans[hold])]
        scores[c] = oof.mean()
    c = max(scores, key=scores.get)
    return dict(C=c, dev_oof_f1=scores[c], grid=scores), fit(x, reward, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extra", choices=["bidaf", "zero", "transfer", "xlmr", "mmbert", "large", "adapt"], nargs="+")
    phase = ap.add_mutually_exclusive_group()
    phase.add_argument("--predict-test", action="store_true")
    phase.add_argument("--dev-only", action="store_true")
    ap.add_argument("--extra-only", action="store_true", help="restrict the entire fit to the requested readers")
    args = ap.parse_args()
    extra = [key for name in args.extra for key in (BIDAF if name == "bidaf" else [name])]
    if len(set(extra)) != len(extra):
        ap.error("Repeated model")
    tag = "_".join(args.extra)
    modes = {"indo": (INDO, INDO), "check": (INDO + extra, INDO),
             "expand": (INDO + extra, INDO + extra), "extra_only": (extra, extra)}
    if args.extra_only:
        modes = {"extra_only": modes["extra_only"]}
        tag += "_only"
    readers = extra if args.extra_only else INDO + extra
    dev = load_jsonl(DATA / "dev.jsonl")
    inputs = {k: load_view(k, "dev", dev) for k in readers}
    trials, fitted = {}, {}
    for mode, (views, pool) in modes.items():
        spans, x = build(dev, {k: inputs[k] for k in views}, pool)
        trials[mode], fitted[mode] = tune(dev, spans, x)
    selected = max(trials, key=lambda m: trials[m]["dev_oof_f1"])
    print("Selected", selected, trials[selected], flush=True)
    if args.dev_only:
        print(json.dumps(trials, indent=2))
        return
    if args.predict_test:
        split, path = "test", ROOT.parent / "test.jsonl"
    else:
        split, path = "official_val", DATA / "official_val.jsonl"
    target = load_jsonl(path)
    if {r["id"] for r in target} & {r["id"] for r in dev}:
        raise ValueError("Target overlaps dev")
    needed = modes[selected][0] if args.predict_test else readers
    inputs = {k: load_view(k, split, target) for k in needed}
    metrics = dict(extra=extra, selected=selected, n=len(target), trials=trials)
    if not args.predict_test:
        gold = course.read_reference(path)
        reference = load_preds(HERE / "out/preds_official_val.jsonl")
        baseline = {i: p["pred"] for i, p in reference.items()}
    for mode, (views, pool) in modes.items():
        if args.predict_test and mode != selected:
            continue
        spans, x = build(target, {k: inputs[k] for k in views}, pool)
        pred = answers(target, spans, choose(fitted[mode], x, spans))
        if not args.predict_test:
            trial = trials[mode]
            trial.update(scores=course.score_rows(gold, pred), vs_11=paired(target, pred, baseline),
                         oracle=rewards(target, spans).max(axis=1).mean())
            print(mode, trial["dev_oof_f1"], trial["scores"]["token_f1"], trial["oracle"], flush=True)
        if mode == selected:
            with (HERE / f"out/fusion_{tag}_{split}.jsonl").open("w") as f:
                for i, text in pred.items():
                    f.write(json.dumps(dict(id=i, pred=text), ensure_ascii=False) + "\n")
    if not args.predict_test:
        (HERE / f"fusion_{tag}.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
