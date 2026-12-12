"""Compare cross-reader token evidence with the frozen experiment 12 gate and ranker."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "12-answerability-probe"))
from rank import rerank, train_pair, typography
from probe import diagnostics
from fusion import INDO, KAGGLE, SOURCES, build, load_view
from verify_f1 import DATA, ROOT, SUB, answers, choose, course, fit, load_jsonl, load_preds, paired, rewards

LOGITS = {"zero": (HERE / "out/zero", "a5fab9908c8d856e8c583fd41ba6d92444e46477"),
          "large": (KAGGLE / "large", "dafe59921a75cdffc06ed3ad6e45c581b22b85cc")}


def evidence(rows, split, reader, starts, spans, view):
    """Score each candidate within a single window. Never mix endpoints across windows."""
    path, rev = LOGITS[reader]
    if split == "test":
        path = HERE / f"out/{reader}"
    with np.load(path / f"{split}.npz", allow_pickle=False) as data:
        if str(data["revision"]) != rev or data["ids"].tolist() != [r["id"] for r in rows]:
            raise ValueError("Unexpected logit archive")
        logits, offsets, index = data["logits"], data["offsets"], data["index"]
    if not np.array_equal(np.unique(index), np.arange(len(rows))):
        raise ValueError("Incomplete window coverage")
    support = np.full(spans.shape, -np.inf)
    exact = np.zeros(spans.shape)
    # Trim only whitespace for matching offsets. Keep original strings for scoring and output.
    for f, i in enumerate(index):
        lo, hi = offsets[f].T
        for j, t in enumerate(spans[i]):
            if not t:
                continue
            a = starts[i, j] + len(t) - len(t.lstrip())
            b = starts[i, j] + len(t.rstrip())
            idx = np.flatnonzero((lo < b) & (hi > a))
            if not idx.size or lo[idx[0]] > a or hi[idx[-1]] < b:
                continue
            u, v = idx[0], idx[-1]
            score = logits[f, u, 0] + logits[f, v, 1]
            if score > support[i, j]:
                support[i, j] = score
                exact[i, j] = lo[u] == a and hi[v] == b
    _, margin, best = view
    gap = np.clip(support - best[:, None], -30, 5)
    # A margin relative to the reader's own null is obtained by subtracting the null-vs-best margin.
    return np.stack([gap, exact, np.clip(gap - margin[:, None], -30, 30)], axis=-1)


def inputs(rows, split, readers, scorers):
    views = {k: load_view(k, split, rows) for k in readers}
    spans, reader = build(rows, views, readers)
    starts = []
    for k in readers:
        if split == "test":
            name = "indobert_" + k if k in INDO else k
            path = SUB / f"official_test/aldo/raw/{name}.jsonl"
        else:
            path = SOURCES[k] / f"preds_{split}.jsonl"
        p = load_preds(path)
        starts.append([p[r["id"]]["start_char"] for r in rows])
    starts = np.asarray(starts).T
    extra = [evidence(rows, split, k, starts, spans, views[k]) for k in scorers]
    style = np.concatenate([reader, typography(rows, spans)], axis=-1)
    return spans, {"reader": reader, "style": style,
                   "support": np.concatenate([style, *extra], axis=-1),
                   "gate": np.concatenate([reader, *extra], axis=-1)}


def decide(x, spans, credit, u, candidates):
    base = choose(fit(x["reader"], credit, 0.1), u["reader"], candidates)
    augmented = choose(fit(x["gate"], credit, 0.1), u["gate"], candidates)
    result = {"verifier": base}
    for key in ("style", "support"):
        coef, _ = train_pair(x[key], spans, credit, 0.1)
        result[key] = rerank(base, candidates, u[key], coef)
        result[key + "_gate"] = rerank(augmented, candidates, u[key], coef)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="+", choices=["large", "transfer", "mmbert", "xlmr", "adapt"], default=[])
    phase = ap.add_mutually_exclusive_group()
    phase.add_argument("--dev-only", action="store_true")
    phase.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if len(a.extra) != len(set(a.extra)):
        ap.error("Duplicate readers")
    readers = INDO + ["zero"] + a.extra
    scorers = [k for k in readers if k in LOGITS]
    tag = "_".join(["zero"] + a.extra)
    (HERE / "out").mkdir(exist_ok=True)
    dev = load_jsonl(DATA / "dev.jsonl")
    spans, x = inputs(dev, "dev", readers, scorers)
    credit = rewards(dev, spans)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in dev]
    trials = {}
    for tr, va in GroupKFold(5).split(spans, groups=groups):
        results = decide({k: v[tr] for k, v in x.items()}, spans[tr], credit[tr],
                         {k: v[va] for k, v in x.items()}, spans[va])
        for name, picks in results.items():
            trials.setdefault(name, np.zeros(len(dev)))[va] = credit[va, picks]
    scores = {k: v.mean() for k, v in trials.items()}
    selected = max(scores, key=scores.get)
    report = dict(readers=readers, scorers=scorers, oof_f1=scores, selected=selected)
    print(json.dumps(report, indent=2), flush=True)
    if a.dev_only:
        return
    metrics = HERE / f"metrics_{tag}.json"
    if a.test and json.loads(metrics.read_text())["selected"] != selected:
        raise ValueError("Dev selection mismatch")
    split = "test" if a.test else "official_val"
    path = ROOT.parent / "test.jsonl" if a.test else DATA / "official_val.jsonl"
    rows = load_jsonl(path)
    if {r["id"] for r in rows} & {r["id"] for r in dev}:
        raise ValueError("Split overlap")
    cand, u = inputs(rows, split, readers, scorers)
    result = decide(x, spans, credit, u, cand)
    pred = answers(rows, cand, result[selected])
    if not a.test:
        reference = load_preds(HERE.parent / "12-answerability-probe/out/rank_official_val.jsonl")
        baseline = {i: p["pred"] for i, p in reference.items()}
        if not a.extra and answers(rows, cand, result["style"]) != baseline:
            raise ValueError("Experiment 12 does not reproduce")
        report.update(scores=course.score_rows(course.read_reference(path), pred),
                      errors=diagnostics(rows, pred), vs_rank=paired(rows, pred, baseline),
                      oracle=rewards(rows, cand).max(axis=1).mean())
        print(report["scores"], report["vs_rank"])
        metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (HERE / f"out/{tag}_{split}.jsonl").open("w") as f:
        for i, t in pred.items():
            f.write(json.dumps(dict(id=i, pred=t), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
