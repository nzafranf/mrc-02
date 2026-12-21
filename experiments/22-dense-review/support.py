"""Rank literal alternatives with first-pass and seed support, using no gold in features."""
import numpy as np

from stage22 import HERE
from compare import N, candidate_set, course, pair_fit, rows, vector


def readers(split="official_val"):
    folder = HERE.parent / "18-xlmr-seeds/out"
    return [{r["id"]: r for r in rows(folder / f"seed{s}_{split}_raw.jsonl")} for s in (13, 42, 87)]


def options(row, raw, first, sparse, dense):
    reader = raw["pred_argmax"]
    if N(reader) == N(first[0]):
        return [reader]
    spans = candidate_set(reader, sparse, dense)
    seen = {N(text) for text in spans}
    for text, status in (first, (raw["pred"], "exact")):
        if status != "invalid" and N(text) not in seen:
            spans.append(text)
            seen.add(N(text))
    if any(text not in row["context"] for text in spans):
        raise ValueError("Ungrounded proposal")
    return spans


def support(text, first, seeds):
    key = N(text)
    valid = first[1] != "invalid"
    return [valid and key == N(first[0]), course.pair_scores(text, first[0])[1] if valid else 0,
            np.mean([key == N(r["pred_argmax"]) for r in seeds]),
            np.mean([key == N(r["pred"]) for r in seeds]),
            np.mean([course.pair_scores(text, r["pred_argmax"])[1] for r in seeds]),
            text.count("(") != text.count(")"), text.count('"') % 2, text.endswith((",", ":", ";"))]


def build_candidates(split, base, first, sparse, dense, models):
    result = {}
    for row in split:
        i = row["id"]
        s, d, q = sparse[i], dense[i], first[i]
        opts = options(row, base[i], q, s, d)
        x = [np.r_[vector(row["question"], base[i], s, d, t),
                   support(t, q, [m[i] for m in models])] for t in opts]
        result[i] = opts, np.stack(x)
    return result


def rank(train, held, candidates):
    model = pair_fit(train, candidates)
    output = {}
    for row in held:
        i = row["id"]
        opts, x = candidates[i]
        output[i] = opts[int(np.argmax(model.decision_function(x)))] if len(opts) > 1 else opts[0]
    return output
