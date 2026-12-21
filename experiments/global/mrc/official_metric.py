"""The leaderboard metric, for internal evaluation (used from experiment 09 on; earlier numbers use mrc.evaluate).

normalize_answer and pair_scores are copied verbatim from the organizers' data/raw/scoring_script.py
(sha256 d451cd43afd8e838c5aa69740b09c77421b8d96601a3cbb4265f44f70ba3d191, released with the test set 2026-12-12).
Differences from mrc.evaluate: NFKC, invisible characters dropped, casefold, Indonesian thousands dots removed
("1.500" == "1500"), every punctuation or symbol character becomes a space, no citation stripping. The leaderboard
score is (EM + F1) / 2, and thresholds here are tuned for that score by default.

Gold rows are our usual jsonl records ("answers": [{"text": ...}], empty for unanswerable). Predictions are
{id: {"pred": str, "na_prob": float (optional)}}, as everywhere else in mrc.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# ---- verbatim from data/raw/scoring_script.py -------------------------------------------------------------------
_THOUSANDS_DOT = re.compile(r"(?<=\d)\.(?=\d{3}(?!\d))")


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = _THOUSANDS_DOT.sub("", text.casefold())
    chars = [" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text]
    return " ".join("".join(chars).split())


def pair_scores(prediction, gold):
    predicted = normalize_answer(prediction)
    expected = normalize_answer(gold)
    em = float(predicted == expected)
    if not predicted or not expected:
        return em, em
    pred_tokens, gold_tokens = predicted.split(), expected.split()
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return em, 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return em, 2 * precision * recall / (precision + recall)
# ---- end of verbatim part ---------------------------------------------------------------------------------------


def aliases(ex: dict) -> list[str]:
    """The organizers' rule: unanswerable = empty alias list, scored against ""."""
    return [a["text"] for a in ex.get("answers", [])] or [""]


def per_example(gold: list[dict], preds: dict[str, dict], na_threshold: float | None = None) -> dict[str, dict]:
    """{id: {"em", "f1", "score", "has_ans", "pred"}}; pred becomes "" when na_prob > na_threshold."""
    out = {}
    for ex in gold:
        p = preds.get(ex["id"], {})
        pred = p.get("pred", "") or ""
        if na_threshold is not None and p.get("na_prob") is not None and p["na_prob"] > na_threshold:
            pred = ""
        s = [pair_scores(pred, a) for a in aliases(ex)]
        em, f1 = max(x[0] for x in s), max(x[1] for x in s)
        out[ex["id"]] = {"em": em, "f1": f1, "score": (em + f1) / 2, "has_ans": bool(ex.get("answers")), "pred": pred}
    return out


def aggregate(scores: dict[str, dict]) -> dict:
    def mean(xs):
        return 100 * sum(xs) / len(xs) if xs else float("nan")
    v = list(scores.values())
    has, no = [x for x in v if x["has_ans"]], [x for x in v if not x["has_ans"]]
    return {"n": len(v), "score": mean([x["score"] for x in v]), "exact": mean([x["em"] for x in v]),
            "f1": mean([x["f1"] for x in v]), "HasAns_n": len(has), "HasAns_exact": mean([x["em"] for x in has]),
            "HasAns_f1": mean([x["f1"] for x in has]), "NoAns_n": len(no), "NoAns_acc": mean([x["em"] for x in no]),
            "pred_noans_rate": mean([float(x["pred"] == "") for x in v])}


def best_threshold(gold: list[dict], preds: dict[str, dict], metric: str = "score") -> tuple[float | None, float]:
    """Threshold on na_prob maximising `metric` on THIS split. Only for selection splits, never test."""
    cands = sorted({p["na_prob"] for p in preds.values() if p.get("na_prob") is not None})
    if not cands:
        return None, aggregate(per_example(gold, preds))[metric]
    grid = cands if len(cands) <= 400 else [cands[int(i * (len(cands) - 1) / 399)] for i in range(400)]
    best_t, best = None, -1.0
    for t in [-1e9] + grid + [1e9]:
        m = aggregate(per_example(gold, preds, t))[metric]
        if m > best:
            best_t, best = t, m
    return best_t, best
