"""Create confidence features from the two frozen readers. Never access answers here."""
from collections import Counter
from pathlib import Path
import re
import sys
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "13-span-scoring"))
from score_spans import DATA, ROOT, KAGGLE, LOGITS, course, load_jsonl, load_preds
from mbr import top_spans

READERS = ("zero", "large")


def concentration(choices):
    """Summarize how much mass belongs to the top answer and overlapping answers."""
    if not choices:
        return [0.] * 6
    logits = np.array([s for s, _ in choices])
    p = softmax(logits)
    overlaps = [course.pair_scores(choices[0][1], t)[1] for _, t in choices]
    return [p[0], p[:3].sum(), -(p * np.log(np.maximum(p, 1e-100))).sum(),
            logits[0] - logits[min(1, len(logits)-1)], p @ overlaps,
            p @ np.array([v > 0 for v in overlaps])]


def question_features(row):
    q = row["question"].strip()
    words = course.normalize_answer(q).split()
    context = Counter(course.normalize_answer(row["context"]).split())
    terms = [w for w in words if len(w) > 2]
    missing = [w for w in terms if not context[w]]
    return [len(words), len(context), len(missing), len(missing) / max(1, len(terms)),
            sum(w.isdigit() and w not in context for w in words),
            sum(c.isupper() for c in q), q[:1].islower(), q.endswith(" ?"),
            bool(re.search(r"\s{2,}", q)), q.endswith("?")]


def reader_features(row, prediction, choices):
    t = prediction["pred"]
    a = prediction["start_char"]
    if t and (a < 0 or row["context"][a:a+len(t)] != t):
        raise ValueError("Misaligned proposal")
    return [np.clip(prediction["na_prob"], -40., 40.), np.clip(prediction["score"], -40., 40.),
            len(t.split()), max(a, 0) / max(len(row["context"]), 1),
            course.pair_scores(t, row["question"])[1], *concentration(choices)]


def features(rows, split):
    cols, predictions = [], []
    for name in READERS:
        path, _ = LOGITS[name]
        if split == "train":
            path = KAGGLE / "confidence" / name
        if split == "test":
            path = HERE.parent / "13-span-scoring/out" / name
        raw = load_preds(path / f"preds_{split}.jsonl")
        if set(raw) != {r["id"] for r in rows} or len(rows) != len(raw):
            raise ValueError(f"ID mismatch on {split} for {name}")
        preds = [raw[r["id"]] for r in rows]
        choices = top_spans(rows, split, name, archive_dir=path)
        cols.append(np.array([reader_features(r, pred, c)
                              for r, pred, c in zip(rows, preds, choices, strict=True)]))
        predictions.append(preds)
    agreement = np.array([course.pair_scores(a["pred"], b["pred"])
                          for a, b in zip(*predictions, strict=True)])
    cols.extend([agreement, np.array([question_features(r) for r in rows])])
    x = np.column_stack(cols)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite confidence features")
    return x


if __name__ == "__main__":
    for split in ("dev", "official_val"):
        rows = load_jsonl(DATA / f"{split}.jsonl")
        print(split, features(rows, split).shape, flush=True)
