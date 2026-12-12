"""Test minimum Bayes risk span decoding, holding the selected answer/blank decisions fixed."""
import argparse
from collections import Counter
import json
import re
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from score_spans import (DATA, HERE, ROOT, INDO, LOGITS, answers, course, decide, inputs, load_jsonl,
                         load_preds, paired, rewards)


def top_spans(rows, split, reader, n=20, *, archive_dir=None):
    """Keep up to n distinct normalized strings with the strongest within-window logit sums."""
    folder, rev = LOGITS[reader]
    if split == "test":
        folder = HERE / f"out/{reader}"
    if archive_dir is not None:
        folder = archive_dir
    with np.load(folder / f"{split}.npz", allow_pickle=False) as archive:
        if archive["ids"].tolist() != [r["id"] for r in rows] or str(archive["revision"]) != rev:
            raise ValueError("Logits do not match split")
        index, offsets, logits = (archive[k] for k in ("index", "offsets", "logits"))
    proposals = [{} for _ in rows]
    for i, bounds, z in zip(index, offsets, logits, strict=True):
        valid = np.flatnonzero(bounds[:, 0] >= 0)
        if not valid.size:
            continue
        s = valid[np.argsort(-z[valid, 0])[:32]]
        e = valid[np.argsort(-z[valid, 1])[:32]]
        lengths = e[None, :] - s[:, None] + 1
        left, right = np.nonzero((lengths > 0) & (lengths <= 30))
        scores = z[s[left], 0] + z[e[right], 1]
        local = set()
        for j in np.argsort(-scores):
            a, b = bounds[s[left[j]], 0], bounds[e[right[j]], 1]
            t = rows[i]["context"][a:b].strip()
            key = course.normalize_answer(t)
            if key:
                local.add(key)
                if key not in proposals[i] or proposals[i][key][0] < scores[j]:
                    proposals[i][key] = float(scores[j]), t
            if len(local) >= n:
                break
    return [sorted(d.values(), reverse=True)[:n] for d in proposals]


def decode(rows, predictions, proposals):
    """Use token F1 against plausible spans as the utility. The empty answer never changes."""
    variants = {"rank": dict(predictions)}
    for temp in (1., 2.):
        for alpha in (0.25, 0.5, 0.75):
            variants[f"t{temp}_w{alpha}"] = dict(predictions)
    cache = {}

    def tokens(t):
        if t not in cache:
            cache[t] = Counter(course.normalize_answer(t).split())
        return cache[t]

    for row, candidates in zip(rows, proposals, strict=True):
        i = row["id"]
        if not predictions[i] or not candidates:
            continue
        texts = [predictions[i]] + [t for _, t in candidates]
        # The symmetric multiset-overlap matrix is used only to find the decision.
        # All scoring against references uses the released script directly.
        counts = [tokens(t) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts])
        matrix = np.zeros((len(texts), len(texts)))
        for j, c in enumerate(counts):
            for k in range(j + 1):
                matrix[j, k] = matrix[k, j] = sum((c & counts[k]).values())
        matrix = 2 * matrix / (lengths[:, None] + lengths[None, :])
        for temp in (1., 2.):
            p = softmax(np.array([s for s, _ in candidates]) / temp)
            expectation = matrix[:, 1:] @ p
            for alpha in (0.25, 0.5, 0.75):
                utility = (1 - alpha) * matrix[:, 0] + alpha * expectation
                variants[f"t{temp}_w{alpha}"][i] = texts[utility.argmax()]
    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", choices=LOGITS, default="zero")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dev-only", action="store_true")
    mode.add_argument("--test", action="store_true")
    a = parser.parse_args()
    readers = INDO + ["zero"] + ([] if a.reader == "zero" else ["large"])
    scorers = [k for k in readers if k in LOGITS]
    tag = "_".join(scorers)
    cfg = json.loads((HERE / f"metrics_{tag}.json").read_text())
    if a.test:
        locked = json.loads((HERE / f"mbr_{tag}.json").read_text())
        rows = load_jsonl(ROOT.parent / "test.jsonl")
        pred = load_preds(HERE / f"out/{tag}_test.jsonl")
        if set(pred) != {r["id"] for r in rows} or len(pred) != len(rows):
            raise ValueError("Missing or duplicated IDs")
        ref = {i: p["pred"] for i, p in pred.items()}
        chosen = decode(rows, ref, top_spans(rows, "test", a.reader))[locked["selected"]]
        with (HERE / f"out/mbr_{tag}_test.jsonl").open("w") as f:
            for row in rows:
                i = row["id"]
                t = chosen[i]
                if bool(ref[i]) != bool(t) or t not in row["context"]:
                    raise ValueError("Invalid span or changed abstention")
                f.write(json.dumps(dict(id=i, pred=t), ensure_ascii=False) + "\n")
        return
    dev = load_jsonl(DATA / "dev.jsonl")
    spans, x = inputs(dev, "dev", readers, scorers)
    credit = rewards(dev, spans)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in dev]
    idx = np.zeros(len(dev), dtype=int)
    for tr, va in GroupKFold(5).split(spans, groups=groups):
        result = decide({k: v[tr] for k, v in x.items()}, spans[tr], credit[tr],
                        {k: v[va] for k, v in x.items()}, spans[va])
        idx[va] = result[cfg["selected"]]
    base = answers(dev, spans, idx)
    options = top_spans(dev, "dev", a.reader)
    variants = decode(dev, base, options)
    gold = course.read_reference(DATA / "dev.jsonl")
    scores = {k: course.score_rows(gold, d)["token_f1"] for k, d in variants.items()}
    if abs(scores["rank"] - cfg["oof_f1"][cfg["selected"]]) > 1e-8:
        raise ValueError("OOF predictions are inconsistent")
    best = max(scores, key=scores.get)
    oracle = np.mean([max([s] + [course.pair_scores(t, g["text"])[1] for _, t in cs for g in r["answers"]])
                      for s, cs, r in zip(credit.max(1), options, dev, strict=True)])
    report = dict(reader=a.reader, selected=best, oof_f1=scores, dev_oracle=credit.max(1).mean(),
                  expanded_dev_oracle=oracle)
    print(json.dumps(report, indent=2), flush=True)
    if a.dev_only:
        return
    if best != "rank":
        path = DATA / "official_val.jsonl"
        rows = load_jsonl(path)
        base = load_preds(HERE / f"out/{tag}_official_val.jsonl")
        ref = {i: p["pred"] for i, p in base.items()}
        chosen = decode(rows, ref, top_spans(rows, "official_val", a.reader))[best]
        if any(bool(ref[i]) != bool(t) for i, t in chosen.items()):
            raise ValueError("Abstention changed")
        report.update(scores=course.score_rows(course.read_reference(path), chosen),
                      vs_rank=paired(rows, chosen, ref))
        print(report["scores"], report["vs_rank"])
        with (HERE / f"out/mbr_{tag}_official_val.jsonl").open("w") as f:
            for i, t in chosen.items():
                f.write(json.dumps(dict(id=i, pred=t), ensure_ascii=False) + "\n")
    (HERE / f"mbr_{tag}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
