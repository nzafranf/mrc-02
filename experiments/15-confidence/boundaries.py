"""Learn how annotators place answer boundaries from the internal training set."""
import argparse
import json
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from features import HERE, DATA, ROOT, READERS, load_jsonl, load_preds, course
from score_spans import (INDO, SOURCES, SUB, inputs, rewards, fit, choose, train_pair, rerank, answers,
                         diagnostics, paired)
from calibrate import BASE, KEY
from mbr import decode, top_spans


def simple(s):
    if not s:
        return "edge"
    if s.isdigit():
        return "digit"
    if s.isupper():
        return "upper"
    if s[0].isupper():
        return "capital"
    if s.isalpha():
        return "lower"
    return "mixed" if any(c.isalnum() for c in s) else s[:1]


def question_type(q):
    m = re.search(r"(?i)\b(berapa|siapa|apa|kapan|di\s*mana|mengapa|bagaimana|tahun|tanggal|berapa lama)", q)
    return m.group().lower() if m else "other"


def char_class(c):
    if not c:
        return "edge"
    return "space" if c.isspace() else simple(c)


def features(row, a, b):
    ctx = row["context"]
    shape = question_type(row["question"])
    text = ctx[a:b]
    tokens = re.findall(r"\w+|[^\w\s]", text)
    prev = re.findall(r"\w+|[^\w\s]", ctx[max(0, a-55):a])
    post = re.findall(r"\w+|[^\w\s]", ctx[b:b+55])
    words = [prev[-1] if prev else "", tokens[0] if tokens else "",
             tokens[-1] if tokens else "", post[0] if post else ""]
    chars = [ctx[a-1] if a else "", ctx[a:a+1], ctx[b-1:b], ctx[b:b+1]]
    d = {}
    for key, w, c in zip(("prev", "first", "last", "post"), words, chars, strict=True):
        d[key] = w.casefold()
        d[key+"_shape"] = simple(w)
        d[key+"_char"] = char_class(c)
        d[key+"_type"] = (shape + "|" + simple(w))
    for key, i in (("left", 0), ("right", 2)):
        d[key] = char_class(chars[i]) + "|" + char_class(chars[i+1])
        d[key+"_pair"] = simple(words[i]) + "|" + simple(words[i+1])
    d["length"] = str(min(len(tokens), 10))
    d["length_type"] = shape + "|" + str(min(len(tokens), 10))
    d["numeric"] = shape + "|" + str(any(c.isdigit() for c in text))
    d["paren"] = text.count("(") != text.count(")")
    d["quote"] = bool(text.count('"') % 2)
    d["citation"] = bool(re.search(r"\[\d+\]", text))
    d["sentence"] = bool(re.search(r"[.!?]\s+[A-Z]", text))
    return d


def align(row, a, b):
    text = row["context"][a:b]
    return a + len(text) - len(text.lstrip()), b - len(text) + len(text.rstrip())


def fit_boundaries(train):
    x, y, w = [], [], []
    for r in train:
        if r["is_impossible"]:
            continue
        ctx = r["context"]
        gold = {(a["answer_start"], a["answer_start"] + len(a["text"])) for a in r["answers"]}
        gold = {align(r, a, b) for a, b in gold if 0 <= a < b <= len(ctx)}
        aliases = {course.normalize_answer(a["text"]) for a in r["answers"]}
        gold = {(a, b) for a, b in gold if course.normalize_answer(ctx[a:b]) in aliases and a < b}
        if not gold:
            continue
        tokens = list(re.finditer(r"\w+|[^\w\s]", ctx))
        bad = set()
        for a, b in gold:
            starts = sorted((t.start() for t in tokens if t.start() < b and t.start() != a),
                            key=lambda v: (abs(v-a), v))[:4]
            ends = sorted((t.end() for t in tokens if t.end() > a and t.end() != b),
                          key=lambda v: (abs(v-b), v))[:4]
            bad.update((p, b) for p in starts)
            bad.update((a, p) for p in ends)
        bad = {(a, b) for a, b in bad if course.normalize_answer(ctx[a:b]) not in aliases | {""}}
        if not bad:
            continue
        for label, spans in [(1, gold), (0, bad)]:
            for a, b in sorted(spans):
                x.append(features(r, a, b))
                y.append(label)
                w.append(1.0 / len(spans))
    vectorizer = DictVectorizer()
    model = LogisticRegression(C=0.5, max_iter=1200).fit(vectorizer.fit_transform(x), y, sample_weight=w)
    print("Training spans", sum(y), "perturbed negatives", len(x) - sum(y), flush=True)
    return vectorizer, model


def data(rows, split, model):
    readers = INDO + list(READERS)
    spans, x = inputs(rows, split, readers, list(READERS))
    booster = np.zeros(spans.shape)
    neighborhood = np.zeros((*spans.shape, 4))
    vectorizer, clf = model
    for j, key in enumerate(readers):
        if split == "test":
            name = "indobert_" + key if key in INDO else key
            path = SUB / f"official_test/aldo/raw/{name}.jsonl"
        else:
            path = SOURCES[key] / f"preds_{split}.jsonl"
        raw = load_preds(path)
        values = []
        for i, r in enumerate(rows):
            a = raw[r["id"]]["start_char"]
            ctx = r["context"]
            t = spans[i, j]
            if not t:
                values.append({})
                continue
            a, b = align(r, a, a + len(t))
            values.append(features(r, a, b))
            context = ctx[max(0,a-120):a] + " " + ctx[b:b+120]
            neighborhood[i, j] = (a / len(ctx), course.pair_scores(context, r["question"])[1],
                                  int(a > 0 and ctx[a-1].isalnum() and ctx[a].isalnum()),
                                  int(b < len(ctx) and ctx[b].isalnum() and ctx[b-1].isalnum()))
        booster[:, j] = clf.decision_function(vectorizer.transform(values))
    x["edges"] = np.concatenate([x["support"], booster[:, :, None]], axis=2)
    x["nearby"] = np.concatenate([x["edges"], neighborhood], axis=2)
    return spans, x


def predict(rows, split, spans, x, folds, reference):
    proposals = {k: np.zeros(len(rows), dtype=int) for k in ("support", "edges", "nearby")}
    dev_spans, dev_x, gains = reference
    for tr, va in folds:
        gate = choose(fit(dev_x["gate"][tr], gains[tr], 0.1), x["gate"][va], spans[va])
        for k in proposals:
            coef, _ = train_pair(dev_x[k][tr], dev_spans[tr], gains[tr], 0.1)
            proposals[k][va] = rerank(gate, spans[va], x[k][va], coef)
    candidates = top_spans(rows, split, "large")
    return {k: decode(rows, answers(rows, spans, p), candidates)[KEY] for k, p in proposals.items()}


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--dev-only", action="store_true")
    options.add_argument("--test", action="store_true")
    a = parser.parse_args()
    train, dev = [load_jsonl(DATA / f"{s}.jsonl") for s in ("train", "dev")]
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        raise ValueError("Split overlap")
    model = fit_boundaries(train)
    spans, x = data(dev, "dev", model)
    reference = spans, x, rewards(dev, spans)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in dev]
    folds = list(GroupKFold(5).split(spans, groups=groups))
    pred = predict(dev, "dev", spans, x, folds, reference)
    gold = course.read_reference(DATA / "dev.jsonl")
    scores = {k: course.score_rows(gold, p)["token_f1"] for k, p in pred.items()}
    ref = json.loads((BASE / "mbr_zero_large.json").read_text())["oof_f1"][KEY]
    if abs(scores["support"] - ref) > 1e-8:
        raise ValueError("Baseline mismatch")
    selected = max(scores, key=scores.get)
    report = dict(selected=selected, oof_f1=scores)
    print(report, flush=True)
    if a.dev_only:
        return
    dest = HERE / "boundaries.json"
    if a.test and json.loads(dest.read_text())["selected"] != selected:
        raise ValueError("Selection changed")
    if selected != "support":
        split = "test" if a.test else "official_val"
        path = ROOT.parent / "test.jsonl" if a.test else DATA / "official_val.jsonl"
        rows = load_jsonl(path)
        if {r["id"] for r in rows} & {r["id"] for r in train + dev}:
            raise ValueError("Target overlap")
        cand, u = data(rows, split, model)
        preds = predict(rows, split, cand, u, [(np.arange(len(dev)), np.arange(len(rows)))], reference)
        ref = load_preds(BASE / f"out/mbr_zero_large_{split}.jsonl")
        if preds["support"] != {i: p["pred"] for i, p in ref.items()}:
            raise ValueError("Target baseline mismatch")
        out = preds[selected]
        if not a.test:
            report.update(scores=course.score_rows(course.read_reference(path), out),
                          errors=diagnostics(rows, out), vs_13=paired(rows, out, preds["support"]))
            print(report, flush=True)
        (HERE / "out").mkdir(exist_ok=True)
        with (HERE / f"out/boundaries_{split}.jsonl").open("w") as f:
            for i, t in out.items():
                f.write(json.dumps(dict(id=i, pred=t), ensure_ascii=False) + "\n")
    if not a.test:
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
