"""Offline scorer. The only trained component is fit on val_tune disagreements."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import OUT, ROOT, HERE, rows, restore
from boundaries import shorten

sys.path.insert(0, str(ROOT.parent))
import scoring_script as course


def ground(context, raw):
    """Recover a literal range when only case, punctuation or spacing differs."""
    text = raw.strip()
    norm = course.normalize_answer(text)
    if not norm:
        return "", "blank"
    if text in context:
        return text, "exact"
    pattern = r"[\W_]*".join(re.escape(word) for word in re.findall(r"[^\W_]+", text))
    if pattern:
        for match in re.finditer(r"(?<!\w)" + pattern + r"(?!\w)", context, flags=re.I):
            if course.normalize_answer(match[0]) == norm:
                return match[0], "aligned"
    return "", "invalid"


def load_results(folder, result, data):
    payload = (folder / "packets.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if result.stem != digest:
        raise ValueError("Wrong input version")
    manifest = json.loads((OUT / f"{digest}.json").read_text())
    packets = json.loads(payload)
    lookup = {k: {r["id"]: r for r in v} for k, v in data.items()}
    answers = {k: {} for k in data}
    seen = set()
    for line in result.read_text().splitlines():
        idx, batch = json.loads(line)
        if idx in seen or not 0 <= idx < len(manifest):
            raise ValueError("Invalid group")
        seen.add(idx)
        name, ids = manifest[idx]
        packet = packets[idx]
        for key, text, query in zip(ids, batch, packet["questions"], strict=True):
            row = lookup[name][key]
            if key in answers[name] or row["context"] != packet["context"] or row["question"] != query:
                raise ValueError("Manifest mismatch")
            answers[name][key] = ground(row["context"], text)
    if any(set(answers[name]) != set(lookup[name]) for name in lookup):
        raise ValueError("Missing predictions")
    return answers


def reader(split="official_val"):
    return {r["id"]: r for r in rows(HERE.parent / f"18-xlmr-seeds/out/mean_{split}_raw.jsonl")}


def value(row, pred):
    return course.score_rows({row["id"]: [a["text"] for a in row["answers"]]},
                             {row["id"]: pred})["score"]


def features(row, raw, g):
    r = raw["pred_argmax"]
    rn, gn = map(course.normalize_answer, [r, g])
    question = row["question"].casefold()
    margin = float(raw["na_prob"])
    qt = [int(word in question) for word in ("kapan", "siapa", "berapa", "mana", "mengapa", "bagaimana")]
    return [margin, abs(margin), raw["score"], int(not r), int(not g),
            np.log1p(len(rn.split())), np.log1p(len(gn.split())), course.pair_scores(r, g)[1],
            int(bool(gn) and gn in rn), int(bool(rn) and rn in gn),
            int(g == raw["pred"]), int(g[:1].isupper()), int(any(c.isdigit() for c in g)), *qt]


def fit(tune, base, answers):
    xs, labels, weights = [], [], []
    for row in tune:
        key = row["id"]
        g, status = answers[key]
        r = base[key]["pred_argmax"]
        if status == "invalid" or r == g:
            continue
        delta = value(row, g) - value(row, r)
        if delta:
            xs.append(features(row, base[key], g))
            labels.append(int(delta > 0))
            weights.append(abs(delta))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    model.fit(xs, labels, logisticregression__sample_weight=weights)
    print("Non-tied tune cases", len(xs))
    return model


def route(model, row, raw, output):
    g, status = output
    r = raw["pred_argmax"]
    if status == "invalid" or course.normalize_answer(g) == course.normalize_answer(r):
        return r
    return g if model.predict([features(row, raw, g)])[0] else r


def metrics(name, split, predictions, reference=None, cluster=None):
    path = ROOT / "data/processed" if name == "official_val" else OUT
    gold = course.read_reference(path / f"{name}.jsonl")
    if set(predictions) != set(gold) or any(predictions[r["id"]] not in r["context"] for r in split):
        raise ValueError("ID mismatch or ungrounded answer")
    result = course.score_rows(gold, predictions)
    report = {k: round(result[k]*100, 4) for k in ("exact_match", "token_f1", "score")}
    if reference is not None:
        groups = {}
        for row in split:
            key = row["id"]
            delta = value(row, predictions[key]) - value(row, reference[key])
            groups.setdefault(cluster[key] if cluster else row["context"], []).append(delta * 100)
        sums = np.array([sum(g) for g in groups.values()])
        counts = np.array([len(g) for g in groups.values()])
        rng = np.random.default_rng(42)
        indices = rng.integers(len(groups), size=(10000, len(groups)))
        sample = sums[indices].sum(1) / counts[indices].sum(1)
        report.update(delta=round(float(sums.sum()/counts.sum()), 4),
                      ci95=np.round(np.percentile(sample, [2.5, 97.5]), 4).tolist())
    return report


def baseline(name, split, base):
    if name.startswith("shift"):
        return {r["id"]: r["answer"] or "" for r in rows(OUT / f"llm_{name}.jsonl")}
    return {r["id"]: base[r["id"]]["pred_argmax"] for r in split}


def compare(name, split, ref):
    preds = {r["id"]: shorten(r["question"], ref[r["id"]]) for r in split}
    changes = []
    for row in split:
        k = row["id"]
        if preds[k] != ref[k]:
            if preds[k] not in ref[k] or not course.normalize_answer(preds[k]):
                raise ValueError("Must only shorten nonempty spans")
            changes.append(value(row, preds[k]) - value(row, ref[k]))
    return dict(changed=len(changes), wins=sum(x > 0 for x in changes),
                losses=sum(x < 0 for x in changes), **metrics(name, split, preds, ref))


def main(result=None):
    data, base = restore(), reader()
    scores = {}
    for name, split in data.items():
        ref = baseline(name, split, base)
        scores[name] = {"baseline": metrics(name, split, ref)}
    if result:
        answers = load_results(HERE / "build/validation", Path(result), data)
        model = fit(data["val_tune"], base, answers["val_tune"])
        for name, split in data.items():
            ref = baseline(name, split, base)
            pred = {k: v[0] for k, v in answers[name].items()}
            scores[name]["invalid"] = sum(v[1] == "invalid" for v in answers[name].values())
            scores[name]["qwen"] = metrics(name, split, pred, ref)
            if name.startswith("shift_dev"):
                scores[name]["shortening_vs_qwen"] = compare(name, split, pred)
            if name == "val_report":
                routed = {r["id"]: route(model, r, base[r["id"]], answers[name][r["id"]]) for r in split}
                scores[name]["switched"] = sum(routed[k] != ref[k] for k in ref)
                scores[name]["router"] = metrics(name, split, routed, ref)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
