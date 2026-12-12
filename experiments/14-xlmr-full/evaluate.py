"""Evaluate the full-training runs using held-out passage folds for threshold and epoch choice."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "11-f1-verifier"))
from verify_f1 import DATA, answers, choose, course, fit, load_jsonl, load_preds, paired, rewards
from fusion import build, load_view, SOURCES
from mrc.evaluate import aggregate, per_example_scores


def threshold(margins, span_f1, blank_f1):
    """Exact F1 sweep including all-blank and tied margins."""
    levels, inv = np.unique(margins, return_inverse=True)
    delta = np.bincount(inv, weights=span_f1 - blank_f1)
    totals = np.r_[blank_f1.sum(), blank_f1.sum() + np.cumsum(delta)]
    j = np.argmax(totals)
    return float(levels[j-1] if j else levels[0]-1), float(totals[j] / len(margins))


def load_reader(path, rows, gold):
    data = load_preds(path)
    if set(data) != set(gold):
        raise ValueError(f"ID mismatch for {path}")
    texts, margin, credits = [], [], []
    for row in rows:
        i = row["id"]
        p = data[i]
        t, a = p["pred"], p["start_char"]
        if t and (a < 0 or row["context"][a:a+len(t)] != t):
            raise ValueError(f"Invalid span in {path}")
        t = t if course.normalize_answer(t) else ""
        texts.append(t)
        margin.append(p["na_prob"])
        credits.append(max(course.pair_scores(t, g)[1] for g in (gold[i] or [""])))
    if not np.isfinite(margin).all():
        raise ValueError(f"Invalid score in {path}")
    return np.asarray(texts, dtype=object), np.asarray(margin), np.asarray(credits)


def select(rows, gold, files, folds):
    candidates = {key: load_reader(path, rows, gold) for key, path in files.items()}
    blank = np.array([max(course.pair_scores("", g)[1] for g in gold[r["id"]] or [""]) for r in rows])
    def calibrate(indices):
        fitted = {}
        for key, (_, margins, credit) in candidates.items():
            fitted[key] = threshold(margins[indices], credit[indices], blank[indices])
        winner = max(fitted, key=lambda k: fitted[k][1])
        return dict(key=winner, threshold=fitted[winner][0], calibration_f1=fitted[winner][1])
    pred = {}
    choices = []
    for train, hold in folds:
        choice = calibrate(train)
        choices.append(choice)
        texts, margins, _ = candidates[choice["key"]]
        for i in hold:
            pred[rows[i]["id"]] = texts[i] if margins[i] <= choice["threshold"] else ""
    if set(pred) != set(gold):
        raise ValueError("Incomplete predictions")
    return pred, dict(folds=choices, refit=calibrate(np.arange(len(rows))))


def combine(rows, readers, folds):
    # Only fixed averages qualify. Using a checkpoint selected on all validation labels would leak.
    models = {k: load_view(k, "official_val", rows) for k in readers}
    spans, x = build(rows, models, readers)
    credit = rewards(rows, spans)
    idx = np.zeros(len(rows), dtype=int)
    for train, hold in folds:
        verifier = fit(x[train], credit[train], 0.1)
        idx[hold] = choose(verifier, x[hold], spans[hold])
    return answers(rows, spans, idx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", choices=["general", "squad"], nargs="+", default=["general", "squad"])
    parser.add_argument("--folder", type=Path, default=HERE / "out/full")
    cfg = parser.parse_args()
    source = DATA / "official_val.jsonl"
    rows, gold = load_jsonl(source), course.read_reference(source)
    groups = [re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
              for r in rows]
    folds = list(GroupKFold(5).split(rows, groups=groups))
    reports, outputs, readers = {}, {}, []
    for model in cfg.models:
        root = cfg.folder / model
        meta = json.loads((root / "config.json").read_text())
        if (meta["n_train_examples"], meta["dev_file"], meta["epochs"], meta["average_from"]) != (
                8042, "data/processed/official_val.jsonl", 10, 4):
            raise ValueError("Unexpected training protocol")
        epochs = {f"epoch{n}": root / f"preds_epoch{n}.jsonl" for n in range(1, 11)}
        avg = root / "preds_average.jsonl"
        for suffix, files in (("single", epochs), ("average", {"average": avg})):
            key = model + "_" + suffix
            outputs[key], reports[key] = select(rows, gold, files, folds)
        key = model + "_average"
        folder = HERE / "out" / key
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / "preds_official_val.jsonl"
        path.write_bytes(avg.read_bytes())
        SOURCES[key] = folder
        readers.append(key)
        original = json.loads((root / "metrics_official_val.json").read_text())
        reports[model + "_single"]["in_sample_repository"] = original["at_best_threshold"]
    if len(readers) > 1:
        outputs["average_fusion"] = combine(rows, readers, folds)
        reports["average_fusion"] = dict(C=0.1, readers=readers)
    reference = outputs[cfg.models[0] + "_single"]
    for key, pred in outputs.items():
        old = aggregate(per_example_scores(rows, {i: {"pred": t} for i, t in pred.items()}))
        reports[key].update(course_oof=course.score_rows(gold, pred), repository_oof=old,
                            vs_first_single=paired(rows, pred, reference))
        print(key, reports[key]["course_oof"]["token_f1"], old["f1"])
        with (HERE / f"out/{key}_oof.jsonl").open("w") as handle:
            for i in gold:
                handle.write(json.dumps(dict(id=i, pred=pred[i]), ensure_ascii=False) + "\n")
    (HERE / ("metrics_" + "_".join(cfg.models) + ".json")).write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
