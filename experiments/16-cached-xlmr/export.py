"""Refit experiment 16 on validation folds combined and decode the unlabeled file locally."""
import argparse
import json
import shutil

import numpy as np

from assess import (DATA, HERE, INDO, OUT, SOURCES, answers, course, decide, inputs,
                    load_jsonl, load_preds, rewards)
from score_spans import ROOT, SUB
from fusion import load_view


def decode(rows, spans, x, credit, target_rows, candidates, u, method):
    picks = decide(x, spans, credit, u, candidates)[method]
    if len(rows) != len(credit):
        raise ValueError("Inconsistent calibration rows")
    return answers(target_rows, candidates, picks)


def write(rows, pred, tag):
    if len(rows) != len(pred) or any(pred[r["id"]] not in r["context"] for r in rows):
        raise ValueError("Invalid extractive answers")
    dest = OUT / f"{tag}_test.jsonl"
    with dest.open("w") as handle:
        for row in rows:
            i = row["id"]
            handle.write(json.dumps({"id": i, "pred": pred[i]}, ensure_ascii=False) + "\n")
    print(dest.name, len(rows), "rows,", sum(not t for t in pred.values()), "empty")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", action="store_true", help="Also export the refit single epoch")
    args = parser.parse_args()
    metrics = json.loads((HERE / "metrics.json").read_text())
    readers = INDO + ["zero", "large", "cached"]
    if metrics["readers"] != readers:
        raise ValueError("Unexpected reader list")
    val = load_jsonl(DATA / "official_val.jsonl")
    test = load_jsonl(ROOT.parent / "test.jsonl")
    if len(test) != 1935 or {r["id"] for r in val} & {r["id"] for r in test}:
        raise ValueError("Invalid split")
    SOURCES["cached"] = OUT / "cached"
    raw = SUB / "official_test/aldo/raw"
    raw.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "preds_average_test.jsonl", raw / "cached.jsonl")
    for key in (["average", "single"] if args.single else ["average"]):
        detail = metrics["calibration"][key]["refit"]
        name = detail["key"]
        if key == "average":
            texts, _, _ = load_view("cached", "test", test)
        else:
            texts = None
        preds = load_preds(OUT / f"preds_{name}_test.jsonl")
        if len(preds) != len(test):
            raise ValueError("Invalid prediction count")
        pred = {}
        for j, row in enumerate(test):
            item = preds[row["id"]]
            text = item["pred"]
            if texts is not None:
                text = texts[j]
            if not np.isfinite(item["na_prob"]):
                raise ValueError("Nonfinite margin")
            pred[row["id"]] = text if (item["na_prob"] <= detail["threshold"]
                                       and course.normalize_answer(text)) else ""
        write(test, pred, "cached_" + key)
    # The five held-out folds now serve as inner folds for selection on all validation.
    methods = ("verifier", "support_gate")
    method = max(methods, key=lambda k: metrics["scores"][k]["released"]["token_f1"])
    print("Refit selector", method)
    scorers = ["zero", "large"]
    spans, x = inputs(val, "official_val", readers, scorers)
    candidates, u = inputs(test, "test", readers, scorers)
    pred = decode(val, spans, x, rewards(val, spans), test, candidates, u, method)
    write(test, pred, "cached_nested")


if __name__ == "__main__":
    main()
