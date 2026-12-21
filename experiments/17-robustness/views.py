"""Construct label-preserving validation variants and summarize input distribution shifts."""
import csv
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
BASE = HERE.parent / "16-cached-xlmr/out"
SUB = HERE.parent / "global/submissions/official_test/aldo"
VAL = ROOT / "data/processed/official_val.jsonl"
TEST = ROOT.parent / "test.jsonl"
VIEWS = ["official_val", "normalized", "prefixed"]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def transform(q, view):
    if view in ("official_val", "test"):
        return q
    q = re.sub(r"\s+\?$", "?", q.strip())
    q = q[:1].upper() + q[1:]
    if view == "prefixed":
        q = "Berdasarkan informasi dalam teks, jawab pertanyaan berikut. " + q
    return q


def summarize(data):
    q = [row["question"] for row in data]
    return dict(n=len(data), median_question=np.median(list(map(len, q))),
                median_context=np.median([len(r["context"]) for r in data]),
                long=sum(len(t) >= 60 for t in q),
                lower_initial=sum(t[:1].islower() for t in q),
                space_before_mark=sum(t.endswith(" ?") for t in q))


def write_variants(val):
    OUT.mkdir(exist_ok=True)
    for view in VIEWS[1:]:
        with (OUT / f"{view}.jsonl").open("w") as f:
            for r in val:
                row = dict(id=r["id"], context=r["context"], question=transform(r["question"], view))
                print(json.dumps(row, ensure_ascii=False), file=f)


def main():
    OUT.mkdir(exist_ok=True)
    val = read(VAL)
    test = read(TEST)
    if any(set(r) != {"id", "question", "context"} for r in test):
        raise ValueError("Unexpected test data schema")
    report = {"train": summarize(read(ROOT / "data/raw/train.jsonl")),
              "official_val": summarize(val), "test": summarize(test), "empty_counts": {}}
    write_variants(val)
    for name in ("indobert_consensus", "indobert_xlmr_large_mbr", "cached_average", "cached_nested", "robust"):
        path = SUB / f"{name}.csv"
        if not path.exists():
            continue
        with path.open(newline="") as f:
            pred = {r["id"]: r["answer"] for r in csv.DictReader(f)}
        if list(pred) != [r["id"] for r in test]:
            raise ValueError("Unexpected predictions")
        report["empty_counts"][name] = dict(all=sum(not t for t in pred.values()),
            long=sum(not pred[r["id"]] for r in test if len(r["question"]) >= 60))
    print(report)
    (HERE / "distribution.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
