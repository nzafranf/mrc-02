"""Report error groups and the limit of perfect five-proposal selection, on validation only."""
from collections import defaultdict
import json
import numpy as np

from features import HERE, DATA, READERS, course, load_jsonl, load_preds
from score_spans import INDO, load_view, rewards


def main():
    rows = load_jsonl(DATA / "official_val.jsonl")
    pred = load_preds(HERE.parent / "13-span-scoring/out/mbr_zero_large_official_val.jsonl")
    if set(pred) != {r["id"] for r in rows}:
        raise ValueError("Invalid reference IDs")
    spans = np.array([load_view(k, "official_val", rows)[0] for k in INDO + list(READERS)]).T
    credit = rewards(rows, spans)
    groups = defaultdict(list)
    for row, best in zip(rows, credit.max(axis=1), strict=True):
        text = pred[row["id"]]["pred"]
        gold = [a["text"] for a in row["answers"]] or [""]
        f = max(course.pair_scores(text, a)[1] for a in gold)
        name = ("full_credit" if f == 1 else "false_answer" if row["is_impossible"] else
                "false_blank" if not text else "partial" if f else "wrong_span")
        groups[name].append((1-f, max(0., best-f), best == 1))
    report = {}
    for name, values in groups.items():
        loss, gain, exact = np.sum(values, axis=0)
        report[name] = dict(n=len(values), lost_f1_points=100*loss/len(rows),
                            recoverable_f1_points=100*gain/len(rows), with_full_credit_option=int(exact))
    expected = json.loads((HERE.parent / "13-span-scoring/mbr_zero_large.json").read_text())["scores"]["token_f1"]
    assert abs(100 * (1-expected) - sum(v["lost_f1_points"] for v in report.values())) < 1e-8
    (HERE / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
