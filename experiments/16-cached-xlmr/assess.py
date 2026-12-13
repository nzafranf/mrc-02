"""Compare readers and ensembles using grouped held-out calibration on official validation."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path[:0] = [str(HERE.parent / k) for k in ("14-xlmr-full", "13-span-scoring")]
from evaluate import select, per_example_scores, aggregate
from score_spans import (DATA, INDO, SOURCES, inputs, answers, decide, rewards, course, load_jsonl,
                         paired, load_preds, diagnostics)
from mrc.evaluate import best_na_threshold

REFERENCE = HERE.parent / "13-span-scoring/out/mbr_zero_large_official_val.jsonl"


def groups_for(rows):
    return np.array([re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", r["context"].lower())).strip()[:120]
                     for r in rows])


def predict(x, spans, credit, train, hold):
    preds = decide({k: v[train] for k, v in x.items()}, spans[train], credit[train],
                   {k: v[hold] for k, v in x.items()}, spans[hold])
    return {key: preds[key] for key in ("verifier", "support_gate")}


def ensembles(rows, folds, groups, readers):
    """Nested grouped selection of the verifier or the verifier plus ranker."""
    spans, x = inputs(rows, "official_val", readers, ["zero", "large"])
    credit = rewards(rows, spans)
    picks = {k: np.zeros(len(rows), dtype=int) for k in ("verifier", "support_gate", "nested")}
    choices = []
    for tr, hold in folds:
        if set(groups[tr]) & set(groups[hold]):
            raise ValueError("Fold leakage")
        inner = {k: [] for k in ("verifier", "support_gate")}
        for a, b in GroupKFold(4).split(spans[tr], groups=groups[tr]):
            p = predict(x, spans, credit, tr[a], tr[b])
            for k, pred in p.items():
                inner[k].extend(credit[tr[b], pred])
        selected = max(inner, key=lambda k: np.mean(inner[k]))
        choices.append(selected)
        p = predict(x, spans, credit, tr, hold)
        for k in p:
            picks[k][hold] = p[k]
        picks["nested"][hold] = p[selected]
    return ({k: answers(rows, spans, idx) for k, idx in picks.items()},
            {"inner_choices": choices, "upper_bound": credit.max(axis=1).mean()})


def statistics(rows, gold, pred, ref):
    if set(pred) != set(gold) or any(pred[r["id"]] not in r["context"] for r in rows):
        raise ValueError("Missing IDs or ungrounded span")
    old = aggregate(per_example_scores(rows, {i: dict(pred=t) for i, t in pred.items()}))
    return dict(released=course.score_rows(gold, pred), repository_percent=old,
                vs_13=paired(rows, pred, ref), errors=diagnostics(rows, pred))


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="dry-run using only preexisting readers")
    parser.add_argument("--historical", action="store_true", help="also reproduce the 08 evaluation procedure")
    parser.add_argument("--run-dir", type=Path, default=OUT, help="Directory containing a single complete run")
    a = parser.parse_args()
    OUT = a.run_dir.resolve()
    if a.check_only and a.historical:
        parser.error("No historical score for a dry-run")
    path = DATA / "official_val.jsonl"
    rows = load_jsonl(path)
    gold = course.read_reference(path)
    groups = groups_for(rows)
    folds = list(GroupKFold(5).split(rows, groups=groups))
    frozen = SOURCES["large"] / "preds_official_val.jsonl"
    files = {"frozen": {"initial": frozen}}
    readers = INDO + ["zero", "large"]
    if not a.check_only:
        cfg = json.loads((OUT / "config.json").read_text())
        if (cfg["epochs"], cfg["average_from"], cfg["train"]["rows"], cfg["top_blocks"]) != (5, 2, 8042, 6):
            raise ValueError("Unexpected training protocol")
        files.update(single={f"epoch{i}": OUT / f"preds_epoch{i}.jsonl" for i in range(1, 6)},
                     average={"average": OUT / "preds_average.jsonl"})
        # Use a fixed weight average in the ensemble, never an epoch chosen on all validation labels.
        folder = OUT / "cached"
        folder.mkdir(exist_ok=True)
        (folder / "preds_official_val.jsonl").write_bytes(files["average"]["average"].read_bytes())
        SOURCES["cached"] = folder
        readers.append("cached")
    outputs, details = {}, {}
    for key, candidates in files.items():
        outputs[key], details[key] = select(rows, gold, candidates, folds)
    extra, stats = ensembles(rows, folds, groups, readers)
    outputs.update(extra)
    reference = {i: p["pred"] for i, p in load_preds(REFERENCE).items()}
    report = dict(device=cfg["device"] if not a.check_only else None, readers=readers, n=len(rows), n_groups=len(set(groups)),
                  calibration=details, ensemble=stats, scores={})
    for name, pred in outputs.items():
        m = statistics(rows, gold, pred, reference)
        report["scores"][name] = m
        print(name, "released F1", round(m["released"]["token_f1"]*100, 3),
              "repository F1", round(m["repository_percent"]["f1"], 3), flush=True)
        if not a.check_only:
            with (OUT / f"{name}_oof.jsonl").open("w") as f:
                for i in gold:
                    f.write(json.dumps(dict(id=i, pred=pred[i]), ensure_ascii=False) + "\n")
    if a.check_only:
        print("Grouped evaluation smoke check passed. No scores written.")
        return
    controls, control_stats = ensembles(rows, folds, groups, readers[:-1])
    report["without_cached"] = dict(ensemble=control_stats,
                                    scores=statistics(rows, gold, controls["nested"], reference))
    report["vs_without_cached"] = paired(rows, outputs["nested"], controls["nested"])
    report["vs_frozen"] = paired(rows, outputs["average"], outputs["frozen"])
    report["vs_average"] = paired(rows, outputs["nested"], outputs["average"])
    if a.historical:
        scores = {}
        for key, path in files["single"].items():
            data = load_preds(path)
            threshold, f1 = best_na_threshold(rows, data)
            scores[key] = dict(threshold=threshold, f1=f1)
        best = max(scores, key=lambda k: scores[k]["f1"])
        report["historical_in_sample"] = dict(selected=best, epochs=scores)
        print("08 protocol on validation", best, scores[best], flush=True)
    (HERE / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
