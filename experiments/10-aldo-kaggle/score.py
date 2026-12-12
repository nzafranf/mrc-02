"""Apply course scoring locally, enforcing the declared validation sample and dev thresholds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT / "experiments/global")]
import scoring_script as scorer
from mrc.eval_order import load_order
from mrc.evaluate import load_jsonl
from mrc.make_submission import decide

VAL = ROOT / "data/processed/official_val.jsonl"
ROWS = {r["id"]: r for r in load_jsonl(VAL)}
GOLD = scorer.read_reference(VAL)
JOBS = {"bidaf": ["base", "style", "attention"], "sea": ["seallms", "sealion"], "xlmr": ["xlmr"]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(baseline, variant):
    """Cluster bootstrap point differences in mean (EM + F1)/2 by shared passage."""
    def score(i, pred):
        pairs = [scorer.pair_scores(pred[i], a) for a in GOLD[i] or [""]]
        return sum(map(max, zip(*pairs))) / 2

    clusters = {}
    for i in baseline:
        group = clusters.setdefault(ROWS[i]["context"], [])
        group.append(score(i, variant) - score(i, baseline))
    totals = np.array([sum(g) for g in clusters.values()])
    counts = np.array([len(g) for g in clusters.values()])
    rng = np.random.default_rng(42)
    sample = rng.integers(0, len(counts), size=(5000, len(counts)))
    delta = totals[sample].sum(1) / counts[sample].sum(1)
    return dict(delta=totals.sum() / counts.sum(), ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
                changed=sum(baseline[i] != variant[i] for i in baseline))


def evaluate(job):
    sample = load_order("official_val")[:1000] if job == "sea" else list(GOLD)
    rows = [ROWS[i] for i in sample]
    gold = {i: GOLD[i] for i in sample}
    dst = HERE / "runs" / job
    dst.mkdir(exist_ok=True, parents=True)
    record = dict(scorer_sha256=sha(scorer.__file__), validation_sha256=sha(VAL), n=len(rows), models={})
    predictions = {}
    for variant in JOBS[job]:
        folder = HERE / "out" / (variant if job == "sea" else job)
        if job == "bidaf":
            folder = folder / variant
        raw_path = folder / "preds_official_val.jsonl"
        raw = load_jsonl(raw_path)
        if [r["id"] for r in raw] != sample:
            raise ValueError(f"{variant}: wrong sample or order")
        cfg = json.loads((folder / "config.json").read_text())
        result = dict(config=cfg, predictions_sha256=sha(raw_path))
        thr = None
        if job == "sea":
            result["generation"] = dict(Counter(r["status"] for r in raw))
        else:
            metrics = json.loads((folder / "metrics_dev.json").read_text())
            thr = metrics["best_na_threshold"]
            result["dev"] = metrics
            if job == "bidaf":
                result["history"] = json.loads((folder / "history.json").read_text())
        preds = dict(decide(rows, {r["id"]: r for r in raw}, thr, literal=True))
        predictions[variant] = preds
        result["official_validation"] = scorer.score_rows(gold, preds)
        result["empty"] = sum(not p for p in preds.values())
        if variant == "style":
            # Re-run the trained network with the two explicit inputs zeroed.
            from bidaf_control import disable_style
            muted = disable_style(folder, rows, thr)
            result["muted"] = scorer.score_rows(gold, muted)
            result["effect_of_enabling_style"] = compare(muted, preds)
        if variant != JOBS[job][0]:
            result["vs_" + JOBS[job][0]] = compare(predictions[JOBS[job][0]], preds)
        record["models"][variant] = result
        print(variant, result["official_validation"], result.get("generation", {}))
    (dst / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=JOBS)
    evaluate(parser.parse_args().job)
