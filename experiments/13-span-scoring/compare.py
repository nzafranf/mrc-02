"""Use both scorers on the exact same frozen validation predictions. Never tune on validation."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "11-f1-verifier"))
from verify_f1 import DATA, course, load_jsonl, load_preds
from mrc.evaluate import per_example_scores, aggregate
from transfer_eval import select_threshold


def compare(rows, gold, pred, threshold):
    if set(pred) != set(gold):
        raise ValueError("Incorrect validation ID set")
    values = per_example_scores(rows, pred, threshold)
    texts = {i: row["pred"] for i, row in values.items()}
    if any(texts[r["id"]] not in r["context"] for r in rows):
        raise ValueError("Nonliteral span")
    return dict(threshold=threshold, repository_percent=aggregate(values),
                released_fraction=course.score_rows(gold, texts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", choices=["zero", "large", "transfer", "xlmr", "mmbert", "adapt"])
    parser.add_argument("--selected", type=Path, help="Selected official_val answers after applying the gate")
    cfg = parser.parse_args()
    if cfg.reader and cfg.selected:
        parser.error("Choose a reader or a frozen prediction file")
    old = HERE.parent / "08-plm-encoder-screen/runs/xlmr_large/seed13/metrics_official_val.json"
    old_result = json.loads(old.read_text())["at_best_threshold"]
    gold_path = DATA / "official_val.jsonl"
    rows = load_jsonl(gold_path)
    threshold = None
    if cfg.reader:
        from fusion import SOURCES
        folder = SOURCES[cfg.reader]
        threshold = select_threshold(load_jsonl(DATA / "dev.jsonl"), load_preds(folder / "preds_dev.jsonl"))
        source = folder / "preds_official_val.jsonl"
        name = cfg.reader
    else:
        source = cfg.selected or HERE.parent / "12-answerability-probe/out/rank_official_val.jsonl"
        if not source.name.endswith("_official_val.jsonl"):
            parser.error("Expected frozen validation predictions")
        name = source.name.removesuffix("_official_val.jsonl")
    result = compare(rows, course.read_reference(gold_path), load_preds(source), threshold)
    current = result["repository_percent"]
    if (current["n"], current["HasAns_n"]) != (old_result["n"], old_result["HasAns_n"]):
        raise ValueError("Historical and current validation subgroup sizes differ")
    contributions = {group: (current[key] - old_result[key]) * current[group + "_n"] / current["n"]
                     for group, key in [("HasAns", "HasAns_f1"), ("NoAns", "NoAns_acc")]}
    if abs(sum(contributions.values()) - (current["f1"] - old_result["f1"])) > 1e-8:
        raise ValueError("Invalid subgroup decomposition")
    result.update(delta_repository_f1_by_group=contributions,
                  historical_08_repository_f1=old_result["f1"],
                  delta_repository_f1=result["repository_percent"]["f1"] - old_result["f1"],
                  note="08 used the whole train file and picked its epoch and threshold on validation.")
    print(name, result["repository_percent"]["f1"], result["released_fraction"]["token_f1"] * 100,
          result["delta_repository_f1"])
    (HERE / f"comparison_{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
