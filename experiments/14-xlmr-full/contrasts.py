"""Report controlled contrasts and a length diagnostic from already held-out answers."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "16-cached-xlmr"))
from assess import DATA, load_jsonl, load_preds, course, paired, diagnostics


def summarize(rows, gold, predictions, pairs):
    result = {"paired": {}, "by_system": {}}
    for new, ref in pairs:
        result["paired"][f"{new}_minus_{ref}"] = paired(rows, predictions[new], predictions[ref])
    for key, pred in predictions.items():
        if set(pred) != set(gold):
            raise ValueError("Incomplete predictions")
        entry = {"errors": diagnostics(rows, pred)}
        for long in [True, False]:
            ids = [r["id"] for r in rows if (len(r["question"]) >= 60) == long]
            entry["long" if long else "short"] = course.score_rows(
                {i: gold[i] for i in ids}, {i: pred[i] for i in ids})
        result["by_system"][key] = entry
    return result


if __name__ == "__main__":
    rows = load_jsonl(DATA / "official_val.jsonl")
    gold = course.read_reference(DATA / "official_val.jsonl")
    keys = ["general_single", "general_average", "squad_single", "squad_average", "average_fusion"]
    pred = {k: {i: p["pred"] for i, p in load_preds(HERE / f"out/{k}_oof.jsonl").items()}
            for k in keys}
    pairs = [("squad_average", ref) for ref in keys if ref != "squad_average"]
    report = summarize(rows, gold, pred, pairs)
    (HERE / "contrasts.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
