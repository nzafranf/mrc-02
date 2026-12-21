"""Secondary diagnostics for the prespecified logit mean. Validation only."""
import json

from compare_seeds import HERE, OUT, DATA, load_jsonl, load_preds, course
from contrasts import summarize


if __name__ == "__main__":
    path = DATA / "official_val.jsonl"
    rows, gold = load_jsonl(path), course.read_reference(path)
    names = ("seed42", "seed13", "seed87", "mean", "verifier", "without_style")
    pred = {k: {i: p["pred"] for i, p in load_preds(OUT / f"{k}_oof.jsonl").items()} for k in names}
    raw = load_preds(OUT / "mean_official_val_raw.jsonl")
    zero = {i: p["pred_argmax"] if course.normalize_answer(p["pred_argmax"]) else ""
            for i, p in raw.items()}
    pred["zero_margin"] = zero
    stats = summarize(rows, gold, pred, [("mean", k) for k in pred if k != "mean"])
    stats["zero_margin"] = course.score_rows(gold, zero)
    stats["changed_after_calibration"] = sum(zero[i] != pred["mean"][i] for i in gold)
    (HERE / "diagnostics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
