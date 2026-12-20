"""Choose between two Qwen passes using tune splits, then measure on report."""
from pathlib import Path
import json
import sys

from boundaries import shorten
from evaluate import baseline, course, load_results, metrics, HERE, value
from review import prepare_review


def cautious(raw, first, second):
    """Override only uncertain answerability when both grounded passes agree."""
    r = raw["pred_argmax"]
    a, b = first[0], second[0]
    if (abs(raw["na_prob"]) >= 6 or "invalid" in (first[1], second[1])
            or bool(a) != bool(b) or bool(b) == bool(r)):
        return r
    return b


def paraphrase(question, first, second):
    a = first[0]
    b = second[0] if second[1] != "invalid" else a
    # Protect valid non-empty answers from a second pass that merely abstains.
    return {"first": a, "review": b, "recover": b or a,
            "fill": a or b, "short_review": shorten(question, b)}


def wins(rows, pred, ref):
    diffs = [value(r, pred[r["id"]]) - value(r, ref[r["id"]]) for r in rows]
    return dict(improved=sum(d > 0 for d in diffs), worse=sum(d < 0 for d in diffs),
                changed=sum(pred[k] != ref[k] for k in ref))


def main(path):
    data, subset, first, base = prepare_review()
    second = load_results(HERE / "build/review", Path(path), subset)
    choices = {}
    report = {}
    for name in ("shift_dev_tune", "shift_dev_report"):
        split = data[name]
        for row in split:
            i = row["id"]
            for key, ans in paraphrase(row["question"], first[name][i], second[name][i]).items():
                choices.setdefault(key, {})[i] = ans
        by_id = {key: {r["id"]: v[r["id"]] for r in split} for key, v in choices.items()}
        if name == "shift_dev_tune":
            tune = {k: metrics(name, split, v)["score"] for k, v in by_id.items()}
            winner = max(tune, key=tune.get)
            report.update(tune=tune, selected=winner)
        else:
            pred, ref = by_id[winner], by_id["first"]
            gemma = baseline(name, split, base)
            trimmed = {r["id"]: shorten(r["question"], gemma[r["id"]]) for r in split}
            report.update(paraphrase_vs_first=metrics(name, split, pred, ref),
                          paraphrase_vs_trimmed_gemma=metrics(name, split, pred, trimmed),
                          changes=wins(split, pred, ref))
    for name in ("val_tune", "val_report"):
        split = data[name]
        ref = baseline(name, split, base)
        pred = {i: cautious(base[i], a, second[name].get(i, a)) for i, a in first[name].items()}
        report[name] = {**metrics(name, split, pred, ref), **wins(split, pred, ref)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
