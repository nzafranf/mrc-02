"""Evaluate fixed readers and passage-grouped decisions on official validation."""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "23-evidence-review"
sys.path.insert(0, str(PREV))
from assess_duel import load_duel, compare
from assess23 import (source, load, design, N, ROOT, rows, GroupKFold, route, fit,
                      passage, metrics, wins, verify, value)
from factor import design_factor


def threshold(train, raw):
    levels, idx = np.unique([raw[r["id"]]["na_prob"] for r in train], return_inverse=True)
    gains = [value(r, raw[r["id"]]["pred"]) - value(r, "") for r in train]
    # Include the all-null policy. Equal margins must change together.
    j = np.argmax(np.r_[0, np.cumsum(np.bincount(idx, weights=gains))])
    return float(levels[j-1] if j else levels[0]-1)


def conservative(old, new, mean, options):
    if N(old) and N(new) and N(new) == N(mean) and N(old) != N(new):
        for choice in options:
            if N(choice) == N(new):
                return choice
    return old


def breakdown(split, pred, ref):
    """Separate new abstentions, new answers and edits of an existing span."""
    buckets = {}
    for r in split:
        i = r["id"]
        if pred[i] == ref[i]:
            continue
        key = "to_blank" if not pred[i] else "from_blank" if not ref[i] else "span_edit"
        buckets.setdefault(key, []).append(value(r, pred[i]) - value(r, ref[i]))
    return {k: dict(n=len(d), improved=sum(x > 0 for x in d), worse=sum(x < 0 for x in d),
                    points=round(100 * sum(d) / len(split), 4)) for k, d in buckets.items()}


def assess(smoke):
    out = HERE / "out"
    src = out / ("smoke" if smoke else "decoded")
    target = src if smoke else out
    split = rows(ROOT / "data/processed/official_val.jsonl")
    groups = {r["id"]: passage(r) for r in split}
    readers, preds, refs = {}, {}, {"risk":"seed42", "four":"three"}
    for key in ("seed42", "risk", "three", "four"):
        raw = rows(src / f"{key}.jsonl")
        reader = {r["id"]: r for r in raw}
        if len(raw) != len(groups) or set(reader) != set(groups):
            raise ValueError("Invalid reader coverage")
        readers[key] = reader
        preds[key] = {i:r["pred_argmax"] for i,r in reader.items()}
        preds[key+"_cal"] = {}
        refs[key+"_cal"] = refs[key]+"_cal" if key in refs else key
    inputs = source()
    full = load(inputs, "verified8")
    duel = load_duel(inputs, "verified10")
    state = design(split, inputs, duel)
    cases = design_factor(split, inputs, duel, state)
    alt = state[1]
    preds.update(blend={}, selector={}, conservative={})
    refs.update(selector="blend", conservative="blend")
    folds, cuts = {}, []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(split, groups=list(groups.values()))):
        train, held = [split[i] for i in tr], [split[i] for i in te]
        if set(map(passage, train)) & set(map(passage, held)):
            raise ValueError("Shared passage")
        old = compare(train, held, state, cases, duel, full)["blend"]
        preds["blend"].update(old)
        model = fit(train, readers["four"], alt)
        cut = {k:threshold(train, raw) for k,raw in readers.items()}
        cuts.append(cut)
        for row in held:
            i = row["id"]
            folds[i] = fold
            for k, raw in readers.items():
                p = raw[i]
                preds[k+"_cal"][i] = p["pred"] if p["na_prob"] <= cut[k] else ""
            preds["selector"][i] = route(model, row, readers["four"][i], alt[i])
            preds["conservative"][i] = conservative(old[i], preds["risk"][i], preds["four"][i],
                                                    duel[i][0] if i in duel else [])
    verify(preds["blend"], folds, rows(PREV / "out/duel_blend_oof.jsonl"))
    if smoke and any(preds["risk"+s] != preds["seed42"+s] for s in ("", "_cal")):
        raise ValueError("Identity control failed")
    scores = {}
    for key, pred in preds.items():
        ref = preds.get(refs.get(key))
        result = metrics("official_val", split, pred, ref, groups)
        if ref is not None:
            result.update(reference=refs[key], **wins(split, pred, ref))
        result["blank"] = sum(not x for x in pred.values())
        scores[key] = result
        print(key, result)
        with (target / f"{key}_oof.jsonl").open("w") as stream:
            for i in folds:
                print(json.dumps(dict(id=i, pred=pred[i], fold=folds[i]), ensure_ascii=False), file=stream)
    report = dict(questions=len(groups), passages=len(set(groups.values())), scores=scores, thresholds=cuts)
    report["reader_changes"] = breakdown(split, preds["risk"], preds["seed42"])
    (target / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    assess(sys.argv[1:] == ["smoke"])
