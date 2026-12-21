"""Replay the selected cascade with dense review limited to whole packets."""
import json

from assess22 import (DIGEST, EXP21, OUT, PREV, ROOT, GroupKFold, fill, fit, load_results,
                      passage, prepare_review, route, rows, verify)


def select_packets(manifest, sparse):
    """Keep question order and neighboring questions for the same prompt."""
    return [j for j, (name, ids) in enumerate(manifest)
            if any(not sparse[name][i][0] or sparse[name][i][1] == "invalid" for i in ids)]


def combine(first, sparse, dense):
    result = first.copy()
    for i, candidate in sparse.items():
        if not candidate[0] or candidate[1] == "invalid":
            result[i] = fill(candidate, dense[i])
        else:
            result[i] = candidate
    return result


def run(version="v1"):
    _, subset, first, base = prepare_review()
    folder = PREV / "build/review"
    s = load_results(folder, EXP21 / f"out/v1/{DIGEST}.jsonl", subset)
    d = load_results(folder, OUT / version / f"{DIGEST}.jsonl", subset)
    manifest = json.loads((PREV / f"out/{DIGEST}.json").read_text())
    selected = select_packets(manifest, s)
    limited = {name: {} for name in subset}
    for j in selected:
        name, ids = manifest[j]
        limited[name].update({i: d[name][i] for i in ids})
    review = {}
    for name in subset:
        partial = combine(first[name], s[name], limited[name])
        if partial != combine(first[name], s[name], d[name]):
            raise ValueError("Filtered cascade changed the proposals")
        if name.startswith("val_"):
            review.update(partial)
        print(name, "packets", sum(manifest[j][0] == name for j in selected),
              "questions", len(limited[name]), "recovered", sum(partial[i] != s[name][i] for i in s[name]))
    split = rows(ROOT / "data/processed/official_val.jsonl")
    groups = [passage(r) for r in split]
    preds, folds = {}, {}
    for fold, (tr, te) in enumerate(GroupKFold(5).split(split, groups=groups)):
        model = fit([split[j] for j in tr], base, review)
        for j in te:
            row = split[j]
            i = row["id"]
            preds[i] = route(model, row, base[i], review[i])
            folds[i] = fold
    verify(preds, folds, rows(OUT / "fill_oof.jsonl"))
    print("Matched", len(preds), "predictions with", len(selected), "of", len(manifest), "packets")


if __name__ == "__main__":
    run()
