"""Assess the incremental value of reviewing agreements without candidate hints."""
from contextlib import redirect_stdout
from io import StringIO
import json

from bundle import PREV, DIGEST, BLIND_DIGEST
from compare import (OUT, ROOT, GroupKFold, course, design, fit, load_results, metrics,
                     passage, predict, prepare_review, route, rows, wins)


def safe_score(name, split, outputs, groups=None):
    ref = outputs["review"]
    return {method: {**metrics(name, split, p, ref if method != "review" else None, groups),
                     **wins(split, p, ref)} for method, p in outputs.items()}


def combined(train, held, base, review, blind, extended, candidates):
    scores = predict(train, held, base, review, blind, candidates)
    with redirect_stdout(StringIO()):
        model = fit(train, base, extended)
    return {"review": scores["qwen"], "blind": scores["gemma"], "pair": scores["pair"],
            "extended": {r["id"]: route(model, r, base[r["id"]], extended[r["id"]]) for r in held}}


def main():
    data, subset, first, base = prepare_review()
    g1 = load_results(PREV / "build/review", OUT / f"v1/{DIGEST}.jsonl", subset)
    g2 = load_results(PREV / "build/validation", OUT / f"v2/{BLIND_DIGEST}.jsonl", data)
    split = rows(ROOT / "data/processed/official_val.jsonl")
    groups = {r["id"]: passage(r) for r in split}
    review, blind, extended, disagreements = {}, {}, {}, set()
    for k in ("val_tune", "val_report"):
        review.update({**first[k], **g1[k]})
        blind.update(g2[k])
        extended.update({**g2[k], **g1[k]})
        disagreements.update(g1[k])
    if set(groups) != set(blind) or len(disagreements) != 592:
        raise ValueError("Unexpected evaluation coverage")
    candidates = design(split, base, review, blind)
    oof = {key: {} for key in ("review", "blind", "extended", "pair")}
    fold_ids, deltas = {}, []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(split, groups=list(groups.values()))):
        train, held = [split[i] for i in tr], [split[i] for i in te]
        pred = combined(train, held, base, review, blind, extended, candidates)
        for method in oof:
            if set(oof[method]) & set(pred[method]):
                raise ValueError("Repeated evaluation")
            oof[method].update(pred[method])
        fold_ids.update({r["id"]: fold for r in held})
        gold = {r["id"]: [a["text"] for a in r["answers"]] for r in held}
        prev = course.score_rows(gold, pred["review"])["score"]
        deltas.append({k: round(100*(course.score_rows(gold, v)["score"] - prev), 4)
                       for k, v in pred.items() if k != "review"})
    expected = rows(OUT / "gemma_oof.jsonl")
    if (oof["review"] != {r["id"]: r["pred"] for r in expected}
            or fold_ids != {r["id"]: r["fold"] for r in expected}):
        raise ValueError("Experiment 21 v1 baseline mismatch")
    report = dict(official_val=safe_score("official_val", split, oof, groups),
                  gain_per_fold=deltas,
                  invalid={k: sum(v[1] == "invalid" for v in p.values()) for k, p in g2.items()})
    for key, match in (("disagreements", True), ("agreements", False)):
        block = [r for r in split if (r["id"] in disagreements) == match]
        gold = {r["id"]: [a["text"] for a in r["answers"]] for r in block}
        report[key] = {"n": len(block)}
        for method, p in oof.items():
            adjusted = {i: p[i] for i in gold}
            contrast = {i: oof["review"][i] for i in gold}
            report[key][method] = dict(score=round(100*course.score_rows(gold, adjusted)["score"], 4),
                                       **wins(block, adjusted, contrast))
    held = data["val_report"]
    report["val_report"] = safe_score("val_report", held,
        combined(data["val_tune"], held, base, review, blind, extended, candidates))
    for name in ("shift_dev_tune", "shift_dev_report"):
        alternatives = {}
        for label, results in (("review", g1), ("blind", g2)):
            alternatives[label] = {i: (t if status != "invalid" else first[name][i][0])
                                   for i, (t, status) in results[name].items()}
        report[name] = safe_score(name, data[name], alternatives)
    for method, p in oof.items():
        with (OUT / f"v2_{method}_oof.jsonl").open("w") as f:
            for i in groups:
                print(json.dumps(dict(id=i, pred=p[i], fold=fold_ids[i]), ensure_ascii=False), file=f)
    payload = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "blind_scores.json").write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    main()
