"""Post-hoc diagnosis of the frozen comparison. No new margin or training."""

import json

import numpy as np
from stage32 import OUT, N, course, edges, frozen_rows, scored, targets

# stage32 resolves the dependencies for the older analyses.
# isort: split
from em26 import contains


def direction(a, b):
    x, y = N(a), N(b)
    if not x:
        return "restore"
    if not y:
        return "abstain"
    if contains(y, x):
        return "longer"
    if contains(x, y):
        return "shorter"
    return "overlap" if course.pair_scores(a, b)[1] > 0 else "disjoint"


def stats(delta, n):
    z = np.array(delta, dtype=float).reshape(-1, 2)
    return {
        "n": len(z),
        "gains": int((z[:, 0] > 0).sum()),
        "losses": int((z[:, 0] < 0).sum()),
        "f1_gains": int((z[:, 1] > 0).sum()),
        "f1_losses": int((z[:, 1] < 0).sum()),
        "points": round(50 * float(z.sum()) / n, 5),
    }


def summarize(split, old, new):
    gold = targets(split)
    buckets = {}
    total = []
    for i, aliases in gold.items():
        a, b = old[i], new[i]
        if N(a) == N(b):
            continue
        pair = [course.score_rows({i: aliases}, {i: t}) for t in (a, b)]
        delta = [pair[1][k] - pair[0][k] for k in ("exact_match", "token_f1")]
        buckets.setdefault(direction(a, b), []).append(delta)
        total.append(delta)
    return {
        "all": stats(total, len(gold)),
        **{k: stats(d, len(gold)) for k, d in buckets.items()},
    }


def evaluate(folder):
    rows = edges.rows(edges.VAL)
    orig = frozen_rows(rows)
    gold = course.read_reference(edges.VAL)
    assert targets(rows) == gold
    metrics = json.loads((folder / "metrics32.json").read_text())["metrics"]
    result = {}
    for name, mode in metrics.items():
        records = {
            key: edges.rows(folder / f"{key}_{name}.jsonl") for key in mode["mean"]
        }
        arms = {key: {r["id"]: r["pred"] for r in seq} for key, seq in records.items()}
        old = arms["baseline"]
        split = [r for r in rows if r["id"] in old]
        assert all(
            set(pred) == set(old) and len(records[k]) == len(old)
            for k, pred in arms.items()
        )
        assert len(split) == (2003 if name == "oof" else 1012)
        if name == "oof":
            assert {r["id"]: (r["fold"], r["old"]) for r in orig} == {
                r["id"]: (r["fold"], r["pred"]) for r in records["baseline"]
            }
        obj = {"joint_free_vs_baseline": scored(split, old, arms["joint_free"])}
        for a, b in (("multi_stage", "stage_margin"), ("multi_task", "joint_margin")):
            raw, kept = arms[a], arms[b]
            assert all(kept[i] in (old[i], raw[i]) for i in old)
            rejected = {i: raw[i] if kept[i] == old[i] else old[i] for i in old}
            detailed = {
                "unfiltered": summarize(split, old, raw),
                "accepted": summarize(split, old, kept),
                "rejected": summarize(split, old, rejected),
                "margin_vs_unfiltered": scored(split, raw, kept),
            }
            for label, key in (("accepted", b), ("unfiltered", a)):
                r = detailed[label]["all"]
                v = mode["mean"][key]
                assert (r["n"], r["gains"], r["losses"]) == (
                    v["changed"],
                    v["wins"],
                    v["losses"],
                )
            obj[b] = detailed
        if name == "oof":
            fold = {r["id"]: r["fold"] for r in records["baseline"]}
            per_fold = []
            for f in range(5):
                sub = {i: g for i, g in gold.items() if fold[i] == f}
                base = course.score_rows(sub, old)["score"]
                per_fold.append(
                    {
                        k: round(100 * (course.score_rows(sub, v)["score"] - base), 4)
                        for k, v in arms.items()
                    }
                )
            obj["fold_deltas"] = per_fold
        result[name] = obj
    return result


if __name__ == "__main__":
    directory = OUT / "v1"
    diagnostics = evaluate(directory)
    (directory / "breakdown32.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(diagnostics["oof"]["stage_margin"], indent=2))
