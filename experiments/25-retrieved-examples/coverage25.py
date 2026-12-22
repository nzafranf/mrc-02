"""Post-evaluation upper bounds. Never feed these results into the selector."""
import json
import sys

from assess25 import OUT, PREV, VAL, N, generated, rows, source, value


def diagnose(version):
    split = rows(VAL)
    fresh, _ = generated(split, version)
    _, first, base, sparse, dense, seeds = source()
    channels = [{**v["val_tune"], **v["val_report"]} for v in (first, sparse, dense)]
    prev = {r["id"]:r["pred"] for r in rows(PREV/"out/duel_blend_oof.jsonl")}
    old, new, novel, help_old, help_best, exact_gain = 0., 0., 0, 0, 0, 0
    for row in split:
        i = row["id"]
        raw = base[i]
        candidates = {"", raw["pred_argmax"], raw["pred"], *(m[i]["pred"] for m in seeds)}
        candidates.update(m[i][0] for m in channels if i in m and m[i][1] != "invalid")
        if prev[i] not in candidates or any(t not in row["context"] for t in candidates):
            raise ValueError("Incomplete or ungrounded candidate pool")
        span, status = fresh[i]
        best = max(value(row, t) for t in candidates)
        score = value(row, span) if status != "invalid" else 0.
        old += best
        new += max(best, score)
        if N(span) not in {N(t) for t in candidates}:
            novel += 1
            help_old += int(score > value(row, prev[i]))
            help_best += int(score > best)
            exact_gain += int(score == 1 and best < 1)
    n = len(split)
    result = dict(n=n, distinct_from_all=novel, better_than_previous=help_old,
                  better_than_all=help_best, new_exact_matches=exact_gain,
                  prior_oracle=round(100*old/n,4), expanded_oracle=round(100*new/n,4))
    if result["prior_oracle"] != json.loads((PREV/"ceiling.json").read_text())["total"]["all_oracle"]:
        raise ValueError("Experiment 23 candidate coverage changed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    diagnose(sys.argv[1])
