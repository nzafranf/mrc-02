"""Diagnostic only. Never consumed by the selector or the Kaggle worker."""
from collections import defaultdict
import json

from assess23 import N, PREV22, ROOT, fill, packets, rows, source, value


def diagnose():
    inputs = source()
    data, first, base, sparse, dense, seeds = inputs
    queries, ids = packets(inputs)
    reviewed = {i:p["choices"] for (name,i),p in zip(ids,queries,strict=True) if name.startswith("val_")}
    predictions = {r["id"]:r["pred"] for r in rows(PREV22 / "out/fill_oof.jsonl")}
    stats = defaultdict(list)
    overlap = 0
    for name in ("val_tune", "val_report"):
        for row in data[name]:
            i = row["id"]
            text = predictions[i]
            raw, q = base[i], first[name][i]
            a, b = sparse[name].get(i,q), dense[name].get(i,q)
            g = fill(a,b)
            x = raw["pred_argmax"]
            y = g[0] if g[1] != "invalid" else x
            kind = ("unreviewed" if i not in reviewed else "answerability" if bool(x)!=bool(y)
                    else "agreement" if N(x)==N(y) else "two_spans")
            all_spans = {q[0], x, a[0], b[0], raw["pred"], "", *(m[i]["pred"] for m in seeds)}
            assert text in all_spans
            score = value(row,text)
            overlap += int(0 < score < 1)
            stats[kind].append((score, max(value(row,t) for t in (x,y)),
                                max(value(row,t) for t in reviewed.get(i,[text])),
                                max(value(row,t) for t in all_spans)))
    stats["total"] = sum(stats.values(),[])
    assert len(stats["total"])==len(rows(ROOT/"data/processed/official_val.jsonl"))==2003
    result = {"partial_overlap":overlap}
    for k, block in stats.items():
        result[k] = dict(n=len(block), **{name:round(100*sum(v)/len(v),4) for name,v in
                         zip(["reference","binary_oracle","choice_oracle","all_oracle"],zip(*block))})
    return result


if __name__ == "__main__":
    print(json.dumps(diagnose(),indent=2))
