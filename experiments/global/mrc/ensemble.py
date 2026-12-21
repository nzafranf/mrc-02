"""Seed ensemble over top-k candidate character spans (introduced in 11, shared with 12).

Per seed and question: softmax over the null score and the top-k span scores. Probabilities of identical character
spans are averaged over seeds (a span missing from a seed's list counts 0). Answer = span with the highest average;
na_prob = average null probability minus that span's average probability (range -1 to 1).
"""
import math
from collections import defaultdict


def ensemble(per_seed: list[dict], keep: int = 0) -> dict:
    """per_seed: one {id: pred row with "null" and "nbest"} per seed. keep > 0 also returns the top `keep`
    candidates as cands=[{"text", "start", "end", "p"}] plus p_null and p_best."""
    out = {}
    for qid in per_seed[0]:
        prob, text, null = defaultdict(float), {}, 0.0
        for preds in per_seed:
            p = preds[qid]
            logits = [p["null"]] + [c["score"] for c in p["nbest"]]
            mx = max(logits)
            z = sum(math.exp(x - mx) for x in logits)
            null += math.exp(p["null"] - mx) / z / len(per_seed)
            for c in p["nbest"]:
                prob[(c["start"], c["end"])] += math.exp(c["score"] - mx) / z / len(per_seed)
                text[(c["start"], c["end"])] = c["text"]
        best = max(prob, key=prob.get) if prob else None
        row = {"id": qid, "pred": text[best] if best else "", "na_prob": null - (prob[best] if best else 0.0)}
        if keep:
            top = sorted(prob, key=prob.get, reverse=True)[:keep]
            row.update(p_null=null, p_best=prob[best] if best else 0.0,
                       cands=[{"text": text[s], "start": s[0], "end": s[1], "p": prob[s]} for s in top])
        out[qid] = row
    return out
