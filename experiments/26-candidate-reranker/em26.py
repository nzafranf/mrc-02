"""Exploratory exact match diagnostics on the already held-out outputs of 23 and 26."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from stage26 import HERE, OUT, VAL, course, N, source
from assess23 import passage, rows, verify, design
from assess_duel import load_duel


def contains(outer, inner):
    return bool(inner) and f" {inner} " in f" {outer} "


def changes(old, votes, finalists):
    """Compare fixed consensus rules. This function has no reference labels."""
    variants = dict.fromkeys(("majority","unanimous","new_option","new_unanimous"), old)
    if not N(old):
        return variants
    key, count = Counter(map(N,votes)).most_common(1)[0]
    if count < 2 or not key or key == N(old):
        return variants
    if not (contains(N(old),key) or contains(key,N(old))):
        return variants
    new = next(t for t in votes if N(t)==key)
    variants["majority"] = new
    if count == len(votes):
        variants["unanimous"] = new
    if key not in set(map(N,finalists)):
        variants["new_option"] = new
        if count == len(votes):
            variants["new_unanimous"] = new
    return variants


def category(gold, text):
    if not gold:
        return "correct" if not N(text) else "should_abstain"
    if not N(text):
        return "missed_answer"
    if any(N(text)==N(t) for t in gold):
        return "correct"
    if any(contains(N(text),N(t)) for t in gold):
        return "too_long"
    if any(contains(N(t),N(text)) for t in gold):
        return "too_short"
    if any(course.pair_scores(t,text)[1] for t in gold):
        return "partial"
    return "disjoint"


def evaluate(gold, ids, ref, pred, inverse):
    scores = course.score_rows(gold,pred)
    report = {k:round(100*scores[k],4) for k in ("exact_match","token_f1","score")}
    # Use the organizer's handling of aliases and blanks on each question.
    diffs = []
    for i in ids:
        a,b = [course.score_rows({i:gold[i]}, {i:m[i]}) for m in (pred,ref)]
        diffs.append([a[k]-b[k] for k in ("exact_match","score")])
    diffs = np.array(diffs)
    report.update(changed=sum(pred[i]!=ref[i] for i in ids),
                  em_wins=int(sum(diffs[:,0]>0)), em_losses=int(sum(diffs[:,0]<0)))
    sizes = np.bincount(inverse)
    totals = np.stack([np.bincount(inverse,weights=d) for d in diffs.T],axis=1)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(100):
        idx = rng.integers(len(sizes),size=(100,len(sizes)))
        draws.append(100*totals[idx].sum(1)/sizes[idx].sum(1)[:,None])
    ci = np.percentile(np.concatenate(draws),[2.5,97.5],axis=0).round(4)
    report.update(em_delta_ci95=ci[:,0].tolist(),score_delta_ci95=ci[:,1].tolist())
    return report


def main():
    split = rows(VAL)
    ids = [r["id"] for r in split]
    folder = OUT/"v1"
    h = sha256((HERE/"build/data/packets.json").read_bytes()).hexdigest()
    manifest = json.loads((OUT/f"{h}.json").read_text())
    opts = {m["id"]:m["options"] for m in manifest}
    folds = {m["id"]:m["fold"] for m in manifest}
    def answers(path):
        records = rows(path)
        data = {r["id"]:r["pred"] for r in records}
        verify(data,folds,records)
        if set(data)!=set(ids):
            raise ValueError("Incomplete answers")
        return data
    old = answers(HERE.parent/"23-evidence-review/out/duel_blend_oof.jsonl")
    candidates = [answers(folder/f"{k}_oof.jsonl") for k in ("pair","utility","linear")]
    inputs = source()
    base,alt,*_ = design(split,inputs,load_duel(inputs,"verified10"))
    out = {}
    for r in split:
        i=r["id"]
        finalists = (base[i]["pred_argmax"],alt[i][0])
        if old[i] not in finalists:
            raise ValueError("Unexpected reference source")
        for k,new in changes(old[i],[p[i] for p in candidates],finalists).items():
            if new not in r["context"] or bool(new)!=bool(old[i]):
                raise ValueError("Invalid boundary edit")
            out.setdefault(k,{})[i]=new
    gold = course.read_reference(VAL)
    counts, recoverable = Counter(), Counter()
    for i in ids:
        kind = category(gold[i],old[i])
        counts[kind]+=1
        if kind!="correct" and any(category(gold[i],t)=="correct" for t in opts[i]):
            recoverable[kind]+=1
    _,inverse = np.unique([passage(r) for r in split],return_inverse=True)
    report = dict(baseline=counts,recoverable=recoverable,variants={})
    for k,pred in out.items():
        report["variants"][k]=evaluate(gold,ids,old,pred,inverse)
        with (folder/f"{k}_oof.jsonl").open("w") as f:
            for i in ids:
                print(json.dumps(dict(id=i,pred=pred[i],fold=folds[i]),ensure_ascii=False),file=f)
    data = json.dumps(report,indent=2,allow_nan=False)
    print(data)
    (folder/"em.json").write_text(data+"\n")


if __name__=="__main__":
    main()
