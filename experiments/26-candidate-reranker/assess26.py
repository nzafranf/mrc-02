"""Map private Kaggle rank scores to literal spans, with passage-paired intervals."""
import json
import sys
from hashlib import sha256

import numpy as np

from stage26 import HERE, OUT, VAL, N, rows, value, groups, passage
from assess23 import verify, metrics, wins
from rank import validate, SEEDS

METHODS = ["pair","utility","linear"] + [f"{k}{s}" for k in ("pair","utility") for s in SEEDS]


def unpack(samples, manifest, results, split):
    if not len(results)==len(manifest)==len(samples)==len(split):
        raise ValueError("Incomplete predictions")
    predictions = {k:{} for k in METHODS}
    for index,(sample,m,res,row) in enumerate(zip(samples,manifest,results,split,strict=True)):
        i,opts = m["id"],m["options"]
        if (res["index"]!=index or i!=row["id"] or i in predictions["pair"] or
                res["fold"]!=sample["fold"] or sample["fold"]!=m["fold"]):
            raise ValueError("Row or fold mismatch")
        if (len(set(map(N,opts)))!=len(opts) or "" not in opts or
                any(t not in row["context"] for t in opts) or len(opts)!=len(sample["x"])):
            raise ValueError("Invalid choices")
        scores = res["scores"]
        if set(scores)!=set(METHODS):
            raise ValueError("Incomplete methods")
        for k,z in scores.items():
            if np.shape(z)!=(len(opts),) or not np.isfinite(z).all():
                raise ValueError("Invalid scores")
            if k in ("pair","utility") and not np.allclose(z,np.mean([scores[k+str(s)] for s in SEEDS],axis=0)):
                raise ValueError("Inconsistent ensemble")
            predictions[k][i] = opts[int(np.argmax(z))]
    return predictions


def main(version):
    payload = (HERE/"build/data/packets.json").read_bytes()
    h = sha256(payload).hexdigest()
    samples = json.loads(payload)
    validate(samples)
    manifest = json.loads((OUT/f"{h}.json").read_text())
    folder = OUT/version
    results = json.loads((folder/f"{h}.json").read_text())
    split = rows(VAL)
    predictions = unpack(samples,manifest,results,split)
    folds = {m["id"]:m["fold"] for m in manifest}
    expected = {r["id"]:fold for fold,(_,te) in enumerate(groups(split,5)) for r in te}
    if folds!=expected:
        raise ValueError("Unexpected passage split")
    old = rows(HERE.parent/"23-evidence-review/out/duel_blend_oof.jsonl")
    ref = {r["id"]:r["pred"] for r in old}
    verify(ref,folds,old)
    cluster = {r["id"]:passage(r) for r in split}
    report = {"previous":metrics("official_val",split,ref)}
    if report["previous"]["score"]!=84.1766:
        raise ValueError("Wrong experiment 23 reference")
    for k,p in predictions.items():
        report[k] = {**metrics("official_val",split,p,ref,cluster), **wins(split,p,ref),
                     "blank":sum(not t for t in p.values())}
        with (folder/f"{k}_oof.jsonl").open("w") as f:
            for i in folds:
                print(json.dumps(dict(id=i,pred=p[i],fold=folds[i]),ensure_ascii=False),file=f)
    for name in ("pair","utility"):
        vals = [report[name+str(s)]["score"] for s in SEEDS]
        report[name]["seed_mean"] = round(float(np.mean(vals)),4)
        report[name]["seed_std"] = round(float(np.std(vals,ddof=1)),4)
    report["primary_delta_by_fold"] = [
        round(100*float(np.mean([value(r,predictions["pair"][r["id"]])-value(r,ref[r["id"]])
                                 for r in block])),4) for _,block in groups(split,5)]
    data = json.dumps(report,allow_nan=False,indent=2)
    (folder/"scores.json").write_text(data+"\n")
    print(data)


if __name__=="__main__":
    main(sys.argv[1])
