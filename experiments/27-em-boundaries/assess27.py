"""Keep experiment 23's abstentions and evaluate only grounded nested edits."""
from hashlib import sha256
import json
import sys

import numpy as np

from stage27 import HERE, EXP, OUT, VAL, N, rows, course, groups
from correct import SEEDS
from em26 import contains, evaluate
from assess23 import verify, passage


def choose(old, options, scores, margin=.20):
    if not N(old):
        return old
    keys = [N(t) for t in options]
    key = N(old)
    original = keys.index(key)
    eligible = [j for j,t in enumerate(keys) if t and (contains(t,key) or contains(key,t))
                and course.pair_scores(old,options[j])[1]>=.5]
    best = max(eligible,key=lambda j:scores[j])
    if scores[best]-scores[original] > margin:
        return options[best]
    return old


def unpack(split, manifest, results, baseline):
    names = {k+str(s) for k in ("em","control") for s in SEEDS}
    outputs = {k:{} for k in ["em","control","original_only","no_margin",*[f"em{s}" for s in SEEDS]]}
    for j,(r,m,result) in enumerate(zip(split,manifest,results,strict=True)):
        i,opts = m["id"],m["options"]
        original = m["initial"]
        if (r["id"]!=i or result["index"]!=j or result["fold"]!=m["fold"]
                or len(set(map(N,opts)))!=len(opts) or not 0<original<=len(opts)
                or any(not N(t) or t not in r["context"] for t in opts)):
            raise ValueError("Invalid manifest or output ordering")
        raw = result["scores"]
        if set(raw)!=names:
            raise ValueError("Incomplete seed outputs")
        for v in raw.values():
            x = np.array(v)
            if x.shape!=(len(opts),) or not ((0<=x)&(x<=1)).all():
                raise ValueError("Invalid candidate scores")
        old = baseline[i]
        for name in ("em","control"):
            mean = np.mean([raw[name+str(s)] for s in SEEDS],axis=0)
            outputs[name][i] = choose(old,opts,mean)
            if name=="em":
                outputs["original_only"][i] = choose(old,opts[:original],mean[:original])
                outputs["no_margin"][i] = choose(old,opts,mean,margin=0.)
                for s in SEEDS:
                    outputs[f"em{s}"][i] = choose(old,opts,raw[f"em{s}"])
        if any(p[i] not in r["context"] or bool(p[i])!=bool(old) for p in outputs.values()):
            raise ValueError("Changed abstention or ungrounded answer")
    return outputs


def load_local():
    h = sha256((HERE/"build/data/packets.json").read_bytes()).hexdigest()
    manifest = json.loads((OUT/f"{h}.json").read_text())
    split = rows(VAL)
    folds = {r["id"]:f for f,(_,held) in enumerate(groups(split,5)) for r in held}
    if folds!={m["id"]:m["fold"] for m in manifest} or len(folds)!=2003:
        raise ValueError("Passage split changed")
    prior = rows(EXP/"23-evidence-review/out/duel_blend_oof.jsonl")
    baseline = {r["id"]:r["pred"] for r in prior}
    verify(baseline,folds,prior)
    return h,manifest,split,folds,baseline


def main(version):
    h,manifest,split,folds,baseline = load_local()
    folder = OUT/version
    results = json.loads((folder/f"{h}.json").read_text())
    preds = unpack(split,manifest,results,baseline)
    gold = course.read_reference(VAL)
    ids = [r["id"] for r in split]
    _,blocks = np.unique([passage(r) for r in split],return_inverse=True)
    report = {"reference":evaluate(gold,ids,baseline,baseline,blocks)}
    if report["reference"]["exact_match"]!=80.6291 or report["reference"]["score"]!=84.1766:
        raise ValueError("Reference mismatch")
    for k,p in preds.items():
        report[k] = evaluate(gold,ids,baseline,p,blocks)
        report[k]["em_delta"] = round(100*(report[k]["em_wins"]-report[k]["em_losses"])/len(ids),4)
        report[k]["extensions"] = sum(N(p[i])!=N(baseline[i]) and contains(N(p[i]),N(baseline[i])) for i in ids)
        with (folder/f"{k}_oof.jsonl").open("w") as f:
            for i in ids:
                print(json.dumps(dict(id=i,pred=p[i],fold=folds[i]),ensure_ascii=False),file=f)
    for metric in ("exact_match","score"):
        values = [report[f"em{s}"][metric] for s in SEEDS]
        report["em"][metric+"_seed_mean"] = round(float(np.mean(values)),4)
        report["em"][metric+"_seed_sd"] = round(float(np.std(values,ddof=1)),4)
    content = json.dumps(report,allow_nan=False,indent=2)
    (folder/"scores.json").write_text(content+"\n")
    print(content)


if __name__=="__main__":
    main(sys.argv[1])
