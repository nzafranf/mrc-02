"""Exploratory decomposition of answerability and span comparisons."""
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
import json

from assess23 import (N, OUT, PREV22, ROOT, GroupKFold, LogisticRegression, StandardScaler,
                      course, design, fit, load, make_pipeline, passage, rows, signal, source,
                      summarize, value, verify)
from confidence import archives, support


def design_factor(split, inputs, evidence, state):
    base, alt, binary, _, _ = state
    _, first, _, sparse, dense, seeds = inputs
    logits = archives(base)
    channels = [{**ch["val_tune"], **ch["val_report"]} for ch in (first, sparse, dense)]
    examples = {}
    for row in split:
        i = row["id"]
        if i not in binary:
            continue
        raw, g = base[i], alt[i][0]
        r = raw["pred_argmax"]
        group = "span" if r and g else "answerable"
        # Fixed orientation. The first proposal is always nonempty for answerability.
        a, b = ((g,r) if g else (r,g))
        hits = [m[i] for m in channels if i in m and m[i][1] != "invalid"]
        def vote(text):
            t = N(text)
            return sum(N(h[0])==t for h in hits)
        h = support(row["context"], logits[i], g)
        span_gap, mass, entropy, penalty, dispersion = h[:5]
        if group=="answerable":
            core = [np.clip(-raw["na_prob"],-20,20), raw["score"], int(bool(r)),
                    np.log1p(len(N(a).split())), a==raw["pred"], span_gap, mass, entropy,
                    sum(bool(x[0]) for x in hits), sum(bool(m[i]["pred_argmax"]) for m in seeds)]
        else:
            qa, qb = N(a), N(b)
            def overlap(t):
                return len(set(t.split()) & set(N(row["question"]).split())) / max(1,len(set(t.split())))
            core = [raw["score"],np.log1p(len(qa.split())),np.log1p(len(qb.split())),
                    qa in qb, qb in qa, course.pair_scores(a,b)[1], overlap(qa)-overlap(qb),
                    vote(a)-vote(b), sum(N(m[i]["pred"])==qa for m in seeds),
                    span_gap, mass, entropy, penalty, dispersion]
        ev = signal(evidence.get(i), a)-signal(evidence.get(i), b)
        examples[i] = group, a, b, np.asarray(core), ev
    return examples


def predict(train, held, state, cases):
    if set(map(passage, train)) & set(map(passage, held)):
        raise ValueError("Overlap")
    base, alt, binary, _, _ = state
    with redirect_stdout(StringIO()):
        prior = fit(train, base, alt)
    out = {k:{} for k in ("baseline","separate","with_choices","blend","span_blend","null_blend")}
    for row in held:
        i = row["id"]
        for p in out.values():
            p[i] = base[i]["pred_argmax"]
    for group in ("span","answerable"):
        x, y, w = [], [], []
        for row in train:
            i = row["id"]
            if i not in cases or cases[i][0]!=group:
                continue
            _, a, b, core, evidence = cases[i]
            delta = value(row,a)-value(row,b)
            if delta:
                x.append(np.r_[core,evidence])
                y.append(int(delta>0))
                w.append(abs(delta))
        models = {}
        for key,n in [("separate",-3),("with_choices",None)]:
            models[key]=make_pipeline(StandardScaler(),LogisticRegression(C=.1, max_iter=1000))
            models[key].fit(np.array(x)[:,:n],y,logisticregression__sample_weight=w)
        for row in held:
            i = row["id"]
            if i not in cases or cases[i][0]!=group:
                continue
            _,a,b,core,evidence = cases[i]
            p=prior.predict_proba([binary[i][:-3]])[0,1]
            if not alt[i][0]:
                p=1-p
            independent = models["separate"].predict_proba([core])[0,1]
            voted = models["with_choices"].predict_proba([np.r_[core,evidence]])[0,1]
            mixed=(p+independent+voted)/3
            for k,prob in dict(baseline=p,separate=independent,with_choices=voted,blend=mixed,
                               span_blend=mixed if group=="span" else p,
                               null_blend=mixed if group!="span" else p).items():
                out[k][i]=a if prob>.5 else b
    return out


def main(version):
    inputs = source()
    data=inputs[0]
    evidence=load(inputs,version)
    split=rows(ROOT/"data/processed/official_val.jsonl")
    state=design(split,inputs,evidence)
    cases=design_factor(split, inputs, evidence, state)
    groups={r["id"]:passage(r) for r in split}
    oof=defaultdict(dict)
    folds,changes={},[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(split,groups=list(groups.values()))):
        train,held=[split[i] for i in tr],[split[i] for i in te]
        pred=predict(train,held,state,cases)
        gold={r["id"]:[t["text"] for t in r["answers"]] for r in held}
        scores={k:100*course.score_rows(gold,v)["score"] for k,v in pred.items()}
        changes.append({k:round(v-scores["baseline"],4) for k,v in scores.items() if k!="baseline"})
        for k,v in pred.items():
            oof[k].update(v)
        folds.update({i:fold for i in gold})
    verify(oof["baseline"],folds,rows(PREV22/"out/fill_oof.jsonl"))
    report=predict(data["val_tune"],data["val_report"],state,cases)
    results={"official_val":summarize("official_val",split,oof,groups),
             "val_report":summarize("val_report",data["val_report"],report),"gain_per_fold":changes}
    for name,p in oof.items():
        with (OUT/f"factor_{name}_oof.jsonl").open("w") as f:
            for i in folds:
                print(json.dumps(dict(id=i,pred=p[i],fold=folds[i]),ensure_ascii=False),file=f)
    (OUT/"factor.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for part in ("official_val","val_report"):
        for name,v in results[part].items():
            print(part,name,v["score"],v.get("delta"),v.get("ci95"))
    print(changes)


if __name__=="__main__":
    main(sys.argv[1])
