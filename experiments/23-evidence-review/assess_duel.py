"""Evaluate only the two-span gate. All abstention decisions stay frozen."""
import json
import sys
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from duel23 import pairs
from assess23 import (N, OUT, ROOT, HERE, PREV22, GroupKFold, course, design, digest, fill, fit,
                      load, override, parse, passage, rows, source, summarize, verify)
from factor import design_factor, predict


def load_duel(inputs, version):
    queries, ids = pairs(inputs)
    payload = (HERE / "build/duel/data/packets.json").read_bytes()
    if queries != json.loads(payload):
        raise ValueError("Proposals changed")
    lines=(OUT / version / (digest(payload)+".jsonl")).read_text().splitlines()
    return parse(queries, ids, [json.loads(s) for s in lines])


def compare(train,held,state,cases,duel,full):
    preds=predict(train,held,state,cases)
    baseline = preds["baseline"]
    base, alt, binary, _, _ = state
    with redirect_stdout(StringIO()):
        original=fit(train,base,alt)
    result={"baseline":baseline, "blend":preds["span_blend"]}
    for key in ("direct","both","cautious","separate"):
        result[key]=baseline.copy()
    for row in held:
        i=row["id"]
        if i not in duel:
            if result["blend"][i]!=baseline[i]:
                raise ValueError("Changed a question outside the duel")
            continue
        if cases[i][0]!="span" or i not in full:
            raise ValueError("Wrong duel")
        result["separate"][i]=preds["with_choices"][i]
        proposal=override(duel[i],baseline[i])
        if proposal==baseline[i]:
            continue
        result["direct"][i]=proposal
        if N(proposal)==N(override(full[i],baseline[i])):
            result["both"][i]=proposal
        p=original.predict_proba([binary[i][:-3]])[0,1]
        if .4<=p<=.6:
            result["cautious"][i]=proposal
    return result


def evaluate(version, first_version):
    inputs=source()
    data, first, _, sparse, dense, _=inputs
    full=load(inputs,first_version)
    duel=load_duel(inputs,version)
    split=rows(ROOT/"data/processed/official_val.jsonl")
    state=design(split,inputs,duel)
    cases=design_factor(split,inputs,duel,state)
    oof,folds,deltas={},{},[]
    groups={r["id"]:passage(r) for r in split}
    for fold,(tr,te) in enumerate(GroupKFold(5).split(split,groups=list(groups.values()))):
        train,held=[split[i] for i in tr],[split[i] for i in te]
        preds=compare(train,held,state,cases,duel,full)
        gold={r["id"]:[a["text"] for a in r["answers"]] for r in held}
        scores={k:100*course.score_rows(gold,p)["score"] for k,p in preds.items()}
        deltas.append({k:round(v-scores["baseline"],4) for k,v in scores.items() if k!="baseline"})
        for k,v in preds.items():
            oof.setdefault(k,{}).update(v)
        folds.update({i:fold for i in gold})
    verify(oof["baseline"],folds,rows(PREV22/"out/fill_oof.jsonl"))
    report=compare(data["val_tune"],data["val_report"],state,cases,duel,full)
    result=dict(official_val=summarize("official_val",split,oof,groups),gain_per_fold=deltas,
                val_report=summarize("val_report",data["val_report"],report))
    result["order_effects"]={}
    for name,block in data.items():
        selected=[duel[r["id"]] for r in block if r["id"] in duel]
        result["order_effects"][name]=dict(n=len(selected),disagree=sum(a[0]!=b[0] for _,a,b in selected))
        if not name.startswith("shift"):
            continue
        predictions={k:{} for k in ("baseline","direct","both")}
        for row in block:
            i=row["id"]
            g,status=fill(sparse[name][i],dense[name][i])
            ref=g if status!="invalid" else first[name][i][0]
            predictions["baseline"][i]=ref
            proposal=override(duel.get(i),ref)
            predictions["direct"][i]=proposal
            predictions["both"][i]=proposal if N(proposal)==N(override(full.get(i),ref)) else ref
        result[name]=summarize(name,block,predictions)
    for key,p in oof.items():
        with (OUT/f"duel_{key}_oof.jsonl").open("w") as f:
            for i in folds:
                print(json.dumps(dict(id=i,pred=p[i],fold=folds[i]),ensure_ascii=False),file=f)
    payload=json.dumps(result,indent=2,allow_nan=False)
    (OUT/"duel.json").write_text(payload+"\n")
    print(payload)


if __name__=="__main__":
    evaluate(*sys.argv[1:])
