"""Nested cross-fitting for an independently generated answer versus experiment 23."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import sys

import numpy as np

from stage25 import HERE, VAL, rows

PREV = HERE.parent/"23-evidence-review"
OUT = HERE/"out"
sys.path.insert(0, str(PREV))
from assess_duel import load_duel
from assess23 import (GroupKFold, LogisticRegression, StandardScaler, make_pipeline, N, course,
                      source, design, passage, verify, metrics, wins, value, signal)
from factor import design_factor, predict
from evaluate import ground
from confidence import archives, support


def parse(packets, manifest, split, results):
    by_id = {r["id"]:r for r in split}
    seen, answers, retries = set(), {}, 0
    if len(packets) != len(manifest):
        raise ValueError("Packet count")
    for idx, texts, retry in results:
        if (type(idx) is not int or idx in seen or not 0 <= idx < len(packets)
                or type(retry) is not bool or type(texts) is not list):
            raise ValueError("Invalid group")
        packet = packets[idx]
        seen.add(idx)
        retries += int(retry)
        for i, query, raw in zip(manifest[idx], packet["questions"], texts, strict=True):
            row = by_id[i]
            if (i in answers or row["context"] != packet["context"] or
                    row["question"] != query or not isinstance(raw, str)):
                raise ValueError("Manifest mismatch")
            answers[i] = ground(row["context"], raw)
    if len(seen) != len(packets) or set(answers) != set(by_id) or len(by_id) != len(split):
        raise ValueError("Incomplete coverage")
    return answers, retries


def generated(split, version):
    raw = (HERE/"build/data/packets.json").read_bytes()
    h = sha256(raw).hexdigest()
    manifest = json.loads((OUT/f"{h}.json").read_text())
    return parse(json.loads(raw), manifest, split, rows(OUT/version/f"{h}.jsonl"))


def groups(split, count):
    keys = [passage(r) for r in split]
    for tr, te in GroupKFold(count).split(split, groups=keys):
        train, held = [split[j] for j in tr], [split[j] for j in te]
        if set(map(passage,train)) & set(map(passage,held)):
            raise ValueError("Passage overlap")
        yield train, held


def weight(record, text):
    if record and N(text) in {N(t) for t in record[0]}:
        return signal(record, text)[0]
    return 0.0


def features(split, inputs, state, cases, duel, fresh):
    base, alt = state[:2]
    windows = archives(base)
    channels = [{**v["val_tune"], **v["val_report"]} for v in (inputs[1],inputs[3],inputs[4])]
    design_rows, augmented = {}, cases.copy()
    for row in split:
        i = row["id"]
        g, status = fresh[i]
        if status == "invalid":
            continue
        if i in cases and cases[i][0] == "span":
            kind, a, b, core, ev = cases[i]
            agrees = int(N(g)==N(a)) - int(N(g)==N(b))
            near = course.pair_scores(g,a)[1] - course.pair_scores(g,b)[1]
            augmented[i] = kind, a, b, np.r_[core, agrees, near], ev
        r = base[i]
        votes = [N(m[i][0]) for m in channels if i in m and m[i][1] != "invalid"]
        readers = [N(s[i]["pred_argmax"]) for s in inputs[-1]]
        question = set(N(row["question"]).split())
        for old in {r["pred_argmax"], alt[i][0]}:
            a, b = N(g), N(old)
            if a == b:
                continue
            gap, mass, _, cost, dispersion = support(row["context"], windows[i], g)[:5]
            def overlap(text):
                return len(question.intersection(text.split())) / max(1,len(set(text.split())))
            design_rows[i,old] = [
                np.clip(r["na_prob"], -20, 20), r["score"], gap, mass, cost, dispersion,
                bool(a), bool(b), bool(a and a in b), bool(b and b in a),
                np.log1p(len(a.split())), np.log1p(len(b.split())), course.pair_scores(g,old)[1],
                overlap(a)-overlap(b), votes.count(a), votes.count(b), readers.count(a), readers.count(b),
                b == N(r["pred_argmax"]), weight(duel.get(i),g)-weight(duel.get(i),old)]
    # A missing review must provide neutral features, keeping feature dimensions fixed.
    for i, (kind,a,b,core,ev) in cases.items():
        if kind == "span" and fresh[i][1] == "invalid":
            augmented[i] = kind, a, b, np.r_[core,0,0], ev
    return design_rows, augmented


def fit_switch(train, nested, fresh, x):
    features, labels, weights = [], [], []
    for row in train:
        i = row["id"]
        key = i,nested[i]
        if key not in x:
            continue
        diff = value(row, fresh[i][0]) - value(row, nested[i])
        if diff:
            features.append(x[key])
            labels.append(int(diff>0))
            weights.append(abs(diff))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=1000))
    return model.fit(features, labels, logisticregression__sample_weight=weights)


def compare(train, held, state, cases, fresh, x, augmented):
    nested = {}
    for tr, te in groups(train,3):
        nested.update(predict(tr,te,state,cases)["span_blend"])
    model = fit_switch(train,nested,fresh,x)
    old = predict(train,held,state,cases)["span_blend"]
    out = dict(previous=old, retrieval={}, switch=old.copy(), spans=old.copy(),
               vote=predict(train,held,state,augmented)["span_blend"])
    for row in held:
        i = row["id"]
        g, status = fresh[i]
        out["retrieval"][i] = g
        key = i,old[i]
        if status == "invalid" or N(g) == N(old[i]):
            continue
        if model.predict_proba([x[key]])[0,1] > .5:
            out["switch"][i] = g
            if g and old[i]:
                out["spans"][i] = g
    return out


def summarize(name, split, preds):
    ref = preds["previous"]
    cluster = {r["id"]:passage(r) for r in split}
    scores = {}
    for key, p in preds.items():
        scores[key] = metrics(name, split, p, None if key=="previous" else ref, cluster)
        scores[key].update(wins(split,p,ref), blank=sum(not t for t in p.values()))
        print(name, key, scores[key])
    return scores


def assess(version):
    split = rows(VAL)
    inputs = source()
    data = inputs[0]
    duel = load_duel(inputs,"verified10")
    state = design(split,inputs,duel)
    cases = design_factor(split,inputs,duel,state)
    if version == "smoke":
        fresh, retries = {**inputs[1]["val_tune"], **inputs[1]["val_report"]}, 0
    else:
        fresh, retries = generated(split,version)
    x, augmented = features(split, inputs, state, cases, duel, fresh)
    oof, folds, gains = defaultdict(dict), {}, []
    for fold, (tr,te) in enumerate(groups(split,5)):
        pred = compare(tr,te,state,cases,fresh,x,augmented)
        for key, block in pred.items():
            oof[key].update(block)
        folds.update({r["id"]:fold for r in te})
        gains.append(round(100*np.mean([value(r,pred["switch"][r["id"]])-value(r,pred["previous"][r["id"]])
                                       for r in te]),4))
    verify(oof["previous"], folds, rows(PREV/"out/duel_blend_oof.jsonl"))
    report = compare(data["val_tune"],data["val_report"],state,cases,fresh,x,augmented)
    results = dict(official_val=summarize("official_val", split, oof),
                   val_report=summarize("val_report",data["val_report"],report),
                   switch_gains=gains, retry_groups=retries, grounding=Counter(v[1] for v in fresh.values()))
    # Diagnostic computed only after predictions are final.
    oracle, extra, useful = [], 0, 0
    for row in split:
        i = row["id"]
        g, status = fresh[i]
        old = value(row,oof["previous"][i])
        proposed = value(row,g) if status != "invalid" else old
        oracle.append(max(old,proposed))
        if g and N(g) not in {N(state[0][i]["pred_argmax"]), N(state[1][i][0])}:
            extra += 1
            useful += int(proposed > old)
    results.update(oracle_only=round(100*float(np.mean(oracle)),4), extra_spans=extra, extra_improved=useful)
    target = OUT/version
    target.mkdir(exist_ok=True)
    for key,p in oof.items():
        with (target/f"{key}_oof.jsonl").open("w") as f:
            for i in folds:
                print(json.dumps(dict(id=i,pred=p[i],fold=folds[i]),ensure_ascii=False),file=f)
    (target/"scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    assess(sys.argv[1])
