"""Local paired scoring of frozen validation decisions. Fit inside each fold only."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stage23 import HERE, PREV22, ROOT, N, course, digest, fill, packets, rows, source
from assess22 import GroupKFold, passage, verify
from compare import fit, route, pair_fit, value, metrics, wins
from evaluate import features

OUT = HERE / "out"


def parse(queries, ids, lines):
    found = {}
    for j, reverse, pick, probs, count in lines:
        if not (type(j) is int and 0 <= j < len(ids) and type(reverse) is bool):
            raise ValueError("Unknown question or order")
        opts = queries[j]["choices"]
        if ((j, reverse) in found or len(probs) != len(opts) or type(pick) is not int
                or not 0 <= pick < len(opts) or not 0 <= count <= len(opts)
                or not all(0 <= x <= 1 for x in probs) or abs(sum(probs)-1) > 1e-6):
            raise ValueError("Malformed or duplicate response")
        found[j, reverse] = pick, probs
    if len(found) != 2 * len(ids):
        raise ValueError("Missing order")
    return {i: (queries[j]["choices"], found[j, False], found[j, True])
            for j, (_, i) in enumerate(ids)}


def load(inputs, version):
    queries, ids = packets(inputs)
    payload = (HERE / "build/data/packets.json").read_bytes()
    if json.loads(payload) != queries:
        raise ValueError("Choices changed")
    path = OUT / version / (digest(payload) + ".jsonl")
    return parse(queries, ids, [json.loads(s) for s in path.read_text().splitlines()])


def signal(record, text):
    if record is None:
        return np.zeros(3)
    opts, a, b = record
    idx = [N(t) for t in opts].index(N(text))
    p = (a[1][idx] + b[1][idx])/2
    return np.array([p, int(a[0] == idx == b[0]), np.log(p + .001)])


def override(record, ref, nonempty=False):
    if record is None:
        return ref
    opts, a, b = record
    if a[0] != b[0]:
        return ref
    answer = opts[a[0]]
    if N(answer) == N(ref) or (nonempty and (not ref or not answer)):
        return ref
    return answer


def design(split, inputs, evidence):
    _, first, base, sparse, dense, seeds = inputs
    q, s, d = [{**m["val_tune"], **m["val_report"]} for m in [first, sparse, dense]]
    alt, binary, ranking, control = {}, {}, {}, {}
    for row in split:
        i = row["id"]
        raw = base[i]
        r = raw["pred_argmax"]
        rec = evidence.get(i)
        alt[i] = fill(s.get(i,q[i]), d.get(i,q[i]))
        g, status = alt[i]
        if status != "invalid" and N(g) != N(r):
            binary[i] = np.r_[features(row, raw, g), signal(rec, g) - signal(rec, r)]
        opts = rec[0] if rec else [r]
        values = []
        for t in opts:
            u = N(t)
            m = np.clip(raw["na_prob"], -25, 25)
            agree = u == N(r)
            values.append([agree, bool(u), u == N(raw["pred"]), abs(m)*agree, m*(not u),
                           np.log1p(len(u.split())), course.pair_scores(t,raw["pred"])[1],
                           np.mean([u == N(seed[i]["pred"]) for seed in seeds]),
                           t[:1].isupper(), any(c.isdigit() for c in t),
                           *(j[1] != "invalid" and u == N(j[0]) for j in (q[i],s.get(i,q[i]),d.get(i,q[i]),alt[i]))])
        control[i] = opts, np.asarray(values, dtype=float)
        ranking[i] = opts, np.column_stack((control[i][1], [signal(rec,t) for t in opts]))
    return base, alt, binary, ranking, control


def train_binary(train, base, alt, binary):
    x, y, weights = [], [], []
    for row in train:
        i = row["id"]
        if i in binary:
            gain = value(row, alt[i][0]) - value(row, base[i]["pred_argmax"])
            if gain:
                x.append(binary[i])
                y.append(int(gain>0))
                weights.append(abs(gain))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
    return clf.fit(x, y, logisticregression__sample_weight=weights)


def compare(train, held, state, evidence):
    if set(map(passage, train)) & set(map(passage, held)):
        raise ValueError("Shared passage")
    base, alt, binary, ranking, control = state
    with redirect_stdout(StringIO()):
        prior = fit(train, base, alt)
    model = train_binary(train, base, alt, binary)
    hard = {i: np.r_[x[:-3], x[-2]] for i,x in binary.items()}
    vote_model = train_binary(train, base, alt, hard)
    pair = [(name, pair_fit(train, data), data) for name,data in [("rank",ranking),("control",control)]]
    out = {k:{} for k in ["baseline","binary","votes","direct","spans","rank","control"]}
    for row in held:
        i = row["id"]
        ref = route(prior, row, base[i], alt[i])
        out["baseline"][i] = ref
        out["binary"][i] = (alt[i][0] if model.predict([binary[i]])[0] else base[i]["pred_argmax"]) if i in binary else ref
        out["votes"][i] = (alt[i][0] if vote_model.predict([hard[i]])[0] else base[i]["pred_argmax"]) if i in hard else ref
        out["direct"][i] = override(evidence.get(i), ref)
        out["spans"][i] = override(evidence.get(i), ref, True)
        for key, clf, design_rows in pair:
            opts, x = design_rows[i]
            out[key][i] = opts[int(np.argmax(clf.decision_function(x)))] if len(opts)>1 else ref
    return out


def summarize(name, split, predictions, groups=None):
    ref = predictions["baseline"]
    return {k:{**metrics(name, split, p, ref if k != "baseline" else None, groups),
               **wins(split,p,ref)} for k,p in predictions.items()}


def assess(inputs, evidence):
    data, first, _, sparse, dense, _ = inputs
    split = rows(ROOT / "data/processed/official_val.jsonl")
    state = design(split, inputs, evidence)
    groups = {r["id"]:passage(r) for r in split}
    oof, folds, deltas = {}, {}, []
    for fold,(tr,te) in enumerate(GroupKFold(5).split(split,groups=list(groups.values()))):
        train, held = [split[j] for j in tr], [split[j] for j in te]
        pred = compare(train,held,state,evidence)
        for name, p in pred.items():
            if set(p) & set(oof.setdefault(name,{})):
                raise ValueError("Repeated ID")
            oof[name].update(p)
        folds.update({r["id"]:fold for r in held})
        gold = {r["id"]:[a["text"] for a in r["answers"]] for r in held}
        score = {k:course.score_rows(gold,v)["score"] for k,v in pred.items()}
        deltas.append({k:round(100*(v-score["baseline"]),4) for k,v in score.items() if k!="baseline"})
    verify(oof["baseline"],folds,rows(PREV22 / "out/fill_oof.jsonl"))
    result = dict(official_val=summarize("official_val",split,oof,groups), gain_per_fold=deltas)
    result["val_report"] = summarize("val_report",data["val_report"],
                                     compare(data["val_tune"],data["val_report"],state,evidence))
    for name in ("shift_dev_tune","shift_dev_report"):
        ref = {}
        for row in data[name]:
            i = row["id"]
            text,status = fill(sparse[name][i],dense[name][i])
            ref[i] = text if status!="invalid" else first[name][i][0]
        pred = {"baseline":ref}
        for label, limit in (("direct",False),("spans",True)):
            pred[label] = {i:override(evidence.get(i),v,limit) for i,v in ref.items()}
        result[name] = summarize(name,data[name],pred)
    result["subgroups"] = {}
    base, alt, _, _, _ = state
    buckets = {}
    for r in split:
        i = r["id"]
        x = base[i]["pred_argmax"]
        g, status = alt[i]
        label = ("unreviewed" if i not in evidence else "agreement" if status=="invalid" or N(x)==N(g)
                 else "two_spans" if x and g else "answerability")
        buckets.setdefault(label, []).append(r)
    for name,rs in buckets.items():
        result["subgroups"][name] = dict(n=len(rs), **{
            k: round(100*np.mean([value(r,p[r["id"]]) for r in rs]),4) for k,p in oof.items()
        })
    result["order_effects"] = {}
    for name,rows_ in data.items():
        recs = [evidence[r["id"]] for r in rows_ if r["id"] in evidence]
        result["order_effects"][name] = dict(n=len(recs),disagree=sum(a[0]!=b[0] for _,a,b in recs))
    return result, oof, folds


def main(version):
    inputs = source()
    evidence = load(inputs, version)
    results,oof,folds = assess(inputs,evidence)
    for name,p in oof.items():
        with (OUT / f"{name}_oof.jsonl").open("w") as f:
            for i in folds:
                print(json.dumps(dict(id=i,pred=p[i],fold=folds[i]),ensure_ascii=False), file=f)
    payload = json.dumps(results,indent=2,allow_nan=False)
    (OUT/"scores.json").write_text(payload+"\n")
    print(payload)


if __name__=="__main__":
    main(sys.argv[1])
