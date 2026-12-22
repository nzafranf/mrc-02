"""Offline Kaggle CPU training. Input has numeric features, binary EM labels and folds."""
import hashlib
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

SEEDS = (13,42,87)


def validate(data):
    if set(data)!={"aux","samples"} or not data["aux"] or not data["samples"]:
        raise ValueError("Missing training groups")
    width = len(data["aux"][0]["x"][0])
    evidence = len(data["samples"][0]["z"][0])
    blocks = {}
    for kind,items in data.items():
        for item in items:
            expected = {"x","y"} if kind=="aux" else {"x","y","z","fold","group"}
            if set(item)!=expected or not item["y"] or not set(item["y"])<={0,1}:
                raise ValueError("Unexpected fields or nonbinary label")
            for key,n in (("x",width),("z",evidence)):
                if key=="z" and kind=="aux":
                    continue
                x = np.asarray(item[key],dtype=float)
                if x.shape!=(len(item["y"]),n) or not np.isfinite(x).all():
                    raise ValueError("Invalid feature matrix")
            if kind=="samples":
                if blocks.setdefault(item["group"],item["fold"])!=item["fold"]:
                    raise ValueError("Shared passage")
    if set(blocks.values())!=set(range(5)):
        raise ValueError("Missing fold")


def forest(seed, rounds):
    return HistGradientBoostingClassifier(max_iter=rounds,max_leaf_nodes=9,learning_rate=.065,
                min_samples_leaf=24,l2_regularization=2.,max_features=.8,
                random_state=seed,early_stopping=False)


def weights(groups):
    # Give each question equal total weight, regardless of candidate count.
    w = np.concatenate([np.full(len(g["y"]),1/len(g["y"])) for g in groups])
    return w/w.mean()


def train(data, seeds=SEEDS, rounds=140):
    validate(data)
    aux, samples = data["aux"],data["samples"]
    ax = np.concatenate([g["x"] for g in aux])
    ay = np.concatenate([g["y"] for g in aux])
    x = np.concatenate([s["x"] for s in samples])
    z = np.concatenate([s["z"] for s in samples])
    y = np.concatenate([s["y"] for s in samples])
    sizes = [len(s["y"]) for s in samples]
    fold = np.repeat([s["fold"] for s in samples],sizes)
    output = [dict(index=i,fold=s["fold"],scores={}) for i,s in enumerate(samples)]
    for seed in seeds:
        teacher = forest(seed,rounds).fit(ax,ay,sample_weight=weights(aux))
        prior = teacher.predict_proba(x)[:,1]
        print("Training-only boundary model",seed,flush=True)
        for name,features in [("em",np.column_stack([z,prior,x])),
                              ("control",np.column_stack([z,x]))]:
            scores = np.full(len(y),np.nan)
            for f in range(5):
                tr = fold!=f
                w = weights([s for s in samples if s["fold"]!=f])
                model = forest(seed,rounds).fit(features[tr],y[tr],sample_weight=w)
                scores[~tr] = model.predict_proba(features[~tr])[:,1]
                print(name,seed,"held fold",f,"candidates",int((~tr).sum()),flush=True)
            if not np.isfinite(scores).all():
                raise ValueError("Incomplete scores")
            for item,block in zip(output,np.split(scores,np.cumsum(sizes)[:-1]),strict=True):
                item["scores"][name+str(seed)] = block.tolist()
    return output


def main():
    path, = Path("/kaggle/input").rglob("packets.json")
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest()!=EXPECTED_SHA:
        raise ValueError("Unexpected payload")
    data = json.loads(body)
    if len(data["samples"])!=2003 or len({s["group"] for s in data["samples"]})!=968:
        raise ValueError("Unexpected evaluation coverage")
    print("sklearn",sklearn.__version__,"numpy",np.__version__,flush=True)
    result = train(data)
    Path(EXPECTED_SHA+".json").write_text(json.dumps(result,allow_nan=False))
    print("Scored",len(result),"questions",flush=True)


if __name__=="__main__":
    main()
