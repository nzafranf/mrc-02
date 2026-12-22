"""Private Kaggle CPU worker. Input consists entirely of numerical arrays."""
import hashlib
import itertools
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = (13,42,87)


def validate(samples):
    seen = {}
    width = len(samples[0]["x"][0])
    for item in samples:
        if set(item) != {"group","fold","x","y"}:
            raise ValueError("Unexpected field")
        x, y = np.asarray(item["x"]), np.asarray(item["y"])
        if x.shape != (len(y),width) or y.ndim != 1 or len(y)<1:
            raise ValueError("Wrong matrix shape")
        if not np.isfinite(x).all() or not ((0 <= y) & (y <= 1)).all():
            raise ValueError("Nonfinite or invalid input")
        if seen.setdefault(item["group"],item["fold"]) != item["fold"]:
            raise ValueError("Passage shared across folds")
    if set(seen.values()) != set(range(5)):
        raise ValueError("Expected five passage folds")


def pairs(train):
    xs, labels, weights = [], [], []
    for row in train:
        x, y = np.array(row["x"]), row["y"]
        comparisons = [(a,b,y[a]-y[b]) for a,b in itertools.combinations(range(len(y)),2)
                       if y[a] != y[b]]
        for a,b,gain in comparisons:
            xs.extend([x[a]-x[b], x[b]-x[a]])
            labels.extend([gain>0, gain<0])
            weights.extend([abs(gain)/len(comparisons)] * 2)
    w = np.asarray(weights)
    return np.asarray(xs), np.asarray(labels), w / w.mean()


def predict_pairs(model, blocks):
    """Average P(i beats j) across rivals, enforcing complementary probabilities."""
    offsets = [0]
    features = []
    for x in blocks:
        left,right = np.triu_indices(len(x),1)
        features.append(x[left]-x[right])
        offsets.append(offsets[-1]+len(left))
    if not offsets[-1]:
        return [np.ones(1) for _ in blocks]
    matrix = np.concatenate(features)
    positive = model.predict_proba(matrix)[:,1]
    negative = model.predict_proba(-matrix)[:,1]
    p = (positive+1-negative)/2
    result = []
    for x,start,stop in zip(blocks,offsets[:-1],offsets[1:],strict=True):
        n = len(x)
        if n==1:
            result.append(np.ones(1))
            continue
        scores = np.zeros(n)
        left,right = np.triu_indices(n,1)
        np.add.at(scores,left,p[start:stop])
        np.add.at(scores,right,1-p[start:stop])
        result.append(scores/(n-1))
    return result


def fit_fold(train, blocks, seeds=SEEDS):
    x,y,w = pairs(train)
    linear = make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1500))
    linear.fit(x,y,logisticregression__sample_weight=w)
    result = {"linear":predict_pairs(linear,blocks)}
    # Expected utility regression gives each question the same total weight.
    rx = np.concatenate([r["x"] for r in train])
    ry = np.concatenate([r["y"] for r in train])
    rw = np.concatenate([np.full(len(r["y"]),1/len(r["y"])) for r in train])
    bounds = np.cumsum([len(b) for b in blocks])[:-1]
    for seed in seeds:
        params = dict(max_iter=120,learning_rate=.055,max_leaf_nodes=9,min_samples_leaf=25,
                      l2_regularization=3.,early_stopping=False,random_state=seed,max_features=.75)
        ranker = HistGradientBoostingClassifier(**params).fit(x,y,sample_weight=w)
        result[f"pair{seed}"] = predict_pairs(ranker,blocks)
        regression = HistGradientBoostingRegressor(**params).fit(rx,ry,sample_weight=rw/rw.mean())
        result[f"utility{seed}"] = np.split(regression.predict(np.concatenate(blocks)),bounds)
    for key in ("pair","utility"):
        result[key] = [np.mean(v,axis=0) for v in zip(*(result[f"{key}{s}"] for s in seeds),strict=True)]
    return result


def crossfit(samples, seeds=SEEDS):
    validate(samples)
    output = [None]*len(samples)
    for fold in range(5):
        train = [s for s in samples if s["fold"]!=fold]
        held = [i for i,s in enumerate(samples) if s["fold"]==fold]
        blocks = [np.asarray(samples[i]["x"]) for i in held]
        scores = fit_fold(train,blocks,seeds)
        for j,i in enumerate(held):
            if output[i] is not None:
                raise ValueError("Duplicate held-out item")
            output[i] = dict(index=i,fold=fold,scores={k:v[j].tolist() for k,v in scores.items()})
        print("Fold",fold,"train",len(train),"held",len(held),flush=True)
    if None in output:
        raise ValueError("Missing predictions")
    return output


def main():
    path, = Path("/kaggle/input").rglob("packets.json")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED_SHA:
        raise ValueError("Mismatched input digest")
    samples = json.loads(raw)
    if len(samples)!=2003:
        raise ValueError("Unexpected size")
    print("sklearn",sklearn.__version__,"numpy",np.__version__,flush=True)
    output = crossfit(samples)
    Path(EXPECTED_SHA+".json").write_text(json.dumps(output,allow_nan=False))
    print("Scored",len(output),"candidate groups",flush=True)


if __name__=="__main__":
    main()
