"""Extract frozen candidate evidence and separate supervision for private Kaggle ranking."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "25-retrieved-examples"
sys.path.insert(0, str(PREV))
from assess25 import (N, VAL, archives, course, generated, groups, load_duel, passage,
                      rows, source, support, value)
from assess23 import load, signal
from compare import vector

OUT = HERE / "out"
DATA = "pbm-mrc-rank26"
MODEL = "pbm-mrc-aldo-rerank26"
OWNER = "aldofhrzy"


def candidates(raw, models, channels):
    # Fixed tie priority. Use only grounded spans and a canonical blank.
    options = {}
    for t in [raw["pred_argmax"], "", raw["pred"], *(m["pred"] for m in models),
              *(text for text, status in channels if status != "invalid")]:
        options.setdefault(N(t), t if N(t) else "")
    return list(options.values())


def evidence(record, text):
    if not record or N(text) not in {N(t) for t in record[0]}:
        return [0, 0, 0, 0]
    return [1, *signal(record, text)]


def features(row, text, options, raw, models, channels, windows, broad, duel):
    a = N(text)
    votes = [N(t) for t, status in channels if status != "invalid"]
    seed_votes = [N(m["pred_argmax"]) for m in models]
    others = [N(t) for t in options if N(t) != a and N(t)]
    question = row["question"]
    q = N(question).split()
    x = list(vector(question, raw, channels[0], channels[1], text))
    x.extend(support(row["context"], windows, text))
    x.extend([np.clip(raw["na_prob"], -35, 35), raw["score"], len(options),
              seed_votes.count(a), sum(N(m["pred"]) == a for m in models),
              np.std([m["na_prob"] for m in models]), votes.count(a), votes.count(""),
              len(votes), len(set(votes)), len(q), len(a), len(text.split()),
              text.count("(") != text.count(")"), text.count('"') % 2, text.isupper(),
              bool(text) and text[-1] in ".,:;!?", int(bool(a) and a in N(question)),
              sum(bool(a) and a in b for b in others), sum(b in a for b in others),
              max((course.pair_scores(text,t)[1] for t in options if N(t)!=a), default=0)])
    for other,status in channels:
        ok = status != "invalid"
        x.extend([ok, ok and a==N(other), course.pair_scores(text,other)[1] if ok else 0])
    for word in ("apa","siapa","kapan","berapa","mana","bagaimana","mengapa"):
        x.append(word in q)
    x.extend(evidence(broad, text))
    x.extend(evidence(duel, text))
    return np.asarray(x, dtype=float).tolist()


def prepare():
    inputs = source()
    _, first, base, sparse, dense, seeds = inputs
    broad = load(inputs, "verified8")
    duel = load_duel(inputs, "verified10")
    split = rows(VAL)
    fresh, _ = generated(split, "v1")
    sources = [{**m["val_tune"], **m["val_report"]} for m in (first,sparse,dense)] + [fresh]
    windows = archives(base)
    folds = {r["id"]:fold for fold,(_,held) in enumerate(groups(split,5)) for r in held}
    passages, manifest, samples = {}, [], []
    for row in split:
        i = row["id"]
        models = [seed[i] for seed in seeds]
        channels = [s.get(i, ("", "invalid")) for s in sources]
        opts = candidates(base[i], models, channels)
        if "" not in opts or any(t not in row["context"] for t in opts):
            raise ValueError("Missing blank or ungrounded candidate")
        # Keep labels and prior cross-fitted decisions out of the feature builder.
        query = {k:row[k] for k in ("question","context")}
        x = [features(query,t,opts,base[i],models,channels,windows[i],broad.get(i),duel.get(i)) for t in opts]
        y = [value(row,t) for t in opts]
        block = passages.setdefault(passage(row),len(passages))
        samples.append(dict(group=block, fold=folds[i], x=x, y=y))
        manifest.append(dict(id=i, options=opts, fold=folds[i]))
    ceiling = round(100*np.mean([max(s["y"]) for s in samples]),4)
    prior = json.loads((PREV/"coverage.json").read_text())
    if ceiling != prior["expanded_oracle"] or len(folds)!=2003 or len(passages)!=968:
        raise ValueError("Wrong candidate pool or split")
    print("Choices",Counter(len(s["x"]) for s in samples),"features",len(samples[0]["x"][0]),
          "diagnostic ceiling",ceiling)
    return samples, manifest


def build():
    samples, manifest = prepare()
    body = json.dumps(samples, allow_nan=False, separators=(",",":")).encode()
    h = sha256(body).hexdigest()
    OUT.mkdir(exist_ok=True)
    (OUT/f"{h}.json").write_text(json.dumps(manifest,ensure_ascii=False))
    code = f"EXPECTED_SHA = {h!r}\n" + (HERE/"rank.py").read_text()
    compile(code,"run.py","exec")
    m = dict(id=f"{OWNER}/{DATA}",title=DATA,isPrivate=True,licenses=[dict(name="other")])
    k = dict(id=f"{OWNER}/{MODEL}",title=MODEL,code_file="run.py",language="python",
             kernel_type="script",is_private=True,enable_gpu=False,enable_internet=False,
             dataset_sources=[m["id"]],competition_sources=[],kernel_sources=[])
    for kind,files in [("kernel",{"run.py":code.encode(),"kernel-metadata.json":json.dumps(k).encode()}),
                       ("data",{"packets.json":body,"dataset-metadata.json":json.dumps(m).encode()})]:
        folder = HERE/"build"/kind
        folder.mkdir(parents=True,exist_ok=True)
        if folder.is_symlink() or any(f.name not in files or f.is_symlink() for f in folder.iterdir()):
            raise ValueError("Unexpected upload contents")
        for name,content in files.items():
            (folder/name).write_bytes(content)
    print("Payload",h,"worker",sha256(code.encode()).hexdigest())


if __name__=="__main__":
    build()
