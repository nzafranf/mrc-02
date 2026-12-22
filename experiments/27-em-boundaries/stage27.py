"""Build numeric boundary examples independently of any fitted validation decisions."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "26-candidate-reranker"))
from stage26 import (N, VAL, archives, candidates, course, evidence, generated, groups,
                     load, load_duel, passage, rows, source)
from stage25 import TRAIN, shingles, words

OUT = HERE / "out"
OWNER = "aldofhrzy"
MODEL = "pbm-mrc-aldo-boundary27"
DATA = "pbm-mrc-em27"
TOKEN = re.compile(r"\d+(?:\.\d{3})+|\w+")
CUES = ("di ke dari pada sejak hingga antara sampai dalam atas untuk dengan melalui oleh "
        "karena agar dan atau yang adalah merupakan yakni yaitu sebagai juga serta tetapi "
        "ini itu tersebut suatu sebuah seorang para sekitar tahun bulan tanggal").split()


def edits(ctx, tokens, start, end):
    """One-sided changes. Keep the anchor and original punctuation inside each edit."""
    yield start, end
    inside = [j for j,t in enumerate(tokens) if t.start() < end and t.end() > start]
    if not inside:
        return
    left, right = inside[0], inside[-1]
    for k in (1,2):
        if left + k <= right:
            yield tokens[left+k].start(), end
            yield start, tokens[right-k].end()
        if left >= k and not re.search(r"[.!?;\n]",ctx[tokens[left-k].end():start]):
            yield tokens[left-k].start(), end
        if right+k < len(tokens) and not re.search(r"[.!?;\n]",ctx[end:tokens[right+k].start()]):
            yield start, tokens[right+k].end()


def variants(ctx, anchors):
    tokens = list(TOKEN.finditer(ctx))
    choices = {}
    for text in anchors:
        if not N(text):
            continue
        start = ctx.index(text)
        choices.setdefault(N(text), (start,start+len(text)))
    initial = len(choices)
    for a,b in list(choices.values()):
        for start,end in edits(ctx,tokens,a,b):
            text = ctx[start:end]
            if N(text):
                choices.setdefault(N(text), (start,end))
    return list(choices.values()), initial


def edge_features(ctx, tokens, q, a, b):
    """Features shared by actual proposals and synthetic training edits."""
    answer = ctx[a:b]
    inside = [j for j,t in enumerate(tokens) if t.start()<b and t.end()>a]
    if not inside:
        raise ValueError("Missing lexical tokens")
    left, right = inside[0], inside[-1]
    fields = []
    for j in (left-1, left, right, right+1):
        raw = tokens[j][0] if 0<=j<len(tokens) else ""
        token = N(raw)
        fields.extend([not raw,raw[:1].isupper(),raw.isupper(),raw.isdigit(),
                       bool(token) and token in q, len(token),token in CUES])
        fields.extend(token==cue for cue in CUES)
    for sep in (ctx[tokens[left-1].end() if left else 0:a],
                ctx[b:tokens[right+1].start() if right+1<len(tokens) else len(ctx)]):
        fields.extend([c in sep for c in (",",".","(",")",":",'"',"-",";","\n")])
    key = N(answer).split()
    fields.extend([len(key),len(answer),len(q),answer.count("(")!=answer.count(")"),
                   answer.count('"')%2,any(c.isdigit() for c in answer),
                   len(set(key)&q)/max(1,len(set(key)))])
    fields.extend(t in q for t in ("siapa","apa","kapan","mana","berapa","mengapa","bagaimana"))
    return [int(v) if isinstance(v,bool) else v for v in fields]


def auxiliary(train, val):
    banned = {tuple(words(r["question"])) for r in val}
    contexts = {r["context"] for r in val}
    blocked = {"".join(words(c)) for c in contexts}
    phrases = {s for c in contexts for s in shingles(c)}
    for r in train:
        ctx = r["context"]
        if (not r["answers"] or tuple(words(r["question"])) in banned or
                "".join(words(ctx)) in blocked or not phrases.isdisjoint(shingles(ctx))):
            continue
        target = r["answers"][0]
        a = target["answer_start"]
        b = a+len(target["text"])
        if ctx[a:b]!=target["text"] or not N(target["text"]):
            continue
        tokens = list(TOKEN.finditer(ctx))
        q = set(N(r["question"]).split())
        aliases = {N(t["text"]) for t in r["answers"]}
        unique = {}
        for s,e in edits(ctx,tokens,a,b):
            key = N(ctx[s:e])
            if key:
                unique.setdefault(key,(s,e))
        y = [int(k in aliases) for k in unique]
        if 0 in y and 1 in y:
            yield dict(x=[edge_features(ctx,tokens,q,s,e) for s,e in unique.values()],y=y)


def endpoints(ctx, windows):
    """Logit gaps at real character boundaries, pooled across overlapping windows."""
    maps = [{},{}]
    for offsets,z in windows:
        valid = np.flatnonzero(offsets[:,0]>=0)
        if len(valid)==0:
            continue
        for side in (0,1):
            scores = z[:,valid,side].astype(float)
            gaps = scores - scores.max(axis=1,keepdims=True)
            for j,idx in enumerate(valid):
                s,e = map(int,offsets[idx])
                piece = ctx[s:e]
                if not piece.strip():
                    continue
                at = s + (len(piece)-len(piece.lstrip()) if side==0 else len(piece.rstrip()))
                maps[side][at] = np.maximum(maps[side].get(at,-30.),gaps[:,j])
    return maps


def evidence_features(text, spans, original, profiles, raw, seeds, channels, broad, duel, i):
    key = N(text)
    feats = [original, key==N(raw["pred_argmax"]), key==N(raw["pred"]),
             raw["score"], raw["na_prob"], len(spans)]
    for v in profiles:
        feats.extend([np.mean(v),np.std(v),np.max(v),np.min(v),np.sum(v>=-.01)])
    feats.extend([sum(N(m["pred"])==key for m in seeds),
                  sum(N(m["pred_argmax"])==key for m in seeds)])
    for t,status in channels:
        feats.extend([status!="invalid",status!="invalid" and N(t)==key,
                      course.pair_scores(t,text)[1] if status!="invalid" else 0])
    feats.extend(evidence(broad.get(i),text))
    feats.extend(evidence(duel.get(i),text))
    return np.asarray(feats,dtype=float).round(5).tolist()


def prepare():
    split = rows(VAL)
    train = rows(TRAIN)
    if len(split)!=2003 or len(train)!=8042 or {r["id"] for r in split}&{r["id"] for r in train}:
        raise ValueError("Wrong data split")
    aux = list(auxiliary(train,split))
    print("Training groups for boundary features",len(aux))
    inputs = source()
    _, first, base, sparse, dense, seeds = inputs
    fresh,_ = generated(split,"v1")
    broad,duel = load(inputs,"verified8"),load_duel(inputs,"verified10")
    sources = [{**m["val_tune"],**m["val_report"]} for m in (first,sparse,dense)]+[fresh]
    positions = archives(base)
    folds = {r["id"]:k for k,(_,held) in enumerate(groups(split,5)) for r in held}
    blocks, manifest, samples = {}, [], []
    for row in split:
        i,ctx = row["id"],row["context"]
        models = [seed[i] for seed in seeds]
        channels = [s.get(i,("", "invalid")) for s in sources]
        opts = candidates(base[i],models,channels)
        spans, initial = variants(ctx,opts)
        tokens = list(TOKEN.finditer(ctx))
        q = set(N(row["question"]).split())
        maps = endpoints(ctx,positions[i])
        choices, x, z = [], [], []
        for j,(a,b) in enumerate(spans):
            t = ctx[a:b]
            choices.append(t)
            x.append(edge_features(ctx,tokens,q,a,b))
            profiles = [m.get(offset,np.full(3,-30.)) for m,offset in zip(maps,(a,b))]
            z.append(evidence_features(t,spans,j<initial,profiles,base[i],models,channels,broad,duel,i))
        if not choices or len(set(map(N,choices)))!=len(choices):
            raise ValueError("Invalid nonempty options")
        # Only exact match against an accepted alias receives credit.
        aliases = {N(v["text"]) for v in row["answers"]}
        y = [int(N(t) in aliases) for t in choices]
        group = blocks.setdefault(passage(row),len(blocks))
        samples.append(dict(x=x,z=z,y=y,fold=folds[i],group=group))
        manifest.append(dict(id=i,options=choices,initial=initial,fold=folds[i]))
    if len(blocks)!=968:
        raise ValueError("Unexpected passage grouping")
    print("Questions",len(manifest),"original spans",sum(r["initial"] for r in manifest),
          "expanded",sum(len(r["options"]) for r in manifest),"features",len(x[0]),len(z[0]))
    return dict(aux=aux,samples=samples), manifest


def build():
    payload,manifest = prepare()
    body = json.dumps(payload,allow_nan=False,separators=(",",":")).encode()
    h = sha256(body).hexdigest()
    OUT.mkdir(exist_ok=True)
    (OUT/f"{h}.json").write_text(json.dumps(manifest,ensure_ascii=False))
    code = f"EXPECTED_SHA = {h!r}\n" + (HERE/"correct.py").read_text()
    compile(code,"run.py","exec")
    data = dict(id=f"{OWNER}/{DATA}",title=DATA,isPrivate=True,licenses=[dict(name="other")])
    meta = dict(id=f"{OWNER}/{MODEL}",title=MODEL,code_file="run.py",language="python",
                kernel_type="script",is_private=True,enable_gpu=False,enable_internet=False,
                dataset_sources=[data["id"]],competition_sources=[],kernel_sources=[])
    for name,files in [("data",{"packets.json":body,"dataset-metadata.json":json.dumps(data).encode()}),
                       ("kernel",{"run.py":code.encode(),"kernel-metadata.json":json.dumps(meta).encode()})]:
        folder = HERE/"build"/name
        folder.mkdir(exist_ok=True,parents=True)
        if folder.is_symlink() or any(f.name not in files or f.is_symlink() for f in folder.iterdir()):
            raise ValueError("Unexpected upload files")
        for filename,content in files.items():
            (folder/filename).write_bytes(content)
    print("Payload",h,"worker",sha256(code.encode()).hexdigest())


if __name__=="__main__":
    build()
